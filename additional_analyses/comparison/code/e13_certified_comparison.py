"""E13: certified log-evidence comparison at equal rank (m = 2000, exact reference available).

Question: how close is each method to the exact log evidence, can it certify that accuracy before the exact value is
known, and at what cost?  Same data sets as E1 and E4 (tau = 0.03 sd), true hyperparameters, one BLAS thread.

Methods (rank r = D = M):
  CF       CovFourier: collapsed lower bound in diagonal form, directional upper bound (no kernel products).
  IP       uniform inducing points z_j = j/r (SGPR): the same lower bound, trace upper bound (Titsias 2014).
  IPopt    optimised inducing points (rank 16): pseudo-inputs of E4 (L-BFGS-B on the collapsed bound).
  CG-IP    conjugate-gradient bounds of Artemev, Burt & van der Wilk (ICML 2021) with the Nystrom preconditioner of
           the uniform inducing points; full kernel products.  Lower bound: log|Qhat| + sum log(1 + e_i^2/tau^2) and
           the CG upper bound on y^T Khat^-1 y; upper bound: log|Qhat| and the CG lower bound.  Best bound so far.
  CG-CF    the same with CovFourier features as the low-rank part (what kernel products add to CovFourier).
  FITC     Snelson & Ghahramani (2006): an approximation, no certificate.
  exact    dense Cholesky reference (time includes forming K).

Usage: python e13_certified_comparison.py KIND H [RANKS]   ->  <revision>/results/E13_<KIND>_H<H>.json
"""
import json
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
NR = os.environ.get('COVFOURIER_PROJECT_ROOT') or os.path.dirname(REV)
sys.path.insert(0, os.path.join(NR, 'code', 'experiments'))
from common import C, np, make_design, qstats, RESULTS          # noqa: E402
from scipy.linalg import cholesky, cho_solve                     # noqa: E402
from threadpoolctl import threadpool_limits                      # noqa: E402

F = 0.03
M_TRAIN, M_HOLD = 2000, 500
CG_CHECK = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100)
LOG2PI = math.log(2 * math.pi)
OUT = os.path.join(REV, 'results')


def data_file(kind, H):
    """E1 data set (written by code/experiments/e1_bracket_exact.py); a copy ships in <analyses>/data."""
    name = 'E1_%s_H%.2f_f%g.npz' % (kind, H, F)
    local = os.path.join(REV, 'data', name)
    return local if os.path.exists(local) else os.path.join(RESULTS, 'data', name)


def tmed(fun, rep=3):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); res = fun(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), res


def cg_bounds(K, Y, tau2, feats, checks, timing=False):
    """Preconditioned CG on Khat v = y (Khat = K + tau2 I), preconditioner Qhat = Gamma Gamma^T + tau2 I.
    Returns {k: (L, U)} with the best valid bounds after k iterations (arrays over the columns of Y)."""
    m, B = Y.shape
    lr = C.LowRank(feats.Gamma)
    ldQ = lr.logdet(tau2)
    pen = 0.5 * float(np.sum(np.log1p(feats.e2 / tau2)))
    nconst = 0.5 * m * LOG2PI
    q_sgpr = lr.quad(Y, tau2)                       # y^T Qhat^-1 y >= y^T Khat^-1 y   (v = 0)
    q_tr = lr.quad(Y, tau2 + feats.trR)             # y^T (Qhat + tr R I)^-1 y <= y^T Khat^-1 y
    Pinv = lambda Rr: lr.solve(Rr, tau2)
    Kh = lambda X: K @ X + tau2 * X
    X = np.zeros((m, B)); R = Y.copy(); Z = Pinv(R); P = Z.copy(); rz = np.einsum('ib,ib->b', R, Z)
    best_up, best_lo = q_sgpr.copy(), q_tr.copy()
    out, times = {}, {}
    k = 0; t0 = time.perf_counter()
    for target in checks:
        while k < target:
            AP = Kh(P)
            pAp = np.einsum('ib,ib->b', P, AP)
            ok = (pAp > 0) & (rz > 1e-300)
            alpha = np.where(ok, rz / np.where(ok, pAp, 1.0), 0.0)
            X += alpha * P; R -= alpha * AP
            Z = Pinv(R); rz_new = np.einsum('ib,ib->b', R, Z)
            beta = np.where(ok & (rz > 1e-300), rz_new / np.where(rz > 1e-300, rz, 1.0), 0.0)
            P = Z + beta * P; rz = np.where(ok, rz_new, rz)
            k += 1
        if target > 0:
            KX = Kh(X); Rt = Y - KX                     # explicit residual: the bound stays valid
            qlo = 2 * np.einsum('ib,ib->b', Y, X) - np.einsum('ib,ib->b', X, KX)
            qup = qlo + np.einsum('ib,ib->b', Rt, Pinv(Rt))
            best_lo = np.fmax(best_lo, qlo); best_up = np.fmin(best_up, qup)
        out[target] = (-0.5 * ldQ - pen - 0.5 * best_up - nconst, -0.5 * ldQ - 0.5 * best_lo - nconst)
        times[target] = time.perf_counter() - t0
    return (out, times) if timing else out


def main(kind, H, ranks):
    os.makedirs(OUT, exist_ok=True)
    tH = time.perf_counter()
    des, _ = make_design(kind, M_TRAIN, M_HOLD)
    dat = np.load(data_file(kind, H))
    Y = dat['Y'][:M_TRAIN]; tau = float(dat['tau']); tau2 = tau ** 2
    y1 = Y[:, :1]
    e4 = json.load(open(os.path.join(RESULTS, 'E4_%s_H%.2f.json' % (kind, H)), encoding='utf-8'))
    e4rows = {r['rank']: r['methods'] for r in e4['rows']}
    res = {'experiment': 'E13', 'kind': kind, 'H': H, 'tau': tau, 'm': M_TRAIN, 'ndata': Y.shape[1], 'cg_checks': list(CG_CHECK),
           'threads': 1, 'rows': []}
    # ---- exact reference: form K, factor, evaluate (time for one data vector)
    def formK():
        if kind == 'S':
            des._cache = {}
        return des.K(H)
    t_K, K = tmed(formK, rep=1 if kind == 'S' else 3)
    kd = np.diag(K).copy()
    t_chol, _ = tmed(lambda: C.exact_evidence(K, y1, tau2))
    ex = C.exact_evidence(K, Y, tau2)
    res['exact'] = {'time_K': t_K, 'time_factor_solve': t_chol, 'median': float(np.median(ex))}
    Nmax = 4 * (max(ranks) - 2)
    def moms():
        if kind == 'S':
            des._cache = {}
        return des.moments(H, Nmax)
    t_mom, Bm = tmed(moms, rep=1)
    nrm = des.norms(H)
    for r in ranks:
        row = {'rank': r}
        # ---- CovFourier
        n = r - 2
        t_bas, bas = tmed(lambda: C.CFBasis(H, n))
        t_mom_r = t_mom * (bas.Naux / Nmax) if kind != 'S' else t_mom
        t_proj, f = tmed(lambda: C.cf_features(des, bas, B=Bm, norms=nrm))
        t_majp, maj = tmed(lambda: C.CFMajorant(des, bas, f))
        t_br1, _ = tmed(lambda: C.bracket(f, y1, tau2, majorant=maj, working=False))
        br = C.bracket(f, Y, tau2, majorant=maj)
        row['CF'] = {'rho': f.trR / tau2, 'gap_L': qstats(ex - br['Ld']), 'gap_U': qstats(br['U'] - ex),
                     'width': qstats(br['U'] - br['Ld']), 'mid_err': qstats(np.abs(0.5 * (br['U'] + br['Ld']) - ex)),
                     'err_W': qstats(np.abs(br['W'] - ex)),
                     'viol': int(np.sum(br['Ld'] - ex > 1e-6 + 1e-9 * np.abs(ex)) + np.sum(ex - br['U'] > 1e-6 + 1e-9 * np.abs(ex))),
                     'time_setup': t_bas + t_mom_r + t_proj + t_majp, 'time_basis': t_bas, 'time_moments': t_mom_r,
                     'time_projection': t_proj, 'time_majorant_prep': t_majp, 'time_vector': t_br1}
        # ---- uniform inducing points, FITC
        z = np.arange(1, r + 1) / r
        t_ip, fi = tmed(lambda: C.ip_features(des, H, z, K_diag=kd))
        t_ib1, _ = tmed(lambda: C.bracket(fi, y1, tau2, working=False))
        bri = C.bracket(fi, Y, tau2)
        t_fitc1, _ = tmed(lambda: C.DiagLowRank(fi.Gamma, fi.e2 + tau2).quad(y1))
        row['IP'] = {'rho': fi.trR / tau2, 'gap_L': qstats(ex - bri['Ld']), 'gap_U': qstats(bri['U0'] - ex),
                     'width': qstats(bri['U0'] - bri['Ld']), 'mid_err': qstats(np.abs(0.5 * (bri['U0'] + bri['Ld']) - ex)),
                     'viol': int(np.sum(bri['Ld'] - ex > 1e-6 + 1e-9 * np.abs(ex)) + np.sum(ex - bri['U0'] > 1e-6 + 1e-9 * np.abs(ex))),
                     'time_setup': t_ip, 'time_vector': t_ib1, 'cond_Kuu': fi.info['cond_Kuu']}
        row['FITC'] = {'err': qstats(np.abs(bri['W'] - ex)), 'signed': qstats(bri['W'] - ex), 'time_setup': t_ip,
                       'time_vector': t_fitc1}
        # ---- optimised inducing points (pseudo-inputs stored by E4)
        if r in e4rows and 'IP-opt' in e4rows[r]:
            zo = np.asarray(e4rows[r]['IP-opt']['z'])
            t_ipo, fo = tmed(lambda: C.ip_features(des, H, zo, K_diag=kd))
            bro = C.bracket(fo, Y, tau2)
            row['IPopt'] = {'rho': fo.trR / tau2, 'gap_L': qstats(ex - bro['Ld']), 'gap_U': qstats(bro['U0'] - ex),
                            'width': qstats(bro['U0'] - bro['Ld']), 'mid_err': qstats(np.abs(0.5 * (bro['U0'] + bro['Ld']) - ex)),
                            'viol': int(np.sum(bro['Ld'] - ex > 1e-6 + 1e-9 * np.abs(ex)) + np.sum(ex - bro['U0'] > 1e-6 + 1e-9 * np.abs(ex))),
                            'time_optimise': e4rows[r]['IP-opt']['opt']['seconds'], 'time_setup': t_ipo,
                            'time_vector': t_ib1, 'opt': e4rows[r]['IP-opt']['opt']}
        # ---- CG bounds (full kernel products), with IP and with CF low-rank parts
        for name, ft in (('CG-IP', fi), ('CG-CF', f)):
            cb = cg_bounds(K, Y, tau2, ft, CG_CHECK)
            _, (cb1, tcg1) = tmed(lambda: cg_bounds(K, y1, tau2, ft, CG_CHECK, timing=True), rep=3)
            rec = {}
            for kk in CG_CHECK:
                Lk, Uk = cb[kk]
                rec[str(kk)] = {'gap_L': qstats(ex - Lk), 'gap_U': qstats(Uk - ex), 'width': qstats(Uk - Lk),
                                'mid_err': qstats(np.abs(0.5 * (Uk + Lk) - ex)),
                                'viol': int(np.sum(Lk - ex > 1e-6 + 1e-9 * np.abs(ex)) + np.sum(ex - Uk > 1e-6 + 1e-9 * np.abs(ex))),
                                'time_iterations': tcg1[kk]}
            row[name] = {'checks': rec, 'time_setup_K': t_K,
                         'time_setup_lowrank': (t_ip if name == 'CG-IP' else row['CF']['time_setup'])}
        res['rows'].append(row)
        print('%s H=%.2f r=%d | CF w %.3g (%.1fs) | IP w %.3g | CG-IP w50 %.3g | CG-CF w50 %.3g | FITC err %.3g' % (
            kind, H, r, row['CF']['width']['median'], row['CF']['time_setup'], row['IP']['width']['median'],
            row['CG-IP']['checks']['50']['width']['median'], row['CG-CF']['checks']['50']['width']['median'],
            row['FITC']['err']['median']), flush=True)
    res['seconds'] = time.perf_counter() - tH
    path = os.path.join(OUT, 'E13_%s_H%.2f.json' % (kind, H))
    with open(path + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    os.replace(path + '.tmp', path)


if __name__ == '__main__':
    kind = sys.argv[1]; H = float(sys.argv[2])
    ranks = tuple(int(x) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 else (16, 64, 256)
    with threadpool_limits(1):
        main(kind, H, ranks)
