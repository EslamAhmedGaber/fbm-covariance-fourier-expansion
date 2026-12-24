"""Upgraded E13b: cost and interval width per candidate against m in {2000, 4000, 8000, 16000, 32000}.

Windows, H = 0.75, rank D = M = 258, tau = 0.03 sd, one BLAS thread.
Fair comparison improvements over the v1.4.0 script:
  - Dense K assembly exploits symmetry K = K^T (form_K_sym).
  - Memory-free CG matvec exploits symmetry K = K^T (kernel_matvec_sym_blocks).
  - CG accumulates KX += alpha * AP so k iterations require exactly k kernel matvecs (not k+1).
  - Stored-K CG is measured up to m = 16000 (2.0 GB); memory-free symmetrised CG is measured at
    m = 16000 and m = 32000 (where storing K alone needs 8.2 GB).
  - CovFourier uses the exact BLAS-3 asymptotic-spectral moments of fast_moments.py.
"""
import json
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
ADD = os.path.dirname(REV)
NR = os.environ.get('COVFOURIER_PROJECT_ROOT') or os.path.join(os.path.dirname(os.path.dirname(ADD)), 'baseline_v140', 'CovFourier_code_and_data')

sys.path.insert(0, os.path.join(NR, 'code'))
sys.path.insert(0, os.path.join(NR, 'code', 'experiments'))
from common import C, np                                          # noqa: E402
import e6_scale as E6                                             # noqa: E402
import fast_moments as FM                                         # noqa: E402
from scipy.linalg import cholesky, cho_solve                      # noqa: E402
from threadpoolctl import threadpool_limits                       # noqa: E402

H = 0.75
MS = (2000, 4000, 8000, 16000, 32000)
N_CF = 256
M_IP = 258
F = 0.03
CHECKS = (1, 2, 5, 10, 20, 30, 50)
CHECKS_BIG = (1, 2)
DENSE_MAX = 8000
STORED_K_MAX = 16000
BLOCK = 500
LOG2PI = math.log(2.0 * math.pi)
OUT = os.path.join(REV, 'results')


def form_K_sym(des, block=BLOCK):
    """Assemble symmetric covariance matrix K exploiting K = K^T."""
    m = des.m
    K = np.empty((m, m), dtype=np.float64, order='F')
    for s in range(0, m, block):
        se = min(s + block, m)
        ds = des.subset(np.arange(s, se))
        K[s:se, s:se] = ds.K(H)
        for t in range(se, m, block):
            te = min(t + block, m)
            dt = des.subset(np.arange(t, te))
            Kb = ds.K(H, other=dt)
            K[s:se, t:te] = Kb
            K[t:te, s:se] = Kb.T
    return K


def kernel_matvec_sym_blocks(des, X, block=BLOCK):
    """Memory-free symmetric matvec K @ X computing only upper-triangular blocks of K."""
    m = des.m
    out = np.zeros_like(X)
    for s in range(0, m, block):
        se = min(s + block, m)
        ds = des.subset(np.arange(s, se))
        # Diagonal block
        Kdd = ds.K(H)
        out[s:se] += Kdd @ X[s:se]
        # Off-diagonal upper blocks (mirrored cleanly!)
        for t in range(se, m, block):
            te = min(t + block, m)
            dt = des.subset(np.arange(t, te))
            Kb = ds.K(H, other=dt)
            out[s:se] += Kb @ X[t:te]
            out[t:te] += Kb.T @ X[s:se]
    return out


def cg_run_fair(matvec, y, tau2, feats, checks):
    """Fair CG bounds: accumulates KX += alpha * AP so k iterations use exactly k kernel matvecs."""
    m = y.shape[0]
    lr = C.LowRank(feats.Gamma)
    ldQ = lr.logdet(tau2)
    pen = 0.5 * float(np.sum(np.log1p(feats.e2 / tau2)))
    nconst = 0.5 * m * LOG2PI
    best_up = float(lr.quad(y, tau2)[0])
    best_lo = float(lr.quad(y, tau2 + feats.trR)[0])
    Pinv = lambda R: lr.solve(R, tau2)
    Kh = lambda X: matvec(X) + tau2 * X

    X = np.zeros_like(y)
    KX = np.zeros_like(y)
    R = y.copy()
    Z = Pinv(R)
    P = Z.copy()
    rz = float(np.sum(R * Z))
    rec = []
    k = 0
    t0 = time.perf_counter()
    for target in checks:
        while k < target:
            AP = Kh(P)
            pAp = float(np.sum(P * AP))
            if pAp <= 0.0:
                break
            alpha = rz / pAp
            X += alpha * P
            KX += alpha * AP
            R = y - KX
            Z = Pinv(R)
            rz_new = float(np.sum(R * Z))
            k += 1
            if rz_new > 1e-30:
                P = Z + (rz_new / rz) * P
            rz = rz_new
        qlo = 2.0 * float(np.sum(y * X)) - float(np.sum(X * KX))
        qup = qlo + float(np.sum(R * Z))
        best_lo = max(best_lo, qlo)
        best_up = min(best_up, qup)
        L = -0.5 * ldQ - pen - 0.5 * best_up - nconst
        U = -0.5 * ldQ - 0.5 * best_lo - nconst
        rec.append({'iterations': target, 'L': L, 'U': U, 'time_iterations': time.perf_counter() - t0})
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(1313)
    mmax = MS[-1]
    c = rng.uniform(0.03, 0.97, mmax)
    w = rng.uniform(0.005, 0.06, mmax)
    a = np.clip(c - w / 2, 0.0, 1.0)
    b = np.clip(c + w / 2, 0.0, 1.0)
    path = E6.davies_harte_path(H, 1 << 21, rng)
    g_all = E6.window_averages(path, a, b)
    eps = rng.standard_normal(mmax)
    res = {'experiment': 'E13b-fair', 'H': H, 'D_CF': N_CF + 2, 'M_IP': M_IP, 'f': F, 'threads': 1, 'rows': []}

    for m in MS:
        des = C.Boxes(a[:m], b[:m])
        nrm = des.norms(H)
        sd = float(np.sqrt(np.mean(nrm)))
        tau = F * sd
        tau2 = tau ** 2
        y = (g_all[:m] + tau * eps[:m])[:, None]
        row = {'m': m, 'tau': tau}

        # CovFourier (fast BLAS-3 moments, cold table)
        FM.clear_caches()
        t0 = time.perf_counter(); bs = C.CFBasis(H, N_CF); t_bas = time.perf_counter() - t0
        t0 = time.perf_counter(); Bm = FM.moments_fast(des, H, bs.Naux, n_workers=1); t_mom = time.perf_counter() - t0
        t0 = time.perf_counter(); f = C.cf_features(des, bs, B=Bm, norms=nrm); t_proj = time.perf_counter() - t0
        t0 = time.perf_counter(); maj = C.CFMajorant(des, bs, f); t_mp = time.perf_counter() - t0
        t0 = time.perf_counter(); br = C.bracket(f, y, tau2, majorant=maj, working=False); t_br = time.perf_counter() - t0
        del Bm
        row['CF'] = {
            'L': float(br['Ld'][0]), 'U': float(br['U'][0]), 'rho': f.trR / tau2,
            'time': t_bas + t_mom + t_proj + t_mp + t_br, 'time_moments': t_mom,
        }

        # Uniform inducing points
        z = np.arange(1, M_IP + 1, dtype=float) / M_IP
        t0 = time.perf_counter(); fi = C.ip_features(des, H, z, K_diag=nrm); bi = C.bracket(fi, y, tau2, working=False)
        row['IP'] = {'L': float(bi['Ld'][0]), 'U': float(bi['U0'][0]), 'rho': fi.trR / tau2, 'time': time.perf_counter() - t0}
        t_ipfeat = row['IP']['time']

        if m <= STORED_K_MAX:
            t0 = time.perf_counter(); K = form_K_sym(des); t_K = time.perf_counter() - t0
            cg = cg_run_fair(lambda X: K @ X, y, tau2, fi, CHECKS if m <= DENSE_MAX else (1, 2, 5, 10, 30))
            row['CG-IP'] = {'checks': cg, 'time_K': t_K, 'time_lowrank': t_ipfeat, 'stored_K': True}
            if m <= DENSE_MAX:
                t0 = time.perf_counter()
                K[np.diag_indices_from(K)] += tau2
                Lc = cholesky(K, lower=True, overwrite_a=True, check_finite=False)
                ld = 2.0 * float(np.sum(np.log(np.diag(Lc))))
                al = cho_solve((Lc, True), y, check_finite=False)
                ex = -0.5 * ld - 0.5 * float(np.sum(y * al)) - 0.5 * m * LOG2PI
                row['exact'] = {'value': ex, 'time_K': t_K, 'time_factor': time.perf_counter() - t0}
                del Lc
            else:
                row['exact'] = {'value': None, 'note': 'matrix needs %.1f GB; Cholesky omitted' % (8 * m * m / 1e9)}
            del K
        else:
            cg = cg_run_fair(lambda X: kernel_matvec_sym_blocks(des, X), y, tau2, fi, CHECKS_BIG)
            row['CG-IP'] = {'checks': cg, 'time_K': 0.0, 'time_lowrank': t_ipfeat, 'stored_K': False}
            row['exact'] = {'value': None, 'note': 'not run: the covariance matrix alone needs %.1f GB' % (8 * m * m / 1e9)}

        res['rows'].append(row)
        print('m=%d CF w %.3g (%.2fs) | IP w %.3g (%.2fs) | CG %s | exact %s' % (
            m, row['CF']['U'] - row['CF']['L'], row['CF']['time'],
            row['IP']['U'] - row['IP']['L'], row['IP']['time'],
            ['%d:%.3g' % (r['iterations'], r['U'] - r['L']) for r in row['CG-IP']['checks'][:4]],
            row['exact'].get('value')), flush=True)
        with open(os.path.join(OUT, 'E13b_scaling.json'), 'w', encoding='utf-8') as fh:
            json.dump(res, fh, indent=1)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
