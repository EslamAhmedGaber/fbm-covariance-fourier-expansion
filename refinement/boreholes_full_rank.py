"""Joint 690-borehole model at rank 2048 (Section 5.8): exact evidence of six Hurst indices to a fraction of a nat.

Model (E14): y = T0_s + theta_s z + sigma_T I_H(f_{z,t_s}) + sigma_g W_s(z) + sigma_e eps, one common history B_H.
Work is done in the site-contrast space (flat priors on T0_s, theta_s), where the noise covariance is diagonal,
d_j = sigma_e^2 (1 + kappa lambda_j), kappa = (sigma_g/sigma_e)^2.  Steps:
  prepare   endpoint-corrected cosine coefficients (N = 8192) of all 36 434 contrasts; independent of H; cached on disk;
  H <h>     features of rank D = n + 2 = 2048, one eigendecomposition per kappa, continuous maximisation over
            (sigma_T, sigma_g, sigma_e), then L and U with the exact directional majorant at the reported points;
  all       both steps, two Hurst indices at a time.
Usage: python boreholes_full_rank.py all            (cache folder: environment variable COVFOURIER_CACHE)
"""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault('COVFOURIER_PROJECT_ROOT', ROOT)
sys.path[:0] = [os.path.join(ROOT, 'code'), os.path.join(ROOT, 'additional_analyses', 'application')]
CACHE = os.environ.get('COVFOURIER_CACHE', os.path.join(HERE, 'cache'))
OUT = os.path.join(HERE, 'results')
THREADS = int(os.environ.get('COVFOURIER_THREADS', '3'))

import numpy as np                                                            # noqa: E402
from scipy.linalg import eigh, solve_triangular, cho_factor, cho_solve        # noqa: E402
from scipy.optimize import minimize_scalar                                    # noqa: E402
from threadpoolctl import threadpool_limits                                   # noqa: E402
from covfourier.gram import poly_cos_moments, poly_poly                       # noqa: E402
from covfourier.batch import gram_rows, gram_matmat, _ParityKernel, _endpoint_weights, endpoint_corrected_dct  # noqa: E402
from cfgp import core as C                                                    # noqa: E402

N, NF, HS = 8192, 2046, (0.5, 0.55, 0.65, 0.75, 0.85, 0.95)
CAPS = [2.0 ** k for k in range(0, 16)]                                       # sigma_T in K on the unit time interval
EPS, CR, L2PI = np.finfo(float).eps, 32.0, math.log(2 * math.pi)


def prepare():
    import e14_joint_boreholes as E
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(CACHE, exist_ok=True)
    t0 = time.perf_counter()
    sites, tr = E.load_selected_sites()
    blocks = E.prepare_site_blocks(sites)
    off = np.cumsum([0] + [int(b['df']) for b in blocks])
    M = int(off[-1])
    w, u, win = _endpoint_weights(8), E._heat.midpoints(N), E._heat.Window(1500.0, 2030.0)
    A = np.memmap(os.path.join(CACHE, 'contrast_coefficients.dat'), dtype=float, mode='w+', shape=(M, N))
    c2 = np.empty((M, 2))

    def job(s):
        F = E._heat.borehole_values(sites[s]['z'], np.full(len(sites[s]['z']), sites[s]['t_log']), u, win)
        a, c, _ = endpoint_corrected_dct(F, 1.0, w, 8)
        A[off[s]:off[s + 1]] = (a @ blocks[s]['AU']).T
        c2[off[s]:off[s + 1]] = (c @ blocks[s]['AU']).T
    with threadpool_limits(1), ThreadPoolExecutor(4) as ex:
        list(ex.map(job, range(len(sites))))
    A.flush()
    np.savez(os.path.join(CACHE, 'contrasts.npz'), C=c2, lam=np.concatenate([b['evals'] for b in blocks]),
             y=np.concatenate([b['Uy'] for b in blocks]), off=off, train=np.asarray(tr, bool))
    print(f'contrast coefficients: {M} x {N} in {time.perf_counter() - t0:.1f} s', flush=True)


class Joint:
    def __init__(self, H, n=NF, n_sites=None):
        e = np.load(os.path.join(CACHE, 'contrasts.npz'))
        off = e['off'][:None if n_sites is None else n_sites + 1]
        tr = e['train'][:off.size - 1]
        M = int(off[-1])
        self.H, self.n, self.y, self.lam, self.C = H, n, e['y'][:M], e['lam'][:M], e['C'][:M]
        self.A = np.memmap(os.path.join(CACHE, 'contrast_coefficients.dat'), dtype=float, mode='r',
                           shape=(e['y'].size, N))[:M]
        t0 = time.perf_counter()
        bs = self.bs = C.CFBasis(H, n, Naux=N)
        self.QN = np.stack([poly_cos_moments(H, j, N) for j in (1, 2)], axis=1)
        self.P = np.array([[poly_poly(H, i, j) for j in (1, 2)] for i in (1, 2)])
        Gd = gram_matmat(bs.G, bs.dw, _ParityKernel(N))
        dq = bs.dw.T @ self.QN
        G = gram_rows(bs.G, N, N)
        F, nrm = np.empty((M, n + 2)), np.empty(M)
        for i in range(0, M, 3000):
            a, c = np.array(self.A[i:i + 3000]), self.C[i:i + 3000]
            b = a @ G
            Qc = c @ self.QN.T
            nrm[i:i + 3000] = np.einsum('ij,ij->i', a, b) + 2 * np.einsum('ij,ij->i', a, Qc) \
                + np.einsum('ij,ij->i', c, c @ self.P)
            F[i:i + 3000, :n] = solve_triangular(bs.L, (b[:, :n] + Qc[:, :n]).T, lower=True, check_finite=False).T
            F[i:i + 3000, n:] = a @ Gd + c @ dq.T
        self.Gram, self.F, self.nrm = G, F, nrm
        raw = nrm - np.einsum('ij,ij->i', F, F)
        self.sum_e2, self.min_e2 = float(raw.sum()), float(raw.min())
        self.e2 = np.maximum(raw, 0.0) + CR * EPS * nrm
        self.t_features = time.perf_counter() - t0
        sel = np.repeat(tr, np.diff(off))
        self.I = {'train': np.where(sel)[0], 'test': np.where(~sel)[0]}
        self.cache = {}

    def fac(self, k):
        """All quantities that depend on kappa only, for the training half and for all sites."""
        if k not in self.cache:
            u, S = 1 + k * self.lam, {}
            for nm, i in self.I.items():
                w = 1 / np.sqrt(u[i])
                Fs = self.F[i] * w[:, None]
                S[nm] = (Fs.T @ Fs, Fs.T @ (self.y[i] * w))
                del Fs
            A = {'train': S['train'][0], 'all': S['train'][0] + S['test'][0]}
            h = {'train': S['train'][1], 'all': S['train'][1] + S['test'][1]}
            out = {}
            for nm in ('all', 'train'):
                W, Q = eigh(A[nm], overwrite_a=True, check_finite=False)
                i = self.I['train'] if nm == 'train' else slice(None)
                out[nm] = (np.maximum(W, 0), Q.T @ h[nm], float((self.y[i] ** 2 / u[i]).sum()),
                           float(np.log(u[i]).sum()), self.e2[i] / u[i], self.y[i].size)
            self.cache[k] = out
        return self.cache[k]

    def lower(self, nm, k, sT, b):
        W, g, yy, lu, eu, m = self.fac(k)[nm]
        r = math.exp(2 * (math.log(sT) - b))
        q = (yy - float(np.sum(r * g * g / (1 + r * W)))) * math.exp(-2 * b)
        return -0.5 * (lu + 2 * b * m + float(np.log1p(r * W).sum()) + q + m * L2PI + float(np.log1p(r * eu).sum()))

    def best_se(self, nm, k, sT):
        r = minimize_scalar(lambda b: -self.lower(nm, k, sT, b), bounds=(math.log(.0030), math.log(.0090)),
                            method='bounded', options=dict(xatol=1e-6))
        return -r.fun, r.x

    def profile(self, nm, sT, rounds=4):
        """max over (sigma_g, sigma_e) at fixed sigma_T: parabolic search in log kappa on shared factorisations."""
        ks = sorted(self.cache)
        v = [self.best_se(nm, k, sT)[0] for k in ks]
        for _ in range(rounds):
            j = min(max(int(np.argmax(v)), 1), len(ks) - 2)
            x = np.log(ks[j - 1:j + 2])
            c = np.polyfit(x - x[1], np.array(v[j - 1:j + 2]) - v[j], 2)
            xn = x[1] - c[1] / (2 * c[0])
            if min(abs(xn - np.log(ks))) < 3e-3:
                break
            self.fac(math.exp(xn))
            ks = sorted(self.cache)
            v = [self.best_se(nm, q, sT)[0] for q in ks]
        j = int(np.argmax(v))
        return v[j], ks[j], self.best_se(nm, ks[j], sT)[1]

    def intervals(self, jobs):
        """L and U at given scales with the exact directional majorant (all jobs in one pass over the coefficients)."""
        y, F, bs, n = self.y, self.F, self.bs, self.n
        V, info = np.zeros((y.size, len(jobs))), []
        for q, (nm, _, (sT, k, b)) in enumerate(jobs):
            i = self.I['train'] if nm == 'train' else np.arange(y.size)
            d = (1 + k * self.lam[i]) * math.exp(2 * b)
            Fi = F[i]
            Fs = Fi / np.sqrt(d)[:, None]
            S = sT ** 2 * (Fs.T @ Fs)
            del Fs
            S[np.diag_indices_from(S)] += 1
            cf = cho_factor(S, lower=True, overwrite_a=True, check_finite=False)
            x = np.zeros(i.size)
            for _ in range(2):                                                # solve and one refinement
                r = (y[i] - d * x - sT ** 2 * (Fi @ (Fi.T @ x))) / d
                x = x + r - sT ** 2 * (Fi @ cho_solve(cf, Fi.T @ r)) / d
            V[i, q] = x
            rr = sT ** 2 * self.e2[i] / d
            z = sT * (Fi.T @ x)                                               # rounding allowance of the sums, as in cfgp.core
            fq = CR * EPS * (float(np.abs(y[i]) @ np.abs(x)) + float(d @ x ** 2)
                             + sT * float(np.linalg.norm(z)) * float(np.sqrt(self.nrm[i]) @ np.abs(x)))
            fd = CR * EPS * (float(np.abs(np.log(d)).sum()) + sT * math.sqrt((n + 2) * float((self.nrm[i] / d).sum())))
            info.append((float(np.log(d).sum() + 2 * np.log(np.diag(cf[0])).sum()), float(y[i] @ x),
                         float(np.log1p(rr).sum()), i.size, float(rr.sum()), 0.5 * fq + fd))
            del Fi
        al = np.zeros((N, len(jobs)))
        aa = al.copy()
        for i in range(0, y.size, 4000):
            a = np.array(self.A[i:i + 4000])
            al += a.T @ V[i:i + 4000]
            aa += np.abs(a).T @ np.abs(V[i:i + 4000])
        c, ca = self.C.T @ V, np.abs(self.C).T @ np.abs(V)
        GV = F.T @ V
        E = al - bs.dw @ GV[n:]
        E[:n] -= solve_triangular(bs.L.T, GV[:n], lower=False)
        cPc = (c * (self.P @ c)).sum(0)
        nr = (E * (self.Gram @ E)).sum(0) + 2 * (E * (self.QN @ c)).sum(0) + cPc
        sc = (aa * (self.Gram @ aa)).sum(0) + 2 * (aa * (self.QN @ ca)).sum(0) + (ca * (self.P @ ca)).sum(0)
        out = []
        for q, (nm, _, (sT, k, b)) in enumerate(jobs):
            ld, a, pen, m, rho, fp = info[q]
            bb = sT ** 2 * (math.sqrt(max(nr[q], 0) + CR * EPS * abs(cPc[q])) + CR * EPS * math.sqrt(sc[q])) ** 2
            qlo = max(a - bb, a * a / (a + bb))
            out.append(dict(sigma_T=float(sT), sigma_g=math.sqrt(k) * math.exp(b), sigma_e=math.exp(b),
                            L=-.5 * (ld + pen + a + m * L2PI) - fp, U=-.5 * (ld + qlo + m * L2PI) + fp, rho=rho, b=float(bb),
                            rounding=fp))
        return out


def run(H):
    t0 = time.perf_counter()
    with threadpool_limits(THREADS):
        J = Joint(H)
        print(f'H={H}: features {J.t_features:.1f} s, sum e^2 = {J.sum_e2:.3e}, min {J.min_e2:.1e}', flush=True)
        for k in np.exp(np.linspace(math.log(6), math.log(12), 4)):
            J.fac(float(k))
        curve, pts, free, searched = {}, {}, {}, {}
        for nm in ('train', 'all'):
            curve[nm] = [(sT, *J.profile(nm, sT)) for sT in CAPS]
            grid, v = list(CAPS), [c[1] for c in curve[nm]]
            while int(np.argmax(v)) == len(v) - 1 and grid[-1] < 2.0 ** 24:   # the free fit needs an interior maximum
                grid.append(2 * grid[-1])
                v.append(J.profile(nm, grid[-1])[0])
            j = int(np.argmax(v))
            free[nm] = 0 < j < len(grid) - 1
            searched[nm] = list(zip(grid, v))
            lo, hi = math.log(grid[max(j - 1, 0)]), math.log(grid[min(j + 1, len(grid) - 1)])
            r = minimize_scalar(lambda a: -max(J.best_se(nm, k, math.exp(a))[0] for k in J.cache), bounds=(lo, hi),
                                method='bounded', options=dict(xatol=1e-3))
            pts[nm, 'free'] = (math.exp(r.x), *J.profile(nm, math.exp(r.x))[1:])
            for c in (8.0, 32.0):
                i = CAPS.index(c)
                pts[nm, str(int(c))] = (c, curve[nm][i][2], curve[nm][i][3])
        labels = [(nm, c, p) for (nm, c), p in pts.items()] + [('all', c, pts['train', c]) for c in ('free', '8', '32')]
        labels += [('all', f'c{int(s)}', (s, k, b)) for s, _, k, b in curve['all']]
        res = J.intervals(labels)
    out = {'H': H, 'rank': J.n + 2, 'N': N, 'sum_e2': J.sum_e2, 'min_e2': J.min_e2, 'interior': free,
           't_features_s': J.t_features, 'n_factorisations': len(J.cache), 'caps_K': CAPS, 'searched': searched,
           'curve_train': [[c[0], c[1]] for c in curve['train']]}
    names = [f'{nm}_{c}' for nm, c, _ in labels[:6]] + ['joint_free', 'joint_8', 'joint_32']
    out.update(dict(zip(names, res[:9])))
    out['curve_all'] = [dict(r, cap=s) for s, r in zip(CAPS, res[9:])]
    for c in ('free', '8', '32'):
        t, j = out[f'train_{c}'], out[f'joint_{c}']
        out[f'heldout_{c}'] = {'L': j['L'] - t['U'], 'U': j['U'] - t['L']}
    out['seconds'] = time.perf_counter() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f'boreholes_H{H}.json'), 'w'), indent=1)
    for c in ('8', '32', 'free'):
        for nm in ('train', 'all', 'heldout'):
            r = out[f'{nm}_{c}']
            print(f"H={H} {nm:8s} {c:5s} L={r['L']:.4f} U={r['U']:.4f} width={r['U'] - r['L']:.2e} "
                  f"sT={r.get('sigma_T', 0):.4g} sg={r.get('sigma_g', 0):.5g} se={r.get('sigma_e', 0):.5g}", flush=True)
    print(f'H={H}: total {out["seconds"]:.0f} s, interior {free}', flush=True)


def evaluate(H):
    """Recompute every interval of results/boreholes_H*.json at the stored scales (no new fit)."""
    p = os.path.join(OUT, f'boreholes_H{H}.json')
    out = json.load(open(p))
    with threadpool_limits(THREADS):
        J = Joint(H)
        key = lambda r: (r['sigma_T'], (r['sigma_g'] / r['sigma_e']) ** 2, math.log(r['sigma_e']))
        names = [f'{a}_{c}' for a in ('train', 'all', 'joint') for c in ('free', '8', '32')]
        jobs = [('train' if q.startswith('train') else 'all', q, key(out[q])) for q in names]
        jobs += [('all', 'curve', key(r)) for r in out['curve_all']]
        res = J.intervals(jobs)
    change = max(max(abs(r['L'] - o['L']), abs(r['U'] - o['U'])) for r, o in zip(res, [out[q] for q in names] + out['curve_all']))
    out.update(dict(zip(names, res[:9])))
    out['curve_all'] = [dict(r, cap=o['cap']) for r, o in zip(res[9:], out['curve_all'])]
    for c in ('free', '8', '32'):
        t, j = out[f'train_{c}'], out[f'joint_{c}']
        out[f'heldout_{c}'] = {'L': j['L'] - t['U'], 'U': j['U'] - t['L']}
    json.dump(out, open(p, 'w'), indent=1)
    print(f'H={H}: largest change {change:.2e}, training width {res[0]["U"] - res[0]["L"]:.4f}, allowance {res[0]["rounding"]:.2e}', flush=True)


def main():
    if sys.argv[1] == 'evaluate':
        return evaluate(float(sys.argv[2]))
    if sys.argv[1] == 'prepare':
        return prepare()
    if sys.argv[1] == 'H':
        return run(float(sys.argv[2]))
    if not os.path.exists(os.path.join(CACHE, 'contrasts.npz')):
        prepare()
    todo, running = list(HS), []
    while todo or running:
        while todo and len(running) < 2:
            running.append(subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__), 'H', str(todo.pop(0))]))
        running[0].wait()
        assert running.pop(0).returncode == 0


if __name__ == '__main__':
    main()
