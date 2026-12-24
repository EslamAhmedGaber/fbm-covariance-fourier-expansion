"""Single-thread times at m = 2000 and scaling to m = 32 000 (Tables 2 and S6), measured in one session.

Guard against a busy machine: before and after every timed block a fixed reference task (matrix product and Cholesky
factorisation that use no code of this package) is timed.  A block counts only if both reference times lie within 25 % of
the best reference time of the session; otherwise it is measured again.  Reported times are the best of the valid blocks.
Usage: python timing.py methods     m = 2000, all methods, five valid repetitions        -> results/timing_methods.json
       python timing.py scaling     m = 2000 ... 32 000, three repetitions (long runs once) -> results/timing_scaling.json
       python timing.py contain     intervals of the scaling study against dense Cholesky, m <= 8000 (not timed)
                                                                                       -> results/scaling_check.json
       python timing.py moments     direct Kummer formulas against the fast moments         -> results/timing_moments.json
"""
import json
import math
import os
import sys
import time

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault('COVFOURIER_PROJECT_ROOT', ROOT)
sys.path[:0] = [os.path.join(ROOT, 'code'), os.path.join(ROOT, 'code', 'experiments'),
                os.path.join(ROOT, 'additional_analyses', 'comparison', 'code')]
import numpy as np                                                            # noqa: E402
from scipy.linalg import cholesky, cho_solve                                  # noqa: E402
import e13b_scaling as S                                                      # noqa: E402
from cfgp import core as C, refine as R                                       # noqa: E402
import fast_moments as FM                                                     # noqa: E402

H, N, LOG2PI = 0.75, 1024, math.log(2 * math.pi)
OUT = os.path.join(HERE, 'results')


class CholeskyLowRank:
    """F F^T + c I through one product F^T F and one D x D Cholesky factor per value of c.

    It has the interface of core.LowRank, whose singular value decomposition serves many values of c but is slower for one.
    Every method below (CovFourier, inducing points, preconditioner of CG) uses this class, so that times compare methods."""

    def __init__(self, F):
        self.F, (self.m, self.r) = F, F.shape
        self.S, self.fac = F.T @ F, {}

    def _chol(self, c):
        if c not in self.fac:
            M = self.S.copy()
            M[np.diag_indices_from(M)] += c
            self.fac[c] = cholesky(M, lower=True, overwrite_a=True, check_finite=False)
        return self.fac[c], True

    def logdet(self, c):
        return (self.m - self.r) * math.log(c) + 2.0 * float(np.log(np.diag(self._chol(c)[0])).sum())

    def proj(self, Y):
        return self.F.T @ Y, Y

    def solve(self, Y, c, UYp=None):
        FY = self.F.T @ Y if UYp is None else UYp[0]
        return (Y - self.F @ cho_solve(self._chol(c), FY, check_finite=False)) / c

    def quad(self, Y, c, UYp=None):
        FY = self.F.T @ Y if UYp is None else UYp[0]
        return (np.einsum('ib,ib->b', Y, Y) - np.einsum('jb,jb->b', FY, cho_solve(self._chol(c), FY, check_finite=False))) / c


C.LowRank = CholeskyLowRank


class Guard:
    """Solver-independent busy-machine guard."""

    def __init__(self, limit=1.25):
        rng = np.random.default_rng(0)
        self.X, self.limit, self.best = rng.standard_normal((1400, 1400)), limit, math.inf
        self.rejected, self.accepted, self.log = 0, 0, []
        for _ in range(8):
            self.task()

    def task(self):
        t = time.perf_counter()
        A = self.X @ self.X.T
        A[np.diag_indices_from(A)] += 1e3
        cholesky(A, lower=True, overwrite_a=True, check_finite=False)
        t = time.perf_counter() - t
        self.best = min(self.best, t)
        return t

    def run(self, f, tries=6):
        """Time f() between two reference tasks; repeat while the machine is busy."""
        for k in range(tries):
            r0 = self.task()
            t = time.perf_counter()
            val = f()
            t = time.perf_counter() - t
            r1 = self.task()
            if max(r0, r1) <= self.limit * self.best:
                self.accepted += 1
                self.log.append(max(r0, r1) / self.best)
                return t, val
            self.rejected += 1
            time.sleep(2.0 + 4.0 * k)
        raise RuntimeError('machine too busy: reference task more than 25 % slower than its best time')

    def summary(self):
        return {'reference_best_s': self.best, 'accepted_blocks': self.accepted, 'rejected_blocks': self.rejected,
                'largest_accepted_drift': max(self.log) - 1 if self.log else None}


def width(L, U):
    return float(np.max(U) - np.max(L))


def enriched(des, nrm, y, tau2, D):
    FM.clear_caches()
    t0 = time.perf_counter()
    bs = C.CFBasis(H, D - 2)
    f = C.cf_features(des, bs, B=FM.moments_fast(des, H, bs.Naux, n_workers=1), norms=nrm)
    mj = C.CFMajorant(des, bs, f)
    t1 = time.perf_counter()
    b = C.bracket(f, y, tau2, majorant=mj, working=False)
    return t1 - t0, time.perf_counter() - t1, width(b['Ld'], b['U']), f


def all_moments(des, y, tau2, levels):
    """Setup, then one evaluation per level (features of all levels come from the same moments)."""
    FM.clear_caches()
    t0 = time.perf_counter()
    fam = R.AllMoments(des, H, max(levels), moments=lambda d, h, k: FM.moments_fast(d, h, k, n_workers=1))
    t1 = time.perf_counter()
    ev = []
    for n in levels:
        t = time.perf_counter()
        r = R.evidence(fam.level(n), tau2, y)
        ev.append((time.perf_counter() - t, width(r['L'], r['U'])))
    return t1 - t0, ev


def inducing(des, nrm, y, tau2, D):
    t0 = time.perf_counter()
    f = C.ip_features(des, H, np.arange(1, D + 1) / D, K_diag=nrm)
    t1 = time.perf_counter()
    b = C.bracket(f, y, tau2, working=False)
    t2 = time.perf_counter()
    dl = C.DiagLowRank(f.Gamma, f.e2 + tau2)
    _ = -0.5 * dl.logdet() - 0.5 * dl.quad(y)
    return t1 - t0, t2 - t1, time.perf_counter() - t2, width(b['Ld'], b['U0']), f


def dense(des, y, tau2):
    t0 = time.perf_counter()
    K = S.form_K_sym(des)
    t1 = time.perf_counter()
    A = K.copy() if des.m <= 2000 else K
    t2 = time.perf_counter()
    A[np.diag_indices_from(A)] += tau2
    Lc = cholesky(A, lower=True, overwrite_a=True, check_finite=False)
    al = cho_solve((Lc, True), y, check_finite=False)
    ex = -np.log(np.diag(Lc)).sum() - 0.5 * float((y * al).sum()) - 0.5 * des.m * LOG2PI
    return t1 - t0, time.perf_counter() - t2, ex, (K if des.m <= 2000 else None)


def low(best, key, v):
    best[key] = min(best.get(key, math.inf), v)


def methods(reps=5):
    d = np.load(os.path.join(ROOT, 'additional_analyses', 'comparison', 'data', 'E1_W_H0.75_f0.03.npz'))
    from common import make_design
    des, _ = make_design('W', 2000, 500)
    y, tau2, nrm = d['Y'][:2000, :1], float(d['tau']) ** 2, des.norms(H)
    G, best, w = Guard(), {}, {}
    for rep in range(reps):
        _, (a, b, ex, K) = G.run(lambda: dense(des, y, tau2))
        low(best, 'dense_K', a); low(best, 'dense_factor', b)
        for D in (64, 256):
            _, (a, b, w[f'CF_{D}'], f) = G.run(lambda: enriched(des, nrm, y, tau2, D))
            low(best, f'CF_{D}_setup', a); low(best, f'CF_{D}_eval', b)
            t, v = G.run(lambda: S.cg_run_fair(lambda X: K @ X, y, tau2, f, (3 if D == 64 else 1,)))
            low(best, f'CGCF_{D}_eval', t); w[f'CGCF_{D}'] = width(v[-1]['L'], v[-1]['U'])
        for D in (256, 1016):
            _, (a, ev) = G.run(lambda: all_moments(des, y, tau2, [D]))
            low(best, f'ALL_{D}_setup', a); low(best, f'ALL_{D}_eval', ev[0][0]); w[f'ALL_{D}'] = ev[0][1]
        for D in (64, 256, 1016):
            _, (a, b, c, w[f'IP_{D}'], f) = G.run(lambda: inducing(des, nrm, y, tau2, D))
            low(best, f'IP_{D}_setup', a); low(best, f'IP_{D}_eval', b); low(best, f'FITC_{D}_eval', c)
            t, v = G.run(lambda: S.cg_run_fair(lambda X: K @ X, y, tau2, f, ({64: 3, 256: 2, 1016: 2}[D],)))
            low(best, f'CGIP_{D}_eval', t); w[f'CGIP_{D}'] = width(v[-1]['L'], v[-1]['U'])
        print('rep', rep + 1, G.summary(), flush=True)
    out = {'m': 2000, 'H': H, 'exact': ex, 'times': best, 'width_first_data_set': w, 'guard': G.summary()}
    json.dump(out, open(os.path.join(OUT, 'timing_methods.json'), 'w'), indent=1)
    for k, v in best.items():
        print(f'{k:18s} {v:.4f}')
    print({k: float('%.4g' % v) for k, v in w.items()})


def scaling_data():
    """Nested prefixes of one design and one path: m, design, norms, noise, data."""
    import e6_scale as E6
    rng = np.random.default_rng(1313)
    mmax = S.MS[-1]
    c, w = rng.uniform(0.03, 0.97, mmax), rng.uniform(0.005, 0.06, mmax)
    a, b = np.clip(c - w / 2, 0, 1), np.clip(c + w / 2, 0, 1)
    g = E6.window_averages(E6.davies_harte_path(H, 1 << 21, rng), a, b)
    eps = rng.standard_normal(mmax)
    for m in S.MS:
        des = C.Boxes(a[:m], b[:m])
        nrm = des.norms(H)
        tau = S.F * math.sqrt(float(nrm.mean()))
        yield m, des, nrm, tau, (g[:m] + tau * eps[:m])[:, None]


def contain():
    """Signed distances of both ends of every interval of the scaling study from the dense log evidence."""
    rows = []
    for m, des, nrm, tau, y in scaling_data():
        if m > 8000:
            break
        tau2 = tau * tau
        ex = dense(des, y, tau2)[2]
        bs = C.CFBasis(H, 256)
        f = C.cf_features(des, bs, B=FM.moments_fast(des, H, bs.Naux, n_workers=1), norms=nrm)
        iv = {'CF_258': C.bracket(f, y, tau2, majorant=C.CFMajorant(des, bs, f), working=False)}
        iv['ALL_1024'] = R.evidence(R.AllMoments(des, H, N, moments=lambda d, h, k: FM.moments_fast(d, h, k, n_workers=1)).level(N), tau2, y)
        for D in (258, 1024):
            f = C.ip_features(des, H, np.arange(1, D + 1) / D, K_diag=nrm)
            b = C.bracket(f, y, tau2, working=False)
            iv[f'IP_{D}'] = {'L': b['Ld'], 'U': b['U0']}
            if D == 258:
                K = S.form_K_sym(des)
                iv['CGIP_258'] = S.cg_run_fair(lambda X: K @ X, y, tau2, f, (2,))[0]
                del K
        one = lambda v: float(np.max(v))
        rows.append({'m': m, 'exact': ex, **{k: [ex - one(v['Ld'] if 'Ld' in v else v['L']), one(v['U']) - ex] for k, v in iv.items()}})
        print(rows[-1], flush=True)
        assert all(min(v) > 0 for k, v in rows[-1].items() if isinstance(v, list))
    json.dump({'H': H, 'content': '[exact - L, U - exact] in nats', 'rows': rows}, open(os.path.join(OUT, 'scaling_check.json'), 'w'), indent=1)


def scaling(reps=3):
    G, rows = Guard(), []
    for m, des, nrm, tau, y in scaling_data():
        tau2 = tau * tau
        best, r = {}, {'m': m, 'tau': tau}
        for rep in range(reps):
            _, (s, e, r['width_CF_258'], _) = G.run(lambda: enriched(des, nrm, y, tau2, 258))
            low(best, 'CF_258', s + e)
            _, (s, ev) = G.run(lambda: all_moments(des, y, tau2, [N]))
            low(best, 'ALL_1024_setup', s); low(best, 'ALL_1024_eval', ev[0][0]); low(best, 'ALL_1024', s + ev[0][0])
            r['width_ALL_1024'] = ev[0][1]
            for D in (258, 1024):
                _, (s, e, _, r[f'width_IP_{D}'], f) = G.run(lambda: inducing(des, nrm, y, tau2, D))
                low(best, f'IP_{D}', s + e)
                if D == 258:
                    keep = f
            if m <= 8000:
                _, (k, fac, r['exact'], _) = G.run(lambda: dense(des, y, tau2))
                low(best, 'dense_K', k); low(best, 'dense_factor', fac); low(best, 'dense', k + fac)
        if m <= 16000:                                                         # two CG steps with stored K, IP preconditioner
            def cg():
                K = S.form_K_sym(des)
                return S.cg_run_fair(lambda X: K @ X, y, tau2, keep, (2,))[0]
        else:                                                                  # K needs 8.2 GB: rows recomputed
            def cg():
                return S.cg_run_fair(lambda X: S.kernel_matvec_sym_blocks(des, X), y, tau2, keep, (2,))[0]
        t, v = G.run(cg, tries=3)
        best['CGIP_258'] = t + best['IP_258']
        r['width_CGIP_258'] = v['U'] - v['L']
        r['times'] = best
        rows.append(r)
        json.dump({'H': H, 'rows': rows, 'guard': G.summary()}, open(os.path.join(OUT, 'timing_scaling.json'), 'w'), indent=1)
        print({k: (float('%.4g' % x) if not isinstance(x, dict) else {i: round(j, 3) for i, j in x.items()}) for k, x in r.items()}, flush=True)
    print(G.summary())


def moments(reps=3):
    """Direct Kummer formulas against the asymptotic-spectral moments (cold tables) on the same windows."""
    from common import make_design
    rng = np.random.default_rng(1313)
    c, w = rng.uniform(0.03, 0.97, S.MS[-1]), rng.uniform(0.005, 0.06, S.MS[-1])
    a, b = np.clip(c - w / 2, 0, 1)[:16000], np.clip(c + w / 2, 0, 1)[:16000]
    G, rows = Guard(), []

    def fast(des, n):
        FM.clear_caches()
        return FM.moments_fast(des, H, n, n_workers=1)

    for des, n in ((make_design('W', 2000, 500)[0], 1016), (C.Boxes(a, b), 1024)):
        best = {}
        for rep in range(reps):
            t, Bf = G.run(lambda: fast(des, n))
            low(best, 'fast_s', t)
            if rep == 0 or des.m <= 2000:
                t, Bd = G.run(lambda: des.moments(H, n))
                low(best, 'direct_s', t)
        rows.append({'m': int(des.m), 'N': n, **best, 'speedup': best['direct_s'] / best['fast_s'],
                     'max_abs_moment_diff': float(np.max(np.abs(Bd - Bf)))})
        print(rows[-1], flush=True)
    json.dump({'H': H, 'rows': rows, 'guard': G.summary()}, open(os.path.join(OUT, 'timing_moments.json'), 'w'), indent=1)


if __name__ == '__main__':
    {'methods': methods, 'scaling': scaling, 'contain': contain, 'moments': moments}[sys.argv[1]]()
