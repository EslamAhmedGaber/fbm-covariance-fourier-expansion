"""Data of Figure 1: one data set, the evidence interval against the rank and the choice of H by progressive narrowing.

Data set 100 of E5 (windows, m = 2000, H = 0.75, tau = 0.03 sd).  (b) intervals at the true parameters for levels 8 ... 1016 of
one moment matrix (N = 1016) and for uniform inducing points of the same ranks; (c) Algorithm 2 on the 50 Hurst indices of E5
with the noise grid of E5b: at every level the bounds are profiled over scale and noise, intersected with those of the
previous levels, and candidates whose upper end lies below the largest lower end are dropped.
Usage: python idea.py part i n   then   python idea.py merge n
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, 'code'), os.path.join(ROOT, 'code', 'experiments')]
from common import C, np, make_design                                         # noqa: E402
import e5_learn_hurst as E5                                                   # noqa: E402
from cfgp import refine as R                                                  # noqa: E402
from fast_moments import moments_fast                                         # noqa: E402
from scipy.linalg import eigh                                                 # noqa: E402
from threadpoolctl import threadpool_limits                                   # noqa: E402

M, N, LEVELS = E5.M, 1016, (127, 254, 508, 1016)
TMP = os.environ.get('COVFOURIER_CACHE', os.path.join(HERE, 'cache'))
P = lambda ld, q: -0.5 * (ld + M * np.log(q / M) + M + M * math.log(2 * math.pi))


def data():
    des, _ = make_design('W', M)
    d = E5.gen_data(des)[0.75]
    return des, d['Y'][:, :1], d['tau']


def part(i, n):
    des, y, _ = data()
    zb = np.load(os.path.join(ROOT, 'results', 'raw', 'E5b_profiles.npz'))
    out = {}
    for g in range(i, len(E5.HGRID), n):
        H, kap = float(E5.HGRID[g]), zb['kap256'][g]
        fam = R.AllMoments(des, H, N, moments=moments_fast)
        w, V = eigh(des.K(H), check_finite=False)
        vy = (V.T @ y) ** 2
        row = [max(float(P(np.log(np.maximum(w, 0) + k).sum(), (vy[:, 0] / (np.maximum(w, 0) + k)).sum())) for k in kap)]
        for lv in LEVELS:
            lev = fam.level(lv)
            lam, Q = eigh(lev.Gamma.T @ lev.Gamma, check_finite=False)
            lam = np.maximum(lam, 0)
            gy = Q.T @ (lev.Gamma.T @ y)
            v = np.hstack([(y - lev.Gamma @ (Q @ (gy / (lam + k)[:, None]))) / k for k in kap])
            _, bup, _, _ = lev.residual(v)
            q = (y * v).sum(0)
            ld = np.array([(M - lv) * math.log(k) + np.log(lam + k).sum() for k in kap])
            L = P(ld, q) - 0.5 * np.array([np.log1p(lev.e2 / k).sum() for k in kap])
            U = P(ld, np.maximum(q - bup, q * q / (q + bup)))
            row += [float(L.max()), float(U.max())]
        out[f'{H:.2f}'] = row
        print(H, np.round(row, 3), flush=True)
    np.savez(os.path.join(TMP, f'idea_part{i}.npz'), **out)


def merge(n):
    des, y, tau = data()
    d = {}
    for i in range(n):
        d.update(np.load(os.path.join(TMP, f'idea_part{i}.npz')))
    A = np.array([d[f'{h:.2f}'] for h in E5.HGRID])
    ex, L, U = A[:, 0], A[:, 1::2], A[:, 2::2]
    alive, steps = np.ones(ex.size, bool), []
    lo, hi = np.full(ex.size, -np.inf), np.full(ex.size, np.inf)
    for j, lv in enumerate(LEVELS):
        lo[alive], hi[alive] = np.maximum(lo[alive], L[alive, j]), np.minimum(hi[alive], U[alive, j])
        alive &= hi >= lo.max()
        steps.append({'level': lv, 'alive': np.array(E5.HGRID)[alive].tolist(), 'L': lo.tolist(), 'U': hi.tolist()})
        print(lv, 'alive', steps[-1]['alive'])
    assert np.all(L <= ex[:, None] + 1e-6) and np.all(U >= ex[:, None] - 1e-6)
    H, tau2 = 0.75, tau ** 2
    fam = R.AllMoments(des, H, N, moments=moments_fast)
    K = des.K(H)
    exact = float(C.exact_evidence(K, y, tau2)[0])
    rows = []
    for lv in (8, 16, 32, 64, 127, 254, 508, 1016):
        r = R.evidence(fam.level(lv), tau2, y)
        f = C.ip_features(des, H, np.arange(1, lv + 1) / lv)
        b = C.bracket(f, y, tau2, working=False)
        rows.append({'D': lv, 'L': r['L'][0], 'U': r['U'][0], 'IP_L': b['Ld'][0], 'IP_U': b['U0'][0]})
        assert r['L'][0] <= exact + 1e-7 and exact <= r['U'][0] + 1e-7
        print(lv, r['L'][0] - exact, r['U'][0] - exact, b['Ld'][0] - exact, b['U0'][0] - exact)
    json.dump({'H_grid': [float(h) for h in E5.HGRID], 'exact_profile': ex.tolist(), 'steps': steps, 'exact': exact,
               'rank_rows': rows, 'a': des.a.tolist(), 'b': des.b.tolist(), 'y': y[:, 0].tolist(), 'tau': tau},
              open(os.path.join(HERE, 'results', 'idea.json'), 'w'))


if __name__ == '__main__':
    with threadpool_limits(int(os.environ.get('COVFOURIER_THREADS', '1'))):
        part(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == 'part' else merge(int(sys.argv[2]))
