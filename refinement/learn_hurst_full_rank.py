"""Learning H at rank N = 1016 (Section 5.5): the 300 data sets and the grids of E5, all moments used.

For every H on {0.50, ..., 0.99} the noise ratios of E5 with rho(H, kappa) <= 10 are kept; L*, U* (directional majorant at
every grid point) and the dense profile are evaluated on this set, and the enclosure of Corollary 4 is formed.
Usage: python learn_hurst_full_rank.py part i n     one of n interleaved parts of the H grid
       python learn_hurst_full_rank.py merge n
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, 'code'), os.path.join(ROOT, 'code', 'experiments')]
from common import C, np, make_design                                         # noqa: E402
import e5_learn_hurst as E5                                                   # noqa: E402
from cfgp import refine as R                                                  # noqa: E402
from fast_moments import moments_fast                                         # noqa: E402
from scipy.linalg import eigh                                                 # noqa: E402
from threadpoolctl import threadpool_limits                                   # noqa: E402

N, M, RHO_MAX = 1016, E5.M, 10.0
TMP = os.environ.get('COVFOURIER_CACHE', os.path.join(HERE, 'cache'))


def prof(ld, q):
    return -0.5 * (ld[:, None] + M * np.log(q / M) + M) - 0.5 * M * math.log(2 * math.pi)


def part(i, n):
    des, _ = make_design('W', M)
    data = E5.gen_data(des)
    Y = np.hstack([data[h]['Y'] for h in E5.HTRUE])
    out = {}
    for H in E5.HGRID[i::n]:
        t0 = time.perf_counter()
        H = float(H)
        K = des.K(H)
        lx, V = eigh(0.5 * (K + K.T), overwrite_a=True, check_finite=False)
        lx, VY = np.maximum(lx, 0), (V.T @ Y) ** 2
        lev = R.AllMoments(des, H, N, moments=moments_fast).level(N)
        trR = float(lev.e2.sum())
        kap = E5.KAP[E5.KAP >= trR / RHO_MAX]
        lam, Q = eigh(lev.Gamma.T @ lev.Gamma, check_finite=False)
        lam = np.maximum(lam, 1e-300)
        GY = Q.T @ (lev.Gamma.T @ Y)
        yy = (Y * Y).sum(0)
        L, U, X = [np.empty((kap.size, Y.shape[1])) for _ in range(3)]
        for j, k in enumerate(kap):
            q = (yy - ((GY ** 2) / (lam + k)[:, None]).sum(0)) / k
            ld = np.array([(M - N) * math.log(k) + np.log(lam + k).sum()])
            v = (Y - lev.Gamma @ (Q @ (GY / (lam + k)[:, None]))) / k
            _, bup, _, _ = lev.residual(v)
            fp = R.CR * R.EPS * (np.abs(Y) * np.abs(v)).sum(0)
            L[j] = prof(ld, (q + fp)[None])[0] - 0.5 * np.log1p(lev.e2 / k).sum()
            U[j] = prof(ld, np.maximum(q - bup, q * q / (q + bup))[None] - fp)[0]
            X[j] = prof(np.array([np.log(lx + k).sum()]), (VY / (lx + k)[:, None]).sum(0)[None])[0]
        tol = 1e-10 * np.abs(X)
        out[f'{H:.2f}'] = np.stack([L.max(0), U.max(0), X.max(0), kap[np.argmax(X, 0)]])
        bad = int(np.sum(L > X + tol) + np.sum(U < X - tol))
        out[f'{H:.2f}_info'] = np.array([bad, trR, kap[0], kap.size, np.median(U.max(0) - L.max(0))])
        print(f'H={H:.2f} violations={bad} trR={trR:.3e} nk={kap.size} width={np.median(U.max(0) - L.max(0)):.3e} '
              f'{time.perf_counter() - t0:.1f}s', flush=True)
    os.makedirs(TMP, exist_ok=True)
    np.savez(os.path.join(TMP, f'learn_part{i}.npz'), **out)


def merge(n):
    d = {}
    for i in range(n):
        d.update(np.load(os.path.join(TMP, f'learn_part{i}.npz')))
    Hg = np.array([float(h) for h in E5.HGRID])
    A = np.stack([d[f'{h:.2f}'] for h in Hg])                                  # (H, 4, data)
    info = np.stack([d[f'{h:.2f}_info'] for h in Hg])
    res = {'N': N, 'violations': int(info[:, 0].sum()), 'evaluations': int(info[:, 3].sum()) * 300, 'cells': []}
    for j, Ht in enumerate(E5.HTRUE):
        c = slice(100 * j, 100 * (j + 1))
        L, U, X = A[:, 0, c], A[:, 1, c], A[:, 2, c]
        E = U >= L.max(0)
        hx = Hg[np.argmax(X, 0)]
        hl = Hg[np.argmax(L, 0)]
        cover = [bool(E[np.argmax(X[:, b]), b]) for b in range(100)]
        size = E.sum(0)
        res['cells'].append({'H_true': Ht, 'coverage': float(np.mean(cover)), 'enclosure_size_median': float(np.median(size)),
                             'enclosure_size_max': int(size.max()), 'singletons': int(np.sum(size == 1)),
                             'L_maximiser_equals_exact': int(np.sum(hl == hx)), 'half_excluded': int(np.sum(~E[0])),
                             'exact_half_not_best': int(np.sum(hx > 0.5)), 'H_hat_median': float(np.median(hx)),
                             'H_hat_q05_q95': [float(np.quantile(hx, .05)), float(np.quantile(hx, .95))]})
        print(res['cells'][-1])
    res['median_width_by_H'] = info[:, 4].tolist()
    print('violations', res['violations'], 'of', res['evaluations'])
    json.dump(res, open(os.path.join(HERE, 'results', 'learn_hurst.json'), 'w'), indent=1)


if __name__ == '__main__':
    with threadpool_limits(int(os.environ.get('COVFOURIER_THREADS', '2'))):
        part(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == 'part' else merge(int(sys.argv[2]))
