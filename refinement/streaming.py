"""One million window averages at rank 1024 with bounded memory (Section 5.6).

The paths, windows and noise are those of E6 (three data sets, prefixes of m = 16 000 ... 10^6).  All N = 1024 moments per
observation are used as features.  Nothing of size m x N is stored: the second pass recomputes the moments, uses
v = (y - B u)/tau^2 with u = L^{-T} w and Gamma^T v = w, and accumulates A^T v for the directional majorant.
Both passes run in blocks of 8000 observations.  Every block and the final step of every prefix are timed by the guard of
timing.py: a block is computed again if a reference task before or after it is more than 25 % slower than its best time.
One BLAS thread.  Usage: python streaming.py    -> results/streaming.json
"""
import json
import math
import os
import sys

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault('COVFOURIER_PROJECT_ROOT', ROOT)
sys.path[:0] = [HERE, os.path.join(ROOT, 'code'), os.path.join(ROOT, 'code', 'experiments')]
import numpy as np                                                            # noqa: E402
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular    # noqa: E402
from cfgp.core import Boxes, Lambda_J, EPS, CR, LOG2PI                        # noqa: E402
from covfourier.gram import CosineGram                                        # noqa: E402
import e6_scale as E6                                                         # noqa: E402
import fast_moments as FM                                                     # noqa: E402
from timing import Guard                                                      # noqa: E402

H, N, F, CHUNK, BLOCK, NDATA = 0.75, 1024, 0.03, 4000, 8000, 3
MS = (16000, 64000, 256000, 1000000)


def main():
    mmax = MS[-1]
    rng = np.random.default_rng(106)
    c, w = rng.uniform(0.03, 0.97, mmax), rng.uniform(0.005, 0.06, mmax)
    a, b = np.clip(c - w / 2, 0, 1), np.clip(c + w / 2, 0, 1)
    tau2 = F * F * float(np.mean(Boxes(a, b).norms(H)[:16000]))
    Y = np.empty((mmax, NDATA))
    for j in range(NDATA):
        Y[:, j] = E6.window_averages(E6.davies_harte_path(H, 1 << 21, np.random.default_rng(1060 + j)), a, b)
    Y += math.sqrt(tau2) * np.random.default_rng(1069).standard_normal(Y.shape)
    mem0 = E6.peak_memory_gib()
    des = lambda s, e: Boxes(a[s:e], b[s:e])
    out = {'H': H, 'N': N, 'tau2': tau2, 'rows': [], 'peak_before_GiB': mem0[0]}
    guard = Guard()

    def prepare():
        FM.clear_caches()
        G = CosineGram(H).dense(N)
        return G, cholesky(G, lower=True)

    def first(s0):                                                            # sums over one block of the first pass
        S, g, yy, tr, pen, n2 = np.zeros((N, N)), np.zeros((N, NDATA)), np.zeros(NDATA), 0.0, 0.0, 0.0
        for s in range(s0, s0 + BLOCK, CHUNK):
            e = s + CHUNK
            d = des(s, e)
            Gam = solve_triangular(L, FM.moments_fast(d, H, N, n_workers=1).T, lower=True, check_finite=False)
            nr = d.norms(H)
            e2 = np.maximum(nr - np.einsum('ij,ij->j', Gam, Gam), 0) + CR * EPS * nr
            S += Gam @ Gam.T
            g += Gam @ Y[s:e]
            yy += (Y[s:e] ** 2).sum(0)
            tr += float(e2.sum()); pen += float(np.log1p(e2 / tau2).sum()); n2 += float(nr.sum())
        return S, g, yy, tr, pen, n2

    def solve():
        M = S.copy()
        M[np.diag_indices_from(M)] += tau2
        cf = cho_factor(M, lower=True)
        x = cho_solve(cf, g)
        x += cho_solve(cf, g - tau2 * x - S @ x)
        return x, solve_triangular(L.T, x, lower=False), 2 * float(np.log(np.diag(cf[0])).sum())

    def second(s0):                                                           # recomputes the moments of one block
        al = np.zeros((N, NDATA))
        for i in range(s0, s0 + BLOCK, CHUNK):
            d = des(i, i + CHUNK)
            V[i:i + CHUNK] = (Y[i:i + CHUNK] - FM.moments_fast(d, H, N, n_workers=1) @ u) / tau2
            al += d.cosine(N).T @ V[i:i + CHUNK]
        return al

    def finish():
        E = al - u
        dm = des(0, m)
        l2, l2a = dm.l2_quad(V), dm.l2_quad(np.abs(V))
        kap = H * 2 ** (2 - 2 * H)
        head = np.sqrt(np.maximum((E * (G @ E)).sum(0), 0))
        tail = np.sqrt(Lambda_J(H, N) * (np.maximum(l2 - (al * al).sum(0), 0) + CR * EPS * np.sqrt(l2 * l2a)))
        bb = (head + tail + CR * EPS * np.sqrt(kap * l2a)) ** 2
        q = (yy - (g * x).sum(0)) / tau2
        fp = CR * EPS * ((np.abs(Y[:m]) * np.abs(V)).sum(0) + yy / tau2 + m * abs(math.log(tau2)) + math.sqrt(N * n2 / tau2))
        qlo = np.maximum(q - bb, q * q / (q + bb))
        c0 = (m - N) * math.log(tau2) + ld + m * LOG2PI
        return -0.5 * (c0 + q + pen + fp), -0.5 * (c0 + qlo - fp), -0.5 * (c0 + q / (1 + tr / tau2) - fp), fp

    pass1, (G, L) = guard.run(prepare)
    S, g, yy = np.zeros((N, N)), np.zeros((N, NDATA)), np.zeros(NDATA)
    tr = pen = n2 = 0.0
    for s in range(0, mmax, BLOCK):
        t, v = guard.run(lambda: first(s))
        pass1 += t
        S += v[0]; g += v[1]; yy += v[2]; tr += v[3]; pen += v[4]; n2 += v[5]
        m = s + BLOCK
        if m in MS:
            pass2, (x, u, ld) = guard.run(solve)
            al, V = np.zeros((N, NDATA)), np.empty((m, NDATA))
            for i in range(0, m, BLOCK):
                t, v = guard.run(lambda: second(i))
                pass2 += t
                al += v
            t, (Lo, Up, U0, fp) = guard.run(finish)
            pass2 += t
            out['rows'].append({'m': m, 'rho': tr / tau2, 'L': Lo.tolist(), 'U': Up.tolist(), 'width': (Up - Lo).tolist(),
                                'width_simple': (U0 - Lo).tolist(), 'rounding_allowance': (fp / 2).tolist(),
                                'pass1_s': pass1, 'pass2_s': pass2, 'total_s': pass1 + pass2, 'peak_GiB': E6.peak_memory_gib()[0]})
            out['guard'] = guard.summary()
            r = out['rows'][-1]
            print(m, 'rho %.3f' % r['rho'], 'width', np.round(r['width'], 4), 'fp %.1e' % max(r['rounding_allowance']),
                  'pass1 %.0f pass2 %.0f s' % (pass1, pass2), 'peak %.2f GiB' % r['peak_GiB'], out['guard'], flush=True)
            json.dump(out, open(os.path.join(HERE, 'results', 'streaming.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
