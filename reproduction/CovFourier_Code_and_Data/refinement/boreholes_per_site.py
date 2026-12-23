"""Per-site borehole model with continuous nuisance scales (Section 5.8): is the choice H = 1/2 an effect of the grid?

Model of E8: every site has its own history; sigma_T and sigma_g are shared, the noise of each site is profiled.
The site covariances in contrast space are formed from the closed-form Gram matrix (N = 8192 coefficients of each
contrast plus a quadratic), so the evidence below is exact for these integrands; rank 2048 intervals differ from it by less
than sigma_T^2 sum e^2 / sigma_e^2.  Scales: Nelder-Mead over (sigma_T, sigma_g) on the training half; site noise over a
continuous range [floor, 1] K, with floor = 0.003 K (protocol of E8) and 1e-4 K.  Held-out sites use the training scales and profile their own noise.
Usage: python boreholes_per_site.py H      (needs the cache written by boreholes_full_rank.py prepare)
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import boreholes_full_rank as B
from covfourier.gram import CosineGram

FLOORS = (0.003, 1e-4)                                                          # K, lower end of the site noise
LSE = None


def site_covariances(H):
    e = np.load(os.path.join(B.CACHE, 'contrasts.npz'))
    y, lam, c2, off, tr = e['y'], e['lam'], e['C'], e['off'], e['train']
    A = np.memmap(os.path.join(B.CACHE, 'contrast_coefficients.dat'), dtype=float, mode='r', shape=(y.size, B.N))
    G = B.gram_rows(CosineGram(H), B.N, B.N)
    QN = np.stack([B.poly_cos_moments(H, j, B.N) for j in (1, 2)], axis=1)
    P = np.array([[B.poly_poly(H, i, j) for j in (1, 2)] for i in (1, 2)])
    out, s = [], 0
    while s < off.size - 1:
        t = min(s + 60, off.size - 1)
        i0, i1 = off[s], off[t]
        a = np.array(A[i0:i1])
        Ga = a @ G
        for q in range(s, t):
            r = slice(off[q] - i0, off[q + 1] - i0)
            c = c2[off[q]:off[q + 1]]
            X = a[r] @ (QN @ c.T)
            K = Ga[r] @ a[r].T + X + X.T + c @ P @ c.T
            out.append((0.5 * (K + K.T), lam[off[q]:off[q + 1]], y[off[q]:off[q + 1]]))
        s = t
    return out, tr


def site_scores(sites, sT, sg):
    """max over the site noise of log N(y; 0, sT^2 K + sg^2 Lambda + se^2 I): grid start, then golden refinement."""
    val, noise = np.empty(len(sites)), np.empty(len(sites))
    for q, (K, lam, y) in enumerate(sites):
        S = sT * sT * K
        S[np.diag_indices_from(S)] += sg * sg * lam
        w, V = np.linalg.eigh(S)
        w, g = np.maximum(w, 0), (V.T @ y) ** 2

        def f(b):
            d = w[:, None] + np.exp(2 * np.atleast_1d(b))[None, :]
            return -0.5 * (np.log(d).sum(0) + (g[:, None] / d).sum(0) + y.size * B.L2PI)
        v = f(LSE)
        j = int(np.argmax(v))
        lo, hi = LSE[max(j - 1, 0)], LSE[min(j + 1, LSE.size - 1)]
        for _ in range(4):                                                     # nested grids: spacing / 8 each time
            b = np.linspace(lo, hi, 17)
            v = f(b)
            j = int(np.argmax(v))
            lo, hi = b[max(j - 1, 0)], b[min(j + 1, 16)]
        val[q], noise[q] = v[j], math.exp(b[j])
    return val, noise


def cached_covariances(H):
    f = os.path.join(B.CACHE, f'site_cov_H{H}.npz')
    if not os.path.exists(f):
        sites, tr = site_covariances(H)
        np.savez(f, K=np.concatenate([s[0].ravel() for s in sites]), lam=np.concatenate([s[1] for s in sites]),
                 y=np.concatenate([s[2] for s in sites]), n=np.array([s[2].size for s in sites]), tr=tr)
    d = np.load(f)
    o, o2 = np.r_[0, np.cumsum(d['n'])], np.r_[0, np.cumsum(d['n'] ** 2)]
    K, lam, y = d['K'], d['lam'], d['y']
    return [(K[o2[i]:o2[i + 1]].reshape(m, m), lam[o[i]:o[i + 1]], y[o[i]:o[i + 1]]) for i, m in enumerate(d['n'])], d['tr']


def main(H):
    out = {'H': H}
    for floor in FLOORS:
        out[str(floor)] = fit(H, floor)
    json.dump(out, open(os.path.join(B.OUT, f'per_site_H{H}.json'), 'w'), indent=1)


def fit(H, floor):
    global LSE
    LSE = np.linspace(math.log(floor), 0.0, 61 if floor > 1e-3 else 93)
    t0 = time.perf_counter()
    sites, tr = cached_covariances(H)
    train, test = [s for s, t in zip(sites, tr) if t], [s for s, t in zip(sites, tr) if not t]
    t1 = time.perf_counter()
    best, n = None, 0
    for x0 in ([math.log(4.0), math.log(0.012)], [math.log(40.0), math.log(0.012)]):
        r = minimize(lambda p: -site_scores(train, math.exp(p[0]), math.exp(p[1]))[0].sum(), x0, method='Nelder-Mead',
                     options=dict(xatol=2e-4, fatol=1e-4, maxiter=80, initial_simplex=[x0, [x0[0] + .5, x0[1]], [x0[0], x0[1] + .3]]))
        n += r.nfev
        if best is None or r.fun < best.fun:
            best = r
    sT, sg = np.exp(best.x)
    vtr, ntr = site_scores(train, sT, sg)
    vte, nte = site_scores(test, sT, sg)
    out = {'train': float(vtr.sum()), 'heldout': float(vte.sum()), 'sigma_T': float(sT), 'sigma_g': float(sg),
           'site_noise_median': float(np.median(ntr)), 'site_noise_min': float(min(ntr.min(), nte.min())),
           'sites_at_lower_noise_end': int(np.sum(ntr < 1.01 * floor) + np.sum(nte < 1.01 * floor)),
           'train_by_site': vtr.tolist(), 'heldout_by_site': vte.tolist(), 'n_evaluations': n,
           'sigma_T_profile': [[s, float(site_scores(train, s, sg)[0].sum())] for s in (2., 8., 32., 128., 512.)],
           'seconds': time.perf_counter() - t0}
    print(H, floor, {k: v for k, v in out.items() if 'by_site' not in k}, 'cov', round(t1 - t0, 1), flush=True)
    return out


if __name__ == '__main__':
    with threadpool_limits(int(os.environ.get('COVFOURIER_THREADS', '2'))):
        main(float(sys.argv[1]))
