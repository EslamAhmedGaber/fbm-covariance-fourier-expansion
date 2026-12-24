"""Rank D = N from the moments already computed (Proposition 2): interval widths against the alternatives at equal rank.

Designs, data sets and noise of the comparison study E13 (m = 2000, tau = 0.03 sd, 100 data sets, true parameters).
For every design kind (W windows, S heat kernels, P points) and H: enriched rank 256 of the paper, levels 254, 508 and
1016 of the same moment matrix (N = 1016), uniform inducing points and conjugate-gradient bounds at ranks 256 and 1016.
Usage: python all_moment_rank.py KIND H
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault('COVFOURIER_PROJECT_ROOT', ROOT)
sys.path[:0] = [os.path.join(ROOT, 'code'), os.path.join(ROOT, 'code', 'experiments'),
                os.path.join(ROOT, 'additional_analyses', 'comparison', 'code')]
from common import C, np, make_design                                         # noqa: E402
from e13_certified_comparison import cg_bounds, data_file                     # noqa: E402
from cfgp import refine as R                                                  # noqa: E402
from fast_moments import moments_fast                                         # noqa: E402
from threadpoolctl import threadpool_limits                                   # noqa: E402

N = 1016


def main(kind, H):
    t0 = time.perf_counter()
    des, _ = make_design(kind, 2000, 500)
    dat = np.load(data_file(kind, H))
    Y, tau2 = dat['Y'][:2000], float(dat['tau']) ** 2
    K = des.K(H)
    K = 0.5 * (K + K.T)
    ex = C.exact_evidence(K, Y, tau2)
    tol = 1e-10 * abs(ex)                                                      # rounding of the dense reference itself
    B = des.moments(H, N) if kind == 'S' else moments_fast(des, H, N)
    out = {'kind': kind, 'H': H, 'm': 2000, 'N': N, 'tau2': tau2, 'methods': {}, 'violations': 0}

    def add(name, L, U, rho, **kw):
        bad = int(np.sum(L > ex + tol) + np.sum(U < ex - tol))
        out['violations'] += bad
        out['methods'][name] = dict(width=float(np.median(U - L)), gap_L=float(np.median(ex - L)),
                                    gap_U=float(np.median(U - ex)), width_max=float(np.max(U - L)), rho=float(rho),
                                    violations=bad, **kw)

    bs = C.CFBasis(H, 254)
    f = C.cf_features(des, bs, B=B)
    b = C.bracket(f, Y, tau2, majorant=C.CFMajorant(des, bs, f), working=False)
    add('CF_enriched_256', b['Ld'], b['U'], b['rho'])
    if kind == 'S':                              # sampled integrands: every enriched rank uses the same samples
        for n in (510, 1014):
            bs = C.CFBasis(H, n)
            f = C.cf_features(des, bs, B=des.moments(H, bs.Naux))
            b = C.bracket(f, Y, tau2, majorant=C.CFMajorant(des, bs, f), working=False)
            add(f'CF_enriched_{n + 2}', b['Ld'], b['U'], b['rho'])
    fam = None if kind == 'S' else R.AllMoments(des, H, N, B=B)
    for n in () if kind == 'S' else (254, 508, 1016):
        for s in (1, 2):
            r = R.evidence(fam.level(n), tau2, Y, steps=s)
            add(f'CF_level_{n}_s{s}', r['L'], r['U'], r['rho'], fp=float(np.max(r['fp'])))
    for M in (256, 1016):
        fi = C.ip_features(des, H, np.arange(1, M + 1) / M, K_diag=np.diag(K).copy())
        b = C.bracket(fi, Y, tau2, working=False)
        add(f'IP_{M}', b['Ld'], b['U0'], b['rho'])
        for k, (L, U) in cg_bounds(K, Y, tau2, fi, (0, 1, 2, 5, 10, 20, 50)).items():
            if k:
                add(f'CGIP_{M}_k{k}', L, U, b['rho'])
    out['seconds'] = time.perf_counter() - t0
    json.dump(out, open(os.path.join(HERE, 'results', f'rank_{kind}_H{H}.json'), 'w'), indent=1)
    w = {k: float('%.4g' % v['width']) for k, v in out['methods'].items()}
    print(kind, H, 'violations', out['violations'], w, round(out['seconds'], 1), flush=True)


if __name__ == '__main__':
    with threadpool_limits(int(os.environ.get('COVFOURIER_THREADS', '1'))):
        main(sys.argv[1], float(sys.argv[2]))
