"""Camera rankings by progressive narrowing (Algorithm 2, Section 5.7): both Hurst candidates are bounded, K is never formed.

short   the 400 stored tracks of the camera study (200 training and 40 held-out exposures; paired_scores.npz);
long    400 new tracks of 4000 training and 40 held-out exposures on the same kind of irregular design.
One moment matrix per candidate (N = 504 for `short`, N = 1016 for `long`) serves all levels.  Dense references are used
only to check the intervals and the selected signs.
Usage: python camera_adaptive.py short|long
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'code'))
import numpy as np                                                            # noqa: E402
from scipy.linalg import cholesky, solve_triangular                           # noqa: E402
from threadpoolctl import threadpool_limits                                   # noqa: E402
from cfgp import core as C, refine as R                                       # noqa: E402
from fast_moments import moments_fast                                         # noqa: E402

TAU2, HS = 0.07 ** 2, (0.5, 0.75)


def reference(full, Y, h):
    out, nt = {}, full.m - h
    for H in HS:
        K = full.K(H)
        K[np.diag_indices_from(K)] += TAU2
        L = cholesky(K, lower=True, overwrite_a=True)                          # last h rows give the conditional law
        Z = solve_triangular(L, Y, lower=True)
        out[H] = -0.5 * ((Z[nt:] ** 2).sum(0) + 2 * np.log(np.diag(L)[nt:]).sum() + h * C.LOG2PI)
    return out


def load(case):
    if case == 'short':
        d = np.load(os.path.join(ROOT, 'additional_analyses', 'application', 'paired_scores.npz'))
        full, Y = C.Boxes(d['starts'], d['ends']), d['Y']
        return full, Y, 40, 504, {H: d[f'exact_{H}'] for H in HS}, d['brownian_innovations_scores']
    rng, m, h = np.random.default_rng(20261223), 4040, 40
    ends = np.cumsum(rng.uniform(0.8, 1.2, m))
    ends /= ends[-1]
    sp = np.diff(np.r_[0., ends])
    full = C.Boxes(ends - sp * rng.uniform(0.45, 0.85, m), ends)
    Y = []
    for H in HS:
        K = full.K(H)
        K[np.diag_indices_from(K)] += TAU2
        Y.append(cholesky(K, lower=True, overwrite_a=True) @ rng.standard_normal((m, 200)))
    Y = np.hstack(Y)
    ref = reference(full, Y, h)
    return full, Y, h, 1016, ref, ref[0.5]


def main(case):
    full, Y, h, N, ref, brown = load(case)
    delta = ref[0.75] - ref[0.5]
    fams = {H: R.AllMoments(full, H, N, moments=moments_fast) for H in HS}
    levels = [n for n in (32, 64, 128, 252, 504, 1016) if n <= N]
    out = {'case': case, 'm': full.m, 'heldout': h, 'N': N, 'levels': levels, 'tracks': int(Y.shape[1]),
           'median_abs_difference': float(np.median(abs(delta))), 'rows': []}
    for steps in (1, 4):
        iv = {}
        for n in levels:
            for H in HS:
                r = R.conditional(fams[H], n, TAU2, Y, h, steps=steps)
                assert np.all(r['L'] <= ref[H] + 1e-9 * abs(ref[H])) and np.all(r['U'] >= ref[H] - 1e-9 * abs(ref[H]))
                iv[n, H] = r

        def both(n, idx):
            lo, hi = iv[n, .75]['L'] - iv[n, .5]['U'], iv[n, .75]['U'] - iv[n, .5]['L']
            return (lo, hi) if idx is None else (lo[idx], hi[idx])

        def one(n, idx):
            lo, hi = iv[n, .75]['L'] - brown, iv[n, .75]['U'] - brown
            return (lo, hi) if idx is None else (lo[idx], hi[idx])
        for mode, f in (('both', both), ('exact_brownian', one)):
            sign, at, lo, hi = R.separate(f, levels)
            assert np.all((sign == 0) | (sign == np.sign(delta))) and np.all(lo <= delta + 1e-8) and np.all(hi >= delta - 1e-8)
            single = [int(np.sum((f(n, None)[0] > 0) | (f(n, None)[1] < 0))) for n in levels]
            out['rows'].append({'candidates': mode, 'steps': steps, 'resolved_at_level': single,
                                'resolved_cumulative': [int(np.sum((sign != 0) & (at <= n))) for n in levels],
                                'median_width': [float(np.median(f(n, None)[1] - f(n, None)[0])) for n in levels],
                                'open_max_abs_difference': float(np.max(abs(delta[sign == 0]), initial=0)),
                                'wrong_signs': int(np.sum((sign != 0) & (sign != np.sign(delta))))})
            print(case, mode, steps, out['rows'][-1], flush=True)
        if steps == 1:
            out['rho'] = {str(H): [iv[n, H]['rho'] for n in levels] for H in HS}
        np.savez_compressed(os.path.join(HERE, 'results', f'camera_{case}_s{steps}.npz'), delta=delta,
                            **{f'{b}_{n}': both(n, None)[j] for n in levels for j, b in enumerate(('lo', 'hi'))})
    json.dump(out, open(os.path.join(HERE, 'results', f'camera_{case}.json'), 'w'), indent=1)


if __name__ == '__main__':
    with threadpool_limits(int(os.environ.get('COVFOURIER_THREADS', '3'))):
        main(sys.argv[1])
