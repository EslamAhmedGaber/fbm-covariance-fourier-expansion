"""Regression tests of the CovFourier engine against 50-digit covariances.

Every interval (cfgp.core.bracket and cfgp.refine.evidence at two ranks and one or two steps) must contain the log
evidence computed from the closed-form covariance with 50 significant digits.  The groups cover the failures found in the
audit of 22 December 2026: thin windows, very small noise (down to tau/sd = 3e-7; smaller values are rejected), duplicate and clustered designs, time and data units, changed
input arrays, restricted likelihood, prediction intervals and the sign rule.
Usage: python test_engine.py            all groups (about one minute)
       python test_engine.py units api  selected groups
"""
import math
import os
import sys
import time

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'code'))
import mpmath as mp                                                           # noqa: E402
import numpy as np                                                            # noqa: E402
from cfgp import core as C, refine as R                                       # noqa: E402
from fast_moments import moments_fast                                         # noqa: E402

mp.mp.dps = 50
RES, M = [], 24


def report(name, ok, info=''):
    RES.append(bool(ok))
    print(('ok    ' if ok else 'FAIL  ') + f'{name:64s} {info}', flush=True)


def covariance(des, H):
    h, m = mp.mpf(repr(H)), des.m
    K = mp.matrix(m, m)
    if des.kind == 'point':
        t = [mp.mpf(float(x)) for x in des.t]
        f = lambda i, j: (t[i] ** (2 * h) + t[j] ** (2 * h) - abs(t[i] - t[j]) ** (2 * h)) / 2
    else:
        a, b = [mp.mpf(float(x)) for x in des.a], [mp.mpf(float(x)) for x in des.b]
        g = lambda x: abs(x) ** (2 * h + 2) / ((2 * h + 1) * (2 * h + 2))
        A = [(b[i] ** (2 * h + 1) - a[i] ** (2 * h + 1)) / ((2 * h + 1) * (b[i] - a[i])) for i in range(m)]
        f = lambda i, j: (A[i] + A[j]) / 2 - (g(b[i] - a[j]) + g(a[i] - b[j]) - g(b[i] - b[j]) - g(a[i] - a[j])) \
            / (2 * (b[i] - a[i]) * (b[j] - a[j]))
    for i in range(m):
        for j in range(i, m):
            K[i, j] = K[j, i] = f(i, j)
    return K


def log_evidence(K, y, tau2, level=False):
    """50-digit log evidence; level=True gives the restricted likelihood with a constant mean."""
    m = K.rows
    A = K.copy()
    for i in range(m):
        A[i, i] += mp.mpf(float(tau2))
    L = mp.cholesky(A)

    def fwd(v):
        z = []
        for i in range(m):
            z.append((v[i] - mp.fsum(L[i, j] * z[j] for j in range(i))) / L[i, i])
        return z
    z = fwd([mp.mpf(float(v)) for v in y])
    val = -mp.fsum(mp.log(L[i, i]) for i in range(m)) - mp.fsum(v * v for v in z) / 2
    if not level:
        return val - m * mp.log(2 * mp.pi) / 2
    u = fwd([mp.mpf(1)] * m)
    uu, uz = mp.fsum(v * v for v in u), mp.fsum(a * b for a, b in zip(u, z))
    return val + uz ** 2 / uu / 2 - mp.log(uu / m) / 2 - (m - 1) * mp.log(2 * mp.pi) / 2


def draw(K, f, rng):
    m = K.rows
    Kd = np.array([[float(K[i, j]) for j in range(m)] for i in range(m)])
    tau2 = f * f * float(np.trace(Kd)) / m
    w, V = np.linalg.eigh(Kd)
    return V @ (np.sqrt(np.maximum(w, 0)) * rng.standard_normal(m)) + math.sqrt(tau2) * rng.standard_normal(m), tau2


def case(name, des, H, f, n=62, seed=0):
    rng = np.random.default_rng(seed)
    K = covariance(des, H)
    y, tau2 = draw(K, f, rng)
    ex = log_evidence(K, y, tau2)
    inside, w = [], []
    fam = R.AllMoments(des, H, n + 2, moments=moments_fast)
    for lev in (n // 4, n + 2):
        for steps in (1, 2):
            r = R.evidence(fam.level(lev), tau2, y, steps=steps)
            inside.append(r['L'][0] <= ex <= r['U'][0]); w.append(r['U'][0] - r['L'][0])
    bas = C.CFBasis(H, n // 4, T=des.T)
    ft = C.cf_features(des, bas, B=moments_fast(des, H, bas.Naux))
    b = C.bracket(ft, y, tau2, majorant=C.CFMajorant(des, bas, ft), working=False)
    inside += [b['L'][0] <= ex, b['Ld'][0] <= ex, ex <= b['U0'][0], ex <= b['U1'][0], ex <= b['U2'][0]]
    err = max(abs(float(K[i, i]) - v) / max(v, 1e-300) for i, v in enumerate(des.norms(H)))
    report(f'{name}, H={H}, tau/sd={f:g}', all(inside) and err < 1e-13,
           f'widths {w[0]:.1e} -> {w[-1]:.1e}, core {b["U"][0] - b["Ld"][0]:.1e}, variance error {err:.0e}')


def base(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(.03, .9, M), rng.uniform(.005, .06, M), rng.uniform(.01, 1, M)


def hurst():
    for s, H in enumerate((.5, .5001, .501, .75, .99, .999, .9999)):
        c, w, t = base(s)
        case('windows', C.Boxes(c, c + w), H, .03)
        case('points', C.Points(t), H, .03)


def noise():
    for s, f in enumerate((1e-3, 1e-4, 1e-5, 1e-6, 3e-7)):
        for H in (.75, .95):
            c, w, _ = base(20 + s)
            case('small noise, windows', C.Boxes(c, c + w), H, f, n=126)


def thin():
    for s, w0 in enumerate((1e-3, 1e-5, 1e-7, 1e-9, 1e-11)):
        c = base(40 + s)[0]
        case(f'thin windows w={w0:g}', C.Boxes(c, c + w0), .75, .03, n=126)
        case(f'thin windows w={w0:g}', C.Boxes(c, c + w0), .95, .001, n=126)


def degenerate():
    c, w, t = base(60)
    c[1::2], w[1::2] = c[::2], w[::2]
    case('duplicate windows', C.Boxes(c, c + w), .75, .03)
    case('duplicate windows', C.Boxes(c, c + w), .95, 1e-5, n=126)
    c, w, t = base(61)
    case('windows clustered at 0.5', C.Boxes(.5 + 1e-6 * c, .5 + 1e-6 * c + 1e-3 * w), .75, .03)
    case('windows clustered at 0', C.Boxes(1e-6 * c, 1e-6 * c + 1e-6 * w), .75, .03)
    a = np.r_[0, 0, c[2:]]
    case('windows from 0 and over [0, 1]', C.Boxes(a, np.r_[1., .5, a[2:] + .05]), .75, .03)
    case('points at 0 and at T', C.Points(np.r_[0., 1., t[2:]]), .75, .03)


def units():
    for s, T in enumerate((1e-6, 1e-3, 530., 1e3, 1e6)):
        for H in (.5, .75, .95):
            c, w, t = base(80 + s)
            case(f'T={T:g}, windows', C.Boxes(c * T, np.minimum((c + w) * T, T), T), H, .03)
            case(f'T={T:g}, points', C.Points(np.minimum(t * T, T), T), H, .03)
    # change of units: t -> T t multiplies K by T^{2H}; y and tau scale with it; the interval shifts by m log(scale)
    c, w, _ = base(99)
    rng = np.random.default_rng(5)
    y, H = rng.standard_normal(M), .75
    ref = None
    for T, s in ((1., 1.), (2. ** 20, 1.), (2. ** -20, 1.), (1., 1e-9), (1., 1e12)):
        q = s * T ** H
        r = R.evidence(R.AllMoments(C.Boxes(c * T, (c + w) * T, T), H, 64, moments=moments_fast).level(64), (.05 * T ** H) ** 2, y * T ** H)
        if s != 1.:                                                            # data in other units: Gamma scales
            r = None
            lev = R.AllMoments(C.Boxes(c, c + w), H, 64, moments=moments_fast).level(64)
            wb0 = R.evidence(lev, .05 ** 2, y)
            L, U = wb0['L'][0], wb0['U'][0]
        else:
            L, U = r['L'][0] + M * math.log(q), r['U'][0] + M * math.log(q)
        ref = ref or (L, U)
        report(f'same interval after rescaling, T=2^{math.log2(T):.0f}, data unit {s:g}',
               abs(L - ref[0]) + abs(U - ref[1]) < 1e-9 * abs(ref[0]), f'{abs(L - ref[0]):.1e} {abs(U - ref[1]):.1e}')


def api():
    c, w, t = base(100)
    a, b = c.copy(), c + w
    des = C.Boxes(a, b)
    before = des.norms(.75).copy()
    a[:], b[:] = 0., 1.
    report('designs keep their own copy of the input', np.array_equal(before, des.norms(.75)))
    for name, f in (('window ends reversed', lambda: C.Boxes([.5], [.4])), ('window outside [0, T]', lambda: C.Boxes([.5], [1.4])),
                    ('different lengths', lambda: C.Boxes([.1, .2], [.3])), ('time above T', lambda: C.Points([.1, 1.2])),
                    ('negative time', lambda: C.Points([-.1])), ('NaN time', lambda: C.Points([np.nan])),
                    ('no observations', lambda: C.Points([]))):
        try:
            f()
            report(f'rejected: {name}', False)
        except ValueError as e:
            report(f'rejected: {name}', True, str(e))
    lev = R.AllMoments(des, .75, 64, moments=moments_fast).level(64)
    for name, d, exc in (('zero noise', 0., ValueError), ('negative noise', -1., ValueError),
                         ('infinite noise', np.inf, ValueError),
                         ('noise below double precision', 1e-20, ValueError)):
        try:
            R.evidence(lev, d, np.ones(M))
            report(f'rejected: {name}', False)
        except exc as e:
            report(f'rejected: {name}', True, str(e)[:60])
    y = np.random.default_rng(1).standard_normal(M)
    yb = y.copy()
    ft = C.cf_features(des, C.CFBasis(.75, 16))
    try:
        C.bracket(ft, y, 1e-20)
        report('rejected by core.bracket: noise below double precision', False)
    except ValueError:
        report('rejected by core.bracket: noise below double precision', True)
    r1 = R.evidence(lev, .01, y, steps=2)
    report('data array not modified', np.array_equal(y, yb))
    r2 = R.evidence(lev, np.full(M, .01), np.c_[y, 2 * y], steps=2)
    report('one column and several columns agree', abs(r1['L'][0] - r2['L'][0]) + abs(r1['U'][0] - r2['U'][0]) < 1e-10)
    # nested levels: rho decreases, intersection of intervals is never empty
    fam = R.AllMoments(des, .75, 128, moments=moments_fast)
    v = [R.evidence(fam.level(n), .01, y) for n in (4, 8, 16, 32, 64, 128)]
    report('rho decreases with the level', all(p['rho'] > q['rho'] for p, q in zip(v, v[1:])))
    report('intervals of all levels intersect', max(q['L'][0] for q in v) <= min(q['U'][0] for q in v))
    full = fam.design.moments(.75, 128)
    report('fast and direct moments agree', np.max(np.abs(full - fam.B)) < 1e-12, f'{np.max(np.abs(full - fam.B)):.1e}')


def reml():
    for s, (H, f) in enumerate(((.5, .03), (.75, .03), (.95, 1e-3), (.75, 1e-5))):
        c, w, _ = base(120 + s)
        des = C.Boxes(c, c + w)
        K = covariance(des, H)
        y, tau2 = draw(K, f, np.random.default_rng(s))
        ex = log_evidence(K, y + 3., tau2, level=True)
        bas = C.CFBasis(H, 62)
        ft = C.cf_features(des, bas, B=moments_fast(des, H, bas.Naux))
        b = C.bracket(ft, y + 3., tau2, h=np.ones((M, 1)), reml=True, majorant=C.CFMajorant(des, bas, ft), working=False)
        report(f'restricted likelihood, H={H}, tau/sd={f:g}', b['Ld'][0] <= ex <= b['U'][0], f'width {b["U"][0] - b["Ld"][0]:.1e}')


def prediction():
    h = 6
    for s, (H, f) in enumerate(((.5, .07), (.75, .07), (.95, .01))):
        rng = np.random.default_rng(140 + s)
        a = np.sort(rng.uniform(0, .97, M))
        des = C.Boxes(a, np.minimum(1, a + rng.uniform(.005, .03, M)))
        K = covariance(des, H)
        y, tau2 = draw(K, f, rng)
        ex = log_evidence(K, y, tau2) - log_evidence(K[:M - h, :M - h], y[:M - h], tau2)
        fam = R.AllMoments(des, H, 256, moments=moments_fast)
        r = [R.conditional(fam, n, tau2, y, h, steps=k) for n in (16, 64, 256) for k in (1, 3)]
        report(f'predictive interval, H={H}', all(q['L'][0] <= ex <= q['U'][0] for q in r),
               'widths ' + ' '.join(f'{q["U"][0] - q["L"][0]:.1e}' for q in r))
    truth = np.array([3., -2., .01, 0.])

    def pairs(lev, idx):
        i = np.arange(4) if idx is None else idx
        return truth[i] - 10. / lev, truth[i] + 10. / lev
    sign, at, lo, hi = R.separate(pairs, (1, 4, 16, 64))
    report('sign rule: decided signs, levels and open cases', list(sign) == [1, -1, 0, 0] and list(at[:2]) == [4, 16]
           and np.all(lo <= truth) and np.all(hi >= truth), f'{sign} {at}')


GROUPS = dict(hurst=hurst, noise=noise, thin=thin, degenerate=degenerate, units=units, api=api, reml=reml, prediction=prediction)
if __name__ == '__main__':
    t0 = time.perf_counter()
    for g in sys.argv[1:] or GROUPS:
        GROUPS[g]()
    print(f'{len(RES)} tests, {RES.count(False)} failed, {time.perf_counter() - t0:.0f} s')
    sys.exit(0 if all(RES) else 1)
