"""Reference evidence in double-double arithmetic (about 32 digits), used to judge intervals narrower than the rounding of a
double-precision Cholesky factorisation.

matmul   products of double matrices, split into slices whose BLAS products are exact (Ozaki, Ogita, Oishi and Rump 2012)
evidence log N(y; 0, S) by a double-double Cholesky factorisation
"""
import math

import numpy as np


def two_sum(a, b):
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def two_prod(a, b):
    p = a * b
    t = 134217729.0 * a
    ah = t - (t - a)
    t = 134217729.0 * b
    bh = t - (t - b)
    al, bl = a - ah, b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def add(x, y):
    s, e = two_sum(x[0], y[0])
    t, f = two_sum(x[1], y[1])
    e = e + t
    s, e = s + e, e - ((s + e) - s)
    e = e + f
    return s + e, e - ((s + e) - s)


def mul(x, y):
    p, e = two_prod(x[0], y[0])
    e = e + (x[0] * y[1] + x[1] * y[0])
    return p + e, e - ((p + e) - p)


def neg(x):
    return -x[0], -x[1]


def div(x, y):
    q1 = x[0] / y[0]
    r = add(x, neg(mul((q1, np.zeros_like(q1)), y)))
    q2 = r[0] / y[0]
    r = add(r, neg(mul((q2, np.zeros_like(q2)), y)))
    q3 = r[0] / y[0]
    s, e = two_sum(q1, q2)
    return add((s, e), (q3, np.zeros_like(q3)))


def slices(A, axis, n, most=6):
    """A = sum of slices with few enough bits that products of slices over n terms are exact."""
    beta, out, A = math.ceil((53 + math.log2(max(n, 2))) / 2), [], np.array(A)
    for _ in range(most):
        mu = np.max(np.abs(A), axis=axis, keepdims=True)
        if not mu.any():
            break
        sg = np.where(mu > 0, 2.0 ** (np.ceil(np.log2(np.where(mu > 0, mu, 1))) + beta), 0)
        q = (A + sg) - sg
        out.append(q)
        A = A - q
    return out


def matmul(As, Bs, block=512):
    """Double-double product of (sum of As) and (sum of Bs), lists of double matrices."""
    n = As[0].shape[1]
    hi, lo = np.zeros((As[0].shape[0], Bs[0].shape[1])), np.zeros((As[0].shape[0], Bs[0].shape[1]))
    SA = [(k, s) for k0, A in enumerate(As) for k, s in enumerate(slices(A, 1, n), 2 * k0)]
    for j in range(0, hi.shape[1], block):
        sl = np.s_[:, j:j + block]
        SB = [(k, s) for k0, B in enumerate(Bs) for k, s in enumerate(slices(B[sl], 0, n), 2 * k0)]
        acc = hi[sl], lo[sl]
        for p, a in SA:
            for q, b in SB:
                if p + q <= 5:
                    acc = add(acc, (a @ b, np.zeros(acc[0].shape)))
        hi[sl], lo[sl] = acc
    return hi, lo


def evidence(S, y):
    """log N(y; 0, S) for S = (hi, lo)."""
    A, B = np.array(S[0]), np.array(S[1])
    z, m, logdet, quad = (np.array(y, float), np.zeros(len(y))), len(y), 0.0, (0.0, 0.0)
    for k in range(m):
        d = (A[k, k], B[k, k])
        assert d[0] > 0
        logdet += math.log(d[0]) + d[1] / d[0]
        zk = (z[0][k], z[1][k])
        quad = add(quad, div(mul(zk, zk), d))
        if k + 1 == m:
            break
        c = (A[k + 1:, k].copy(), B[k + 1:, k].copy())
        l = div(c, (np.full(m - k - 1, d[0]), np.full(m - k - 1, d[1])))
        u = mul((l[0][:, None], l[1][:, None]), (c[0][None], c[1][None]))
        A[k + 1:, k + 1:], B[k + 1:, k + 1:] = add((A[k + 1:, k + 1:], B[k + 1:, k + 1:]), neg(u))
        t = add((z[0][k + 1:], z[1][k + 1:]), neg(mul(l, zk)))
        z[0][k + 1:], z[1][k + 1:] = t
    return -0.5 * (logdet + float(quad[0]) + m * math.log(2 * math.pi))


def self_test():
    import mpmath as mp
    mp.mp.dps = 50
    g = np.random.default_rng(1)
    A, G = g.standard_normal((12, 40)) * 10.0 ** g.integers(-6, 3, (12, 40)), g.standard_normal((40, 40))
    G = G @ G.T
    h, l = matmul(matmul([A], [G]), [A.T])
    X = mp.matrix(A.tolist()) * mp.matrix(G.tolist()) * mp.matrix(A.T.tolist())
    err = max(abs(X[i, j] - mp.mpf(h[i, j]) - mp.mpf(l[i, j])) / mp.sqrt(abs(X[i, i] * X[j, j])) for i in range(12) for j in range(12))
    d = 1e-9 * np.ones(12)
    y = g.standard_normal(12)
    S = add((h, l), (np.diag(d), np.zeros((12, 12))))
    M = X + mp.diag([mp.mpf(v) for v in d])
    L = mp.cholesky((M + M.T) / 2)
    w = mp.lu_solve(M, mp.matrix(y.tolist()))
    ref = -(2 * sum(mp.log(L[i, i]) for i in range(12)) + sum(mp.mpf(y[i]) * w[i] for i in range(12)) + 12 * mp.log(2 * mp.pi)) / 2
    e = abs(float(ref - mp.mpf(evidence(S, y))) / float(ref))
    assert err < 1e-26 and e < 1e-14, (err, e)
    return float(err), e


if __name__ == '__main__':
    print('product error %.1e, evidence error %.1e' % self_test())
