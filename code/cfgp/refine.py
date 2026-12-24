"""cfgp.refine -- evidence intervals that use every computed moment (Sections 3.3, 4.3-4.6 of the paper).

Notation.  K = Gamma Gamma^T + R is the covariance ordering of Corollary 1, the noise covariance is diag(d) with d > 0,
C = Gamma Gamma^T + diag(d) and K_d = K + diag(d) = C + R.

AllMoments      features of all levels n <= N from one m x N moment matrix: gamma = L_N^{-1} b.  The factor of the
                cosine Gram matrix is nested, so level n is the first n columns (no new moment is computed).
residual(X)     for each column x: bounds blo <= x^T R x <= bup, the product R x, and eta with |error of (R x)_i| <= e_i eta.
quadratic       qlo <= y^T K_d^{-1} y <= qup.  For every x,
                    2 x'y - x'K_d x  <=  y'K_d^{-1} y  <=  2 x'y - x'K_d x + r' C^{-1} r,   r = y - K_d x,
                evaluated at x = C^{-1} y and after `steps - 1` conjugate-gradient corrections preconditioned by C.
                Products with K_d use Gamma and residual(X) only; K is never formed.
evidence        [L, U] for log N(y; 0, K_d).
conditional     [L, U] for log p(z | y), z the last h observations: the determinant part involves h directions only.

Both inequalities for the quadratic form hold for every x, so errors made in solving for x are covered.  What remains is
the rounding of the sums themselves.  It is covered by explicit allowances proportional to the unit roundoff (constant
CR), added to every quantity that is formed by subtraction; `fp` returns their total effect on the interval.  The
allowances are a first-order rounding model checked against 50-digit arithmetic, not interval arithmetic.
"""
import math

import numpy as np
from scipy.linalg import cholesky, solve_triangular, cho_solve, qr

from covfourier.batch import gram_matmat, _ParityKernel
from covfourier.gram import CosineGram
from .core import Lambda_J, LOG2PI, EPS, CR, check_noise


def _col(Y):
    Y = np.asarray(Y, dtype=float)
    return Y[:, None] if Y.ndim == 1 else Y


class AllMoments:
    """Features of a design of points or windows at Hurst index H for every level n <= N (pure cosine space C_n)."""

    def __init__(self, design, H, N, moments=None, cosine=None, B=None, A=None):
        self.design, self.H, self.N, self.T = design, float(H), int(N), design.T
        self.G = CosineGram(self.H, self.T)
        self.ker = _ParityKernel(self.N)
        self.L = cholesky(self.G.dense(self.N), lower=True)
        if B is None:
            B = moments(design, self.H, self.N) if moments else design.moments(self.H, self.N)
        self.B = B                                                             # (m, N) covariance moments
        self.A = (cosine(self.N) if cosine else design.cosine(self.N)) if A is None else A   # (m, N) classical coefficients
        self.norm2 = design.norms(self.H)
        self.Gamma = solve_triangular(self.L, self.B.T, lower=True, check_finite=False).T
        self.Lam = Lambda_J(self.H, self.N, self.T)
        self.kap = self.H * 2 ** (2 - 2 * self.H) * self.T ** (2 * self.H - 1)  # ||f||_H^2 <= kap ||f||_{L2}^2

    def level(self, n, rows=None):
        return Level(self, n, rows)


class Level:
    """Level n of an AllMoments family, optionally restricted to a set of observations (prefix or index array)."""

    def __init__(self, fam, n, rows=None):
        self.f, self.n = fam, int(n)
        self.rows = slice(None) if rows is None else rows
        self.Gamma = fam.Gamma[self.rows, :self.n]
        self.design = fam.design if rows is None else fam.design.subset(np.arange(fam.design.m)[self.rows])
        self.norm2 = fam.norm2[self.rows]
        e2 = self.norm2 - np.einsum('ij,ij->i', self.Gamma, self.Gamma)
        self.e2 = np.maximum(e2, 0.0) + CR * EPS * self.norm2                    # allowance for the subtraction
        self.m = self.norm2.size

    def residual(self, X):
        """Returns blo, bup (bounds of x^T R x), P ~ R X and eta: |(R X - P)_i| <= e_i eta (column-wise)."""
        f, n = self.f, self.n
        X = _col(X)
        AX = f.A[self.rows].T @ X
        E = AX.copy()
        E[:n] -= solve_triangular(f.L[:n, :n].T, self.Gamma.T @ X, lower=False, check_finite=False)
        GE = gram_matmat(f.G, E, f.ker)
        l2 = self.design.l2_quad(X)
        l2a = self.design.l2_quad(np.abs(X))
        rnd = CR * EPS * np.sqrt(f.kap * l2a)                                    # rounding of the head in the H norm
        head = np.sqrt(np.maximum(np.einsum('kb,kb->b', E, GE), 0.0))
        t = np.maximum(l2 - np.einsum('kb,kb->b', AX, AX), 0.0) + CR * EPS * np.sqrt(l2 * l2a)
        tail = np.sqrt(f.Lam * t)
        bup = (head + tail + rnd) ** 2
        blo = np.maximum(head - tail - rnd, 0.0) ** 2
        P = f.B[self.rows] @ E - self.Gamma @ solve_triangular(f.L[:n, :n], GE[:n], lower=True, check_finite=False)
        return blo, bup, P, tail + rnd


class Woodbury:
    """C = Gamma Gamma^T + diag(d) through the D x D factor of I + Gamma^T diag(1/d) Gamma."""

    def __init__(self, Gamma, d):
        check_noise(d, np.einsum('ij,ij->i', Gamma, Gamma))
        self.F = Gamma
        self.d = np.broadcast_to(np.asarray(d, dtype=float), (Gamma.shape[0],))
        Fs = Gamma / np.sqrt(self.d)[:, None]
        S = Fs.T @ Fs
        S[np.diag_indices_from(S)] += 1.0
        try:
            self.Ls = cholesky(S, lower=True, check_finite=False)
        except np.linalg.LinAlgError:                                          # tiny noise: factor without squaring Gamma
            Rf = qr(np.vstack([Fs, np.eye(Fs.shape[1])]), mode='r', check_finite=False)[0][:Fs.shape[1]]
            self.Ls = (np.sign(np.diag(Rf))[:, None] * Rf).T

    def logdet(self):
        return float(np.sum(np.log(self.d))) + 2.0 * float(np.sum(np.log(np.diag(self.Ls))))

    def solve(self, Y):
        Yd = Y / self.d[:, None]
        X = Yd - (self.F @ cho_solve((self.Ls, True), self.F.T @ Yd, check_finite=False)) / self.d[:, None]
        r = Y - self.d[:, None] * X - self.F @ (self.F.T @ X)                    # one step of iterative refinement
        rd = r / self.d[:, None]
        return X + rd - (self.F @ cho_solve((self.Ls, True), self.F.T @ rd, check_finite=False)) / self.d[:, None]


def quadratic(lev, d, Y, steps=1, wb=None):
    """Bounds of y^T K_d^{-1} y for the columns of Y.  steps = number of trial vectors x."""
    Y = _col(Y)
    wb = wb or Woodbury(lev.Gamma, d)
    dv = wb.d[:, None]
    yn = np.sqrt((Y * Y).sum(0))
    re = math.sqrt(float(np.sum(lev.e2 / wb.d)))                                 # ||(e_i)||_{C^{-1}} <= sqrt(sum e_i^2/d_i)

    def bounds(X):
        blo, bup, P, eta = lev.residual(X)
        GX = lev.Gamma.T @ X
        yx, xCx = (Y * X).sum(0), (GX * GX).sum(0) + (dv * X * X).sum(0)
        ax = np.abs(X)
        # rounding: the three sums, and the perturbation of Gamma by errors of order EPS * norm
        fp = CR * EPS * ((np.abs(Y) * ax).sum(0) + xCx + np.sqrt((GX * GX).sum(0)) * (np.sqrt(lev.norm2) @ ax))
        lo = 2 * yx - xCx - bup - fp
        den = xCx + bup + fp
        ray = np.where(den > 0, np.maximum(yx - fp, 0.0) ** 2 / np.maximum(den, 1e-300), 0.0)
        r = Y - dv * X - lev.Gamma @ GX - P
        z = wb.solve(r)
        rCr = np.maximum((r * z).sum(0), 0.0)
        up = 2 * yx - xCx - blo + (np.sqrt(rCr) + eta * re) ** 2 + fp
        return np.maximum(lo, ray), up, r, z, rCr, fp, bup

    X = wb.solve(Y)
    a = np.maximum((Y * X).sum(0), 0.0)
    lo, up, r, z, rz, fp, b = bounds(X)
    up = np.minimum(up, a + fp + CR * EPS * yn * np.sqrt((X * X).sum(0)))         # y^T C^{-1} y, always an upper bound
    first = {'a': a, 'b': b, 'v2': (X * X).sum(0)}
    p = z.copy()
    for _ in range(steps - 1):
        _, _, P, _ = lev.residual(p)
        Kp = dv * p + lev.Gamma @ (lev.Gamma.T @ p) + P
        pKp = (p * Kp).sum(0)
        al = np.where(pKp > 0, rz / np.where(pKp > 0, pKp, 1.0), 0.0)
        X = X + al * p
        l2, u2, r, z, rzn, fp, _ = bounds(X)
        lo, up = np.maximum(lo, l2), np.minimum(up, u2)
        p = z + np.where(rz > 0, rzn / np.where(rz > 0, rz, 1.0), 0.0) * p
        rz = rzn
    return lo, up, dict(first, X=X, fp=fp)


def evidence(lev, d, Y, steps=1, wb=None):
    """Two-sided interval for log N(y; 0, K + diag(d)); dictionary with L, U and their parts."""
    Y = _col(Y)
    wb = wb or Woodbury(lev.Gamma, d)
    pen = float(np.sum(np.log1p(lev.e2 / wb.d)))
    ld = wb.logdet()
    fpd = CR * EPS * (abs(float(np.sum(np.log(wb.d)))) + math.sqrt(lev.n * float(np.sum(lev.norm2 / wb.d))))
    qlo, qup, info = quadratic(lev, d, Y, steps, wb)
    c = -0.5 * ld - 0.5 * lev.m * LOG2PI
    return {'L': c - 0.5 * pen - 0.5 * qup - fpd, 'U': c - 0.5 * qlo + fpd, 'det_width': 0.5 * pen,
            'quad_width': 0.5 * (qup - qlo), 'rho': float(np.sum(lev.e2 / wb.d)), 'fp': fpd + 0.5 * info['fp'],
            'a': info['a'], 'b': info['b'], 'logC': ld}


def conditional(fam, n, d, Y, h, steps=1):
    """Interval for log p(z | y): Y holds training observations followed by the h observations of z (rows)."""
    Y = _col(Y)
    m = Y.shape[0]
    nt = m - h
    d = np.broadcast_to(np.asarray(d, dtype=float), (m,))
    J, Tr = fam.level(n), fam.level(n, rows=slice(0, nt))
    wt = Woodbury(Tr.Gamma, d[:nt])
    Gz = J.Gamma[nt:]
    t = solve_triangular(wt.Ls, Gz.T, lower=True)                                 # posterior factor of the coordinates
    S = t.T @ t
    S[np.diag_indices_from(S)] += d[nt:]
    LS = cholesky(S, lower=True)
    W = Gz @ cho_solve((wt.Ls, True), Tr.Gamma.T / d[:nt][None, :])               # C_zy C_yy^{-1}
    U = solve_triangular(LS, np.hstack([-W, np.eye(h)]), lower=True).T            # m x h directions u_j
    _, bU, _, _ = J.residual(U)
    pen = float(np.sum(np.log1p(bU + CR * EPS * (np.abs(U) ** 2).T @ J.norm2)))
    ld = 2 * float(np.sum(np.log(np.diag(LS))))
    jl, ju, ij = quadratic(J, d, Y, steps)
    tl, tu, it = quadratic(Tr, d[:nt], Y[:nt], steps, wt)
    c = -0.5 * ld - 0.5 * h * LOG2PI
    fpd = CR * EPS * (abs(ld) + math.sqrt(n * float(np.sum(J.norm2 / d))))
    return {'L': c - 0.5 * pen - 0.5 * (ju - tl) - fpd, 'U': c - 0.5 * (jl - tu) + fpd, 'det_width': 0.5 * pen,
            'quad_width': 0.5 * (ju - jl + tu - tl), 'rho': float(np.sum(J.e2 / d)), 'aJ': ij['a']}


def separate(pairs, levels):
    """Progressive narrowing (Algorithm 2).  pairs: function level -> (lo, hi) arrays of a difference for the still open
    comparisons, called as pairs(level, open_index).  Returns sign (+1, -1, 0 = open), the deciding level and the
    intersected intervals."""
    lo = hi = sign = at = None
    for lev in levels:
        idx = np.arange(sign.size) if sign is not None else None
        idx = None if sign is None else idx[sign == 0]
        if idx is not None and idx.size == 0:
            break
        l, u = pairs(lev, idx)
        if sign is None:
            lo, hi = l.copy(), u.copy()
            sign = np.zeros(lo.size, int); at = np.zeros(lo.size, int); idx = np.arange(lo.size)
        else:
            lo[idx], hi[idx] = np.maximum(lo[idx], l), np.minimum(hi[idx], u)
        s = np.where(lo[idx] > 0, 1, np.where(hi[idx] < 0, -1, 0))
        at[idx[s != 0]] = lev
        sign[idx] = s
    return sign, at, lo, hi
