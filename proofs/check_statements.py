"""Independent high-precision check of the statements of the paper and its supplement (mpmath, 40 digits).

Nothing from the package is imported.  The Gram matrix is rebuilt from its defining double integral, the covariances
from the fBm covariance, and every inequality is evaluated on random instances in 40-digit arithmetic.
Usage: python check_statements.py [part ...]      parts: ingredients spaces interval refined   (default: all)
"""
import json
import os
import random
import sys

import mpmath as mp

mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
EQ = mp.mpf(10) ** -28                     # at H = 1/2 and D = N the residual bound is an equality


def ok(name, cond, detail=''):
    OUT[name] = {'pass': bool(cond), 'detail': str(detail)}
    print(('PASS  ' if cond else 'FAIL  ') + name + ('   ' + str(detail) if detail != '' else ''), flush=True)


def solve(A, B):
    """A^{-1} B for a vector or a matrix right-hand side."""
    X = mp.matrix(B.rows, B.cols)
    for j in range(B.cols):
        X[:, j] = mp.lu_solve(A, B[:, j])
    return X


# ---------------------------------------------------------------- ingredients (T = 1 unless stated)
def M(a, x):
    return mp.hyp1f1(a, a + 1, 1j * x)


def h(k, t, T=1):
    return mp.sqrt(mp.mpf(1) / T) if k == 0 else mp.sqrt(mp.mpf(2) / T) * mp.cos(k * mp.pi * t / T)


def gram(H, N, T=1):
    """Closed form of the companion paper."""
    b = 2 * H - 1
    if b == 0:
        return mp.eye(N)
    C = 2 * H * mp.mpf(T) ** b
    m = [mp.mpc(1)] + [M(b, k * mp.pi) for k in range(1, N)]
    G = mp.zeros(N)
    G[0, 0] = mp.mpf(T) ** b
    for k in range(1, N):
        G[k, k] = C * (m[k].real - (1 - b) * m[k].imag / (k * mp.pi))
        if k % 2 == 0:
            G[0, k] = G[k, 0] = -mp.sqrt(2) * C * m[k].imag / (k * mp.pi)
        for l in range(k + 2, N, 2):
            G[k, l] = G[l, k] = 2 * C / mp.pi * (l * m[l].imag - k * m[k].imag) / (k * k - l * l)
    return G


def kernel_image(H, k, u, T=1):
    """int_0^T H(2H-1)|u-v|^{2H-2} h_k(v) dv in closed form through the Kummer function."""
    b, w = 2 * H - 1, k * mp.pi / T
    c = mp.sqrt(mp.mpf(1) / T) if k == 0 else mp.sqrt(mp.mpf(2) / T)
    return H * c * mp.re(mp.expjpi(k * u / mp.mpf(T)) * (u ** b * M(b, -w * u) + (T - u) ** b * M(b, w * (T - u))))


def RH(H, s, t):
    return (s ** (2 * H) + t ** (2 * H) - abs(s - t) ** (2 * H)) / 2


def moment_point(H, k, t, T=1):
    b, w = 2 * H - 1, k * mp.pi / T
    if k == 0:
        return mp.mpf(T) ** mp.mpf(-0.5) * RH(H, t, mp.mpf(T))
    s = mp.sqrt(mp.mpf(2) / T)
    P = s * mp.mpf(T) ** (b + 1) * M(b + 1, w * T).real / (b + 1)
    return H * (P + s * mp.re(mp.expj(w * t) * (t ** (b + 1) * M(b + 1, -w * t)
                - (T - t) ** (b + 1) * M(b + 1, w * (T - t))) / (b + 1)))


def moment_window(H, k, a, c, T=1):
    b, w = 2 * H - 1, k * mp.pi / T
    if k == 0:
        return mp.quad(lambda t: moment_point(H, 0, t, T), [a, c]) / (c - a)
    s = mp.sqrt(mp.mpf(2) / T)
    P = s * mp.mpf(T) ** (b + 1) * M(b + 1, w * T).real / (b + 1)

    def J(x):
        return mp.expj(w * x) * x ** (b + 2) * M(b + 2, -w * x) / (b + 2)

    def J2(x):
        return mp.expj(w * x) * (T - x) ** (b + 2) * M(b + 2, w * (T - x)) / (b + 2)
    return H * (P + s * mp.re((J(c) - J(a) + J2(c) - J2(a)) / ((b + 1) * (c - a))))


def cov_window(H, a, b, c, d):
    g = lambda x: abs(x) ** (2 * H + 2) / ((2 * H + 1) * (2 * H + 2))
    A = lambda p, q: (q ** (2 * H + 1) - p ** (2 * H + 1)) / ((2 * H + 1) * (q - p))
    return (A(a, b) + A(c, d)) / 2 - (g(b - c) + g(a - d) - g(b - d) - g(a - c)) / (2 * (b - a) * (d - c))


def ingredients():
    worst = 0
    for H in (mp.mpf('0.55'), mp.mpf('0.75'), mp.mpf('0.95')):
        G = gram(H, 8)
        for k, l in ((0, 0), (0, 2), (1, 1), (1, 3), (2, 6), (5, 7), (7, 7), (1, 2), (0, 3)):
            q = mp.quad(lambda u: h(l, u) * kernel_image(H, k, u), [0, mp.mpf(1) / 4, mp.mpf(1) / 2, mp.mpf(3) / 4, 1])
            worst = max(worst, abs(q - G[k, l]))
    ok('cosine Gram closed form against its integral', worst < mp.mpf(10) ** -18, mp.nstr(worst, 3))
    worst = 0
    for H in (mp.mpf('0.5'), mp.mpf('0.55'), mp.mpf('0.75'), mp.mpf('0.95')):
        for T in (1, mp.mpf('2.5')):
            for k in (1, 2, 7):
                t, a, b = T * mp.mpf('0.37'), T * mp.mpf('0.2'), T * mp.mpf('0.63')

                def dR(u, c):                                                  # d/du R_H(c, u)
                    return H * (u ** (2 * H - 1) + mp.sign(c - u) * abs(c - u) ** (2 * H - 1))
                q = mp.quad(lambda u: h(k, u, T) * dR(u, t), [0, t, T])
                worst = max(worst, abs(q - moment_point(H, k, t, T)))
                qa = mp.quad(lambda c: moment_point(H, k, c, T), [a, b]) / (b - a)
                worst = max(worst, abs(qa - moment_window(H, k, a, b, T)))
    ok('Proposition 1: point and window moments', worst < mp.mpf(10) ** -14, mp.nstr(worst, 3))
    worst = 0
    for H in (mp.mpf('0.5'), mp.mpf('0.7'), mp.mpf('0.95')):
        a, b, c, d = mp.mpf('0.1'), mp.mpf('0.35'), mp.mpf('0.5'), mp.mpf('0.8')
        q = mp.quad(lambda s: mp.quad(lambda t: RH(H, s, t), [c, d]), [a, b]) / ((b - a) * (d - c))
        worst = max(worst, abs(q - cov_window(H, a, b, c, d)))
        n2 = (b ** (2 * H + 1) - a ** (2 * H + 1)) / ((2 * H + 1) * (b - a)) - (b - a) ** (2 * H) / ((2 * H + 1) * (2 * H + 2))
        worst = max(worst, abs(n2 - cov_window(H, a, b, a, b)))
    ok('window covariance and norm', worst < mp.mpf(10) ** -25, mp.nstr(worst, 3))
    for H in (mp.mpf('0.501'), mp.mpf('0.75'), mp.mpf('0.99')):
        n = 24
        G, cs = gram(H, n), mp.gamma(2 * H + 1) * mp.sin(mp.pi * H)
        w = [cs * (k * mp.pi) ** (1 - 2 * H) for k in range(1, n)]
        S = mp.zeros(n - 1)
        Gp = mp.zeros(n - 1)
        for i in range(n - 1):
            for j in range(n - 1):
                s = mp.sqrt(w[i] * w[j])
                Gp[i, j] = G[i + 1, j + 1] / s
                S[i, j] = (G[i + 1, j + 1] - G[i + 1, 0] * G[0, j + 1] / G[0, 0]) / s
        lo, hi = min(mp.eigsy(S, eigvals_only=True)), max(mp.eigsy(Gp, eigvals_only=True))
        ok(f'Proposition S1: spectrum in [1/2, 1], H = {H}', lo >= mp.mpf(1) / 2 and hi <= 1, (mp.nstr(lo, 8), mp.nstr(hi, 8)))
    H, T = mp.mpf('0.7'), mp.mpf('3')
    f = lambda u: H * (u ** (2 * H - 1) + (T - u) ** (2 * H - 1))
    ok('Schur constant H 2^{2-2H} T^{2H-1}', abs(max(f(T * i / 200) for i in range(201)) - H * 2 ** (2 - 2 * H) * T ** (2 * H - 1)) < mp.mpf(10) ** -30)
    for H in (mp.mpf('0.55'), mp.mpf('0.9')):
        cs, t, n = mp.gamma(2 * H + 1) * mp.sin(mp.pi * H), mp.mpf('0.3141'), 4000
        tail = 2 * cs * mp.pi ** (-1 - 2 * H) * (mp.zeta(1 + 2 * H, n) / 2
               - mp.re(mp.nsum(lambda k: k ** (-1 - 2 * H) * mp.cos(2 * k * mp.pi * t), [n, 12000])) / 2)
        r = tail / (cs * mp.mpf(n) ** (-2 * H) / (2 * H * mp.pi ** (1 + 2 * H)))
        ok(f'Corollary 2: point-value tail constant, H = {H}', abs(r - 1) < 2e-3, mp.nstr(r, 8))


# ---------------------------------------------------------------- finite instances in 40 digits
class Inst:
    """m windows, cosine moments of order N, exact covariance; levels n <= N."""

    def __init__(self, H, m, N, seed, noise):
        r = random.Random(seed)
        self.H, self.m, self.N = H, m, N
        self.w = [(mp.mpf(r.uniform(.02, .7)), mp.mpf(r.uniform(.03, .3))) for _ in range(m)]
        self.w = [(a, a + d) for a, d in self.w]
        self.K = mp.matrix(m, m)
        for i in range(m):
            for j in range(i, m):
                self.K[i, j] = self.K[j, i] = cov_window(H, *self.w[i], *self.w[j])
        self.B = mp.matrix(m, N)
        self.A = mp.matrix(m, N)
        for i, (a, b) in enumerate(self.w):
            for k in range(N):
                self.B[i, k] = moment_window(H, k, a, b)
                w = k * mp.pi
                self.A[i, k] = (a + b) / 2 if k == 0 else mp.sqrt(2) * (mp.cos(w * a) - mp.cos(w * b)) / ((b - a) * w * w)
        self.G = gram(H, N)
        self.L = mp.cholesky(self.G)
        self.Gam = (solve(self.L, self.B.T)).T
        self.y = mp.matrix([mp.mpf(r.gauss(0, 1)) for _ in range(m)])
        self.d = [mp.mpf(noise) * mp.mpf(r.uniform(.3, 1.7)) for _ in range(m)]
        self.lam = mp.gamma(2 * H + 1) * mp.sin(mp.pi * H) * (N * mp.pi) ** (1 - 2 * H)
        self.r = r

    def level(self, n):
        G = self.Gam[:, :n]
        return G, self.K - G * G.T

    def l2(self, x):
        """||sum x_i F_i||^2 in L2 (piecewise linear function, exact)."""
        p = sorted({mp.mpf(0), mp.mpf(1)} | {e for w in self.w for e in w})
        F = lambda t: mp.fsum(x[i] * (1 if t <= a else (0 if t >= b else (b - t) / (b - a))) for i, (a, b) in enumerate(self.w))
        return mp.fsum((q - s) * (F(s) ** 2 + F(s) * F(q) + F(q) ** 2) / 3 for s, q in zip(p, p[1:]))

    def residual(self, n, x):
        """Theorem 3: head, tail, product and the bound e_i sqrt(tail), without using K."""
        G, _ = self.level(n)
        ax = self.A.T * x
        E = ax.copy()
        c = solve(self.L[:n, :n].T, G.T * x)
        for k in range(n):
            E[k] -= c[k]
        GE = self.G * E
        head = mp.sqrt(max((E.T * GE)[0], 0))
        tail = mp.sqrt(self.lam * max(self.l2(x) - (ax.T * ax)[0], 0))
        P = self.B * E - G * solve(self.L[:n, :n], GE[:n, 0])
        return head, tail, P


def psd(A, tol=mp.mpf(10) ** -30):
    return min(mp.eigsy((A + A.T) / 2, eigvals_only=True)) >= -tol


def logdet(A):
    L = mp.cholesky(A)
    return 2 * mp.fsum(mp.log(L[i, i]) for i in range(A.rows))


def dot(a, b):
    return (a.T * b)[0]


INST = [(mp.mpf(H), 7, 16, s, nz) for s, (H, nz) in enumerate([('0.5', '0.02'), ('0.55', '0.005'), ('0.75', '0.001'),
                                                              ('0.75', '0.05'), ('0.95', '0.0001')])]


def spaces():
    e = mp.mpf(10) ** -25
    for a in INST:
        I = Inst(*a)
        R = {n: I.level(n)[1] for n in (4, 9, 16)}
        ok(f'Corollary 1: R psd, |R_il| <= e_i e_l, H = {mp.nstr(I.H, 3)}', all(psd(r) for r in R.values()) and all(
            abs(R[9][i, l]) <= mp.sqrt(R[9][i, i] * R[9][l, l]) + e for i in range(I.m) for l in range(I.m)))
        # intermediate space C_4 + span{S_N t, S_N t^2}
        q = mp.matrix(16, 2)
        for k in range(16):
            for j in (1, 2):
                q[k, j - 1] = mp.quad(lambda t: t ** j * h(k, t), mp.linspace(0, 1, 9))
        E = mp.matrix(16, 6)
        for k in range(4):
            E[k, k] = 1
        E[:, 4], E[:, 5] = q[:, 0], q[:, 1]
        BE = I.B * E
        Rv = I.K - BE * solve(E.T * I.G * E, BE.T)
        ok(f'Proposition 2: R_N <= R_(n,N) <= R_n, H = {mp.nstr(I.H, 3)}', psd(Rv - R[16]) and psd(R[4] - Rv) and psd(R[9] - R[16]))
        D = mp.diag(I.d)
        C = {n: I.K - R[n] + D for n in R}
        ld = [logdet(C[n]) for n in (4, 9, 16)]
        qd = [dot(I.y, solve(C[n], I.y)) for n in (4, 9, 16)]
        ok(f'Proposition 2: monotone determinant, quadratic form and trace, H = {mp.nstr(I.H, 3)}',
           ld[0] <= ld[1] <= ld[2] <= logdet(I.K + D) and qd[0] >= qd[1] >= qd[2] >= dot(I.y, solve(I.K + D, I.y)))


def interval():
    for a in INST:
        I = Inst(*a)
        t2 = I.d[0]
        for n in (4, 12):
            G, R = I.level(n)
            e2 = [R[i, i] for i in range(I.m)]
            tag = f'H = {mp.nstr(I.H, 3)}, D = {n}'
            for nm, D in (('homoscedastic', mp.eye(I.m) * t2), ('diagonal noise', mp.diag(I.d))):
                C, Kt = G * G.T + D, I.K + D
                lam = mp.fsum(mp.log(1 + e2[i] / D[i, i]) for i in range(I.m))
                gap = logdet(Kt) - logdet(C)
                v = solve(C, I.y)
                q, a_, b_ = dot(I.y, solve(Kt, I.y)), dot(I.y, v), dot(v, R * v)
                hd, tl, _ = I.residual(n, v)
                ray = a_ ** 2 / (a_ + (hd + tl) ** 2)
                ok(f'Theorem 2, both entries of q ({nm}), {tag}',
                   0 <= gap <= lam and b_ <= (hd + tl) ** 2 and max(a_ - (hd + tl) ** 2, ray) <= q <= a_ and ray >= a_ - (hd + tl) ** 2)
                if nm == 'homoscedastic':
                    tr = mp.fsum(e2)
                    ok(f'Theorem 2, trace term, {tag}', dot(I.y, solve(C + tr * mp.eye(I.m), I.y)) <= q)
                    # restricted likelihood with two regressors
                    X = mp.matrix(I.m, 2)
                    for i in range(I.m):
                        X[i, 0], X[i, 1] = 1, I.w[i][0]
                    P = lambda S: mp.inverse(S) - mp.inverse(S) * X * mp.inverse(X.T * mp.inverse(S) * X) * X.T * mp.inverse(S)
                    ell = lambda S: -(logdet(S) + logdet(X.T * mp.inverse(S) * X) - logdet(X.T * X)) / 2
                    PC, PK = P(C), P(Kt)
                    pv = PC * I.y
                    dd = ell(C) - ell(Kt)
                    ok(f'Theorem 2, restricted likelihood, {tag}', 0 <= 2 * dd <= lam and
                       dot(I.y, PC * I.y) - dot(pv, R * pv) <= dot(I.y, PK * I.y) <= dot(I.y, PC * I.y))
                    rho = tr / t2
                    kl = (mp.fsum((mp.inverse(C) * Kt)[i, i] for i in range(I.m)) - I.m - gap) / 2
                    ok(f'Corollary 3(b): KL + rho/2 <= rho, {tag}', kl + rho / 2 <= rho)
                    # Corollary 3(c): posterior means
                    S = mp.inverse(mp.eye(n) + G.T * G / t2)
                    mq = S * G.T * I.y / t2
                    Rt = R + t2 * mp.eye(I.m)
                    Sp = mp.inverse(mp.eye(n) + G.T * mp.inverse(Rt) * G)
                    mpst = Sp * G.T * mp.inverse(Rt) * I.y
                    lT = (gap * -1 - q + a_) / 2 + tr / (2 * t2)               # ell - L_T
                    klq = (mp.fsum((mp.inverse(Sp) * S)[i, i] for i in range(n)) - n + logdet(Sp) - logdet(S)
                           + dot(mq - mpst, mp.inverse(Sp) * (mq - mpst))) / 2
                    g = mp.matrix([mp.mpf(I.r.gauss(0, 1)) for _ in range(n)])
                    sg = mp.sqrt(dot(g, mp.inverse(mp.eye(n) + G.T * G / (t2 + tr)) * g))
                    ok(f'Corollary 3(c): posterior divergence and means, {tag}', klq <= lT and abs(dot(g, mq - mpst)) <= sg * mp.sqrt(2 * lT))
                    # Proposition S3
                    SQ = mp.diag([t2 + x for x in e2])
                    kls = (mp.fsum((mp.inverse(SQ) * Rt)[i, i] for i in range(I.m)) - I.m + logdet(SQ) - logdet(Rt)) / 2
                    ok(f'Proposition S3(a), {tag}', kls <= rho ** 2 * (1 + rho) / 4)


def refined():
    for a in INST:
        I = Inst(*a)
        D = mp.diag(I.d)
        Kt = I.K + D
        for n in (4, 10, 16):
            G, R = I.level(n)
            C, tag = G * G.T + D, f'H = {mp.nstr(I.H, 3)}, D = {n}'
            rho = mp.fsum(R[i, i] / I.d[i] for i in range(I.m))
            q = dot(I.y, solve(Kt, I.y))
            good, xs = True, [solve(C, I.y), mp.matrix([mp.mpf(I.r.gauss(0, 3)) for _ in range(I.m)])]
            xs.append(xs[0] + (I.y - Kt * xs[0]) * mp.mpf('0.7'))
            width = []
            for x in xs:
                hd, tl, P = I.residual(n, x)
                Rx = R * x
                good &= all(abs(Rx[i] - P[i]) <= mp.sqrt(abs(R[i, i])) * tl + mp.mpf(10) ** -25 for i in range(I.m))
                bup, blo = (hd + tl) ** 2, max(hd - tl, 0) ** 2
                good &= blo - EQ * (1 + bup) <= dot(x, Rx) <= bup + EQ * (1 + bup)
                xCx = dot(x, C * x)
                rh = I.y - C * x - P
                up = 2 * dot(x, I.y) - xCx - blo + (mp.sqrt(dot(rh, solve(C, rh))) + tl * mp.sqrt(rho)) ** 2
                lo = 2 * dot(x, I.y) - xCx - bup
                good &= lo - EQ * (1 + abs(up)) <= q <= up + EQ * (1 + abs(up))
                width.append(up - lo)
            ok(f'Theorem 3: residual product and two-sided quadratic form, {tag}', good, 'width ' + mp.nstr(width[0], 3))
            nt = 4
            hh = I.m - nt
            Cy, Cz, Czy = C[:nt, :nt], C[nt:, nt:], C[nt:, :nt]
            W = Czy * mp.inverse(Cy)
            SC = Cz - W * Czy.T
            Ky, Kz, Kzy = Kt[:nt, :nt], Kt[nt:, nt:], Kt[nt:, :nt]
            SK = Kz - Kzy * mp.inverse(Ky) * Kzy.T
            Wt = mp.matrix(hh, I.m)
            Wt[:, :nt] = -W
            for j in range(hh):
                Wt[j, nt + j] = 1
            U = mp.inverse(mp.cholesky(SC)) * Wt
            gap = logdet(SK) - logdet(SC)
            bnd = mp.fsum(mp.log(1 + dot(U[j, :].T, R * U[j, :].T)) for j in range(hh))
            allj = mp.fsum(mp.log(1 + R[i, i] / I.d[i]) for i in range(I.m))
            z, yt = I.y[nt:, 0], I.y[:nt, 0]
            mu = Kzy * solve(Ky, yt)
            cond = dot(z - mu, solve(SK, z - mu))
            ok(f'Theorem 4: Schur ordering and determinant bound, {tag}', psd(SK - SC) and psd(SC + Wt * R * Wt.T - SK) and 0 <= gap <= bnd
               and abs(cond - (q - dot(yt, solve(Ky, yt)))) < mp.mpf(10) ** -22, f'{mp.nstr(bnd, 3)} against {mp.nstr(allj, 3)} for all terms')
            v = solve(C, I.y)
            ok(f'Corollary 3(a): v^T R v <= rho y^T C^-1 y, {tag}', dot(v, R * v) <= rho * dot(I.y, v))


if __name__ == '__main__':
    parts = sys.argv[1:] or ['ingredients', 'spaces', 'interval', 'refined']
    for p in parts:
        globals()[p]()
    json.dump(OUT, open(os.path.join(HERE, 'statements_' + '_'.join(parts) + '.json'), 'w'), indent=1)
    bad = [k for k, v in OUT.items() if not v['pass']]
    print(len(OUT), 'statements checked;', len(bad), 'failed')
    sys.exit(bool(bad))
