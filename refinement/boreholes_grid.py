"""Upper bounds of the joint borehole evidence over a nuisance grid (Section 5.8).

boreholes_full_rank.py maximises the lower bound; here the upper bound is evaluated on the whole grid
  kappa = (sigma_g/sigma_e)^2 in {2^-1, 2^-0.5, ..., 2^7}, sigma_T in {2^0, 2^0.5, ..., 2^15} K, sigma_e: 41 values in
  [0.003, 0.009] K                                                             (17 x 31 x 41 = 21 607 points per H),
first with b <= rho a/(1 + rho), then, wherever that does not already exclude the point, with the exact directional
majorant.  Threshold at sigma_T: the lower bound of H = 1/2 maximised over amplitudes up to the next power of two, so the
result states, for every amplitude cap 2^k, whether H = 1/2 is the only candidate that the rule retains.
Usage: python boreholes_grid.py H       python boreholes_grid.py dense     (20 sites against two dense covariances)
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve_triangular
from threadpoolctl import threadpool_limits

import extended as X2                                                          # noqa: E402
import boreholes_full_rank as B

KG, SG = 2.0 ** np.arange(-1, 7.01, .5), 2.0 ** np.arange(0, 15.01, .5)
LB = np.linspace(math.log(.003), math.log(.009), 41)


class JointQ(B.Joint):
    def spectra(self, k):
        u, out, S = 1 + k * self.lam, {}, {}
        for nm, i in self.I.items():
            w = 1 / np.sqrt(u[i])
            Fs = self.F[i] * w[:, None]
            S[nm] = (Fs.T @ Fs, Fs.T @ (self.y[i] * w))
        S['all'] = tuple(a + b for a, b in zip(S['train'], S['test']))
        for nm in ('train', 'all'):
            W, Q = eigh(S[nm][0], check_finite=False)
            i = self.I['train'] if nm == 'train' else np.arange(self.y.size)
            out[nm] = (np.maximum(W, 0), Q, Q.T @ S[nm][1], float((self.y[i] ** 2 / u[i]).sum()),
                       float(np.log(u[i]).sum()), self.e2[i] / u[i], i, u[i])
        return out

    def grid(self, sp):
        """L, the quadratic a = y'C^{-1}y and rho on the grid sigma_T x sigma_e at one kappa."""
        W, _, g, yy, lu, eu, i, _ = sp
        r = np.exp(2 * (np.log(SG)[:, None] - LB[None, :]))
        R = r.ravel()[:, None]
        a = (yy - (R * g ** 2 / (1 + R * W)).sum(1)).reshape(r.shape) * np.exp(-2 * LB)
        ld = lu + 2 * LB * i.size + np.log1p(R * W).sum(1).reshape(r.shape) + i.size * B.L2PI
        pen = np.array([np.log1p(q * eu).sum() for q in r.ravel()]).reshape(r.shape)
        return -.5 * (ld + a + pen), a, r * eu.sum(), ld

    def majorant(self, sp, it, ib):
        """v'Rv (upper bound) for v = C^{-1}y at the listed grid points."""
        W, Q, g, _, _, _, i, u = sp
        out = np.empty(it.size)
        for s in range(0, it.size, 400):
            sT, b = SG[it[s:s + 400]], LB[ib[s:s + 400]]
            r = (sT * np.exp(-b)) ** 2
            V = np.zeros((self.y.size, sT.size))
            V[i] = (self.y[i][:, None] - self.F[i] @ (Q @ (r * g[:, None] / (1 + r * W[:, None])))) / u[:, None] * np.exp(-2 * b)
            al, aa = np.zeros((B.N, sT.size)), np.zeros((B.N, sT.size))
            for j in range(0, self.y.size, 4000):
                A = np.array(self.A[j:j + 4000])
                al += A.T @ V[j:j + 4000]
                aa += np.abs(A).T @ np.abs(V[j:j + 4000])
            c, ca, GV = self.C.T @ V, np.abs(self.C).T @ np.abs(V), self.F.T @ V
            E = al - self.bs.dw @ GV[self.n:]
            E[:self.n] -= solve_triangular(self.bs.L.T, GV[:self.n], lower=False)
            cPc = (c * (self.P @ c)).sum(0)
            nr = (E * (self.Gram @ E)).sum(0) + 2 * (E * (self.QN @ c)).sum(0) + cPc
            sc = (aa * (self.Gram @ aa)).sum(0) + 2 * (aa * (self.QN @ ca)).sum(0) + (ca * (self.P @ ca)).sum(0)
            f = B.CR * B.EPS
            out[s:s + 400] = sT ** 2 * (np.sqrt(np.maximum(nr, 0) + f * np.abs(cPc)) + f * np.sqrt(sc)) ** 2
        return out


def run(H):
    t0 = time.perf_counter()
    h = json.load(open(os.path.join(B.OUT, 'boreholes_H0.5.json')))
    curves = {'train': [c[1] for c in h['curve_train']], 'all': [c['L'] for c in h['curve_all']]}
    cap = np.ceil(np.log2(SG) - 1e-9).astype(int)
    thr = {k: np.maximum.accumulate(v)[cap] for k, v in curves.items()}
    J = JointQ(H)
    res = {nm: dict(L=np.full(SG.size, -np.inf), U=np.full(SG.size, -np.inf), directional=0, undecided=0) for nm in thr}
    for k in KG:
        sp = J.spectra(float(k))
        for nm in thr:
            L, a, rho, ld = J.grid(sp[nm])
            U = -.5 * (ld + a / (1 + rho))
            it, ib = np.where(U >= thr[nm][:, None])
            if it.size and H != 0.5:
                bb = J.majorant(sp[nm], it, ib)
                aa = a[it, ib]
                U[it, ib] = -.5 * (ld[it, ib] + np.maximum(np.maximum(aa - bb, aa * aa / (aa + bb)), aa / (1 + rho[it, ib])))
                res[nm]['directional'] += int(it.size)
                res[nm]['undecided'] += int(np.sum(U[it, ib] >= thr[nm][it]))
            res[nm]['L'] = np.maximum(res[nm]['L'], L.max(1))
            res[nm]['U'] = np.maximum(res[nm]['U'], U.max(1))
        print(f'H={H} kappa={k:.3g} {time.perf_counter() - t0:.0f}s', {nm: (res[nm]["directional"], res[nm]["undecided"]) for nm in res}, flush=True)
    out = {'H': H, 'points': int(KG.size * SG.size * LB.size), 'sigma_T': SG.tolist()}
    for nm, r in res.items():
        out[nm] = dict(L=r['L'].tolist(), U=r['U'].tolist(), threshold=thr[nm].tolist(), directional=r['directional'],
                       undecided=r['undecided'], smallest_margin=float(np.min(thr[nm] - r['U'])))
        print(H, nm, 'smallest margin', out[nm]['smallest_margin'], 'undecided', r['undecided'])
    out['seconds'] = time.perf_counter() - t0
    json.dump(out, open(os.path.join(B.OUT, f'boreholes_grid_H{H}.json'), 'w'), indent=1)


def dense(n_sub=20):
    """Two dense references for 20 sites: double quadrature of the kernel (E14) and the closed-form Gram matrix, the second
    in double-double arithmetic, because rounding of a double-precision factorisation exceeds the narrowest intervals."""
    import e14_joint_boreholes as E
    sites, _ = E.load_selected_sites()
    sites = sites[:n_sub]
    bl = E.prepare_site_blocks(sites)
    U = np.zeros((sum(b['ms'] for b in bl), sum(b['df'] for b in bl)))
    r = c = 0
    for b in bl:
        U[r:r + b['ms'], c:c + b['df']] = b['AU']
        r, c = r + b['ms'], c + b['df']
    win = E._heat.Window(1500.0, 2030.0)
    rows = E._heat.borehole_values(np.concatenate([s['z'] for s in sites]),
                                   np.concatenate([np.full(len(s['z']), s['t_log']) for s in sites]),
                                   E._heat.midpoints(E.N_CAND), win)
    out = []
    for H in (0.5, 0.75, 0.95):
        J = B.Joint(H, n_sites=n_sub)
        KQ = U.T @ B.C.Smooth(rows, T=1.0).K(H) @ U
        A = np.array(J.A)
        X = X2.matmul(X2.matmul([A], [J.QN]), [J.C.T])
        KG_ = X2.matmul(X2.matmul([A], [np.asarray(J.Gram)]), [A.T])
        for t in (X, (X[0].T, X[1].T), X2.matmul(X2.matmul([J.C], [J.P]), [J.C.T])):
            KG_ = X2.add(KG_, t)
        f = json.load(open(os.path.join(B.OUT, f'boreholes_H{H}.json')))['train_free']                       # the unrestricted fit
        jobs = [('all', '', (sT, (sg / se) ** 2, math.log(se))) for sT, sg, se in
                ((1.4, .008, .12), (8., .0134, .0043), (32., .0134, .0044), (512., .0134, .0046), (f['sigma_T'], f['sigma_g'], f['sigma_e']))]
        for (_, _, (sT, k, b)), iv in zip(jobs, J.intervals(jobs)):
            q = {'H': H, 'sigma_T': sT, 'sigma_e': math.exp(b), 'L': iv['L'], 'U': iv['U']}
            d = np.diag((1 + k * J.lam) * math.exp(2 * b))
            cf = cho_factor(sT ** 2 * .5 * (KQ + KQ.T) + d, lower=True)
            q['quadrature'] = float(-.5 * (2 * np.log(np.diag(cf[0])).sum() + J.y @ cho_solve(cf, J.y) + J.y.size * B.L2PI))
            o = np.zeros_like(d)
            q['gram'] = X2.evidence(X2.add(X2.mul(KG_, (o + sT ** 2, o)), (d, o)), J.y)
            assert q['L'] <= q['gram'] <= q['U'], q
            out.append(q)
            print({a: round(v, 7) for a, v in q.items()}, 'width %.1e' % (q['U'] - q['L']), flush=True)
    json.dump({'n_sites': n_sub, 'm': int(U.shape[0]), 'df': int(U.shape[1]), 'rows': out},
              open(os.path.join(B.OUT, 'boreholes_dense_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    with threadpool_limits(B.THREADS):
        dense() if sys.argv[1] == 'dense' else run(float(sys.argv[1]))
