"""River storage at rank N = 2048 and in the limit of zero noise (Section 5.8).

The block model, blocks and split of E7 (run centre_train).  (i) Intervals with all N = 2048 moments, noise ratios of E7;
(ii) the fitted noise ratio of E7 lies at the lower end 1e-9 of its range: the range is extended to 1e-13 and to kappa = 0.
The training enclosure and the held-out scores (scale profiled on each held-out block, kappa and H from training) are
recomputed.
Usage: python rivers_full_rank.py part i n   (n parts can run at the same time), then  python rivers_full_rank.py merge
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, 'code'), os.path.join(ROOT, 'code', 'experiments')]
import numpy as np                                                            # noqa: E402
from scipy.linalg import eigh, qr                                             # noqa: E402
import e7_real_rivers as E7                                                   # noqa: E402
from cfgp import core as C, refine as R                                       # noqa: E402

N = 2048
HS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99)
KAP = np.r_[0.0, 10.0 ** np.linspace(-13, -9, 21)[:-1], E7.KAP]


TMP = os.environ.get('COVFOURIER_CACHE', os.path.join(HERE, 'cache'))


def main(Hs=HS):
    bas, _, _ = E7.load_basins()
    Ys, tr, own = [], [], []
    for g in sorted(bas):
        Yb, it, m = E7.make_blocks(bas[g], 730, 'train', 'train')
        Ys.append(Yb); tr.append(it); own += [g] * Yb.shape[1]
    Y, tr, own = np.hstack(Ys), np.concatenate(tr), np.array(own)
    des = C.Boxes(np.arange(m) / m, (np.arange(m) + 1) / m)
    A = qr(np.ones((m, 1)))[0][:, 1:]                                          # contrasts that remove the level
    Z, df = A.T @ Y, m - 1
    P = lambda ld, q: -0.5 * (df * np.log(q / df) + ld + df + df * math.log(2 * math.pi))
    out = {'N': N, 'm': m, 'blocks_train': int(tr.sum()), 'blocks_heldout': int((~tr).sum()), 'rows': []}
    os.makedirs(TMP, exist_ok=True)
    for H in Hs:
        if os.path.exists(os.path.join(TMP, f'rivers_{H}.npz')):
            continue
        K = A.T @ des.K(H) @ A
        w, V = eigh(0.5 * (K + K.T))
        VZ = (V.T @ Z) ** 2
        ex = np.stack([P(np.log(w + k).sum(), (VZ / (w + k)[:, None]).sum(0)) for k in KAP])
        lev = R.AllMoments(des, H, N).level(N)
        S = A.T @ lev.Gamma
        c, VC = eigh(S @ S.T)
        G2 = VC.T @ Z
        L, U = np.full_like(ex, -np.inf), np.full_like(ex, np.inf)
        idx = np.where(KAP >= 0.99e-9)[0]
        for part in np.array_split(idx, 8):                                    # many noise ratios per residual product
            X = [VC @ (G2 / (c + KAP[j])[:, None]) for j in part]
            _, bups, _, _ = lev.residual(A @ np.hstack(X))
            for j, x, bup in zip(part, X, np.split(bups, len(part))):
                k = KAP[j]
                q, ld = (Z * x).sum(0), float(np.log(c + k).sum())
                L[j] = P(ld, q) - 0.5 * float(np.log1p(lev.e2 / k).sum())
                U[j] = P(ld, np.maximum(q - bup, q * q / (q + bup)))
        ok = KAP >= 0.99e-9
        assert np.all(L[ok] <= ex[ok] + 1e-7) and np.all(U[ok] >= ex[ok] - 1e-7), H
        t, ok9 = ex[:, tr].sum(1), np.where(ok)[0]
        j9, j0 = ok9[int(np.argmax(t[ok9]))], int(np.argmax(t))
        out['rows'].append({'H': H, 'rho_at_1e-9': float(lev.e2.sum() / 1e-9), 'min_eig_K': float(w.min()),
                            'L': float(L[ok][:, tr].sum(1).max()), 'U': float(U[ok][:, tr].sum(1).max()),
                            'exact': float(t[j9]), 'kappa_hat': float(KAP[j9]), 'heldout': float(ex[j9, ~tr].sum()),
                            'exact_extended': float(t[j0]), 'kappa_hat_extended': float(KAP[j0]),
                            'exact_zero_noise': float(t[0]), 'heldout_zero_noise': float(ex[0, ~tr].sum())})
        print({k: (round(v, 4) if abs(v) > 1e-3 else float('%.3g' % v)) for k, v in out['rows'][-1].items()}, flush=True)
        np.savez(os.path.join(TMP, f'rivers_{H}.npz'), L=L, U=U, ex=ex, row=json.dumps(out['rows'][-1]))


def merge():
    bas, _, _ = E7.load_basins()
    tr, own, out = [], [], {'N': N, 'm': 73, 'rows': []}
    for g in sorted(bas):
        Yb, it, _ = E7.make_blocks(bas[g], 730, 'train', 'train')
        tr.append(it); own += [g] * Yb.shape[1]
    tr, own = np.concatenate(tr), np.array(own)
    out['blocks_train'], out['blocks_heldout'] = int(tr.sum()), int((~tr).sum())
    L_all, U_all = {}, {}
    for H in HS:
        d = np.load(os.path.join(TMP, f'rivers_{H}.npz'))
        L_all[H], U_all[H] = d['L'], d['U']
        out['rows'].append(json.loads(str(d['row'])))
    r = {q['H']: q for q in out['rows']}
    best = max(r.values(), key=lambda q: q['L'])
    out['enclosure'] = [H for H in HS if r[H]['U'] >= best['L']]
    out['margin_vs_half'] = best['L'] - r[0.5]['U']
    b0 = max(r.values(), key=lambda q: q['exact_zero_noise'])
    out['zero_noise'] = {'H_hat': b0['H'], 'train_margin_vs_half': b0['exact_zero_noise'] - r[0.5]['exact_zero_noise'],
                         'heldout_margin_vs_half': b0['heldout_zero_noise'] - r[0.5]['heldout_zero_noise']}
    out['basins'] = {}
    for g in sorted(bas):
        i = own == g                                                           # all 17 blocks of the basin, as in E7c
        Lb = {H: float(L_all[H][:, i].sum(1).max()) for H in HS}
        Ub = {H: float(U_all[H][KAP >= .99e-9][:, i].sum(1).max()) for H in HS}
        t = max(Lb.values())
        out['basins'][g] = {'enclosure': [H for H in HS if Ub[H] >= t], 'margin_vs_half': t - Ub[0.5]}
    json.dump(out, open(os.path.join(HERE, 'results', 'rivers.json'), 'w'), indent=1)
    print(out['enclosure'], out['margin_vs_half'], out['zero_noise'], out['basins'])


if __name__ == '__main__':
    if sys.argv[1] == 'part':
        main(HS[int(sys.argv[2])::int(sys.argv[3])])
    else:
        merge()
