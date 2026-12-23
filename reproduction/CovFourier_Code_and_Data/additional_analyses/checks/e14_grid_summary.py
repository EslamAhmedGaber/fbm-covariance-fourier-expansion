"""Summarise the E14 nuisance-grid extension (audit, 21 November 2026).

Reads E14_grid_extension.json (L/U arrays of the joint 690-borehole REML interval for H in {0.50,...,0.95}
on the union grid) and writes E14_grid_summary.json with, for each grid
  stored : the per-site grid of E8/E14 (sigma_T <= 32 K, sigma_e >= 0.003 K),
  ext_T  : sigma_T extended to 128 K,
  ext_T_e: sigma_T extended to 128 K and sigma_e down to 0.00095 K,
and for each comparison (training sites, pooled data, held-out readings conditional on training):
L*(H), U*(H), the best lower bound, the retained set (U*(H) >= max L*), the fitted nuisance parameters,
whether each fit is interior, and the width at the fit.  Held-out scores use
[L_all - U_train, U_all - L_train] at the training fit (log p(z | y) = log p(y, z) - log p(y)).
Usage: python e14_grid_summary.py <E14_grid_extension.json> <E14_grid_summary.json>
"""
import json, sys
import numpy as np

def main(src, dst):
    g = json.load(open(src, encoding='utf-8'))
    sT, sg, se = (np.array(g[k]) for k in ('sigma_T', 'sigma_g', 'sigma_e'))
    nT, ne = g['n_sigma_T_stored'], g['n_sigma_e_below']
    grids = {'stored': (slice(0, nT), slice(None), slice(ne, None)),
             'ext_T': (slice(None), slice(None), slice(ne, None)),
             'ext_T_e': (slice(None), slice(None), slice(None))}
    Hs = list(g['by_H'])
    out = {'H': [float(h) for h in Hs], 'grids': {}}
    for name, s in grids.items():
        axes = (sT[s[0]], sg[s[1]], se[s[2]])
        res = {}
        A = {h: {k: np.array(g['by_H'][h][k])[s] for k in ('L_train', 'U_train', 'L_all', 'U_all')} for h in Hs}
        for split, (Lk, Uk) in {'train': ('L_train', 'U_train'), 'pooled': ('L_all', 'U_all')}.items():
            rows = {}
            for h in Hs:
                Lh, Uh = A[h][Lk], A[h][Uk]
                i = np.unravel_index(np.argmax(Lh), Lh.shape)
                fit = [float(axes[d][i[d]]) for d in range(3)]
                interior = [bool(0 < i[d] < len(axes[d]) - 1) or (d == 1 and i[d] < len(axes[d]) - 1) for d in range(3)]
                rows[h] = {'L_star': float(Lh.max()), 'U_star': float(Uh.max()), 'fit_sigma_T_g_e': fit,
                           'fit_interior_T_g_e': interior, 'width_at_fit': float(Uh[i] - Lh[i])}
            best = max(rows, key=lambda h: rows[h]['L_star'])
            thr = rows[best]['L_star']
            res[split] = {'rows': rows, 'best_H': float(best), 'best_L_star': thr,
                          'retained': [float(h) for h in Hs if rows[h]['U_star'] >= thr]}
        rows = {}
        for h in Hs:
            Lt = A[h]['L_train']; i = np.unravel_index(np.argmax(Lt), Lt.shape)
            rows[h] = {'L': float(A[h]['L_all'][i] - A[h]['U_train'][i]), 'U': float(A[h]['U_all'][i] - A[h]['L_train'][i])}
            rows[h]['width'] = rows[h]['U'] - rows[h]['L']
        best = max(rows, key=lambda h: rows[h]['L']); thr = rows[best]['L']
        res['heldout'] = {'rows': rows, 'best_H': float(best), 'best_L': thr,
                          'retained': [float(h) for h in Hs if rows[h]['U'] >= thr]}
        out['grids'][name] = {'n_sigma_T': len(axes[0]), 'n_sigma_g': len(axes[1]), 'n_sigma_e': len(axes[2]),
                              'sigma_T_range': [float(axes[0].min()), float(axes[0].max())],
                              'sigma_e_range': [float(axes[2].min()), float(axes[2].max())], **res}
    json.dump(out, open(dst, 'w', encoding='utf-8'), indent=1)
    for name, r in out['grids'].items():
        print(name, {sp: (r[sp]['best_H'], r[sp]['retained']) for sp in ('train', 'pooled', 'heldout')})

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
