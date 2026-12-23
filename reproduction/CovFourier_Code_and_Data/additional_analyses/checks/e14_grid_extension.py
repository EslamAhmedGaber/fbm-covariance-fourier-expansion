"""E14 grid-extension check (audit, 21 November 2026).

Recomputes the E14 features (H in {0.50,...,0.95}, D = 258) and evaluates the joint REML interval on the
union of the stored E8/E14 nuisance grid and an extension beyond its edges:
    sigma_T: stored 14 values (0.35..32 K) + 45.3, 64, 90.5, 128 K
    sigma_e: stored 13 values (0.003..0.3 K) + 3 log-spaced values below 0.003 K (same ratio)
    sigma_g: stored 6 values.
Full arrays of L and U are kept for the 345 training sites and all 690 sites, so the enclosures of
Corollary 4 can be read off for the stored grid (replication of E14_joint_boreholes.json), for the grid
extended in sigma_T only, and for the grid extended in sigma_T and sigma_e.  The same L and U formulas as
e14_joint_boreholes.eval_grid_for_subset are used (Theorem 2 with the Remark 1 refinement).
Usage: COVFOURIER_PROJECT_ROOT=<unpacked CovFourier_code_and_data> python e14_grid_extension.py <aa_dir> <out.json>
"""
import json, math, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '6'); os.environ.setdefault('MKL_NUM_THREADS', '6')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '6')
AA = os.path.abspath(sys.argv[1]); OUT = os.path.abspath(sys.argv[2])
sys.path.insert(0, os.path.join(AA, 'application'))
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import e14_joint_boreholes as E

ratio = math.exp(math.log(100.0) / 12.0)
ST = tuple(E.SIGMA_T_GRID) + (45.3, 64.0, 90.5, 128.0)
SG = tuple(E.SIGMA_G_GRID)
SE_low = tuple(0.003 / ratio ** k for k in (3, 2, 1))
SE = SE_low + tuple(E.SIGMA_E_GRID)
n_st0, n_se_low = len(E.SIGMA_T_GRID), len(SE_low)

def grid_arrays(blocks_sub, Z_sub, E2_sub):
    UGs = [blk['AU'].T @ Zs for blk, Zs in zip(blocks_sub, Z_sub)]
    e2_flat = np.concatenate([np.maximum(e, 0.0) for e in E2_sub])
    sq = [np.sqrt(np.maximum(e, 0.0)) for e in E2_sub]
    df_tot = sum(b['df'] for b in blocks_sub); nconst = 0.5 * df_tot * E.LOG2PI
    L = np.full((len(ST), len(SG), len(SE)), np.nan); U = np.full_like(L, np.nan)
    for jg, sG in enumerate(SG):
        for je, sE in enumerate(SE):
            sG2, sE2 = sG * sG, sE * sE
            ld_sig = 0.0; ySy = 0.0; GSy = np.zeros(E.D); GSG = np.zeros((E.D, E.D)); dinvs = []
            for blk, UG in zip(blocks_sub, UGs):
                d = sG2 * blk['evals'] + sE2; dinv = 1.0 / d; dinvs.append(dinv)
                ld_sig += float(np.sum(np.log(d))); Uy = blk['Uy']
                ySy += float(np.sum(Uy * Uy * dinv)); UGd = UG * dinv[:, None]
                GSy += UGd.T @ Uy; GSG += UG.T @ UGd
            GSG = 0.5 * (GSG + GSG.T)
            for jt, sT in enumerate(ST):
                sT2 = sT * sT
                cW = cho_factor(np.eye(E.D) + sT2 * GSG, lower=True, check_finite=False)
                ldC = ld_sig + 2.0 * float(np.sum(np.log(np.diag(cW[0]))))
                w = cho_solve(cW, GSy, check_finite=False)
                q = ySy - sT2 * float(GSy @ w)
                pen = 0.5 * float(np.sum(np.log1p(sT2 * e2_flat / sE2)))
                ve = 0.0
                for blk, UG, dinv, se in zip(blocks_sub, UGs, dinvs, sq):
                    v = blk['AU'] @ (dinv * (blk['Uy'] - sT2 * (UG @ w)))
                    ve += float(np.abs(v) @ se)
                b = sT2 * ve * ve
                qray = q * q / (q + b) if (q + b) > 0 else 0.0
                L[jt, jg, je] = -0.5 * ldC - 0.5 * q - nconst - pen
                U[jt, jg, je] = -0.5 * ldC - 0.5 * max(q - b, qray) - nconst
    return L, U

def main():
    t0 = time.perf_counter()
    sites, is_train = E.load_selected_sites(); blocks = E.prepare_site_blocks(sites)
    tr = np.where(is_train)[0]
    z = np.concatenate([s['z'] for s in sites]); t = np.concatenate([np.full(len(s['z']), s['t_log']) for s in sites])
    off = np.cumsum([0] + [len(s['z']) for s in sites])
    Z, E2, tim = E.project_all_H_shared_dct(z, t, E.HS, E._heat.Window(1500.0, 2030.0), chunk=500)
    print('projection', {k: round(v, 1) for k, v in tim.items()}, flush=True)
    res = {'sigma_T': ST, 'sigma_g': SG, 'sigma_e': SE, 'n_sigma_T_stored': n_st0, 'n_sigma_e_below': n_se_low,
           'projection_timing': tim, 'by_H': {}}
    for H in E.HS:
        Zs = [Z[H][off[i]:off[i + 1]] for i in range(len(sites))]; Es = [E2[H][off[i]:off[i + 1]] for i in range(len(sites))]
        t1 = time.perf_counter()
        Ltr, Utr = grid_arrays([blocks[i] for i in tr], [Zs[i] for i in tr], [Es[i] for i in tr])
        Lall, Uall = grid_arrays(blocks, Zs, Es)
        res['by_H'][str(H)] = {'L_train': Ltr.tolist(), 'U_train': Utr.tolist(), 'L_all': Lall.tolist(), 'U_all': Uall.tolist(),
                              'max_e2': float(np.max(E2[H])), 'seconds': time.perf_counter() - t1}
        print(f'H={H}: done in {time.perf_counter() - t1:.1f}s', flush=True)
    res['total_seconds'] = time.perf_counter() - t0
    json.dump(res, open(OUT, 'w', encoding='utf-8'))
    print('wrote', OUT, 'in', round(res['total_seconds'], 1), 's', flush=True)

if __name__ == '__main__':
    main()
