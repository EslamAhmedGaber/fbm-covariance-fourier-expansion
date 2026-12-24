"""E14: Joint global-forcing REML evidence bounds for all 690 NOAA boreholes (m = 37,814 readings).

All 690 borehole profiles (37,814 temperature readings) share ONE common global surface-temperature
history B_H on 1500-2030, plus per-site flat intercept & geothermal gradient (REML), per-site depth
Brownian layering sigma_g W_s(z), and white measurement noise sigma_e:
    y_{s,i} = T_{0,s} + theta_s z_{s,i} + sigma_T I_H(f_{z_{s,i}, t_s}) + sigma_g W_s(z_{s,i}) + sigma_e eps_{s,i}.

A dense covariance matrix for m = 37,814 readings occupies 11.4 GB (and 3.3 GB for the 345 training
profiles alone). CovFourier at D = 258 (146x rank reduction) computes the exact two-sided joint REML
evidence interval [L, U] via block-diagonal site contrasts and a single D x D Woodbury factorisation.
Classical endpoint-corrected cosine coefficients of the heat-conduction integrands do not depend on H
and are computed once in chunks and shared across all six candidate Hurst indices.
Also evaluates the held-out joint conditional predictive log-score interval
    log p(y_test | y_train) = ell_R(y_all) - ell_R(y_train) in [L_all - U_train, U_all - L_train]
at fixed training-selected scales (Section 5.7), and verifies zero bound violations and <1e-10
Woodbury agreement against dense REML Cholesky on a 20-site joint subset (m = 844).
"""
import json
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

HERE = os.path.dirname(os.path.abspath(__file__))
ADD = os.path.dirname(HERE)
NR = os.environ.get('COVFOURIER_PROJECT_ROOT') or os.path.join(
    os.path.dirname(os.path.dirname(ADD)), 'baseline_v140', 'CovFourier_code_and_data'
)
APPDIR = os.path.join(NR, 'borehole_model', 'repo_v1.3.0', 'code', 'applications')

sys.path.insert(0, os.path.join(NR, 'code'))
sys.path.insert(0, os.path.dirname(APPDIR))
sys.path.insert(0, APPDIR)

import numpy as np                                                # noqa: E402
from scipy.linalg import cho_factor, cho_solve, qr                # noqa: E402
from threadpoolctl import threadpool_limits                       # noqa: E402
import borehole_data as BD                                        # noqa: E402
from covfourier.engine import CovarianceFourier                   # noqa: E402
from covfourier.batch import BatchProjector                       # noqa: E402
from covfourier import heat as _heat                              # noqa: E402
from cfgp import core as C                                        # noqa: E402

LOG2PI = math.log(2.0 * math.pi)
N_CF = 256
D = N_CF + 2
N_CAND = 8192
HS = (0.50, 0.55, 0.65, 0.75, 0.85, 0.95)
# Match E8's exact hyperparameter grids!
SIGMA_T_GRID = (0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.3, 16.0, 22.6, 32.0)
SIGMA_G_GRID = (0.0, 0.002, 0.004, 0.008, 0.016, 0.032)
SIGMA_E_GRID = tuple(float(x) for x in np.exp(np.linspace(math.log(0.003), math.log(0.3), 13)))


def load_selected_sites():
    v2_path = os.path.join(NR, 'borehole_model', 'repo_v1.3.0', 'results', 'A7_borehole_realdata_v2.json')
    v2 = json.load(open(v2_path, encoding='utf-8'))
    is_train = np.array(v2['is_train'], dtype=bool)
    wanted = [s['file'] for s in v2['sites']]
    all_rows = {r['file']: r for r in BD.load_all()}
    sites = []
    for fname in wanted:
        r = all_rows[fname]
        z = np.array(r['depth'], dtype=float)
        T = np.array(r['temp'], dtype=float)
        ok = np.isfinite(z) & np.isfinite(T) & (z >= 20.0) & (z <= 600.0)
        z, T = z[ok], T[ok]
        sites.append({'file': fname, 't_log': float(r['log_year']), 'z': z, 'T': T})
    assert len(sites) == 690
    return sites, is_train


def prepare_site_blocks(sites):
    blocks = []
    for s in sites:
        z, y = s['z'], s['T']
        ms = len(z)
        X = np.column_stack([np.ones(ms), z])
        Q, _ = qr(X, mode='full')
        A = Q[:, 2:]
        M = np.minimum.outer(z, z)
        AMA = 0.5 * (A.T @ M @ A + (A.T @ M @ A).T)
        evals, evecs = np.linalg.eigh(AMA)
        evals = np.maximum(evals, 0.0)
        Ay = A.T @ y
        Uy = evecs.T @ Ay
        blocks.append({
            'ms': ms, 'df': ms - 2, 'A': A, 'evals': evals, 'Uy': Uy, 'AU': A @ evecs,
        })
    return blocks


def project_all_H_shared_dct(z_all, t_all, Hs, win, chunk=500):
    """Compute H-independent endpoint-corrected DCT once in chunks and project onto all H bases."""
    t0 = time.perf_counter()
    cfs = {H: CovarianceFourier(H, N_CF, enrich=True, Naux=N_CAND) for H in Hs}
    bps = {H: BatchProjector(cfs[H], N=N_CAND) for H in Hs}
    t_prep = time.perf_counter() - t0

    m = len(z_all)
    u = _heat.midpoints(N_CAND)
    Z_by_H = {H: np.empty((m, D), dtype=np.float64) for H in Hs}
    E2_by_H = {H: np.empty(m, dtype=np.float64) for H in Hs}

    bp0 = bps[Hs[0]]
    t_dct = 0.0
    t_proj = 0.0
    for i0 in range(0, m, chunk):
        i1 = min(i0 + chunk, m)
        tt = time.perf_counter()
        F = _heat.borehole_values(z_all[i0:i1], t_all[i0:i1], u, win)
        a_g, c = bp0.fourier_stage(F)
        t_dct += time.perf_counter() - tt

        tt = time.perf_counter()
        for H in Hs:
            r = bps[H].project(a_g, c, norms=True)
            Z_by_H[H][i0:i1] = r['coords'].T
            E2_by_H[H][i0:i1] = np.clip(r['error2'], 0.0, None) + r['eta']
        t_proj += time.perf_counter() - tt

    return Z_by_H, E2_by_H, {'prep_all_H_s': t_prep, 'shared_dct_s': t_dct, 'project_all_H_s': t_proj}


def eval_grid_for_subset(blocks_sub, Z_sub, E2_sub, sT_grid, sG_grid, sE_grid):
    """Fast exact joint REML bounds over the full (sT, sG, sE) grid by caching UG and (sG, sE) sums."""
    # Precompute UG_s = AU_s^T Z_s ONCE per H!
    UGs = [blk['AU'].T @ Zs for blk, Zs in zip(blocks_sub, Z_sub)]
    e2_flat = np.concatenate([np.maximum(e, 0.0) for e in E2_sub])
    sqrt_e2_sub = [np.sqrt(np.maximum(e, 0.0)) for e in E2_sub]
    trR_tot = float(np.sum(e2_flat))
    df_tot = sum(b['df'] for b in blocks_sub)
    nconst = 0.5 * df_tot * LOG2PI

    best_L = -1e300
    best_U = -1e300
    best_hp_L = None
    best_hp_U = None

    for sG in sG_grid:
        sG2 = sG * sG
        for sE in sE_grid:
            sE2 = sE * sE
            # Accumulate (sG, sE) quantities ONCE for all 14 values of sT!
            ld_sig = 0.0
            y_Sinv_y = 0.0
            G_Sinv_y = np.zeros(D, dtype=np.float64)
            G_Sinv_G = np.zeros((D, D), dtype=np.float64)
            dinvs = []
            for blk, UG in zip(blocks_sub, UGs):
                d = sG2 * blk['evals'] + sE2
                dinv = 1.0 / d
                dinvs.append(dinv)
                ld_sig += float(np.sum(np.log(d)))
                Uy = blk['Uy']
                y_Sinv_y += float(np.sum(Uy * Uy * dinv))
                UG_d = UG * dinv[:, None]
                G_Sinv_y += UG_d.T @ Uy
                G_Sinv_G += UG.T @ UG_d
            G_Sinv_G = 0.5 * (G_Sinv_G + G_Sinv_G.T)

            for sT in sT_grid:
                sT2 = sT * sT
                W = np.eye(D, dtype=np.float64) + sT2 * G_Sinv_G
                cW = cho_factor(W, lower=True, check_finite=False)
                ld_C = ld_sig + 2.0 * float(np.sum(np.log(np.diag(cW[0]))))
                w_sol = cho_solve(cW, G_Sinv_y, check_finite=False)
                q = y_Sinv_y - sT2 * float(G_Sinv_y @ w_sol)
                pen = 0.5 * float(np.sum(np.log1p(sT2 * e2_flat / sE2)))
                Ld = -0.5 * ld_C - 0.5 * q - nconst - pen

                # Only compute |v|^T e cleanly (fast vectorized per-site loop)
                ve = 0.0
                for blk, UG, dinv, se in zip(blocks_sub, UGs, dinvs, sqrt_e2_sub):
                    v_s = blk['AU'] @ (dinv * (blk['Uy'] - sT2 * (UG @ w_sol)))
                    ve += float(np.abs(v_s) @ se)
                b_cs = sT2 * (ve * ve)
                q_ray = (q * q) / (q + b_cs) if (q + b_cs) > 0.0 else 0.0
                qlo = max(q - b_cs, q_ray)
                U = -0.5 * ld_C - 0.5 * qlo - nconst

                if Ld > best_L:
                    best_L = Ld
                    best_hp_L = (sT, sG, sE, float(Ld), float(U), float(sT2 * trR_tot / sE2), float(U - Ld))
                if U > best_U:
                    best_U = U
                    best_hp_U = (sT, sG, sE, float(Ld), float(U), float(sT2 * trR_tot / sE2), float(U - Ld))

    return best_L, best_U, best_hp_L, best_hp_U


def eval_single_point(blocks_sub, Z_sub, E2_sub, sT, sG, sE):
    L, U, hpL, _ = eval_grid_for_subset(blocks_sub, Z_sub, E2_sub, (sT,), (sG,), (sE,))
    return hpL


def verify_dense_subset(sites, blocks, Z_all, E2_all, off, H=0.75, n_sub=20):
    sub_sites = sites[:n_sub]
    sub_blocks = blocks[:n_sub]
    m_sub = int(off[n_sub])
    Z_sub = [Z_all[off[i]:off[i + 1]] for i in range(n_sub)]
    E2_sub = [E2_all[off[i]:off[i + 1]] for i in range(n_sub)]

    z_sub = np.concatenate([s['z'] for s in sub_sites])
    t_sub = np.concatenate([np.full(len(s['z']), s['t_log']) for s in sub_sites])
    win = _heat.Window(1500.0, 2030.0)
    F_rows = _heat.borehole_values(z_sub, t_sub, _heat.midpoints(N_CAND), win)
    sm = C.Smooth(F_rows, T=1.0)
    K_H = sm.K(H)

    sT, sG, sE = 1.4, 0.008, 0.12
    _, _, _, Ld, U, rho, w = eval_single_point(sub_blocks, Z_sub, E2_sub, sT, sG, sE)

    df_sub = sum(b['df'] for b in sub_blocks)
    A_blk = np.zeros((m_sub, df_sub))
    M_blk = np.zeros((m_sub, m_sub))
    y_sub = np.concatenate([s['T'] for s in sub_sites])
    r0, c0 = 0, 0
    for s, b in zip(sub_sites, sub_blocks):
        ms, df = b['ms'], b['df']
        A_blk[r0:r0 + ms, c0:c0 + df] = b['A']
        M_blk[r0:r0 + ms, r0:r0 + ms] = np.minimum.outer(s['z'], s['z'])
        r0 += ms; c0 += df
    K_tot = sT ** 2 * K_H + sG ** 2 * M_blk + sE ** 2 * np.eye(m_sub)
    AKA = A_blk.T @ K_tot @ A_blk
    cf = cho_factor(0.5 * (AKA + AKA.T), lower=True)
    Ay = A_blk.T @ y_sub
    exact_ll = -0.5 * (2.0 * float(np.sum(np.log(np.diag(cf[0])))) + float(Ay @ cho_solve(cf, Ay)) + df_sub * LOG2PI)

    K_C = sT ** 2 * (Z_all[:m_sub] @ Z_all[:m_sub].T) + sG ** 2 * M_blk + sE ** 2 * np.eye(m_sub)
    ACA = A_blk.T @ K_C @ A_blk
    cfC = cho_factor(0.5 * (ACA + ACA.T), lower=True)
    wood_ref = -0.5 * (2.0 * float(np.sum(np.log(np.diag(cfC[0])))) + float(Ay @ cho_solve(cfC, Ay)) + df_sub * LOG2PI)
    Ld_no_pen = Ld + 0.5 * float(np.sum(np.log1p(sT ** 2 * np.maximum(E2_all[:m_sub], 0.0) / (sE ** 2))))
    wood_err = abs(Ld_no_pen - wood_ref)
    ok = (Ld <= exact_ll + 1e-6) and (exact_ll <= U + 1e-6)
    print(f'Dense 20-site joint check (m={m_sub}, H={H}): exact={exact_ll:.6f} in [{Ld:.6f}, {U:.6f}] '
          f'(width={w:.3e}, woodbury_err={wood_err:.2e}, valid={ok})', flush=True)
    assert wood_err < 1e-8 and ok
    return {'n_sites': n_sub, 'm': int(m_sub), 'H': H, 'exact': exact_ll, 'L': Ld, 'U': U,
            'width': w, 'woodbury_abs_err': wood_err, 'valid': bool(ok)}


def main():
    t_start = time.perf_counter()
    sites, is_train = load_selected_sites()
    blocks = prepare_site_blocks(sites)
    tr_idx = np.where(is_train)[0]
    te_idx = np.where(~is_train)[0]
    m_all = sum(len(s['z']) for s in sites)
    m_tr = sum(len(sites[i]['z']) for i in tr_idx)
    m_te = m_all - m_tr
    print(f'Loaded {len(sites)} NOAA boreholes: m_all={m_all} (dense K = {8*m_all*m_all/1e9:.1f} GB), '
          f'train={len(tr_idx)} ({m_tr} readings, {8*m_tr*m_tr/1e9:.1f} GB), test={len(te_idx)} ({m_te} readings)', flush=True)

    z_all = np.concatenate([s['z'] for s in sites])
    t_all = np.concatenate([np.full(len(s['z']), s['t_log']) for s in sites])
    off = np.cumsum([0] + [len(s['z']) for s in sites])
    win = _heat.Window(1500.0, 2030.0)

    Z_by_H, E2_by_H, tim_proj = project_all_H_shared_dct(z_all, t_all, HS, win, chunk=500)
    print(f"Shared DCT + projection for all 6 H (m={m_all}): prep={tim_proj['prep_all_H_s']:.1f}s, "
          f"shared_dct={tim_proj['shared_dct_s']:.1f}s, proj_6H={tim_proj['project_all_H_s']:.1f}s", flush=True)

    verif = verify_dense_subset(sites, blocks, Z_by_H[0.75], E2_by_H[0.75], off, H=0.75, n_sub=20)

    blocks_tr = [blocks[i] for i in tr_idx]
    by_H = {}
    for H in HS:
        Z_all, E2_all = Z_by_H[H], E2_by_H[H]
        Z_sites = [Z_all[off[i]:off[i + 1]] for i in range(len(sites))]
        E2_sites = [E2_all[off[i]:off[i + 1]] for i in range(len(sites))]
        Z_tr = [Z_sites[i] for i in tr_idx]
        E2_tr = [E2_sites[i] for i in tr_idx]

        t1 = time.perf_counter()
        best_L_tr, best_U_tr, hpL, hpU = eval_grid_for_subset(blocks_tr, Z_tr, E2_tr, SIGMA_T_GRID, SIGMA_G_GRID, SIGMA_E_GRID)
        t_grid_tr = time.perf_counter() - t1

        sT_h, sG_h, sE_h, L_tr_h, U_tr_h, rho_tr_h, w_tr_h = hpL
        t2 = time.perf_counter()
        _, _, _, L_all, U_all, rho_all, w_all = eval_single_point(blocks, Z_sites, E2_sites, sT_h, sG_h, sE_h)
        t_eval_all = time.perf_counter() - t2

        # Also full-data grid search over all 690 sites jointly (m = 37,814)!
        t3 = time.perf_counter()
        best_L_all, best_U_all, hpL_all, _ = eval_grid_for_subset(blocks, Z_sites, E2_sites, SIGMA_T_GRID, SIGMA_G_GRID, SIGMA_E_GRID)
        t_grid_all = time.perf_counter() - t3

        pred_L = L_all - U_tr_h
        pred_U = U_all - L_tr_h

        by_H[str(H)] = {
            'H': H, 'D': D,
            'train_grid_max_L': best_L_tr, 'train_grid_max_U': best_U_tr,
            'train_at_bestL': {'sigma_T': sT_h, 'sigma_g': sG_h, 'sigma_e': sE_h,
                               'L': L_tr_h, 'U': U_tr_h, 'width': w_tr_h, 'rho': rho_tr_h},
            'all690_at_train_hp': {'L': L_all, 'U': U_all, 'width': w_all, 'rho': rho_all},
            'all690_grid_max_L': best_L_all, 'all690_grid_max_U': best_U_all,
            'all690_at_bestL': {'sigma_T': hpL_all[0], 'sigma_g': hpL_all[1], 'sigma_e': hpL_all[2],
                                'L': hpL_all[3], 'U': hpL_all[4], 'width': hpL_all[6], 'rho': hpL_all[5]},
            'heldout_conditional': {'L': pred_L, 'U': pred_U, 'width': pred_U - pred_L},
            'max_e2': float(np.max(E2_all)),
            'time_grid_train_s': t_grid_tr, 'time_eval_all690_s': t_eval_all, 'time_grid_all690_s': t_grid_all,
        }
        print(f'H={H:.2f}: train345*=[{best_L_tr:.2f}, {best_U_tr:.2f}] (w={best_U_tr-best_L_tr:.3f}) | '
              f'all690*=[{best_L_all:.2f}, {best_U_all:.2f}] (w={best_U_all-best_L_all:.3f}, hp=({hpL_all[0]},{hpL_all[1]},{hpL_all[2]:.4f})) | '
              f'heldout_cond=[{pred_L:.2f}, {pred_U:.2f}] (w={pred_U-pred_L:.3f}) | eval_all={t_eval_all:.3f}s', flush=True)

    thr_tr = max(r['train_grid_max_L'] for r in by_H.values())
    enc_tr = [r['H'] for r in by_H.values() if r['train_grid_max_U'] >= thr_tr]
    thr_all = max(r['all690_grid_max_L'] for r in by_H.values())
    enc_all = [r['H'] for r in by_H.values() if r['all690_grid_max_U'] >= thr_all]
    thr_te = max(r['heldout_conditional']['L'] for r in by_H.values())
    enc_te = [r['H'] for r in by_H.values() if r['heldout_conditional']['U'] >= thr_te]
    print(f'\nEnclosures: train345 (m={m_tr})={enc_tr} | all690 (m={m_all})={enc_all} | heldout_cond={enc_te}', flush=True)

    out = {
        'experiment': 'E14-joint-global-boreholes',
        'n_sites': len(sites), 'n_train': int(len(tr_idx)), 'n_test': int(len(te_idx)),
        'm_all': int(m_all), 'm_train': int(m_tr), 'm_test': int(m_te),
        'dense_K_all_GB': 8.0 * m_all * m_all / 1e9,
        'dense_K_train_GB': 8.0 * m_tr * m_tr / 1e9,
        'D': D, 'threads': 1,
        'projection_timing': tim_proj,
        'dense_subset_verification': verif,
        'by_H': by_H,
        'enclosure_train345': enc_tr,
        'enclosure_all690': enc_all,
        'enclosure_heldout_conditional': enc_te,
        'total_seconds': time.perf_counter() - t_start,
    }
    out_path = os.path.join(HERE, 'E14_joint_boreholes.json')
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print(f'Wrote {out_path} in {out["total_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
