"""Fixed-design simulation of paired predictive log scores from blurred camera tracks.
Uses the numerical core code/cfgp/core.py of CovFourier_code_and_data.zip (release v1.4.0).
All files are written beside this script.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
import csv
import hashlib
import json
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular

OUT = Path(__file__).resolve().parent
ROOT = Path(os.environ["COVFOURIER_PROJECT_ROOT"]).resolve() if "COVFOURIER_PROJECT_ROOT" in os.environ else OUT.parents[2]
sys.path.insert(0, str(ROOT / "code"))
from cfgp import core as C

M = 240
TRAIN = 200
DRAWS = 200
TAU = 0.07
HS = (0.5, 0.75)
RANKS = (32, 64, 128)
SEED = 20261113
rng = np.random.default_rng(SEED)
L2PI = np.log(2*np.pi)

def log_gaussian(Y, factor, means=0.0):
    solved = solve_triangular(factor, Y-means, lower=True)
    return -0.5 * (np.sum(solved**2, axis=0) + 2*np.log(np.diag(factor)).sum() + len(Y)*L2PI)

def brownian_innovations(Y, starts, ends):
    # Hidden state = Brownian position at the last exposure end.
    mu = np.zeros(Y.shape[1])
    P, last = 0.0, 0.0
    scores = []
    for y, a, b in zip(Y, starts, ends):
        h = b-a
        P += a-last
        var_y = P+h/3+TAU**2
        cross = P+h/2
        d = y - mu
        scores.append(-0.5*(L2PI+np.log(var_y)+d*d/var_y))
        mu += cross/var_y*d
        P = P+h-cross**2/var_y
        last = b
    return np.sum(scores[TRAIN:], axis=0)

# Unequal frame gaps and exposure durations. End times are in units of total duration.
ends = np.cumsum(rng.uniform(0.8, 1.2, M))
ends /= ends[-1]
spacing = np.diff(np.r_[0., ends])
starts = ends-spacing*rng.uniform(0.45, 0.85, M)
full = C.Boxes(starts, ends)
training = full.subset(np.arange(TRAIN))
responses, covs, refs = {}, {}, {}
fresh = []
for H in HS:
    K = full.K(H)
    covs[H] = 0.5*(K+K.T) + TAU**2*np.eye(M)
    factor = cholesky(covs[H], lower=True)
    responses[H] = factor @ rng.standard_normal((M, DRAWS))
Y = np.column_stack([responses[H] for H in HS])
for H in HS:
    cov = covs[H]
    fj = cholesky(cov, lower=True)
    ft = cholesky(cov[:TRAIN,:TRAIN], lower=True)
    exact_diff = log_gaussian(Y, fj) - log_gaussian(Y[:TRAIN], ft)
    k_cross = cov[TRAIN:, :TRAIN]
    mu = k_cross @ cho_solve((ft, True), Y[:TRAIN])
    cv = cov[TRAIN:, TRAIN:] - k_cross @ cho_solve((ft, True), k_cross.T)
    conditional = log_gaussian(Y[TRAIN:], cholesky(0.5*(cv+cv.T), lower=True), mu)
    refs[H] = conditional
    fresh.append(float(np.max(np.abs(exact_diff - conditional))))
    assert fresh[-1] < 1e-7
ss = brownian_innovations(Y, starts, ends)
ss_gap = float(np.max(abs(ss-refs[0.5])))
assert ss_gap < 3e-5, ss_gap
data = {}
records = []
where = [(h, slice(i*DRAWS, (i+1)*DRAWS)) for i,h in enumerate(HS)]
exact_delta = refs[0.75] - refs[0.5]
def write_row(name, D, h, s, lo, hi, approx):
    lo, hi, approx = np.asarray(lo), np.asarray(hi), np.asarray(approx)
    e = exact_delta[s]
    resolved_pos = (lo>0)
    resolved_neg = (hi<0)
    rec = dict(method=name, D=D, generating_H=h, paths=len(e),
              exact_selects_persistent=int((e>0).sum()), resolved_persistent=int(resolved_pos.sum()),
              resolved_brownian=int(resolved_neg.sum()),
              unresolved=int(len(e)-resolved_pos.sum()-resolved_neg.sum()),
              wrong_certified=int(np.count_nonzero((resolved_pos & (e<=0)) | (resolved_neg & (e>=0)))),
              min_dense_minus_lower=float((e-lo).min()), min_upper_minus_dense=float((hi-e).min()),
              median_width_nats=float(np.median(hi-lo)), median_exact_contrast_nats=float(np.median(e)),
              median_score_abs_error=float(np.median(abs(approx-e))))
    assert min(rec["min_dense_minus_lower"], rec["min_upper_minus_dense"]) > -1e-6
    assert rec["wrong_certified"] == 0
    records.append(rec)

for D in RANKS:
    pred = {}
    for H in HS:
        basis = C.CFBasis(H, D-2)
        # Training is a prefix of the joint design, both using the very same features.
        moments = full.moments(H, basis.Naux)
        feats_all = C.cf_features(full, basis, B=moments)
        feats_tr = C.Features(feats_all.Gamma[:TRAIN], feats_all.e2[:TRAIN])
        z = np.arange(1,D+1,dtype=float)/D
        ip_all = C.ip_features(full, H, z)
        ip_tr = C.Features(ip_all.Gamma[:TRAIN], ip_all.e2[:TRAIN])
        for tag, ch, tr in (("CF", feats_all, feats_tr),("IP", ip_all, ip_tr)):
            j = C.bracket(ch, Y, TAU**2, majorant=C.CFMajorant(full, basis, ch) if tag=="CF" else None, working=False)
            t = C.bracket(tr, Y[:TRAIN], TAU**2, majorant=C.CFMajorant(training, basis, tr) if tag=="CF" else None, working=False)
            for label, U in ((["CF_directional", "U"], ["CF_trace", "U0"]) if tag=="CF" else (["IP_trace","U0"],)):
                lo, hi = j["Ld"] - t[U], j[U] - t["Ld"]
                lower_difference = j["Ld"]-t["Ld"]
                assert np.all(lo <= refs[H]+1e-6) and np.all(hi>=refs[H]-1e-6)
                pred[(H,label)]=(lo,hi,lower_difference)
                for key, vals in zip(("lo","hi","diff_L"), pred[(H,label)]):
                    data[f"{D}_{H}_{label}_{key}"]=vals
            # Both families receive the same stronger reference if full K products are affordable.
            K = covs[H] - TAU**2 * np.eye(M)
            for size, feat, resp, prefix in [(M,ch,Y,"joint"),(TRAIN,tr,Y[:TRAIN],"training")]:
                b = C.bracket(feat,resp,TAU**2,majorant=C.ExactMajorant(K[:size,:size],feat),working=False)
                if prefix == "joint":
                    joint = b
                else:
                    low, high = joint["Ld"]-b["U"], joint["U"]-b["Ld"]
                    assert np.all(low <= refs[H]+1e-6) and np.all(high >= refs[H]-1e-6)
                    label_k = tag+"_kernel_product"
                    pred[(H,label_k)] = (low,high,joint["Ld"]-b["Ld"])
                    for key, vals in zip(("lo","hi","diff_L"),pred[(H,label_k)]):
                        data[f"{D}_{H}_{label_k}_{key}"] = vals
    for label in ("CF_directional","CF_trace","IP_trace","CF_kernel_product","IP_kernel_product"):
        l0,u0,p0 = pred[(0.5,label)]
        l1,u1,p1 = pred[(0.75,label)]
        for h,s in where:
            write_row(label, D,h,s,(l1-u0)[s],(u1-l0)[s],(p1-p0)[s])
            write_row(label+"_exact_Brownian",D,h,s,(l1-ss)[s],(u1-ss)[s],(p1-ss)[s])
for H, values in refs.items(): data[f"exact_{H}"] = values
data.update(Y=Y, starts=starts, ends=ends, brownian_innovations_scores=ss)
np.savez_compressed(OUT/"paired_scores.npz", **data)
with (OUT/"camera_results.csv").open("w", encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
record={"m":M,"train":TRAIN,"test":M-TRAIN,"paths_per_truth":DRAWS,"seed":SEED,
        "tau":TAU, "H_candidates":HS,"D":RANKS,
        "scale":1,"time_horizon":1,"origins":"known zero","grid_design":"seeded irregular non-overlapping uniform exposures, same design for every path and model",
        "max_abs_direct_conditional_vs_joint_minus_train":max(fresh),"max_abs_innovations_vs_dense":ss_gap,
        "source_sha256":hashlib.sha256((ROOT/"code"/"cfgp"/"core.py").read_bytes()).hexdigest(),
        "rows":records}
(OUT/"camera_results.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
for r in records: print(r["method"],r["D"],r["generating_H"],r["resolved_persistent"]+r["resolved_brownian"],round(r["median_width_nats"],3))
print("independent dense and state references",max(fresh),ss_gap)

