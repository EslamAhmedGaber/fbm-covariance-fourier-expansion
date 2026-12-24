# CovFourier: code, protocol, results and public data

Code and stored results of the manuscript "CovFourier: Gaussian-process learning with two-sided evidence bounds for
fractional Brownian motion" and of its Supplementary Material. Candidate for release v1.5.1; `CHANGELOG.md` lists the
changes since releases v1.5.0 and v1.4.0.

## Quick check

    pip install -r requirements.txt
    python reproduce.py check          tests, checks of the mathematical statements, numbers and tables of the paper
    python reproduce.py paper          figures and the three PDFs (needs a TeX distribution with elsarticle)
    python reproduce.py list           every experiment with its command and approximate time

`check` recomputes nothing expensive: it compares the engine with 50-digit arithmetic, evaluates both sides of the
theorems in 40-digit arithmetic, and rebuilds every table and number of the paper from the stored results. It stops if a
comparison stated in the paper is not supported by them.

## Contents

| Path | Content |
|---|---|
| `code/cfgp/core.py` | features, exact residual energies, evidence interval, restricted likelihood, baselines |
| `code/cfgp/refine.py` | nested levels (Proposition 2), residual products (Theorem 3), predictive interval (Theorem 4), progressive narrowing (Algorithm 2) |
| `code/fast_moments.py` | asymptotic-spectral moments of point values and window averages (Section 2.3) |
| `code/covfourier/` | cosine Gram matrix, Kummer functions and heat kernels (unchanged copy of the public package v1.3.0) |
| `code/experiments/` | one script per planned experiment E1-E11; designs and seeds in `common.py` |
| `refinement/` | analyses at higher rank: `all_moment_rank.py` (Tables 2, 3), `learn_hurst_full_rank.py`, `idea.py` (Figure 1), `camera_adaptive.py` (Table 4), `rivers_full_rank.py`, `boreholes_*.py` (Table 5), `timing.py`, `streaming.py`; `extended.py` is a double-double reference |
| `additional_analyses/` | E13 comparison with conjugate-gradient bounds and FITC, camera simulation with difference bounds, first joint borehole model at rank 258 |
| `tests/test_engine.py` | 101 regression cases against 50-digit evidences |
| `proofs/check_statements.py` | 113 checks of theorems, propositions and corollaries in 40-digit arithmetic |
| `experiments/PROTOCOL.md` | designs, seeds, metrics and criteria fixed before E1-E12, and all later changes |
| `results/`, `refinement/results/`, `additional_analyses/*/results/` | stored results (JSON, some arrays as NPZ) |
| `manuscript/` | templates of the paper, the Supplementary Material, the cover letter, the highlights and the companion note; `make_numbers.py`, `make_figures.py`, `build.py` |
| `04_DATA/` | public data used by the river and borehole studies, see `04_DATA/README_data_sources.md` |
| `borehole_model/` | borehole modules and stored site selection of the public package v1.3.0 |

## Data

CAMELS-US daily streamflow of the 12 candidate basins (Newman et al. 2015, Addor et al. 2017; doi:10.5065/D6MW2F4D,
CC BY 4.0) and the 2016 NOAA/NCEI borehole profiles (Huang and Pollack) are included. Repeating the borehole site
selection also needs CRUTEM5 (CRUTEM.5.2.0.0, (c) British Crown Copyright, Met Office, Open Government Licence v3): place
`CRUTEM.5.2.0.0.anomalies.nc` and the station files in `04_DATA/CRUTEM5/` (http://www.metoffice.gov.uk/hadobs/crutem5,
147 MB, not included). The selected sites are stored, so the borehole results can be recomputed without it.

## Notes

- Scripts write only inside this folder, except for the cache of the higher-rank studies, whose folder is set by the
  environment variable `COVFOURIER_CACHE` (about 2 GB for the boreholes).
- Results were computed with Python 3.12.4, NumPy 2.2.6, SciPy 1.14.1; E3 and E5-E8 with Python 3.11, NumPy 2.4, SciPy 1.17.
  Other versions change the last digits. Simulated data sets agree between the two environments to 6e-12.
- Times depend on the machine. `timing.py` and `streaming.py` use one BLAS thread; `timing.py` repeats blocks during
  which a reference task slows by more than 25 %.
- The intervals carry rounding allowances from a first-order model; they are not interval arithmetic.
