# Code

- `cfgp/core.py` - features (CovFourier coordinates, residual energies), evidence interval (diagonal and trace lower bounds,
  trace and directional upper bounds), restricted likelihood, profiles, baselines (exact evidence, inducing points,
  optimised pseudo-inputs, best rank-D approximation).
- `cfgp/refine.py` - nested levels from one moment matrix, products by the residual covariance with an error bound,
  two-sided quadratic forms, predictive intervals, progressive narrowing.
- `fast_moments.py` - asymptotic-spectral moments of point values and window averages.
- `covfourier/` - unchanged copy of the public CovFourier package, release v1.3.0 (closed-form moments, cosine Gram).
- `experiments/` - one script per experiment of `experiments/PROTOCOL.md`; `common.py` holds designs, seeds and logging.

Usage: `python experiments/e1_bracket_exact.py P 0.75` (kinds P, W, S; Hurst indices optional) writes
`results/<name>.json` and a log in `logs/`. E3 for windows and heat kernels was run with `E3_MS=1000,10000`. E6 needs a
scratch folder: `python experiments/e6_scale.py <scratch_dir> 0.75` (about 4 GB). E7 reads the CAMELS files under `04_DATA`;
E8 reads the NOAA profiles under `04_DATA`, the bundled `borehole_model/` modules and CRUTEM5 for the site selection.
E12 (times of the direct Kummer moments) is superseded by `refinement/timing.py`.
