# CovFourier: Gaussian-process learning with two-sided evidence bounds

Release v1.5.0 accompanies the 23 December 2026 revision of *CovFourier: Gaussian-process learning with two-sided evidence bounds for fractional Brownian motion*. It includes corrected evidence bounds, nested-rank refinement, bounds on predictive scores, and new high-rank experiments.

- [Download the v1.5.0 code and data archive](https://github.com/EslamAhmedGaber/fbm-covariance-fourier-expansion/releases/tag/v1.5.0).
- [Reproduction instructions](reproduction/CovFourier_Code_and_Data/README.md), including data sources and requirements.
- [Changes since v1.4.0](CHANGELOG.md).
- [November 2026 release](https://github.com/EslamAhmedGaber/fbm-covariance-fourier-expansion/releases/tag/v1.4.0).

## Quick check

```sh
cd reproduction/CovFourier_Code_and_Data
python -m pip install -r requirements.txt
python reproduce.py check
```

This command runs the engine tests and mathematical checks, then rebuilds the paper's numerical statements from the stored results. Run `python reproduce.py list` for the experiment commands. The asset `CovFourier_Code_and_Data.zip` matches the archive supplied with the December manuscript.

