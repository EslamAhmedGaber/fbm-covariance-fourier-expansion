# Changes since release v1.5.0 (candidate for v1.5.1)

Only `manuscript/`, this file, `README.md` and the manifest changed. The companion paper is cited by its new title, "CosChaos:
removing the truncation barrier of Wiener chaos solvers for fractional Brownian motion", and the note for the editor and reviewers
describes its current version. The corresponding author is Sroor M. Elnady; authors and their order are unchanged. Code, data, results, tables and figures are those of v1.5.0.

# Changes in release v1.5.0 since v1.4.0

## Corrections of the engine (`code/cfgp/core.py`)

- Interval ends now include rounding allowances (residual energies, residual norm, quadratic form, log-determinant). At very
  small noise the earlier version could return an interval that missed the exact evidence by more than rounding error.
- Quadratic forms are solved with one step of iterative refinement. A noise variance below `m * eps * max K_ii`, where the
  matrix is numerically singular, now raises an error instead of returning a value.
- The directional term uses `a^2/(a+b)` instead of `a-b`. It is never smaller and stays positive for every `b`.

## New mathematics and code

- `code/cfgp/refine.py`: nested levels from one moment matrix, products by the residual covariance with an error bound,
  predictive intervals, progressive narrowing of a set of candidates.
- `code/fast_moments.py` (from the additional analyses) is part of the main code.
- `refinement/extended.py`: double-double matrix products and Cholesky factorisation for reference values.

## New or repeated analyses

- E1, E4, E10, E13 and the camera simulation were repeated with the corrected engine; E1 counts violations without tolerance.
- Ranks 1016-2048: comparison (`all_moment_rank.py`), learning the Hurst index, camera rankings, rivers, boreholes.
- Joint borehole model: continuous optimisation of the scales instead of a grid whose edges held the fits, interval widths
  below 0.3 nats instead of about 100, amplitude limits stated.
- Times: `timing.py` and `streaming.py` repeat a block when a reference task slows by more than 25 %.

## Checks

- `tests/test_engine.py`: 101 cases against 50-digit evidences.
- `proofs/check_statements.py`: 113 statements in 40-digit arithmetic, independent of the engine.
- `manuscript/`: every table and reported result is inserted from the stored files; a comparison that they do not support stops
  the build.

## Removed

- Figure scripts and figures of v1.4.0, results used only by them (`F1_idea.json`, `E12_cost_model.json`), and the earlier
  timing files. They remain in release v1.4.0.
