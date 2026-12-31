# Changelog

## 0.3.0

- `error_factor` now returns the smaller multipliers of version 6 of the paper, for example 1.3117 instead of 1.4402 at N = 5,000 and delta = 0.05. `mean_interval` uses them, so its intervals are shorter. The one-mean estimator `fit_mean` is unchanged.
- `fit_means` now fits all means and one common scale together (Theorem 2). It works for any sample size and level, and has proved multipliers for d = 2, 3, 5, 10, 20 and 50. Its result has the new fields `scale`, `mass_budget` and `trimmed_mass`.
- Added `compare_means`: intervals for any linear combinations of several means, valid also when they are chosen after looking at the data (Theorem 3).
- **Changed:** the former `fit_means` is now `fit_means_two_step` and returns a `TwoStepFit`.

## 0.2.0

- Added `fit_mean` for the scalar joint location and scale fit and `fit_means` for the vector fit. The vector result shows which branch ran and gives its error multiplier.
- Added `error_factor` for the paper's proved settings and `mean_interval` for one mean with a supplied population variance cap, support range or tail condition.
- Kept the earlier `fit_bt3`, `confidence_interval_bt3`, `fit_fast_b`, `BT3Fit` and `FastBFit` APIs. Added regression checks against saved outputs from the published 0.1.0 wheel.

## 0.1.0

- Released the practical BT3 spectral trim, its interval and the FAST_B reference solver.
