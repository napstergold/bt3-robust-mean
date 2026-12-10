# BT3 robust mean estimation

`bt3-robust-mean` packages the practical mass-calibrated spectral trim (BT3) and a fast
certified reference solver. Both estimate the ordinary population mean, including the
contribution of real tail events. Input rows should be independent draws from the
same distribution with finite covariance. Use meaningful units and rescale
extreme-magnitude data before fitting to avoid floating-point overflow or underflow.

## Install

Requires Python 3.10 or later. The import name is `bt3_mean`.

```sh
python -m pip install bt3-robust-mean
python -B -W error -m unittest discover -s tests
```

## Practical estimator

```python
from bt3_mean import fit_bt3

x = [12, 19, 24, 28, 35, 41, 55, 94, 110, 850, 2200, 28_000]
print(fit_bt3(x).location[0])
```

`fit_bt3(sample, delta=0.01, *, spectral_steps=1, variance_bound=None, value_range=None)`
accepts a one-dimensional scalar sample or a two-dimensional array with one
observation per row. It returns a `BT3Fit`.

| Field | Meaning |
| --- | --- |
| `location` | Estimated mean as an array of length `d`, including when `d=1`. |
| `scale` | Square root of the leading eigenvalue of retained scatter per main row, centered at the pilot. |
| `trimmed_mass` | Sum of removed weights. The target is `log(1/delta)/3`. The sparse branch removes fewer residuals and returns the pilot. |
| `gap_per_mass` | Floating-point primal–dual gap for the chosen trial penalty, divided by the trim mass. |
| `variance_bound_radius` | Scalar half-width when a variance bound or value range is supplied. Defaults to `None`. |

The practical estimator uses the first `ceil(sqrt(N*log(1/delta)))` rows for
the pilot and fits weights to the remaining rows. The default does one spectral
update after the isotropic trial. With `spectral_steps=0` it uses just that
initial trial. Invalid confidence levels, insufficient sample sizes, empty
feature axes and nonfinite inputs raise `ValueError`. Arithmetic uses
ordinary floating point. The practical defaults bypass the guards of the
asymptotic BT3 theorem. [BT3 theorem and solver](https://arxiv.org/abs/2612.09049v2)

## Confidence intervals with a population bound

```python
from bt3_mean import confidence_interval_bt3

# The application guarantees every possible observation is in [0, 30_000].
lower, upper = confidence_interval_bt3(x, delta=0.05, value_range=(0, 30_000))
```

For scalar iid data, supply exactly one of `value_range=(a, b)` with known
finite population support bounds or `variance_bound=V` with a known finite
upper bound on the population variance. The range gives the variance bound
`(b - a)**2 / 4`. The interval contains the calibrated median-of-means interval
and has finite-sample coverage at least `1 - delta` in exact arithmetic under
the supplied bound. To get the estimate and half-width from a single fit,
pass the same bound to `fit_bt3`.

Finite variance alone cannot give a nontrivial confidence interval for the
population mean with uniform finite-sample coverage. A rare, arbitrarily
large observation can shift the population mean while leaving the observed
sample unchanged with high probability. Requesting an interval without a
bound raises `ValueError`. The sample variance and observed extrema do not
certify population bounds. [Bahadur–Savage (1956)](https://doi.org/10.1214/aoms/1177728077)

## Fast certified solver

```python
from bt3_mean import fit_fast_b

reference = fit_fast_b([[value] for value in x], ell=7)
print(reference.location, reference.path)
```

`fit_fast_b(sample, ell, *, rng=None, numerical_budget=None,
trial_sketch_rank=None)` accepts an `N × d` array and a positive integer
confidence input `ell`, in base-two log units. It returns a `FastBFit`
with the estimate, block counts, trial and iteration counts, and solver path.
Inspect `path` on every call. `"guard"` means the reference guards fired and
the result is the sample mean. `"sparse"` means it returned the pilot.
The demo setting `numerical_budget` enables the upstream benchmark solver
with looser guards. A spent solver budget can raise `ArithmeticError`.
A supplied NumPy generator enables sketch trials subject to rank and
floating-point certificate checks.

## Online Retail benchmark

The table shows absolute-error quantiles in GBP across 50,000 iid resamples
per sample size from 19,959 processed invoices. The target is the empirical
mean gross invoice amount. [UCI Online Retail](https://doi.org/10.24432/C5BW33)

| Sample size | Quantile | BT3 | Sample mean | Median of means | 1% trim | 1% winsor |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 99% | 169.76 | 582.64 | 184.01 | 171.77 | 163.40 |
| 256 | 99.9% | 202.21 | 768.22 | 215.45 | 194.73 | 232.47 |
| 1,024 | 99% | 100.61 | 191.42 | 112.25 | 139.32 | 113.39 |
| 1,024 | 99.9% | 123.71 | 296.87 | 136.44 | 153.87 | 130.33 |

The sample mean's tail errors were 1.9–3.8 times BT3's. BT3 beat median
of means in all four cells. Trimming and winsorization each had one cell
with lower error than BT3 at `n=256`, and BT3 led both at `n=1,024`.
These numbers describe resampling from one retailer's invoices.

The source distribution includes `RESULT.md`, the replay script and the
full CSV with Monte Carlo uncertainty. Install `.[benchmark]` to replay
the separately downloaded UCI workbook.

The reference solver comes from `paper_fast_sharp_mean/code/fast_b.py`.
The practical estimator and baseline routines come from
`paper_efficient_sharp_mean/practical/`.


## Citation

B. Rubtsov, *Unknown-scale sharp mean estimation under finite covariance*, arXiv:2612.09049.

## License

MIT. Author: Bogdan Rubtsov (ORCID 0009-0003-0728-2805).
