# bt3-robust-mean

A few very large observations can throw the sample average far off. This package estimates means from such data and tells you how large the error can be. It assumes only that the variance is finite, and it does not need to know the variance.

It accompanies the paper *Finite-sample bounds for mean estimation with an estimated scale* by Bogdan Rubtsov ([arXiv:2612.09049](https://arxiv.org/abs/2612.09049)).

```sh
python -m pip install bt3-robust-mean
```

## One mean

```python
import numpy as np
from bt3_mean import fit_mean, error_factor

x = np.random.default_rng(1).pareto(2.2, 5000)
fit = fit_mean(x, delta=0.001)
print(fit.location, fit.scale)      # the estimate and the fitted scale
print(fit.weights_removed.max())    # how much of an observation was discarded

print(error_factor(5000, 0.001))    # 1.1478
```

With probability at least `1 - delta` the error is at most

    K * sigma * sqrt(2 * log(1/delta) / N),    K = error_factor(N, delta),

where `sigma` is the standard deviation of the population. For Gaussian data the ordinary average has this bound with K = 1. Here K is 1.1478 at N = 5,000 and delta = 0.001, for every distribution with a finite variance. Under the same assumption the best general bound for the ordinary average, Chebyshev's, is more than seven times larger.

## Several means, and comparisons chosen after looking at the data

```python
from bt3_mean import fit_means, compare_means

X = np.random.default_rng(2).standard_t(3, (5000, 5))    # one observation per row
fit = fit_means(X, delta=0.01)
print(fit.location, fit.error_factor)

best, worst = fit.location.argmax(), fit.location.argmin()
contrast = np.zeros(5)
contrast[best], contrast[worst] = 1, -1
print(compare_means(X, contrast, delta=0.01, variance_bound=3))
```

The bound holds for all linear combinations of the means at once. You may therefore look at the data first and decide afterwards which groups to compare. `variance_bound` is a cap on the population variance in every direction.

## Intervals

The error bound contains the unknown `sigma`. A finite variance alone does not give a confidence interval, because a sample can miss rare large values. `mean_interval` and `compare_means` need one more piece of information:

| You know | Pass |
| --- | --- |
| a cap V on the population variance | `variance_bound=V` |
| the smallest and largest possible value (one mean only) | `value_range=(a, b)` |
| a bound on the share of the variance that comes from rare large values | `tail=(tau, theta)`, condition (2.6) of the paper |

The tail interval compares observations 1 and 2, 3 and 4, and so on. Do not sort the data first.

## Where the bounds are proved

`error_factor(N, delta, d)` returns the multipliers of Table 2 (one mean) and Table 9 (several means).

| | One mean | Several means |
| --- | --- | --- |
| N | 100, 200, 500, 2,000, 5,000, 20,000, 50,000 | 500, 2,000, 5,000, 20,000, 50,000 |
| delta | 0.05, 0.01, 0.001, 0.0001, 0.000001 | the same |
| d | 1 | 2, 3, 5, 10, 20, 50 |

For another sample size, discard observations, chosen without looking at their values, until you reach the next smaller N. For another delta, use the next smaller one. The fits themselves run for any N and delta. `d=12`, `delta=0.0008` is also available at N = 14,000 and 15,000.

The theorems concern the exact minimizer and independent observations. The package computes the minimizer in floating point and checks its equations; it raises `ArithmeticError` if they are not met.

## Earlier methods

`fit_means` used the two-step method of version 5 of the paper until release 0.2.0. That method is now `fit_means_two_step`. The methods of release 0.1.0, `fit_bt3`, `confidence_interval_bt3` and `fit_fast_b`, are unchanged.

## License

MIT. The invoice data in `tests/data` come from the UCI Online Retail data set (CC BY 4.0).
