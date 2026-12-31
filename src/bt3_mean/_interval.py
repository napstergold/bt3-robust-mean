"""Scalar confidence intervals from Theorems 1 and 3."""

from math import inf, isfinite, ldexp, log, nextafter, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy

from ._joint import _SCALAR, _center_rows, _integer, _risk, _sample, error_factor, fit_mean


def _variance_scale(x, variance_bound, value_range):
    if variance_bound is not None:
        try:
            bound = float(variance_bound)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("variance_bound must be finite and nonnegative") from error
        if not isfinite(bound) or bound < 0:
            raise ValueError("variance_bound must be finite and nonnegative")
        if bound == 0 and np.any(x != x[0]):
            raise ValueError("a zero variance bound requires constant observations")
        return sqrt(bound)
    try:
        if isinstance(value_range, (str, bytes)):
            raise TypeError
        low, high = map(float, value_range)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("value_range must contain two finite population bounds") from error
    if not isfinite(low) or not isfinite(high) or low > high:
        raise ValueError("value_range must be finite and ordered")
    if np.any((x < low) | (x > high)):
        raise ValueError("sample contains values outside value_range")
    span = high - low
    if isfinite(span):
        return span / 2 if span / 2 > 0 or span == 0 else span
    return high / 2 - low / 2


def _tail_factor(m, tail, alpha, trim):
    """The factor f of Section 2.4 for m pairs, or None if there is none."""
    try:
        if isinstance(tail, (str, bytes)):
            raise TypeError
        tau, theta = map(float, tail)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("tail must be a pair (tau, theta)") from error
    if not isfinite(tau) or not 0 <= theta < 1 or tau <= 1 - theta:
        raise ValueError("tail requires finite tau > 1 - theta and 0 <= theta < 1")
    if not 0 <= trim < m:
        raise ValueError("trim must be a nonnegative integer smaller than the number of pairs")
    p = (1 - theta) / tau
    low = trim / m
    if not low < p < 1:
        return None

    def excess(z):
        kl = xlogy(z, z) - xlogy(z, p) + xlogy(1 - z, (1 - z) / (1 - p))
        return m * kl + log(alpha)

    if excess(low) <= 0:
        return None
    endpoint = brentq(excess, low, p, xtol=1e-15)
    f = tau * (endpoint - low)
    return f if f > 0 else None


def _tail_radius(x, multiplier, tail, alpha, trim):
    m = len(x) // 2
    f = _tail_factor(m, tail, alpha, trim)
    if f is None:
        return inf
    differences, exponent = _center_rows(x[:2*m:2], x[1:2*m:2])
    kept = np.partition(np.abs(differences), m - trim - 1)[:m - trim]
    # Cancel the pair normalization and the fixed denominator before rescaling.
    radius = multiplier * float(np.hypot.reduce(kept)) / sqrt(2 * m * f)
    try:
        return ldexp(radius, exponent)
    except OverflowError:
        return inf


def mean_interval(x, delta=0.05, *, variance_bound=None, value_range=None,
                  tail=None, fit_risk=None, trim=0):
    """Return (lower, upper) at total failure probability delta.

    Give a population variance cap, a known support range, or the paper's
    pair-difference tail condition as (tau, theta). In the tail case,
    fit_risk chooses a Table 2 level below delta, leaving delta - fit_risk
    for the variance bound. By default use the largest eligible table risk.
    The tail calculation can delete the largest trim pair differences. It pairs
    observations 1 and 2, 3 and 4, and so on, so do not sort the sample.
    When it cannot bound the variance the interval is the whole real line.
    """
    x, delta = _sample(x, 1), _risk(delta)
    trim = _integer(trim, "trim")
    if sum(option is not None for option in (variance_bound, value_range, tail)) != 1:
        raise ValueError(
            "Supply exactly one of variance_bound, value_range or tail. "
            "Finite variance alone gives no nontrivial uniformly valid interval from one sample."
        )
    if tail is None:
        if fit_risk is not None or trim != 0:
            raise ValueError("fit_risk and trim are for the tail interval")
        risk = delta
    elif fit_risk is None:
        options = [risk for n, risk in _SCALAR if n == len(x) and risk < delta]
        if not options:
            raise ValueError("tail needs a Table 2 setting with fit_risk below total delta")
        risk = max(options)
    else:
        risk = _risk(fit_risk)
        if risk >= delta:
            raise ValueError("fit_risk must be below total delta")
    multiplier = error_factor(len(x), risk) * sqrt(-2 * log(risk) / len(x))

    if tail is None:
        radius = multiplier * _variance_scale(x, variance_bound, value_range)
    else:
        radius = _tail_radius(x, multiplier, tail, delta - risk, trim)
    if not isfinite(radius):
        return -inf, inf
    location = fit_mean(x, risk).location
    # Even a radius rounded down to zero can require distinct float endpoints.
    if radius == 0 and np.all(x == x[0]):
        return location, location
    return nextafter(location - radius, -inf), nextafter(location + radius, inf)
