"""A floating-point, mass-calibrated BT3 estimator."""

from dataclasses import dataclass
from math import ceil, isfinite, log, sqrt

import numpy as np
from scipy.optimize import brentq

from ._baselines import geometric_median, median_of_means, mom_calibration


@dataclass(frozen=True)
class BT3Fit:
    location: np.ndarray
    scale: float
    trimmed_mass: float
    gap_per_mass: float
    variance_bound_radius: float | None = None


def _mass_weights(scores, mass):
    """Solve sum(min(1, scores / cutoff)) = mass for a fixed shape."""
    k = ceil(mass)
    top = np.partition(scores, scores.size - k)
    bottom = top[:-k].sum()
    largest = np.sort(top[-k:])[::-1]
    remaining = bottom + np.cumsum(largest[::-1])[::-1]
    cutoffs = remaining / (mass - np.arange(k))
    j = np.flatnonzero(cutoffs >= largest)[0]
    cutoff = cutoffs[j]
    return cutoff, np.minimum(scores, cutoff) / cutoff


def _spectral_fit(rows, mass, steps):
    n, d = rows.shape
    norm_sq = np.einsum("ij,ij->i", rows, rows)
    scores = norm_sq / d
    best_gap = np.inf
    for step in range(steps + 1):
        cutoff, weights = _mass_weights(scores, mass)
        scatter = np.dot(rows.T, (1 - weights[:, None]) * rows)
        eigenvalues, vectors = np.linalg.eigh(scatter)
        top = max(0., eigenvalues[-1])
        # Weights are the exact box response for this trial shape and trace.
        # The spectral variational formula gives the floating-point duality gap.
        fit_energy = np.dot(1 - weights, scores)
        gap = max(0., (top - fit_energy) / cutoff)
        if gap < best_gap:
            best_gap, best_weights, best_top = gap, weights, top
        if step == steps or gap <= 1e-8 * mass:
            break
        directional_scores = np.einsum("ij,j->i", rows, vectors[:, -1]) ** 2
        slope = (directional_scores - scores) / cutoff

        def derivative(fraction):
            retention = np.clip(1 - scores / cutoff - fraction * slope, 0., 1.)
            return np.dot(slope, retention)

        limit = 1. if np.count_nonzero(directional_scores) > mass else .95
        fraction = limit if derivative(limit) >= 0. else brentq(derivative, 0., limit, xtol=1e-4)
        # Convex mixing preserves the PSD, trace-one density without forming it.
        scores = (1 - fraction) * scores + fraction * directional_scores
    return best_weights, sqrt(best_top / n), best_gap


def fit_bt3(sample, delta=.01, *, spectral_steps=1, variance_bound=None, value_range=None):
    """Estimate the population mean from independent, identically distributed rows.

    For scalar data, optionally supply a population variance upper bound or
    the population support endpoints. The retained scale and gap describe
    the numerical fit.
    """
    x = np.asarray(sample, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("sample must contain finite vectors")
    delta = float(delta)
    if (not 0 < delta < 1 or not isinstance(spectral_steps, (int, np.integer))
            or isinstance(spectral_steps, bool) or spectral_steps < 0):
        raise ValueError("expected 0 < delta < 1 and a nonnegative integer step count")
    std_bound = None
    if variance_bound is not None or value_range is not None:
        if x.shape[1] != 1:
            raise ValueError("a confidence interval requires scalar data")
        if variance_bound is not None and value_range is not None:
            raise ValueError("supply only one of variance_bound or value_range")
    if variance_bound is not None:
        try:
            variance_bound = float(variance_bound)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("variance_bound must be finite and nonnegative") from error
        if not isfinite(variance_bound) or variance_bound < 0:
            raise ValueError("variance_bound must be finite and nonnegative")
        std_bound = sqrt(variance_bound)
    if value_range is not None:
        try:
            if isinstance(value_range, (str, bytes)):
                raise TypeError
            lower, upper = map(float, value_range)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("value_range must be a pair of finite population bounds") from error
        if not isfinite(lower) or not isfinite(upper) or lower > upper:
            raise ValueError("value_range must be finite and ordered (lower, upper)")
        if np.any(x < lower) or np.any(x > upper):
            raise ValueError("sample contains values outside value_range")
        # Popoviciu's inequality bounds the population standard deviation.
        std_bound = upper / 2 - lower / 2
    confidence = -log(delta)
    n = len(x)
    pilot_size = ceil(sqrt(n * confidence))
    mass = confidence / 3
    if pilot_size < 1 or n - pilot_size <= mass:
        raise ValueError("sample is too small for this confidence input")
    blocks = min(pilot_size, ceil(confidence))
    block_size = pilot_size // blocks
    block_means = x[:blocks * block_size].reshape(blocks, block_size, -1).mean(axis=1)
    pilot = geometric_median(block_means)
    residuals = x[pilot_size:] - pilot
    norm_sq = np.einsum("ij,ij->i", residuals, residuals)
    kth = len(residuals) - ceil(mass)
    q = np.partition(norm_sq, kth)[kth]
    if q == 0:
        location, scale, gap = pilot, 0., 0.
        trimmed_mass = float(np.count_nonzero(norm_sq))
    else:
        unit = sqrt(q)
        weights, normalized_scale, gap = _spectral_fit(residuals / unit, mass, spectral_steps)
        location = pilot + np.dot(1 - weights, residuals) / len(residuals)
        scale = normalized_scale * unit
        trimmed_mass = float(weights.sum())

    bound_radius = None
    if std_bound is not None:
        _, multiplier = mom_calibration(n, delta)
        # Evaluate the shift without rounding two large, nearby locations.
        shift = median_of_means(x - location, delta)[0]
        bound_radius = std_bound * multiplier + abs(float(shift))
        if not isfinite(bound_radius):
            raise ArithmeticError("confidence radius overflowed; rescale the data and bound")
    return BT3Fit(location, scale, trimmed_mass, gap / mass, bound_radius)


def confidence_interval_bt3(sample, delta=.01, *, variance_bound=None, value_range=None,
                           spectral_steps=1):
    """Return the scalar BT3-centered interval as (lower, upper).

    Supply exactly one population bound. With a valid bound, the
    median-of-means construction has coverage at least 1 - delta in exact
    arithmetic for iid observations.
    """
    if (variance_bound is None) == (value_range is None):
        raise ValueError("supply exactly one of variance_bound or value_range for a confidence interval")
    fit = fit_bt3(sample, delta, spectral_steps=spectral_steps,
                  variance_bound=variance_bound, value_range=value_range)
    center = float(fit.location[0])
    radius = fit.variance_bound_radius
    lower, upper = center - radius, center + radius
    if not isfinite(lower) or not isfinite(upper):
        raise ArithmeticError("confidence interval overflowed; rescale the data and bound")
    return lower, upper
