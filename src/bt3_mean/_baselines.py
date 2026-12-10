"""Reference baselines used by the BT3PRAC benchmark."""

from functools import lru_cache
from math import log

import numpy as np
from scipy.special import betaincinv


def geometric_median(points):
    if points.shape[1] == 1:
        return np.median(points, axis=0)
    center = points.mean(axis=0)
    scale = np.median(np.linalg.norm(points - center, axis=1))
    for _ in range(128):
        residuals = points - center
        distance = np.linalg.norm(residuals, axis=1)
        nonzero = distance > 0
        if not np.any(nonzero):
            return center
        inverse = 1 / distance[nonzero]
        direction = np.dot(inverse, residuals[nonzero])
        strength = np.linalg.norm(direction)
        coincident = len(points) - np.count_nonzero(nonzero)
        if strength <= coincident:
            return center
        step = (1 - coincident / strength) * direction / inverse.sum()
        center = center + step
        if np.linalg.norm(step) <= 1e-10 * scale:
            break
    return center


@lru_cache(maxsize=128)
def mom_calibration(n, delta):
    """Choose an odd block count and a radius in population standard deviations."""
    k = np.arange(1, n + 1, 2)
    middle = (k + 1) // 2
    p = betaincinv(middle, middle, delta / 2)
    with np.errstate(divide="ignore", over="ignore"):
        radius_sq = (1 - p) / ((n // k) * p)
    radius_sq[~np.isfinite(radius_sq)] = np.inf
    best = np.argmin(radius_sq)
    if not np.isfinite(radius_sq[best]):
        raise ArithmeticError("Could not compute a finite median-of-means radius")
    return int(k[best]), float(np.sqrt(radius_sq[best]))


def median_of_means(x, delta, geometric=False):
    k, _ = mom_calibration(len(x), delta)
    size = len(x) // k
    means = x[:size * k].reshape(k, size, -1).mean(axis=1)
    return geometric_median(means) if geometric else np.median(means, axis=0)


def catoni(x, delta, variance):
    """Coordinatewise Catoni score root, using a supplied marginal variance."""
    n = len(x)
    l = log(2 / delta)
    # Leading-order Catoni tuning with a finite-sample inflation.
    # The benchmark always has n > 2*l.
    alpha = np.sqrt(2 * l / (n * np.where(variance > 0, variance, 1.) * (1 - 2 * l / n)))
    center = x.mean(axis=0)
    low, high = x.min(axis=0), x.max(axis=0)
    for _ in range(65):
        u = (x - center) * alpha
        a = np.abs(u)
        denominator = 1 + a + .5 * a * a
        score = (np.sign(u) * np.log1p(a + .5 * a * a)).sum(axis=0)
        if np.all(np.abs(score) <= 1e-11 * n):
            return center
        low = np.where(score > 0, center, low)
        high = np.where(score < 0, center, high)
        proposal = center + score / (alpha * ((1 + a) / denominator).sum(axis=0))
        center = np.where((low <= proposal) & (proposal <= high), proposal, (low + high) / 2)
    return center
