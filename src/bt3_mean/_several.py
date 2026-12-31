"""Several means with one common scale: the estimator (2.1) and Theorems 2 and 3."""

from dataclasses import dataclass
from math import inf, isfinite, ldexp, log, sqrt
from typing import Optional

import numpy as np

from ._joint import _SEVERAL, _center_rows, _integer, _restore, _risk, _sample, error_factor


@dataclass(frozen=True)
class MeansFit:
    """Location vector, common fitted scale, and the fraction discarded from each row.

    error_factor is the proved multiplier K, or None outside the paper's tables.
    """

    location: np.ndarray
    scale: float
    weights_removed: np.ndarray
    mass_budget: float
    error_factor: Optional[float]

    @property
    def trimmed_mass(self):
        """Total weight removed."""
        return float(self.weights_removed.sum())


def _budget(n, d, delta):
    """The rule (2.5), rounded to two decimals."""
    log_risk = -log(delta)
    c = 0.8 if n < 2000 else 0.9 if n < 5000 else 1.0
    return round(max(c * sqrt(d * log_risk), 0.38 * log_risk), 2)


def _zero_scale(x, q):
    """Return the fitted row and its copies when the fitted scale is zero (Lemma 2)."""
    n = len(x)
    if q < n / 2:
        rows = np.median(x, axis=0)[None]  # a row with more than n/2 copies is the median
    else:
        rows = np.unique(x, axis=0)
    for row in rows:
        same = np.all(x == row, axis=1)
        count = int(same.sum())
        if count < n - q:
            continue
        residuals, _ = _center_rows(x[~same], row) if count < n else (x[:0], 0)
        largest = np.abs(residuals).max(axis=1, keepdims=True) if count < n else 1.0
        units = residuals / largest
        units /= np.linalg.norm(units, axis=1, keepdims=True)
        if float(np.sum(units.sum(axis=0)**2)) + (n - q)**2 <= count**2:
            return row, same
    return None


def _kept(x, location, scale):
    squares = np.sum((x - location)**2, axis=1)
    lengths = np.sqrt(scale**2 + 2 * squares)
    kept = scale / lengths
    # 1 - kept, without subtracting nearby numbers
    return kept, 2 * squares / (lengths * (lengths + scale))


def _scale_step(x, location, scale, q):
    """Solve the scale equation at a fixed location by Newton steps for log(scale)."""
    for _ in range(100):
        kept, removed = _kept(x, location, scale)
        slope = float(np.sum(kept * (1 - kept) * (1 + kept)))
        if slope <= 0:
            break
        step = min(1.0, max(-1.0, (float(removed.sum()) - q) / slope))
        scale *= np.exp(step)
        if abs(step) < 1e-14:
            break
    return scale


def _errors(x, location, scale, q):
    kept, removed = _kept(x, location, scale)
    pull = float(np.linalg.norm(kept @ (x - location))) / scale
    return pull, abs(float(removed.sum()) - q), removed


def _interior(x, q):
    location = np.median(x, axis=0)
    scale = sqrt(float(np.sum((x - location)**2)) / q)
    for _ in range(5000):
        scale = _scale_step(x, location, scale, q)
        if not scale > 0:
            break
        kept, _ = _kept(x, location, scale)
        new = kept @ x / kept.sum()
        moved = float(np.max(np.abs(new - location)))
        location = new
        if moved < 1e-13 * scale:
            break
    if scale > 0:
        scale = _scale_step(x, location, scale, q)
        pull, mass, removed = _errors(x, location, scale, q)
        if pull <= 1e-8 and mass <= 1e-8:
            return location, scale, removed
    raise ArithmeticError("the vector location and scale did not meet the stopping checks")


def fit_means(X, delta=0.05):
    """Fit several means and one common scale at failure probability delta.

    Every row is one observation. The fit minimizes the convex function (2.1)
    with the weight budget (2.5). For the settings of Table 9 the result has
    the proved multiplier in error_factor; elsewhere error_factor is None.
    An unresolved numerical solve raises ArithmeticError.
    """
    x, delta = _sample(X, 2), _risk(delta)
    n, d = x.shape
    if d < 2:
        raise ValueError("fit_means needs at least two columns; use fit_mean for one")
    q = _budget(n, d, delta)
    if not 0 < q < n:
        raise ValueError("sample is too small for this delta: the weight budget Q must be below N")
    factor = _SEVERAL.get((n, d, delta), (None,))[0]
    atom = _zero_scale(x, q)
    if atom is not None:
        row, same = atom
        removed = np.ones(n)
        removed[same] = (q - (n - same.sum())) / same.sum()
        return MeansFit(row.copy(), 0.0, removed, q, factor)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            center = np.median(x, axis=0)
            rows, exponent = _center_rows(x, center)
            location, scale, removed = _interior(rows, q)
            location = _restore(center, location, exponent)
            scale = ldexp(scale, exponent)
    except ArithmeticError as error:
        raise ArithmeticError(f"could not resolve the vector fit: {error}") from error
    return MeansFit(location, scale, np.clip(removed, 0, 1), q, factor)


def _largest_deviation(x, tail, alpha, trim):
    """Upper bound for sigma, the largest standard deviation over all directions."""
    from ._interval import _tail_factor

    m = len(x) // 2
    f = _tail_factor(m, tail, alpha, trim)
    if f is None:
        return inf
    differences, exponent = _center_rows(x[:2*m:2], x[1:2*m:2])
    differences = differences / sqrt(2)
    order = np.argsort(np.sum(differences**2, axis=1), kind="stable")
    kept = differences[order[:m - trim]]
    top = max(0.0, float(np.linalg.eigvalsh(kept.T @ kept)[-1])) / m
    try:
        return ldexp(sqrt(top / f), exponent)
    except OverflowError:
        return inf


def compare_means(X, contrasts, delta=0.05, *, variance_bound=None, tail=None,
                  fit_risk=None, trim=0):
    """Return (lower, upper) for linear combinations of several means.

    contrasts is one vector of length d, or a matrix with one combination in
    each row. All combinations hold together at total failure probability
    delta, so they may be chosen after looking at the data.

    Give variance_bound, a cap on the population variance in every direction,
    or tail=(tau, theta), the condition (2.6). In the tail case fit_risk is
    the part of delta used for the means. By default it is the largest proved
    level below delta. The variance bound compares rows 1 and 2, 3 and 4, and
    so on, so the rows must not have been sorted by their values.
    """
    x, delta = _sample(X, 2), _risk(delta)
    n, d = x.shape
    a = np.asarray(contrasts, dtype=float)
    single = a.ndim == 1
    a = np.atleast_2d(a)
    if a.ndim != 2 or a.shape[1] != d or not np.isfinite(a).all():
        raise ValueError("contrasts must be finite, with one coefficient for each column of X")
    trim = _integer(trim, "trim")
    if (variance_bound is None) == (tail is None):
        raise ValueError("Supply exactly one of variance_bound or tail.")
    if tail is None:
        if fit_risk is not None or trim != 0:
            raise ValueError("fit_risk and trim are for the tail interval")
        risk = delta
        sigma = float(variance_bound)
        if not isfinite(sigma) or sigma < 0:
            raise ValueError("variance_bound must be finite and nonnegative")
        sigma = sqrt(sigma)
    else:
        if fit_risk is None:
            options = [r for size, k, r in _SEVERAL if (size, k) == (n, d) and r < delta]
            if not options:
                raise ValueError("tail needs a Table 9 setting with fit_risk below total delta")
            risk = max(options)
        else:
            risk = _risk(fit_risk)
            if risk >= delta:
                raise ValueError("fit_risk must be below total delta")
    factor = error_factor(n, risk, d)
    if tail is not None:
        sigma = _largest_deviation(x, tail, delta - risk, trim)
    location = fit_means(x, risk).location
    centers = a @ location
    if isfinite(sigma):
        radii = np.linalg.norm(a, axis=1) * (factor * sigma * sqrt(-2 * log(risk) / n))
    else:
        radii = np.where(np.any(a != 0, axis=1), inf, 0.0)
    lower, upper = centers - radii, centers + radii
    return (float(lower[0]), float(upper[0])) if single else (lower, upper)
