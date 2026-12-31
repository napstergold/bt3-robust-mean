"""The joint fit of location and scale for one mean, and the two-step vector fit of version 5."""

from dataclasses import dataclass
from importlib.resources import files
import json
from math import frexp, isfinite, ldexp, log, log2, sqrt
from operator import index
from typing import Optional

import numpy as np
from scipy.optimize import bisect, brentq


@dataclass(frozen=True)
class MeanFit:
    """Location, fitted scale, and the fraction discarded from each observation."""

    location: float
    scale: float
    weights_removed: np.ndarray

    @property
    def trimmed_mass(self):
        """Total weight removed."""
        return float(self.weights_removed.sum())


@dataclass(frozen=True)
class TwoStepFit:
    """Two-step vector estimate, with the settings and diagnostics for its branch."""

    location: np.ndarray
    pilot_size: int
    mass_budget: float
    error_factor: float
    status: str
    weights_removed: Optional[np.ndarray] = None
    gap: Optional[float] = None
    fallback_reason: Optional[str] = None


with files(__package__).joinpath("_settings.json").open(encoding="utf-8") as settings_file:
    _settings = json.load(settings_file)
_SCALAR = {(n, risk): k for n, risk, k in _settings["scalar"]}
_SEVERAL = {(n, d, risk): (k, mass) for n, d, risk, k, mass in _settings["several"]}
_TWO_STEP = {(n, d, risk): (k, pilot, mass) for n, d, risk, k, pilot, mass in _settings["two_step"]}

_SQRT2 = sqrt(2)
_MIN_FLOAT = float(np.finfo(float).smallest_subnormal)
_MASS_TOLERANCE = 1e-9
_GAP_TOLERANCE = 3e-8


def _risk(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("delta must be a number in (0, 1)") from error
    if not 0 < value < 1:
        raise ValueError("delta must be in (0, 1)")
    return value


def _sample(values, ndim):
    try:
        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise ValueError("complex observations are unsupported")
        array = np.asarray(array, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("observations must be finite real numbers") from error
    if array.ndim != ndim or not array.size or not np.isfinite(array).all():
        shape = "column" if ndim == 1 else "matrix"
        raise ValueError(f"expected a nonempty finite {shape}")
    return array


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def _vector_setting(n, d, delta):
    try:
        return _TWO_STEP[n, d, delta]
    except KeyError:
        raise ValueError(
            f"No proved two-step tuning at N={n}, d={d}, delta={delta}. "
            "Use a setting from Table 2 of version 5 of the paper."
        ) from None


def error_factor(N, delta, d=1):
    """Return K in the bound K * sigma * sqrt(2 * log(1/delta) / N).

    The proved settings are those of Table 2 (one mean) and Table 9 (several
    means) of the paper, and d=12, delta=0.0008 at N=14000 and N=15000.
    """
    n, d, delta = _integer(N, "N"), _integer(d, "d"), _risk(delta)
    if d == 1:
        if (n, delta) in _SCALAR:
            return _SCALAR[n, delta]
    elif (n, d, delta) in _SEVERAL:
        return _SEVERAL[n, d, delta][0]
    raise ValueError(
        f"No proved multiplier at N={n}, delta={delta}, d={d}. "
        "Use a setting from Table 2 (one mean) or Table 9 (several means)."
    )


def _boundary(x, q, median):
    """Test the zero-scale subgradient without rounding the comparison."""
    n = len(x)
    if q < n / 2:
        atoms = ((median, np.count_nonzero(x == median)),)
    else:
        atoms = zip(*np.unique(x, return_counts=True))
    numerator, denominator = q.as_integer_ratio()
    required = n * denominator - numerator
    for atom, count in atoms:
        tied = int(count) * denominator
        if tied < required:
            continue
        balance = int(np.count_nonzero(x > atom)) - int(np.count_nonzero(x < atom))
        if (balance * denominator)**2 + required**2 <= tied**2:
            return float(atom), int(count)
    return None


def _center_rows(x, center):
    """Subtract first when possible, then move the residuals into safe units."""
    with np.errstate(over="ignore"):
        residuals = x - center
    extra_exponent = 0
    if not np.isfinite(residuals).all():
        residuals = np.where(np.isfinite(residuals), residuals / 2, x / 2 - center / 2)
        extra_exponent = 1
    _, exponent = frexp(float(np.max(np.abs(residuals))))
    return np.ldexp(residuals, -exponent), exponent + extra_exponent


def _restore(center, offset, exponent):
    # Add in half units only if the offset itself would overflow.
    with np.errstate(over="ignore"):
        change = np.ldexp(offset, exponent)
    if not np.isfinite(change).all():
        change = np.ldexp(offset, exponent - 1)
        return (center / 2 + change) * 2
    return center + change


def _scalar_scores(x, location, scale):
    residuals = _SQRT2 * (x - location)
    lengths = np.hypot(scale, residuals)
    score = residuals / lengths
    retained = scale / lengths
    # This is 1 - retained, evaluated without subtracting nearby numbers.
    return score, score**2 / (1 + retained), retained


def _scalar_interior(x, q):
    # Start with the fixed-point iteration from the replication code.
    location = x.mean()
    scale = float(np.linalg.norm(x - location)) / sqrt(q)
    lo, hi = x.min(), x.max()
    if not lo < hi:
        raise ArithmeticError("scalar residuals collapsed in floating-point arithmetic")
    for _ in range(140 if scale > 0 else 0):
        score, removed, retained = _scalar_scores(x, location, scale)
        if _scalar_stationary(score, removed, q):
            return location, scale, removed
        location = np.dot(x, retained) / retained.sum()
        scale *= sqrt(removed.sum() / q)
        if scale <= 0 or not isfinite(scale):
            break

    # The partial minimum over location is convex in scale. Its derivative
    # changes sign at the optimum, so we can solve two bracketed equations.
    def location_at(s):
        def gradient(a):
            return float(_scalar_scores(x, a, s)[0].sum())

        at_median = gradient(0.0)
        if at_median == 0:
            return 0.0
        # Bisection deals with nearly flat scores across many orders of
        # magnitude. Brent's method is faster in a bracket of ordinary size.
        limit = hi if at_median > 0 else lo
        a, b = sorted((0.0, limit))
        if s < 1e-200 or b - a > s * 1e40:
            return bisect(gradient, a, b, xtol=_MIN_FLOAT, maxiter=1200)
        return brentq(gradient, a, b, xtol=_MIN_FLOAT)

    def derivative(log_scale):
        s = 2.0 ** log_scale
        return q - _scalar_scores(x, location_at(s), s)[1].sum()

    top = max(0.0, log2(float(hi - lo)) + 0.5 * log2(4 * len(x) / q))
    # The boundary test already gives the sign in the limit at zero.
    # Find a finite lower bracket without evaluating at a subnormal scale
    # unless the optimum really is that small.
    bottom = -1074.0
    for _ in range(55):
        mid = (bottom + top) / 2
        if derivative(mid) <= 0:
            break
        top = mid
    else:
        raise ArithmeticError("could not bracket a positive fitted scale")
    exponent = brentq(derivative, mid, top, xtol=1e-12)
    scale = 2.0 ** exponent
    location = location_at(scale)
    score, removed, _ = _scalar_scores(x, location, scale)
    if not _scalar_stationary(score, removed, q, tolerance=2e-10):
        raise ArithmeticError("scalar location and scale did not meet the stopping checks")
    return location, scale, removed


def _scalar_stationary(score, removed, q, tolerance=2e-12):
    return (abs(score.sum()) <= tolerance * max(1, abs(score).sum())
            and abs(removed.sum() - q) <= tolerance * q)


def fit_mean(x, delta=0.05):
    """Fit the mean and scale in one column at failure probability delta.

    The fit accepts any nonempty column with Q < len(x). Error bounds in
    Table 2 apply at the listed settings. At scale zero the returned weights
    share the remaining mass equally among observations at the fitted atom.
    An unresolved numerical solve raises ArithmeticError.
    """
    x, delta = _sample(x, 1), _risk(delta)
    log_risk = -log(delta)
    q = min(0.45 * log_risk, log_risk / 3 + 0.35)
    n = len(x)
    if not 0 < q < n:
        raise ValueError("sample is too small for this delta: the weight budget Q must be below N")
    median = np.partition(x, n // 2)[n // 2]
    atom = _boundary(x, q, median)
    if atom is not None:
        location, count = atom
        at_atom = x == location
        removed = np.ones(n)
        removed[at_atom] = (q - (n - count)) / count
        return MeanFit(location, 0.0, removed)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            normalized, exponent = _center_rows(x, median)
            if np.any((normalized == 0) & (x != median)):
                raise ArithmeticError("nonzero scalar residual underflowed")
            location, scale, removed = _scalar_interior(normalized, q)
            location = float(_restore(median, location, exponent))
            scale = ldexp(scale, exponent)
            if scale == 0:
                raise ArithmeticError("positive fitted scale underflowed")
    except (ArithmeticError, RuntimeError, ValueError) as error:
        raise ArithmeticError(f"could not resolve the scalar fit: {error}") from error
    return MeanFit(location, scale, np.clip(removed, 0, 1))


def _response(rows, density, mass):
    scores = np.maximum(0, np.einsum("ij,ij->i", rows @ density, rows))
    if np.count_nonzero(scores) <= mass:
        return None
    cut = scores.sum() / mass
    for _ in range(int(mass) + 2):
        full = scores > cut
        if full.sum() >= mass:
            return None
        new_cut = scores[~full].sum() / (mass - full.sum())
        if new_cut >= cut * (1 - 1e-13):
            break
        cut = new_cut
    weights = np.minimum(1, scores / cut)
    scatter = rows.T @ ((1 - weights[:, None]) * rows)
    scatter = (scatter + scatter.T) / 2
    gap = (np.linalg.eigvalsh(scatter)[-1] - np.sum(density * scatter)) / cut
    return weights, scatter, gap


def _spectral(rows, mass, steps):
    """Find a clipped response with the paper's mass and saddle-gap checks."""
    nonzero = np.any(rows != 0, axis=1)
    if nonzero.sum() <= mass:
        status = "sparse" if nonzero.sum() < mass else "numerical"
        return nonzero.astype(float), 0.0, status

    d = rows.shape[1]
    initial = rows.T @ rows
    scatter = initial.copy()
    step = 1 / np.linalg.norm(initial)
    identity = np.eye(d) / d
    density = identity
    previous_density = previous_scatter = None
    for i in range(steps):
        if i < 60:
            direction = np.linalg.eigh(scatter)[1][:, -1]
            density = np.outer(direction, direction)
        elif i == 60:
            density = identity
        response = _response(rows, density, mass)
        if response is None:
            density = identity
            response = _response(rows, density, mass)
            if response is None:
                break
        weights, retained_scatter, gap = response
        if abs(gap) <= _GAP_TOLERANCE and abs(weights.sum() - mass) <= _MASS_TOLERANCE:
            return weights, max(0.0, gap), "numerical"
        if i < 60:
            scatter = 0.5 * (scatter + retained_scatter)
            continue
        if previous_density is not None:
            step = min(step * 1.6, np.linalg.norm(density - previous_density)
                       / max(1e-30, np.linalg.norm(retained_scatter - previous_scatter)))
        previous_density, previous_scatter = density, retained_scatter
        eig, basis = np.linalg.eigh(density + step * retained_scatter)
        shift = np.max((np.cumsum(eig[::-1]) - 1) / np.arange(1, d + 1))
        values = np.maximum(0, eig - shift)
        density = (basis * (values / values.sum())) @ basis.T
    raise ArithmeticError("the vector solver could not meet the mass and saddle-gap checks")


def fit_means_two_step(X, delta):
    """Fit several means by the two-step method of version 5 of the paper.

    The first pilot_size rows determine the preliminary location. The
    remaining rows have removal budget mass_budget. Status is 'numerical',
    'sparse' (the pilot), or 'fallback' (the remaining rows' average).
    The returned error_factor is specific to the branch taken.
    """
    x, delta = _sample(X, 2), _risk(delta)
    n, d = x.shape
    k, pilot_size, mass = _vector_setting(n, d, delta)
    main = x[pilot_size:]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            pilot = np.array([fit_mean(column, 0.08 * delta / d).location
                              for column in x[:pilot_size].T])
            rows, exponent = _center_rows(main, pilot)
            if np.any((rows == 0) & (main != pilot)):
                raise ArithmeticError("nonzero vector residual underflowed")
            weights, gap, status = _spectral(rows, mass, steps=800)
            shift = np.einsum("i,ij->j", 1 - weights, rows) / len(main)
            location = _restore(pilot, shift, exponent)
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as error:
        # Accumulate the main mean in units that cannot overflow.
        _, exponents = np.frexp(np.max(np.abs(main), axis=0))
        location = np.ldexp(np.ldexp(main, -exponents).mean(axis=0), exponents)
        k = sqrt(d * n / (len(main) * 0.01 * delta * (-2 * log(delta))))
        return TwoStepFit(location, pilot_size, mass, k, "fallback", fallback_reason=str(error))
    return TwoStepFit(location, pilot_size, mass, k, status, weights, gap)
