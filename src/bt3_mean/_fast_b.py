"""Floating-point translation of the FAST_B solver and pilot."""

from dataclasses import dataclass
from math import ceil, isqrt, ldexp, log2
from operator import index

import numpy as np


def _log2_ceiling(value):
    return (value - 1).bit_length()


def _scores(rows, density):
    return np.einsum("ij,ij->i", np.dot(rows, density), rows).clip(min=0)


def _scatter(rows, retained):
    matrix = np.dot(rows.T, retained[:, None] * rows)
    return (matrix + matrix.T) * 0.5


def _gibbs_factor(history, scaling, degree):
    argument = history * ldexp(0.5, -scaling)
    factor = term = np.eye(len(history))
    for order in range(1, degree + 1):
        term = np.dot(term, argument) / order
        factor = factor + term
    for _ in range(scaling):
        factor = np.dot(factor, factor)
        # A scalar normalization cancels in both density formulas.
        factor = factor / np.max(np.abs(factor))
    return factor


def _density(factor):
    trace = np.sum(factor**2)
    if not np.isfinite(trace) or trace <= 0:
        raise ArithmeticError("Could not normalize Gibbs density")
    return np.dot(factor, factor.T) / trace


def _prescribed_rank(zeta, n, dimension, iterations):
    return ceil(256 / zeta**2 * log2(8 * (n + dimension) * iterations))


def _sketched_scores(rows, factor, rng, rank):
    signs = 2.0 * rng.integers(0, 2, (len(factor), rank)) - 1
    columns = np.dot(factor, signs)
    trace = np.sum(columns**2)
    if not np.isfinite(trace) or trace <= 0:
        raise ArithmeticError("Could not normalize sketched Gibbs density")
    projected = np.dot(rows, columns)
    scores = np.einsum("ij,ij->i", projected, projected) / trace
    return scores, np.dot(columns, columns.T) / trace


def _project_density(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) * 0.5)
    thresholds = (np.cumsum(values[::-1]) - 1) / np.arange(1, len(values) + 1)
    weights = np.maximum(values - thresholds.max(), 0)
    return np.dot((weights / weights.sum()) * vectors, vectors.T)


def _frank_wolfe(rows, density, gap, power, budget):
    scores = _scores(rows, density)
    dimension = rows.shape[1]
    if dimension >= 128:
        from scipy.sparse.linalg import ArpackNoConvergence, eigsh

        top = np.random.default_rng(0).standard_normal(dimension)
    elif dimension >= 32:
        from scipy.linalg import eigh

    for iteration in range(1, budget + 1):
        response = scores.clip(max=1)
        scatter = _scatter(rows, 1 - response)
        if dimension >= 128:
            # The trace bounds the largest eigenvalue. Aim for an absolute
            # error below gap/8 and warm-start from the preceding direction.
            # Only the trace-power test can accept these weights.
            tol = min(1e-2, (gap / 8) / max(gap, np.trace(scatter)))
            try:
                values, vectors = eigsh(scatter, k=1, which="LA", v0=top,
                                        ncv=12, maxiter=12, tol=tol)
            except ArpackNoConvergence:
                values, vectors = np.linalg.eigh(scatter)
        elif dimension >= 32:
            values, vectors = eigh(scatter, subset_by_index=(dimension - 1, dimension - 1))
        else:
            values, vectors = np.linalg.eigh(scatter)
        top = vectors[:, -1]
        fw_gap = values[-1] - np.dot(1 - response, response)
        if fw_gap <= gap / 2 and _trial_certificate(rows, response, density, gap, power):
            return response, density, iteration
        if iteration == budget:
            break
        slope = np.dot(rows, top)**2 - scores

        def derivative(fraction):
            return np.dot(slope, (1 - scores - fraction * slope).clip(0, 1))

        if derivative(0) <= 0:
            break
        if derivative(1) >= 0:
            fraction = 1.0
        else:
            from scipy.optimize import brentq

            fraction = brentq(derivative, 0, 1, xtol=1e-9)
        density = (1 - fraction) * density + fraction * np.outer(top, top)
        scores = _scores(rows, density)
    return None, density, iteration


def _numerical_dual(rows, density, gap, power, budget):
    # Projected ascent on the same concave restricted dual. The line search
    # uses its quadratic lower bound. Acceptance still calls the power test.
    extrapolated = density
    step = 1.0
    for iteration in range(1, budget + 1):
        scores = np.einsum("ij,ij->i", np.dot(rows, extrapolated), rows)
        response = scores.clip(0, 1)
        dual = np.sum(response**2 / 2 + (1 - response) * scores)
        gradient = _scatter(rows, 1 - response)
        for _ in range(64):
            next_density = _project_density(extrapolated + step * gradient)
            next_response = _scores(rows, next_density).clip(max=1)
            next_dual = np.sum(next_response * (1 - next_response / 2))
            direction = next_density - extrapolated
            lower = dual + np.sum(gradient * direction) - np.sum(direction**2) / (2 * step)
            if next_dual >= lower - 1e-12 * max(1, abs(dual)):
                break
            step /= 2
        else:
            break
        if _trial_certificate(rows, next_response, next_density, gap, power):
            return next_response, next_density, iteration
        extrapolated = next_density + ((iteration - 1) / (iteration + 2)) * (next_density - density)
        density = next_density
        step *= 1.1
    return None, density, iteration


def _numerical_solve(rows, density, gap, power, budget):
    answer, density, rounds = _frank_wolfe(rows, density, gap, power, min(12, budget))
    if answer is not None:
        return answer, density, rounds, "frank-wolfe"
    answer, density, extra = _numerical_dual(rows, density, gap, power, 16 * budget)
    return answer, density, rounds + extra, "numerical-dual"


def _trial_certificate(rows, weights, density, gap, power):
    scores = _scores(rows, density).clip(max=1)
    dual = np.sum(scores * (1 - 0.5 * scores))
    c = dual - np.dot(weights, weights) / 2 + gap / 2
    scatter = _scatter(rows, 1 - weights)
    if not np.isfinite(c) or c < 0:
        return False
    if c == 0:
        return not np.any(scatter)
    # Squaring uses normalized matrices. Reject early if a numerical
    # intermediate is nonfinite. This is a floating-point test.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scaled = scatter / c
        trace = np.trace(np.linalg.matrix_power(scaled, power))
    return np.isfinite(trace) and 0 <= trace <= 1


@dataclass
class Trial:
    weights: np.ndarray
    rounds: int
    path: str
    density: np.ndarray = None
    sketch_attempted: bool = False


def solve_penalty(residuals, penalty, q, gap, *, rng=None, numerical_budget=None,
                  initial_density=None, trial_sketch_rank=None):
    """Solve a q>0 trial. Raise if a floating-point certificate fails."""
    n, dimension = residuals.shape
    if not (0 < gap <= n and q > 0 and penalty > 0):
        raise ValueError("Expected positive penalty and q, and 0 < gap <= n")
    if numerical_budget is not None and numerical_budget < 1:
        raise ValueError("Expected a positive numerical budget")
    if trial_sketch_rank is not None and (
        numerical_budget is None or rng is None or not 1 <= trial_sketch_rank < dimension
    ):
        raise ValueError("A trial sketch needs numerical mode, an RNG, and 1 <= rank < d")
    width = dimension * n / gap
    normalized = residuals * (np.sqrt(penalty) / np.sqrt(q))
    screened = np.einsum("ij,ij->i", normalized, normalized) > width
    rows = normalized[~screened] if screened.any() else normalized
    weights = np.ones(n)
    if not np.any(rows):
        weights[~screened] = 0
        return Trial(weights, 0, "screen", initial_density)

    upper = n * width
    eta = gap / (32 * n)
    zeta = eta / 16
    log_dimension = _log2_ceiling(2 * dimension)
    iterations = ceil(32 * upper * log_dimension / (eta * gap))
    power = ceil(8 * n * log_dimension / gap)
    rank = _prescribed_rank(zeta, n, dimension, iterations)
    scale = ceil(log2(1 + eta * iterations))
    degree = scale + ceil(log2(1 / zeta))

    def run(sketch_rank):
        history = np.zeros((dimension, dimension))
        density_sum = history.copy()
        weight_sum = np.zeros(len(rows))
        step = eta / upper
        for iteration in range(1, iterations + 1):
            factor = _gibbs_factor(history, scale, degree)
            if sketch_rank is None:
                density = _density(factor)
                scores = _scores(rows, density)
            else:
                try:
                    scores, density = _sketched_scores(rows, factor, rng, sketch_rank)
                except ArithmeticError:
                    return None, None, iteration
            response = scores.clip(max=1)
            history += step * _scatter(rows, 1 - response)
            density_sum += density
            weight_sum += response
            if iteration & (iteration - 1) == 0 or iteration == iterations:
                if _trial_certificate(rows, response, density, gap, power):
                    return response, density, iteration
                average = weight_sum / iteration
                if _trial_certificate(rows, average, density_sum / iteration, gap, power):
                    return average, density_sum / iteration, iteration
        return None, None, iterations

    spent = 0
    attempted = trial_sketch_rank is not None or (rng is not None and rank <= dimension)
    if trial_sketch_rank is not None:
        # First Gibbs factor at zero history. A small sketch is only a
        # candidate generator here, and gets one chance before numerical solve.
        scores, proposed_density = _sketched_scores(rows, np.eye(dimension), rng, trial_sketch_rank)
        response = scores.clip(max=1)
        spent = 1
        if _trial_certificate(rows, response, proposed_density, gap, power):
            weights[~screened] = response
            return Trial(weights, spent, "sketch", proposed_density, True)
    elif attempted:
        answer, density, rounds = run(rank)
        spent += rounds
        if answer is not None:
            weights[~screened] = answer
            return Trial(weights, spent, "sketch", density, True)
    if numerical_budget is None:
        answer, density, rounds = run(None)
        if answer is None:
            raise ArithmeticError("Full-score run did not pass the floating-point gap test")
        path = "fallback" if attempted else "full"
    else:
        if initial_density is not None and (
            initial_density.shape != (dimension, dimension) or not np.isfinite(initial_density).all()
        ):
            raise ValueError("Expected a finite warm-start matrix matching the residual dimension")
        if 2 * len(rows) <= dimension:
            # All row quadratic forms and the nonzero scatter spectrum are
            # preserved in a basis of the row span. Recheck the lifted
            # candidate in the original coordinates before accepting it.
            basis, _ = np.linalg.qr(rows.T, mode="reduced")
            width = basis.shape[1]
            start = np.eye(width) / width
            if initial_density is not None:
                start = _project_density(np.dot(np.dot(basis.T, initial_density), basis))
            answer, reduced, rounds, path = _numerical_solve(
                np.dot(rows, basis), start, gap, power, numerical_budget)
            spent += rounds
            if answer is not None:
                density = np.dot(np.dot(basis, reduced), basis.T)
                if _trial_certificate(rows, answer, density, gap, power):
                    weights[~screened] = answer
                    return Trial(weights, spent, path, density, attempted)
        start = np.eye(dimension) / dimension if initial_density is None else _project_density(initial_density)
        answer, density, rounds, path = _numerical_solve(rows, start, gap, power, numerical_budget)
        if answer is None:
            raise ArithmeticError("Numerical dual fallback did not pass the floating-point gap test")
    weights[~screened] = answer
    return Trial(weights, spent + rounds, path, density, attempted)


def _block_means(rows, block_size):
    count = len(rows) // block_size
    return rows[:count * block_size].reshape(count, block_size, rows.shape[1]).mean(axis=1)


def _checked_mean(rows, axis):
    # Any NaN or infinity in a group makes its mean nonfinite. Only scan
    # the raw data on that exceptional path, to distinguish finite overflow.
    with np.errstate(over="ignore", invalid="ignore"):
        means = rows.mean(axis=axis)
    if np.isfinite(means).all():
        return means
    if not np.isfinite(rows).all():
        raise ValueError("Expected finite N by d data and positive integer ell")
    return rows.mean(axis=axis)


def _pilot(rows, blocks, *, numerical=False):
    block_size = len(rows) // blocks
    means = _block_means(rows[:blocks * block_size], block_size)
    center = np.partition(means, (blocks - 1) // 2, axis=0)[(blocks - 1) // 2]
    centered = means - center
    distances = np.einsum("ij,ij->i", centered, centered)
    keep = np.argsort(distances, kind="stable")[:9 * blocks // 10]
    radius2 = distances[keep[-1]]
    if radius2 == 0:
        return center

    retained = means[keep]
    dimension = means.shape[1]
    if numerical and len(retained) < dimension:
        # Every later center is an affine combination of retained rows.
        basis, _ = np.linalg.qr((retained - center).T, mode="reduced")
    else:
        basis = None
    width = dimension if basis is None else basis.shape[1]
    cap = 20 / (17 * blocks)
    caps = np.clip(1 - cap * np.arange(len(retained)), 0, cap)
    eta = 1 / 8
    rounds = 8 * dimension * _log2_ceiling(2 * dimension)
    scale = ceil(log2(1 + eta * rounds))
    degree = scale + 7
    pilot_weights = np.full(len(retained), 1 / len(retained))
    for _ in range(2 + _log2_ceiling(dimension)):
        # Re-express the width as four, in units of the squared pilot radius.
        residuals = (retained - center) / np.sqrt(radius2)
        if basis is not None:
            residuals = np.dot(residuals, basis)
        if numerical:
            # Reuse the previous weights if their worst direction certifies
            # the pilot bound. A second acceptance gives a fixed point.
            values, vectors = np.linalg.eigh(_scatter(residuals, pilot_weights))
            scores = np.dot(residuals, vectors[:, -1])**2
            lower = np.dot(caps, np.sort(scores, kind="stable"))
            if values[-1] <= 2 * lower + 4 / dimension:
                updated = np.dot(pilot_weights, retained)
                if np.array_equal(updated, center):
                    break
                center = updated
                continue
        history = np.zeros((width, width))
        weight_sum = np.zeros(len(retained))
        pilot_rounds = 1 if dimension == 1 else rounds
        if numerical:
            pilot_rounds = min(pilot_rounds, 128)
        lower = 0.0
        for iteration in range(1, pilot_rounds + 1):
            if numerical:
                values, vectors = np.linalg.eigh(history)
                masses = np.exp(values - values[-1])
                trace = masses.sum() + (dimension - width) * np.exp(-values[-1])
                rotated = np.dot(residuals, vectors)
                scores = np.einsum("ij,j->i", rotated**2, masses) / trace
            else:
                scores = _scores(residuals, _density(_gibbs_factor(history, scale, degree)))
            order = np.argsort(scores, kind="stable")
            response = np.empty_like(caps)
            response[order] = caps
            weight_sum += response
            history += (eta / 4) * _scatter(residuals, response)
            if numerical:
                # The cheapest capped response against any trace-one density
                # lower-bounds the pilot optimum. History is the sum of its
                # response scatters, so the average needs no new data pass.
                lower = max(lower, np.dot(response, scores))
                if iteration & (iteration - 1) == 0:
                    upper = np.linalg.eigvalsh(history)[-1] / ((eta / 4) * iteration)
                    if upper <= 2 * lower + 4 / dimension:
                        break
        pilot_weights = weight_sum / iteration
        center = np.dot(pilot_weights, retained)
    return center


@dataclass
class Fit:
    location: np.ndarray
    blocks: int
    main_rows: int
    trials: int
    rounds: int
    path: str
    sketch_trials: int = 0
    projected_trials: int = 0
    sketch_accepts: int = 0


def fit_fast_b(samples, ell, *, rng=None, numerical_budget=None, trial_sketch_rank=None):
    """Estimate the location at integer confidence input ell.

    A supplied numerical_budget enables the uncalibrated timing settings.
    The default uses theorem parameters, with conservative explicit guards.
    An optional trial_sketch_rank tests one smaller sketch per numerical
    penalty before falling back to the ordinary numerical solver.
    """
    if isinstance(ell, (bool, np.bool_)):
        raise ValueError("ell must be a positive integer")
    try:
        ell = index(ell)
    except TypeError as exc:
        raise ValueError("ell must be a positive integer") from exc
    rows = np.asarray(samples, dtype=float)
    if rows.ndim != 2 or min(rows.shape) < 1 or ell < 1:
        raise ValueError("Expected finite N by d data and positive integer ell")
    total, dimension = rows.shape
    if numerical_budget is not None and numerical_budget < 1:
        raise ValueError("Expected a positive numerical budget")
    h = _log2_ceiling(ell + 2)
    m = ceil((ell * np.log(2) + 11) / 3)
    confidence = 3 * m
    block_size = (total + ell * h - 1) // (ell * h)
    count = total // block_size
    pilot_rows = isqrt(count * confidence - 1) + 1
    n = count - pilot_rows
    demo = numerical_budget is not None
    pilot_blocks = 20 if demo else 4000 * confidence
    full_guards = confidence >= 2000 * dimension and n >= 4 * confidence
    if pilot_rows < 2 * pilot_blocks or n < m or (not demo and not full_guards):
        return Fit(_checked_mean(rows, axis=0), count, max(n, 0), 0, 0, "guard")
    used = count * block_size
    if not np.isfinite(rows[used:]).all():
        raise ValueError("Expected finite N by d data and positive integer ell")
    blocks = _checked_mean(rows[:used].reshape(count, block_size, dimension), axis=1)
    center = _pilot(blocks[:pilot_rows], pilot_blocks, numerical=demo)
    residuals = blocks[pilot_rows:] - center
    lengths = np.einsum("ij,ij->i", residuals, residuals)
    q = np.partition(lengths, n - m)[n - m]
    if q == 0:
        return Fit(center, count, n, 0, 0, "sparse")

    tolerance = 1.0 if demo else confidence / (2**15 * h)
    gap = tolerance**2 / (2 * n)
    low, high = 1 / (4 * n), float(16 * dimension * n)
    total_rounds = 0
    density = None
    sketch_trials = projected_trials = sketch_accepts = 0
    limit = 2 + ceil(log2((high - low) * 4 * n**3 / tolerance**2))
    # A timing-only proposal from the unsaturated isotropic mass formula.
    # After one-sided trials double or halve until a sign bracket is found.
    # Limit the exploratory trials, then use the original bisection budget.
    target = m - 1 / 8
    proposal = np.clip(dimension * q / lengths.sum() * target, low, high) if demo else None
    observed_low = observed_high = False
    exploration = 8 if demo else 0
    for trial in range(1, limit + exploration + 1):
        middle = proposal if trial <= exploration and low < proposal < high else (low + high) / 2
        result = solve_penalty(residuals, middle, q, gap, rng=rng,
                               numerical_budget=numerical_budget, initial_density=density,
                               trial_sketch_rank=trial_sketch_rank)
        total_rounds += result.rounds
        if demo:
            density = result.density
        sketch_trials += result.sketch_attempted
        sketch_accepts += result.path == "sketch"
        projected_trials += result.path == "numerical-dual"
        difference = result.weights.sum() - target
        if abs(difference) <= 2 * tolerance:
            location = center + np.dot(1 - result.weights, residuals) / n
            path = "numerical-dual" if projected_trials else result.path
            return Fit(location, count, n, trial, total_rounds, path,
                       sketch_trials, projected_trials, sketch_accepts)
        if difference < 0:
            low = middle
            observed_low = True
            proposal = 2 * middle
        else:
            high = middle
            observed_high = True
            proposal = middle / 2
        if observed_low and observed_high:
            proposal = (low + high) / 2
    raise ArithmeticError("Penalty bisection exhausted its numerical budget")
