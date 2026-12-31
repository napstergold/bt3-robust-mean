import csv
from math import exp, log, sqrt
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

from bt3_mean import error_factor, fit_mean, fit_means_two_step, mean_interval


DATA = Path(__file__).with_name("data")


def convex_reference(x, delta):
    """Minimize the original two-variable convex loss with a generic optimizer."""
    l = -log(delta)
    q = min(.45 * l, l / 3 + .35)

    def objective(point):
        location, scale = point
        residuals = sqrt(2) * (location - x)
        return np.hypot(scale, residuals).sum() - (len(x) - q) * scale

    def gradient(point):
        location, scale = point
        residuals = sqrt(2) * (location - x)
        lengths = np.hypot(scale, residuals)
        grad_location = sqrt(2) * np.divide(
            residuals, lengths, out=np.zeros_like(x), where=lengths != 0
        ).sum()
        grad_scale = np.divide(
            scale, lengths, out=np.zeros_like(x), where=lengths != 0
        ).sum() - (len(x) - q)
        return [grad_location, grad_scale]

    lower, upper = x.min(), x.max()
    result = minimize(objective, [x.mean(), x.std()], jac=gradient,
                      bounds=[(lower, upper), (0, None)], method="L-BFGS-B",
                      options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000})
    return result.x, objective


class ScalarFitTest(unittest.TestCase):
    def test_convex_optimizer_on_random_samples(self):
        rng = np.random.default_rng(917)
        for i in range(32):
            n = 100 + 8 * i
            x = rng.standard_t(2.5, n) if i % 2 else rng.lognormal(0, 1.2, n)
            with self.subTest(i=i):
                self.compare_with_optimizer(x, [.05, .01, .001][i % 3])

    def compare_with_optimizer(self, x, delta):
        expected, objective = convex_reference(x, delta)
        fit = fit_mean(x, delta)
        np.testing.assert_allclose([fit.location, fit.scale], expected,
                                   atol=2e-6, rtol=3e-7)
        self.assertLessEqual(objective([fit.location, fit.scale]), objective(expected) + 5e-9)
        self.assertTrue(np.all((0 <= fit.weights_removed) & (fit.weights_removed <= 1)))
        self.assertAlmostEqual(fit.trimmed_mass, min(-.45 * log(delta), -log(delta) / 3 + .35),
                               places=9)

    def test_optimizer_ties_and_minimum_n(self):
        self.compare_with_optimizer(np.tile([1., 1., 1., 1., 3., 3., 8.], 18), .05)
        self.compare_with_optimizer(np.array([0., 1.]), .05)
        self.compare_with_optimizer(np.full(100, 7.), .05)
        self.compare_with_optimizer(np.r_[np.zeros(99), 1.], exp(-1.95))
        with self.assertRaisesRegex(ValueError, "weight budget Q"):
            fit_mean([4.], .05)
        single = fit_mean([4.], .5)
        self.assertEqual((single.location, single.scale), (4., 0.))

    def test_boundary_needs_both_count_and_imbalance(self):
        x = np.r_[np.zeros(99), 1.]
        delta = exp(-1.95)  # Q is one. The imbalance excludes scale zero.
        self.assertGreater(fit_mean(x, delta).scale, 0.)
        fit = fit_mean(x)
        self.assertEqual((fit.location, fit.scale), (0., 0.))
        self.assertEqual(fit.weights_removed[-1], 1.)
        self.assertAlmostEqual(float(fit.weights_removed[:-1].sum()), fit.trimmed_mass - 1.)
        fit = fit_mean([0., 0., 1.], exp(-5))
        self.assertEqual((fit.location, fit.scale), (0., 0.))

    def test_large_shift_and_scale(self):
        x = np.random.default_rng(173).exponential(size=100)
        optimum, _ = convex_reference(x, .05)
        for factor in (2.5, -5., 1e-280, 1e290, -1e306):
            with self.subTest(factor=factor):
                shift = 11 * factor
                fit = fit_mean(x * factor + shift)
                np.testing.assert_allclose(
                    [(fit.location - shift) / factor, fit.scale / abs(factor)],
                    optimum, rtol=3e-7, atol=2e-6,
                )
        fit = fit_mean(np.array([-1e308, 1e308]))
        self.assertEqual(fit.location, 0.)
        self.assertAlmostEqual(fit.scale / 1e308, 2 * fit_mean([0., 1.]).scale)

    def test_single_huge_invoice_profile(self):
        # The tests use a generic convex optimizer at a representable ratio
        # and compare the extreme ratios with the bounded limiting objective.
        x = np.r_[np.arange(99.), 10_000.]
        self.compare_with_optimizer(x, .05)

        def limiting_loss(point):
            location, scale = point
            q = -.45 * log(.05)
            return (np.hypot(scale, sqrt(2) * (np.arange(99.) - location)).sum()
                    - sqrt(2) * location - (100 - q) * scale)

        ref = minimize(limiting_loss, [50., 400.], method="Nelder-Mead",
                       options={"xatol": 1e-7, "fatol": 1e-9})
        for outlier in (1e100, 1e300, 1e308):
            fit = fit_mean(np.r_[x[:-1], outlier])
            np.testing.assert_allclose([fit.location, fit.scale], ref.x, atol=8e-5)
            self.assertEqual(fit.weights_removed[-1], 1.)

    def test_clear_failure_for_invalid_or_unresolved_fit(self):
        for x in ([], [[2.]], [np.inf], [complex(1, 1)]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                fit_mean(x)
        with patch("bt3_mean._joint._scalar_interior", side_effect=ArithmeticError("test failure")):
            with self.assertRaisesRegex(ArithmeticError, "could not resolve the scalar fit"):
                fit_mean(np.arange(10.))


class TwoStepFitTest(unittest.TestCase):
    def test_against_brute_force_on_two_six_row_problems(self):
        # Pad six active rows with zeroes to run through the public Table 2
        # entry point. Symmetry and strict convexity give equal weights to
        # the three copies of each active row.
        for b in (.75, 1.3):
            n, n0 = 500, 107
            x = np.zeros((n, 2))
            x[n0:n0+3, 0], x[n0+3:n0+6, 1] = 1., b
            fit = fit_means_two_step(x, .05)
            with self.subTest(b=b):
                self.assertEqual(fit.status, "numerical")
                self.assertEqual(fit.pilot_size, n0)
                self.assertAlmostEqual(fit.mass_budget, 5.0627875423062445)
                self.assertAlmostEqual(fit.weights_removed.sum(), fit.mass_budget, places=9)
                self.assertLessEqual(fit.gap, 3e-8)
                # Equalize the two retained eigenvalues to get a penalty
                # for this test problem. Search the fixed-penalty primal
                # objective over all group weights with the prescribed mass.
                total = 5.0627875423062445 / 3
                wa = (1 - b**2 * (1 - total)) / (1 + b**2)
                wb = total - wa
                penalty = wa + wb / b**2
                a = np.linspace(total - 1, 1, 100_001)
                v = total - a
                loss = 1.5 * (a**2 + v**2) + 3 * penalty * np.maximum(1-a, b**2 * (1-v))
                best = loss.argmin()
                brute = np.array([1-a[best], b*(1-v[best])]) * 3 / (n-n0)
                np.testing.assert_allclose(fit.location, brute, atol=1e-7)

    def test_sparse_and_fallback_report_their_own_bounds(self):
        x = np.full((500, 2), 8.)
        x[-1] = [1., 2.]
        constant = fit_means_two_step(x, .05)
        self.assertEqual(constant.status, "sparse")
        np.testing.assert_array_equal(constant.location, [8., 8.])
        self.assertEqual(constant.weights_removed[-1], 1.)
        self.assertEqual(constant.error_factor, 2.507)

        x = np.random.default_rng(24).standard_t(3, (500, 2))
        before = x.copy()
        good = fit_means_two_step(x, .05)
        self.assertEqual(good.status, "numerical")
        transformed = fit_means_two_step((x + 10) * 1e306, .05)
        self.assertEqual(transformed.status, "numerical")
        np.testing.assert_allclose(transformed.location / 1e306 - 10, good.location)
        with patch("bt3_mean._joint._GAP_TOLERANCE", -1.):
            fallback = fit_means_two_step(x, .05)
        self.assertEqual(fallback.status, "fallback")
        self.assertIn("saddle-gap", fallback.fallback_reason)
        self.assertIsNone(fallback.weights_removed)
        n = len(x) - fallback.pilot_size
        np.testing.assert_allclose(fallback.location, x[-n:].mean(axis=0))
        self.assertAlmostEqual(fallback.error_factor, sqrt(2 * len(x) / (n * .01 * .05 * 2 * log(20))))
        np.testing.assert_array_equal(x, before)

    def test_vector_calendar_setting(self):
        x = np.repeat([[7.] * 12], 15000, axis=0)
        fit = fit_means_two_step(x, .0008)
        self.assertEqual((fit.pilot_size, fit.mass_budget, fit.error_factor), (2180, 18.026608947266716, 2.844))
        np.testing.assert_array_equal(fit.location, x[0])


class RadiiAndIntervalsTest(unittest.TestCase):
    def test_every_printed_multiplier(self):
        with (DATA / "paper_tables.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(sum(row["d"] == "1" for row in rows), 35)
        self.assertEqual(len(rows), 185)
        for row in rows:
            with self.subTest(row=row):
                self.assertEqual(error_factor(int(row["N"]), float(row["delta"]), int(row["d"])),
                                 float(row["K"]))
        self.assertEqual(error_factor(15000, .0008, 12), 2.136)

    def test_no_interpolation_or_unsupported_tuning(self):
        for n, delta, d in ((101, .05, 1), (100, .049, 1), (500, .05, 4), (499, .05, 2)):
            with self.subTest(n=n, delta=delta, d=d), self.assertRaisesRegex(ValueError, "Table"):
                error_factor(n, delta, d)
        with self.assertRaisesRegex(ValueError, "Table 2"):
            fit_means_two_step(np.ones((499, 2)), .05)

    def test_population_bound_intervals(self):
        x = np.linspace(0., 10., 100)
        fit = fit_mean(x)
        radius = error_factor(100, .05) * 5 * sqrt(2 * log(20) / 100)
        expected = [fit.location - radius, fit.location + radius]
        np.testing.assert_allclose(mean_interval(x, value_range=(0, 10)), expected)
        np.testing.assert_allclose(mean_interval(x, variance_bound=25), expected)
        self.assertEqual(mean_interval(np.full(100, 5.), value_range=(5, 5)), (5., 5.))
        with self.assertRaisesRegex(ValueError, "Finite variance alone"):
            mean_interval(x)
        with self.assertRaisesRegex(ValueError, "outside"):
            mean_interval(x, value_range=(0., 9.))

    def test_tail_interval_uses_disjoint_pairs_and_total_risk(self):
        x = np.random.default_rng(144).normal(size=500)
        total, fit_risk = .06, .05
        tau, theta, trim = 5., .15, 3
        lo, hi = mean_interval(x, total, tail=(tau, theta), fit_risk=fit_risk, trim=trim)
        m = len(x) // 2
        p = (1-theta) / tau
        guesses = np.linspace(trim/m, p, 150001)
        kl = guesses * np.log(guesses/p) + (1-guesses) * np.log((1-guesses)/(1-p))
        f = tau * (guesses[m * kl >= -log(total - fit_risk)][-1] - trim/m)
        b = np.sort((x[::2] - x[1::2])**2 / 2)[:-trim].sum() / m
        radius = error_factor(len(x), fit_risk) * sqrt(b/f * (-2 * log(fit_risk)) / len(x))
        center = fit_mean(x, fit_risk).location
        np.testing.assert_allclose([lo, hi], [center - radius, center + radius], atol=2e-6)
        self.assertEqual((lo, hi), mean_interval(x, total, tail=(tau, theta), trim=trim))
        self.assertEqual(mean_interval(x, total, tail=(tau, theta), trim=230), (-np.inf, np.inf))
        with self.assertRaisesRegex(ValueError, "below total delta"):
            mean_interval(x, .05, tail=(tau, theta), fit_risk=.05)

    def test_paper_invoice_draw(self):
        pop = np.loadtxt(DATA / "gross_invoices.csv", skiprows=1)
        self.assertEqual(len(pop), 19_959)
        self.assertEqual(round(np.sort(pop)[-199:].sum() / pop.sum() * 100, 2), 19.24)
        self.assertEqual(round(pop.std(), 2), 1778.93)
        rng = np.random.default_rng([20261216, 5000])
        # Version 5 of the paper used the first invoice sample in its 201st batch.
        for _ in range(201):
            x = rng.choice(pop, (50, 5000))[0]
        self.assertEqual(round(x[0], 2), 317.15)
        self.assertEqual(round(fit_mean(x).location, 2), 643.04)
        half_width = error_factor(len(x), .05) * pop.std() * sqrt(2*log(20)/len(x))
        self.assertEqual(round(half_width, 2), 80.77)
        start = x.copy()
        start[0], x[0] = 300., pop.max()
        self.assertEqual(round(fit_mean(start).location, 2), 643.03)
        self.assertEqual(round(fit_mean(x).location, 2), 674.31)
