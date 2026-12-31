from math import log, sqrt
import unittest

import numpy as np
from scipy.optimize import minimize

from bt3_mean import compare_means, error_factor, fit_means


def loss(x, q, point):
    location, scale = point[:-1], point[-1]
    lengths = np.sqrt(scale**2 + 2 * ((x - location)**2).sum(axis=1))
    kept = scale / lengths
    value = lengths.sum() - (len(x) - q) * scale
    gradient = np.r_[2 * (location - x).T @ (1 / lengths), kept.sum() - (len(x) - q)]
    return value, gradient


class SeveralMeansTest(unittest.TestCase):
    def test_against_a_generic_optimizer(self):
        rng = np.random.default_rng(612)
        for d, n, delta in ((2, 500, .05), (3, 500, .001), (5, 2000, .01), (12, 700, .02)):
            x = rng.standard_t(2.5, (n, d)) @ np.diag(np.linspace(1, 3, d)) + 4
            fit = fit_means(x, delta)
            q = fit.mass_budget
            start = np.r_[x.mean(axis=0), fit.scale * 1.5]
            best = minimize(lambda p: loss(x, q, p), start, jac=True, method="L-BFGS-B",
                            bounds=[(None, None)] * d + [(1e-9, None)],
                            options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 5000})
            with self.subTest(d=d):
                point = np.r_[fit.location, fit.scale]
                self.assertLessEqual(loss(x, q, point)[0], best.fun + 1e-8)
                np.testing.assert_allclose(point, best.x, rtol=1e-4, atol=1e-4)
                self.assertAlmostEqual(fit.trimmed_mass, q, places=7)
                self.assertTrue(np.all((fit.weights_removed >= 0) & (fit.weights_removed <= 1)))

    def test_budget_and_multiplier(self):
        x = np.random.default_rng(3).normal(size=(500, 5))
        for delta, mass in ((.05, 3.10), (.001, 4.70)):
            fit = fit_means(x, delta)
            self.assertEqual(fit.mass_budget, mass)
            self.assertEqual(fit.error_factor, error_factor(500, delta, 5))
        self.assertIsNone(fit_means(x[:499], .05).error_factor)

    def test_scale_zero(self):
        x = np.full((500, 2), 8.)
        x[-1] = [1., 2.]
        fit = fit_means(x, .05)
        np.testing.assert_array_equal(fit.location, [8., 8.])
        self.assertEqual((fit.scale, fit.weights_removed[-1]), (0., 1.))
        self.assertAlmostEqual(fit.trimmed_mass, fit.mass_budget)

    def test_shift_scale_rotation_and_huge_row(self):
        x = np.random.default_rng(24).standard_t(3, (500, 2))
        before, fit = x.copy(), fit_means(x)
        for factor in (3., -1e-200, 1e300):
            moved = fit_means(x * factor + 10 * factor)
            np.testing.assert_allclose(moved.location / factor - 10, fit.location, atol=1e-8)
            self.assertAlmostEqual(moved.scale / abs(factor), fit.scale, places=7)
        turn = np.array([[.6, -.8], [.8, .6]])
        np.testing.assert_allclose(fit_means(x @ turn).location, fit.location @ turn, atol=1e-8)
        x[0] = 1e12
        self.assertLess(np.abs(fit_means(x).location - fit.location).max(), .3)
        np.testing.assert_array_equal(x[1:], before[1:])

    def test_invalid_input(self):
        for x in (np.ones(9), np.ones((9, 1)), np.ones((2, 3)), [[1., np.nan]] * 9):
            with self.assertRaises(ValueError):
                fit_means(x)


class CompareMeansTest(unittest.TestCase):
    def test_variance_bound(self):
        x = np.random.default_rng(8).normal(size=(500, 3))
        contrasts = np.array([[1., -1., 0.], [.5, .5, -1.], [0., 0., 0.]])
        lower, upper = compare_means(x, contrasts, .01, variance_bound=4.)
        center = contrasts @ fit_means(x, .01).location
        radius = np.linalg.norm(contrasts, axis=1) * error_factor(500, .01, 3) * 2 * sqrt(2 * log(100) / 500)
        np.testing.assert_allclose([lower, upper], [center - radius, center + radius])
        self.assertEqual(compare_means(x, contrasts[0], .01, variance_bound=4.), (lower[0], upper[0]))

    def test_tail_condition(self):
        x = np.random.default_rng(9).normal(size=(15000, 12))
        a = np.r_[np.full(6, 1/6), np.full(6, -1/6)]
        lower, upper = compare_means(x, a, .001, tail=(20, .15), trim=5)
        pairs = (x[::2] - x[1::2]) / sqrt(2)
        pairs = pairs[np.argsort((pairs**2).sum(axis=1))[:-5]]
        v = np.linalg.eigvalsh(pairs.T @ pairs)[-1] / 7500
        # 0.6514881 is the verified factor of Section 4.2 of the paper.
        radius = 2.136 * sqrt(v / .6514881 * 2 * -log(.0008) / 15000 / 3)
        self.assertAlmostEqual((upper - lower) / 2 / radius, 1, places=5)
        self.assertEqual(compare_means(x, a, .001, tail=(20, .15), trim=400), (-np.inf, np.inf))

    def test_invalid_input(self):
        x = np.zeros((500, 2))
        for a, options in (([1.], {"variance_bound": 1}), ([1., 0.], {}),
                           ([1., 0.], {"variance_bound": 1, "tail": (20, .1)}),
                           ([1., 0.], {"variance_bound": -1}),
                           ([1., 0.], {"variance_bound": 1, "trim": 2}),
                           ([1., 0.], {"tail": (20, .1), "fit_risk": .05})):
            with self.subTest(a=a, options=options), self.assertRaises(ValueError):
                compare_means(x, a, **options)


if __name__ == "__main__":
    unittest.main()
