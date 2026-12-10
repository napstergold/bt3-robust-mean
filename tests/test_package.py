import math
import unittest

import numpy as np
from scipy.stats import binom

from bt3_mean import BT3Fit, FastBFit, confidence_interval_bt3, fit_bt3, fit_fast_b
from bt3_mean._baselines import median_of_means, mom_calibration


class PracticalFitTest(unittest.TestCase):
    def test_scalar_fit_reports_location_without_an_interval(self):
        x = np.r_[np.zeros(25), np.tile([1., 2., -4., 10.], 19)]
        delta = .001
        result = fit_bt3(x, delta)
        self.assertIsInstance(result, BT3Fit)
        self.assertEqual(result.location.shape, (1,))
        self.assertAlmostEqual(result.trimmed_mass, -math.log(delta) / 3)
        self.assertAlmostEqual(result.gap_per_mass, 0., places=12)
        self.assertGreater(result.scale, 0.)
        self.assertFalse(hasattr(result, "leading_radius"))
        self.assertIsNone(result.variance_bound_radius)

    def test_vector_translation_and_scale(self):
        x = np.random.default_rng(17).standard_t(3, (350, 4))
        shift = np.arange(4.)
        fit = fit_bt3(x)
        transformed = fit_bt3(3 * x + shift)
        np.testing.assert_allclose(transformed.location, 3 * fit.location + shift, atol=1e-11)
        self.assertAlmostEqual(transformed.scale, 3 * fit.scale)
        self.assertLessEqual(fit.gap_per_mass, fit_bt3(x, spectral_steps=0).gap_per_mass)

    def test_sparse_fit_can_have_a_positive_bound(self):
        x = np.r_[np.zeros(80), 200.]
        result = fit_bt3(x, .01, variance_bound=490.)
        self.assertEqual(result.location[0], 0.)
        self.assertEqual(result.scale, 0.)
        self.assertEqual(result.trimmed_mass, 1.)
        self.assertGreater(result.variance_bound_radius, 0.)
        constant = fit_bt3(np.full(80, 5.), variance_bound=0.)
        self.assertEqual(constant.variance_bound_radius, 0.)

    def test_variance_bound_radius_contains_the_mom_interval(self):
        x = np.random.default_rng(49).exponential(size=100)
        delta = .01
        variance = 1.
        result = fit_bt3(x, delta, variance_bound=variance)
        blocks, factor = mom_calibration(len(x), delta)
        center = median_of_means(x[:, None], delta)[0]
        self.assertAlmostEqual(result.variance_bound_radius, abs(result.location[0] - center) + factor)
        block_size = len(x) // blocks
        p = 1 / (1 + block_size * factor**2)
        self.assertLessEqual(2 * binom.sf(blocks // 2, blocks, p), delta + 1e-14)

    def test_variance_bound_calibration_at_small_deltas(self):
        x = np.arange(2000.)
        for delta in (1e-300, np.float32(1e-45)):
            with self.subTest(delta=delta):
                fit = fit_bt3(x, delta, variance_bound=1e6)
                self.assertTrue(math.isfinite(fit.variance_bound_radius))

    def test_recenter_preserves_small_differences_between_means(self):
        low = 1.
        high = np.nextafter(low, 2.)
        half_gap = (high - low) / 2
        fit = fit_bt3(np.tile([low, high], 40), variance_bound=half_gap**2)
        self.assertGreaterEqual(fit.variance_bound_radius, half_gap)

    def test_interval_requires_exactly_one_bound(self):
        x = np.arange(80.)
        for options in ({}, {"variance_bound": 1., "value_range": (0., 79.)}):
            with self.subTest(options=options), self.assertRaisesRegex(
                ValueError, "exactly one of variance_bound or value_range"
            ):
                confidence_interval_bt3(x, **options)

    def test_interval_uses_the_requested_bound(self):
        x = np.linspace(0., 10., 240)
        delta = .02
        fit = fit_bt3(x, delta, variance_bound=25.)
        center = fit.location[0]
        radius = fit.variance_bound_radius
        expected = (center - radius, center + radius)
        self.assertEqual(confidence_interval_bt3(x, delta, variance_bound=25.), expected)
        self.assertEqual(confidence_interval_bt3(x, delta, value_range=(0., 10.)), expected)
        self.assertEqual(confidence_interval_bt3(np.full(80, 5.), value_range=(5., 5.)), (5., 5.))

    def test_interval_rejects_invalid_or_contradicted_ranges(self):
        x = np.arange(80.)
        for value_range in ((79., 0.), (0., 78.), (0., np.inf), (0.,), "01"):
            with self.subTest(value_range=value_range), self.assertRaisesRegex(ValueError, "value_range"):
                confidence_interval_bt3(x, value_range=value_range)
        with self.assertRaisesRegex(ValueError, "scalar"):
            confidence_interval_bt3(np.ones((80, 2)), value_range=(0., 1.))

    def test_invalid_inputs(self):
        cases = [
            ([1., 2.], {}),
            ([1., np.nan] * 30, {}),
            (np.ones((80, 0)), {}),
            (np.ones((80, 2)), {"variance_bound": 1.}),
            (np.ones(80), {"variance_bound": -1.}),
            (np.ones(80), {"variance_bound": np.inf}),
            (np.ones(80), {"delta": 1.}),
            (np.ones(80), {"spectral_steps": -1}),
        ]
        for x, options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                fit_bt3(x, **options)


class ReferenceFitTest(unittest.TestCase):
    def test_guard_is_visible_and_matches_the_mean(self):
        x = np.arange(80., dtype=float).reshape(-1, 1)
        fit = fit_fast_b(x, 7)
        self.assertIsInstance(fit, FastBFit)
        self.assertEqual(fit.path, "guard")
        np.testing.assert_allclose(fit.location, x.mean(axis=0))

    def test_active_numerical_solver_and_sparse_path(self):
        x = np.random.default_rng(20261210).standard_t(3, (3000, 4))
        fit = fit_fast_b(x, 52, numerical_budget=128)
        self.assertGreater(fit.trials, 0)
        self.assertTrue(np.isfinite(fit.location).all())
        self.assertEqual(fit_fast_b(np.ones((3000, 2)), 52, numerical_budget=128).path, "sparse")

    def test_reference_confidence_input_is_a_positive_integer(self):
        x = np.ones((80, 2))
        for ell in (0, -1, 7.5, True):
            with self.subTest(ell=ell), self.assertRaises(ValueError):
                fit_fast_b(x, ell)
        self.assertEqual(fit_fast_b(x, np.int64(7)).path, "guard")


if __name__ == "__main__":
    unittest.main()
