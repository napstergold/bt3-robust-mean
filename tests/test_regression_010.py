from dataclasses import asdict
import json
from pathlib import Path
import unittest

import numpy as np

from bt3_mean import confidence_interval_bt3, fit_bt3, fit_fast_b


class LegacyWheelRegression(unittest.TestCase):
    def test_saved_release_outputs(self):
        data = Path(__file__).with_name("data")
        expected = json.loads((data / "legacy_010.json").read_text())
        x = np.tile([1., 5., -2., 4.], 60)
        matrix = np.random.default_rng(20261210).standard_t(3, (3000, 4))
        actual = {
            "fit_bt3_scalar": asdict(fit_bt3(x, .05, value_range=(-2, 5))),
            "fit_bt3_vector": asdict(fit_bt3(matrix, .01, spectral_steps=2)),
            "fit_bt3_sparse": asdict(fit_bt3(np.r_[np.zeros(80), 200.], .01, variance_bound=490.)),
            "confidence_interval_bt3": confidence_interval_bt3(x, .05, value_range=(-2, 5)),
            "fit_fast_b_guard": asdict(fit_fast_b(matrix[:80], 7)),
            "fit_fast_b_active": asdict(fit_fast_b(matrix, 52, numerical_budget=128)),
            "fit_fast_b_sparse": asdict(fit_fast_b(np.ones((3000, 2)), 52, numerical_budget=128)),
        }
        np.testing.assert_allclose(actual.pop("confidence_interval_bt3"),
                                   expected.pop("confidence_interval_bt3"), rtol=1e-12)
        for case, result in actual.items():
            values = expected[case]
            self.assertEqual(values.keys(), result.keys())
            for field, value in result.items():
                with self.subTest(case=case, field=field):
                    if isinstance(value, (float, np.ndarray)):
                        np.testing.assert_allclose(value, values[field], rtol=1e-11, atol=1e-12)
                    else:
                        self.assertEqual(value, values[field])
