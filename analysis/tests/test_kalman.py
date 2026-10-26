"""Causality and basic behaviour of the Kalman level feature."""

import unittest

import numpy as np

from terra_trends.models import kalman


def synthetic(seed=0, counties=30, years=16, sectors=3):
    rng = np.random.default_rng(seed)
    level = np.cumsum(rng.normal(0, 0.3, (counties, years, sectors)), axis=1) * 0.2
    return level + rng.normal(0, 1.0, level.shape)


class KalmanTests(unittest.TestCase):
    def setUp(self):
        self.x = synthetic()
        self.fit = slice(2, 10)

    def test_shapes_and_finite_output(self):
        out = kalman.kalman_cube(self.x, self.fit)
        self.assertEqual(out.level.shape, self.x.shape)
        self.assertEqual(out.variance.shape, self.x.shape)
        self.assertEqual(out.phi.shape, (3,))
        self.assertTrue(np.isfinite(out.level).all())
        self.assertTrue((out.variance > 0).all())

    def test_level_at_a_year_ignores_later_data(self):
        base = kalman.kalman_cube(self.x, self.fit)
        later = self.x.copy()
        later[:, 12:] += 50.0  # beyond the fit window
        changed = kalman.kalman_cube(later, self.fit)
        np.testing.assert_allclose(base.level[:, :12], changed.level[:, :12])
        np.testing.assert_array_equal(base.phi, changed.phi)

    def test_parameters_depend_only_on_fit_years(self):
        altered = self.x.copy()
        altered[:, self.fit.stop :] = 0.0
        a = kalman.kalman_cube(self.x, self.fit)
        b = kalman.kalman_cube(altered, self.fit)
        np.testing.assert_array_equal(a.phi, b.phi)

    def test_missing_values_carry_the_level_forward(self):
        x = self.x.copy()
        x[:, 8, :] = np.nan
        out = kalman.kalman_cube(x, self.fit)
        self.assertTrue(np.isfinite(out.level).all())
        self.assertTrue((out.variance[:, 8] > out.variance[:, 7] * 0.99).all())

    def test_smooths_noise(self):
        out = kalman.kalman_cube(self.x, self.fit)
        self.assertLess(out.level.std(), self.x.std())

    def test_standardise_uses_only_fit_years(self):
        shocked = self.x.copy()
        shocked[:, self.fit.stop :] = 1000.0
        a = kalman.standardise(self.x, self.fit)
        b = kalman.standardise(shocked, self.fit)
        np.testing.assert_allclose(a[:, : self.fit.stop], b[:, : self.fit.stop])


if __name__ == "__main__":
    unittest.main()
