"""Cell features: what they contain and that they cannot see unpublished years."""

import unittest

import numpy as np

from terra_trends.data_prep import features
from terra_trends.data_prep.contributions import ContributionPanel
from terra_trends.data_prep.features import (
    FEATURE_NAMES,
    at_origin,
    build_cell_features,
)
from terra_trends.evaluation.backtest import Fold

YEARS = list(range(2001, 2016))
FIPS = ["01001", "01003", "13001", "13003", "13005"]
SECTORS = ["a", "b", "c"]


def make_panel(seed=0):
    rng = np.random.default_rng(seed)
    shape = (len(FIPS), len(YEARS), len(SECTORS))
    contrib = rng.normal(0.05, 0.3, shape)
    contrib[:, 0, :] = np.nan  # contributions start a year after the levels
    level = rng.uniform(1, 10, shape)
    total_level = level.sum(axis=2) + rng.uniform(0, 5, level.shape[:2])
    total_growth = rng.normal(2, 3, (len(FIPS), len(YEARS)))
    return ContributionPanel(
        FIPS, YEARS, SECTORS, contrib, level, total_level, total_growth
    )


def idx(name):
    return FEATURE_NAMES.index(name)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.panel = make_panel()
        self.fold = Fold(2012)  # published through 2010
        self.feats = build_cell_features(self.panel, self.fold)

    def test_only_published_years_are_returned(self):
        f = self.feats
        self.assertEqual(f.years, list(range(2001, 2011)))
        self.assertEqual(f.values.shape, (5, 10, 3, len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(f.values).all())

    def test_missing_cell_is_flagged_and_zeroed(self):
        panel = make_panel()
        panel.contrib[2, YEARS.index(2008), 1] = np.nan
        f = build_cell_features(panel, self.fold)
        row = f.values[2, f.years.index(2008), 1]
        self.assertEqual(row[idx("missing")], 1.0)
        self.assertEqual(row[idx("own")], 0.0)
        self.assertEqual(f.values[2, f.years.index(2008), 0, idx("missing")], 0.0)

    def test_first_year_has_no_contributions(self):
        f = self.feats
        self.assertTrue((f.values[:, 0, :, idx("missing")] == 1.0).all())

    def test_state_mean_is_the_other_counties_in_the_state(self):
        panel = make_panel()
        f = build_cell_features(panel, self.fold)
        y = f.years.index(2006)
        own = f.values[:, y, 0, idx("own")]
        # Georgia has three counties: each one's state mean is the mean of the other two
        ga = [2, 3, 4]
        for i in ga:
            others = [j for j in ga if j != i]
            self.assertAlmostEqual(
                f.values[i, y, 0, idx("state_mean")], own[others].mean()
            )
            # national mean: the other four counties
            rest = [j for j in range(5) if j != i]
            self.assertAlmostEqual(
                f.values[i, y, 0, idx("national_mean")], own[rest].mean()
            )

    def test_trailing_means_use_a_short_window_at_the_start(self):
        f = self.feats
        own = f.values[:, :, :, idx("own")]
        # year index 2: 2003, the second year with contributions -> mean of the two available values
        np.testing.assert_allclose(
            f.values[:, 2, :, idx("mean3")], own[:, 1:3, :].mean(axis=1)
        )
        np.testing.assert_allclose(
            f.values[:, 5, :, idx("mean3")], own[:, 3:6, :].mean(axis=1)
        )

    def test_county_growth_is_clipped_and_scaled(self):
        panel = make_panel()
        panel.total_growth[0, YEARS.index(2005)] = 500.0
        f = build_cell_features(panel, self.fold)
        got = f.values[0, f.years.index(2005), 0, idx("county_growth")]
        self.assertAlmostEqual(got, features.CLIP_GROWTH / features.GROWTH_SCALE)

    def test_share_is_zero_when_the_level_is_missing(self):
        panel = make_panel()
        panel.level[1, YEARS.index(2004), 2] = np.nan
        f = build_cell_features(panel, self.fold)
        self.assertEqual(f.values[1, f.years.index(2004), 2, idx("share")], 0.0)

    def test_kalman_settings_are_reported(self):
        k = self.feats.kalman
        self.assertEqual(k.phi.shape, (3,))
        self.assertTrue(np.isin(k.signal_share, [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]).all())


class LeakTests(unittest.TestCase):
    def test_nothing_after_the_last_published_year_reaches_the_features(self):
        fold = Fold(2012)  # published through 2010
        a = make_panel()
        b = make_panel()
        late = np.array(YEARS) > fold.known_through
        b.contrib[:, late, :] += 100.0
        b.level[:, late, :] *= 50.0
        b.total_level[:, late] *= 50.0
        b.total_growth[:, late] += 40.0
        fa = build_cell_features(a, fold)
        fb = build_cell_features(b, fold)
        np.testing.assert_array_equal(fa.values, fb.values)
        np.testing.assert_array_equal(fa.kalman.phi, fb.kalman.phi)

    def test_the_guard_would_catch_a_leak(self):
        """Sanity check: if scaling used unpublished years, the same mutation would change the output."""
        fold = Fold(2012)
        a, b = make_panel(), make_panel()
        b.contrib[:, YEARS.index(2011) :, :] += 100.0
        # same published years, different unpublished ones -> identical
        np.testing.assert_array_equal(
            build_cell_features(a, fold).values, build_cell_features(b, fold).values
        )
        # a later fold publishes 2011, so the very same change must now show up
        later = Fold(2013)
        self.assertFalse(
            np.array_equal(
                build_cell_features(a, later).values[:, :10],
                build_cell_features(b, later).values[:, :10],
            )
        )


class AtOriginTests(unittest.TestCase):
    def test_reads_the_row_for_origin_minus_lag(self):
        fold = Fold(2012)
        f = build_cell_features(make_panel(), fold)
        np.testing.assert_array_equal(
            at_origin(f, 2012, 2), f.values[:, f.years.index(2010)]
        )
        np.testing.assert_array_equal(
            at_origin(f, 2010, 2), f.values[:, f.years.index(2008)]
        )

    def test_rejects_years_that_are_not_visible(self):
        f = build_cell_features(make_panel(), Fold(2012))
        with self.assertRaises(ValueError):
            at_origin(f, 2013, 2)


if __name__ == "__main__":
    unittest.main()
