"""Vectorized forecast summaries and bundle geography helpers."""

import unittest

import numpy as np

from terra_trends.pipeline.forecasting import summarize_forecasts
from terra_trends.pipeline.national_bundle import member_fips

RATES = {0: -0.05, 1: 0.02, 2: 0.06, 3: 0.12}


class SummarizeForecastsTests(unittest.TestCase):
    def test_matches_hand_computed_values_for_a_large_county(self):
        probs = np.array([[[0.1, 0.2, 0.3, 0.4]] * 3])  # one series, 3 steps
        result = summarize_forecasts(
            probs, np.array([1e6]), RATES, regional_premium=0.0
        )
        annual = 0.1 * -0.05 + 0.2 * 0.02 + 0.3 * 0.06 + 0.4 * 0.12
        self.assertAlmostEqual(result["1y"]["compound_multiplier"][0], 1 + annual)
        self.assertAlmostEqual(
            result["3y"]["compound_multiplier"][0], (1 + annual) ** 3
        )
        # Five years repeat the last modeled step.
        self.assertAlmostEqual(result["5y"]["annual_growth_rate"][0], annual)
        self.assertAlmostEqual(result["3y"]["revenue_score"][0], 0.3 + 0.4 + 0.2 * 0.2)
        self.assertAlmostEqual(
            result["3y"]["economic_adjustment"][0], (1 + annual) ** 3 / 1.02**3
        )

    def test_small_counties_are_pulled_toward_uniform_and_nan_is_left_alone(self):
        probs = np.array([[[0.0, 0.0, 0.0, 1.0]]] * 3)
        pops = np.array([10_000.0, 40_000.0, np.nan])
        result = summarize_forecasts(probs, pops, RATES)
        strong = result["1y"]["class_probs"][:, 3]
        self.assertAlmostEqual(strong[0], 0.25 * 1.0 + 0.75 * 0.25)  # alpha = 0.25
        self.assertAlmostEqual(strong[1], 1.0)  # at the threshold: untouched
        self.assertAlmostEqual(strong[2], 1.0)  # unknown population: untouched

    def test_regional_premium_only_changes_the_economic_adjustment(self):
        probs = np.full((2, 3, 4), 0.25)
        base = summarize_forecasts(probs, None, RATES, regional_premium=0.0)
        boosted = summarize_forecasts(probs, None, RATES, regional_premium=0.008)
        np.testing.assert_allclose(
            base["3y"]["compound_multiplier"], boosted["3y"]["compound_multiplier"]
        )
        np.testing.assert_allclose(
            boosted["3y"]["economic_adjustment"],
            base["3y"]["economic_adjustment"] * 1.008**3,
        )


class BundleGeographyTests(unittest.TestCase):
    def test_plain_counties_draw_themselves_and_combined_areas_their_members(self):
        members = {51901: [51003, 51540], 13001: [13001], 27165: []}
        self.assertEqual(member_fips(51901, members), ["51003", "51540"])
        self.assertEqual(member_fips(13001, members), ["13001"])
        self.assertEqual(member_fips(27165, members), ["27165"])  # falls back to itself
        self.assertEqual(member_fips(2063, {}), ["02063", "02261"])  # boundary alias


if __name__ == "__main__":
    unittest.main()
