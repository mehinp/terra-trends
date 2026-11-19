"""Closure-record survival: timing, shrinkage and the probability it produces."""

import unittest

import numpy as np
import pandas as pd

from terra_trends.models.closure_survival import (
    PROBABILITY_LIMITS,
    PUBLICATION_LAG,
    RATIO_LIMITS,
    base_survival,
    business_adjusted,
    closure_record,
    county_survival,
)


def outcomes(rates: dict[int, float], estabs: float, years=range(2002, 2021)):
    """County-sector rows where county `geo` closes `rates[geo]` of `estabs` every year."""
    rows = [
        {
            "GeoID": geo,
            "Sector": "Retail trade",
            "Year": year,
            "estabs": estabs,
            "exits_1y": estabs * rate,
        }
        for geo, rate in rates.items()
        for year in years
    ]
    return pd.DataFrame(rows)


class ClosureRecordTests(unittest.TestCase):
    def test_ratio_orders_counties_by_their_closure_rate(self):
        record = closure_record(outcomes({1: 0.05, 2: 0.10, 3: 0.20}, 1000.0), 2020)
        ratio = record["ratio"].droplevel("Sector")
        self.assertLess(ratio[1], ratio[2])
        self.assertLess(ratio[2], ratio[3])
        self.assertAlmostEqual(record["ref_rate"].iloc[0], 0.35 / 3)

    def test_only_published_years_are_used(self):
        data = outcomes({1: 0.05, 2: 0.10}, 1000.0)
        as_of = 2015
        last_visible = as_of - PUBLICATION_LAG - 1
        before = closure_record(data, as_of)
        changed = data.copy()
        future = changed["Year"] > last_visible
        changed.loc[future, "exits_1y"] = changed.loc[future, "estabs"] * 0.9
        pd.testing.assert_frame_equal(before, closure_record(changed, as_of))
        self.assertEqual(before["n"].iloc[0], 1000.0 * (last_visible - 2002 + 1))

    def test_small_counties_are_pulled_toward_the_national_rate(self):
        big = outcomes({1: 0.05, 2: 0.10}, 5000.0)
        tiny = outcomes({3: 0.0}, 2.0)
        both = pd.concat([big, tiny])
        record = closure_record(both, 2020, prior_strength=100.0)
        ratio = record["ratio"].droplevel("Sector")
        self.assertEqual(record["raw_rate"].droplevel("Sector")[3], 0.0)
        # 32 quiet establishment-years are weak evidence against 100 of prior.
        self.assertGreater(ratio[3], 0.5)
        self.assertLess(ratio[3], 1.0)
        unshrunk = closure_record(both, 2020, prior_strength=1e-9)
        self.assertEqual(unshrunk["ratio"].droplevel("Sector")[3], RATIO_LIMITS[0])

    def test_history_window_limits_the_years_pooled(self):
        data = outcomes({1: 0.05, 2: 0.10}, 100.0)
        record = closure_record(data, 2020, history_years=5)
        self.assertEqual(record["n"].iloc[0], 500.0)

    def test_suppressed_years_are_skipped(self):
        data = outcomes({1: 0.05, 2: 0.10}, 100.0)
        data.loc[(data["GeoID"] == 1) & (data["Year"] < 2010), "exits_1y"] = np.nan
        record = closure_record(data, 2020)
        self.assertEqual(record["n"].droplevel("Sector")[1], 100.0 * (2017 - 2010 + 1))


class SurvivalProbabilityTests(unittest.TestCase):
    def test_average_or_missing_risk_returns_the_national_curve(self):
        base = base_survival("Retail trade", "3y")
        self.assertAlmostEqual(float(county_survival(base, 1.0, "3y")), base)
        self.assertAlmostEqual(float(county_survival(base, np.nan, "3y")), base)

    def test_higher_risk_lowers_survival_and_stays_a_probability(self):
        base = base_survival("Retail trade", "3y")
        ratios = np.array([0.01, 0.5, 1.0, 2.0, 100.0])
        p = county_survival(base, ratios, "3y")
        self.assertTrue(np.all(np.diff(p) <= 0))
        self.assertTrue(np.all((p > 0) & (p < 1)))
        floor = float(county_survival(base, RATIO_LIMITS[0], "3y"))
        self.assertAlmostEqual(float(p[0]), floor)

    def test_unknown_sector_uses_the_default_curve(self):
        self.assertEqual(base_survival("Not a sector", "5y"), 0.44)

    def test_age_and_size_shift_within_limits(self):
        young_small = business_adjusted(0.6, 0, 2)
        old_large = business_adjusted(0.6, 30, 500)
        self.assertLess(young_small, 0.6)
        self.assertGreater(old_large, 0.6)
        capped = business_adjusted(0.9999, 30, 5000)
        self.assertLessEqual(capped, PROBABILITY_LIMITS[1])


if __name__ == "__main__":
    unittest.main()
