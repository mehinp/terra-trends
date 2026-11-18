"""Survival-signal fit: recovers known effects, scores rankings, and never looks ahead."""

import unittest

import numpy as np
import pandas as pd

from terra_trends.evaluation.survival_fit import (
    FEATURES,
    fit,
    past_closure_rate,
    past_county_rate,
    ranking_scores,
)


def synthetic(n_counties=60, years=range(2005, 2015), sectors=("A", "B"), seed=0):
    """Closures driven by emp_trend (protective) and volatility (harmful) only."""
    rng = np.random.default_rng(seed)
    rows = []
    for s_i, sector in enumerate(sectors):
        for year in years:
            base = -2.3 + 0.2 * rng.standard_normal()
            for c in range(n_counties):
                x = rng.standard_normal(len(FEATURES))
                eta = base - 0.6 * x[0] + 0.4 * x[4] + (0.3 * x[0] if s_i == 1 else 0.0)
                n = 200.0
                k = rng.binomial(int(n), 1 / (1 + np.exp(-eta)))
                rows.append(
                    {
                        "GeoID": c,
                        "Sector": sector,
                        "Year": year,
                        "n": n,
                        "k": float(k),
                        **dict(zip(FEATURES, x)),
                    }
                )
    return pd.DataFrame(rows)


class FitTests(unittest.TestCase):
    def test_recovers_direction_and_size_of_shared_effects(self):
        df = synthetic()
        m = fit(df, penalty=1.0)  # heavy pooling: per-sector adjustments near zero
        raw = m.shared / m.feature_sd
        self.assertLess(raw[0], -0.3)
        self.assertGreater(raw[4], 0.2)
        self.assertTrue(np.all(np.abs(raw[1:4]) < 0.1))
        self.assertTrue(m.extra["converged"])

    def test_light_penalty_lets_sectors_differ(self):
        m = fit(synthetic(), penalty=1e-5)
        per = m.weights_raw_units()["per_sector"]
        self.assertGreater(per["B"]["emp_trend"] - per["A"]["emp_trend"], 0.15)

    def test_fitted_risk_ranks_better_than_noise(self):
        df = synthetic(seed=1)
        m = fit(df[df["Year"] < 2012], penalty=1e-2)
        test = df[df["Year"] >= 2012]
        good = ranking_scores(test, m.risk(test))
        noise = ranking_scores(
            test, np.random.default_rng(2).standard_normal(len(test))
        )
        self.assertGreater(good["spearman"], 0.3)
        self.assertLess(abs(noise["spearman"]), 0.1)
        self.assertGreater(
            good["riskiest_fifth_closure_rate"], good["safest_fifth_closure_rate"]
        )


class ReferenceTests(unittest.TestCase):
    def test_past_rate_only_uses_published_outcomes(self):
        o = pd.DataFrame(
            {
                "GeoID": [1] * 5,
                "Sector": ["A"] * 5,
                "Year": [2010, 2011, 2012, 2013, 2014],
                "estabs": [100.0] * 5,
                "exits_1y": [10.0, 20.0, 30.0, 40.0, np.nan],
                "exits_3y": [60.0, 90.0, np.nan, np.nan, np.nan],
            }
        )
        one = past_closure_rate(o, 1)
        self.assertTrue(np.isnan(one.iloc[0]))  # nothing published yet in 2010
        self.assertAlmostEqual(one.iloc[1], 0.10)  # 2010 outcome is known in 2011
        self.assertAlmostEqual(one.iloc[3], (10 + 20 + 30) / 300)
        three = past_closure_rate(o, 3)
        self.assertTrue(np.isnan(three.iloc[2]))
        self.assertAlmostEqual(
            three.iloc[3], 0.60
        )  # 2010's 3-year outcome is known in 2013

    def test_changing_future_outcomes_does_not_change_the_past(self):
        o = pd.DataFrame(
            {
                "GeoID": [1] * 4,
                "Sector": ["A"] * 4,
                "Year": [2010, 2011, 2012, 2013],
                "estabs": [100.0] * 4,
                "exits_1y": [10.0, 20.0, 30.0, 40.0],
            }
        )
        before = past_closure_rate(o, 1)
        o.loc[3, "exits_1y"] = 99.0
        after = past_closure_rate(o, 1)
        pd.testing.assert_series_equal(before.iloc[:4], after.iloc[:4])


class CountyReferenceTests(unittest.TestCase):
    def test_past_newcomer_rate_only_uses_published_windows(self):
        fwd = pd.DataFrame(
            {
                "GeoID": [7] * 4,
                "Year": [2010, 2011, 2012, 2013],
                "n_1y": [100.0] * 4,
                "k_1y": [10.0, 20.0, 30.0, 40.0],
                "n_3y": [300.0, 300.0, np.nan, np.nan],
                "k_3y": [60.0, 90.0, np.nan, np.nan],
            }
        )
        one = past_county_rate(fwd, 1)
        self.assertTrue(np.isnan(one.iloc[0]))
        self.assertAlmostEqual(one.iloc[2], (10 + 20) / 200)
        three = past_county_rate(fwd, 3)
        self.assertTrue(np.isnan(three.iloc[2]))
        self.assertAlmostEqual(three.iloc[3], 60 / 300)
        fwd.loc[3, "k_1y"] = (
            99.0  # changing the latest outcome leaves earlier years alone
        )
        pd.testing.assert_series_equal(one.iloc[:4], past_county_rate(fwd, 1).iloc[:4])


if __name__ == "__main__":
    unittest.main()
