"""Survival backtest: every input respects the data available at each decision year."""

import unittest

import numpy as np
import pandas as pd

from terra_trends.evaluation.survival_backtest import (
    GROWTH_CAP,
    HORIZON,
    group_spearman,
    past_newcomer_rate,
    realised_growth,
    realised_newcomer_survival,
    recent_growth,
    signals_as_of,
    state_newcomer_rate,
    training_rows_as_of,
)


def wages(values: dict[int, float], geo=1, sector="Retail trade"):
    return pd.DataFrame(
        {
            "GeoID": geo,
            "County": "X",
            "Sector": sector,
            "Year": list(values),
            "total_wages": list(values.values()),
        }
    )


class GrowthTests(unittest.TestCase):
    def test_recent_growth_uses_latest_three_year_change_up_to_as_of(self):
        w = wages({2010: 100.0, 2013: 133.1, 2014: 1000.0})
        g = recent_growth(w, as_of=2013).iloc[0]
        self.assertAlmostEqual(g, 1.1**HORIZON, places=6)  # 10%/yr from 2010 to 2013

    def test_later_years_do_not_change_recent_growth(self):
        base = {2010: 100.0, 2013: 133.1}
        before = recent_growth(wages(base), as_of=2013).iloc[0]
        after = recent_growth(wages({**base, 2014: 5.0, 2016: 9e9}), as_of=2013).iloc[0]
        self.assertEqual(before, after)

    def test_skips_missing_years_and_caps(self):
        w = wages({2014: 100.0, 2017: 1000.0, 2019: 5.0})  # 2018 missing, 2016 missing
        g = recent_growth(w, as_of=2018).iloc[0]
        self.assertAlmostEqual(g, (1 + GROWTH_CAP) ** HORIZON)

    def test_realised_growth_spans_d_to_d_plus_horizon(self):
        w = wages({2016: 100.0, 2019: 150.0})
        self.assertAlmostEqual(realised_growth(w, 2016).iloc[0], 1.5)
        self.assertTrue(np.isnan(realised_growth(w, 2017).iloc[0]))


def yearly(rows):
    return pd.DataFrame(rows, columns=["GeoID", "Year", "n", "k"])


class NewcomerTests(unittest.TestCase):
    def data(self):
        rows = [(1, y, 100.0, float(y - 2000)) for y in range(2005, 2016)]
        rows += [(2, y, 100.0, 10.0) for y in range(2005, 2016)]
        return yearly(rows)

    def test_past_rate_only_uses_years_published_by_d(self):
        rate = past_newcomer_rate(self.data(), 2010)  # BDS through 2008
        self.assertAlmostEqual(rate.loc[1], sum(range(5, 9)) / 400)

    def test_state_rate_pools_latest_published_years(self):
        rate = state_newcomer_rate(self.data(), 2012)  # BDS 2008-2010
        expected = (8 + 9 + 10 + 10 * 3) / 600
        self.assertAlmostEqual(rate, expected)

    def test_realised_survival_needs_every_year(self):
        d = self.data()
        surv = realised_newcomer_survival(d, 2010)  # years 2011-2013
        self.assertAlmostEqual(surv.loc[1], (1 - (11 + 12 + 13) / 300) ** HORIZON)
        partial = d[~((d["GeoID"] == 2) & (d["Year"] == 2012))]
        self.assertNotIn(2, realised_newcomer_survival(partial, 2010).dropna().index)

    def test_realised_survival_needs_enough_newcomers(self):
        tiny = yearly([(3, y, 2.0, 0.0) for y in range(2011, 2014)])
        self.assertTrue(realised_newcomer_survival(tiny, 2010).isna().all())


class AsOfTests(unittest.TestCase):
    def test_training_rows_have_published_outcomes(self):
        data = pd.DataFrame({"Year": range(2003, 2020)})
        rows = training_rows_as_of(data, 2014)  # outcome year Year+1 <= 2012
        self.assertEqual(rows["Year"].min(), 2005)
        self.assertEqual(rows["Year"].max(), 2011)

    def test_signals_as_of_takes_latest_public_year(self):
        sig = pd.DataFrame(
            {
                "GeoID": [1, 1, 1],
                "Sector": ["A", "A", "A"],
                "Year": [2015, 2016, 2017],
                "wage_ratio": [1.0, 2.0, 3.0],
            }
        )
        self.assertEqual(signals_as_of(sig, 2017).loc[(1, "A"), "Year"], 2016)


class ScoringTests(unittest.TestCase):
    def frame(self, score):
        return pd.DataFrame(
            {
                "Sector": "A",
                "decision_year": 2016,
                "score": score,
                "target": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            }
        )

    def test_perfect_and_reversed_order(self):
        up = group_spearman(self.frame([1, 2, 3, 4, 5, 6]), "score", "target")
        down = group_spearman(self.frame([6, 5, 4, 3, 2, 1]), "score", "target")
        self.assertAlmostEqual(up["spearman"], 1.0)
        self.assertAlmostEqual(down["spearman"], -1.0)

    def test_constant_score_is_not_scored(self):
        flat = group_spearman(self.frame([1] * 6), "score", "target")
        self.assertEqual(flat["groups"], 0)


if __name__ == "__main__":
    unittest.main()
