"""Sector-adjusted survival backtest: inputs only use data public at each year."""

import unittest

import numpy as np
import pandas as pd

from terra_trends.evaluation.sector_survival_backtest import (
    compare_with_track_record,
    county_newcomer_rate,
    sector_track_record,
    training_rows_as_of,
    verdict,
)
from terra_trends.evaluation.survival_fit import fit


def newcomer_rows():
    rows = [(1, y, 100.0, float(y - 2000)) for y in range(2002, 2015)]
    rows += [(2, y, 100.0, 10.0) for y in range(2002, 2015)]
    return pd.DataFrame(rows, columns=["GeoID", "Year", "n", "k"])


def sector_rows():
    rows = []
    for geo in (1, 2):
        for y in range(2002, 2015):
            rows.append((geo, "Retail trade", y, 100.0, 5.0 if geo == 1 else 15.0))
    return pd.DataFrame(rows, columns=["GeoID", "Sector", "Year", "estabs", "exits_1y"])


class CountyRateTests(unittest.TestCase):
    def test_uses_only_published_years(self):
        rate = county_newcomer_rate(newcomer_rows(), as_of=2006)  # BDS 2002-2004
        self.assertAlmostEqual(rate.loc[1], (2 + 3 + 4) / 300)

    def test_later_data_does_not_change_it(self):
        before = county_newcomer_rate(newcomer_rows(), as_of=2006)
        changed = newcomer_rows()
        changed.loc[changed["Year"] >= 2005, "k"] = 99.0
        pd.testing.assert_series_equal(
            before, county_newcomer_rate(changed, as_of=2006)
        )

    def test_county_without_history_gets_state_rate(self):
        rows = pd.concat(
            [
                newcomer_rows(),
                pd.DataFrame(
                    [(3, 2010, 50.0, 5.0)], columns=["GeoID", "Year", "n", "k"]
                ),
            ]
        )
        rate = county_newcomer_rate(rows, as_of=2006)
        state = (2 + 3 + 4 + 30) / 600
        self.assertAlmostEqual(rate.loc[3], state)


class TrackRecordTests(unittest.TestCase):
    def test_value_and_timing(self):
        rec = sector_track_record(sector_rows(), as_of=2006)  # observations Y <= 2003
        state = (5 * 2 + 15 * 2) / 400  # both counties, Y = 2002-2003
        expected = np.log(((10 + 0.5) / 201) / state)
        self.assertAlmostEqual(rec.loc[(1, "Retail trade")], expected)

    def test_unpublished_closures_are_ignored(self):
        before = sector_track_record(sector_rows(), as_of=2006)
        changed = sector_rows()
        changed.loc[changed["Year"] == 2004, "exits_1y"] = (
            90.0  # BDS year 2005: not public
        )
        pd.testing.assert_series_equal(before, sector_track_record(changed, as_of=2006))


class TrainingWindowTests(unittest.TestCase):
    def test_rows_have_published_outcomes_and_complete_inputs(self):
        from terra_trends.evaluation.sector_survival_backtest import SECTOR_FEATURES

        panel = pd.DataFrame({"Year": range(2003, 2016)})
        for f in SECTOR_FEATURES:
            panel[f] = 0.0
        panel["estabs"], panel["exits_1y"] = 10.0, 1.0
        panel.loc[panel["Year"] == 2007, "volatility"] = np.nan
        rows = training_rows_as_of(panel, 2014)  # Y + 1 <= 2012
        self.assertEqual(rows["Year"].min(), 2005)
        self.assertEqual(rows["Year"].max(), 2011)
        self.assertNotIn(2007, rows["Year"].tolist())


class CustomFeatureFitTests(unittest.TestCase):
    def test_fit_uses_the_named_features(self):
        rng = np.random.default_rng(0)
        rows = []
        for year in range(2005, 2012):
            for c in range(80):
                a, b = rng.standard_normal(2)
                p = 1 / (1 + np.exp(-(-2.0 + 0.8 * a)))
                rows.append(
                    {
                        "Sector": "S",
                        "Year": year,
                        "a": a,
                        "b": b,
                        "n": 200.0,
                        "k": float(rng.binomial(200, p)),
                    }
                )
        df = pd.DataFrame(rows)
        m = fit(df, 1e-2, features=["a", "b"])
        self.assertEqual(m.features, ["a", "b"])
        w = m.weights_raw_units()["shared"]
        self.assertGreater(w["a"], 0.5)
        self.assertLess(abs(w["b"]), 0.1)


class TrackRecordComparisonTests(unittest.TestCase):
    def rows(self):
        rng = np.random.default_rng(3)
        out = []
        for year in (2016, 2017):
            for c in range(40):
                rate = 0.05 + 0.002 * c
                has = c % 4 != 0  # every fourth county lacks a track record
                out.append(
                    {
                        "Sector": "Retail trade",
                        "Year": year,
                        "n": 100.0,
                        "k": float(rng.binomial(100, rate)),
                        "risk_S": c + rng.normal(0, 3),
                        "risk_T": float(c) if has else 0.0,
                        "has_track_record": has,
                    }
                )
        return pd.DataFrame(out)

    def test_slices_and_missing_track_record(self):
        out = compare_with_track_record(self.rows())
        self.assertEqual(out["all_rows"]["rows_scored"], 80)
        self.assertEqual(out["with_track_record"]["rows_scored"], 60)
        self.assertEqual(out["without_track_record"]["rows_scored"], 20)
        self.assertNotIn("T", out["without_track_record"])
        self.assertIn("S_minus_T", out["with_track_record"])
        self.assertEqual(len(out["by_decision_year"]), 2)

    def test_verdict_uses_two_standard_errors(self):
        def h(mean, se):
            return {"S_vs_T": {"all_rows": {"S_minus_T": {"mean": mean, "se": se}}}}

        v = verdict({"1y": h(0.05, 0.01), "3y": h(0.01, 0.01)})
        self.assertEqual(v["1y"], "S better")
        self.assertEqual(v["3y"], "tie")
        self.assertEqual(verdict({"3y": h(-0.05, 0.01)})["3y"], "T better")


if __name__ == "__main__":
    unittest.main()
