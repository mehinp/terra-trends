"""Newcomer metro test: metro scope, aggregation, outcome windows and as-of timing."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from terra_trends.data_prep.bds import metro_sector_newcomers
from terra_trends.data_prep.metros import single_state_metros
from terra_trends.evaluation.newcomer_metro_backtest import (
    aggregate_to_metro,
    county_weights,
    metro_outcomes,
    metro_past_rate,
)

XWALK_HEADER = (
    "cbsacode,metropolitandivisioncode,csacode,cbsatitle,metropolitanmicropolitanstatis,"
    "metropolitandivisiontitle,csatitle,countycountyequivalent,statename,state_abbreviation,"
    "fipsstatecode,fipscountycode,centraloutlyingcounty,county_fips,county_in_cbsa"
)


def _num(value: object) -> float:
    """A frame cell as a float (pandas types .loc lookups too loosely)."""
    return float(np.asarray(value, dtype=float))


class MetroScopeTests(unittest.TestCase):
    def test_only_metros_inside_the_state(self):
        rows = [
            '"100","","","Inside, GA","Metropolitan Statistical Area","","","A","Georgia","GA","13","001","Central","13001",1',
            '"100","","","Inside, GA","Metropolitan Statistical Area","","","B","Georgia","GA","13","003","Outlying","13003",1',
            '"200","","","Cross, GA-SC","Metropolitan Statistical Area","","","C","Georgia","GA","13","005","Central","13005",1',
            '"200","","","Cross, GA-SC","Metropolitan Statistical Area","","","D","South Carolina","SC","45","001","Outlying","45001",1',
            '"300","","","Micro, GA","Micropolitan Statistical Area","","","E","Georgia","GA","13","007","Central","13007",1',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "x.csv"
            f.write_text("\n".join([XWALK_HEADER, *rows]) + "\n")
            m = single_state_metros(f)
        self.assertEqual(sorted(m["msa"].unique()), ["100"])
        self.assertEqual(sorted(m["GeoID"]), [13001, 13003])


class MetroNewcomerTests(unittest.TestCase):
    def rows(self):
        out = []
        for code, exits in (("54", 10.0), ("55", 2.0), ("56", np.nan)):
            out.append(("100", code, 2010, "b) 1 to 5", 100.0, exits, 10.0))
            out.append(("100", code, 2011, "b) 1 to 5", 100.0, 5.0, 5.0))
        out.append(("100", "44-45", 2010, "b) 1 to 5", 50.0, 5.0, 10.0))
        return pd.DataFrame(
            out,
            columns=[
                "msa",
                "naics",
                "Year",
                "age",
                "estabs",
                "estabs_exit",
                "exit_rate",
            ],
        )

    def test_codes_are_summed_and_suppression_blanks_the_year(self):
        y = metro_sector_newcomers(self.rows()).set_index(["Sector", "Year"])
        prof = "Professional and business services"
        self.assertTrue(np.isnan(_num(y.loc[(prof, 2010), "k"])))  # NAICS 56 suppressed
        self.assertEqual(y.loc[(prof, 2011), "k"], 15.0)
        self.assertAlmostEqual(_num(y.loc[("Retail trade", 2010), "n"]), 5.0 / 0.10)


def yearly(rows):
    return pd.DataFrame(rows, columns=["msa", "Sector", "Year", "n", "k"])


class OutcomeAndHistoryTests(unittest.TestCase):
    def data(self):
        rows = [("1", "A", y, 100.0, float(y - 2000)) for y in range(2002, 2016)]
        rows += [("2", "A", y, 100.0, 10.0) for y in range(2002, 2016) if y != 2013]
        rows += [("3", "A", y, 100.0, 20.0) for y in range(2012, 2016)]
        return yearly(rows)

    def test_outcome_window_needs_every_year(self):
        out = metro_outcomes(self.data(), 2011, 3).set_index("msa")
        self.assertEqual(out.loc["1", "k"], 12 + 13 + 14)
        self.assertNotIn("2", out.index)  # 2013 missing

    def test_past_rate_is_as_of_with_sector_fallback(self):
        rate = metro_past_rate(self.data(), 2010)  # BDS 2002-2008
        self.assertAlmostEqual(_num(rate.loc[("1", "A")]), sum(range(2, 9)) / 700)
        pooled = (sum(range(2, 9)) + 70) / 1400
        self.assertAlmostEqual(_num(rate.loc[("3", "A")]), pooled)  # no history yet

    def test_later_years_do_not_change_past_rate(self):
        before = metro_past_rate(self.data(), 2010)
        changed = self.data()
        changed.loc[changed["Year"] >= 2009, "k"] = 99.0
        pd.testing.assert_series_equal(before, metro_past_rate(changed, 2010))


class AggregationTests(unittest.TestCase):
    def test_weighted_average_and_zero_weight_fallback(self):
        scores = pd.DataFrame(
            {
                "GeoID": [1, 2, 3, 4],
                "Sector": ["A"] * 4,
                "risk_S": [1.0, 3.0, 10.0, 20.0],
                "risk_T": [0.0, 1.0, 2.0, 4.0],
                "risk_C": [0.1, 0.2, 0.3, 0.4],
            }
        )
        county_to_msa = pd.Series({1: "m1", 2: "m1", 3: "m2", 4: "m2"})
        weights = pd.Series(
            [3.0, 1.0, 0.0, 0.0],
            index=pd.MultiIndex.from_tuples(
                [(1, "A"), (2, "A"), (3, "A"), (4, "A")], names=["GeoID", "Sector"]
            ),
        )
        out = aggregate_to_metro(scores, county_to_msa, weights).set_index("msa")
        self.assertAlmostEqual(_num(out.loc["m1", "risk_S"]), (3 * 1 + 1 * 3) / 4)
        self.assertAlmostEqual(
            _num(out.loc["m2", "risk_S"]), 15.0
        )  # no weights: plain mean

    def test_weights_come_from_two_years_before(self):
        sector_out = pd.DataFrame(
            {
                "GeoID": [1, 1],
                "Sector": ["A", "A"],
                "Year": [2014, 2016],
                "estabs": [50.0, 80.0],
            }
        )
        self.assertEqual(county_weights(sector_out, 2016).loc[(1, "A")], 50.0)


if __name__ == "__main__":
    unittest.main()
