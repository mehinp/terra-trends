"""BDS loading and closure-outcome contracts."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from terra_trends.data_prep.bds import (
    age_group_closures,
    forward_closures,
    load_county_sector,
    sector_outcomes,
)


def _num(value: object) -> float:
    """A frame cell as a float (pandas types .loc lookups too loosely)."""
    return float(np.asarray(value, dtype=float))


HEADER = "year,st,cty,sector,firms,estabs,emp,estabs_exit,estabs_exit_rate"


def write_bds(path: Path, rows):
    lines = [HEADER] + [
        f"{y},{st},{cty},{sec},1,{e},1,{x},0" for y, st, cty, sec, e, x in rows
    ]
    path.write_text("\n".join(lines) + "\n")


class LoadTests(unittest.TestCase):
    def test_keeps_one_state_drops_unknown_county_and_old_years(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "bds.csv"
            write_bds(
                f,
                [
                    (2001, "13", "001", "44-45", 10, 1),  # too early
                    (2002, "13", "001", "44-45", 10, "D"),
                    (2002, "13", "999", "44-45", 10, 1),  # unknown county
                    (2002, "01", "001", "44-45", 10, 1),  # other state
                ],
            )
            df = load_county_sector(f)
        self.assertEqual(df["GeoID"].tolist(), [13001])
        self.assertEqual(df["Year"].tolist(), [2002])
        self.assertTrue(np.isnan(df["estabs_exit"].iloc[0]))


class OutcomeTests(unittest.TestCase):
    def frame(self):
        rows = []
        for year, exits in zip(range(2002, 2007), [1, 2, 3, 4, 5]):
            rows.append((13001, year, "44-45", 100.0, float(exits)))
            for code in ("54", "55", "56"):
                rows.append((13001, year, code, 10.0, 1.0))
        rows.append((13001, 2003, "72", 20.0, np.nan))
        rows.append((13001, 2004, "72", 20.0, 2.0))
        return pd.DataFrame(
            rows, columns=["GeoID", "Year", "naics", "estabs", "estabs_exit"]
        )

    def test_exits_come_from_the_following_years(self):
        out = sector_outcomes(self.frame(), horizons=(1, 3)).set_index(
            ["Sector", "Year"]
        )
        retail = out.loc["Retail trade"]
        self.assertEqual(retail.loc[2002, "exits_1y"], 2)  # closures reported in 2003
        self.assertEqual(retail.loc[2002, "exits_3y"], 2 + 3 + 4)
        self.assertTrue(np.isnan(_num(retail.loc[2006, "exits_1y"])))  # no 2007 data
        self.assertTrue(np.isnan(_num(retail.loc[2005, "exits_3y"])))

    def test_multi_code_sectors_are_summed(self):
        out = sector_outcomes(self.frame(), horizons=(1,)).set_index(["Sector", "Year"])
        self.assertEqual(
            out.loc[("Professional and business services", 2002), "estabs"], 30
        )
        self.assertEqual(
            out.loc[("Professional and business services", 2002), "exits_1y"], 3
        )

    def test_suppressed_closures_stay_missing(self):
        out = sector_outcomes(self.frame(), horizons=(1,)).set_index(["Sector", "Year"])
        food = out.loc["Accommodation and food services"]
        self.assertEqual(food.loc[2003, "exits_1y"], 2)  # 2004 closures were published
        self.assertTrue(
            np.isnan(_num(food.loc[2004, "exits_1y"]))
        )  # no 2005 row for food


class AgeGroupTests(unittest.TestCase):
    def rows(self):
        # county 1: two age codes in the group; BDS rate 20% means exposure = exits / 0.20
        return pd.DataFrame(
            {
                "GeoID": [1, 1, 1, 1, 2],
                "Year": [2010, 2010, 2011, 2011, 2010],
                "age": ["a", "b", "a", "b", "a"],
                "estabs": [50.0, 50.0, 40.0, 60.0, 30.0],
                "estabs_exit": [10.0, 5.0, 0.0, np.nan, 3.0],
                "exit_rate": [20.0, 10.0, 0.0, np.nan, 10.0],
            }
        )

    def test_exposure_reproduces_published_rate(self):
        out = age_group_closures(self.rows(), ["a", "b"]).set_index(["GeoID", "Year"])
        self.assertAlmostEqual(_num(out.loc[(1, 2010), "n"]), 10 / 0.2 + 5 / 0.1)
        self.assertEqual(out.loc[(1, 2010), "k"], 15)

    def test_suppressed_code_makes_the_year_missing(self):
        out = age_group_closures(self.rows(), ["a", "b"]).set_index(["GeoID", "Year"])
        self.assertTrue(np.isnan(_num(out.loc[(1, 2011), "k"])))

    def test_missing_code_drops_the_row_and_zero_closures_use_the_count(self):
        out = age_group_closures(self.rows(), ["a", "b"])
        self.assertNotIn(2, out["GeoID"].tolist())  # county 2 lacks code "b"
        only_a = age_group_closures(self.rows(), ["a"]).set_index(["GeoID", "Year"])
        self.assertEqual(
            only_a.loc[(1, 2011), "n"], 40
        )  # no closures: fall back to count

    def test_custom_keys(self):
        r = self.rows().rename(columns={"GeoID": "metro"})
        out = age_group_closures(r, ["a"], keys=["metro", "Year"])
        self.assertIn("metro", out.columns)


class ForwardClosureTests(unittest.TestCase):
    def test_windows_start_the_year_after(self):
        yearly = pd.DataFrame(
            {
                "GeoID": [1] * 5,
                "Year": [2010, 2011, 2012, 2013, 2015],
                "n": [100.0] * 5,
                "k": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        out = forward_closures(yearly, horizons=(1, 3)).set_index("Year")
        self.assertEqual(out.loc[2010, "k_1y"], 2)
        self.assertEqual(out.loc[2010, "k_3y"], 2 + 3 + 4)
        self.assertEqual(out.loc[2010, "n_3y"], 300)
        self.assertTrue(np.isnan(_num(out.loc[2013, "k_1y"])))  # 2014 is missing
        self.assertTrue(np.isnan(_num(out.loc[2011, "k_3y"])))  # window needs 2014


if __name__ == "__main__":
    unittest.main()
