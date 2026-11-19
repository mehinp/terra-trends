"""Bundle scoring: the rules, and that the shipped bundle, spec and parity fixture agree."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from terra_trends.paths import BUNDLE_DIR
from terra_trends.pipeline.bundle_scoring import (
    SURVIVAL_FIELDS,
    Bundle,
    parity_fixture,
    score_bundle,
    scoring_spec,
)
from terra_trends.pipeline.bundle_survival import PARITY_FILE, area_outcomes

FORECAST_FIELDS = [
    "compound_multiplier",
    "total_growth",
    "annual_growth_rate",
    "economic_adjustment",
    "revenue_score",
    "p_shrinking",
    "p_flat",
    "p_moderate",
    "p_strong",
]
SECTOR = "Retail trade"


def write_bundle(root: Path, compound: list[float], ratio: list[float]) -> Bundle:
    """A one-sector, one-horizon bundle with the given growth multipliers and ratios."""
    n = len(compound)
    areas = [
        {
            "fips": f"{i + 1:05d}",
            "name": f"County {i}, GA",
            "state": "GA",
            "pop": 50_000 if i else 10_000,
            "members": [f"{i + 1:05d}"],
            "gdp": [],
        }
        for i in range(n)
    ]
    forecasts = np.zeros((n, 1, 1, len(FORECAST_FIELDS)), np.float32)
    forecasts[:, 0, 0, 0] = compound
    forecasts[:, 0, 0, 5:] = 0.25
    survival = np.full((n, 1, len(SURVIVAL_FIELDS)), np.nan, np.float32)
    survival[:, 0, 0] = ratio
    meta = {
        "base_year": 2024,
        "sectors": [SECTOR],
        "horizons": ["3y"],
        "forecast_fields": FORECAST_FIELDS,
        "survival_fields": SURVIVAL_FIELDS,
        "survival_years": [2002, 2022],
        "scoring": scoring_spec(),
        "gdp_years": [],
        "areas": areas,
    }
    (root / "counties.json").write_text(json.dumps(meta))
    forecasts.astype("<f4").tofile(root / "forecasts.bin")
    survival.astype("<f4").tofile(root / "survival.bin")
    return Bundle(root)


class ScoringRuleTests(unittest.TestCase):
    def score(self, compound, ratio, revenue=100_000, min_population=0):
        with tempfile.TemporaryDirectory() as directory:
            bundle = write_bundle(Path(directory), compound, ratio)
            return score_bundle(
                SECTOR,
                revenue,
                employee_count=10,
                founding_year=2016,
                horizon="3y",
                bundle=bundle,
                current_year=2026,
                min_population=min_population,
            )

    def test_lower_closure_risk_ranks_higher_at_equal_growth(self):
        rows = self.score([1.1, 1.1, 1.1], [1.5, 0.6, 1.0])
        names = [r["county"] for r in rows]
        self.assertEqual(names, ["County 1, GA", "County 2, GA", "County 0, GA"])
        self.assertEqual(rows[0]["score"], 100.0)
        self.assertEqual(rows[-1]["score"], 0.0)

    def test_missing_closure_record_scores_as_the_national_curve(self):
        rows = self.score([1.1, 1.1], [np.nan, 1.0])
        self.assertEqual(rows[0]["survival_prob"], rows[1]["survival_prob"])
        blank = next(r for r in rows if r["county"] == "County 0, GA")
        self.assertIsNone(blank["closure_ratio"])
        self.assertEqual(blank["county_survival"], blank["base_survival"])

    def test_areas_without_a_forecast_rank_last_and_are_flagged(self):
        rows = self.score([np.nan, 1.2, 1.0], [1.0, 1.0, 1.0])
        self.assertEqual([r["status"] for r in rows], ["ok", "ok", "error"])
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[-1]["tier"], "")

    def test_top_ranked_area_gets_the_top_tier(self):
        rows = self.score(list(np.linspace(1.5, 0.8, 20)), [1.0] * 20)
        tiers = [r["tier"] for r in rows]
        self.assertEqual(tiers[0], "Strong Expand")
        self.assertEqual(tiers[-1], "Avoid")
        self.assertEqual(tiers.count("Strong Expand"), 2)
        self.assertEqual(tiers.count("Cautious Expand"), 4)

    def test_projected_revenue_and_small_market_note(self):
        rows = self.score([1.25, 1.0], [1.0, 1.0], revenue=200_000)
        self.assertEqual(rows[0]["projected_revenue"], 250_000.0)
        self.assertEqual(rows[0]["notes"], "pop_dampened")  # County 0: 10,000 people
        self.assertEqual(rows[1]["notes"], "")

    def test_small_markets_are_scored_but_not_ranked(self):
        # County 0 has 10,000 people and the best growth; the others have 50,000.
        everyone = self.score([1.5, 1.2, 1.0], [1.0, 1.0, 1.0])
        self.assertEqual(everyone[0]["county"], "County 0, GA")

        rows = self.score([1.5, 1.2, 1.0], [1.0, 1.0, 1.0], min_population=25_000)
        self.assertEqual([r["status"] for r in rows], ["ok", "ok", "excluded"])
        self.assertEqual(rows[0]["county"], "County 1, GA")
        # The scale is set by ranked counties only, so the excluded one cannot stretch it.
        self.assertEqual([r["score"] for r in rows], [100.0, 0.0, 0])
        self.assertEqual(rows[0]["tier"], "Strong Expand")
        small = rows[-1]
        self.assertEqual(small["county"], "County 0, GA")
        self.assertEqual((small["tier"], small["notes"]), ("", "below_min_population"))
        self.assertGreater(
            small["survival_prob"], 0
        )  # still scored, for its detail view

    def test_small_markets_rank_ahead_of_areas_without_a_forecast(self):
        rows = self.score([1.5, np.nan, 1.0], [1.0, 1.0, 1.0], min_population=25_000)
        self.assertEqual([r["status"] for r in rows], ["ok", "excluded", "error"])

    def test_default_minimum_comes_from_the_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = write_bundle(Path(directory), [1.5, 1.2], [1.0, 1.0])
            rows = score_bundle(SECTOR, 1, 10, 2016, "3y", bundle, 2026)
        default = bundle.scoring["market_size"]["default_min_population"]
        self.assertGreater(default, 10_000)
        self.assertEqual([r["status"] for r in rows], ["ok", "excluded"])

    def test_nothing_ranked_and_negative_minimum(self):
        rows = self.score([1.5, 1.2], [1.0, 1.0], min_population=10**9)
        self.assertEqual({r["status"] for r in rows}, {"excluded"})
        self.assertEqual({r["score"] for r in rows}, {0})
        with self.assertRaises(ValueError):
            self.score([1.5], [1.0], min_population=-1)

    def test_unknown_sector_is_rejected(self):
        with self.assertRaises(ValueError):
            score_bundle("Nope", 1, 1, 2016, "3y", bundle=Bundle(BUNDLE_DIR))


class AreaOutcomeTests(unittest.TestCase):
    def test_member_counties_are_summed_into_their_area(self):
        rows = pd.DataFrame(
            {
                "GeoID": [51003, 51540, 13001],
                "Sector": [SECTOR] * 3,
                "Year": [2020] * 3,
                "estabs": [100.0, 40.0, 7.0],
                "exits_1y": [10.0, 2.0, 1.0],
            }
        )
        areas = [{"members": ["51003", "51540"]}, {"members": ["99999"]}]
        out = area_outcomes(rows, areas)
        self.assertEqual(len(out), 1)  # 13001 is in no area
        self.assertEqual(out.loc[0, "GeoID"], 0)
        self.assertEqual(out.loc[0, "estabs"], 140.0)
        self.assertEqual(out.loc[0, "exits_1y"], 12.0)


class ShippedBundleTests(unittest.TestCase):
    """The committed bundle must match the code, or the browser scores with stale rules."""

    bundle: Bundle

    @classmethod
    def setUpClass(cls):
        cls.bundle = Bundle(BUNDLE_DIR)

    def test_scoring_constants_in_the_bundle_match_the_code(self):
        self.assertEqual(self.bundle.scoring, json.loads(json.dumps(scoring_spec())))
        self.assertEqual(self.bundle.survival_fields, SURVIVAL_FIELDS)

    def test_parity_fixture_is_current(self):
        committed = json.loads((BUNDLE_DIR / PARITY_FILE).read_text())
        self.assertEqual(
            committed,
            json.loads(json.dumps(parity_fixture(self.bundle))),
            "Run terra-trends-bundle-survival to refresh the fixture.",
        )

    def test_closure_ratios_are_plausible(self):
        ratio = self.bundle.survival[:, :, SURVIVAL_FIELDS.index("closure_ratio")]
        present = ratio[np.isfinite(ratio)]
        self.assertGreater(len(present) / ratio.size, 0.75)
        self.assertGreater(float(np.median(present)), 0.7)
        self.assertLess(float(np.median(present)), 1.2)
        government = self.bundle.sectors.index("Government and government enterprises")
        self.assertTrue(np.isnan(ratio[:, government]).all())


if __name__ == "__main__":
    unittest.main()
