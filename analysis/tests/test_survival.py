"""Survival probability contracts (the website's scoreEngine.ts mirrors these)."""

import math
import unittest

from terra_trends.models.survival import survival_probability
from terra_trends.pipeline.national_bundle import SIGNAL_FIELDS

NEUTRAL = {name: math.nan for name in SIGNAL_FIELDS}


class SurvivalTests(unittest.TestCase):
    def test_missing_signals_are_neutral(self):
        self.assertEqual(
            survival_probability("Retail trade", 10, 10, "3y", NEUTRAL),
            survival_probability("Retail trade", 10, 10, "3y", {}),
        )

    def test_healthier_county_signals_raise_survival(self):
        strong = NEUTRAL | {
            "emp_trend_3yr": 0.10,
            "wage_ratio": 1.3,
            "pci_ratio": 1.3,
            "saturation_ratio": 0.6,
            "emp_volatility": 0.05,
        }
        weak = NEUTRAL | {
            "emp_trend_3yr": -0.10,
            "wage_ratio": 0.7,
            "pci_ratio": 0.8,
            "saturation_ratio": 1.8,
            "emp_volatility": 0.4,
        }
        base = survival_probability("Retail trade", 3, 8, "3y", NEUTRAL)
        self.assertGreater(
            survival_probability("Retail trade", 3, 8, "3y", strong), base
        )
        self.assertLess(survival_probability("Retail trade", 3, 8, "3y", weak), base)

    def test_longer_horizons_are_less_likely_and_results_are_bounded(self):
        by_horizon = [
            survival_probability("Construction", 1, 5, h, NEUTRAL)
            for h in ("1y", "3y", "5y")
        ]
        self.assertEqual(by_horizon, sorted(by_horizon, reverse=True))
        for p in by_horizon:
            self.assertGreaterEqual(p, 0.01)
            self.assertLessEqual(p, 0.98)

    def test_unknown_sector_uses_the_national_default(self):
        self.assertAlmostEqual(
            survival_probability("Not a sector", 0, 5, "1y", NEUTRAL), 0.81
        )


if __name__ == "__main__":
    unittest.main()
