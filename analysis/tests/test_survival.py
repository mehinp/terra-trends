"""Survival initialization and path compatibility contracts."""

import unittest
from unittest.mock import patch

import pandas as pd

from terra_trends.models import survival
from terra_trends.paths import MERGED_DATA_PATH, QCEW_DATA_PATH


class SurvivalTests(unittest.TestCase):
    def test_scoring_requires_initialization(self):
        with patch.object(survival, "_default_model", None):
            with self.assertRaisesRegex(RuntimeError, "init_survival_model"):
                survival.compute_survival_probability(
                    "Retail trade", "Appling, GA", 10, 10, "3y"
                )

    def test_string_and_path_inputs_produce_identical_signals(self):
        from_paths = survival.SurvivalModel(QCEW_DATA_PATH, MERGED_DATA_PATH)
        from_strings = survival.SurvivalModel(
            str(QCEW_DATA_PATH), str(MERGED_DATA_PATH)
        )
        pd.testing.assert_frame_equal(from_paths._signals, from_strings._signals)


if __name__ == "__main__":
    unittest.main()
