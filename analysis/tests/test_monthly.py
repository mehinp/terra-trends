"""Pure monthly-model helpers that need no downloaded data."""

import unittest

import numpy as np
import torch

from terra_trends.pipeline import monthly
from terra_trends.models.model import TerraLSTM
from test_lstm_model import checkpoint_config, model_inputs


class MonthlyHelpersTests(unittest.TestCase):
    def test_log_change_uses_the_lagged_value_and_marks_gaps(self):
        level = np.array([[1.0, 2.0, np.nan, 8.0, 16.0]])
        out = monthly.log_change(level, 2)
        self.assertTrue(np.isnan(out[0, :2]).all())
        self.assertTrue(np.isnan(out[0, 2]))  # NaN current value
        self.assertAlmostEqual(out[0, 3], np.log(8.0 / 2.0))
        self.assertTrue(np.isnan(out[0, 4]))  # lagged value is NaN

    def test_split_origins_are_chronological_by_last_label_month(self):
        horizon = max(monthly.HORIZONS)
        parts = {s: monthly.split_origins(s, 1) for s in ("train", "val", "test")}
        self.assertLessEqual(parts["train"].max() + horizon, monthly.TRAIN_END)
        self.assertGreater(parts["val"].min() + horizon, monthly.TRAIN_END)
        self.assertLessEqual(parts["val"].max() + horizon, monthly.VAL_END)
        self.assertGreater(parts["test"].min() + horizon, monthly.VAL_END)
        self.assertLess(parts["test"].max() + horizon, monthly.N_MONTHS)
        self.assertGreaterEqual(parts["train"].min(), monthly.FIRST_ORIGIN)

    def test_encode_is_the_input_to_the_heads(self):
        config = checkpoint_config()
        model = TerraLSTM(config).eval()
        with torch.no_grad():
            hidden = model.encode(*model_inputs(config))
            logits = model(*model_inputs(config))
            expected = torch.stack([head(hidden) for head in model.heads], dim=1)
        self.assertEqual(hidden.shape, (2, config["hidden_size"]))
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
