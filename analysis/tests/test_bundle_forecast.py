"""The bundle builder turns the model's probabilities into the forecast array the website reads."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from terra_trends.data_prep.preprocessing import SECTOR_COLS
from terra_trends.pipeline import national_bundle, training
from terra_trends.pipeline.forecasting import HORIZON_YEARS
from test_preprocessing import FIXTURE_NEIGHBORS, training_fixture

SMALL = {"min_samples_leaf": 5, "max_iter": 10}
FIELDS = national_bundle.FORECAST_FIELDS


class BundleForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.frame = training_fixture().assign(TOT_POP=250_000)
        path = Path(directory.name) / "training.csv"
        cls.frame.to_csv(path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.model_path = training.train(
                path, directory.name, neighbors=FIXTURE_NEIGHBORS, boosting=SMALL
            )
        cls.areas = pd.DataFrame({"County": ["Appling, GA", "Bacon, GA"]})

    def forecast(self, frame=None):
        frame = self.frame if frame is None else frame
        return national_bundle._forecast_array(frame, self.model_path, self.areas)

    def test_shape_covers_every_area_sector_horizon_and_field(self):
        out = self.forecast()
        self.assertEqual(
            out.shape, (2, len(SECTOR_COLS), len(HORIZON_YEARS), len(FIELDS))
        )
        self.assertEqual(out.dtype, np.float32)

    def test_class_probabilities_are_valid_and_scores_are_consistent(self):
        out = self.forecast()
        probs = out[
            ...,
            [
                FIELDS.index(f"p_{c}")
                for c in ("shrinking", "flat", "moderate", "strong")
            ],
        ]
        usable = np.isfinite(probs).all(axis=-1)
        self.assertTrue(usable.any())
        np.testing.assert_allclose(probs[usable].sum(axis=-1), 1.0, atol=1e-5)
        self.assertTrue((probs[usable] >= 0).all())
        # revenue score = p_moderate + p_strong + 0.2 * p_flat
        score = out[..., FIELDS.index("revenue_score")]
        expected = probs[..., 2] + probs[..., 3] + 0.2 * probs[..., 1]
        np.testing.assert_allclose(score[usable], expected[usable], atol=1e-5)

    def test_every_series_with_enough_history_has_a_forecast(self):
        out = self.forecast()
        self.assertTrue(np.isfinite(out[..., 0]).all())

    def test_a_series_with_too_little_recent_history_is_blank(self):
        frame = self.frame.copy()
        sector = SECTOR_COLS[2]
        recent = frame["Year"] > frame["Year"].max() - 6
        frame.loc[recent & (frame["County"] == "Bacon, GA"), sector] = np.nan
        out = self.forecast(frame)
        self.assertTrue(np.isnan(out[1, 2]).all())
        self.assertTrue(np.isfinite(out[0, 2]).all())

    def test_small_counties_are_pulled_toward_uniform(self):
        big = self.forecast()
        small = self.forecast(self.frame.assign(TOT_POP=4_000))
        columns = [
            FIELDS.index(f"p_{c}") for c in ("shrinking", "flat", "moderate", "strong")
        ]
        spread_big = big[..., columns].std(axis=-1)
        spread_small = small[..., columns].std(axis=-1)
        self.assertLess(np.nanmean(spread_small), np.nanmean(spread_big))

    def test_a_file_that_is_not_a_model_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            bogus = Path(directory) / "bogus.pkl"
            import joblib

            joblib.dump({"model_version": "something else"}, bogus)
            with self.assertRaisesRegex(ValueError, "not written by"):
                national_bundle._forecast_array(self.frame, bogus, self.areas)


if __name__ == "__main__":
    unittest.main()
