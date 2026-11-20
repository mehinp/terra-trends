"""Inference must build exactly the inputs used in training."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from terra_trends.data_prep.preprocessing import (
    SECTOR_COLS,
    build_feature_arrays,
    label_arrays,
)
from terra_trends.models.boosted import (
    SEQ_LEN,
    load_package,
    make_context,
    training_context,
    window_inputs,
)
from terra_trends.pipeline import forecasting, training
from test_preprocessing import FIXTURE_NEIGHBORS, prepare, training_fixture

SMALL = {"min_samples_leaf": 5, "max_iter": 10}


class ForecastParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.frame = training_fixture()
        path = Path(directory.name) / "training.csv"
        cls.frame.to_csv(path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.data = prepare(path)
            model_path = training.train(
                path, directory.name, neighbors=FIXTURE_NEIGHBORS, boosting=SMALL
            )
        cls.package = load_package(model_path)

    def inference_context(self, frame=None):
        frame = self.frame if frame is None else frame
        county2idx = self.package["county2idx"]
        counties = sorted(county2idx, key=county2idx.__getitem__)
        years = sorted(int(y) for y in frame["Year"].unique())
        arrays = build_feature_arrays(
            frame,
            counties,
            years,
            self.package["county2fips"],
            self.package["neighbors"],
            self.package["statistics"],
        )
        labels, _ = label_arrays(arrays.winsorized, self.package["class_bins"])
        return make_context(arrays, labels), labels

    def test_every_inference_row_equals_the_training_row(self):
        inference, labels = self.inference_context()
        training_ctx = training_context(self.data)
        np.testing.assert_array_equal(labels, self.data.label_arr)
        n_counties, n_years, n_sectors = self.data.sector_arr.shape
        county, sector, start = (
            a.ravel()
            for a in np.meshgrid(
                np.arange(n_counties),
                np.arange(n_sectors),
                np.arange(n_years - SEQ_LEN + 1),
                indexing="ij",
            )
        )
        np.testing.assert_array_equal(
            window_inputs(inference, county, sector, start),
            window_inputs(training_ctx, county, sector, start),
        )

    def test_forecast_probabilities_use_the_latest_window_of_every_series(self):
        probs = forecasting.forecast_probabilities(self.frame, self.package)
        n_counties, n_years, n_sectors = self.data.sector_arr.shape
        self.assertEqual(probs.shape, (n_counties * n_sectors, 3, 4))
        county = np.repeat(np.arange(n_counties), n_sectors)
        sector = np.tile(np.arange(n_sectors), n_counties)
        rows = window_inputs(
            training_context(self.data),
            county,
            sector,
            np.full(len(county), n_years - SEQ_LEN),
        )
        np.testing.assert_array_equal(probs, self.package["model"].predict_proba(rows))
        # series are county-major: county 0's sectors first
        self.assertEqual(len(SECTOR_COLS), n_sectors)

    def test_appending_a_year_to_the_table_does_not_shift_earlier_rows(self):
        """Scalers come from the model file, so a newer table leaves every earlier input unchanged."""
        full, _ = self.inference_context()
        shorter, _ = self.inference_context(self.frame[self.frame["Year"] <= 2022])
        n_counties, n_years, n_sectors = shorter.features.shape[:3]
        county, sector, start = (
            a.ravel()
            for a in np.meshgrid(
                np.arange(n_counties),
                np.arange(n_sectors),
                np.arange(n_years - SEQ_LEN + 1),
                indexing="ij",
            )
        )
        np.testing.assert_array_equal(
            window_inputs(full, county, sector, start),
            window_inputs(shorter, county, sector, start),
        )

    def test_too_little_history_is_rejected(self):
        few = self.frame[self.frame["Year"] <= 2008]
        with self.assertRaisesRegex(ValueError, "at least"):
            forecasting.forecast_probabilities(few, self.package)


if __name__ == "__main__":
    unittest.main()
