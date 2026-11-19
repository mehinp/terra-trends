"""Checkpoint inference must build exactly the features used in training."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from terra_trends.pipeline import forecasting
from terra_trends.data_prep.preprocessing import SECTOR_COLS, build_samples
from test_preprocessing import SEQ_LEN, prepare, training_fixture


class ForecastParityTests(unittest.TestCase):
    def test_bundle_features_match_training_features(self):
        frame = training_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.csv"
            frame.to_csv(path, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                data = prepare(path)
        package = {
            "config": {"seq_len": SEQ_LEN},
            "county2idx": data.county2idx,
            "sector2idx": {s: i for i, s in enumerate(SECTOR_COLS)},
            "year2idx": data.year2idx,
            "county2fips": data.county2fips,
            "neighbors": data.neighbors,
            "sector_scalers": data.sector_scalers,
            "macro_scalers": data.macro_scalers,
            "sector_winsor_bounds": data.sector_winsor_bounds,
            "qcew_scalers": data.qcew_scalers,
        }
        last_start = len(data.years) - SEQ_LEN
        self.assertEqual(data.years[-1], 2023)
        # Training sample for the final possible window of one county/sector.
        county, sector = 1, 2
        sample = next(
            s
            for s in build_samples(data, "test", seq_len=SEQ_LEN)
            if s[0] == county and s[1] == sector and s[2] == last_start - 3
        )
        full = forecasting._features_for(frame, package)[0]
        np.testing.assert_array_equal(
            full[county, last_start - 3 : last_start - 3 + SEQ_LEN, sector], sample[3]
        )


if __name__ == "__main__":
    unittest.main()
