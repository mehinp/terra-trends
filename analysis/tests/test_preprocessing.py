"""Training feature, sample split, and dataset contracts."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from terra_trends.data_prep.preprocessing import (
    MACRO_FEATURES,
    SECTOR_COLS,
    SECTOR_TO_QCEW,
    SplitYears,
    TerraDataset,
    apply_statistics,
    build_samples,
    fit_statistics,
    get_neighbor_avg,
    prepare_data,
)


def training_fixture():
    rows = []
    prefixes = sorted({prefix for prefix in SECTOR_TO_QCEW.values() if prefix})
    for county_index, (county, geoid) in enumerate(
        [("Appling, GA", 13001), ("Bacon, GA", 13005)]
    ):
        for year_index, year in enumerate(range(2005, 2024)):
            row = {"County": county, "GeoID": geoid, "Year": year}
            for sector_index, sector in enumerate(SECTOR_COLS):
                row[sector] = (-0.2, 0.0, 0.1, 0.4)[
                    (year_index // 3 + sector_index) % 4
                ] + county_index * 0.005
            for feature_index, feature in enumerate(MACRO_FEATURES):
                row[feature] = 100.0 * (feature_index + 1) + year_index + county_index
            for prefix in prefixes:
                row[f"{prefix}_employment_growth_rate"] = year_index * 0.01
                row[f"{prefix}_wage_growth_rate"] = year_index * 0.02 + county_index
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.loc[6, SECTOR_COLS[0]] = np.nan
    return frame


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.path = Path(cls.directory.name) / "training.csv"
        cls.frame = training_fixture()
        cls.frame.to_csv(cls.path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.data = prepare_data(cls.path)

    def test_arrays_cover_counties_years_and_sectors(self):
        data = self.data
        self.assertEqual(data.sector_arr.shape, (2, 19, len(SECTOR_COLS)))
        self.assertEqual(data.rolling_arr.shape, data.sector_arr.shape)
        self.assertEqual(data.label_arr.shape, data.sector_arr.shape)
        self.assertEqual(data.macro_arr.shape, (2, 19, len(MACRO_FEATURES)))
        self.assertEqual(data.qcew_arr.shape, (2, 19, len(SECTOR_COLS), 2))
        self.assertEqual(data.sector_arr.dtype, np.float32)
        self.assertEqual(data.label_arr.dtype, np.int64)
        self.assertTrue(np.isfinite(data.sector_arr).all())
        self.assertTrue(torch.isfinite(data.class_weights).all())
        self.assertAlmostEqual(data.class_weights.sum().item(), 4.0)
        self.assertEqual(data.input_size, len(MACRO_FEATURES) + 5)
        agriculture_index = SECTOR_COLS.index(
            "Agriculture, forestry, fishing and hunting"
        )
        np.testing.assert_array_equal(data.qcew_arr[:, :, agriculture_index, :], 0)

    def test_sample_splits_preserve_year_boundaries_and_feature_order(self):
        for split in ("train", "val", "test"):
            with self.subTest(split=split):
                samples = build_samples(self.data, split)
                self.assertGreater(len(samples), 0)
                for county, sector, start, features, labels in samples:
                    target_years = self.data.years[start + 10 : start + 13]
                    if split == "train":
                        self.assertLessEqual(max(target_years), 2018)
                    elif split == "val":
                        self.assertEqual(max(target_years), 2019)
                    else:
                        self.assertGreaterEqual(min(target_years), 2020)
                    self.assertEqual(features.shape, (10, self.data.input_size))
                    np.testing.assert_array_equal(
                        labels,
                        self.data.label_arr[county, start + 10 : start + 13, sector],
                    )
                county, sector, start, features, _ = samples[0]
                np.testing.assert_array_equal(
                    features[:, : len(MACRO_FEATURES)],
                    self.data.macro_arr[county, start : start + 10],
                )
                np.testing.assert_array_equal(
                    features[:, len(MACRO_FEATURES) + 1],
                    self.data.sector_arr[1 - county, start : start + 10, sector],
                )
                self.assertEqual(
                    get_neighbor_avg(self.data, county, sector, start, n=0), 0
                )

    def test_samples_straddling_a_boundary_belong_to_no_split(self):
        # Targets 2018-2020 mix train and test years, so no split may use them.
        straddling = self.data.years.index(2018) - 10
        for split in ("train", "val", "test"):
            starts = {sample[2] for sample in build_samples(self.data, split)}
            self.assertNotIn(straddling, starts, split)

    def test_split_years_are_configurable(self):
        years = SplitYears(train_start=2005, train_end=2014, val_end=2015)
        with contextlib.redirect_stdout(io.StringIO()):
            data = prepare_data(self.path, split_years=years)
        self.assertEqual(data.split_years, years)
        counts = {}
        for split in ("train", "val", "test"):
            samples = build_samples(data, split, seq_len=5, forecast_horizon=2)
            counts[split] = len(samples)
            for _, _, start, _, _ in samples:
                targets = data.years[start + 5 : start + 7]
                if split == "train":
                    self.assertTrue(2005 <= min(targets) and max(targets) <= 2014)
                elif split == "val":
                    self.assertTrue(2014 < max(targets) <= 2015)
                else:
                    self.assertGreater(min(targets), 2015)
        self.assertTrue(all(counts.values()), counts)

    def test_invalid_split_years_are_rejected(self):
        for args in ((2010, 2005, 2015), (2002, 2018, 2018)):
            with self.assertRaises(ValueError):
                SplitYears(*args)

    def test_statistics_are_learned_from_train_years_only(self):
        changed = self.frame.copy()
        future = changed["Year"] > 2018
        numeric = [c for c in changed.columns if c not in ("County", "GeoID", "Year")]
        changed.loc[future, numeric] = changed.loc[future, numeric] * 10 + 7

        with contextlib.redirect_stdout(io.StringIO()):
            before = fit_statistics(self.frame)
            after = fit_statistics(changed)
            data_before = apply_statistics(self.frame, before)
            data_after = apply_statistics(changed, after)

        self.assertEqual(before.sector_winsor_bounds, after.sector_winsor_bounds)
        self.assertEqual(before.fill_means, after.fill_means)
        for sector in SECTOR_COLS:
            np.testing.assert_array_equal(
                before.sector_scalers[sector].mean_,
                after.sector_scalers[sector].mean_,
            )
            np.testing.assert_array_equal(
                before.sector_scalers[sector].scale_,
                after.sector_scalers[sector].scale_,
            )
        for feature in MACRO_FEATURES:
            np.testing.assert_array_equal(
                before.macro_scalers[feature].mean_, after.macro_scalers[feature].mean_
            )
        for key, scaler in before.qcew_scalers.items():
            np.testing.assert_array_equal(scaler.mean_, after.qcew_scalers[key].mean_)
        np.testing.assert_array_equal(
            data_before.class_weights, data_after.class_weights
        )
        # Inputs for train years are unchanged by what happens afterwards.
        train = [i for i, y in enumerate(data_before.years) if y <= 2018]
        for name in ("sector_arr", "macro_arr", "qcew_arr", "label_arr"):
            np.testing.assert_array_equal(
                getattr(data_before, name)[:, train],
                getattr(data_after, name)[:, train],
                name,
            )

    def test_dataset_returns_training_tensor_types(self):
        samples = build_samples(self.data, "train")
        dataset = TerraDataset(samples)
        self.assertEqual(len(dataset), len(samples))
        county, sector, year, features, labels = dataset[0]
        for index in (county, sector, year, labels):
            self.assertEqual(index.dtype, torch.long)
        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(features.shape, (10, self.data.input_size))

    def test_separate_preparations_do_not_share_arrays_or_scalers(self):
        path = Path(self.directory.name) / "one_county.csv"
        self.frame[self.frame["County"] == "Appling, GA"].to_csv(path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            other = prepare_data(path)
        self.assertEqual(len(self.data.counties), 2)
        self.assertEqual(len(other.counties), 1)
        self.assertFalse(np.shares_memory(self.data.sector_arr, other.sector_arr))
        self.assertIsNot(
            self.data.sector_scalers[SECTOR_COLS[0]],
            other.sector_scalers[SECTOR_COLS[0]],
        )


if __name__ == "__main__":
    unittest.main()
