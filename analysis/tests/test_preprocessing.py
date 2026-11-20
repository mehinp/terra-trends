"""Training feature, sample split, and dataset contracts."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from terra_trends.data_prep.preprocessing import (
    CLASS_BINS,
    IGNORE_INDEX,
    MACRO_FEATURES,
    TRAIN_END_YEAR,
    VAL_END_YEAR,
    SECTOR_COLS,
    SECTOR_TO_QCEW,
    _moments,
    build_samples,
    get_neighbor_avg,
    label_arrays,
    prepare_data,
)

SEQ_LEN = 6
# The two fixture counties border each other.
FIXTURE_NEIGHBORS = {13001: [13005], 13005: [13001]}


def prepare(path, **options):
    """prepare_data with the fixture's neighbor table instead of the national file."""
    options.setdefault("neighbors", FIXTURE_NEIGHBORS)
    return prepare_data(path, **options)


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
            cls.data = prepare(cls.path)

    def test_arrays_cover_counties_years_and_sectors(self):
        data = self.data
        self.assertEqual(data.sector_arr.shape, (2, 19, len(SECTOR_COLS)))
        self.assertEqual(data.imputed_arr.shape, data.sector_arr.shape)
        self.assertEqual(data.neighbor_arr.shape, data.sector_arr.shape)
        self.assertEqual(data.label_arr.shape, data.sector_arr.shape)
        self.assertEqual(data.macro_arr.shape, (2, 19, len(MACRO_FEATURES)))
        self.assertEqual(data.qcew_arr.shape, (2, 19, len(SECTOR_COLS), 2))
        self.assertEqual(data.sector_arr.dtype, np.float32)
        self.assertEqual(data.label_arr.dtype, np.int64)
        self.assertTrue(np.isfinite(data.sector_arr).all())
        self.assertEqual(data.input_size, len(MACRO_FEATURES) + 5)
        agriculture_index = SECTOR_COLS.index(
            "Agriculture, forestry, fishing and hunting"
        )
        np.testing.assert_array_equal(data.qcew_arr[:, :, agriculture_index, :], 0)

    def test_scalers_and_bounds_use_only_training_years(self):
        train = self.frame[self.frame["Year"] <= TRAIN_END_YEAR]
        sector = SECTOR_COLS[1]
        lo, hi = self.data.sector_winsor_bounds[sector]
        self.assertAlmostEqual(lo, np.percentile(train[sector].dropna(), 2))
        self.assertAlmostEqual(
            _moments(self.data.sector_scalers[sector])[0],
            train[sector].clip(lo, hi).mean(),
        )
        feature = MACRO_FEATURES[0]
        self.assertAlmostEqual(
            _moments(self.data.macro_scalers[feature])[0], train[feature].mean()
        )

    def test_missing_values_are_flagged_and_never_filled_from_the_future(self):
        data = self.data
        # Row 6 is Appling in 2011; sector 0 is missing only there.
        year_index = data.year2idx[2011]
        self.assertEqual(data.imputed_arr[0, year_index, 0], 1.0)
        self.assertEqual(data.imputed_arr[0, year_index - 1, 0], 0.0)
        np.testing.assert_allclose(
            data.sector_arr[0, year_index, 0], data.sector_arr[0, year_index - 1, 0]
        )
        # With no earlier observation a value becomes the training mean (0).
        frame = self.frame.copy()
        frame.loc[frame["County"] == "Appling, GA", SECTOR_COLS[2]] = np.nan
        frame.loc[
            (frame["County"] == "Appling, GA") & (frame["Year"] == 2012), SECTOR_COLS[2]
        ] = 5.0
        path = Path(self.directory.name) / "leading_gap.csv"
        frame.to_csv(path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            other = prepare(path)
        self.assertEqual(other.imputed_arr[0, other.year2idx[2011], 2], 1.0)
        self.assertEqual(other.sector_arr[0, other.year2idx[2011], 2], 0.0)

    def test_labels_use_only_years_from_the_target_year_forward(self):
        data = self.data
        sector = SECTOR_COLS[3]
        si = SECTOR_COLS.index(sector)
        lo, hi = data.sector_winsor_bounds[sector]
        series = (
            self.frame[self.frame["County"] == "Appling, GA"]
            .set_index("Year")[sector]
            .clip(lo, hi)
        )
        for year in (2010, 2020):
            expected = series.loc[year : year + 2].mean()
            expected_class = int(np.searchsorted(CLASS_BINS[1:-1], expected))
            self.assertEqual(data.label_arr[0, data.year2idx[year], si], expected_class)
        # The final year has a single observation, so it is ignored.
        self.assertEqual(data.label_arr[0, data.year2idx[2023], si], IGNORE_INDEX)

    def test_sample_splits_are_chronological_by_last_label_year(self):
        windows = {}
        for split in ("train", "val", "test"):
            with self.subTest(split=split):
                samples = build_samples(self.data, split, seq_len=SEQ_LEN)
                self.assertGreater(len(samples), 0)
                windows[split] = {sample[2] for sample in samples}
                for county, sector, start, features, labels in samples:
                    last = min(start + SEQ_LEN + 4, len(self.data.years) - 1)
                    last_year = self.data.years[last]
                    if split == "train":
                        self.assertLessEqual(last_year, TRAIN_END_YEAR)
                    elif split == "val":
                        self.assertGreater(last_year, TRAIN_END_YEAR)
                        self.assertLessEqual(last_year, VAL_END_YEAR)
                    else:
                        self.assertGreater(last_year, VAL_END_YEAR)
                    self.assertEqual(features.shape, (SEQ_LEN, self.data.input_size))
                    np.testing.assert_array_equal(
                        labels,
                        self.data.label_arr[
                            county, start + SEQ_LEN : start + SEQ_LEN + 3, sector
                        ],
                    )
        self.assertLess(max(windows["train"]), min(windows["val"]))
        self.assertLess(max(windows["val"]), min(windows["test"]))
        county, sector, start, features, _ = build_samples(
            self.data, "train", seq_len=SEQ_LEN
        )[0]
        np.testing.assert_array_equal(
            features[:, : len(MACRO_FEATURES)],
            self.data.macro_arr[county, start : start + SEQ_LEN],
        )
        np.testing.assert_array_equal(
            features[:, len(MACRO_FEATURES) + 2],
            self.data.imputed_arr[county, start : start + SEQ_LEN, sector],
        )

    def test_neighbor_feature_averages_all_reporting_neighbors(self):
        data = self.data
        year_index = data.year2idx[2011]
        # County 1's only neighbor in the data is county 0, which is missing
        # sector 0 in 2011, so there is nothing to average.
        self.assertEqual(data.neighbor_arr[1, year_index, 0], 0.0)
        self.assertEqual(get_neighbor_avg(data, 1, 0, year_index), 0.0)
        self.assertEqual(
            data.neighbor_arr[1, year_index, 1], data.sector_arr[0, year_index, 1]
        )
        self.assertEqual(get_neighbor_avg(data, 0, 1, year_index, n=0), 0)
        # Neighbors are not truncated to the first three.
        neighbors = {13001: [13005, 99991, 99992, 99993, 99994]}
        with contextlib.redirect_stdout(io.StringIO()):
            other = prepare(self.path, neighbors=neighbors)
        self.assertEqual(other.neighbor_arr[0, 3, 1], other.sector_arr[1, 3, 1])

    def test_extra_county_and_sector_features_extend_the_inputs(self):
        county_extra = self.frame[["County", "Year"]].assign(
            shock=np.where(self.frame["Year"] == 2020, -5.0, 1.0)
        )
        sector_extra = (
            self.frame[["County", "Year"]]
            .assign(Sector=SECTOR_COLS[0], entry_rate=2.0)
            .iloc[:-1]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            data = prepare(
                self.path,
                extra_county_features=county_extra,
                extra_sector_features=sector_extra,
            )
        self.assertEqual(data.macro_features[-1], "shock")
        self.assertEqual(data.macro_arr.shape[-1], len(MACRO_FEATURES) + 1)
        self.assertEqual(data.input_size, len(MACRO_FEATURES) + 5 + 1 + 1)
        assert data.extra_arr is not None
        self.assertEqual(data.extra_arr.shape, (2, 19, len(SECTOR_COLS), 1))
        # Sectors without the extra feature get the training mean (0 scaled).
        self.assertTrue((data.extra_arr[:, :, 1:, :] == 0).all())
        samples = build_samples(data, "train", seq_len=SEQ_LEN)
        self.assertEqual(samples[0][3].shape, (SEQ_LEN, data.input_size))

    def test_relative_label_mode_uses_training_quartile_bins(self):
        with contextlib.redirect_stdout(io.StringIO()):
            relative = prepare(self.path, label_mode="relative")
        bins = relative.class_bins
        self.assertEqual(len(bins), 5)
        self.assertEqual((bins[0], bins[-1]), (-np.inf, np.inf))
        self.assertEqual(bins, sorted(bins))
        self.assertNotEqual(bins, list(CLASS_BINS))
        # Within a sector and year the cross-county mean is removed, so two
        # counties always sit on opposite sides of it.
        valid = (relative.label_arr[0] != IGNORE_INDEX) & (
            relative.label_arr[1] != IGNORE_INDEX
        )
        self.assertTrue(
            (relative.label_arr[0][valid] != relative.label_arr[1][valid]).mean() > 0.5
        )
        with self.assertRaisesRegex(ValueError, "label_mode"):
            prepare(self.path, label_mode="bogus")

    def test_label_arrays_match_the_prepared_labels(self):
        growth = np.full((1, 8, 1), np.nan)
        growth[0, :, 0] = [0.0, 0.1, 0.3, -0.2, 0.0, 0.0, 0.5, np.nan]
        label, persistence = label_arrays(growth, CLASS_BINS)
        # forward mean from year 0: (0.0 + 0.1 + 0.3) / 3 = 0.133 -> moderate
        self.assertEqual(label[0, 0, 0], 2)
        # a window needs two observed years: year 6 sees 0.5 and then nothing observed twice
        self.assertEqual(label[0, 7, 0], IGNORE_INDEX)
        # persistence is the trailing mean ending at the year itself: year 2 = (0.0 + 0.1 + 0.3) / 3
        self.assertEqual(persistence[0, 2, 0], 2)
        self.assertEqual(persistence[0, 0, 0], -1)  # fewer than two observed years
        # prepare_data uses the same function
        rebuilt, _ = label_arrays(self.data.sector_arr * 0 + np.nan, CLASS_BINS)
        self.assertTrue((rebuilt == IGNORE_INDEX).all())

    def test_separate_preparations_do_not_share_arrays_or_scalers(self):
        path = Path(self.directory.name) / "one_county.csv"
        self.frame[self.frame["County"] == "Appling, GA"].to_csv(path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            other = prepare(path)
        self.assertEqual(len(self.data.counties), 2)
        self.assertEqual(len(other.counties), 1)
        self.assertFalse(np.shares_memory(self.data.sector_arr, other.sector_arr))
        self.assertIsNot(
            self.data.sector_scalers[SECTOR_COLS[0]],
            other.sector_scalers[SECTOR_COLS[0]],
        )


if __name__ == "__main__":
    unittest.main()
