"""The boosted model's inputs (including leaks), fitting, probabilities and saving."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from terra_trends.data_prep.preprocessing import (
    IGNORE_INDEX,
    LABEL_WINDOW,
    SECTOR_COLS,
    FeatureArrays,
    build_samples,
)
from terra_trends.models import boosted
from terra_trends.models.boosted import (
    HISTORY_COLUMNS,
    N_CLASSES,
    SEQ_LEN,
    BoostedModel,
    fit,
    input_columns,
    make_context,
    training_context,
    window_inputs,
)
from test_preprocessing import prepare, training_fixture


def arrays_from(data):
    return FeatureArrays(
        sector_arr=data.sector_arr.copy(),
        imputed_arr=data.imputed_arr.copy(),
        neighbor_arr=data.neighbor_arr.copy(),
        macro_arr=data.macro_arr.copy(),
        qcew_arr=data.qcew_arr.copy(),
        winsorized=np.empty(0),
        extra_arr=data.extra_arr,
    )


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        path = Path(directory.name) / "training.csv"
        training_fixture().to_csv(path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.data = prepare(path)
        cls.context = training_context(cls.data)
        cls.n_features = cls.data.input_size

    def rows(self, context, county, sector, last):
        return window_inputs(
            context,
            np.array([county]),
            np.array([sector]),
            np.array([last - SEQ_LEN + 1]),
        )

    def test_row_layout_matches_the_column_names(self):
        rows = self.rows(self.context, 0, 3, 10)
        self.assertEqual(rows.shape, (1, len(input_columns(self.n_features))))
        self.assertEqual(rows[0, 0], 3)  # the sector id comes first
        window = rows[0, 1 : 1 + SEQ_LEN * self.n_features].reshape(SEQ_LEN, -1)
        np.testing.assert_array_equal(
            window, self.context.features[0, 5:11, 3, :].astype(float)
        )

    def test_rows_match_the_training_samples(self):
        samples = build_samples(self.data, "train", seq_len=SEQ_LEN)
        county = np.array([s[0] for s in samples])
        sector = np.array([s[1] for s in samples])
        start = np.array([s[2] for s in samples])
        rows = window_inputs(self.context, county, sector, start)
        flat = np.stack([s[3].ravel() for s in samples])
        np.testing.assert_array_equal(rows[:, 1 : 1 + flat.shape[1]], flat)

    def test_history_counts_only_labels_whose_window_is_complete(self):
        data = self.data
        labels = np.full_like(data.label_arr, IGNORE_INDEX)
        labels[0, :, 3] = [0, 0, 1, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0, 3, 3, 3, 2]
        arrays = arrays_from(data)
        context = make_context(arrays, labels)
        last = 10
        row = self.rows(context, 0, 3, last)[0]
        history = row[-HISTORY_COLUMNS:]
        known_through = last - (LABEL_WINDOW - 1)  # labels of years <= 8 only
        expected = np.bincount(labels[0, : known_through + 1, 3], minlength=N_CLASSES)
        np.testing.assert_allclose(history[:N_CLASSES], expected / expected.sum())
        self.assertEqual(history[N_CLASSES], known_through + 1)
        # a cell with no labels reports zero counts and zero frequencies
        empty = self.rows(context, 1, 0, last)[0][-HISTORY_COLUMNS:]
        np.testing.assert_array_equal(empty[: N_CLASSES + 1], 0)

    def test_nothing_after_the_last_input_year_reaches_the_row(self):
        data = self.data
        last = 10
        arrays = arrays_from(data)
        later = arrays_from(data)
        later.sector_arr[:, last + 1 :] += 50.0
        later.neighbor_arr[:, last + 1 :] += 50.0
        later.macro_arr[:, last + 1 :] += 50.0
        later.qcew_arr[:, last + 1 :] += 50.0
        labels = data.label_arr.copy()
        changed = labels.copy()
        changed[:, last - (LABEL_WINDOW - 1) + 1 :] = (
            changed[:, last - (LABEL_WINDOW - 1) + 1 :] + 1
        ) % N_CLASSES
        base = make_context(arrays, labels)
        other = make_context(later, changed)
        county = np.repeat(np.arange(2), len(SECTOR_COLS))
        sector = np.tile(np.arange(len(SECTOR_COLS)), 2)
        start = np.full(len(county), last - SEQ_LEN + 1)
        np.testing.assert_array_equal(
            window_inputs(base, county, sector, start),
            window_inputs(other, county, sector, start),
        )

    def test_the_guard_notices_a_label_inside_the_known_range(self):
        data = self.data
        last = 10
        labels = data.label_arr.copy()
        changed = labels.copy()
        changed[:, last - (LABEL_WINDOW - 1)] = (changed[:, last - 2] + 1) % N_CLASSES
        county, sector = np.array([0]), np.array([4])
        start = np.array([last - SEQ_LEN + 1])
        a = window_inputs(
            make_context(arrays_from(data), labels), county, sector, start
        )
        b = window_inputs(
            make_context(arrays_from(data), changed), county, sector, start
        )
        self.assertFalse(np.array_equal(a, b))


class FitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.rows = rng.normal(size=(600, 8))
        self.rows[:, 0] = rng.integers(0, 5, 600)  # the sector column
        signal = self.rows[:, 1] + 0.3 * rng.normal(size=600)
        self.labels = np.stack(
            [np.digitize(signal, [-0.8, 0.0, 0.8]) for _ in range(3)], axis=1
        )

    def test_probabilities_have_the_right_shape_and_sum_to_one(self):
        model = fit(self.rows, self.labels, min_samples_leaf=10, max_iter=20)
        probs = model.predict_proba(self.rows)
        self.assertEqual(probs.shape, (600, 3, N_CLASSES))
        np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=1e-5)
        self.assertGreater((probs.argmax(axis=2) == self.labels).mean(), 0.5)

    def test_training_is_deterministic(self):
        a = fit(self.rows, self.labels, min_samples_leaf=10, max_iter=20)
        b = fit(self.rows, self.labels, min_samples_leaf=10, max_iter=20)
        np.testing.assert_array_equal(
            a.predict_proba(self.rows), b.predict_proba(self.rows)
        )

    def test_a_class_never_seen_in_a_step_gets_zero_probability(self):
        labels = np.where(self.labels == 0, 1, self.labels)  # class 0 never occurs
        model = fit(self.rows, labels, min_samples_leaf=10, max_iter=20)
        probs = model.predict_proba(self.rows)
        np.testing.assert_array_equal(probs[:, :, 0], 0.0)
        np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=1e-5)

    def test_ignored_labels_are_skipped_and_one_class_steps_fall_back_to_the_prior(
        self,
    ):
        labels = self.labels.copy()
        labels[:300, 0] = IGNORE_INDEX  # half the rows unlabeled for step 1
        labels[:, 2] = 2  # step 3 has a single class
        model = fit(self.rows, labels, min_samples_leaf=10, max_iter=20)
        probs = model.predict_proba(self.rows)
        np.testing.assert_allclose(probs[:, 2, 2], 1.0)
        np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=1e-5)

    def test_a_step_with_no_labels_still_predicts(self):
        labels = self.labels.copy()
        labels[:, 1] = IGNORE_INDEX
        probs = fit(self.rows, labels, min_samples_leaf=10, max_iter=20).predict_proba(
            self.rows
        )
        np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=1e-5)

    def test_the_package_round_trips_and_rejects_foreign_files(self):
        model = fit(self.rows, self.labels, min_samples_leaf=10, max_iter=20)
        with tempfile.TemporaryDirectory() as directory:
            path = boosted.save_package(
                Path(directory) / "nested" / "model.pkl",
                {"model": model, "model_version": boosted.MODEL_VERSION},
            )
            loaded = boosted.load_package(path)
            self.assertIsInstance(loaded["model"], BoostedModel)
            np.testing.assert_array_equal(
                loaded["model"].predict_proba(self.rows), model.predict_proba(self.rows)
            )
            foreign = boosted.save_package(
                Path(directory) / "other.pkl", {"model_version": "x"}
            )
            with self.assertRaisesRegex(ValueError, "not written by"):
                boosted.load_package(foreign)


if __name__ == "__main__":
    unittest.main()
