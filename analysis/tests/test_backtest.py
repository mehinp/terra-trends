"""Labels, folds, baselines and the leak guarantees of the backtest."""

import unittest

import numpy as np

from terra_trends.evaluation import backtest
from terra_trends.evaluation.backtest import INVALID, Fold

YEARS = list(range(2002, 2016))  # 14 years


def panel(seed=0, counties=12, sectors=4):
    rng = np.random.default_rng(seed)
    return rng.normal(0.05, 0.3, (counties, len(YEARS), sectors))


class BucketTests(unittest.TestCase):
    def test_cutoffs_match_the_current_model(self):
        values = np.array([-1.0, -0.05, -0.0499, 0.05, 0.0501, 0.20, 0.2001, 5.0])
        # a value exactly on a cutoff falls in the lower bucket, as in preprocessing
        self.assertEqual(backtest.bucket(values).tolist(), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_nan_is_invalid(self):
        self.assertEqual(backtest.bucket(np.array([np.nan]))[0], INVALID)


class FoldTests(unittest.TestCase):
    def test_known_through_follows_the_lag(self):
        self.assertEqual(Fold(2010).known_through, 2008)
        self.assertEqual(Fold(2010, lag=0).known_through, 2010)

    def test_make_folds_leaves_room_to_score(self):
        folds = backtest.make_folds(YEARS, first_origin=2008)
        self.assertEqual([f.origin for f in folds], list(range(2008, 2015)))

    def test_visible_hides_unpublished_years(self):
        x = panel()
        seen = backtest.visible(x, YEARS, Fold(2010))  # known through 2008
        cut = YEARS.index(2008)
        np.testing.assert_array_equal(seen[:, : cut + 1], x[:, : cut + 1])
        self.assertTrue(np.isnan(seen[:, cut + 1 :]).all())
        self.assertFalse(np.isnan(x).any())  # input is not modified


class LabelTests(unittest.TestCase):
    def test_truth_is_the_window_average(self):
        x = panel()
        got = backtest.rolling_label_values(x, YEARS, 2008, 2)  # window 2008-2010
        want = x[:, [YEARS.index(y) for y in (2008, 2009, 2010)], :].mean(axis=1)
        np.testing.assert_allclose(got, want)

    def test_needs_two_published_years(self):
        x = panel()
        i = YEARS.index(2010)
        x[0, i, 0] = np.nan  # one missing: still labelled
        x[1, i, 0] = np.nan
        x[1, i - 1, 0] = np.nan  # two missing: no label
        got = backtest.rolling_label_values(x, YEARS, 2008, 2)
        self.assertTrue(np.isfinite(got[0, 0]))
        self.assertTrue(np.isnan(got[1, 0]))

    def test_unknown_years_are_excluded(self):
        x = panel()
        got = backtest.rolling_label_values(x, YEARS, 2008, 2, known_through=2009)
        want = x[:, [YEARS.index(2008), YEARS.index(2009)], :].mean(axis=1)
        np.testing.assert_allclose(got, want)

    def test_window_past_the_data_uses_what_exists(self):
        x = panel()
        got = backtest.rolling_label_values(x, YEARS, 2014, 2)  # window 2014-2016
        want = x[:, -2:, :].mean(axis=1)  # only 2014, 2015 exist
        np.testing.assert_allclose(got, want)


class LeakTests(unittest.TestCase):
    """Changing anything after the last published year must not change what a forecaster can use."""

    def test_training_labels_ignore_later_years(self):
        fold = Fold(2012)  # known through 2010
        x = panel()
        later = x.copy()
        later[:, YEARS.index(2011) :, :] += 100.0
        for h in backtest.HORIZONS:
            a = backtest.training_labels(x, YEARS, fold, h)
            b = backtest.training_labels(later, YEARS, fold, h)
            self.assertEqual(a.keys(), b.keys())
            for t in a:
                np.testing.assert_array_equal(a[t], b[t])

    def test_training_origins_have_fully_published_answers(self):
        fold = Fold(2012)
        labels = backtest.training_labels(panel(), YEARS, fold, 3)
        self.assertEqual(max(labels), fold.known_through - 3)

    def test_baseline_predictions_ignore_later_years(self):
        x = panel()
        later = x.copy()
        later[:, YEARS.index(2011) :, :] -= 100.0
        for cell_avg in (False, True):
            predict = backtest.baseline_predictor(cell_avg)
            fold = Fold(2012)
            for h in backtest.HORIZONS:
                a, _ = predict(backtest.visible(x, YEARS, fold), YEARS, fold, h)
                b, _ = predict(backtest.visible(later, YEARS, fold), YEARS, fold, h)
                np.testing.assert_array_equal(a, b)

    def test_lag_zero_baseline_sees_the_known_part_of_the_window(self):
        x = panel()
        fold = Fold(
            2010, lag=0
        )  # known through 2010; horizon 1 window = 2009, 2010, 2011
        pred, _ = backtest.baseline_predictor(False)(
            backtest.visible(x, YEARS, fold), YEARS, fold, 1
        )
        seen = backtest.visible(x, YEARS, fold)
        fill = np.nanmean(seen, axis=(0, 1))
        parts = [
            x[:, YEARS.index(2009)],
            x[:, YEARS.index(2010)],
            fill[None].repeat(12, 0),
        ]
        np.testing.assert_array_equal(pred, backtest.bucket(np.mean(parts, axis=0)))


class ScoreTests(unittest.TestCase):
    def test_accuracy_ignores_invalid_truth(self):
        pred = np.array([0, 1, 2, 3])
        truth = np.array([0, 1, INVALID, 0])
        out = backtest.score(pred, truth)
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["accuracy"], 2 / 3)

    def test_selective_accuracy_ranks_by_confidence(self):
        pred = np.zeros(10, int)
        truth = np.array([0] * 4 + [1] * 6)  # first four correct
        conf = np.linspace(1.0, 0.1, 10)  # the correct ones are the most confident
        out = backtest.score(pred, truth, conf, shares=(0.4, 1.0))
        self.assertEqual(out["top40"], 1.0)
        self.assertEqual(out["top100"], 0.4)
        self.assertAlmostEqual(out["cov_at_80"], 0.5)  # 4 of 5 right at the 50% mark

    def test_run_backtest_rows_and_summary(self):
        x = panel()
        folds = backtest.make_folds(YEARS, 2009, 2013)
        rows = backtest.run_backtest(
            x,
            YEARS,
            folds,
            backtest.baseline_predictor(True),
            {"first": np.arange(12) < 6},
        )
        self.assertEqual({r["group"] for r in rows}, {"all", "first"})
        self.assertEqual({r["origin"] for r in rows}, {f.origin for f in folds})
        summary = backtest.summarise(rows)
        self.assertEqual(len(summary), 2 * len(backtest.HORIZONS))
        for mean, std in summary.values():
            self.assertTrue(0 <= mean <= 1 and std >= 0)

    def test_horizons_past_the_data_are_skipped(self):
        x = panel()
        rows = backtest.run_backtest(
            x, YEARS, [Fold(2014)], backtest.baseline_predictor(False)
        )
        self.assertEqual([r["horizon"] for r in rows], [1])


if __name__ == "__main__":
    unittest.main()
