"""Training imports and CLI options should have predictable side effects, and training should run end to end."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from terra_trends.models.boosted import BOOSTING, MODEL_VERSION, load_package
from terra_trends.pipeline import training
from test_preprocessing import FIXTURE_NEIGHBORS, training_fixture

SMALL = {"min_samples_leaf": 5, "max_iter": 10}


class TrainingEntrypointTests(unittest.TestCase):
    def test_import_does_not_read_data_seed_rng_print_or_write_artifacts(self):
        code = """
import contextlib, io, pathlib, warnings
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import sklearn.metrics
import sklearn.preprocessing
filters = warnings.filters.copy()
output = io.StringIO()
with (
    patch.object(pd, 'read_csv', side_effect=AssertionError('Data read during import')),
    patch.object(np.random, 'seed', side_effect=AssertionError('RNG seeded during import')),
    patch.object(joblib, 'dump', side_effect=AssertionError('Model written during import')),
    contextlib.redirect_stdout(output),
):
    from terra_trends.pipeline import training
assert output.getvalue() == ''
assert warnings.filters == filters
assert list(pathlib.Path.cwd().iterdir()) == []
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_help_works_without_data_in_current_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "terra_trends.pipeline.training", "--help"],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ("--data", "--output-dir", "--max-iter", "--learning-rate"):
            self.assertIn(option, result.stdout)

    def test_cli_passes_selected_options_to_training(self):
        with (
            patch.object(training, "train") as train,
            patch.object(
                sys,
                "argv",
                [
                    "training.py",
                    "--data",
                    "custom.csv",
                    "--output-dir",
                    "artifacts",
                    "--max-iter",
                    "7",
                    "--seed",
                    "3",
                ],
            ),
        ):
            training.main()
        train.assert_called_once_with(
            "custom.csv",
            "artifacts",
            seed=3,
            boosting={
                "max_iter": 7,
                "max_leaf_nodes": BOOSTING["max_leaf_nodes"],
                "min_samples_leaf": BOOSTING["min_samples_leaf"],
                "learning_rate": BOOSTING["learning_rate"],
            },
        )

    def test_invalid_options_are_rejected_before_preprocessing(self):
        for flag, value in (("--max-iter", "0"), ("--learning-rate", "0")):
            with self.subTest(flag=flag):
                with (
                    patch.object(training, "prepare_data") as prepare,
                    patch.object(sys, "argv", ["training.py", flag, value]),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as raised,
                ):
                    training.main()
                self.assertEqual(raised.exception.code, 2)
                prepare.assert_not_called()


class TrainingRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        cls.data_path = root / "training.csv"
        training_fixture().to_csv(cls.data_path, index=False)
        cls.output = root / "artifacts"
        with contextlib.redirect_stdout(io.StringIO()):
            cls.model_path = training.train(
                cls.data_path, cls.output, neighbors=FIXTURE_NEIGHBORS, boosting=SMALL
            )

    def test_writes_the_model_metrics_and_evaluation_files(self):
        self.assertEqual(self.model_path, self.output / "boosted_model.pkl")
        for name in ("boosted_model.pkl", "boosted_eval.csv", "boosted_metrics.json"):
            self.assertTrue((self.output / name).is_file(), name)

    def test_metrics_report_the_model_and_every_baseline(self):
        metrics = json.loads((self.output / "boosted_metrics.json").read_text())
        for split in ("val", "test"):
            for key in (
                "model",
                "baseline_majority",
                "baseline_persistence",
                "baseline_history",
            ):
                self.assertIn("Accuracy", metrics[split][key], (split, key))
            self.assertEqual(
                set(metrics[split]["selective"]),
                {"top10", "top20", "top30", "top40", "cov_at_80"},
            )
            self.assertEqual(len(metrics[split]["confusion_matrix"]), 4)
        self.assertEqual(metrics["train_end_year"], 2018)
        self.assertGreater(metrics["n_samples"]["train"], 0)

    def test_the_saved_package_holds_everything_inference_needs(self):
        package = load_package(self.model_path)
        self.assertEqual(package["model_version"], MODEL_VERSION)
        for key in (
            "model",
            "statistics",
            "class_bins",
            "class_growth_rates",
            "county2idx",
            "sector2idx",
            "county2fips",
            "neighbors",
            "config",
        ):
            self.assertIn(key, package)
        self.assertEqual(package["config"]["seq_len"], 6)
        self.assertEqual(package["config"]["boosting"]["max_iter"], SMALL["max_iter"])

    def test_the_same_seed_gives_the_same_metrics(self):
        with contextlib.redirect_stdout(io.StringIO()):
            again = training.train_model(
                self.data_path, neighbors=FIXTURE_NEIGHBORS, boosting=SMALL
            )
        saved = json.loads((self.output / "boosted_metrics.json").read_text())
        self.assertEqual(
            again.metrics["test"]["model"]["Accuracy"],
            saved["test"]["model"]["Accuracy"],
        )

    def test_selective_accuracy_ranks_by_confidence(self):
        probs = np.zeros((10, 1, 4))
        probs[:, 0, 0] = np.linspace(1.0, 0.4, 10)  # always predicts class 0
        probs[:, 0, 1] = 1 - probs[:, 0, 0]
        truth = np.array([[0]] * 4 + [[1]] * 6)  # the four most confident are right
        out = training.selective_accuracy(probs, truth)
        self.assertEqual(out["top40"], 1.0)
        self.assertAlmostEqual(out["cov_at_80"], 0.5)

    def test_an_empty_split_stops_training_before_anything_is_written(self):
        short = training_fixture()
        short = short[
            short["Year"] <= 2012
        ]  # too few years for validation and test windows
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.csv"
            short.to_csv(path, index=False)
            output = Path(directory) / "out"
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(ValueError, "Empty split"),
            ):
                training.train(
                    path, output, neighbors=FIXTURE_NEIGHBORS, boosting=SMALL
                )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
