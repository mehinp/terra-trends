"""Training imports and CLI options should have predictable side effects."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from terra_trends import training


class TrainingEntrypointTests(unittest.TestCase):
    def test_import_does_not_read_data_seed_rng_print_or_write_artifacts(self):
        code = """
import contextlib, io, pathlib, sys, warnings
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import sklearn.metrics
import sklearn.preprocessing
filters = warnings.filters.copy()
output = io.StringIO()
with (
    patch.object(pd, 'read_csv', side_effect=AssertionError('Data read during import')),
    patch.object(torch, 'manual_seed', side_effect=AssertionError('RNG seeded during import')),
    patch.object(np.random, 'seed', side_effect=AssertionError('RNG seeded during import')),
    patch.object(torch, 'save', side_effect=AssertionError('Checkpoint written during import')),
    contextlib.redirect_stdout(output),
):
    from terra_trends import training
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
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_help_works_without_data_in_current_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "terra_trends.training", "--help"],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ("--data", "--output-dir", "--epochs"):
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
                    "--epochs",
                    "2",
                ],
            ),
        ):
            training.main()
        train.assert_called_once_with("custom.csv", "artifacts", 2)

    def test_nonpositive_epochs_are_rejected_before_preprocessing(self):
        with patch.object(training, "prepare_data") as prepare:
            with self.assertRaisesRegex(ValueError, "positive integer"):
                training.train(epochs=0)
        prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
