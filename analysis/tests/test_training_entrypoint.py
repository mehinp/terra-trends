"""Training imports and CLI options should have predictable side effects."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train_inference_scripts"))

import lstm_train


class TrainingEntrypointTests(unittest.TestCase):
    def test_import_does_not_read_data_seed_rng_print_or_write_artifacts(self):
        scripts = Path(lstm_train.__file__).parent
        code = f"""
import contextlib, io, pathlib, sys, warnings
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import sklearn.metrics
import sklearn.preprocessing
sys.path.insert(0, {str(scripts)!r})
filters = warnings.filters.copy()
output = io.StringIO()
with (
    patch.object(pd, 'read_csv', side_effect=AssertionError('Data read during import')),
    patch.object(torch, 'manual_seed', side_effect=AssertionError('RNG seeded during import')),
    patch.object(np.random, 'seed', side_effect=AssertionError('RNG seeded during import')),
    patch.object(torch, 'save', side_effect=AssertionError('Checkpoint written during import')),
    contextlib.redirect_stdout(output),
):
    import lstm_train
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
                [sys.executable, lstm_train.__file__, "--help"],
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
            patch.object(lstm_train, "train") as train,
            patch.object(
                sys,
                "argv",
                [
                    "lstm_train.py",
                    "--data",
                    "custom.csv",
                    "--output-dir",
                    "artifacts",
                    "--epochs",
                    "2",
                ],
            ),
        ):
            lstm_train.main()
        train.assert_called_once_with("custom.csv", "artifacts", 2)

    def test_nonpositive_epochs_are_rejected_before_preprocessing(self):
        with patch.object(lstm_train, "prepare_data") as prepare:
            with self.assertRaisesRegex(ValueError, "positive integer"):
                lstm_train.train(epochs=0)
        prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
