"""Installed commands and default runtime data work outside the checkout directory."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class InstalledPackageTests(unittest.TestCase):
    def test_console_commands_offer_help_from_an_empty_directory(self):
        commands = (
            "terra-trends-train",
            "terra-trends-score",
            "terra-trends-generate-forecasts",
            "terra-trends-search",
        )
        extension = ".exe" if os.name == "nt" else ""
        with tempfile.TemporaryDirectory() as directory:
            for command in commands:
                with self.subTest(command=command):
                    executable = Path(sys.executable).parent / (command + extension)
                    result = subprocess.run(
                        [str(executable), "--help"],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--help", result.stdout)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_api_uses_default_csvs_from_an_unrelated_directory(self):
        code = """
import contextlib, io
from fastapi.testclient import TestClient
from terra_trends.api import app
from terra_trends.paths import MERGED_DATA_PATH, QCEW_DATA_PATH, STATIC_FORECASTS_PATH
for path in (MERGED_DATA_PATH, QCEW_DATA_PATH, STATIC_FORECASTS_PATH):
    assert path.is_absolute() and path.is_file(), path
with contextlib.redirect_stdout(io.StringIO()):
    response = TestClient(app).post('/analysis/predict', json={
        'sector': 'Retail trade', 'revenue': 500000, 'employee_count': 10,
        'founding_year': 2015, 'horizon': '3y',
    })
assert response.status_code == 200, response.text
rows = response.json()
assert len(rows) == 159
assert len({row['county'] for row in rows}) == 159
assert all(row['status'] == 'ok' for row in rows)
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


if __name__ == "__main__":
    unittest.main()
