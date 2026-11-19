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

    def test_api_scores_every_area_from_an_unrelated_directory(self):
        code = """
from fastapi.testclient import TestClient
from terra_trends.api import app
client = TestClient(app)
body = {'sector': 'Retail trade', 'revenue': 500000, 'employee_count': 10,
        'founding_year': 2015, 'horizon': '3y'}
response = client.post('/analysis/predict', json=body)
assert response.status_code == 200, response.text
rows = response.json()
assert len(rows) > 3000
assert len({row['fips'] for row in rows}) == len(rows)
assert len({row['state'] for row in rows}) == 51
ok = [row for row in rows if row['status'] == 'ok']
assert len(ok) > 0.95 * len(rows)
assert [row['rank'] for row in rows] == list(range(1, len(rows) + 1))
assert all(0 < row['survival_prob'] < 1 for row in ok)
assert client.post('/analysis/predict', json=body | {'sector': 'Nope'}).status_code == 422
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
