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
            "terra-trends-build-data",
            "terra-trends-train",
            "terra-trends-build-bundle",
            "terra-trends-bundle-survival",
            "terra-trends-backtest-closure",
            "terra-trends-score",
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

    def test_api_ranks_every_county_from_an_unrelated_directory(self):
        code = """
import json
from fastapi.testclient import TestClient
from terra_trends.api import app
from terra_trends.paths import RUNTIME_BUNDLE_DIR
areas = json.loads((RUNTIME_BUNDLE_DIR / 'counties.json').read_text())['areas']
assert len(areas) > 3000, len(areas)
client = TestClient(app)
response = client.post('/analysis/predict', json={
    'sector': 'Retail trade', 'revenue': 500000, 'employee_count': 10,
    'founding_year': 2015, 'horizon': '3y',
})
assert response.status_code == 200, response.text
rows = response.json()
assert len(rows) == len(areas)
assert len({row['fips'] for row in rows}) == len(areas)
states = {row['state'] for row in rows if row['status'] == 'ok'}
assert len(states) == 51, sorted(states)  # 50 states and DC
assert [row['rank'] for row in rows] == list(range(1, len(rows) + 1))
ok = [row for row in rows if row['status'] == 'ok']
assert ok[0]['score'] == 100.0 and ok[-1]['score'] == 0.0
assert rows.index(ok[-1]) == len(ok) - 1  # unranked counties come last
everyone = client.post('/analysis/predict', json={
    'sector': 'Retail trade', 'revenue': 500000, 'employee_count': 10,
    'founding_year': 2015, 'horizon': '3y', 'min_population': 0,
}).json()
assert not any(row['status'] == 'excluded' for row in everyone)
small = [row for row in rows if row['status'] == 'excluded']
assert small and len(ok) + len(small) == sum(r['status'] == 'ok' for r in everyone)
assert max(row['population'] for row in small) < min(row['population'] for row in ok)
bad = client.post('/analysis/predict', json={
    'sector': 'Not a sector', 'revenue': 1, 'employee_count': 1,
    'founding_year': 2015, 'horizon': '3y',
})
assert bad.status_code == 422, bad.text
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
