"""BEA county x sector panel loading and download contracts."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np

from terra_trends.data_prep import contributions
from terra_trends.data_prep.contributions import BEA_LINES, SECTORS

HEADER = (
    "GeoFIPS,GeoName,Region,TableName,LineCode,IndustryClassification,Description,Unit"
)


def table_csv(table, years, rows):
    """rows: (fips, line, values) tuples; one value per year, strings allowed for suppression."""
    lines = [HEADER + "," + ",".join(str(y) for y in years)]
    for fips, line, values in rows:
        cells = ",".join(str(v) for v in values)
        lines.append(f' "{fips}","Place",5,{table},{line},"...","x","Percent",{cells}')
    return "\n".join(lines) + "\n"


def write_tables(root: Path):
    construction = BEA_LINES["Construction"]
    retail = BEA_LINES["Retail trade"]
    (root / "cagdp11").mkdir(parents=True)
    (root / "cagdp9").mkdir(parents=True)
    (root / "cagdp11" / "CAGDP11_GA_2002_2004.csv").write_text(
        table_csv(
            "CAGDP11",
            [2002, 2003, 2004],
            [
                ("13000", 1, [1.0, 2.0, 3.0]),  # state row, must be ignored
                ("13001", 1, [1.5, 2.5, -0.5]),
                ("13001", construction, [0.2, "(D)", 0.4]),
                ("13003", construction, [0.1, 0.2, 0.3]),
                ("13003", retail, [-0.1, -0.2, -0.3]),
            ],
        )
    )
    (root / "cagdp9" / "CAGDP9_GA_2001_2004.csv").write_text(
        table_csv(
            "CAGDP9",
            [2001, 2002, 2003, 2004],
            [
                ("13001", 1, [100, 101, 102, 103]),
                ("13001", construction, [10, 11, "(D)", 13]),
            ],
        )
    )


class LoadPanelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_tables(self.root)
        self.panel = contributions.load_contribution_panel(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_aligns_counties_years_and_sectors(self):
        panel = self.panel
        self.assertEqual(panel.fips, ["13001", "13003"])
        self.assertEqual(panel.years, [2001, 2002, 2003, 2004])
        self.assertEqual(panel.sectors, SECTORS)
        self.assertEqual(panel.contrib.shape, (2, 4, 20))
        self.assertEqual(panel.level.shape, (2, 4, 20))

    def test_values_land_in_the_right_cell(self):
        panel = self.panel
        construction = SECTORS.index("Construction")
        retail = SECTORS.index("Retail trade")
        self.assertEqual(panel.contrib[0, 1, construction], 0.2)  # 13001, 2002
        self.assertEqual(panel.contrib[1, 3, retail], -0.3)  # 13003, 2004
        self.assertEqual(panel.level[0, 4 - 1, construction], 13)
        self.assertEqual(panel.total_growth[0, 3], -0.5)
        self.assertEqual(panel.total_level[0, 0], 100)

    def test_suppressed_and_unpublished_values_are_nan(self):
        panel = self.panel
        construction = SECTORS.index("Construction")
        self.assertTrue(np.isnan(panel.contrib[0, 2, construction]))  # "(D)"
        self.assertTrue(np.isnan(panel.contrib[:, 0, :]).all())  # no 2001 contributions
        self.assertTrue(np.isnan(panel.level[1]).all())  # county absent from CAGDP9

    def test_state_rows_are_dropped(self):
        self.assertNotIn("13000", self.panel.fips)
        self.assertEqual(self.panel.total_growth[0, 1], 1.5)

    def test_missing_files_raise(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                contributions.load_contribution_panel(empty)


class DownloadTests(unittest.TestCase):
    def fake_zip(self, table):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(f"{table}_GA_2002_2004.csv", "data")
            archive.writestr(f"{table}__ALL_AREAS_2001_2024.csv", "skip me")
            archive.writestr("Footnotes.txt", "skip me")
        response = MagicMock()
        response.content = buffer.getvalue()
        return response

    def test_unpacks_state_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                contributions.requests,
                "get",
                side_effect=lambda url, **kw: self.fake_zip(url.rsplit("/", 1)[1][:-4]),
            ) as get:
                contributions.download_bea_tables(tmp)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(
                [p.name for p in (Path(tmp) / "cagdp9").iterdir()],
                ["CAGDP9_GA_2002_2004.csv"],
            )

    def test_skips_tables_already_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_tables(Path(tmp))
            with patch.object(contributions.requests, "get") as get:
                contributions.download_bea_tables(tmp)
            get.assert_not_called()


class DirectoryTests(unittest.TestCase):
    def test_argument_beats_environment_beats_default(self):
        with patch.dict("os.environ", {contributions.BEA_DIR_ENV: "/from/env"}):
            self.assertEqual(contributions.bea_dir("/explicit"), Path("/explicit"))
            self.assertEqual(contributions.bea_dir(), Path("/from/env"))
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(contributions.bea_dir(), contributions.DEFAULT_BEA_DIR)


if __name__ == "__main__":
    unittest.main()
