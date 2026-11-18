"""Geography handling for the nationwide table (no downloaded data needed)."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from terra_trends.data_prep.national_data import component_map, neighbor_table

CENSUS = pd.DataFrame(
    {
        "fips": [51003, 51540, 51015, 51790, 51820, 51005, 13001],
        "name": [
            "Albemarle County, VA",
            "Charlottesville city, VA",
            "Augusta County, VA",
            "Staunton city, VA",
            "Waynesboro city, VA",
            "Alleghany County, VA",
            "Appling County, GA",
        ],
    }
)
GEO = pd.DataFrame(
    {
        "GeoFIPS": [51901, 51907, 51005, 13001],
        "GeoName": [
            "Albemarle + Charlottesville, VA",
            "Augusta, Staunton + Waynesboro, VA",
            "Alleghany County, VA",
            "Appling County, GA",
        ],
    }
)


class GeographyTests(unittest.TestCase):
    def test_combined_areas_resolve_to_their_member_counties(self):
        members = component_map(GEO, CENSUS)
        self.assertEqual(members[51901], [51003, 51540])
        self.assertEqual(members[51907], [51015, 51790, 51820])
        self.assertEqual(members[51005], [51005])
        self.assertEqual(members[13001], [13001])

    def test_neighbors_merge_members_and_stay_symmetric(self):
        members = component_map(GEO, CENSUS)
        adjacency = (
            '"Albemarle County, VA"\t51003\t"Augusta County, VA"\t51015\n'
            '\t\t"Charlottesville city, VA"\t51540\n'
            '"Charlottesville city, VA"\t51540\t"Albemarle County, VA"\t51003\n'
            '"Staunton city, VA"\t51790\t"Alleghany County, VA"\t51005\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adjacency.txt"
            path.write_text(adjacency, encoding="latin-1")
            neighbors = neighbor_table(members, path)
        # Albemarle and Charlottesville are one area, so it is not its own neighbor.
        self.assertNotIn(51901, neighbors[51901])
        self.assertEqual(neighbors[51901], [51907])
        self.assertIn(51901, neighbors[51907])
        self.assertIn(51005, neighbors[51907])
        self.assertIn(51907, neighbors[51005])
        self.assertEqual(neighbors[13001], [])


if __name__ == "__main__":
    unittest.main()
