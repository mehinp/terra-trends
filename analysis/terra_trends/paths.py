"""Where the nationwide data, model and bundle live.

Everything covers all U.S. counties (BEA areas). The pipeline is:

  scripts/download_national_data.py   raw BEA, QCEW and Census files   -> NATIONAL_DIR
  terra-trends-build-data             county-year table and neighbors  -> NATIONAL_DATA_PATH, NEIGHBORS_PATH
  terra-trends-train                  boosted model                    -> MODEL_FILENAME
  terra-trends-build-bundle           forecasts and survival signals   -> BUNDLE_DIR

The raw and intermediate files are git-ignored. The bundle is committed, shipped in
the installed package, and is what both the website and the Python API score from.
"""

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
# Checkout root (analysis/) for data that is not shipped in the package.
ANALYSIS_DIR = _PACKAGE_DIR.parent

NATIONAL_DIR = ANALYSIS_DIR / "data" / "external" / "national"
NATIONAL_DATA_PATH = NATIONAL_DIR / "merged_national.csv"
NEIGHBORS_PATH = NATIONAL_DIR / "neighbors.json"

# Checkpoint written by training and read by the bundle builder (relative to the
# working directory, like the evaluation files written next to it).
MODEL_FILENAME = "boosted_model.pkl"


# Where terra-trends-build-bundle writes (the checkout, served to the website).
BUNDLE_DIR = ANALYSIS_DIR / "data" / "bundle"


def _runtime_bundle_dir() -> Path:
    packaged = _PACKAGE_DIR / "data" / "bundle"
    if (packaged / "counties.json").is_file():
        return packaged
    return BUNDLE_DIR


# Where the API reads the bundle: the installed copy, else the checkout.
RUNTIME_BUNDLE_DIR = _runtime_bundle_dir()
