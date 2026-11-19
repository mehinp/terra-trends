"""Locate runtime CSVs in an installed package or the editable checkout."""

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_ANALYSIS_DIR = _PACKAGE_DIR.parent
# Checkout root for data that is not shipped in the package (external, bundle).
ANALYSIS_DIR = _ANALYSIS_DIR


def _data_path(filename: str, checkout_path: str) -> Path:
    packaged_path = _PACKAGE_DIR / "data" / filename
    if packaged_path.is_file():
        return packaged_path
    return _ANALYSIS_DIR / checkout_path


MERGED_DATA_PATH = _data_path("merged_data_v2.csv", "data/merged_data_v2.csv")
QCEW_DATA_PATH = _data_path("qcew_long.csv", "data/qcew_long.csv")
STATIC_FORECASTS_PATH = _data_path(
    "static_forecasts.csv", "train_inference_scripts/static_forecasts.csv"
)
# Frontend data bundle (forecasts, survival record, scoring constants). Checkout only.
BUNDLE_DIR = ANALYSIS_DIR / "data" / "bundle"
