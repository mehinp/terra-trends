"""Metropolitan areas (CBSAs) and their counties, from the NBER copy of the Census delineation.

Used to compare county-level predictions with BDS outcomes that are only published per metro area.
The 2023 delineation matches the BDS 2023 release's metro codes.
"""

import os
from pathlib import Path

import pandas as pd
import requests

CROSSWALK_URL = (
    "https://data.nber.org/cbsa-csa-fips-county-crosswalk/2023/cbsa2fipsxw_2023.csv"
)
XWALK_DIR_ENV = "TERRA_TRENDS_XWALK_DIR"
DEFAULT_XWALK_DIR = Path.home() / ".cache" / "terra-trends" / "xwalk"


def crosswalk_file(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get(XWALK_DIR_ENV) or DEFAULT_XWALK_DIR)
    return root / "cbsa2fipsxw_2023.csv"


def download_crosswalk(dest: str | Path | None = None, timeout: int = 120) -> Path:
    """Download the CBSA-to-county crosswalk unless it is already cached."""
    target = crosswalk_file(dest)
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(CROSSWALK_URL, timeout=timeout)
    response.raise_for_status()
    target.write_bytes(response.content)
    return target


def single_state_metros(
    path: str | Path | None = None, state_fips: str = "13"
) -> pd.DataFrame:
    """Metropolitan areas lying entirely in one state: columns msa, title, GeoID (one row per county).

    Metros that cross a state line are excluded, because their BDS outcomes include businesses
    outside the state that county-level predictions for the state do not cover.
    """
    source = Path(path) if path and Path(path).is_file() else crosswalk_file(path)
    x = pd.read_csv(source, dtype=str)
    x = x[x["metropolitanmicropolitanstatis"].str.startswith("Metropolitan")]
    states = x.groupby("cbsacode")["fipsstatecode"].agg(set)
    inside = states[states.apply(lambda s: s == {state_fips})].index
    x = x[x["cbsacode"].isin(inside)]
    return pd.DataFrame(
        {
            "msa": x["cbsacode"].to_numpy(),
            "title": x["cbsatitle"].to_numpy(),
            "GeoID": (x["fipsstatecode"] + x["fipscountycode"]).astype(int).to_numpy(),
        }
    )
