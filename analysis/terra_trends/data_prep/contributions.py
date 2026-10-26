"""County x sector panel of BEA GDP: levels (CAGDP9) and contributions to real GDP growth (CAGDP11).

The old model's target is the contribution of each of 20 sectors to a county's real GDP growth, in
percentage points. This module reads the two public BEA county tables for every state and aligns
them as arrays shaped [county, year, sector]; NaN marks values BEA suppressed or never published.
"""

from dataclasses import dataclass
import glob
import io
import os
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
import requests

BEA_ZIP_URL = "https://apps.bea.gov/regional/zip/{table}.zip"
BEA_TABLES = ("CAGDP9", "CAGDP11")
BEA_DIR_ENV = "TERRA_TRENDS_BEA_DIR"
DEFAULT_BEA_DIR = Path.home() / ".cache" / "terra-trends" / "bea"

ALL_INDUSTRY_LINE = 1
# BEA line code of each sector in CAGDP9 / CAGDP11.
BEA_LINES = {
    "Accommodation and food services": 79,
    "Administrative and support and waste management and remediation services": 65,
    "Agriculture, forestry, fishing and hunting": 3,
    "Arts, entertainment, and recreation": 76,
    "Construction": 11,
    "Durable goods manufacturing": 13,
    "Educational services": 69,
    "Finance and insurance": 51,
    "Government and government enterprises": 83,
    "Health care and social assistance": 70,
    "Information": 45,
    "Natural resources and mining": 87,
    "Nondurable goods manufacturing": 25,
    "Other services (except government and government enterprises)": 82,
    "Professional and business services": 59,
    "Real estate and rental and leasing": 56,
    "Retail trade": 35,
    "Transportation and warehousing": 36,
    "Utilities": 10,
    "Wholesale trade": 34,
}
SECTORS = list(BEA_LINES)

_STATE_FILE = re.compile(r"_[A-Z]{2}_\d{4}_\d{4}\.csv$")


@dataclass
class ContributionPanel:
    """Aligned BEA arrays. `contrib` and `level` are [county, year, sector]."""

    fips: list[str]
    years: list[int]
    sectors: list[str]
    contrib: np.ndarray  # sector contribution to county real GDP growth (pp)
    level: np.ndarray  # sector real GDP level (CAGDP9)
    total_level: np.ndarray  # all-industry real GDP level [county, year]
    total_growth: np.ndarray  # all-industry real GDP growth, percent [county, year]


def bea_dir(path: str | Path | None = None) -> Path:
    """Where the BEA tables live: the argument, else $TERRA_TRENDS_BEA_DIR, else a user cache."""
    return Path(path or os.environ.get(BEA_DIR_ENV) or DEFAULT_BEA_DIR)


def download_bea_tables(dest: str | Path | None = None, timeout: int = 600) -> Path:
    """Download and unpack the CAGDP9 and CAGDP11 zips into `dest/<table>/`. Skips tables already present."""
    root = bea_dir(dest)
    for table in BEA_TABLES:
        folder = root / table.lower()
        if any(folder.glob(f"{table}_*.csv")):
            continue
        response = requests.get(
            BEA_ZIP_URL.format(table=table),
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        response.raise_for_status()
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for name in archive.namelist():
                if _STATE_FILE.search(name):
                    (folder / Path(name).name).write_bytes(archive.read(name))
    return root


def _year_columns(df: pd.DataFrame) -> list[int]:
    return [int(c) for c in df.columns if c not in ("fips", "line")]


def read_county_table(pattern: str, lines: list[int]) -> pd.DataFrame:
    """Read the per-state BEA CSVs matching `pattern`, keeping county rows for the given line codes.

    Returns columns `fips`, `line` and one integer column per year. State and region rows (FIPS
    ending in 000) are dropped; suppressed values such as "(D)" become NaN.
    """
    frames = []
    for path in sorted(glob.glob(pattern)):
        if not _STATE_FILE.search(path):
            continue
        df = pd.read_csv(path, encoding="latin-1", dtype=str)
        df = df[df["GeoFIPS"].notna()].copy()
        df["fips"] = df["GeoFIPS"].str.replace('"', "").str.strip()
        df = df[df["fips"].str.fullmatch(r"\d{5}") & ~df["fips"].str.endswith("000")]
        df["LineCode"] = pd.to_numeric(df["LineCode"], errors="coerce")
        df = df[df["LineCode"].isin(lines)]
        year_cols = [c for c in df.columns if re.fullmatch(r"\d{4}", c)]
        values = df[year_cols].apply(pd.to_numeric, errors="coerce")
        values.columns = [int(c) for c in year_cols]
        values.insert(0, "line", df["LineCode"].to_numpy())
        values.insert(0, "fips", df["fips"].to_numpy())
        frames.append(values)
    if not frames:
        raise FileNotFoundError(f"no BEA state files match {pattern}")
    return pd.concat(frames, ignore_index=True)


def load_contribution_panel(path: str | Path | None = None) -> ContributionPanel:
    """Load CAGDP11 (contributions) and CAGDP9 (levels) for every county into aligned arrays."""
    root = bea_dir(path)
    lines = [ALL_INDUSTRY_LINE, *BEA_LINES.values()]
    contrib_df = read_county_table(str(root / "cagdp11" / "CAGDP11_*.csv"), lines)
    level_df = read_county_table(str(root / "cagdp9" / "CAGDP9_*.csv"), lines)
    fips = sorted(contrib_df["fips"].unique())
    years = sorted({y for df in (contrib_df, level_df) for y in _year_columns(df)})
    county_index = {f: i for i, f in enumerate(fips)}
    year_index = {y: i for i, y in enumerate(years)}

    def fill(df: pd.DataFrame, line: int) -> np.ndarray:
        out = np.full((len(fips), len(years)), np.nan)
        rows = df[df["line"] == line]
        rows = rows[rows["fips"].isin(county_index)]
        ci = rows["fips"].map(county_index).to_numpy(int)
        yc = _year_columns(rows)
        yi = np.array([year_index[y] for y in yc])
        out[ci[:, None], yi[None, :]] = rows[yc].to_numpy(float)
        return out

    contrib = np.stack([fill(contrib_df, BEA_LINES[s]) for s in SECTORS], axis=-1)
    level = np.stack([fill(level_df, BEA_LINES[s]) for s in SECTORS], axis=-1)
    return ContributionPanel(
        fips=fips,
        years=years,
        sectors=list(SECTORS),
        contrib=contrib,
        level=level,
        total_level=fill(level_df, ALL_INDUSTRY_LINE),
        total_growth=fill(contrib_df, ALL_INDUSTRY_LINE),
    )
