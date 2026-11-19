"""Census Business Dynamics Statistics (BDS): establishment counts and closures by county and sector.

BDS is the outcome data for the survival model: for each county x sector x year it reports how many
establishments existed and how many closed. The county x sector table is published as one keyless
CSV per release; it is large (~275 MB, all US counties since 1978), so it is cached outside the repo.

BDS year t covers March of t-1 to March of t. `estabs` in year t counts establishments active in March
of t, and `estabs_exit` in year t counts establishments active in March of t-1 that had closed by
March of t. So the share of year-t establishments that close within a year is exits(t+1) / estabs(t).
Cells withheld for confidentiality are published as "D" and become NaN here.
"""

import os
from pathlib import Path
from typing import cast

import pandas as pd
import requests

BDS_RELEASE = 2023
BDS_URL = (
    "https://www2.census.gov/programs-surveys/bds/tables/time-series/"
    "{release}/bds{release}_{table}.csv"
)
COUNTY_SECTOR = "st_cty_sec"  # county x sector
COUNTY_AGE = "st_cty_eac"  # county x establishment age (all sectors combined)
METRO_SECTOR_AGE = (
    "st_met_sec_eac"  # state x metro/non-metro x sector x establishment age
)

# Establishment-age groups. BDS does not publish county x sector x age, so newcomer outcomes are
# county-wide. Age 0 cannot close in its first year; "left censored" means it already existed when
# BDS tracking began (1977), so from 2002 on it is at least 25 years old.
NEWCOMER_AGES = ["b) 1 to 5"]
MATURE_AGES = ["d) 11+", "e) Left Censored"]
BDS_DIR_ENV = "TERRA_TRENDS_BDS_DIR"
DEFAULT_BDS_DIR = Path.home() / ".cache" / "terra-trends" / "bds"

# Our sector names (QCEW / BEA groupings) -> BDS NAICS sector codes.
# "Professional and business services" follows the BEA definition (NAICS 54 + 55 + 56), which is
# what the QCEW establishment counts in qcew_long.csv match; it therefore overlaps with
# "Administrative and support ..." (NAICS 56). Government is not covered: BDS is private-sector only.
SECTOR_TO_NAICS = {
    "Accommodation and food services": ["72"],
    "Administrative and support and waste management and remediation services": ["56"],
    "Agriculture, forestry, fishing and hunting": ["11"],
    "Arts, entertainment, and recreation": ["71"],
    "Construction": ["23"],
    "Durable goods manufacturing": ["31-33"],
    "Educational services": ["61"],
    "Finance and insurance": ["52"],
    "Health care and social assistance": ["62"],
    "Information": ["51"],
    "Natural resources and mining": ["21"],
    "Nondurable goods manufacturing": ["31-33"],
    "Other services (except government and government enterprises)": ["81"],
    "Professional and business services": ["54", "55", "56"],
    "Real estate and rental and leasing": ["53"],
    "Retail trade": ["44-45"],
    "Transportation and warehousing": ["48-49"],
    "Utilities": ["22"],
    "Wholesale trade": ["42"],
}


def bds_dir(path: str | Path | None = None) -> Path:
    """Where the BDS table lives: the argument, else $TERRA_TRENDS_BDS_DIR, else a user cache."""
    return Path(path or os.environ.get(BDS_DIR_ENV) or DEFAULT_BDS_DIR)


def bds_file(
    path: str | Path | None = None,
    release: int = BDS_RELEASE,
    table: str = COUNTY_SECTOR,
) -> Path:
    return bds_dir(path) / f"bds{release}_{table}.csv"


def download_bds_table(
    dest: str | Path | None = None,
    release: int = BDS_RELEASE,
    timeout: int = 900,
    table: str = COUNTY_SECTOR,
) -> Path:
    """Download one BDS table unless it is already cached. No API key is needed."""
    target = bds_file(dest, release, table)
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with requests.get(
        BDS_URL.format(release=release, table=table), stream=True, timeout=timeout
    ) as response:
        response.raise_for_status()
        with open(partial, "wb") as out:
            for chunk in response.iter_content(chunk_size=1 << 20):
                out.write(chunk)
    partial.replace(target)
    return target


def load_county_sector(
    path: str | Path | None = None,
    state_fips: str | None = "13",
    first_year: int = 2002,
) -> pd.DataFrame:
    """County x NAICS-sector rows: GeoID, Year, naics, estabs, estabs_exit.

    One state by default; `state_fips=None` loads every state. Each state's "unknown county"
    code (999) is dropped. Suppressed values are NaN.
    """
    source = Path(path) if path and Path(path).is_file() else bds_file(path)
    df = pd.read_csv(
        source,
        dtype=str,
        usecols=["year", "st", "cty", "sector", "estabs", "estabs_exit"],
    )
    df = df[df["cty"] != "999"]
    if state_fips is not None:
        df = df[df["st"] == state_fips]
    df = df[df["year"].astype(int) >= first_year]
    return pd.DataFrame(
        {
            "GeoID": (df["st"] + df["cty"]).astype(int),
            "Year": df["year"].astype(int),
            "naics": df["sector"],
            "estabs": pd.to_numeric(df["estabs"], errors="coerce"),
            "estabs_exit": pd.to_numeric(df["estabs_exit"], errors="coerce"),
        }
    ).reset_index(drop=True)


def sector_outcomes(
    bds: pd.DataFrame, horizons: tuple[int, ...] = (1, 3)
) -> pd.DataFrame:
    """Closures after each year, in our sector names: GeoID, Sector, Year, estabs, exits_{h}y.

    `exits_{h}y` sums BDS closures in years Year+1 .. Year+h. Divided by `estabs` (establishments
    active in Year) it approximates the share closing within h years. For 3 years this slightly
    overstates the share, because it also counts closures of establishments opened after Year.
    A sector that spans several NAICS codes is the sum of its codes, and is NaN if any code is
    suppressed in a year it needs.
    """
    wide = bds.pivot_table(
        index=["GeoID", "Year"],
        columns="naics",
        values=["estabs", "estabs_exit"],
        aggfunc="first",
    )
    frames = []
    for sector, codes in SECTOR_TO_NAICS.items():
        present = [c for c in codes if ("estabs", c) in wide.columns]
        if len(present) != len(codes):
            continue
        estabs = cast(pd.DataFrame, wide["estabs"][codes]).sum(
            axis=1, min_count=len(codes)
        )
        exits = cast(pd.DataFrame, wide["estabs_exit"][codes]).sum(
            axis=1, min_count=len(codes)
        )
        part = pd.DataFrame({"estabs": estabs, "exits": exits}).reset_index()
        part = part.sort_values(["GeoID", "Year"])
        out = part[["GeoID", "Year", "estabs"]].copy()
        by_county = part.groupby("GeoID")["exits"]
        for h in horizons:
            ahead = [by_county.shift(-k) for k in range(1, h + 1)]
            total = pd.concat(ahead, axis=1).sum(axis=1, min_count=h)
            # A year must exist in the table for each step ahead, else the window is incomplete.
            years_ahead = part.groupby("GeoID")["Year"].shift(-h)
            out[f"exits_{h}y"] = total.where(years_ahead == part["Year"] + h)
        out.insert(1, "Sector", sector)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def _read_state(source: Path, columns: list[str], state_fips: str, first_year: int):
    df = pd.read_csv(source, dtype=str, usecols=columns)
    df = df[df["st"] == state_fips]
    return df[df["year"].astype(int) >= first_year]


def load_county_age(
    path: str | Path | None = None, state_fips: str = "13", first_year: int = 2001
) -> pd.DataFrame:
    """County x establishment-age rows for one state: GeoID, Year, age, estabs, estabs_exit.

    All sectors combined (BDS does not publish county x sector x age). Suppressed values are NaN.
    """
    source = (
        Path(path)
        if path and Path(path).is_file()
        else bds_file(path, table=COUNTY_AGE)
    )
    df = _read_state(
        source,
        [
            "year",
            "st",
            "cty",
            "eagecoarse",
            "estabs",
            "estabs_exit",
            "estabs_exit_rate",
        ],
        state_fips,
        first_year,
    )
    df = df[df["cty"] != "999"]
    return pd.DataFrame(
        {
            "GeoID": (df["st"] + df["cty"]).astype(int),
            "Year": df["year"].astype(int),
            "age": df["eagecoarse"],
            "estabs": pd.to_numeric(df["estabs"], errors="coerce"),
            "estabs_exit": pd.to_numeric(df["estabs_exit"], errors="coerce"),
            "exit_rate": pd.to_numeric(df["estabs_exit_rate"], errors="coerce"),
        }
    ).reset_index(drop=True)


def age_group_closures(
    age_rows: pd.DataFrame, ages: list[str], keys: list[str] | None = None
) -> pd.DataFrame:
    """Yearly closures for one age group: keys (default GeoID, Year), n, k.

    k is closures in the year. n is the exposure that reproduces BDS's published exit rate
    (k / rate), because BDS's denominator also counts establishments ageing into the group, which
    the coarse age codes cannot rebuild. When there were no closures, n falls back to the count.
    A year is NaN if any age code in the group is suppressed.
    """
    rows = age_rows[age_rows["age"].isin(ages)].copy()
    implied = 100.0 * rows["estabs_exit"] / rows["exit_rate"]
    rows["n"] = implied.where(rows["exit_rate"] > 0, rows["estabs"])
    rows["n"] = rows["n"].where(rows["estabs_exit"].notna())
    keys = keys or ["GeoID", "Year"]
    counts = rows.groupby(keys).agg(
        n=("n", lambda v: v.sum(min_count=len(ages))),
        k=("estabs_exit", lambda v: v.sum(min_count=len(ages))),
        codes=("age", "nunique"),
    )
    counts = counts[counts["codes"] == len(ages)].drop(columns="codes").reset_index()
    return counts.sort_values(keys).reset_index(drop=True)


def forward_closures(
    yearly: pd.DataFrame, horizons: tuple[int, ...] = (1, 3)
) -> pd.DataFrame:
    """For each county and year Y: closures and exposure over years Y+1..Y+h (n_{h}y, k_{h}y).

    NaN unless every year in the window is present and published.
    """
    y = yearly.sort_values(["GeoID", "Year"]).reset_index(drop=True)
    out = y[["GeoID", "Year"]].copy()
    by_county = y.groupby("GeoID")
    for h in horizons:
        n_parts = [by_county["n"].shift(-s) for s in range(1, h + 1)]
        k_parts = [by_county["k"].shift(-s) for s in range(1, h + 1)]
        complete = by_county["Year"].shift(-h) == y["Year"] + h
        out[f"n_{h}y"] = pd.concat(n_parts, axis=1).sum(axis=1, min_count=h)
        out[f"k_{h}y"] = pd.concat(k_parts, axis=1).sum(axis=1, min_count=h)
        out[f"n_{h}y"] = out[f"n_{h}y"].where(complete)
        out[f"k_{h}y"] = out[f"k_{h}y"].where(complete)
    return out


def load_metro_sector_age(
    path: str | Path | None = None, state_fips: str = "13", first_year: int = 2001
) -> pd.DataFrame:
    """State x metro/non-metro x NAICS sector x age rows: metro, naics, Year, age, estabs, exits."""
    source = (
        Path(path)
        if path and Path(path).is_file()
        else bds_file(path, table=METRO_SECTOR_AGE)
    )
    df = _read_state(
        source,
        [
            "year",
            "st",
            "metro",
            "sector",
            "eagecoarse",
            "estabs",
            "estabs_exit",
            "estabs_exit_rate",
        ],
        state_fips,
        first_year,
    )
    df = df[df["metro"].isin(["M", "N"])]
    return pd.DataFrame(
        {
            "metro": df["metro"],
            "naics": df["sector"],
            "Year": df["year"].astype(int),
            "age": df["eagecoarse"],
            "estabs": pd.to_numeric(df["estabs"], errors="coerce"),
            "estabs_exit": pd.to_numeric(df["estabs_exit"], errors="coerce"),
            "exit_rate": pd.to_numeric(df["estabs_exit_rate"], errors="coerce"),
        }
    ).reset_index(drop=True)


MSA_SECTOR_AGE = "msa_sec_eac"  # metro area x sector x establishment age


def load_msa_sector_age(
    msas: list[str],
    path: str | Path | None = None,
    first_year: int = 2001,
    release: int = BDS_RELEASE,
) -> pd.DataFrame:
    """Metro x NAICS sector x age rows for the given metro codes: msa, naics, Year, age, counts.

    Note: the published 2023-release file stops partway through 2021 (truncated on the Census
    server), so callers that need later years use `release=2022`.
    """
    source = (
        Path(path)
        if path and Path(path).is_file()
        else bds_file(path, release=release, table=MSA_SECTOR_AGE)
    )
    df = pd.read_csv(
        source,
        dtype=str,
        usecols=[
            "year",
            "msa",
            "sector",
            "eagecoarse",
            "estabs",
            "estabs_exit",
            "estabs_exit_rate",
        ],
    )
    df = df[df["msa"].isin(set(msas)) & (df["year"].astype(int) >= first_year)]
    return pd.DataFrame(
        {
            "msa": df["msa"],
            "naics": df["sector"],
            "Year": df["year"].astype(int),
            "age": df["eagecoarse"],
            "estabs": pd.to_numeric(df["estabs"], errors="coerce"),
            "estabs_exit": pd.to_numeric(df["estabs_exit"], errors="coerce"),
            "exit_rate": pd.to_numeric(df["estabs_exit_rate"], errors="coerce"),
        }
    ).reset_index(drop=True)


def metro_sector_newcomers(msa_rows: pd.DataFrame) -> pd.DataFrame:
    """Yearly newcomer (age 1-5) closures per metro and our sector names: msa, Sector, Year, n, k.

    Exposure reproduces BDS's published exit rate (see age_group_closures). A sector spanning
    several NAICS codes is their sum, and missing if any code is suppressed that year.
    """
    yearly = age_group_closures(msa_rows, NEWCOMER_AGES, keys=["msa", "naics", "Year"])
    frames = []
    for sector, codes in SECTOR_TO_NAICS.items():
        part = yearly[yearly["naics"].isin(codes)]
        g = part.groupby(["msa", "Year"])
        out = pd.DataFrame(
            {
                "n": g["n"].sum(min_count=1),
                "k": g["k"].sum(min_count=1),
                # count only codes with published values, so a suppressed code blanks the year
                "codes": g["k"].count().clip(upper=g["n"].count()),
            }
        )
        complete = out["codes"] == len(codes)
        out.loc[~complete, ["n", "k"]] = float("nan")
        out = out.drop(columns="codes").reset_index()
        out.insert(1, "Sector", sector)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)
