"""Download nationwide county data for the yearly model (all states).

Lands in analysis/data/external/national (git-ignored); re-runnable.

  bea/CAGDP11.csv   BEA county GDP by industry: contribution to % change in real GDP
  bea/CAGDP1.csv    BEA county real GDP
  bea/CAINC1.csv    BEA county personal income, population, per-capita income
  county_adjacency.txt  Census county adjacency (includes cross-state neighbors)
  counties-10m.json US Atlas county boundaries (TopoJSON) for the map
  qcew_annual/      BLS QCEW annual county x sector employment and wages
"""

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

YEARS = range(2002, 2025)
OUT = Path(__file__).resolve().parent.parent / "data" / "external" / "national"
HEADERS = {"User-Agent": "terra-trends-research-script"}


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            response = requests.get(url, headers=HEADERS, timeout=300)
            if response.status_code == 200:
                return response.content
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}")


def bea(table: str) -> None:
    path = OUT / "bea" / f"{table}.csv"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(
        io.BytesIO(get(f"https://apps.bea.gov/regional/zip/{table}.zip"))
    )
    name = next(
        n for n in archive.namelist() if "__ALL_AREAS" in n and n.endswith(".csv")
    )
    path.write_bytes(archive.read(name))
    print(f"  bea {table}")


def qcew_year(year: int) -> None:
    path = OUT / "qcew_annual" / f"qcew_{year}.parquet"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://data.bls.gov/cew/data/files/{year}/csv/{year}_annual_singlefile.zip"
    archive = zipfile.ZipFile(io.BytesIO(get(url)))
    keep = [
        "area_fips",
        "own_code",
        "industry_code",
        "agglvl_code",
        "year",
        "annual_avg_estabs",
        "annual_avg_emplvl",
        "total_annual_wages",
    ]
    parts = []
    with archive.open(archive.namelist()[0]) as handle:
        for chunk in pd.read_csv(
            handle,
            usecols=keep,
            dtype={"area_fips": str, "industry_code": str},
            chunksize=500_000,
        ):
            county = chunk["area_fips"].str.fullmatch(r"\d{5}") & ~chunk[
                "area_fips"
            ].str.endswith("000")
            private_sector = (chunk["own_code"] == 5) & (chunk["agglvl_code"] == 74)
            government = chunk["own_code"].isin([1, 2, 3]) & (
                chunk["agglvl_code"] == 71
            )
            parts.append(chunk[county & (private_sector | government)])
    pd.concat(parts).to_parquet(path)
    print(f"  qcew {year}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for table in ("CAGDP11", "CAGDP1", "CAINC1"):
        bea(table)
    adjacency = OUT / "county_adjacency.txt"
    if not adjacency.exists():
        adjacency.write_bytes(
            get("https://www2.census.gov/geo/docs/reference/county_adjacency.txt")
        )
    geometry = OUT / "counties-10m.json"
    if not geometry.exists():
        # US Atlas county boundaries (TopoJSON, ~0.8 MB) for the frontend map.
        geometry.write_bytes(
            get("https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/counties-10m.json")
        )
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(qcew_year, YEARS))
    print("done")


if __name__ == "__main__":
    main()
