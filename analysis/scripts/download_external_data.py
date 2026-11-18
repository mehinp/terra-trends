"""Download the external datasets used to test extra model features.

Everything lands in analysis/data/external (git-ignored). The script is
re-runnable: finished files are skipped. Georgia only for now; change STATE_FIPS
to extend it.

Sources (all public, no keys):
  qcew/            BLS QCEW quarterly county x industry files (monthly employment)
  bls_series.csv   BLS public API: national and Georgia monthly series
  bfs_monthly.csv  Census Business Formation Statistics (applications), monthly
  philly_coincident.txt  Philadelphia Fed state coincident indexes, monthly
  zillow_zhvi_county.csv Zillow home value index by county, monthly
  bps/             Census building permits by county, monthly
  bds_st_cty_sec.csv     Census Business Dynamics, county x sector, annual
"""

import argparse
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

STATE_FIPS = "13"
YEARS = range(2002, 2024)
OUT = Path(__file__).resolve().parent.parent / "data" / "external"
HEADERS = {"User-Agent": "terra-trends-research-script"}

BLS_SERIES = {
    "US_UNRATE": "LNS14000000",
    "US_LFPR": "LNS11300000",
    "US_CPI": "CUUR0000SA0",
    "US_NONFARM": "CES0000000001",
    "US_AVG_HOURLY_EARN": "CES0500000003",
    "US_JOLTS_OPENINGS_RATE": "JTS000000000000000JOR",
    "US_EMP_CONSTRUCTION": "CES2000000001",
    "US_EMP_MANUFACTURING": "CES3000000001",
    "US_EMP_TRADE_TRANSPORT_UTIL": "CES4000000001",
    "US_EMP_INFORMATION": "CES5000000001",
    "US_EMP_FINANCIAL": "CES5500000001",
    "US_EMP_PROF_BUSINESS": "CES6000000001",
    "US_EMP_EDU_HEALTH": "CES6500000001",
    "US_EMP_LEISURE_HOSP": "CES7000000001",
    "US_EMP_OTHER_SERVICES": "CES8000000001",
    "US_EMP_GOVERNMENT": "CES9000000001",
    "US_EMP_RETAIL": "CES4200000001",
    "US_EMP_WHOLESALE": "CES4142000001",
    "US_EMP_MINING_LOGGING": "CES1000000001",
    "GA_UNRATE": "LASST130000000000003",
    "GA_EMPLOYMENT": "LASST130000000000005",
    "GA_LABOR_FORCE": "LASST130000000000006",
    "GA_NONFARM": "SMS13000000000000001",
}


def get(url: str, **kwargs) -> requests.Response:
    for attempt in range(4):
        try:
            response = requests.get(url, headers=HEADERS, timeout=180, **kwargs)
            if response.status_code == 200:
                return response
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}")


def save(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(get(url).content)
    print(f"  saved {path.name}")


def qcew_year(year: int) -> None:
    """Keep Georgia county rows from the national quarterly single file."""
    path = OUT / "qcew" / f"qcew_ga_{year}.parquet"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://data.bls.gov/cew/data/files/{year}/csv/{year}_qtrly_singlefile.zip"
    archive = zipfile.ZipFile(io.BytesIO(get(url).content))
    name = archive.namelist()[0]
    keep = [
        "area_fips",
        "own_code",
        "industry_code",
        "agglvl_code",
        "year",
        "qtr",
        "qtrly_estabs",
        "month1_emplvl",
        "month2_emplvl",
        "month3_emplvl",
        "total_qtrly_wages",
        "avg_wkly_wage",
    ]
    parts = []
    with archive.open(name) as handle:
        for chunk in pd.read_csv(
            handle,
            usecols=keep,
            dtype={"area_fips": str, "industry_code": str},
            chunksize=500_000,
        ):
            mask = (
                chunk["area_fips"].str.startswith(STATE_FIPS)
                & ~chunk["area_fips"].str.endswith(("000", "999"))
                & chunk["agglvl_code"].isin([70, 71, 74])  # total, ownership, sector
            )
            parts.append(chunk[mask])
    pd.concat(parts).to_parquet(path)
    print(f"  qcew {year}")


def bls_api() -> None:
    path = OUT / "bls_series.csv"
    if path.exists():
        return
    rows = []
    ids = {v: k for k, v in BLS_SERIES.items()}
    windows = [("2002", "2011"), ("2012", "2021"), ("2022", "2024")]
    for start, end in windows:
        body = {"seriesid": list(ids), "startyear": start, "endyear": end}
        response = requests.post(
            "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            data=json.dumps(body),
            headers={**HEADERS, "Content-type": "application/json"},
            timeout=120,
        ).json()
        if response.get("status") != "REQUEST_SUCCEEDED":
            raise RuntimeError(f"BLS API error: {response.get('message')}")
        for message in response.get("message", []):
            print("  BLS:", message)
        for series in response["Results"]["series"]:
            for point in series["data"]:
                if point["period"].startswith("M") and point["period"] != "M13":
                    rows.append(
                        {
                            "series": ids[series["seriesID"]],
                            "year": int(point["year"]),
                            "month": int(point["period"][1:]),
                            "value": float(point["value"]),
                        }
                    )
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  bls_series.csv ({len(rows)} observations)")


def bps_month(year: int, month: int) -> None:
    path = OUT / "bps" / f"co{year % 100:02d}{month:02d}.parquet"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www2.census.gov/econ/bps/County/co{year % 100:02d}{month:02d}c.txt"
    text = get(url).text
    frame = pd.read_csv(io.StringIO(text), skiprows=2, header=None, dtype=str)
    frame = frame[frame[1].str.strip() == STATE_FIPS]
    out = pd.DataFrame(
        {
            "year": year,
            "month": month,
            "county_fips": STATE_FIPS + frame[2].str.strip().str.zfill(3),
            "bldgs_1unit": pd.to_numeric(frame[6], errors="coerce"),
            "units_1unit": pd.to_numeric(frame[7], errors="coerce"),
            "units_2": pd.to_numeric(frame[10], errors="coerce"),
            "units_3_4": pd.to_numeric(frame[13], errors="coerce"),
            "units_5plus": pd.to_numeric(frame[16], errors="coerce"),
            "value_1unit": pd.to_numeric(frame[8], errors="coerce"),
        }
    )
    out.to_parquet(path)


def bds() -> None:
    path = OUT / "bds_st_cty_sec.csv"
    if path.exists():
        return
    url = (
        "https://www2.census.gov/programs-surveys/bds/tables/time-series/2022/"
        "bds2022_st_cty_sec.csv"
    )
    frame = pd.read_csv(io.StringIO(get(url).text), dtype=str)
    state_column = "st" if "st" in frame.columns else frame.columns[1]
    frame[frame[state_column].str.zfill(2) == STATE_FIPS].to_csv(path, index=False)
    print("  bds_st_cty_sec.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-qcew", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("small files")
    save(
        "https://www.census.gov/econ/bfs/csv/bfs_monthly.csv",
        OUT / "bfs_monthly.csv",
    )
    save(
        "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/"
        "coincident/coincident-revised.txt",
        OUT / "philly_coincident.txt",
    )
    save(
        "https://files.zillowstatic.com/research/public_csvs/zhvi/"
        "County_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv",
        OUT / "zillow_zhvi_county.csv",
    )
    bls_api()
    bds()
    print("building permits")
    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                lambda ym: bps_month(*ym), [(y, m) for y in YEARS for m in range(1, 13)]
            )
        )
    if not args.skip_qcew:
        print("QCEW (large; one national file per year)")
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(qcew_year, YEARS))
    print("done")


if __name__ == "__main__":
    main()
