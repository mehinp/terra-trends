"""Annual county features built from monthly and annual external datasets.

Raw files come from scripts/download_external_data.py (data/external). Monthly
series are summarized per calendar year, so every feature for year Y only uses
information available by the end of Y (BDS is published later but describes Y).

Feature groups, used by the experiment runner to test combinations:

county-year level (appended to the macro inputs)
  national        U.S. labor market, prices, openings, recession months
  state           Georgia unemployment, employment, payroll jobs
  bizapps         Census business applications, Georgia and U.S.
  county_monthly  county QCEW employment/wage dynamics, home prices, permits

county-sector-year level (extra per-sector inputs)
  bds             establishment entry/exit and job flows (Census BDS)
  qcew_sector     within-year employment dynamics by sector (QCEW months)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import SECTOR_COLS
from ..paths import ANALYSIS_DIR

EXTERNAL_DIR = ANALYSIS_DIR / "data" / "external"
STATE_FIPS = 13

# NBER recession months (peak to trough, inclusive), within 2002-2024.
RECESSIONS = [("2007-12", "2009-06"), ("2020-02", "2020-04")]

# BEA sector -> NAICS sector code used by BDS and QCEW. Government has no
# private-sector NAICS code in those files and stays missing.
SECTOR_TO_NAICS = {
    "Accommodation and food services": "72",
    "Administrative and support and waste management and remediation services": "56",
    "Agriculture, forestry, fishing and hunting": "11",
    "Arts, entertainment, and recreation": "71",
    "Construction": "23",
    "Durable goods manufacturing": "31-33",
    "Educational services": "61",
    "Finance and insurance": "52",
    "Government and government enterprises": None,
    "Health care and social assistance": "62",
    "Information": "51",
    "Natural resources and mining": "21",
    "Nondurable goods manufacturing": "31-33",
    "Other services (except government and government enterprises)": "81",
    "Professional and business services": "54",
    "Real estate and rental and leasing": "53",
    "Retail trade": "44-45",
    "Transportation and warehousing": "48-49",
    "Utilities": "22",
    "Wholesale trade": "42",
}

COUNTY_GROUPS = {
    "national": [
        "US_unrate",
        "US_unrate_change",
        "US_cpi_inflation",
        "US_payroll_growth",
        "US_wage_growth",
        "US_job_openings_rate",
        "US_recession_share",
    ],
    "state": [
        "GA_unrate",
        "GA_unrate_change",
        "GA_employment_growth",
        "GA_payroll_growth",
        "GA_labor_force_growth",
    ],
    "bizapps": [
        "GA_applications_log",
        "GA_applications_growth",
        "GA_high_propensity_share",
        "GA_planned_wages_share",
        "US_applications_growth",
    ],
    "county_monthly": [
        "emp_growth",
        "emp_volatility",
        "emp_dec_change",
        "emp_range",
        "estabs_growth",
        "weekly_wage_growth",
        "home_value_change",
        "home_value_volatility",
        "permits_per_1k_jobs",
    ],
}
SECTOR_GROUPS = {
    "bds": [
        "bds_entry_rate",
        "bds_exit_rate",
        "bds_job_creation_rate",
        "bds_job_destruction_rate",
    ],
    "qcew_sector": [
        "sec_emp_volatility",
        "sec_emp_dec_change",
        "sec_emp_range",
        "sec_estabs_growth",
    ],
}


def _monthly_summary(
    monthly: pd.DataFrame, keys: list[str], value: str, prefix: str, rate: bool = False
) -> pd.DataFrame:
    """Annual mean, Dec-to-Dec change, within-year volatility and range.

    monthly has columns keys + [year, month, value]. For a rate (unemployment)
    the change is a difference in points; otherwise a proportional change.
    """
    monthly = monthly.sort_values(keys + ["year", "month"])
    grouped = monthly.groupby(keys + ["year"])[value]
    out = grouped.agg(mean="mean", low="min", high="max").reset_index()
    december = monthly[monthly["month"] == 12].set_index(keys + ["year"])[value]
    previous = december.groupby(level=keys).shift(1) if keys else december.shift(1)
    change = (december - previous) if rate else (december / previous - 1.0)
    out = out.merge(
        change.rename("dec_change").reset_index(), on=keys + ["year"], how="left"
    )
    monthly = monthly.assign(
        step=monthly.groupby(keys)[value].transform(
            lambda s: pd.Series(np.log(s.clip(lower=1e-9)), index=s.index).diff()
        )
    )
    volatility = monthly.groupby(keys + ["year"])["step"].std().rename("volatility")
    out = out.merge(volatility.reset_index(), on=keys + ["year"], how="left")
    out["range"] = (out["high"] - out["low"]) / out["mean"].replace(0, np.nan)
    out = out.rename(
        columns={
            c: f"{prefix}_{c}" for c in ("mean", "dec_change", "volatility", "range")
        }
    )
    return out.drop(columns=["low", "high"])


def _annual_growth(frame: pd.DataFrame, keys: list[str], column: str) -> pd.Series:
    ordered = frame.sort_values(keys + ["year"])
    previous = (
        ordered.groupby(keys)[column].shift(1) if keys else ordered[column].shift(1)
    )
    return (ordered[column] / previous - 1.0).reindex(frame.index)


def _national_and_state() -> pd.DataFrame:
    series = pd.read_csv(EXTERNAL_DIR / "bls_series.csv")
    wide = series.pivot_table(index=["year", "month"], columns="series", values="value")
    wide = wide.reset_index()
    years = pd.DataFrame({"year": sorted(wide["year"].unique())})

    def dec_change(name: str, rate: bool) -> pd.Series:
        dec = wide[wide["month"] == 12].set_index("year")[name]
        change = dec.diff() if rate else dec.pct_change()
        return change.reindex(years["year"]).reset_index(drop=True)

    def annual_mean(name: str) -> pd.Series:
        return (
            wide.groupby("year")[name]
            .mean()
            .reindex(years["year"])
            .reset_index(drop=True)
        )

    def mean_growth(name: str) -> pd.Series:
        return annual_mean(name).pct_change()

    out = years.copy()
    out["US_unrate"] = annual_mean("US_UNRATE")
    out["US_unrate_change"] = dec_change("US_UNRATE", rate=True)
    out["US_cpi_inflation"] = dec_change("US_CPI", rate=False)
    out["US_payroll_growth"] = mean_growth("US_NONFARM")
    out["US_wage_growth"] = mean_growth("US_AVG_HOURLY_EARN")
    out["US_job_openings_rate"] = annual_mean("US_JOLTS_OPENINGS_RATE")
    months = pd.period_range("2002-01", "2024-12", freq="M")
    in_recession = pd.Series(False, index=months)
    for start, end in RECESSIONS:
        in_recession[(months >= pd.Period(start)) & (months <= pd.Period(end))] = True
    share = in_recession.groupby(months.year).mean()
    out["US_recession_share"] = out["year"].map(share)
    out["GA_unrate"] = annual_mean("GA_UNRATE")
    out["GA_unrate_change"] = dec_change("GA_UNRATE", rate=True)
    out["GA_employment_growth"] = mean_growth("GA_EMPLOYMENT")
    out["GA_payroll_growth"] = mean_growth("GA_NONFARM")
    out["GA_labor_force_growth"] = mean_growth("GA_LABOR_FORCE")
    return out


def _business_applications() -> pd.DataFrame:
    bfs = pd.read_csv(EXTERNAL_DIR / "bfs_monthly.csv")
    month_columns = [
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    ]
    bfs = bfs[(bfs["sa"] == "U") & (bfs["naics_sector"] == "TOTAL")]
    bfs = bfs.copy()
    bfs[month_columns] = bfs[month_columns].apply(pd.to_numeric, errors="coerce")
    full_years = bfs[month_columns].notna().all(axis=1)
    bfs = bfs[full_years].assign(total=lambda f: f[month_columns].sum(axis=1))

    def annual(geo: str, series: str) -> pd.Series:
        rows = bfs[(bfs["geo"] == geo) & (bfs["series"] == series)]
        return rows.set_index("year")["total"].sort_index()

    ga, us = annual("GA", "BA_BA"), annual("US", "BA_BA")
    out = pd.DataFrame(index=range(2002, 2024))
    out["GA_applications_log"] = pd.Series(np.log(ga), index=ga.index).reindex(
        out.index
    )
    out["GA_applications_growth"] = ga.pct_change().reindex(out.index)
    out["GA_high_propensity_share"] = (annual("GA", "BA_HBA") / ga).reindex(out.index)
    out["GA_planned_wages_share"] = (annual("GA", "BA_WBA") / ga).reindex(out.index)
    out["US_applications_growth"] = us.pct_change().reindex(out.index)
    out.index.name = "year"
    return out.reset_index()


def _qcew_monthly(own_code: int, agglvl: int) -> pd.DataFrame:
    frames = [
        pd.read_parquet(p) for p in sorted((EXTERNAL_DIR / "qcew").glob("*.parquet"))
    ]
    q = pd.concat(frames)
    q = q[(q["own_code"] == own_code) & (q["agglvl_code"] == agglvl)]
    long = []
    for k in (1, 2, 3):
        part = q[
            [
                "area_fips",
                "industry_code",
                "year",
                "qtr",
                "qtrly_estabs",
                "avg_wkly_wage",
            ]
        ].copy()
        part["month"] = (q["qtr"] - 1) * 3 + k
        part["employment"] = q[f"month{k}_emplvl"]
        long.append(part)
    out = pd.concat(long)
    out["area_fips"] = out["area_fips"].astype(int)
    return out


def _county_monthly(counties: pd.DataFrame) -> pd.DataFrame:
    """County QCEW totals, Zillow home values and building permits."""
    total = _qcew_monthly(own_code=0, agglvl=70)
    total = total[total["employment"] > 0]
    summary = _monthly_summary(
        total.rename(columns={"area_fips": "GeoID"}), ["GeoID"], "employment", "emp"
    )
    annual = (
        total.groupby(["area_fips", "year"])
        .agg(estabs=("qtrly_estabs", "mean"), wage=("avg_wkly_wage", "mean"))
        .reset_index()
        .rename(columns={"area_fips": "GeoID"})
    )
    annual["estabs_growth"] = _annual_growth(annual, ["GeoID"], "estabs")
    annual["weekly_wage_growth"] = _annual_growth(annual, ["GeoID"], "wage")
    out = summary.merge(
        annual[["GeoID", "year", "estabs_growth", "weekly_wage_growth"]],
        on=["GeoID", "year"],
    )
    out["emp_growth"] = _annual_growth(out, ["GeoID"], "emp_mean")

    # Zillow home value index
    zillow = pd.read_csv(EXTERNAL_DIR / "zillow_zhvi_county.csv")
    zillow = zillow[zillow["StateCodeFIPS"] == STATE_FIPS]
    zillow["GeoID"] = STATE_FIPS * 1000 + zillow["MunicipalCodeFIPS"].astype(int)
    date_columns = [c for c in zillow.columns if c[:2] in ("19", "20") and c[4] == "-"]
    homes = zillow.melt(
        id_vars="GeoID", value_vars=date_columns, var_name="date", value_name="value"
    )
    homes = homes.dropna()
    homes["year"] = homes["date"].str[:4].astype(int)
    homes["month"] = homes["date"].str[5:7].astype(int)
    home_summary = _monthly_summary(homes, ["GeoID"], "value", "home")
    out = out.merge(
        home_summary[["GeoID", "year", "home_dec_change", "home_volatility"]],
        on=["GeoID", "year"],
        how="left",
    ).rename(
        columns={
            "home_dec_change": "home_value_change",
            "home_volatility": "home_value_volatility",
        }
    )

    # Building permits: only counties that report in at least 18 of the 20
    # years 2002-2021, because reporting jumps from ~46 to ~156 counties in
    # 2022 and would look like a permit boom.
    permits = pd.concat(
        pd.read_parquet(p) for p in sorted((EXTERNAL_DIR / "bps").glob("*.parquet"))
    )
    permits["GeoID"] = permits["county_fips"].astype(int)
    permits["units"] = permits[
        ["units_1unit", "units_2", "units_3_4", "units_5plus"]
    ].sum(axis=1)
    reporting_years = (
        permits[permits["year"] <= 2021].groupby("GeoID")["year"].nunique()
    )
    steady = reporting_years[reporting_years >= 18].index
    yearly = (
        permits[permits["GeoID"].isin(steady)]
        .groupby(["GeoID", "year"])["units"]
        .sum()
        .reset_index()
    )
    out = out.merge(yearly, on=["GeoID", "year"], how="left")
    out["permits_per_1k_jobs"] = np.where(
        out["GeoID"].isin(steady),
        out["units"].fillna(0) / out["emp_mean"] * 1000,
        np.nan,
    )
    out = out.rename(columns={"year": "Year"}).merge(counties, on="GeoID")
    return out[["County", "Year", *COUNTY_GROUPS["county_monthly"]]]


def build_county_features(merged_path: str | Path) -> pd.DataFrame:
    """County-year feature table covering every group in COUNTY_GROUPS."""
    merged = pd.read_csv(merged_path, usecols=["GeoID", "County", "Year"])
    counties = merged.drop_duplicates("County")[["GeoID", "County"]]
    years = merged[["County", "Year"]].drop_duplicates()
    year_level = _national_and_state().merge(
        _business_applications(), on="year", how="outer"
    )
    year_level = year_level.rename(columns={"year": "Year"})
    out = years.merge(year_level, on="Year", how="left")
    return out.merge(_county_monthly(counties), on=["County", "Year"], how="left")


def build_sector_features(merged_path: str | Path) -> pd.DataFrame:
    """County x sector x year table covering every group in SECTOR_GROUPS."""
    merged = pd.read_csv(merged_path, usecols=["GeoID", "County"])
    geo_to_county = dict(zip(merged["GeoID"], merged["County"]))

    bds = pd.read_csv(EXTERNAL_DIR / "bds_st_cty_sec.csv", dtype=str)
    bds["GeoID"] = STATE_FIPS * 1000 + bds["cty"].astype(int)
    bds["year"] = bds["year"].astype(int)
    for name, column in (
        ("bds_entry_rate", "estabs_entry_rate"),
        ("bds_exit_rate", "estabs_exit_rate"),
        ("bds_job_creation_rate", "job_creation_rate"),
        ("bds_job_destruction_rate", "job_destruction_rate"),
    ):
        bds[name] = pd.to_numeric(bds[column], errors="coerce")
    bds = bds[["GeoID", "year", "sector", *SECTOR_GROUPS["bds"]]]

    sector_months = _qcew_monthly(own_code=5, agglvl=74)
    sector_months = sector_months[sector_months["employment"] > 0]
    sector_months["GeoID"] = sector_months["area_fips"]
    sector_months["sector"] = sector_months["industry_code"]
    keys = ["GeoID", "sector"]
    summary = _monthly_summary(sector_months, keys, "employment", "sec_emp")
    estabs = (
        sector_months.groupby(keys + ["year"])["qtrly_estabs"]
        .mean()
        .rename("estabs")
        .reset_index()
    )
    estabs["sec_estabs_growth"] = _annual_growth(estabs, keys, "estabs")
    summary = summary.merge(
        estabs[keys + ["year", "sec_estabs_growth"]], on=keys + ["year"], how="left"
    )
    summary = summary.rename(
        columns={
            "sec_emp_dec_change": "sec_emp_dec_change",
            "sec_emp_volatility": "sec_emp_volatility",
        }
    )

    rows = []
    for sector, naics in SECTOR_TO_NAICS.items():
        if naics is None:
            continue
        left = bds[bds["sector"] == naics].drop(columns="sector")
        right = summary[summary["sector"] == naics][
            ["GeoID", "year", *SECTOR_GROUPS["qcew_sector"]]
        ]
        merged_rows = left.merge(right, on=["GeoID", "year"], how="outer")
        merged_rows["Sector"] = sector
        rows.append(merged_rows)
    out = pd.concat(rows)
    out["County"] = out["GeoID"].map(geo_to_county)
    out = out.dropna(subset=["County"]).rename(columns={"year": "Year"})
    return out[
        [
            "County",
            "Year",
            "Sector",
            *SECTOR_GROUPS["bds"],
            *SECTOR_GROUPS["qcew_sector"],
        ]
    ]


def assert_known_sectors() -> None:
    """Guard against the sector map drifting from the model's sector list."""
    missing = set(SECTOR_COLS) - set(SECTOR_TO_NAICS)
    if missing:
        raise ValueError(f"Sectors without a NAICS mapping: {sorted(missing)}")
