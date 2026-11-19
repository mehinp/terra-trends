"""Compact nationwide data bundle for the browser.

The frontend cannot download and process millions of QCEW rows, so everything
it needs is precomputed here and written to analysis/data/bundle:

  counties.json   areas (BEA geography with member Census counties), sector and
                  horizon names, field names, and recent GDP growth per area
  forecasts.bin   float32 [area][sector][horizon][field]  (LSTM forecasts)
  signals.bin     float32 [area][sector][signal]          (inputs of the retired hand-set
                  survival formula; no longer read by the scorer)
  survival.bin    float32 [area][sector][field]           (closure record, written by
                  bundle_survival.py together with the scoring constants)
  counties-10m.json  county boundaries (TopoJSON) copied from the download

NaN marks a missing value. Binary files are little-endian float32; their shape
is described by counties.json.
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

from ..data_prep.external_features import SECTOR_TO_NAICS
from .forecasting import HORIZON_YEARS, _features_for, _load, summarize_forecasts
from ..data_prep.national_data import (
    NATIONAL_DIR,
    _census_counties,
    component_map,
)
from ..data_prep.preprocessing import SECTOR_COLS
from ..paths import ANALYSIS_DIR

BUNDLE_DIR = ANALYSIS_DIR / "data" / "bundle"
FORECAST_FIELDS = [
    "compound_multiplier",
    "total_growth",
    "annual_growth_rate",
    "economic_adjustment",
    "revenue_score",
    "p_shrinking",
    "p_flat",
    "p_moderate",
    "p_strong",
]
SIGNAL_FIELDS = [
    "emp_trend_3yr",
    "wage_ratio",
    "pci_ratio",
    "saturation_ratio",
    "emp_volatility",
]
GDP_YEARS = list(range(2015, 2025))
MIN_OBSERVED_YEARS = 2  # of the model's input window, else the series is blanked
MIN_PEERS = 5  # peers needed for a state median, else the national median


def _state(name: str) -> str:
    return name.rsplit(", ", 1)[-1]


def _forecast_array(df: pd.DataFrame, checkpoint: Path, areas: pd.DataFrame):
    """LSTM forecasts for every area and sector: [area, sector, horizon, field]."""
    model, pkg = _load(checkpoint)
    features, years = _features_for(df, pkg)
    window = pkg["config"]["seq_len"]
    county2idx, sector2idx = pkg["county2idx"], pkg["sector2idx"]
    n_series = features.shape[0] * features.shape[2]
    ci = np.repeat(np.arange(features.shape[0]), features.shape[2])
    si = np.tile(np.arange(features.shape[2]), features.shape[0])
    x = features[ci, -window:, si, :]  # [N, window, F]

    probs = []
    with torch.no_grad():
        for start in range(0, n_series, 8192):
            sl = slice(start, start + 8192)
            batch = torch.tensor(x[sl], dtype=torch.float32)
            logits = model(
                torch.tensor(ci[sl]),
                torch.tensor(si[sl]),
                torch.zeros(len(batch), dtype=torch.long),
                batch,
            )
            probs.append(torch.softmax(logits, dim=-1).numpy())
    probs = np.concatenate(probs)

    recent = df[df["Year"] > years[-1] - window]
    pop = df.sort_values("Year").groupby("County")["TOT_POP"].last()
    pop_by_index = np.array(
        [pop.get(c, np.nan) for c in sorted(county2idx, key=county2idx.__getitem__)]
    )
    summary = summarize_forecasts(
        probs, pop_by_index[ci], pkg["class_growth_rates"], regional_premium=0.0
    )

    counties_in_order = sorted(county2idx, key=county2idx.__getitem__)
    pivots = {
        s: recent.pivot(index="County", columns="Year", values=s)
        .reindex(counties_in_order)
        .notna()
        .sum(axis=1)
        .to_numpy()
        for s in SECTOR_COLS
    }
    enough = np.stack([pivots[s] for s in SECTOR_COLS], axis=1) >= MIN_OBSERVED_YEARS

    horizons = list(HORIZON_YEARS)
    out = np.full(
        (len(areas), len(SECTOR_COLS), len(horizons), len(FORECAST_FIELDS)),
        np.nan,
        np.float32,
    )
    area_of_county = {name: i for i, name in enumerate(areas["County"])}
    for county, c in county2idx.items():
        a = area_of_county.get(county)
        if a is None:
            continue
        for sector, s in sector2idx.items():
            n = c * features.shape[2] + s
            if not enough[c, s]:
                continue
            for h, label in enumerate(horizons):
                v = summary[label]
                out[a, SECTOR_COLS.index(sector), h, :5] = [
                    v["compound_multiplier"][n],
                    v["total_growth"][n],
                    v["annual_growth_rate"][n],
                    v["economic_adjustment"][n],
                    v["revenue_score"][n],
                ]
                out[a, SECTOR_COLS.index(sector), h, 5:] = v["class_probs"][n]
    return out


def _qcew_levels(members: dict[int, list[int]]) -> pd.DataFrame:
    """Annual employment, wages and establishments per area and BEA sector."""
    q = pd.concat(
        pd.read_parquet(p)
        for p in sorted((NATIONAL_DIR / "qcew_annual").glob("*.parquet"))
    )
    q["area_fips"] = q["area_fips"].astype(int)
    owner = {c: bea for bea, cs in members.items() for c in cs}
    q["GeoID"] = q["area_fips"].map(owner)
    q = q.dropna(subset=["GeoID"])
    q["GeoID"] = q["GeoID"].astype(int)
    frames = []
    for sector, code in SECTOR_TO_NAICS.items():
        if code is None:  # government: ownership rows, all industries
            rows = q[q["own_code"].isin([1, 2, 3])]
        else:
            rows = q[(q["own_code"] == 5) & (q["industry_code"] == code)]
        agg = rows.groupby(["GeoID", "year"], as_index=False)[
            ["annual_avg_emplvl", "total_annual_wages", "annual_avg_estabs"]
        ].sum()
        agg["Sector"] = sector
        frames.append(agg)
    levels = pd.concat(frames)
    return levels[levels["annual_avg_emplvl"] > 0]


def _state_median(values: pd.Series, groups: list[pd.Series]) -> pd.Series:
    """Median within groups with >= MIN_PEERS members, else the group's parent."""
    keyed = pd.concat([values.rename("v"), *groups], axis=1)
    names = [g.name for g in groups]
    local = keyed.groupby(names)["v"].transform("median")
    size = keyed.groupby(names)["v"].transform("count")
    national = keyed.groupby(names[1:])["v"].transform("median")
    return local.where(size >= MIN_PEERS, national)


def _signal_array(df: pd.DataFrame, members, areas: pd.DataFrame, base_year: int):
    """Survival-model inputs per area and sector as of the latest year."""
    levels = _qcew_levels(members)
    info = areas.set_index("GeoID")
    pop = df.set_index(["GeoID", "Year"])["TOT_POP"]
    pci = df.set_index(["GeoID", "Year"])["Per_Capita_Personal_Income"]
    levels = levels[
        levels["GeoID"].isin(info.index) & (levels["year"] <= base_year)
    ].copy()
    levels["state"] = levels["GeoID"].map(info["state"])
    levels = levels.sort_values(["GeoID", "Sector", "year"])
    grouped = levels.groupby(["GeoID", "Sector"])
    growth = levels["annual_avg_emplvl"] / grouped["annual_avg_emplvl"].shift(1) - 1.0
    consecutive = grouped["year"].diff() == 1
    growth = growth.where(consecutive & (growth.abs() <= 3))
    levels["growth"] = growth
    by = levels.groupby(["GeoID", "Sector"])["growth"]
    levels["emp_trend_3yr"] = by.transform(lambda s: s.rolling(3, min_periods=2).mean())
    levels["emp_volatility"] = by.transform(lambda s: s.rolling(5, min_periods=3).std())
    levels["wage"] = levels["total_annual_wages"] / levels["annual_avg_emplvl"]
    population = pd.Series(
        [pop.get((g, y), np.nan) for g, y in zip(levels["GeoID"], levels["year"])],
        index=levels.index,
    )
    levels["estabs_10k"] = levels["annual_avg_estabs"] / (population / 10_000)
    levels["Year"] = levels["year"]
    for column, name in (("wage", "wage_ratio"), ("estabs_10k", "saturation_ratio")):
        median = _state_median(
            levels[column], [levels["state"], levels["Sector"], levels["Year"]]
        )
        levels[name] = levels[column] / median

    latest = levels.sort_values("year").groupby(["GeoID", "Sector"]).tail(1)
    sectors = list(SECTOR_COLS)
    out = np.full((len(areas), len(sectors), len(SIGNAL_FIELDS)), np.nan, np.float32)
    geo_index = {g: i for i, g in enumerate(areas["GeoID"])}
    sector_index = {s: i for i, s in enumerate(sectors)}
    a_index = latest["GeoID"].map(geo_index)
    s_index = latest["Sector"].map(sector_index)
    keep = (a_index.notna() & s_index.notna()).to_numpy()
    rows = a_index[keep].to_numpy(dtype=int), s_index[keep].to_numpy(dtype=int)
    for k, column in (
        (0, "emp_trend_3yr"),
        (1, "wage_ratio"),
        (3, "saturation_ratio"),
        (4, "emp_volatility"),
    ):
        out[rows[0], rows[1], k] = latest.loc[keep, column].to_numpy(dtype=float)

    # PCI relative to the state median applies to every sector.
    year = df["Year"].max() if base_year > df["Year"].max() else base_year
    pci_year = pci.xs(year, level="Year").reindex(areas["GeoID"])
    frame = pd.DataFrame(
        {"pci": pci_year.to_numpy(), "state": areas["state"].to_numpy(), "all": 0}
    )
    local = frame.groupby("state")["pci"].transform("median")
    size = frame.groupby("state")["pci"].transform("count")
    national = frame["pci"].median()
    ratio = frame["pci"] / local.where(size >= MIN_PEERS, national)
    out[:, :, 2] = ratio.to_numpy(dtype=np.float32)[:, None]
    return out


# Boundary-file counties that no longer exist as BEA areas: the map polygon is
# colored with the area that now covers most of it.
MAP_ALIASES = {2063: ["02261"]}  # Valdez-Cordova split into Chugach and Copper River


def member_fips(area: int, members: dict[int, list[int]]) -> list[str]:
    """Census county FIPS drawn for an area (itself if it is a plain county)."""
    found = members.get(area) or [area]
    return [f"{m:05d}" for m in found] + MAP_ALIASES.get(area, [])


def build_bundle(
    checkpoint: str | Path = "lstm_model_national.pt",
    data_path: str | Path = NATIONAL_DIR / "merged_national.csv",
    out_dir: Path = BUNDLE_DIR,
    base_year: int = 2024,
) -> Path:
    df = pd.read_csv(data_path)
    names = df.drop_duplicates("GeoID")[["GeoID", "County"]].sort_values("GeoID")
    areas = names.reset_index(drop=True)
    areas["state"] = areas["County"].map(_state)
    pop = df.sort_values("Year").groupby("GeoID")["TOT_POP"].last()
    areas["pop"] = areas["GeoID"].map(pop)

    members = component_map(
        pd.DataFrame(
            {
                "GeoFIPS": areas["GeoID"].astype(str).str.zfill(5),
                "GeoName": areas["County"],
            }
        ).assign(GeoFIPS=lambda f: f["GeoFIPS"].astype(int)),
        _census_counties(),
    )
    forecasts = _forecast_array(df, Path(checkpoint), areas)
    signals = _signal_array(df, members, areas, base_year)

    gdp = df.pivot(index="GeoID", columns="Year", values="Percent_Change_Real_GDP")
    gdp = gdp.reindex(index=areas["GeoID"], columns=GDP_YEARS)
    records = []
    for i in range(len(areas)):
        row = areas.iloc[i]
        records.append(
            {
                "fips": f"{int(row['GeoID']):05d}",
                "name": row["County"],
                "state": row["state"],
                "pop": None if pd.isna(row["pop"]) else int(row["pop"]),
                "members": member_fips(int(row["GeoID"]), members),
                "gdp": [
                    None if pd.isna(v) else round(float(v), 1) for v in gdp.iloc[i]
                ],
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "base_year": base_year,
        "sectors": SECTOR_COLS,
        "horizons": list(HORIZON_YEARS),
        "forecast_fields": FORECAST_FIELDS,
        "signal_fields": SIGNAL_FIELDS,
        "gdp_years": GDP_YEARS,
        "areas": records,
    }
    (out_dir / "counties.json").write_text(json.dumps(meta, separators=(",", ":")))
    forecasts.astype("<f4").tofile(out_dir / "forecasts.bin")
    signals.astype("<f4").tofile(out_dir / "signals.bin")
    geometry = NATIONAL_DIR / "counties-10m.json"
    if geometry.exists():
        shutil.copyfile(geometry, out_dir / "counties-10m.json")

    blank = int(np.isnan(forecasts[:, :, 0, 0]).sum())
    print(
        f"{len(areas)} areas x {len(SECTOR_COLS)} sectors; "
        f"{blank:,} blank forecasts ({blank / forecasts[:, :, 0, 0].size:.1%}); "
        f"signals present for {np.isfinite(signals[:, :, 1]).mean():.0%} of series"
    )
    # Closure records, scoring constants and the parity fixture (needs the BDS table).
    from .bundle_survival import add_survival

    add_survival(out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the frontend data bundle")
    parser.add_argument("--checkpoint", default="lstm_model_national.pt")
    parser.add_argument("--data", default=NATIONAL_DIR / "merged_national.csv")
    parser.add_argument("--out", default=BUNDLE_DIR)
    parser.add_argument("--base-year", type=int, default=2024)
    args = parser.parse_args()
    build_bundle(args.checkpoint, args.data, Path(args.out), args.base_year)


if __name__ == "__main__":
    main()
