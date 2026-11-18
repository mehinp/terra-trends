"""Build a nationwide county-year training table in the Georgia schema.

Sources (downloaded by scripts/download_national_data.py):
  BEA CAGDP11  sector contributions to real GDP growth (the model's target and input)
  BEA CAGDP1   real GDP
  BEA CAINC1   population and per-capita personal income
  BLS QCEW     annual employment and wage growth by sector
  Census       county adjacency (includes neighbors across state lines)

Not available nationwide from here: county unemployment (BLS blocks bulk
downloads) and the county education share. The national model therefore uses
NATIONAL_MACRO_FEATURES instead of the five Georgia macro features.

BEA reports some places as combined areas (Virginia independent cities with
their counties, Maui with Kalawao). QCEW, which is by Census county, is summed
over the members and neighbor lists are merged. Thirteen areas end up with no
neighbors: the Hawaiian islands, six Alaska census areas that were renamed or
split after the adjacency file, and three name-matching gaps (Watonwan MN,
Oglala Lakota SD, Franklin VA).
"""

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .preprocessing import SECTOR_COLS, SECTOR_TO_QCEW
from ..paths import ANALYSIS_DIR

NATIONAL_DIR = ANALYSIS_DIR / "data" / "external" / "national"
NATIONAL_MACRO_FEATURES = [
    "Per_Capita_Personal_Income",
    "Real_GDP",
    "Percent_Change_Real_GDP",
]
YEARS = list(range(2002, 2025))

# BEA sector-prefix -> QCEW 2-digit NAICS codes (government uses ownership rows)
QCEW_SECTOR_CODES = {
    "accom": "72",
    "admin": "56",
    "arts": "71",
    "const": "23",
    "edu": "61",
    "finance": "52",
    "health": "62",
    "info": "51",
    "other_svc": "81",
    "professional": "54",
    "realestate": "53",
    "retail": "44-45",
    "transport": "48-49",
    "utilities": "22",
    "wholesale": "42",
}


def _bea_table(name: str) -> pd.DataFrame:
    frame = pd.read_csv(
        NATIONAL_DIR / "bea" / f"{name}.csv", encoding="latin-1", dtype=str
    )
    frame["GeoFIPS"] = frame["GeoFIPS"].str.strip('" ')
    frame = frame[frame["GeoFIPS"].str.fullmatch(r"\d{5}")].copy()
    # State rows end in 000; 91xxx-98xxx are BEA regions.
    frame = frame[
        ~frame["GeoFIPS"].str.endswith("000")
        & ~frame["GeoFIPS"].str[:2].isin([f"{n}" for n in range(90, 99)])
    ]
    frame["Description"] = frame["Description"].str.strip()
    frame["GeoName"] = frame["GeoName"].str.strip().str.rstrip("*").str.strip()
    return frame


def _long(frame: pd.DataFrame, description: str, name: str, line: int | None = None):
    rows = frame[frame["Description"].str.startswith(description)]
    if line is not None:
        rows = rows[rows["LineCode"].astype(int) == line]
    year_columns = [str(y) for y in YEARS]
    long = rows.melt(
        id_vars=["GeoFIPS"], value_vars=year_columns, var_name="Year", value_name=name
    )
    long["Year"] = long["Year"].astype(int)
    long[name] = pd.to_numeric(long[name], errors="coerce")
    long["GeoFIPS"] = long["GeoFIPS"].astype(int)
    return long


def _census_counties() -> pd.DataFrame:
    """Census counties from the adjacency file: fips and a normalized name key."""
    lines = (
        (NATIONAL_DIR / "county_adjacency.txt")
        .read_text(encoding="latin-1")
        .splitlines()
    )
    rows = []
    for line in lines:
        parts = line.split("\t")
        if parts[0].strip():
            name = parts[0].strip('"')
            rows.append((int(parts[1]), name))
    return pd.DataFrame(rows, columns=["fips", "name"]).drop_duplicates("fips")


def _key(name: str) -> tuple[str, str, bool]:
    """(state, normalized place, is_independent_city) for a Census county name."""
    place, state = name.rsplit(", ", 1)
    is_city = place.endswith(" city")
    place = re.sub(
        r" (County|Parish|Borough|Census Area|Municipality|city and borough|city)$",
        "",
        place,
    )
    return state, place.lower(), is_city


def component_map(bea_geo: pd.DataFrame, census: pd.DataFrame) -> dict[int, list[int]]:
    """Census county FIPS making up each BEA area (identity for normal counties)."""
    by_state: dict[str, list[tuple[str, bool, int]]] = {}
    for fips, name in zip(census["fips"], census["name"]):
        state, place, is_city = _key(name)
        by_state.setdefault(state, []).append((place, is_city, fips))
    members: dict[int, list[int]] = {}
    census_fips = set(census["fips"])
    for fips, name in zip(bea_geo["GeoFIPS"], bea_geo["GeoName"]):
        if int(fips) in census_fips and "+" not in name:
            members[int(fips)] = [int(fips)]
            continue
        if "+" not in name:
            members[int(fips)] = []
            continue
        place_part, state = name.rsplit(", ", 1)
        tokens = [t.strip() for t in re.split(r",| \+ ", place_part) if t.strip()]
        found = []
        for token in tokens:
            wants_city = token.lower().endswith(" city")
            target = token.lower().removesuffix(" city")
            options = [x for x in by_state.get(state, []) if x[0] == target]
            preferred = [x for x in options if x[1] == wants_city] or options
            found += [x[2] for x in preferred[:1]]
        members[int(fips)] = found
    return members


def neighbor_table(
    members: dict[int, list[int]], adjacency_path: Path | None = None
) -> dict[int, list[int]]:
    """Adjacent BEA areas, merging members of combined areas."""
    owner = {c: bea for bea, cs in members.items() for c in cs}
    path = adjacency_path or NATIONAL_DIR / "county_adjacency.txt"
    lines = path.read_text(encoding="latin-1").splitlines()
    neighbors: dict[int, set[int]] = {bea: set() for bea in members}
    current = None
    for line in lines:
        parts = line.split("\t")
        if parts[0].strip():
            current = int(parts[1])
        target = int(parts[3])
        if current is None or current == target:
            continue
        a, b = owner.get(current), owner.get(target)
        if a is not None and b is not None and a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)
    return {k: sorted(v) for k, v in neighbors.items()}


def _qcew_growth(members: dict[int, list[int]]) -> pd.DataFrame:
    frames = [
        pd.read_parquet(p)
        for p in sorted((NATIONAL_DIR / "qcew_annual").glob("*.parquet"))
    ]
    q = pd.concat(frames)
    q["area_fips"] = q["area_fips"].astype(int)
    owner = {c: bea for bea, cs in members.items() for c in cs}
    q["GeoFIPS"] = q["area_fips"].map(owner)
    q = q.dropna(subset=["GeoFIPS"])
    q["GeoFIPS"] = q["GeoFIPS"].astype(int)
    q = q[q["annual_avg_emplvl"] > 0]
    out = None
    for prefix in set(SECTOR_TO_QCEW.values()) - {None}:
        if prefix == "govt":
            rows = q[q["own_code"].isin([1, 2, 3])]
        else:
            rows = q[
                (q["own_code"] == 5) & (q["industry_code"] == QCEW_SECTOR_CODES[prefix])
            ]
        agg = (
            rows.groupby(["GeoFIPS", "year"])[
                ["annual_avg_emplvl", "total_annual_wages"]
            ]
            .sum()
            .reset_index()
            .sort_values(["GeoFIPS", "year"])
        )
        for source, kind in (
            ("annual_avg_emplvl", "employment"),
            ("total_annual_wages", "wage"),
        ):
            previous = agg.groupby("GeoFIPS")[source].shift(1)
            agg[f"{prefix}_{kind}_growth_rate"] = agg[source] / previous - 1.0
        # Growth is only defined across consecutive years.
        gap = agg.groupby("GeoFIPS")["year"].diff() != 1
        growth_columns = [
            f"{prefix}_employment_growth_rate",
            f"{prefix}_wage_growth_rate",
        ]
        agg.loc[gap, growth_columns] = np.nan
        # Tiny cells and partial ownership coverage give absurd swings; treat
        # changes beyond +-300% as missing rather than letting them skew scaling.
        for column in growth_columns:
            agg.loc[agg[column].abs() > 3, column] = np.nan
        agg = agg[["GeoFIPS", "year", *growth_columns]].rename(columns={"year": "Year"})
        out = (
            agg if out is None else out.merge(agg, on=["GeoFIPS", "Year"], how="outer")
        )
    assert out is not None
    return out


def build_national(out_dir: Path | None = None) -> Path:
    """Write merged_national.csv and neighbors.json; return the CSV path."""
    out_dir = out_dir or NATIONAL_DIR
    gdp = _bea_table("CAGDP11")
    geo = gdp.drop_duplicates("GeoFIPS")[["GeoFIPS", "GeoName"]].copy()
    geo["GeoFIPS"] = geo["GeoFIPS"].astype(int)

    table = geo.rename(columns={"GeoFIPS": "GeoID", "GeoName": "County"}).merge(
        pd.DataFrame({"Year": YEARS}), how="cross"
    )
    for sector in [*SECTOR_COLS, "Private industries"]:
        exact = gdp[gdp["Description"] == sector]
        long = _long(exact, sector, sector).rename(columns={"GeoFIPS": "GeoID"})
        table = table.merge(long, on=["GeoID", "Year"], how="left")
    total = _long(
        gdp[gdp["Description"] == "All industry total"],
        "All industry",
        "Percent_Change_Real_GDP",
    )
    table = table.merge(
        total.rename(columns={"GeoFIPS": "GeoID"}), on=["GeoID", "Year"], how="left"
    )

    income = _bea_table("CAINC1")
    for description, name, line in (
        ("Population", "TOT_POP", 2),
        ("Per capita personal income", "Per_Capita_Personal_Income", 3),
    ):
        long = _long(income, description, name, line).rename(
            columns={"GeoFIPS": "GeoID"}
        )
        table = table.merge(long, on=["GeoID", "Year"], how="left")
    real = _bea_table("CAGDP1")
    long = _long(real, "Real GDP", "Real_GDP", 1).rename(columns={"GeoFIPS": "GeoID"})
    table = table.merge(long, on=["GeoID", "Year"], how="left")

    members = component_map(geo, _census_counties())
    growth = _qcew_growth(members).rename(columns={"GeoFIPS": "GeoID"})
    table = table.merge(growth, on=["GeoID", "Year"], how="left")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "merged_national.csv"
    table.sort_values(["County", "Year"]).to_csv(path, index=False)
    neighbors = neighbor_table(members)
    (out_dir / "neighbors.json").write_text(
        json.dumps({str(k): v for k, v in neighbors.items()})
    )
    unresolved = [k for k, v in members.items() if not v]
    print(
        f"{table['GeoID'].nunique()} areas, {len(table):,} rows; "
        f"{len(unresolved)} areas without Census members; "
        f"{sum(1 for v in neighbors.values() if not v)} without neighbors"
    )
    return path


def load_neighbors(path: str | Path | None = None) -> dict[int, list[int]]:
    path = Path(path) if path else NATIONAL_DIR / "neighbors.json"
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


def main() -> None:
    build_national()


if __name__ == "__main__":
    main()
