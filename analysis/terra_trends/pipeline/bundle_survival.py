"""Write each area's closure record (Census BDS) and the scoring constants into the bundle.

Adds to `analysis/data/bundle`:

  survival.bin     float32 [area][sector][field], fields listed in counties.json
                   `survival_fields` (see bundle_scoring.SURVIVAL_FIELDS)
  counties.json    gains `survival_fields`, `survival_years` and `scoring`
  score_parity.json  expected scores for fixed requests, checked by both test suites

It only needs the existing bundle and the BDS county x sector table (~275 MB, downloaded once
to a user cache, no key), so survival can be refreshed without retraining the growth model.
`terra-trends-build-bundle` runs it as its last step.

An area made of several Census counties (for example a Virginia city merged with its county)
is the sum of its members. Government is not in BDS and stays blank, which scores as the
national survival curve.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data_prep.bds import download_bds_table, load_county_sector, sector_outcomes
from ..models.closure_survival import (
    FIRST_BDS_YEAR,
    PUBLICATION_LAG,
    closure_record,
)
from ..paths import BUNDLE_DIR
from .bundle_scoring import SURVIVAL_FIELDS, Bundle, scoring_spec, write_parity_fixture

PARITY_FILE = "score_parity.json"


def area_outcomes(sector_out: pd.DataFrame, areas: list[dict]) -> pd.DataFrame:
    """Re-key county outcomes to bundle area indexes, summing an area's member counties."""
    owner = {int(m): i for i, area in enumerate(areas) for m in area["members"]}
    rows = sector_out.assign(GeoID=sector_out["GeoID"].map(owner))
    rows = rows.dropna(subset=["GeoID"])
    rows["GeoID"] = rows["GeoID"].astype(int)
    return rows.groupby(["GeoID", "Sector", "Year"], as_index=False)[
        ["estabs", "exits_1y"]
    ].sum(min_count=1)


def survival_array(
    sector_out: pd.DataFrame, areas: list[dict], sectors: list[str]
) -> tuple[np.ndarray, list[int]]:
    """[area][sector][SURVIVAL_FIELDS] as of the latest published year, and the years pooled."""
    rows = area_outcomes(sector_out, areas)
    published = rows.dropna(subset=["exits_1y"])
    last_y = int(published["Year"].max())
    record = closure_record(rows, as_of=last_y + PUBLICATION_LAG + 1)
    latest = rows.dropna(subset=["estabs"]).sort_values("Year")
    latest = latest.groupby(["GeoID", "Sector"])["estabs"].last()

    out = np.full((len(areas), len(sectors), len(SURVIVAL_FIELDS)), np.nan, np.float32)
    sector_index = {s: i for i, s in enumerate(sectors)}
    columns = {
        "closure_ratio": record["ratio"],
        "closure_rate": record["rate"],
        "raw_closure_rate": record["raw_rate"],
        "sector_closure_rate": record["ref_rate"],
        "establishments": latest.reindex(record.index),
        "establishment_years": record["n"],
    }
    a = record.index.get_level_values("GeoID").to_numpy()
    s = record.index.get_level_values("Sector").map(sector_index)
    keep = s.notna()
    a, s = a[keep], s[keep].to_numpy(dtype=int)
    for k, name in enumerate(SURVIVAL_FIELDS):
        out[a, s, k] = columns[name].to_numpy(dtype=float)[keep]
    return out, [FIRST_BDS_YEAR, last_y]


def add_survival(
    bundle_dir: str | Path = BUNDLE_DIR, bds_dir: str | Path | None = None
) -> Path:
    root = Path(bundle_dir)
    meta = json.loads((root / "counties.json").read_text())
    download_bds_table(bds_dir)
    sector_out = sector_outcomes(
        load_county_sector(bds_dir, state_fips=None), horizons=(1,)
    )
    survival, years = survival_array(sector_out, meta["areas"], meta["sectors"])

    meta["survival_fields"] = SURVIVAL_FIELDS
    meta["survival_years"] = years
    meta["scoring"] = scoring_spec()
    survival.astype("<f4").tofile(root / "survival.bin")
    (root / "counties.json").write_text(json.dumps(meta, separators=(",", ":")))
    write_parity_fixture(root / PARITY_FILE, Bundle(root))

    covered = np.isfinite(survival[:, :, 0]).mean()
    print(
        f"Closure record for {covered:.0%} of {survival.shape[0]} areas x "
        f"{survival.shape[1]} sectors, BDS years {years[0]}-{years[1]}"
    )
    return root


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add BDS closure records and scoring constants to the data bundle"
    )
    parser.add_argument("--bundle", default=BUNDLE_DIR)
    parser.add_argument("--bds", default=None, help="Folder holding the BDS tables")
    args = parser.parse_args()
    add_survival(args.bundle, args.bds)


if __name__ == "__main__":
    main()
