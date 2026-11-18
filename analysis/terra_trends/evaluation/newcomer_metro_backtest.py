"""Newcomer test: do county-level survival measures rank metro areas by how their newcomers fare?

BDS does not publish county x sector x establishment age, but it does publish metro area x sector x
age. So county-sector predictions are averaged up to each metro (weighted by the sector's
establishment counts published by D-2) and compared with the metro-sector's actual newcomer
(age 1-5) closure rate over the next 1 and 3 years.

Contenders, built at each decision year D with data public at D (see sector_survival_backtest):
    S  sector-adjusted model (trained on ALL-AGE closures, never on newcomers - no public
       county x sector x newcomer data exists to train it on)
    T  the sector's own all-age track record in the county
    C  the county's newcomer history, all sectors combined
    M  reference: the metro-sector's own past newcomer closure rate (BDS through D-2)

Scope: the 12 metros entirely inside Georgia (60 counties); metros crossing a state line are
excluded. Metro outcomes come from the BDS 2022 release because the 2023 release's metro file is
truncated partway through 2021. "Nondurable goods manufacturing" is dropped because it maps to the
same NAICS code as durable manufacturing, so its outcome would be counted twice.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data_prep.bds import (
    MSA_SECTOR_AGE,
    download_bds_table,
    load_msa_sector_age,
    metro_sector_newcomers,
)
from ..data_prep.metros import download_crosswalk, single_state_metros
from .sector_survival_backtest import (
    BDS_LAG,
    DECISION_YEARS,
    FIRST_BDS_YEAR,
    HORIZONS,
    county_sector_scores,
    paired_difference,
)
from .survival_fit import ranking_scores

MSA_RELEASE = 2022
DROP_SECTORS = {"Nondurable goods manufacturing"}
CONTENDERS = ("S", "T", "C", "M")
PAIRS = (("S", "T"), ("T", "C"), ("S", "C"), ("M", "S"), ("M", "T"), ("M", "C"))


# ----------------------------------------------------------------------------------------------
# Metro-level pieces
# ----------------------------------------------------------------------------------------------


def county_weights(sector_out: pd.DataFrame, decision_year: int) -> pd.Series:
    """Each county-sector's establishment count in year D-2 (published by D), indexed (GeoID, Sector)."""
    rows = sector_out[sector_out["Year"] == decision_year - BDS_LAG]
    return rows.set_index(["GeoID", "Sector"])["estabs"].fillna(0.0)


def aggregate_to_metro(
    scores: pd.DataFrame, county_to_msa: pd.Series, weights: pd.Series
) -> pd.DataFrame:
    """Establishment-weighted average of each risk column per (msa, Sector).

    `scores` holds one decision year's county-sector rows with risk_S, risk_T, risk_C. A metro-
    sector whose counties all have zero weight falls back to an unweighted average.
    """
    df = scores[scores["GeoID"].isin(county_to_msa.index)].copy()
    df["msa"] = df["GeoID"].map(county_to_msa)
    idx = pd.MultiIndex.from_frame(df[["GeoID", "Sector"]])
    df["w"] = weights.reindex(idx).fillna(0.0).to_numpy()
    out = []
    for (msa, sector), g in df.groupby(["msa", "Sector"]):
        w = g["w"].to_numpy()
        w = w if w.sum() > 0 else np.ones(len(g))
        row = {"msa": msa, "Sector": sector}
        for c in ("S", "T", "C"):
            vals = g[f"risk_{c}"].to_numpy(float)
            ok = np.isfinite(vals)
            row[f"risk_{c}"] = (
                float(np.average(vals[ok], weights=w[ok]))
                if ok.any() and w[ok].sum() > 0
                else np.nan
            )
        out.append(row)
    return pd.DataFrame(out)


def metro_outcomes(
    yearly: pd.DataFrame, decision_year: int, horizon: int
) -> pd.DataFrame:
    """Newcomer closures per (msa, Sector) over BDS years D+1..D+h: columns msa, Sector, n, k.

    Only metro-sectors with every year in the window published are kept.
    """
    first, last = decision_year + 1, decision_year + horizon
    rows = yearly[yearly["Year"].between(first, last)].dropna(subset=["n", "k"])
    g = rows.groupby(["msa", "Sector"])
    out = pd.DataFrame(
        {"n": g["n"].sum(), "k": g["k"].sum(), "years": g["Year"].nunique()}
    )
    out = out[out["years"] == horizon].drop(columns="years").reset_index()
    return out


def metro_past_rate(yearly: pd.DataFrame, decision_year: int) -> pd.Series:
    """M: each metro-sector's pooled newcomer closure rate over BDS years published by D.

    Metro-sectors without history get that sector's pooled rate across the metros (neutral).
    Indexed by (msa, Sector).
    """
    rows = yearly[
        yearly["Year"].between(FIRST_BDS_YEAR, decision_year - BDS_LAG)
    ].dropna(subset=["n", "k"])
    g = rows.groupby(["msa", "Sector"])
    own = g["k"].sum() / g["n"].sum()
    sector = rows.groupby("Sector")["k"].sum() / rows.groupby("Sector")["n"].sum()
    full = pd.MultiIndex.from_product(
        [yearly["msa"].unique(), yearly["Sector"].unique()], names=["msa", "Sector"]
    )
    own = own.reindex(full)
    fill = own.index.get_level_values("Sector").map(sector).to_numpy()
    return own.fillna(pd.Series(fill, index=own.index))


# ----------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------


def build_rows(bds_dir: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """One row per metro x sector x decision year x horizon with the four contenders' risk."""
    download_bds_table(bds_dir, release=MSA_RELEASE, table=MSA_SECTOR_AGE)
    download_crosswalk()
    metros = single_state_metros()
    county_to_msa = metros.drop_duplicates("GeoID").set_index("GeoID")["msa"]
    yearly = metro_sector_newcomers(
        load_msa_sector_age(
            metros["msa"].unique().tolist(), bds_dir, release=MSA_RELEASE
        )
    )
    yearly = yearly[~yearly["Sector"].isin(DROP_SECTORS)]
    scores, fits, sector_out = county_sector_scores(bds_dir)

    frames = []
    for D in DECISION_YEARS:
        agg = aggregate_to_metro(
            scores[scores["Year"] == D], county_to_msa, county_weights(sector_out, D)
        )
        past = metro_past_rate(yearly, D)
        agg["risk_M"] = (
            pd.MultiIndex.from_frame(agg[["msa", "Sector"]])
            .map(past.to_dict())
            .to_numpy()
        )
        for h in HORIZONS:
            out = metro_outcomes(yearly, D, h)
            rows = agg.merge(out, on=["msa", "Sector"], how="inner")
            rows = rows.dropna(subset=[f"risk_{c}" for c in CONTENDERS])
            rows = rows[rows["n"] > 0].assign(Year=D, horizon=h)
            frames.append(rows)
    info = {
        "metros": int(metros["msa"].nunique()),
        "counties": int(metros["GeoID"].nunique()),
        "metro_titles": sorted(metros["title"].unique().tolist()),
        "msa_release": MSA_RELEASE,
        "fits": fits,
    }
    return pd.concat(frames, ignore_index=True), info


def verdict(diff: dict) -> str:
    if diff["mean"] > 2 * diff["se"]:
        return "first better"
    if diff["mean"] < -2 * diff["se"]:
        return "second better"
    return "tie"


def evaluate(rows: pd.DataFrame) -> dict:
    report: dict = {}
    for h in HORIZONS:
        part = rows[rows["horizon"] == h].copy()
        part["k"] = np.minimum(part["k"], part["n"])
        entry: dict = {
            "decision_years": sorted(int(y) for y in part["Year"].unique()),
            "sectors": sorted(part["Sector"].unique().tolist()),
            "contenders": {
                c: ranking_scores(part, part[f"risk_{c}"].to_numpy())
                for c in CONTENDERS
            },
            "head_to_head": {},
            "by_decision_year": {
                str(y): {
                    c: ranking_scores(g, g[f"risk_{c}"].to_numpy())["spearman"]
                    for c in CONTENDERS
                }
                for y, g in part.groupby("Year")
            },
        }
        for a, b in PAIRS:
            d = paired_difference(part, f"risk_{a}", f"risk_{b}")
            entry["head_to_head"][f"{a} minus {b}"] = {**d, "verdict": verdict(d)}
        by_year = entry["by_decision_year"]
        entry["years_won"] = {
            "S over T": sum(v["S"] > v["T"] for v in by_year.values()),
            "T over C": sum(v["T"] > v["C"] for v in by_year.values()),
            "of": len(by_year),
        }
        report[f"{h}y"] = entry
    return report


def run(bds_dir: str | Path | None = None) -> dict:
    rows, info = build_rows(bds_dir)
    report = evaluate(rows)
    report["info"] = info
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Newcomer test: county survival measures vs metro x sector newcomer closures"
    )
    parser.add_argument("--bds", default=None, help="Folder holding the BDS tables")
    parser.add_argument("--out", default="newcomer_metro_backtest_report.json")
    args = parser.parse_args()
    report = run(args.bds)
    Path(args.out).write_text(json.dumps(report, indent=2))
    info = report["info"]
    print(f"{info['metros']} Georgia-only metros, {info['counties']} counties")
    for h in (f"{h}y" for h in HORIZONS):
        r = report[h]
        print(f"\n=== {h} newcomer closures, decision years {r['decision_years']}")
        for c, s in r["contenders"].items():
            print(
                f"  {c}  spearman {s['spearman']:+.3f} (se {s['spearman_se']:.3f}, "
                f"{s['sector_years']} sector-years)"
            )
        for k, d in r["head_to_head"].items():
            print(
                f"  {k:10} {d['mean']:+.4f} (se {d['se']:.4f}, {d['groups']} groups)  "
                f"{d['verdict']}"
            )
        print(f"  years won: {r['years_won']}")
    print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
