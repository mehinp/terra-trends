"""Backtest: does adding per-sector adjustments to a county's past newcomer closure rate rank
county-sectors better by their actual closures?

Contenders, at each decision year D (using only data public at D):
    C  past rate alone: the county's pooled newcomer (age 1-5) closure rate (county-wide)
    S  sector-adjusted: a logistic model combining
         1. C, as log-odds
         2. the sector's own track record in the county: its past all-age closure rate divided by
            Georgia's rate for that sector (log)
         3. the five county signals for that sector
       with shared weights plus per-sector adjustments, refitted at every decision year

Outcome: county x sector closures of all establishments (BDS), over the next 1 and 3 years.
Metric: rank correlation of predicted risk with the actual closure rate, within each sector and
decision year. Data timing: QCEW/BEA signals through D-1, BDS through D-2. Every training row's
inputs are computed as of that row's own year, with the same delays.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..data_prep.bds import (
    COUNTY_AGE,
    COUNTY_SECTOR,
    NEWCOMER_AGES,
    age_group_closures,
    download_bds_table,
    load_county_age,
    load_county_sector,
    sector_outcomes,
)
from ..models.survival import build_signal_table
from ..paths import MERGED_DATA_PATH, QCEW_DATA_PATH
from .survival_backtest import BDS_LAG, signals_as_of
from .survival_fit import (
    FEATURES,
    MIN_ESTABS,
    PENALTIES,
    FittedSurvival,
    features_from_signals,
    fit,
    ranking_scores,
)

DECISION_YEARS = tuple(range(2012, 2021))
HORIZONS = (1, 3)
FIRST_TRAIN_YEAR = 2005
FIRST_BDS_YEAR = 2002
RATE_CLIP = (0.001, 0.999)  # past rates are clipped before taking log-odds
SECTOR_FEATURES = ["county_newcomer_logodds", "sector_track_record", *FEATURES]


# ----------------------------------------------------------------------------------------------
# Inputs as of a given year
# ----------------------------------------------------------------------------------------------


def _logodds(rate: pd.Series) -> pd.Series:
    r = rate.clip(*RATE_CLIP)
    return np.log(r / (1 - r))


def county_newcomer_rate(newcomer_yearly: pd.DataFrame, as_of: int) -> pd.Series:
    """Each county's pooled newcomer closure rate over BDS years published by `as_of`.

    Counties without published history get the pooled Georgia rate. Indexed by GeoID.
    """
    rows = newcomer_yearly[
        newcomer_yearly["Year"].between(FIRST_BDS_YEAR, as_of - BDS_LAG)
    ].dropna(subset=["n", "k"])
    g = rows.groupby("GeoID")
    county = g["k"].sum() / g["n"].sum()
    state = rows["k"].sum() / rows["n"].sum()
    all_counties = newcomer_yearly["GeoID"].unique()
    return county.reindex(all_counties).fillna(state)


def sector_track_record(sector_out: pd.DataFrame, as_of: int) -> pd.Series:
    """log(county-sector past all-age closure rate / Georgia rate for the sector), as of a year.

    A yearly observation pairs establishments in year Y with closures in BDS year Y+1, so it is
    published once Y + 1 <= as_of - BDS_LAG. Half a closure is added to avoid log(0).
    Indexed by (GeoID, Sector); NaN where the county-sector has no published history.
    """
    last_y = as_of - BDS_LAG - 1
    rows = sector_out[sector_out["Year"].between(FIRST_BDS_YEAR, last_y)]
    rows = rows.dropna(subset=["estabs", "exits_1y"])
    rows = rows[rows["estabs"] > 0]
    g = rows.groupby(["GeoID", "Sector"])
    n, k = g["estabs"].sum(), g["exits_1y"].sum()
    state_g = rows.groupby("Sector")
    state = state_g["exits_1y"].sum() / state_g["estabs"].sum()
    own = (k + 0.5) / (n + 1.0)
    return np.log(own / own.index.get_level_values("Sector").map(state).to_numpy())


def build_panel(
    signals: pd.DataFrame,
    sector_out: pd.DataFrame,
    newcomer_yearly: pd.DataFrame,
    years: range,
) -> pd.DataFrame:
    """One row per county x sector x year Y with every input computed as of Y, plus outcomes."""
    frames = []
    for y in years:
        rows = sector_out[sector_out["Year"] == y].copy()
        idx = pd.MultiIndex.from_frame(rows[["GeoID", "Sector"]])
        sig = signals_as_of(signals, y).reindex(idx).reset_index(drop=True)
        feats = features_from_signals(sig)
        rows = rows.reset_index(drop=True).join(feats)
        rows["past_newcomer_rate"] = rows["GeoID"].map(
            county_newcomer_rate(newcomer_yearly, y)
        )
        rows["county_newcomer_logodds"] = _logodds(rows["past_newcomer_rate"])
        rows["sector_track_record"] = (
            sector_track_record(sector_out, y).reindex(idx).to_numpy()
        )
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------------------------
# Contender S
# ----------------------------------------------------------------------------------------------


def training_rows_as_of(panel: pd.DataFrame, decision_year: int) -> pd.DataFrame:
    """Complete 1-year rows whose outcome (BDS year Y+1) is published by D."""
    rows = panel[
        panel["Year"].between(FIRST_TRAIN_YEAR, decision_year - BDS_LAG - 1)
    ].dropna(subset=[*SECTOR_FEATURES, "estabs", "exits_1y"])
    rows = rows[rows["estabs"] > 0].copy()
    rows["n"] = rows["estabs"].astype(float)
    rows["k"] = np.minimum(rows["exits_1y"].astype(float), rows["n"])
    return rows


def fit_as_of(panel: pd.DataFrame, decision_year: int) -> tuple[FittedSurvival, float]:
    """Fit S once for D: penalty chosen on the latest 2 available years, then refit on all."""
    avail = training_rows_as_of(panel, decision_year)
    years = sorted(avail["Year"].unique())
    val_years = years[-2:]
    inner = avail[avail["Year"] + 1 <= val_years[0]]
    val = avail[avail["Year"].isin(val_years)]
    choice = {
        p: ranking_scores(val, fit(inner, p, SECTOR_FEATURES).risk(val))["spearman"]
        for p in PENALTIES
    }
    best = max(choice, key=lambda p: choice[p])
    return fit(avail, best, SECTOR_FEATURES), best


def neutral_risk(model: FittedSurvival, rows: pd.DataFrame) -> np.ndarray:
    """Model risk with missing inputs treated as neutral (their training average)."""
    x = rows[model.features].astype(float).copy()
    for i, f in enumerate(model.features):
        x[f] = x[f].fillna(model.feature_mean[i])
    return model.risk(x.assign(Sector=rows["Sector"].to_numpy()))


# ----------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------


def paired_difference(df: pd.DataFrame, a: str, b: str) -> dict:
    """Mean (rho_a - rho_b) across sector-years, rho against the actual closure rate k / n."""
    d = df[df["n"] >= MIN_ESTABS].assign(rate=lambda x: x["k"] / x["n"])
    diffs = []
    for _, g in d.groupby(["Sector", "Year"]):
        if len(g) < 5 or g["rate"].nunique() < 2:
            continue
        if g[a].nunique() < 2 or g[b].nunique() < 2:
            continue
        diffs.append(
            spearmanr(g[a], g["rate"]).statistic - spearmanr(g[b], g["rate"]).statistic
        )
    arr = np.array([x for x in diffs if np.isfinite(x)])
    return {
        "mean": round(float(arr.mean()), 4),
        "se": round(float(arr.std(ddof=1) / np.sqrt(len(arr))), 4),
        "groups": len(arr),
    }


def county_sector_scores(
    bds_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """S, T and C risk for every county x sector at each decision year (data public at D).

    Returns (scored rows for all decision years, fit summaries, BDS county x sector outcomes).
    """
    for table in (COUNTY_SECTOR, COUNTY_AGE):
        download_bds_table(bds_dir, table=table)
    signals = build_signal_table(QCEW_DATA_PATH, MERGED_DATA_PATH)
    sector_out = sector_outcomes(load_county_sector(bds_dir), horizons=HORIZONS)
    newcomer_yearly = age_group_closures(load_county_age(bds_dir), NEWCOMER_AGES)
    panel = build_panel(
        signals,
        sector_out,
        newcomer_yearly,
        range(FIRST_TRAIN_YEAR, max(DECISION_YEARS) + 1),
    )

    tests, fits = [], {}
    for D in DECISION_YEARS:
        model, penalty = fit_as_of(panel, D)
        test = panel[panel["Year"] == D].copy()
        test["risk_S"] = neutral_risk(model, test)
        test["risk_C"] = test["past_newcomer_rate"]
        # T: the sector's own track record alone; missing history = Georgia average (log ratio 0)
        test["has_track_record"] = test["sector_track_record"].notna()
        test["risk_T"] = test["sector_track_record"].fillna(0.0)
        tests.append(test)
        train = training_rows_as_of(panel, D)
        fits[str(D)] = {
            "penalty": penalty,
            "train_years": [int(train["Year"].min()), int(train["Year"].max())],
            "train_rows": len(train),
            "converged": model.extra["converged"],
        }
        if D == max(DECISION_YEARS):
            fits["latest_shared_weights_per_unit"] = model.weights_raw_units()["shared"]
    return pd.concat(tests, ignore_index=True), fits, sector_out


def run(bds_dir: str | Path | None = None) -> dict:
    all_tests, fits, _ = county_sector_scores(bds_dir)
    report: dict = {"fits": fits, "horizons": {}}
    for h in HORIZONS:
        rows = all_tests.dropna(subset=["estabs", f"exits_{h}y"])
        rows = rows[rows["estabs"] > 0].copy()
        rows["n"] = rows["estabs"].astype(float)
        rows["k"] = np.minimum(rows[f"exits_{h}y"].astype(float), rows["n"])
        report["horizons"][f"{h}y"] = {
            "decision_years": sorted(int(y) for y in rows["Year"].unique()),
            "rows_scored": int((rows["n"] >= MIN_ESTABS).sum()),
            "S_sector_adjusted": ranking_scores(rows, rows["risk_S"].to_numpy()),
            "C_past_rate_alone": ranking_scores(rows, rows["risk_C"].to_numpy()),
            "S_minus_C": paired_difference(rows, "risk_S", "risk_C"),
            "by_decision_year": {
                str(y): {
                    "S": ranking_scores(g, g["risk_S"].to_numpy())["spearman"],
                    "C": ranking_scores(g, g["risk_C"].to_numpy())["spearman"],
                }
                for y, g in rows.groupby("Year")
            },
            "S_vs_T": compare_with_track_record(rows),
        }
    report["verdict"] = verdict(report["horizons"])
    return report


# ----------------------------------------------------------------------------------------------
# S versus T (track record alone)
# ----------------------------------------------------------------------------------------------

SLICES = {
    "all_rows": lambda r: r,
    "with_track_record": lambda r: r[r["has_track_record"]],
    "without_track_record": lambda r: r[~r["has_track_record"]],
}


def compare_with_track_record(rows: pd.DataFrame) -> dict:
    """S and T on each slice, the S - T head-to-head, and the year-by-year breakdown.

    T cannot rank rows without a track record (they all tie), so that slice reports S alone.
    """
    out = {}
    for name, pick in SLICES.items():
        part = pick(rows)
        entry = {
            "rows_scored": int((part["n"] >= MIN_ESTABS).sum()),
            "S": ranking_scores(part, part["risk_S"].to_numpy()),
        }
        if name != "without_track_record":
            entry["T"] = ranking_scores(part, part["risk_T"].to_numpy())
            entry["S_minus_T"] = paired_difference(part, "risk_S", "risk_T")
        out[name] = entry
    by_year = {
        str(y): {
            "S": ranking_scores(g, g["risk_S"].to_numpy())["spearman"],
            "T": ranking_scores(g, g["risk_T"].to_numpy())["spearman"],
        }
        for y, g in rows.groupby("Year")
    }
    out["by_decision_year"] = by_year
    out["years_S_beats_T"] = sum(v["S"] > v["T"] for v in by_year.values())
    return out


def verdict(horizons: dict) -> dict:
    """The pre-registered decision: S - T on all rows, 3-year, against +/- 2 standard errors."""

    def call(d: dict) -> str:
        if d["mean"] > 2 * d["se"]:
            return "S better"
        if d["mean"] < -2 * d["se"]:
            return "T better"
        return "tie"

    return {
        h: call(r["S_vs_T"]["all_rows"]["S_minus_T"])
        for h, r in horizons.items()
        if "S_vs_T" in r
    } | {"primary": "3y"}


def main():
    parser = argparse.ArgumentParser(
        description="Backtest sector-adjusted survival vs the county's past newcomer rate"
    )
    parser.add_argument("--bds", default=None, help="Folder holding the BDS tables")
    parser.add_argument("--out", default="sector_survival_backtest_report.json")
    args = parser.parse_args()
    report = run(args.bds)
    Path(args.out).write_text(json.dumps(report, indent=2))
    for h, r in report["horizons"].items():
        print(f"\n=== {h} all-age closures, decision years {r['decision_years']}")
        for name in ("S_sector_adjusted", "C_past_rate_alone"):
            s = r[name]
            print(
                f"  {name:18} spearman {s['spearman']:+.3f} (se {s['spearman_se']:.3f})  "
                f"riskiest 20% close {s['riskiest_fifth_closure_rate']:.3f}  "
                f"safest 20% close {s['safest_fifth_closure_rate']:.3f}"
            )
        d = r["S_minus_C"]
        print(f"  S minus C: {d['mean']:+.4f} (se {d['se']:.4f}, {d['groups']} groups)")
        print(
            "  by year: "
            + "  ".join(
                f"{y} S{v['S']:+.2f}/C{v['C']:+.2f}"
                for y, v in r["by_decision_year"].items()
            )
        )
        t = r["S_vs_T"]
        print(f"  --- S vs T (track record alone), {h}")
        for name in SLICES:
            e = t[name]
            line = (
                f"    {name:22} rows {e['rows_scored']:5}  S {e['S']['spearman']:+.3f}"
            )
            if "T" in e:
                d = e["S_minus_T"]
                line += (
                    f"  T {e['T']['spearman']:+.3f}  S-T {d['mean']:+.4f} "
                    f"(se {d['se']:.4f}, {d['groups']} groups)"
                )
            print(line)
        print(
            f"    years S beats T: {t['years_S_beats_T']} of {len(t['by_decision_year'])}"
        )
    print(f"\nVerdict (pre-registered, 3y primary): {report['verdict']}")
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
