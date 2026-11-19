"""National backtest of the closure-record survival model (`models/closure_survival.py`).

Felix Li's Georgia backtests found that a county-sector's own past closure rate ("T") ranks
counties far better than the hand-set survival formula, and about as well as a fitted regression.
The product is national, so this repeats the test on every US county and settles three settings:

    prior strength   how hard a small county's rate is pulled toward the sector's national rate
    history window   how many published years are pooled
    risk exponent    how much of the past ratio carries into future closures (calibration)

Method, at each decision year D (data public at D: BDS through D - 2):
    score  each county-sector's relative closure risk from `closure_record(..., as_of=D)`
    truth  the share of its year-D establishments that closed over the next 1 and 3 years
    metric rank correlation within each sector and year (`ranking_scores`)

Settings are chosen on validation decision years and reported on later test years, which play no
part in the choice. "Nondurable goods manufacturing" is dropped because it shares a NAICS code
with durable manufacturing and would be counted twice.
"""

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..data_prep.bds import download_bds_table, load_county_sector, sector_outcomes
from ..models.closure_survival import PUBLICATION_LAG, closure_record

VALIDATION_YEARS = (2012, 2013, 2014)
TEST_YEARS = (2015, 2016, 2017, 2018, 2019, 2020)
HORIZONS = (1, 3)
PRIMARY_HORIZON = 3
PRIOR_STRENGTHS = (1.0, 10.0, 25.0, 50.0, 100.0, 200.0)
HISTORY_WINDOWS: tuple[int | None, ...] = (None, 10, 5, 3)
DUPLICATE_SECTORS = ("Nondurable goods manufacturing",)
CALIBRATION_BINS = 20
MIN_ESTABS = 10  # cells smaller than this are too noisy to rank on


def ranking_scores(df: pd.DataFrame, score: np.ndarray) -> dict:
    """How well `score` orders counties by actual closure rate within each sector and year.

    spearman: mean rank correlation across sector-years (weighted by counties), with its standard
    error across sector-years. riskiest_fifth / safest_fifth: pooled actual closure rate of the
    counties each score puts in its top and bottom 20% within a sector-year.
    (Carried over from Felix Li's survival_fit.py.)
    """
    d = df.assign(score=score, rate=df["k"] / df["n"])
    d = d[(d["n"] >= MIN_ESTABS) & np.isfinite(d["score"])]
    rhos, sizes, top_k, top_n, bot_k, bot_n = [], [], 0.0, 0.0, 0.0, 0.0
    for _, g in d.groupby(["Sector", "Year"]):
        if len(g) < 5 or g["score"].nunique() < 2:
            continue
        rho = float(cast(float, spearmanr(g["score"], g["rate"])[0]))
        if np.isfinite(rho):
            rhos.append(rho)
            sizes.append(len(g))
        q = g["score"].rank(pct=True, method="first")
        top, bot = g[q > 0.8], g[q <= 0.2]
        top_k += top["k"].sum()
        top_n += top["n"].sum()
        bot_k += bot["k"].sum()
        bot_n += bot["n"].sum()
    rhos_a, w = np.array(rhos), np.array(sizes, float)
    mean = float((rhos_a * w).sum() / w.sum()) if len(rhos_a) else float("nan")
    se = (
        float(rhos_a.std(ddof=1) / np.sqrt(len(rhos_a)))
        if len(rhos_a) > 1
        else float("nan")
    )
    return {
        "spearman": round(mean, 4),
        "spearman_se": round(se, 4),
        "sector_years": len(rhos_a),
        "counties": int(w.sum()),
        "riskiest_fifth_closure_rate": round(top_k / top_n, 4) if top_n else None,
        "safest_fifth_closure_rate": round(bot_k / bot_n, 4) if bot_n else None,
    }


def outcomes(bds_dir: str | Path | None = None, state_fips: str | None = None):
    """BDS county x sector closures for every state (or one), in our sector names."""
    download_bds_table(bds_dir)
    bds = load_county_sector(bds_dir, state_fips=state_fips)
    out = sector_outcomes(bds, horizons=HORIZONS)
    return out[~out["Sector"].isin(DUPLICATE_SECTORS)].reset_index(drop=True)


def scored_rows(
    sector_out: pd.DataFrame,
    decision_year: int,
    prior_strength: float,
    history_years: int | None,
) -> pd.DataFrame:
    """Year-D county-sectors with the risk known at D and a state-only reference risk."""
    rows = sector_out[sector_out["Year"] == decision_year].copy()
    record = closure_record(sector_out, decision_year, prior_strength, history_years)
    idx = pd.MultiIndex.from_frame(rows[["GeoID", "Sector"]])
    rows["ratio"] = record["ratio"].reindex(idx).to_numpy()
    rows["has_record"] = rows["ratio"].notna()
    rows["ratio"] = rows["ratio"].fillna(1.0)

    # Reference with no county information: the sector's past rate in the county's state.
    last_y = decision_year - PUBLICATION_LAG - 1
    past = sector_out[sector_out["Year"] <= last_y].dropna(
        subset=["estabs", "exits_1y"]
    )
    past = past.assign(state=past["GeoID"] // 1000)
    g = past.groupby(["state", "Sector"])[["estabs", "exits_1y"]].sum()
    state_rate = g["exits_1y"] / g["estabs"]
    key = pd.MultiIndex.from_arrays([rows["GeoID"] // 1000, rows["Sector"]])
    rows["state_rate"] = state_rate.reindex(key).to_numpy()
    return rows


def with_outcome(rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
    r = rows.dropna(subset=["estabs", f"exits_{horizon}y"])
    r = r[r["estabs"] > 0].copy()
    r["n"] = r["estabs"].astype(float)
    r["k"] = np.minimum(r[f"exits_{horizon}y"].astype(float), r["n"])
    return r


def rank_quality(
    sector_out: pd.DataFrame,
    years: tuple[int, ...],
    prior_strength: float,
    history_years: int | None,
    horizon: int,
    column: str = "ratio",
) -> dict:
    rows = pd.concat(
        with_outcome(scored_rows(sector_out, d, prior_strength, history_years), horizon)
        for d in years
    )
    return ranking_scores(rows, rows[column].to_numpy())


def choose_settings(sector_out: pd.DataFrame) -> tuple[float, int | None, list[dict]]:
    """Grid-search prior strength and history window on the validation years (3-year closures)."""
    grid = []
    for window in HISTORY_WINDOWS:
        for prior in PRIOR_STRENGTHS:
            s = rank_quality(
                sector_out, VALIDATION_YEARS, prior, window, PRIMARY_HORIZON
            )
            grid.append(
                {
                    "prior_strength": prior,
                    "history_years": window,
                    "spearman": s["spearman"],
                }
            )
    best = max(grid, key=lambda g: g["spearman"])
    return best["prior_strength"], best["history_years"], grid


def _relative_hazard(rows: pd.DataFrame) -> pd.DataFrame:
    """Bins of predicted ratio with the actual closure hazard relative to the sector-year's."""
    r = rows[rows["n"] >= MIN_ESTABS].copy()
    g = r.groupby(["Sector", "Year"])
    r["expected_k"] = r["n"] * (g["k"].transform("sum") / g["n"].transform("sum"))
    r["bin"] = pd.qcut(r["ratio"], CALIBRATION_BINS, labels=False, duplicates="drop")
    b = r.groupby("bin").agg(
        ratio=("ratio", "mean"),
        n=("n", "sum"),
        k=("k", "sum"),
        expected_k=("expected_k", "sum"),
    )
    actual = (b["k"] / b["n"]).clip(upper=0.999)
    expected = (b["expected_k"] / b["n"]).clip(upper=0.999)
    b["actual_relative_hazard"] = np.log1p(-actual) / np.log1p(-expected)
    b["actual_rate"], b["sector_rate"] = actual, expected
    return b.reset_index(drop=True)


def fit_exponent(rows: pd.DataFrame) -> float:
    """Slope of log(actual relative hazard) on log(predicted ratio), weighted by establishments."""
    b = _relative_hazard(rows)
    x, y, w = np.log(b["ratio"]), np.log(b["actual_relative_hazard"]), b["n"]
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    return float((w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum())


def calibration_table(
    rows: pd.DataFrame, exponent: float, groups: int = 5
) -> list[dict]:
    """Predicted against actual closure share, by fifths of predicted risk."""
    r = rows[rows["n"] >= MIN_ESTABS].copy()
    g = r.groupby(["Sector", "Year"])
    sector_rate = (g["k"].transform("sum") / g["n"].transform("sum")).clip(upper=0.999)
    r["predicted"] = 1.0 - (1.0 - sector_rate) ** (r["ratio"] ** exponent)
    r["fifth"] = pd.qcut(r["ratio"], groups, labels=False, duplicates="drop")
    out = []
    for position, (_, part) in enumerate(r.groupby("fifth")):
        out.append(
            {
                "fifth": position + 1,
                "mean_ratio": round(float(part["ratio"].mean()), 3),
                "predicted_closure_share": round(
                    float((part["predicted"] * part["n"]).sum() / part["n"].sum()), 4
                ),
                "actual_closure_share": round(
                    float(part["k"].sum() / part["n"].sum()), 4
                ),
                "county_sectors": len(part),
            }
        )
    return out


def run(bds_dir: str | Path | None = None, state_fips: str | None = None) -> dict:
    sector_out = outcomes(bds_dir, state_fips)
    prior, window, grid = choose_settings(sector_out)

    def rows_for(years, horizon, p=prior, w=window):
        return pd.concat(
            with_outcome(scored_rows(sector_out, d, p, w), horizon) for d in years
        )

    exponents = {
        f"{h}y": round(fit_exponent(rows_for(VALIDATION_YEARS, h)), 3) for h in HORIZONS
    }
    report: dict = {
        "scope": "all states" if state_fips is None else f"state {state_fips}",
        "chosen": {
            "prior_strength": prior,
            "history_years": window,
            "risk_exponent_by_horizon": exponents,
        },
        "validation_grid": grid,
        "test": {},
    }
    for h in HORIZONS:
        rows = rows_for(TEST_YEARS, h)
        unshrunk = rows_for(TEST_YEARS, h, 1.0, None)
        report["test"][f"{h}y"] = {
            "decision_years": sorted(int(y) for y in rows["Year"].unique()),
            "chosen_settings": ranking_scores(rows, rows["ratio"].to_numpy()),
            "unshrunk_all_history": ranking_scores(
                unshrunk, unshrunk["ratio"].to_numpy()
            ),
            "state_rate_only": ranking_scores(rows, rows["state_rate"].to_numpy()),
            "share_with_record": round(float(rows["has_record"].mean()), 4),
            "by_decision_year": {
                str(y): ranking_scores(g, g["ratio"].to_numpy())["spearman"]
                for y, g in rows.groupby("Year")
            },
            "calibration": calibration_table(rows, exponents[f"{h}y"]),
        }
    return report


def main():
    parser = argparse.ArgumentParser(
        description="National backtest of the closure-record survival model"
    )
    parser.add_argument("--bds", default=None, help="Folder holding the BDS tables")
    parser.add_argument(
        "--state", default=None, help="State FIPS (default: all states)"
    )
    parser.add_argument("--out", default="closure_backtest_report.json")
    args = parser.parse_args()
    report = run(args.bds, args.state)
    Path(args.out).write_text(json.dumps(report, indent=2))
    c = report["chosen"]
    print(f"Scope: {report['scope']}")
    print(
        f"Chosen on {VALIDATION_YEARS}: prior strength {c['prior_strength']}, "
        f"history {c['history_years'] or 'all'} years, exponents {c['risk_exponent_by_horizon']}"
    )
    for h, r in report["test"].items():
        print(f"\n=== {h} closures, test decision years {r['decision_years']}")
        for name in ("chosen_settings", "unshrunk_all_history", "state_rate_only"):
            s = r[name]
            print(
                f"  {name:22} spearman {s['spearman']:+.3f} (se {s['spearman_se']:.3f})  "
                f"riskiest 20% close {s['riskiest_fifth_closure_rate']}  "
                f"safest 20% close {s['safest_fifth_closure_rate']}"
            )
        print(
            "  by year: "
            + "  ".join(f"{y} {v:+.2f}" for y, v in r["by_decision_year"].items())
        )
        print(
            "  calibration (fifths of predicted risk): predicted -> actual closure share"
        )
        for row in r["calibration"]:
            print(
                f"    {row['fifth']}: ratio {row['mean_ratio']:.2f}  "
                f"{row['predicted_closure_share']:.3f} -> {row['actual_closure_share']:.3f}"
            )
    print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
