"""Survival backtest: replay county rankings at past decision years with only the data public then.

At each decision year D, every contender ranks the county-sectors of Georgia by

    score = growth x survival

where growth is identical for all contenders (each county-sector's recent actual wage growth), so
any difference in ranking quality comes from survival alone. The rankings are then compared with
what happened over the next three years:

    actual value = actual wage growth D -> D+3  x  actual 3-year newcomer survival (BDS, D+1..D+3)

Contenders
    A  current hand-set survival model (the product's formula)
    B  survival from weights fitted on newcomer closures, refitted at every decision year
    C  the county's own past newcomer closure rate
    D  no county information: the Georgia-wide newcomer rate for every county

Data timing at decision year D: QCEW, income and population through D-1; BDS closures through D-2.
"Newcomers" are establishments aged 1-5 (BDS publishes them per county, all sectors combined).
The metric is rank correlation (Spearman) within each sector and decision year.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..data_prep.bds import (
    COUNTY_AGE,
    NEWCOMER_AGES,
    age_group_closures,
    download_bds_table,
    forward_closures,
    load_county_age,
)
from ..models.survival import SurvivalModel, build_signal_table
from ..paths import MERGED_DATA_PATH, QCEW_DATA_PATH
from .survival_fit import (
    FEATURES,
    PENALTIES,
    FittedSurvival,
    build_newcomer_dataset,
    features_from_signals,
    fit,
    ranking_scores,
)

DECISION_YEARS = (2012, 2013, 2014, 2016, 2017, 2019, 2020)  # 2015, 2018 need QCEW 2018
HORIZON = 3
QCEW_LAG = 1  # QCEW, income and population for year t are public by t + 1
BDS_LAG = 2  # BDS closures for year t are public by t + 2
FIRST_TRAIN_YEAR = 2005
GROWTH_CAP = 0.30  # recent annual wage growth is capped at +/-30%
BUSINESS_AGE, EMPLOYEES = 5, 8  # business profile used for the hand-set model
MIN_NEWCOMERS = 10  # realised newcomer exposure below this is too noisy to score
STATE_RATE_YEARS = 3  # published years pooled into the Georgia-wide newcomer rate
CONTENDERS = ("A_hand_set", "B_fitted", "C_past_rate", "D_no_county_info")


# ----------------------------------------------------------------------------------------------
# Growth: one number shared by every contender
# ----------------------------------------------------------------------------------------------


def wage_panel(qcew_path: str | Path = QCEW_DATA_PATH) -> pd.DataFrame:
    """County x sector x year total wages (statewide 'unknown county' rows dropped)."""
    q = pd.read_csv(qcew_path)
    q = q[q["GeoID"] != 13999]
    return q[["GeoID", "County", "Sector", "Year", "total_wages"]].copy()


def _wide(wages: pd.DataFrame) -> pd.DataFrame:
    w = wages.pivot_table(
        index=["GeoID", "Sector"], columns="Year", values="total_wages", aggfunc="first"
    )
    return w.where(w > 0)


def recent_growth(wages: pd.DataFrame, as_of: int) -> pd.Series:
    """3-year growth multiplier from each county-sector's latest 3-year wage change up to `as_of`.

    Uses the latest year L <= as_of for which wages exist in both L and L-3, annualises, caps at
    +/-GROWTH_CAP per year and compounds over HORIZON years. Indexed by (GeoID, Sector).
    """
    w = _wide(wages)
    out = pd.Series(np.nan, index=w.index)
    for end in sorted((y for y in w.columns if y <= as_of), reverse=True):
        start = end - 3
        if start not in w.columns:
            continue
        annual = (w[end] / w[start]) ** (1 / 3) - 1
        out = out.fillna(annual)
    annual = out.clip(-GROWTH_CAP, GROWTH_CAP)
    return (1 + annual) ** HORIZON


def realised_growth(wages: pd.DataFrame, decision_year: int) -> pd.Series:
    """Actual wage growth multiplier from D to D+HORIZON, indexed by (GeoID, Sector)."""
    w = _wide(wages)
    end = decision_year + HORIZON
    if decision_year not in w.columns or end not in w.columns:
        return pd.Series(np.nan, index=w.index)
    return w[end] / w[decision_year]


# ----------------------------------------------------------------------------------------------
# Newcomer survival from BDS
# ----------------------------------------------------------------------------------------------


def _pooled(yearly: pd.DataFrame, first: int, last: int) -> pd.Series:
    """Pooled closure rate per county over BDS years first..last (inclusive)."""
    rows = yearly[yearly["Year"].between(first, last)].dropna(subset=["n", "k"])
    g = rows.groupby("GeoID")
    return g["k"].sum() / g["n"].sum()


def state_newcomer_rate(yearly: pd.DataFrame, decision_year: int) -> float:
    """Georgia-wide annual newcomer closure rate over the latest published BDS years."""
    last = decision_year - BDS_LAG
    rows = yearly[yearly["Year"].between(last - STATE_RATE_YEARS + 1, last)]
    rows = rows.dropna(subset=["n", "k"])
    return float(rows["k"].sum() / rows["n"].sum())


def past_newcomer_rate(yearly: pd.DataFrame, decision_year: int) -> pd.Series:
    """Each county's pooled annual newcomer closure rate over all BDS years published by D."""
    return _pooled(yearly, 2002, decision_year - BDS_LAG)


def realised_newcomer_survival(yearly: pd.DataFrame, decision_year: int) -> pd.Series:
    """Actual 3-year newcomer survival per county from BDS years D+1..D+HORIZON.

    Survival = (1 - pooled annual closure rate) ** HORIZON. NaN unless every year is published and
    the pooled exposure reaches MIN_NEWCOMERS.
    """
    first, last = decision_year + 1, decision_year + HORIZON
    rows = yearly[yearly["Year"].between(first, last)].dropna(subset=["n", "k"])
    g = rows.groupby("GeoID")
    complete = g["Year"].nunique() == HORIZON
    n, k = g["n"].sum(), g["k"].sum()
    rate = (k / n).where(complete & (n >= MIN_NEWCOMERS))
    return (1 - rate) ** HORIZON


# ----------------------------------------------------------------------------------------------
# Contender B: weights fitted on newcomer closures published by D
# ----------------------------------------------------------------------------------------------


def training_rows_as_of(data: pd.DataFrame, decision_year: int) -> pd.DataFrame:
    """1-year newcomer rows whose outcome (BDS year Year+1) is published by D."""
    published = data["Year"] + 1 <= decision_year - BDS_LAG
    return data[published & (data["Year"] >= FIRST_TRAIN_YEAR)]


def fit_as_of(data: pd.DataFrame, decision_year: int) -> tuple[FittedSurvival, float]:
    """Fit B once for decision year D: penalty chosen on the latest 2 available years, then refit.

    The validation years' outcomes are kept out of the inner fit used to choose the penalty.
    """
    avail = training_rows_as_of(data, decision_year)
    years = sorted(avail["Year"].unique())
    val_years = years[-2:]
    inner = avail[avail["Year"] + 1 <= val_years[0]]
    val = avail[avail["Year"].isin(val_years)]
    choice = {
        p: ranking_scores(val, fit(inner, p).risk(val))["spearman"] for p in PENALTIES
    }
    best = max(choice, key=lambda p: choice[p])
    return fit(avail, best), best


def neutral_risk(model: FittedSurvival, features: pd.DataFrame) -> np.ndarray:
    """Model risk with missing signals treated as neutral (the training average)."""
    x = features[FEATURES].astype(float).copy()
    for i, f in enumerate(FEATURES):
        x[f] = x[f].fillna(model.feature_mean[i])
    frame = x.assign(Sector=features["Sector"].to_numpy())
    return model.risk(frame)


def signals_as_of(signals: pd.DataFrame, decision_year: int) -> pd.DataFrame:
    """Each county-sector's latest signal row with Year <= D - QCEW_LAG (as the product does)."""
    rows = signals[signals["Year"] <= decision_year - QCEW_LAG]
    rows = rows.sort_values("Year").groupby(["GeoID", "Sector"]).tail(1)
    return rows.set_index(["GeoID", "Sector"])


# ----------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------


def group_spearman(df: pd.DataFrame, score: str, target: str) -> dict:
    """Mean within-(Sector, decision year) rank correlation, weighted by rows, with its SE."""
    rhos, sizes = [], []
    for _, g in df.dropna(subset=[score, target]).groupby(["Sector", "decision_year"]):
        if len(g) < 5 or g[score].nunique() < 2 or g[target].nunique() < 2:
            continue
        rho = spearmanr(g[score], g[target]).statistic
        if np.isfinite(rho):
            rhos.append(rho)
            sizes.append(len(g))
    if not rhos:
        return {"spearman": None, "se": None, "groups": 0, "rows": 0}
    r, w = np.array(rhos), np.array(sizes, float)
    se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else None
    return {
        "spearman": round(float((r * w).sum() / w.sum()), 4),
        "se": round(se, 4) if se is not None else None,
        "groups": len(r),
        "rows": int(w.sum()),
    }


def paired_difference(df: pd.DataFrame, a: str, b: str, target: str) -> dict:
    """Mean of (rho_a - rho_b) across sector-years where both are defined, with its SE."""
    diffs = []
    for _, g in df.dropna(subset=[a, b, target]).groupby(["Sector", "decision_year"]):
        if len(g) < 5 or g[target].nunique() < 2:
            continue
        ra = spearmanr(g[a], g[target]).statistic if g[a].nunique() > 1 else np.nan
        rb = spearmanr(g[b], g[target]).statistic if g[b].nunique() > 1 else np.nan
        if np.isfinite(ra) and np.isfinite(rb):
            diffs.append(ra - rb)
    d = np.array(diffs)
    if len(d) < 2:
        return {"mean": None, "se": None, "groups": len(d)}
    return {
        "mean": round(float(d.mean()), 4),
        "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
        "groups": len(d),
    }


# ----------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------


def build_rows(
    bds_dir: str | Path | None = None,
    qcew_path: str | Path = QCEW_DATA_PATH,
    merged_path: str | Path = MERGED_DATA_PATH,
    decision_years: tuple[int, ...] = DECISION_YEARS,
) -> tuple[pd.DataFrame, dict]:
    """One row per county x sector x decision year with every contender's survival and score."""
    download_bds_table(bds_dir, table=COUNTY_AGE)
    signals = build_signal_table(qcew_path, merged_path)
    wages = wage_panel(qcew_path)
    county_names = wages.drop_duplicates("GeoID").set_index("GeoID")["County"]
    yearly = age_group_closures(load_county_age(bds_dir), NEWCOMER_AGES)
    newcomer_1y = build_newcomer_dataset(
        signals, forward_closures(yearly, horizons=(1,)).assign(reference=np.nan), 1
    )
    hand_model = SurvivalModel(qcew_path, merged_path)

    frames, fits = [], {}
    for D in decision_years:
        growth = recent_growth(wages, D - QCEW_LAG).rename("growth")
        rows = growth.to_frame()
        rows["realised_growth"] = realised_growth(wages, D)
        rows = rows.reset_index()
        rows["realised_survival"] = rows["GeoID"].map(
            realised_newcomer_survival(yearly, D)
        )
        rows = rows.dropna(subset=["growth", "realised_growth", "realised_survival"])
        rows["decision_year"] = D
        rows["County"] = rows["GeoID"].map(county_names)

        # A: the product's formula with signals as of D-1
        rows["surv_A_hand_set"] = [
            hand_model.compute(
                sector=s,
                county=c,
                business_age_years=BUSINESS_AGE,
                employee_count=EMPLOYEES,
                horizon=f"{HORIZON}y",
                forecast_year=D - QCEW_LAG,
            )
            for s, c in zip(rows["Sector"], rows["County"])
        ]

        # B: fitted on newcomer closures published by D; county rate around the state rate
        state = state_newcomer_rate(yearly, D)
        model, penalty = fit_as_of(newcomer_1y, D)
        sig = signals_as_of(signals, D)
        sig = sig.reindex(pd.MultiIndex.from_frame(rows[["GeoID", "Sector"]]))
        feats = features_from_signals(sig.reset_index(drop=True))
        feats["Sector"] = rows["Sector"].to_numpy()
        risk = neutral_risk(model, feats)
        logit_state = np.log(state / (1 - state))
        annual_b = 1 / (1 + np.exp(-(logit_state + risk)))
        rows["surv_B_fitted"] = (1 - annual_b) ** HORIZON

        # C: the county's own past newcomer closure rate (state rate when it has none)
        past = rows["GeoID"].map(past_newcomer_rate(yearly, D)).fillna(state)
        rows["surv_C_past_rate"] = (1 - past) ** HORIZON

        # D: the same survival everywhere
        rows["surv_D_no_county_info"] = (1 - state) ** HORIZON

        fits[str(D)] = {
            "penalty": penalty,
            "train_signal_years": [
                int(training_rows_as_of(newcomer_1y, D)["Year"].min()),
                int(training_rows_as_of(newcomer_1y, D)["Year"].max()),
            ],
            "state_newcomer_rate": round(state, 4),
            "rows": len(rows),
        }
        frames.append(rows)

    df = pd.concat(frames, ignore_index=True)
    df["realised_value"] = df["realised_growth"] * df["realised_survival"]
    for c in CONTENDERS:
        df[f"score_{c}"] = df["growth"] * df[f"surv_{c}"]
    return df, fits


def evaluate(df: pd.DataFrame) -> dict:
    report: dict = {"ranking_vs_actual_value": {}, "by_decision_year": {}}
    for c in CONTENDERS:
        report["ranking_vs_actual_value"][c] = group_spearman(
            df, f"score_{c}", "realised_value"
        )
    report["ranking_vs_actual_growth_only"] = {
        c: group_spearman(df, f"score_{c}", "realised_growth") for c in CONTENDERS
    }
    report["ranking_vs_actual_survival_only"] = {
        c: group_spearman(df, f"score_{c}", "realised_survival") for c in CONTENDERS
    }
    report["survival_alone_vs_actual_survival"] = {
        c: group_spearman(df, f"surv_{c}", "realised_survival") for c in CONTENDERS
    }
    for D, part in df.groupby("decision_year"):
        report["by_decision_year"][str(D)] = {
            c: group_spearman(part, f"score_{c}", "realised_value")["spearman"]
            for c in CONTENDERS
        }
    pairs = [
        ("B_fitted", "A_hand_set"),
        ("B_fitted", "D_no_county_info"),
        ("A_hand_set", "D_no_county_info"),
        ("C_past_rate", "D_no_county_info"),
        ("C_past_rate", "B_fitted"),
    ]
    report["paired_differences"] = {
        f"{a} minus {b}": paired_difference(
            df, f"score_{a}", f"score_{b}", "realised_value"
        )
        for a, b in pairs
    }
    return report


def run(bds_dir: str | Path | None = None) -> dict:
    df, fits = build_rows(bds_dir)
    report = evaluate(df)
    report["fits"] = fits
    report["rows"] = len(df)
    report["counties"] = int(df["GeoID"].nunique())
    report["sectors"] = int(df["Sector"].nunique())
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Backtest county rankings: four survival contenders, growth held fixed"
    )
    parser.add_argument("--bds", default=None, help="Folder holding the BDS tables")
    parser.add_argument("--out", default="survival_backtest_report.json")
    args = parser.parse_args()
    report = run(args.bds)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(
        f"{report['rows']} county-sector-years, {report['counties']} counties, "
        f"{report['sectors']} sectors, decision years {list(report['fits'])}"
    )
    print("\nRanking (growth x survival) vs actual value  [rank correlation, se]")
    for c, s in report["ranking_vs_actual_value"].items():
        print(f"  {c:18} {s['spearman']:+.3f}  ({s['se']:.3f}, {s['groups']} groups)")
    print("\nBy decision year")
    for d, v in report["by_decision_year"].items():
        print("  " + d + "  " + "  ".join(f"{c[:1]} {x:+.3f}" for c, x in v.items()))
    print("\nPaired differences (positive = first is better)")
    for k, v in report["paired_differences"].items():
        print(f"  {k:36} {v['mean']:+.4f}  (se {v['se']:.4f}, {v['groups']} groups)")
    print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
