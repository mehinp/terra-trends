"""Fit the five county survival signals to real closures (Census BDS) and test them out of time.

The survival model's county adjustment combines five signals with hand-set formulas. Here the same
signals are related to what actually happened: the share of a county-sector's establishments that
closed in the following year. The model is a binomial logistic regression

    logit P(close within a year) = a[sector, year] + x . (b + d[sector])

where x are the five signals (log ratios for the ratio signals), a is a free baseline per sector and
year (so only differences between counties are learned, which is all the county adjustment needs),
b are weights shared by all sectors and d are per-sector adjustments pulled toward zero by a penalty.

Time discipline: signals are from year Y and the outcome is closures in Y+1 (or Y+1..Y+3). The
penalty is chosen on validation years inside the training period; test years are used once, to
compare the fitted weights with the current hand-set formulas and with a simple reference (each
county-sector's own past closure rate, using only outcomes published by year Y).
"""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from ..data_prep.bds import (
    COUNTY_AGE,
    COUNTY_SECTOR,
    MATURE_AGES,
    METRO_SECTOR_AGE,
    NEWCOMER_AGES,
    age_group_closures,
    download_bds_table,
    forward_closures,
    load_county_age,
    load_county_sector,
    load_metro_sector_age,
    sector_outcomes,
)
from ..models.survival import (
    _emp_trend_mult,
    _income_mult,
    _saturation_mult,
    _volatility_mult,
    _wage_health_mult,
    build_signal_table,
)
from ..paths import MERGED_DATA_PATH, QCEW_DATA_PATH

FEATURES = [
    "emp_trend",
    "log_wage_ratio",
    "log_pci_ratio",
    "log_saturation",
    "volatility",
]
TRAIN_YEARS = (2005, 2016)  # signal years used to fit (closures 2006-2017)
VALIDATION_YEARS = (2014, 2016)  # held out inside training to choose the penalty
TEST_FIRST_YEAR = (
    2017  # signal years from here on are only used for the final comparison
)
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
MIN_ESTABS = 10  # cells smaller than this are too noisy to rank on
WINSOR = (1, 99)  # feature clipping percentiles, fitted on training rows


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------


def spearman_rho(a, b) -> float:
    """Spearman rank correlation (scipy types the result as a bare tuple)."""
    return float(cast(float, spearmanr(a, b)[0]))


def features_from_signals(df: pd.DataFrame) -> pd.DataFrame:
    """The five signals in the units the model uses: ratios as logs, the rest as published."""
    out = pd.DataFrame(index=df.index)
    out["emp_trend"] = df["emp_trend_3yr"]
    out["log_wage_ratio"] = np.log(df["wage_ratio"].where(df["wage_ratio"] > 0))
    out["log_pci_ratio"] = np.log(df["pci_ratio"].where(df["pci_ratio"] > 0))
    out["log_saturation"] = np.log(
        df["saturation_ratio"].where(df["saturation_ratio"] > 0)
    )
    out["volatility"] = df["emp_volatility"]
    return out


def build_dataset(
    signals: pd.DataFrame, outcomes: pd.DataFrame, horizon: int = 1
) -> pd.DataFrame:
    """Rows with all five signals and a published closure count: features, n (estabs), k (exits)."""
    exits = f"exits_{horizon}y"
    df = signals.merge(outcomes, on=["GeoID", "Sector", "Year"], how="inner")
    df = df.join(features_from_signals(df))
    df = df.dropna(subset=[*FEATURES, "estabs", exits])
    df = df[df["estabs"] > 0].copy()
    df["n"] = df["estabs"].astype(float)
    df["k"] = np.minimum(df[exits].astype(float), df["n"])
    return df.reset_index(drop=True)


def past_closure_rate(outcomes: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Reference score: each county-sector's pooled closure rate over outcomes already published.

    For signal year Y, an h-year outcome from year t is published once t + h <= Y, so only rows with
    t <= Y - h count. Indexed like `outcomes`.
    """
    exits = f"exits_{horizon}y"
    o = outcomes.sort_values(["GeoID", "Sector", "Year"]).copy()
    valid = o["estabs"].notna() & o[exits].notna() & (o["estabs"] > 0)
    o["n_ok"] = o["estabs"].where(valid, 0.0)
    o["k_ok"] = o[exits].where(valid, 0.0)
    g = o.groupby(["GeoID", "Sector"])
    # cumulative totals up to and including year t, then shifted so year Y sees t <= Y - h
    o["n_cum"] = g["n_ok"].cumsum()
    o["k_cum"] = g["k_ok"].cumsum()
    lag_n = g["n_cum"].shift(horizon)
    lag_k = g["k_cum"].shift(horizon)
    rate = (lag_k / lag_n).where(lag_n > 0)
    return rate.reindex(outcomes.index)


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------


@dataclass
class FittedSurvival:
    sectors: list[str]
    feature_mean: np.ndarray
    feature_sd: np.ndarray
    clip_lo: np.ndarray
    clip_hi: np.ndarray
    shared: np.ndarray  # weights per standardised feature
    per_sector: np.ndarray  # [sector, feature] adjustments per standardised feature
    penalty: float
    extra: dict = field(default_factory=dict)
    features: list[str] = field(default_factory=lambda: list(FEATURES))

    def standardise(self, x: np.ndarray) -> np.ndarray:
        return (
            np.clip(x, self.clip_lo, self.clip_hi) - self.feature_mean
        ) / self.feature_sd

    def risk(self, df: pd.DataFrame) -> np.ndarray:
        """Log-odds of closing relative to the sector-year baseline (higher = more closures)."""
        z = self.standardise(df[self.features].to_numpy(float))
        index = {s: i for i, s in enumerate(self.sectors)}
        rows = df["Sector"].map(index)
        dev = np.zeros_like(z)
        known = rows.notna().to_numpy()
        dev[known] = self.per_sector[rows[known].astype(int).to_numpy()]
        return ((self.shared + dev) * z).sum(axis=1)

    def weights_raw_units(self) -> dict:
        """Weights per original feature unit: shared and, per sector, shared + adjustment."""
        to_raw = 1.0 / self.feature_sd
        names = self.features
        out = {"shared": dict(zip(names, (self.shared * to_raw).round(4).tolist()))}
        out["per_sector"] = {
            s: dict(zip(names, ((self.shared + d) * to_raw).round(4).tolist()))
            for s, d in zip(self.sectors, self.per_sector)
        }
        return out


def _objective(theta, z, k, n, group, sector, n_groups, n_sectors, penalty):
    n_feat = z.shape[1]
    a = theta[:n_groups]
    b = theta[n_groups : n_groups + n_feat]
    d = theta[n_groups + n_feat :].reshape(n_sectors, n_feat)
    w = b + d[sector]
    eta = a[group] + (w * z).sum(axis=1)
    total = n.sum()
    loss = (n * np.logaddexp(0.0, eta) - k * eta).sum() / total + penalty * (d**2).sum()
    resid = (n / (1.0 + np.exp(-eta)) - k) / total
    grad_a = np.bincount(group, weights=resid, minlength=n_groups)
    rz = resid[:, None] * z
    grad_b = rz.sum(axis=0)
    grad_d = np.zeros((n_sectors, n_feat))
    np.add.at(grad_d, sector, rz)
    grad_d += 2 * penalty * d
    return loss, np.concatenate([grad_a, grad_b, grad_d.ravel()])


def fit(
    train: pd.DataFrame, penalty: float, features: list[str] | None = None
) -> FittedSurvival:
    """Fit shared weights, per-sector adjustments and a free baseline per sector-year.

    `features` defaults to the five county signals.
    """
    features = list(features or FEATURES)
    x = train[features].to_numpy(float)
    lo = np.percentile(x, WINSOR[0], axis=0)
    hi = np.percentile(x, WINSOR[1], axis=0)
    xc = np.clip(x, lo, hi)
    mean, sd = xc.mean(axis=0), xc.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    z = (xc - mean) / sd

    sectors = sorted(train["Sector"].unique())
    sector = train["Sector"].map({s: i for i, s in enumerate(sectors)}).to_numpy()
    group_keys = train["Sector"] + "|" + train["Year"].astype(str)
    group_codes, _ = pd.factorize(group_keys)
    n_groups, n_feat = int(group_codes.max()) + 1, z.shape[1]
    k, n = train["k"].to_numpy(float), train["n"].to_numpy(float)

    # start each baseline at its observed log-odds
    rate = np.clip(
        np.bincount(group_codes, k) / np.bincount(group_codes, n), 1e-4, 1 - 1e-4
    )
    theta0 = np.concatenate(
        [np.log(rate / (1 - rate)), np.zeros(n_feat + len(sectors) * n_feat)]
    )
    result = minimize(
        _objective,
        theta0,
        jac=True,
        method="L-BFGS-B",
        args=(z, k, n, group_codes, sector, n_groups, len(sectors), penalty),
        options={"maxiter": 5000},
    )
    b = result.x[n_groups : n_groups + n_feat]
    d = result.x[n_groups + n_feat :].reshape(len(sectors), n_feat)
    return FittedSurvival(
        sectors=sectors,
        feature_mean=mean,
        feature_sd=sd,
        clip_lo=lo,
        clip_hi=hi,
        shared=b,
        per_sector=d,
        penalty=penalty,
        extra={"converged": bool(result.success), "iterations": int(result.nit)},
        features=features,
    )


def hand_set_risk(df: pd.DataFrame) -> np.ndarray:
    """The current formulas, as closure risk: minus the log of the five county survival multipliers."""
    survival_log_odds = (
        np.log(df["emp_trend_3yr"].map(_emp_trend_mult))
        + np.log(df["wage_ratio"].map(_wage_health_mult))
        + np.log(df["pci_ratio"].map(_income_mult))
        + np.log(df["saturation_ratio"].map(_saturation_mult))
        + np.log(df["emp_volatility"].map(_volatility_mult))
    )
    return -np.asarray(survival_log_odds, dtype=float)


# ----------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------


def ranking_scores(df: pd.DataFrame, score: np.ndarray) -> dict:
    """How well `score` orders counties by actual closure rate within each sector and year.

    spearman: mean rank correlation across sector-years (weighted by counties), with its standard
    error across sector-years. riskiest_fifth / safest_fifth: pooled actual closure rate of the
    counties each score puts in its top and bottom 20% within a sector-year.
    """
    d = df.assign(score=score, rate=df["k"] / df["n"])
    d = d[(d["n"] >= MIN_ESTABS) & np.isfinite(d["score"])]
    rhos, sizes, top_k, top_n, bot_k, bot_n = [], [], 0.0, 0.0, 0.0, 0.0
    for _, g in d.groupby(["Sector", "Year"]):
        if len(g) < 5 or g["score"].nunique() < 2:
            continue
        rho = spearman_rho(g["score"], g["rate"])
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


def signal_effects(model: FittedSurvival, train: pd.DataFrame) -> dict:
    """Closure-odds multiplier for moving each signal from its 10th to 90th percentile (others fixed).

    Shown for the fitted shared weights and for the hand-set formulas. The hand-set formulas were
    written for multi-year survival odds, so their size is not strictly comparable; the direction is.
    """
    x = train[FEATURES].to_numpy(float)
    p10, p90 = np.percentile(x, 10, axis=0), np.percentile(x, 90, axis=0)
    raw = model.shared / model.feature_sd
    lo_c = np.clip(p10, model.clip_lo, model.clip_hi)
    hi_c = np.clip(p90, model.clip_lo, model.clip_hi)
    fitted = np.exp(raw * (hi_c - lo_c))

    neutral = {
        "emp_trend": 0.0,
        "log_wage_ratio": 0.0,
        "log_pci_ratio": 0.0,
        "log_saturation": 0.0,
        "volatility": 0.09,
    }
    hand_fns = {
        "emp_trend": lambda v: _emp_trend_mult(v),
        "log_wage_ratio": lambda v: _wage_health_mult(np.exp(v)),
        "log_pci_ratio": lambda v: _income_mult(np.exp(v)),
        "log_saturation": lambda v: _saturation_mult(np.exp(v)),
        "volatility": lambda v: _volatility_mult(v),
    }
    out = {}
    for i, f in enumerate(FEATURES):
        hand = hand_fns[f](p10[i]) / hand_fns[f](
            p90[i]
        )  # survival multiplier ratio -> closure odds
        out[f] = {
            "p10": round(float(p10[i]), 4),
            "p90": round(float(p90[i]), 4),
            "fitted_closure_odds_x": round(float(fitted[i]), 3),
            "hand_set_closure_odds_x": round(float(hand), 3),
            "neutral_value": neutral[f],
        }
    return out


# ----------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------


def _select_and_fit(data: pd.DataFrame, horizon: int):
    """Choose the penalty on validation years inside training, then refit on all training years.

    Returns (model, penalty_choice, penalty, train rows, test rows). Test rows are not used here.
    """
    train = data[data["Year"].between(*TRAIN_YEARS)]
    # an h-year outcome from year Y is only known in Y + h; keep training outcomes before the test
    train = train[train["Year"] + horizon <= TEST_FIRST_YEAR]
    test = data[data["Year"] >= TEST_FIRST_YEAR]
    inner = train[train["Year"] < VALIDATION_YEARS[0]]
    inner = inner[inner["Year"] + horizon <= VALIDATION_YEARS[0]]
    val = train[train["Year"].between(*VALIDATION_YEARS)]
    choice = {}
    for p in PENALTIES:
        m = fit(inner, p)
        choice[p] = ranking_scores(val, m.risk(val))["spearman"]
    best = max(choice, key=lambda p: choice[p])
    return fit(train, best), choice, best, train, test


def run(
    bds_path: str | Path | None = None,
    qcew_path: str | Path = QCEW_DATA_PATH,
    merged_path: str | Path = MERGED_DATA_PATH,
) -> dict:
    """Outcome: closures of all establishments in the county-sector (the first comparison)."""
    if bds_path is None:
        download_bds_table()
    signals = build_signal_table(qcew_path, merged_path)
    outcomes = sector_outcomes(load_county_sector(bds_path))
    report: dict = {}

    for horizon in (1, 3):
        outcomes_h = outcomes.assign(reference=past_closure_rate(outcomes, horizon))
        data = build_dataset(signals, outcomes_h, horizon)
        model, choice, best, train, test = _select_and_fit(data, horizon)
        same_rows = test[test["reference"].notna()]
        result = {
            "rows": {
                "train": len(train),
                "test": len(test),
                "test_with_reference": len(same_rows),
            },
            "train_signal_years": [int(train["Year"].min()), int(train["Year"].max())],
            "test_signal_years": sorted(int(y) for y in test["Year"].unique()),
            "penalty_choice": {str(k): v for k, v in choice.items()},
            "penalty": best,
            "fit": model.extra,
            "test": {
                "fitted": ranking_scores(same_rows, model.risk(same_rows)),
                "hand_set": ranking_scores(same_rows, hand_set_risk(same_rows)),
                "past_closure_rate": ranking_scores(
                    same_rows, same_rows["reference"].to_numpy(float)
                ),
            },
            "signal_effects": signal_effects(model, train),
            "weights": model.weights_raw_units(),
            "feature_clip": {
                f: [round(float(a), 4), round(float(b), 4)]
                for f, a, b in zip(FEATURES, model.clip_lo, model.clip_hi)
            },
        }
        if horizon == 1:
            result["note"] = (
                "QCEW has no 2018 rows, so signal year 2018 is absent and 2019 employment growth "
                "spans 2017-2019."
            )
        report[f"{horizon}y"] = result
    return report


# ----------------------------------------------------------------------------------------------
# Newcomer survival (establishments aged 1-5, county-wide)
# ----------------------------------------------------------------------------------------------


def past_county_rate(forward: pd.DataFrame, horizon: int) -> pd.Series:
    """A county's pooled h-year newcomer closure rate over outcomes published by each year Y.

    An h-year outcome from year t is published once t + h <= Y. Indexed like `forward`.
    """
    n_col, k_col = f"n_{horizon}y", f"k_{horizon}y"
    o = forward.sort_values(["GeoID", "Year"]).copy()
    valid = o[n_col].notna() & o[k_col].notna() & (o[n_col] > 0)
    o["n_ok"] = o[n_col].where(valid, 0.0)
    o["k_ok"] = o[k_col].where(valid, 0.0)
    g = o.groupby("GeoID")
    o["n_cum"] = g["n_ok"].cumsum()
    o["k_cum"] = g["k_ok"].cumsum()
    lag_n, lag_k = g["n_cum"].shift(horizon), g["k_cum"].shift(horizon)
    return (lag_k / lag_n).where(lag_n > 0).reindex(forward.index)


def build_newcomer_dataset(
    signals: pd.DataFrame, forward: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    """County x sector x year rows: the sector's five signals and the county's newcomer closures."""
    n_col, k_col = f"n_{horizon}y", f"k_{horizon}y"
    county = forward[["GeoID", "Year", n_col, k_col, "reference"]]
    df = signals.merge(county, on=["GeoID", "Year"], how="inner")
    df = df.join(features_from_signals(df))
    df = df.dropna(subset=[*FEATURES, n_col, k_col])
    df = df[df[n_col] > 0].copy()
    df["n"] = df[n_col].astype(float)
    df["k"] = np.minimum(df[k_col].astype(float), df["n"])
    return df.reset_index(drop=True)


def _pooled_rate(frame: pd.DataFrame, keys: list[str]) -> pd.Series:
    g = frame.dropna(subset=["n", "k"]).groupby(keys)
    return g["k"].sum() / g["n"].sum()


def churn_checks(
    newcomer: pd.DataFrame,
    mature: pd.DataFrame,
    signals: pd.DataFrame,
    metro: pd.DataFrame,
) -> dict:
    """Descriptive: do counties where mature businesses close more also lose more newcomers?

    Pools 2005-2023 per county (a description of the data, not a forecast test), and compares
    metro with non-metro Georgia per NAICS sector over 2010-2023.
    """
    years = (2005, 2023)
    new_c = _pooled_rate(newcomer[newcomer["Year"].between(*years)], ["GeoID"])
    old_c = _pooled_rate(mature[mature["Year"].between(*years)], ["GeoID"])
    both = pd.DataFrame({"newcomer": new_c, "mature": old_c}).dropna()
    income = (
        signals[signals["Year"].between(*years)]
        .groupby("GeoID")["pci_ratio"]
        .mean()
        .reindex(both.index)
    )
    both["income_fifth"] = pd.qcut(income, 5, labels=[1, 2, 3, 4, 5])
    by_income = (
        both.groupby("income_fifth", observed=True)[["newcomer", "mature"]]
        .median()
        .round(4)
    )

    m = metro[metro["Year"].between(2010, 2023)]
    rates = {}
    for label, ages in (("newcomer", NEWCOMER_AGES), ("mature", MATURE_AGES)):
        part = age_group_closures(m, ages, keys=["metro", "naics", "Year"])
        rates[label] = _pooled_rate(part, ["naics", "metro"]).unstack("metro")
    metro_table = pd.DataFrame(
        {
            "newcomer_metro": rates["newcomer"].get("M"),
            "newcomer_nonmetro": rates["newcomer"].get("N"),
            "mature_metro": rates["mature"].get("M"),
            "mature_nonmetro": rates["mature"].get("N"),
        }
    ).round(4)

    def rho(a, b):
        return round(spearman_rho(a, b), 3)

    return {
        "counties": len(both),
        "spearman_newcomer_vs_mature_closure": rho(both["newcomer"], both["mature"]),
        "spearman_income_vs_newcomer_closure": rho(income, both["newcomer"]),
        "spearman_income_vs_mature_closure": rho(income, both["mature"]),
        "median_rates_by_income_fifth": {
            str(k): v for k, v in by_income.to_dict(orient="index").items()
        },
        "metro_vs_nonmetro_by_naics": metro_table.dropna(how="all").to_dict(
            orient="index"
        ),
    }


def run_newcomer(
    bds_dir_path: str | Path | None = None,
    qcew_path: str | Path = QCEW_DATA_PATH,
    merged_path: str | Path = MERGED_DATA_PATH,
) -> dict:
    """Outcome: closures of young establishments (aged 1-5) in the county, all sectors combined.

    Contenders, scored on the same test rows: the hand-set formulas, weights fitted on all-
    establishment closures (as in `run`), weights fitted on newcomer closures, and each county's
    own past newcomer closure rate.
    """
    for table in (COUNTY_SECTOR, COUNTY_AGE, METRO_SECTOR_AGE):
        download_bds_table(bds_dir_path, table=table)
    signals = build_signal_table(qcew_path, merged_path)
    sector_out = sector_outcomes(load_county_sector(bds_dir_path))
    ages = load_county_age(bds_dir_path)
    newcomer_yearly = age_group_closures(ages, NEWCOMER_AGES)
    mature_yearly = age_group_closures(ages, MATURE_AGES)
    report: dict = {
        "churn_checks": churn_checks(
            newcomer_yearly,
            mature_yearly,
            signals,
            load_metro_sector_age(bds_dir_path),
        )
    }

    forward = forward_closures(newcomer_yearly)
    for horizon in (1, 3):
        all_data = build_dataset(
            signals,
            sector_out.assign(reference=past_closure_rate(sector_out, horizon)),
            horizon,
        )
        all_model, _, all_penalty, _, _ = _select_and_fit(all_data, horizon)

        fwd = forward.assign(reference=past_county_rate(forward, horizon))
        data = build_newcomer_dataset(signals, fwd, horizon)
        model, choice, best, train, test = _select_and_fit(data, horizon)
        same_rows = test[test["reference"].notna()]
        report[f"{horizon}y"] = {
            "rows": {"train": len(train), "test": len(same_rows)},
            "test_signal_years": sorted(int(y) for y in same_rows["Year"].unique()),
            "penalty_choice": {str(k): v for k, v in choice.items()},
            "penalty": best,
            "all_establishment_penalty": all_penalty,
            "fit": model.extra,
            "test": {
                "hand_set": ranking_scores(same_rows, hand_set_risk(same_rows)),
                "fitted_on_all_closures": ranking_scores(
                    same_rows, all_model.risk(same_rows)
                ),
                "fitted_on_newcomer_closures": ranking_scores(
                    same_rows, model.risk(same_rows)
                ),
                "past_newcomer_closure_rate": ranking_scores(
                    same_rows, same_rows["reference"].to_numpy(float)
                ),
            },
            "signal_effects_newcomer_fit": signal_effects(model, train),
            "signal_effects_all_closure_fit": signal_effects(all_model, train),
            "weights_newcomer_fit": model.weights_raw_units(),
        }
    return report


def print_newcomer(report: dict) -> None:
    c = report["churn_checks"]
    print(f"=== Churn checks ({c['counties']} counties, 2005-2023)")
    for key in (
        "spearman_newcomer_vs_mature_closure",
        "spearman_income_vs_newcomer_closure",
        "spearman_income_vs_mature_closure",
    ):
        print(f"  {key}: {c[key]:+.3f}")
    print("  median closure rate by county income fifth (1 = lowest):")
    for k, v in c["median_rates_by_income_fifth"].items():
        print(f"    {k}: newcomer {v['newcomer']:.3f}  mature {v['mature']:.3f}")
    for horizon in ("1y", "3y"):
        r = report[horizon]
        print(
            f"\n=== {horizon} newcomer closures | penalty {r['penalty']} | rows {r['rows']}"
        )
        for name, s in r["test"].items():
            print(
                f"  {name:28} spearman {s['spearman']:+.3f} (se {s['spearman_se']:.3f})  "
                f"riskiest 20% close {s['riskiest_fifth_closure_rate']:.3f}  "
                f"safest 20% close {s['safest_fifth_closure_rate']:.3f}"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Fit the county survival signals to Census BDS closures and compare out of time"
    )
    parser.add_argument(
        "--bds", default=None, help="BDS county x sector CSV or its folder"
    )
    parser.add_argument(
        "--out",
        default="survival_fit_report.json",
        help="Where to write the JSON report",
    )
    parser.add_argument(
        "--outcome",
        choices=["all", "newcomer"],
        default="all",
        help="all: closures of every establishment in the county-sector; "
        "newcomer: closures of establishments aged 1-5 in the county",
    )
    args = parser.parse_args()
    if args.outcome == "newcomer":
        report = run_newcomer(args.bds)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print_newcomer(report)
        print(f"\nReport written to {args.out}")
        return
    report = run(args.bds)
    Path(args.out).write_text(json.dumps(report, indent=2))
    for horizon, r in report.items():
        print(f"\n=== {horizon} closures | penalty {r['penalty']} | rows {r['rows']}")
        for name, s in r["test"].items():
            print(
                f"  {name:18} spearman {s['spearman']:+.3f} (se {s['spearman_se']:.3f})  "
                f"riskiest 20% close {s['riskiest_fifth_closure_rate']:.3f}  "
                f"safest 20% close {s['safest_fifth_closure_rate']:.3f}"
            )
    print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
