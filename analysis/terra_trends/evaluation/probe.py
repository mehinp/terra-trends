"""Linear probes on the monthly LSTM that predict yearly BEA sector outcomes.

The monthly model is trained only on QCEW employment. This asks whether its
final hidden state, read at the end of each December, linearly contains what is
needed to predict the annual BEA sector-growth class (the label the annual
model was built for), without ever training the LSTM on BEA data.

For each county, BEA sector and year Y with a valid December state:
  inputs   64-d hidden state after the 24 months ending December Y
  targets  BEA forward 3-year growth class starting at Y+1, Y+2, Y+3
           (same labels as the annual model)
Splits use the annual rule: by the last year any label depends on
(train <= 2018, val 2019-2020, test later). Probes are fit on train, the
regularization is chosen on validation, and results are reported on test.

Comparisons:
  persistence       the trailing BEA 3-year growth class
  BEA history       a linear model on the last 3 years of BEA growth
  random LSTM       the same probe on an untrained LSTM's hidden state
  hidden + BEA      hidden state and BEA history together
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from ..data_prep.external_features import SECTOR_TO_NAICS
from ..models.model import TerraLSTM
from ..pipeline.monthly import (
    FIRST_ORIGIN,
    FIRST_YEAR,
    SECTORS,
    SEQ_LEN,
    MonthlyData,
    train_monthly,
)
from ..paths import MERGED_DATA_PATH
from ..data_prep.preprocessing import (
    IGNORE_INDEX,
    SECTOR_COLS,
    TrainingData,
    _grid,
    _window_mean,
    prepare_data,
    split_for_window,
)
from ..pipeline.training import rank_correlation, score, select_device

STEPS = (1, 2, 3)
LAST_YEAR = 2023


def hidden_states(model: TerraLSTM, data: MonthlyData, rows, device) -> np.ndarray:
    """Final hidden state for (county, naics sector index, December index) rows."""
    ci, si, t = rows
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(ci), 4096):
            sl = slice(start, start + 4096)
            steps = torch.as_tensor(t[sl])[:, None] + torch.arange(-SEQ_LEN + 1, 1)
            x = data.features[
                torch.as_tensor(ci[sl])[:, None],
                steps,
                torch.as_tensor(si[sl])[:, None],
            ].to(device)
            hidden = model.encode(
                torch.as_tensor(ci[sl]).to(device),
                torch.as_tensor(si[sl]).to(device),
                torch.zeros(len(x), dtype=torch.long, device=device),
                x,
            )
            out.append(hidden.cpu().numpy())
    return np.concatenate(out)


def build_rows(annual: TrainingData, data: MonthlyData, merged_path):
    """Aligned (county, BEA sector, year) rows with BEA labels for each step."""
    years = annual.years
    year_index = {y: i for i, y in enumerate(years)}
    sector_naics = {i: SECTORS.index(SECTOR_TO_NAICS[s]) for i, s in enumerate(SECTOR_COLS) if SECTOR_TO_NAICS[s]}  # fmt: skip
    ci, bi, yi = [], [], []
    for y in years:
        t = (y - FIRST_YEAR) * 12 + 11
        if t < FIRST_ORIGIN or y >= LAST_YEAR:
            continue
        for b, s in sector_naics.items():
            valid = np.nonzero(data.valid[:, t, s])[0]
            ci.extend(valid)
            bi.extend([b] * len(valid))
            yi.extend([y] * len(valid))
    ci, bi, yi = np.array(ci), np.array(bi), np.array(yi)
    labels = np.full((len(ci), len(STEPS)), IGNORE_INDEX, dtype=np.int64)
    for k, step in enumerate(STEPS):
        ok = yi + step <= LAST_YEAR
        target_year_index = np.array([year_index.get(y + step, 0) for y in yi])
        labels[ok, k] = annual.label_arr[ci[ok], target_year_index[ok], bi[ok]]
    now = np.array([year_index[y] for y in yi])
    persistence = annual.persistence_arr[ci, now, bi]
    history = np.stack(
        [annual.sector_arr[ci, np.maximum(now - lag, 0), bi] for lag in (0, 1, 2)],
        axis=1,
    )
    # Regression target: BEA forward 3-year mean growth starting at Y+1.
    frame = pd.read_csv(merged_path)
    raw = np.stack(
        [_grid(frame, s, annual.counties, years) for s in SECTOR_COLS], axis=-1
    )
    lows = np.array([annual.sector_winsor_bounds[s][0] for s in SECTOR_COLS])
    highs = np.array([annual.sector_winsor_bounds[s][1] for s in SECTOR_COLS])
    forward = _window_mean(np.clip(raw, lows, highs), range(3))
    nxt = np.array([year_index.get(y + 1, 0) for y in yi])
    growth = np.where(yi + 1 <= LAST_YEAR, forward[ci, nxt, bi], np.nan)
    keep = (labels != IGNORE_INDEX).any(axis=1)
    sel = lambda a: a[keep]  # noqa: E731
    return {
        "county": sel(ci),
        "bea": sel(bi),
        "sector_monthly": np.array([sector_naics[b] for b in sel(bi)]),
        "year": sel(yi),
        "labels": sel(labels),
        "persistence": sel(persistence),
        "history": sel(history),
        "growth": sel(growth),
    }


def fit_classifier(x, y, split_of):
    """Logistic probe per step; C chosen on validation macro-F1.

    Returns per step: (fitted probe, chosen C, test mask, scaled inputs).
    """
    results = {}
    for k, step in enumerate(STEPS):
        labelled = y[:, k] != IGNORE_INDEX
        tr = (split_of[:, k] == "train") & labelled
        va = (split_of[:, k] == "val") & labelled
        te = (split_of[:, k] == "test") & labelled
        z = StandardScaler().fit(x[tr]).transform(x)
        best = (-1.0, None, 0.0)
        for c in (0.001, 0.01, 0.1, 1.0):
            clf = LogisticRegression(C=c, max_iter=400, class_weight="balanced")
            clf.fit(z[tr], y[tr, k])
            f1 = score(y[va, k], clf.predict(z[va])).get("F1_macro", 0.0)
            if f1 > best[0]:
                best = (f1, clf, c)
        results[step] = (best[1], best[2], te, z)
    return results


def run_probes(model, config, data, device, rows, seed=0):
    ci, sm, year = rows["county"], rows["sector_monthly"], rows["year"]
    t = (year - FIRST_YEAR) * 12 + 11
    trained = hidden_states(model, data, (ci, sm, t), device)
    torch.manual_seed(seed + 123)
    random_model = TerraLSTM(config).to(device)
    untrained = hidden_states(random_model, data, (ci, sm, t), device)
    history = rows["history"]

    split_of = np.empty((len(ci), len(STEPS)), dtype=object)
    for k, step in enumerate(STEPS):
        split_of[:, k] = [split_for_window(min(y + step + 2, LAST_YEAR)) for y in year]

    inputs = {
        "trained LSTM hidden": trained,
        "random LSTM hidden": untrained,
        "BEA history (linear)": history,
        "hidden + BEA history": np.hstack([trained, history]),
    }
    results: dict = {"n_rows": int(len(ci)), "probes": {}, "baselines": {}}
    labels = rows["labels"]
    for name, x in inputs.items():
        fitted = fit_classifier(x, labels, split_of)
        per_step = {}
        for step, (clf, c, test, z) in fitted.items():
            k = STEPS.index(step)
            truth = labels[test, k]
            pred = clf.predict(z[test])
            probabilities = clf.predict_proba(z[test])
            expected = (probabilities * clf.classes_).sum(axis=1)
            per_step[f"+{step}y"] = {
                **score(truth, pred),
                "rank_corr": rank_correlation(
                    rows["bea"][test], year[test], truth[:, None], expected[:, None]
                ),
                "C": c,
            }
        results["probes"][name] = per_step
    for k, step in enumerate(STEPS):
        test = (split_of[:, k] == "test") & (labels[:, k] != IGNORE_INDEX)
        persist = np.where(rows["persistence"][test] < 0, 1, rows["persistence"][test])
        truth = labels[test, k]
        results["baselines"][f"+{step}y"] = {
            "persistence": {
                **score(truth, persist),
                "rank_corr": rank_correlation(
                    rows["bea"][test],
                    year[test],
                    truth[:, None],
                    persist[:, None].astype(float),
                ),
            },
            "n_test": int(test.sum()),
        }

    # Regression probe on BEA forward growth (+1y): R^2 and within-year rank.
    growth = rows["growth"]
    ok = np.isfinite(growth)
    tr = ok & (split_of[:, 0] == "train")
    va = ok & (split_of[:, 0] == "val")
    te = ok & (split_of[:, 0] == "test")
    regression = {}
    for name, x in inputs.items():
        scaler = StandardScaler().fit(x[tr])
        z = scaler.transform(x)
        best_r2, ridge, best_alpha = -np.inf, Ridge(), 0.0
        for alpha in (1.0, 10.0, 100.0, 1000.0):
            candidate = Ridge(alpha=alpha).fit(z[tr], growth[tr])
            r2 = r2_score(growth[va], candidate.predict(z[va]))
            if r2 > best_r2:
                best_r2, ridge, best_alpha = r2, candidate, alpha
        predicted = ridge.predict(z[te])
        group_ids = year[te] * 100 + rows["bea"][te]
        within = [
            spearmanr(predicted[group_ids == g], growth[te][group_ids == g])[0]
            for g in np.unique(group_ids)
            if (group_ids == g).sum() > 20
        ]
        regression[name] = {
            "R2": float(r2_score(growth[te], predicted)),
            "pearson": float(np.corrcoef(predicted, growth[te])[0, 1]),
            "within_year_sector_spearman": float(np.nanmean(within)),
            "alpha": best_alpha,
        }
    results["regression_plus1y"] = regression
    return results


def main():
    parser = argparse.ArgumentParser(description="Linear probes: monthly LSTM -> BEA")
    parser.add_argument("--out", default="probe_results")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = select_device()
    with contextlib.redirect_stdout(io.StringIO()):
        annual = prepare_data(MERGED_DATA_PATH)

    all_results = {}
    for variant, december_only in (
        ("LSTM trained on all months", False),
        ("LSTM trained on Decembers only", True),
    ):
        model, config, data, monthly_metrics = train_monthly(
            (), "relative", args.epochs, december_only=december_only
        )
        rows = build_rows(annual, data, MERGED_DATA_PATH)
        results = run_probes(model, config, data, device, rows)
        results["monthly_model"] = {
            "n_train": monthly_metrics["n_train"],
            "test_F1": monthly_metrics["test"]["model"]["F1_macro"],
            "test_rank": monthly_metrics["test"]["rank_corr"],
        }
        all_results[variant] = results
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": config,
                "feature_names": data.feature_names,
                "scalers": data.scalers,
                "cuts": data.cuts,
                "class_growth": data.class_growth,
                "sectors": SECTORS,
                "counties": data.counties,
            },
            out / f"monthly_lstm_{'dec' if december_only else 'all'}.pt",
        )
        print(
            f"\n==== {variant} (monthly LSTM trained on {results['monthly_model']['n_train']:,} samples; monthly test F1 {results['monthly_model']['test_F1']:.3f}) ===="
        )
        print_report(results)
    (out / "probe_results.json").write_text(
        json.dumps(all_results, indent=2, default=float)
    )


def print_report(results):
    print(f"\nrows: {results['n_rows']:,}")
    for step in ("+1y", "+2y", "+3y"):
        base = results["baselines"][step]
        p = base["persistence"]
        print(f"\n{step} BEA growth class  (test n={base['n_test']:,})")
        print(
            f"  {'persistence':<24} F1={p['F1_macro']:.3f} acc={p['Accuracy']:.3f} rank={p['rank_corr']:.3f}"
        )
        for name, per_step in results["probes"].items():
            m = per_step[step]
            print(
                f"  {name:<24} F1={m['F1_macro']:.3f} acc={m['Accuracy']:.3f} binF1={m['Binary_F1']:.3f} rank={m['rank_corr']:.3f}"
            )
    print("\nregression on BEA +1y forward growth (test)")
    for name, m in results["regression_plus1y"].items():
        print(
            f"  {name:<24} R2={m['R2']:.3f} r={m['pearson']:.3f} within-year rank={m['within_year_sector_spearman']:.3f}"
        )


if __name__ == "__main__":
    main()
