"""Train the county x sector growth classifier on every U.S. county (BEA area).

Model (models/boosted.py): one gradient-boosted classifier per forecast step (1, 2, 3 years ahead). Each
reads the sector, the last SEQ_LEN years of model inputs (sector growth, neighbor growth, imputed flags,
QCEW employment and wage growth, county income and GDP) and the cell's own label history.

Class definitions (on the forward 3yr average growth starting at the target year):
  0  shrinking  : < -5pp
  1  flat       : -5pp to +5pp
  2  moderate   : +5pp to +20pp
  3  strong     : > +20pp

Every statistic (scalers, winsorization bounds, class mix) is fit on years up to TRAIN_END_YEAR; samples
are assigned to train, validation and test by the last year any of their labels reads.

Output (in --output-dir):
  boosted_model.pkl      — model plus scalers and mappings (read by terra-trends-build-bundle)
  boosted_eval.csv       — per-sector test metrics
  boosted_metrics.json   — validation/test metrics with naive baselines
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score

from ..data_prep.preprocessing import (
    CLASS_GROWTH_RATES,
    CLASS_LABELS,
    IGNORE_INDEX,
    LABEL_WINDOW,
    SECTOR_COLS,
    SECTOR_TO_QCEW,
    TRAIN_END_YEAR,
    VAL_END_YEAR,
    Statistics,
    TrainingData,
    build_samples,
    load_neighbors,
    prepare_data,
)
from ..models.boosted import (
    BOOSTING,
    FORECAST_HORIZON,
    HISTORY_COLUMNS,
    MODEL_VERSION,
    N_CLASSES,
    SEED,
    SEQ_LEN,
    BoostedModel,
    Context,
    fit,
    save_package,
    training_context,
    window_inputs,
)
from ..paths import MODEL_FILENAME, NATIONAL_DATA_PATH, NEIGHBORS_PATH

SELECTIVE_SHARES = (0.1, 0.2, 0.3, 0.4)


@dataclass
class Samples:
    """Samples of one split as parallel arrays."""

    county: np.ndarray
    sector: np.ndarray
    start: np.ndarray  # year index of the first input year
    labels: np.ndarray  # [N, steps] class, IGNORE_INDEX where unknown

    @classmethod
    def from_tuples(cls, samples: list) -> "Samples":
        if not samples:
            raise ValueError(
                "Empty split: check SEQ_LEN + FORECAST_HORIZON vs the years"
            )
        return cls(
            np.array([s[0] for s in samples]),
            np.array([s[1] for s in samples]),
            np.array([s[2] for s in samples]),
            np.stack([s[4] for s in samples]),
        )

    def inputs(self, context: Context) -> np.ndarray:
        return window_inputs(context, self.county, self.sector, self.start)


def rank_correlation(sectors, starts, truth, expected, mask=None):
    """Mean Spearman between predicted and true class across counties.

    Computed separately for each (target window, sector, forecast step), so
    effects shared by every county (a recession year) cannot inflate it. This
    is the quantity county rankings in the app depend on.
    """
    values = []
    for start in np.unique(starts):
        for sector in np.unique(sectors):
            for step in range(truth.shape[1]):
                keep = (starts == start) & (sectors == sector)
                keep &= truth[:, step] != IGNORE_INDEX
                if mask is not None:
                    keep &= mask
                if keep.sum() < 20 or len(set(truth[keep, step])) < 2:
                    continue
                if len(set(expected[keep, step])) < 2:
                    values.append(0.0)
                    continue
                values.append(spearmanr(expected[keep, step], truth[keep, step])[0])
    return float(np.nanmean(values)) if values else float("nan")


def score(true, pred):
    """Macro-F1, accuracy and growing-vs-not metrics over labeled entries."""
    keep = true != IGNORE_INDEX
    true, pred = true[keep], pred[keep]
    if len(true) == 0:
        return {"N": 0}
    binary_true, binary_pred = (true >= 2).astype(int), (pred >= 2).astype(int)
    return {
        "N": int(len(true)),
        "F1_macro": float(f1_score(true, pred, average="macro", zero_division=0)),
        "Accuracy": float(np.mean(true == pred)),
        "Binary_F1": float(f1_score(binary_true, binary_pred, zero_division=0)),
        "Binary_Accuracy": float(np.mean(binary_true == binary_pred)),
    }


def selective_accuracy(probs: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Accuracy of the most confident answers (ranked by top probability), over every labeled step.

    top20 is the accuracy on the 20% most confident predictions; cov_at_80 is the largest share of
    predictions that can be answered while staying at 80% accuracy.
    """
    keep = truth != IGNORE_INDEX
    confidence = probs.max(axis=-1)[keep]
    hit = (probs.argmax(axis=-1) == truth)[keep]
    ranked = hit[np.argsort(-confidence, kind="stable")]
    out = {
        f"top{round(share * 100)}": float(
            ranked[: max(int(share * len(ranked)), 1)].mean()
        )
        for share in SELECTIVE_SHARES
    }
    running = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    reach = np.where(running >= 0.8)[0]
    out["cov_at_80"] = float((reach.max() + 1) / len(ranked)) if len(reach) else 0.0
    return out


def per_state_scores(data: TrainingData, county, truth, pred, minimum=300):
    """Macro-F1 by state (taken from the ", ST" county-name suffix)."""
    states = np.array([name.rsplit(", ", 1)[-1] for name in data.counties])
    sample_states = states[county]
    if len(set(states)) < 2:
        return {}
    result = {}
    for state in sorted(set(sample_states)):
        keep = sample_states == state
        if (truth[keep] != IGNORE_INDEX).sum() >= minimum:
            result[state] = score(truth[keep], pred[keep])
    return result


def history_baseline(context: Context, samples: Samples, majority_class: int):
    """Each cell's most common past class (the majority class where it has no past labels)."""
    rows = samples.inputs(context)
    frequencies = rows[:, -HISTORY_COLUMNS : -HISTORY_COLUMNS + N_CLASSES]
    pred = np.where(rows[:, -2] > 0, frequencies.argmax(axis=1), majority_class)
    return np.repeat(pred[:, None], samples.labels.shape[1], axis=1)


def evaluate_split(
    model: BoostedModel,
    context: Context,
    samples: Samples,
    data: TrainingData,
    majority_class: int,
):
    """Metrics for a split, alongside majority-class, persistence and cell-history baselines."""
    probs = model.predict_proba(samples.inputs(context))
    truth, pred = samples.labels, probs.argmax(axis=-1)
    expected = (probs * np.arange(N_CLASSES)).sum(axis=-1)
    last_input = samples.start + SEQ_LEN - 1
    persistence = data.persistence_arr[samples.county, last_input, samples.sector]
    persistence = np.where(persistence < 0, majority_class, persistence)
    persistence = np.repeat(persistence[:, None], truth.shape[1], axis=1)
    majority = np.full_like(truth, majority_class)
    history = history_baseline(context, samples, majority_class)

    return {
        "rank_corr": rank_correlation(samples.sector, samples.start, truth, expected),
        "rank_corr_by_year": {
            str(data.years[start + SEQ_LEN]): rank_correlation(
                samples.sector,
                samples.start,
                truth,
                expected,
                samples.start == start,
            )
            for start in sorted(set(samples.start.tolist()))
        },
        "model": score(truth, pred),
        "baseline_majority": score(truth, majority),
        "baseline_persistence": score(truth, persistence),
        "baseline_history": score(truth, history),
        "selective": selective_accuracy(probs, truth),
        "per_step": {
            f"+{step + 1}y": score(truth[:, step], pred[:, step])
            for step in range(truth.shape[1])
        },
        "per_first_target_year": {
            str(data.years[start + SEQ_LEN]): score(
                truth[samples.start == start], pred[samples.start == start]
            )
            for start in sorted(set(samples.start.tolist()))
        },
        "per_state": per_state_scores(data, samples.county, truth, pred),
        "per_sector": {
            SECTOR_COLS[si]: score(
                truth[samples.sector == si], pred[samples.sector == si]
            )
            for si in sorted(set(samples.sector.tolist()))
        },
        "confusion_matrix": confusion_matrix(
            truth[truth != IGNORE_INDEX],
            pred[truth != IGNORE_INDEX],
            labels=list(range(N_CLASSES)),
        ).tolist(),
    }


@dataclass
class TrainResult:
    """A trained model with its configuration, data and metrics (nothing saved)."""

    model: BoostedModel
    config: dict
    metrics: dict
    data: TrainingData


def train_model(
    data_path: str | Path = NATIONAL_DATA_PATH,
    seed: int = SEED,
    boosting: dict[str, Any] | None = None,
    **data_options,
) -> TrainResult:
    """Train and evaluate without writing files.

    data_options (label_mode, extra_county_features, extra_sector_features) go to
    prepare_data, so experiments can switch feature sets and label definitions.
    """
    settings = {**BOOSTING, **(boosting or {})}
    data = prepare_data(data_path, n_classes=N_CLASSES, **data_options)

    print("\nBuilding datasets")
    sample_options = dict(seq_len=SEQ_LEN, forecast_horizon=FORECAST_HORIZON)
    splits = {
        name: Samples.from_tuples(build_samples(data, name, **sample_options))
        for name in ("train", "val", "test")
    }
    for name, samples in splits.items():
        print(f"  {name.capitalize():<6} {len(samples.county):,}")

    context = training_context(data)
    print("\nTraining (one boosted classifier per forecast step)...")
    model = fit(
        splits["train"].inputs(context), splits["train"].labels, seed=seed, **settings
    )

    print("\n" + "=" * 70)
    print("Evaluation")
    print("=" * 70)
    train_labels = splits["train"].labels
    train_labels = train_labels[train_labels != IGNORE_INDEX]
    majority_class = int(np.bincount(train_labels, minlength=N_CLASSES).argmax())

    metrics: dict[str, Any] = {
        "train_end_year": TRAIN_END_YEAR,
        "val_label_end_year": VAL_END_YEAR,
        "label_window": LABEL_WINDOW,
        "class_labels": CLASS_LABELS,
        "n_samples": {name: len(s.county) for name, s in splits.items()},
    }
    for name in ("val", "test"):
        metrics[name] = evaluate_split(
            model, context, splits[name], data, majority_class
        )
        print(f"\n[{name}] (N windows x steps = {metrics[name]['model']['N']:,})")
        for key in (
            "model",
            "baseline_history",
            "baseline_persistence",
            "baseline_majority",
        ):
            m = metrics[name][key]
            print(
                f"  {key:<22} F1={m['F1_macro']:.3f}  Acc={m['Accuracy']:.3f}  "
                f"BinF1={m['Binary_F1']:.3f}  BinAcc={m['Binary_Accuracy']:.3f}"
            )
        print(
            "  most confident:",
            {k: round(v, 3) for k, v in metrics[name]["selective"].items()},
        )
        print("  confusion (rows=true, cols=pred):")
        for row in metrics[name]["confusion_matrix"]:
            print("   ", row)
    print(f"  Classes: {CLASS_LABELS}")

    config = {
        "seq_len": SEQ_LEN,
        "forecast_horizon": FORECAST_HORIZON,
        "n_classes": N_CLASSES,
        "n_counties": len(data.counties),
        "n_sectors": len(SECTOR_COLS),
        "input_size": data.input_size,
        "seed": seed,
        "boosting": settings,
    }
    return TrainResult(model, config, metrics, data)


def train(
    data_path: str | Path = NATIONAL_DATA_PATH,
    output_dir: str | Path = ".",
    **options,
) -> Path:
    """Train explicitly and write the model and evaluation artifacts."""
    result = train_model(data_path, **options)
    data, metrics = result.data, result.metrics
    output_dir = Path(output_dir)

    eval_df = pd.DataFrame(metrics["test"]["per_sector"]).T.sort_values(
        "F1_macro", ascending=False
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / "boosted_eval.csv"
    eval_df.to_csv(eval_path)
    (output_dir / "boosted_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n✓ Eval saved to {eval_path} and boosted_metrics.json")

    print("\nSaving...")
    model_path = save_package(
        output_dir / MODEL_FILENAME,
        {
            "model": result.model,
            "config": result.config,
            "statistics": Statistics(
                sector_scalers=data.sector_scalers,
                macro_scalers=data.macro_scalers,
                sector_winsor_bounds=data.sector_winsor_bounds,
                qcew_scalers=data.qcew_scalers,
                sector_extra_scalers=data.sector_extra_scalers,
            ),
            "sector_cols": SECTOR_COLS,
            "macro_features": data.macro_features,
            "county2idx": data.county2idx,
            "sector2idx": {s: i for i, s in enumerate(SECTOR_COLS)},
            "year2idx": data.year2idx,
            "county2fips": data.county2fips,
            "neighbors": data.neighbors,
            "sector_to_qcew": SECTOR_TO_QCEW,
            "class_bins": data.class_bins,
            "class_labels": CLASS_LABELS,
            "class_growth_rates": CLASS_GROWTH_RATES,
            "years": data.years,
            "metrics": metrics,
            "model_version": MODEL_VERSION,
        },
    )
    print(f"Saved to {model_path}")
    return model_path


def main():
    parser = argparse.ArgumentParser(
        description="Train the Terra Trends growth classifier"
    )
    parser.add_argument(
        "--data", default=NATIONAL_DATA_PATH, help="National county-year table"
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for the model and evaluation artifacts",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    for name in ("max-iter", "max-leaf-nodes", "min-samples-leaf"):
        parser.add_argument(
            f"--{name}", type=int, default=BOOSTING[name.replace("-", "_")]
        )
    parser.add_argument(
        "--learning-rate", type=float, default=BOOSTING["learning_rate"]
    )
    parser.add_argument(
        "--neighbors",
        default=NEIGHBORS_PATH,
        help="JSON file mapping county FIPS to adjacent FIPS",
    )
    parser.add_argument(
        "--macro-features",
        nargs="+",
        help="County-year macro columns to use (default: MACRO_FEATURES)",
    )
    args = parser.parse_args()
    for name in ("max_iter", "max_leaf_nodes", "min_samples_leaf"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be a positive integer")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    options: dict[str, Any] = {
        "seed": args.seed,
        "boosting": {
            name: getattr(args, name)
            for name in (
                "max_iter",
                "max_leaf_nodes",
                "min_samples_leaf",
                "learning_rate",
            )
        },
    }
    if Path(args.neighbors) != NEIGHBORS_PATH:
        options["neighbors"] = load_neighbors(args.neighbors)
    if args.macro_features:
        options["macro_features"] = args.macro_features
    train(args.data, args.output_dir, **options)


if __name__ == "__main__":
    main()
