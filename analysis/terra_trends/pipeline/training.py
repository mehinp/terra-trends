"""Train the county x sector growth LSTM on every U.S. county (BEA area).

Architecture:
  - Sector embedding   (20 sectors        → 8-dim)
  - County embedding   (~3,100 BEA areas  → 8-dim)
  - Economic features  (preprocessing.MACRO_FEATURES, normalized)
  - Neighbor features  (avg growth of all adjacent counties, same sector,
                        including neighbors across state lines)
  - LSTM (32 hidden, 1 layer, dropout=0.4)
  - Linear head → 4-class softmax per forecast step

Class definitions (on the forward 3yr average growth starting at the target year):
  0  shrinking  : < -5pp
  1  flat       : -5pp to +5pp
  2  moderate   : +5pp to +20pp
  3  strong     : > +20pp

Output (in --output-dir):
  lstm_model.pt      — model weights + full config (read by terra-trends-build-bundle)
  lstm_eval.csv      — per-sector test metrics
  lstm_metrics.json  — validation/test metrics with naive baselines
"""

import argparse
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataclasses import dataclass

from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score

import json

from ..models.model import TerraLSTM
from ..paths import MODEL_FILENAME, NATIONAL_DATA_PATH, NEIGHBORS_PATH
from ..data_prep.preprocessing import (
    IGNORE_INDEX,
    LABEL_WINDOW,
    TRAIN_END_YEAR,
    VAL_END_YEAR,
    CLASS_GROWTH_RATES,
    CLASS_LABELS,
    SECTOR_COLS,
    SECTOR_TO_QCEW,
    TerraDataset,
    TrainingData,
    build_samples,
    load_neighbors,
    prepare_data,
)

# Config
SEED = 42


def select_device():
    """Pick cuda, then mps, then cpu; TERRA_DEVICE overrides the choice."""
    override = os.environ.get("TERRA_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


SEQ_LEN = 6  # 10 leaves only 3 label-clean training windows
FORECAST_HORIZON = 3
N_CLASSES = 4
BATCH_SIZE = 512
EPOCHS = 150
LR = 3e-4
# Size chosen on the national data: larger models did not validate better.
HIDDEN_SIZE = 32
NUM_LAYERS = 1
DROPOUT = 0.4
SECTOR_EMB_DIM = 8
COUNTY_EMB_DIM = 8
YEAR_EMB_DIM = 0  # calendar-year embeddings cannot extrapolate to unseen years
WEIGHT_DECAY = 1e-4


def multi_step_loss(criterion, logits, y_labels):
    """Average the per-step loss, skipping steps with no usable labels."""
    losses = [
        criterion(logits[:, step, :], y_labels[:, step])
        for step in range(logits.shape[1])
        if (y_labels[:, step] != IGNORE_INDEX).any()
    ]
    if not losses:
        return logits.sum() * 0.0
    return sum(losses[1:], losses[0]) / len(losses)


def collect_predictions(model, loader, device):
    """Run a loader and return (sector, target_year_index, true, pred) arrays."""
    model.eval()
    sectors, starts, truths, preds, expected = [], [], [], [], []
    with torch.no_grad():
        for ci, si, yi, x_seq, y_labels in loader:
            logits = model(
                ci.to(device), si.to(device), yi.to(device), x_seq.to(device)
            ).cpu()
            sectors.append(si.numpy())
            starts.append(yi.numpy())
            truths.append(y_labels.numpy())
            preds.append(logits.argmax(dim=-1).numpy())
            probabilities = torch.softmax(logits, dim=-1)
            classes = torch.arange(probabilities.shape[-1], dtype=probabilities.dtype)
            expected.append((probabilities * classes).sum(dim=-1).numpy())
    return (
        np.concatenate(sectors),
        np.concatenate(starts),
        np.concatenate(truths),
        np.concatenate(preds),
        np.concatenate(expected),
    )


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


def per_state_scores(data, samples, truth, pred, minimum=300):
    """Macro-F1 by state (taken from the ", ST" county-name suffix)."""
    states = np.array([name.rsplit(", ", 1)[-1] for name in data.counties])
    sample_states = states[np.array([sample[0] for sample in samples])]
    if len(set(states)) < 2:
        return {}
    result = {}
    for state in sorted(set(sample_states)):
        keep = sample_states == state
        if (truth[keep] != IGNORE_INDEX).sum() >= minimum:
            result[state] = score(truth[keep], pred[keep])
    return result


def evaluate_split(model, samples, data, device, majority_class, seq_len):
    """Metrics for a split, alongside majority-class and persistence baselines."""
    loader = DataLoader(TerraDataset(samples), batch_size=BATCH_SIZE, shuffle=False)
    sectors, starts, truth, pred, expected = collect_predictions(model, loader, device)
    cis = np.array([sample[0] for sample in samples])
    last_input = starts + seq_len - 1
    persistence = data.persistence_arr[cis, last_input, sectors]
    persistence = np.where(persistence < 0, majority_class, persistence)
    persistence = np.repeat(persistence[:, None], truth.shape[1], axis=1)
    majority = np.full_like(truth, majority_class)

    result = {
        "rank_corr": rank_correlation(sectors, starts, truth, expected),
        "rank_corr_by_year": {
            str(data.years[start + seq_len]): rank_correlation(
                sectors, starts, truth, expected, starts == start
            )
            for start in sorted(set(starts.tolist()))
        },
        "model": score(truth, pred),
        "baseline_majority": score(truth, majority),
        "baseline_persistence": score(truth, persistence),
        "per_step": {
            f"+{step + 1}y": score(truth[:, step], pred[:, step])
            for step in range(truth.shape[1])
        },
        "per_first_target_year": {
            str(data.years[start + seq_len]): score(
                truth[starts == start], pred[starts == start]
            )
            for start in sorted(set(starts.tolist()))
        },
        "per_state": per_state_scores(data, samples, truth, pred),
        "per_sector": {
            SECTOR_COLS[si]: score(truth[sectors == si], pred[sectors == si])
            for si in sorted(set(sectors.tolist()))
        },
        "confusion_matrix": confusion_matrix(
            truth[truth != IGNORE_INDEX],
            pred[truth != IGNORE_INDEX],
            labels=list(range(N_CLASSES)),
        ).tolist(),
    }
    return result


@dataclass
class TrainResult:
    """A trained model with its configuration, data and metrics (nothing saved)."""

    state: dict
    config: dict
    metrics: dict
    data: TrainingData


def train_model(
    data_path: str | Path = NATIONAL_DATA_PATH,
    epochs: int = EPOCHS,
    seed: int = SEED,
    hidden_size: int = HIDDEN_SIZE,
    num_layers: int = NUM_LAYERS,
    dropout: float = DROPOUT,
    sector_emb_dim: int = SECTOR_EMB_DIM,
    county_emb_dim: int = COUNTY_EMB_DIM,
    **data_options,
) -> TrainResult:
    """Train and evaluate without writing files.

    data_options (label_mode, extra_county_features, extra_sector_features) go to
    prepare_data, so experiments can switch feature sets and label definitions.
    """

    if epochs < 1:
        raise ValueError("epochs must be a positive integer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.manual_seed(seed)
        np.random.seed(seed)
        device = select_device()
        print(f"\nDevice: {device}")
        data = prepare_data(data_path, n_classes=N_CLASSES, **data_options)

        print("\nBuilding datasets")
        sample_options = dict(seq_len=SEQ_LEN, forecast_horizon=FORECAST_HORIZON)
        train_samples = build_samples(data, "train", **sample_options)
        val_samples = build_samples(data, "val", **sample_options)
        test_samples = build_samples(data, "test", **sample_options)

        print(f"  Train: {len(train_samples):,}")
        print(f"  Val:   {len(val_samples):,}")
        print(f"  Test:  {len(test_samples):,}")

        if len(val_samples) == 0 or len(test_samples) == 0:
            raise ValueError(
                "Empty split — check SEQ_LEN + FORECAST_HORIZON vs N_YEARS"
            )

        train_loader = DataLoader(
            TerraDataset(train_samples),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            TerraDataset(val_samples),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        # Model configuration is also stored in the checkpoint.
        model_config = {
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "sector_emb_dim": sector_emb_dim,
            "county_emb_dim": county_emb_dim,
            "year_emb_dim": YEAR_EMB_DIM,
            "input_size": data.input_size,
            "forecast_horizon": FORECAST_HORIZON,
            "seq_len": SEQ_LEN,
            "n_sectors": len(SECTOR_COLS),
            "n_counties": len(data.counties),
            "n_years": len(data.years),
            "n_classes": N_CLASSES,
        }

        model = TerraLSTM(model_config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(
            weight=data.class_weights.to(device), ignore_index=IGNORE_INDEX
        )

        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n✓ Model: {total_params:,} parameters")

        # Training
        print("\n" + "=" * 70)
        print("TRAINING")
        print("=" * 70)

        best_val_loss = float("inf")
        best_state = None
        patience = 20
        patience_ctr = 0

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0

            for ci, si, yi, x_seq, y_labels in train_loader:
                ci, si, yi = ci.to(device), si.to(device), yi.to(device)
                x_seq = x_seq.to(device)
                y_labels = y_labels.to(device)

                optimizer.zero_grad()
                logits = model(ci, si, yi, x_seq)

                loss = multi_step_loss(criterion, logits, y_labels)

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for ci, si, yi, x_seq, y_labels in val_loader:
                    ci, si, yi = ci.to(device), si.to(device), yi.to(device)
                    logits = model(ci, si, yi, x_seq.to(device))
                    y_labels = y_labels.to(device)
                    val_loss += multi_step_loss(criterion, logits, y_labels).item()
            val_loss /= len(val_loader)
            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_ctr = 0
            else:
                patience_ctr += 1

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"  Epoch {epoch:3d}/{epochs}  train={train_loss:.4f}  val={val_loss:.4f}  best={best_val_loss:.4f}  patience={patience_ctr}/{patience}"
                )

            if patience_ctr >= patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

        if best_state is None:
            raise RuntimeError("Training produced no finite validation loss")
        model.load_state_dict(best_state)
        print(f"\nBest val loss: {best_val_loss:.4f}")

        # Evaluation
        print("\n" + "=" * 70)
        print("Evaluation")
        print("=" * 70)

        train_labels = np.concatenate([sample[4] for sample in train_samples])
        train_labels = train_labels[train_labels != IGNORE_INDEX]
        majority_class = int(np.bincount(train_labels, minlength=N_CLASSES).argmax())

        metrics = {
            "train_end_year": TRAIN_END_YEAR,
            "val_label_end_year": VAL_END_YEAR,
            "label_window": LABEL_WINDOW,
            "class_labels": CLASS_LABELS,
            "n_samples": {
                "train": len(train_samples),
                "val": len(val_samples),
                "test": len(test_samples),
            },
            "best_val_loss": float(best_val_loss),
        }
        for name, samples in (("val", val_samples), ("test", test_samples)):
            metrics[name] = evaluate_split(
                model, samples, data, device, majority_class, SEQ_LEN
            )
            print(f"\n[{name}] (N windows x steps = {metrics[name]['model']['N']:,})")
            for key in ("model", "baseline_persistence", "baseline_majority"):
                m = metrics[name][key]
                print(
                    f"  {key:<22} F1={m['F1_macro']:.3f}  Acc={m['Accuracy']:.3f}  "
                    f"BinF1={m['Binary_F1']:.3f}  BinAcc={m['Binary_Accuracy']:.3f}"
                )
            print(
                "  per step:",
                {
                    k: round(v["F1_macro"], 3)
                    for k, v in metrics[name]["per_step"].items()
                },
            )
            print("  confusion (rows=true, cols=pred):")
            for row in metrics[name]["confusion_matrix"]:
                print("   ", row)
        print(f"  Classes: {CLASS_LABELS}")

        return TrainResult(best_state, model_config, metrics, data)


def train(
    data_path: str | Path = NATIONAL_DATA_PATH,
    output_dir: str | Path = ".",
    epochs: int = EPOCHS,
    **data_options,
) -> Path:
    """Train explicitly and write the existing checkpoint and evaluation artifacts."""

    if epochs < 1:
        raise ValueError("epochs must be a positive integer")
    result = train_model(data_path, epochs, **data_options)
    data, metrics = result.data, result.metrics
    output_dir = Path(output_dir)

    eval_df = pd.DataFrame(metrics["test"]["per_sector"]).T.sort_values(
        "F1_macro", ascending=False
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / "lstm_eval.csv"
    eval_df.to_csv(eval_path)
    (output_dir / "lstm_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n✓ Eval saved to {eval_path} and lstm_metrics.json")

    print("\nSaving...")
    model_path = output_dir / MODEL_FILENAME
    torch.save(
        {
            "model_state": result.state,
            "config": result.config,
            "sector_cols": SECTOR_COLS,
            "macro_features": data.macro_features,
            "county2idx": data.county2idx,
            "sector2idx": {s: i for i, s in enumerate(SECTOR_COLS)},
            "year2idx": data.year2idx,
            "county2fips": data.county2fips,
            "neighbors": data.neighbors,
            "sector_scalers": data.sector_scalers,
            "macro_scalers": data.macro_scalers,
            "sector_winsor_bounds": data.sector_winsor_bounds,
            "qcew_scalers": data.qcew_scalers,
            "sector_to_qcew": SECTOR_TO_QCEW,
            "class_bins": data.class_bins,
            "class_labels": CLASS_LABELS,
            "class_growth_rates": CLASS_GROWTH_RATES,
            "years": data.years,
            "metrics": metrics,
            "model_version": "terratrends_lstm_national",
        },
        model_path,
    )
    print(f"Saved to {model_path}")
    return model_path


def main():
    parser = argparse.ArgumentParser(description="Train the Terra Trends LSTM model")
    parser.add_argument(
        "--data", default=NATIONAL_DATA_PATH, help="National county-year table"
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for checkpoint and evaluation artifacts",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Maximum training epochs"
    )
    for name, default in (
        ("hidden-size", HIDDEN_SIZE),
        ("num-layers", NUM_LAYERS),
        ("sector-emb-dim", SECTOR_EMB_DIM),
        ("county-emb-dim", COUNTY_EMB_DIM),
    ):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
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
    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")
    options = {}
    for name in (
        "hidden_size",
        "num_layers",
        "sector_emb_dim",
        "county_emb_dim",
        "dropout",
    ):
        if getattr(args, name) != globals()[name.upper()]:
            options[name] = getattr(args, name)
    if Path(args.neighbors) != NEIGHBORS_PATH:
        options["neighbors"] = load_neighbors(args.neighbors)
    if args.macro_features:
        options["macro_features"] = args.macro_features
    train(args.data, args.output_dir, args.epochs, **options)


if __name__ == "__main__":
    main()
