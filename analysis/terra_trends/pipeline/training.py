""" ""
Architecture:
  - Sector embedding   (20 sectors   → 8-dim)
  - County embedding   (159 counties → 16-dim)
  - Year embedding     (21 years     → 4-dim)
  - Economic features  (5 macro features, normalized)
  - Neighbor features  (avg growth of neighboring counties, same sector)
  - LSTM (64 hidden, 2 layers, dropout=0.4)
  - Linear head → 4-class softmax per forecast step

Class definitions (on 3yr rolling avg growth rate, raw contribution-to-GDP values):
  0  shrinking  : < -5pp
  1  flat       : -5pp to +5pp
  2  moderate   : +5pp to +20pp
  3  strong     : > +20pp

Output:
  lstm_model_v2.pt  — model weights + full config
  lstm_eval_v2.csv  — per-sector classification metrics
"""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, f1_score

from ..data_prep.geography import GA_NEIGHBORS
from ..models.model import TerraLSTM
from ..paths import MERGED_DATA_PATH
from ..data_prep.preprocessing import (
    CLASS_BINS,
    CLASS_GROWTH_RATES,
    CLASS_LABELS,
    MACRO_FEATURES,
    SECTOR_COLS,
    SECTOR_TO_QCEW,
    SplitYears,
    TerraDataset,
    apply_statistics,
    build_samples,
    fit_statistics,
    load_data,
)

# Config
SEED = 42
SPLIT_YEARS = SplitYears()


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


SEQ_LEN = 10
FORECAST_HORIZON = 3
N_CLASSES = 4
BATCH_SIZE = 512
EPOCHS = 150
LR = 3e-4
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.4
SECTOR_EMB_DIM = 8
COUNTY_EMB_DIM = 16
YEAR_EMB_DIM = 4
WEIGHT_DECAY = 1e-4
N_NEIGHBORS = 3


def train(
    data_path: str | Path = MERGED_DATA_PATH,
    output_dir: str | Path = ".",
    epochs: int = EPOCHS,
) -> Path:
    """Train explicitly and write the existing checkpoint and evaluation artifacts."""

    if epochs < 1:
        raise ValueError("epochs must be a positive integer")
    output_dir = Path(output_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        device = select_device()
        print(f"\nDevice: {device}")
        frame = load_data(data_path)
        # Learn scalers/bounds from the train years only, then apply them to all years.
        stats = fit_statistics(frame, SPLIT_YEARS)
        data = apply_statistics(frame, stats, n_classes=N_CLASSES)

        print("\nBuilding datasets")
        sample_options = dict(
            seq_len=SEQ_LEN, forecast_horizon=FORECAST_HORIZON, n_neighbors=N_NEIGHBORS
        )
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
        test_loader = DataLoader(
            TerraDataset(test_samples),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        # Model configuration is also stored in the checkpoint.
        model_config = {
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "sector_emb_dim": SECTOR_EMB_DIM,
            "county_emb_dim": COUNTY_EMB_DIM,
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
        criterion = nn.CrossEntropyLoss(weight=data.class_weights.to(device))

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

                loss = (
                    sum(
                        (
                            criterion(logits[:, step, :], y_labels[:, step])
                            for step in range(FORECAST_HORIZON)
                        ),
                        torch.zeros((), device=device),
                    )
                    / FORECAST_HORIZON
                )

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
                    val_loss += (
                        sum(
                            (
                                criterion(logits[:, step, :], y_labels[:, step])
                                for step in range(FORECAST_HORIZON)
                            ),
                            torch.zeros((), device=device),
                        ).item()
                        / FORECAST_HORIZON
                    )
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
        print("Evaluation)")
        print("=" * 70)

        model.eval()
        sector_true = {s: [] for s in SECTOR_COLS}
        sector_pred = {s: [] for s in SECTOR_COLS}

        with torch.no_grad():
            for ci, si, yi, x_seq, y_labels in test_loader:
                logits = model(
                    ci.to(device), si.to(device), yi.to(device), x_seq.to(device)
                ).cpu()
                preds = logits.argmax(dim=-1)
                s_idxs = si.numpy()
                y_true = y_labels.numpy()
                y_pred = preds.numpy()

                for b in range(len(s_idxs)):
                    sector = SECTOR_COLS[s_idxs[b]]
                    sector_true[sector].extend(y_true[b].tolist())
                    sector_pred[sector].extend(y_pred[b].tolist())

        eval_results = {}
        all_true, all_pred = [], []

        for sector in SECTOR_COLS:
            t = sector_true[sector]
            p = sector_pred[sector]
            if len(t) < 4:
                continue
            f1 = f1_score(t, p, average="macro", zero_division=0)
            acc = np.mean(np.array(t) == np.array(p))
            eval_results[sector] = {"F1_macro": f1, "Accuracy": acc, "N": len(t)}
            all_true.extend(t)
            all_pred.extend(p)
            print(f"  {sector[:48]:<48}  F1={f1:.3f}  Acc={acc:.3f}")

        overall_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
        overall_acc = np.mean(np.array(all_true) == np.array(all_pred))
        print(f"\n  Overall  F1={overall_f1:.3f}  Acc={overall_acc:.3f}")
        print("\n  Confusion matrix (all sectors):")
        print(confusion_matrix(all_true, all_pred))
        print(f"  Classes: {CLASS_LABELS}")

        # Binary eval (growing vs. not growing)

        y_true_arr = np.array(all_true)
        y_pred_arr = np.array(all_pred)

        y_true_bin = (y_true_arr >= 2).astype(int)
        y_pred_bin = (y_pred_arr >= 2).astype(int)

        binary_acc = np.mean(y_true_bin == y_pred_bin)
        binary_f1 = f1_score(y_true_bin, y_pred_bin)
        binary_cm = confusion_matrix(y_true_bin, y_pred_bin)

        print("\nBinary Growing vs Not-Growing:")
        print(f"  F1_binary = {binary_f1:.3f}")
        print(f"  Acc_binary = {binary_acc:.3f}")
        print("  Confusion matrix:")
        print(binary_cm)

        eval_df = pd.DataFrame(eval_results).T.sort_values("F1_macro", ascending=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        eval_path = output_dir / "lstm_eval_v2.csv"
        eval_df.to_csv(eval_path)
        print(f"\n✓ Eval saved to {eval_path}")

        # save
        print("\nSaving...")
        model_path = output_dir / "lstm_model_v2.pt"
        torch.save(
            {
                "model_state": best_state,
                "config": model_config,
                "sector_cols": SECTOR_COLS,
                "macro_features": MACRO_FEATURES,
                "county2idx": data.county2idx,
                "sector2idx": {s: i for i, s in enumerate(SECTOR_COLS)},
                "year2idx": data.year2idx,
                "county2fips": data.county2fips,
                "ga_neighbors": GA_NEIGHBORS,
                "sector_scalers": data.sector_scalers,
                "macro_scalers": data.macro_scalers,
                "sector_winsor_bounds": data.sector_winsor_bounds,
                "qcew_scalers": data.qcew_scalers,
                "sector_to_qcew": SECTOR_TO_QCEW,
                "class_bins": CLASS_BINS,
                "class_labels": CLASS_LABELS,
                "class_growth_rates": CLASS_GROWTH_RATES,
                "years": data.years,
                "split_years": asdict(data.split_years),
                "model_version": "terratrends_lstm_v2_fixed",
            },
            model_path,
        )

        print(f"Saved to {model_path}")
        return model_path


def main():
    parser = argparse.ArgumentParser(description="Train the Terra Trends LSTM model")
    parser.add_argument("--data", default=MERGED_DATA_PATH, help="Merged training CSV")
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for checkpoint and evaluation artifacts",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Maximum training epochs"
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")
    train(args.data, args.output_dir, args.epochs)


if __name__ == "__main__":
    main()
