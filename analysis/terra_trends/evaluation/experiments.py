"""Compare feature mixes and label definitions with repeated training runs.

Each configuration trains with several seeds so differences can be judged
against run-to-run noise. Results go to a JSON file and a printed table.

Usage:
    terra-trends-experiment --seeds 3 --out results/
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..data_prep.external_features import (
    COUNTY_GROUPS,
    SECTOR_GROUPS,
    build_county_features,
    build_sector_features,
)
from ..paths import MERGED_DATA_PATH
from ..pipeline.training import EPOCHS, train_model

# name -> (county-year groups, county-sector groups)
FEATURE_SETS: dict[str, tuple[list[str], list[str]]] = {
    "base": ([], []),
    "national": (["national"], []),
    "state": (["state"], []),
    "bizapps": (["bizapps"], []),
    "county_monthly": (["county_monthly"], []),
    "bds": ([], ["bds"]),
    "qcew_sector": ([], ["qcew_sector"]),
    "macro_all": (["national", "state", "bizapps"], []),
    "local_all": (["county_monthly"], ["bds", "qcew_sector"]),
    "everything": (
        ["national", "state", "bizapps", "county_monthly"],
        ["bds", "qcew_sector"],
    ),
}


def select(frame: pd.DataFrame | None, groups: list[str], table: dict, keys: list[str]):
    """Columns of the chosen groups plus the key columns, or None when empty."""
    if frame is None or not groups:
        return None
    columns = [column for group in groups for column in table[group]]
    return frame[keys + columns]


def run(
    data_path: str | Path,
    seeds: list[int],
    label_modes: list[str],
    names: list[str],
    epochs: int,
    out_dir: Path,
) -> list[dict]:
    county_features = build_county_features(data_path)
    sector_features = build_sector_features(data_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for label_mode in label_modes:
        for name in names:
            county_groups, sector_groups = FEATURE_SETS[name]
            county_extra = select(
                county_features, county_groups, COUNTY_GROUPS, ["County", "Year"]
            )
            sector_extra = select(
                sector_features,
                sector_groups,
                SECTOR_GROUPS,
                ["County", "Year", "Sector"],
            )
            for seed in seeds:
                started = time.time()
                with contextlib.redirect_stdout(io.StringIO()):
                    result = train_model(
                        data_path,
                        epochs=epochs,
                        seed=seed,
                        label_mode=label_mode,
                        extra_county_features=county_extra,
                        extra_sector_features=sector_extra,
                    )
                test = result.metrics["test"]
                row = {
                    "label_mode": label_mode,
                    "features": name,
                    "seed": seed,
                    "n_inputs": result.data.input_size,
                    "test_f1": test["model"]["F1_macro"],
                    "test_acc": test["model"]["Accuracy"],
                    "test_binary_f1": test["model"]["Binary_F1"],
                    "test_rank_corr": test["rank_corr"],
                    "persistence_f1": test["baseline_persistence"]["F1_macro"],
                    "persistence_binary_f1": test["baseline_persistence"]["Binary_F1"],
                    "val_f1": result.metrics["val"]["model"]["F1_macro"],
                    "val_rank_corr": result.metrics["val"]["rank_corr"],
                    "f1_by_year": {
                        y: v["F1_macro"]
                        for y, v in test["per_first_target_year"].items()
                    },
                    "rank_by_year": test["rank_corr_by_year"],
                    "best_val_loss": result.metrics["best_val_loss"],
                    "seconds": round(time.time() - started, 1),
                }
                results.append(row)
                print(
                    f"{label_mode:<9} {name:<15} seed={seed} "
                    f"F1={row['test_f1']:.3f} rank={row['test_rank_corr']:.3f} "
                    f"({row['seconds']:.0f}s)",
                    flush=True,
                )
                (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results


def summarize(results: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(results)
    metrics = ["test_f1", "test_acc", "test_binary_f1", "test_rank_corr", "val_f1"]
    grouped = frame.groupby(["label_mode", "features"], sort=False)
    summary = grouped[metrics].mean()
    spread = grouped[["test_f1", "test_rank_corr"]].std().add_suffix("_sd")
    summary = summary.join(spread)
    summary["persistence_f1"] = grouped["persistence_f1"].mean()
    summary["n_inputs"] = grouped["n_inputs"].first()
    return summary


def main():
    parser = argparse.ArgumentParser(description="Compare feature mixes and labels")
    parser.add_argument("--data", default=MERGED_DATA_PATH)
    parser.add_argument("--out", default="experiment_results")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--labels", nargs="+", default=["absolute", "relative"])
    parser.add_argument("--features", nargs="+", default=list(FEATURE_SETS))
    args = parser.parse_args()
    results = run(
        args.data,
        list(range(args.seeds)),
        args.labels,
        args.features,
        args.epochs,
        Path(args.out),
    )
    with pd.option_context(
        "display.width", 200, "display.float_format", "{:.3f}".format
    ):
        table = summarize(results)
        print("\n", table)
    table.to_csv(Path(args.out) / "summary.csv")
    np.seterr(all="warn")


if __name__ == "__main__":
    main()
