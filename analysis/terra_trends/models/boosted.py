"""Gradient-boosted classifier for the four growth buckets of every county x sector.

One boosted model per forecast step (1, 2 and 3 years ahead) reads, for a county-sector at a given last
input year:

  - the sector (categorical),
  - the model-input window (the last SEQ_LEN years of the growth, neighbor, QCEW and county-income inputs
    built by preprocessing), flattened,
  - the cell's own label history: how often each class occurred in its past labels, how many labels that
    is, and its long-run mean growth.

A label for year y averages growth over y .. y + LABEL_WINDOW - 1, so it is only known once year
y + LABEL_WINDOW - 1 has been observed. The history uses labels up to `last_input - (LABEL_WINDOW - 1)`
and nothing later, which keeps every input row free of the future.

Training and inference build their inputs with `make_context` + `window_inputs`, so a row cannot differ
between the two.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from ..data_prep.preprocessing import (
    IGNORE_INDEX,
    LABEL_WINDOW,
    FeatureArrays,
    TrainingData,
    feature_tensor,
)

SEQ_LEN = 6  # 10 leaves only 3 label-clean training windows
FORECAST_HORIZON = 3
N_CLASSES = 4
HISTORY_COLUMNS = (
    N_CLASSES + 2
)  # class frequencies, number of past labels, long-run mean

SEED = 0
BOOSTING = {
    "max_iter": 150,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
}
MODEL_VERSION = "terratrends_boosted_national"


@dataclass
class Context:
    """Per county-sector-year arrays the inputs are sliced from."""

    features: np.ndarray  # [C, Y, S, F] model inputs from preprocessing.feature_tensor
    counts: np.ndarray  # [C, Y, S, 4] how many labels of years <= y fall in each class
    long_run: (
        np.ndarray
    )  # [C, Y, S] mean scaled growth over years <= y (imputed values skipped)


def make_context(arrays: FeatureArrays, label_arr: np.ndarray) -> Context:
    """Prepare the arrays that `window_inputs` reads. `label_arr` holds IGNORE_INDEX where unknown."""
    onehot = np.stack([label_arr == k for k in range(N_CLASSES)], axis=-1)
    scaled = np.where(arrays.imputed_arr.astype(bool), np.nan, arrays.sector_arr)
    seen = np.cumsum(np.isfinite(scaled), axis=1)
    return Context(
        features=feature_tensor(arrays),
        counts=np.cumsum(onehot.astype(np.float32), axis=1),
        long_run=np.cumsum(np.nan_to_num(scaled), axis=1) / np.maximum(seen, 1),
    )


def training_context(data: TrainingData) -> Context:
    """The context for prepared training data (labels from `prepare_data`, inputs as `build_samples` uses)."""
    arrays = FeatureArrays(
        sector_arr=data.sector_arr,
        imputed_arr=data.imputed_arr,
        neighbor_arr=data.neighbor_arr,
        macro_arr=data.macro_arr,
        qcew_arr=data.qcew_arr,
        winsorized=np.empty(0),
        extra_arr=data.extra_arr,
    )
    return make_context(arrays, data.label_arr)


def window_inputs(
    ctx: Context, county: np.ndarray, sector: np.ndarray, start: np.ndarray
) -> np.ndarray:
    """Input rows [N, 1 + SEQ_LEN * F + HISTORY_COLUMNS] for windows starting at year index `start`."""
    last = start + SEQ_LEN - 1
    window = ctx.features[
        county[:, None], start[:, None] + np.arange(SEQ_LEN), sector[:, None]
    ]
    known = np.maximum(last - (LABEL_WINDOW - 1), 0)
    counts = ctx.counts[county, known, sector]
    total = counts.sum(axis=1, keepdims=True)
    history = np.concatenate(
        [
            counts / np.maximum(total, 1),
            total,
            ctx.long_run[county, last, sector][:, None],
        ],
        axis=1,
    )
    return np.concatenate(
        [sector[:, None].astype(float), window.reshape(len(window), -1), history],
        axis=1,
    )


def input_columns(n_features: int) -> list[str]:
    names = ["sector"]
    names += [f"window{t}_f{f}" for t in range(SEQ_LEN) for f in range(n_features)]
    names += [f"history_p{k}" for k in range(N_CLASSES)]
    return names + ["history_n", "long_run_growth"]


@dataclass
class BoostedModel:
    """One classifier per forecast step, all reading the same input rows."""

    classifiers: list[Any]

    def predict_proba(self, rows: np.ndarray) -> np.ndarray:
        """Class probabilities [N, steps, 4]; a class a step never saw in training gets probability 0."""
        out = np.zeros((len(rows), len(self.classifiers), N_CLASSES), np.float32)
        for step, clf in enumerate(self.classifiers):
            out[:, step][:, clf.classes_] = clf.predict_proba(rows)
        return out


def fit(
    rows: np.ndarray, labels: np.ndarray, seed: int = SEED, **params: Any
) -> BoostedModel:
    """Fit one classifier per step on `rows` [N, D] and labels [N, steps] (IGNORE_INDEX = skip).

    Rows must be in a fixed order (the boosting library holds out a random slice of them for early
    stopping). A step with fewer than two classes in its labels gets a constant prior-only classifier.
    """
    settings = {**BOOSTING, **params}
    classifiers: list[Any] = []
    for step in range(labels.shape[1]):
        keep = labels[:, step] != IGNORE_INDEX
        if len(np.unique(labels[keep, step])) < 2:
            clf = DummyClassifier(strategy="prior").fit(
                rows[keep] if keep.any() else rows[:1],
                labels[keep, step] if keep.any() else [1],
            )
        else:
            clf = HistGradientBoostingClassifier(
                categorical_features=[0], random_state=seed, **settings
            ).fit(rows[keep], labels[keep, step])
        classifiers.append(clf)
    return BoostedModel(classifiers)


def save_package(path: str | Path, package: dict[str, Any]) -> Path:
    """Write the model and everything inference needs (scalers, mappings, class bins) to one file.

    The file is a pickle: only load files this project's training command wrote.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(package, path)
    return path


def load_package(path: str | Path) -> dict[str, Any]:
    package = joblib.load(path)
    if package.get("model_version") != MODEL_VERSION:
        raise ValueError(f"{path} was not written by terra-trends-train")
    return package
