"""Checkpoint inference for the bundle builder.

_load reads a checkpoint written by terra-trends-train, _features_for rebuilds
the exact training features for every county and year, and summarize_forecasts
turns the model's class probabilities into 1y/3y/5y growth figures:

  - Class growth rates are nominal annual business revenue growth per class
    (saved in the checkpoint).
  - Revenue scoring merges moderate and strong into one "growing" signal, since
    the boundary between them is unreliable:
    revenue_score = p_growing + 0.2 * p_flat.
  - Counties under 40k people have their probabilities pulled toward uniform,
    so single-establishment noise does not produce extreme scores.
"""

import torch
from pathlib import Path
from typing import Any
from ..models.model import TerraLSTM
from ..paths import MODEL_FILENAME
from ..data_prep.preprocessing import Statistics, build_feature_arrays, feature_tensor
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

_pkg: dict[str, Any] | None = None
_model: TerraLSTM | None = None
_model_path: Path | None = None


def _load(
    model_path: str | Path = MODEL_FILENAME,
) -> tuple[TerraLSTM, dict[str, Any]]:
    global _pkg, _model, _model_path
    path = Path(model_path).resolve()
    if _model is not None and _pkg is not None and _model_path == path:
        return _model, _pkg

    pkg = torch.load(path, map_location="cpu", weights_only=False)
    cfg = pkg["config"]

    m = TerraLSTM(cfg)
    m.load_state_dict(pkg["model_state"])
    m.eval()

    _pkg = pkg
    _model = m
    _model_path = path
    return m, pkg


_feature_cache: dict[str, Any] = {}


def _features_for(df: pd.DataFrame, pkg: dict[str, Any]):
    """Feature arrays for every checkpoint county and every year in df.

    Built with the same code path as training, so scaling, winsorization,
    forward-fill imputation, imputed flags and neighbor averages match. The
    result is cached per (frame, checkpoint) because it covers all counties.
    """
    key = (id(df), id(pkg), len(df))
    if _feature_cache.get("key") == key:
        return _feature_cache["value"]

    county2idx = pkg["county2idx"]
    counties = sorted(county2idx, key=county2idx.__getitem__)
    years = sorted(int(y) for y in df["Year"].unique())
    stats = Statistics(
        sector_scalers=pkg["sector_scalers"],
        macro_scalers=pkg["macro_scalers"],
        sector_winsor_bounds=pkg.get("sector_winsor_bounds", {}),
        qcew_scalers=pkg.get("qcew_scalers", {}),
    )
    arrays = build_feature_arrays(
        df, counties, years, pkg["county2fips"], pkg["neighbors"], stats
    )
    value = (feature_tensor(arrays), years)
    _feature_cache.update(key=key, value=value)
    return value


HORIZON_YEARS = {"1y": 1, "3y": 3, "5y": 5}
SMALL_COUNTY_POPULATION = 40_000


def summarize_forecasts(
    probs: np.ndarray,
    county_pop: np.ndarray | None,
    class_growth_rates: dict,
    national_avg: float = 0.02,
) -> dict[str, dict[str, np.ndarray]]:
    """Turn class probabilities into 1y/3y/5y growth summaries for many series.

    probs has shape [N, H, 4] (N county-sector series, H forecast steps).
    Counties under 40k population have their probabilities pulled toward
    uniform (single establishments swing small-county sector figures):
        alpha = clip(pop / 40_000, 0, 1);  p' = alpha * p + (1 - alpha) * 0.25
    The five-year horizon repeats the last modeled step. Revenue scoring merges
    moderate and strong into one "growing" signal because the boundary between
    them is unreliable: revenue_score = p_growing + 0.2 * p_flat.
    economic_adjustment is growth relative to national_avg annual growth.
    """
    probs = np.asarray(probs, dtype=float)
    if county_pop is not None:
        pop = np.asarray(county_pop, dtype=float)
        small = np.isfinite(pop) & (pop < SMALL_COUNTY_POPULATION)
        alpha = np.where(small, np.clip(pop / SMALL_COUNTY_POPULATION, 0.0, 1.0), 1.0)
        probs = alpha[:, None, None] * probs + (1.0 - alpha[:, None, None]) * 0.25

    class_rates = np.array([class_growth_rates[c] for c in range(probs.shape[-1])])
    step_rates = probs @ class_rates  # [N, H]
    steps = probs.shape[1]
    extra = max(0, 5 - steps)
    step_rates = np.concatenate(
        [step_rates, np.repeat(step_rates[:, -1:], extra, 1)], 1
    )
    all_probs = np.concatenate([probs, np.repeat(probs[:, -1:, :], extra, 1)], 1)

    results = {}
    for label, years in HORIZON_YEARS.items():
        compound = np.prod(1.0 + step_rates[:, :years], axis=1)
        avg_probs = all_probs[:, :years, :].mean(axis=1)
        economic = compound / (1.0 + national_avg) ** years
        results[label] = {
            "compound_multiplier": compound,
            "total_growth": compound - 1.0,
            "annual_growth_rate": compound ** (1.0 / years) - 1.0,
            "economic_adjustment": np.maximum(0.1, economic),
            "revenue_score": avg_probs[:, 2] + avg_probs[:, 3] + 0.2 * avg_probs[:, 1],
            "class_probs": avg_probs,
            "predicted_rates": step_rates[:, :years],
        }
    return results
