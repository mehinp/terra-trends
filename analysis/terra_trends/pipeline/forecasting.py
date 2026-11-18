"""
LSTM FORECASTER
Uses the shared architecture defined in terra_trends.model.

Changes vs original:
  1. Applies per-sector winsorization at inference time (same p2/p98 bounds
     used during training) so live data doesn't feed out-of-distribution
     values into the scaler.
  2. CLASS_GROWTH_RATES are realistic nominal annual business revenue growth
     rates (-5%, +2%, +6%, +12%) saved in the model checkpoint.
  3. Revenue scoring collapses moderate+strong into a single "growing" signal
     (p_growing = p_moderate + p_strong). The model's moderate recall was only
     27% — the boundary between moderate and strong is unreliable, but the
     combined "any positive growth" signal is much stronger.
     revenue_score = p_growing*1.0 + p_flat*0.2 + p_shrinking*0.0
  4. Small-county confidence dampening: counties under 40k population have
     their class probabilities pulled toward uniform (0.25 each) proportionally.
     This prevents single-establishment noise in rural counties from producing
     extreme revenue scores. Score engine passes population via `county_pop`.
  5. No other interface changes — drop-in replacement for score_engine.py.
"""

import torch
from pathlib import Path
from typing import Any
from ..models.model import TerraLSTM
from ..data_prep.preprocessing import Statistics, build_feature_arrays, feature_tensor
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

_pkg: dict[str, Any] | None = None
_model: TerraLSTM | None = None
_model_path: Path | None = None


def _load(
    model_path: str | Path = "lstm_model_v2.pt",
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
        df, counties, years, pkg["county2fips"], pkg["ga_neighbors"], stats
    )
    value = (feature_tensor(arrays), years)
    _feature_cache.update(key=key, value=value)
    return value


def _build_input(county, sector, df, pkg):
    """Build the model input sequence for one county/sector."""
    cfg = pkg["config"]
    seq_len = cfg["seq_len"]
    county2idx = pkg["county2idx"]
    sector2idx = pkg["sector2idx"]

    if county not in county2idx:
        raise ValueError(f"County '{county}' not found.")
    if sector not in sector2idx:
        raise ValueError(f"Sector '{sector}' not in model.")

    county_rows = df[df["County"] == county]
    if len(county_rows) < seq_len:
        raise ValueError(
            f"Need {seq_len} years of data for {county}, only have {len(county_rows)}"
        )

    features, years = _features_for(df, pkg)
    county_idx = county2idx[county]
    sector_idx = sector2idx[sector]
    window = features[county_idx, -seq_len:, sector_idx]

    year2idx = pkg["year2idx"]
    yi_start = year2idx.get(years[-seq_len], 0)
    x_t = torch.tensor(window[None], dtype=torch.float32)
    ci_t = torch.tensor([county_idx], dtype=torch.long)
    si_t = torch.tensor([sector_idx], dtype=torch.long)
    yi_t = torch.tensor([yi_start], dtype=torch.long)

    return x_t, ci_t, si_t, yi_t


HORIZON_YEARS = {"1y": 1, "3y": 3, "5y": 5}
SMALL_COUNTY_POPULATION = 40_000


def summarize_forecasts(
    probs: np.ndarray,
    county_pop: np.ndarray | None,
    class_growth_rates: dict,
    regional_premium: float = 0.008,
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
    regional_premium is a flat extra annual growth credited to the region in
    economic_adjustment (0.008 reproduces the original Georgia setting).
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
        economic = (
            compound / (1.0 + national_avg) ** years * (1.0 + regional_premium) ** years
        )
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


def forecast_multiple_horizons(
    county: str,
    sector: str,
    df: pd.DataFrame,
    base_year: int = 2023,
    model_path: str | Path = "lstm_model_v2.pt",
    county_pop: float | None = None,
    regional_premium: float = 0.008,
) -> dict:
    """
    Forecast 1Y, 3Y, 5Y horizons.
    Drop-in replacement for the original lstm_forecaster.forecast_multiple_horizons().

    Parameters
    ----------
    county_pop : float, optional
        County population. If provided and < 40,000, class probabilities are
        dampened toward uniform to reduce noise from small-county data artifacts.
        Pass None to skip dampening (e.g. if population data is unavailable).
    regional_premium : float
        Extra annual growth credited to the region (default: the original
        Georgia setting). Use 0 for a state-agnostic model.
    """
    model, pkg = _load(model_path)
    x_t, ci_t, si_t, yi_t = _build_input(county, sector, df, pkg)

    with torch.no_grad():
        logits = model(ci_t, si_t, yi_t, x_t)  # [1, FORECAST_HORIZON, N_CLASSES]
        probs = torch.softmax(logits, dim=-1).numpy()

    pop = None if county_pop is None else np.array([county_pop])
    summary = summarize_forecasts(
        probs, pop, pkg["class_growth_rates"], regional_premium=regional_premium
    )
    results = {}
    for label, values in summary.items():
        rates = values["predicted_rates"][0].tolist()
        results[label] = {
            "compound_multiplier": float(values["compound_multiplier"][0]),
            "total_growth": float(values["total_growth"][0]),
            "annual_growth_rate": float(values["annual_growth_rate"][0]),
            "economic_adjustment": float(values["economic_adjustment"][0]),
            "revenue_score": float(values["revenue_score"][0]),
            "class_probs": values["class_probs"][0].tolist(),
            "predicted_rates": rates,
            "year_by_year": [(base_year + i + 1, r) for i, r in enumerate(rates)],
        }
    return results
