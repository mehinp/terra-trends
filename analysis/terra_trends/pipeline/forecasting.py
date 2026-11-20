"""Model inference for the bundle builder.

load_model reads the file written by terra-trends-train, forecast_probabilities rebuilds the exact
training inputs for every county and sector at the latest year and returns the model's class
probabilities, and summarize_forecasts turns them into 1y/3y/5y growth figures:

  - Class growth rates are nominal annual business revenue growth per class
    (saved with the model).
  - Revenue scoring merges moderate and strong into one "growing" signal, since
    the boundary between them is unreliable:
    revenue_score = p_growing + 0.2 * p_flat.
  - Counties under 40k people have their probabilities pulled toward uniform,
    so single-establishment noise does not produce extreme scores.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data_prep.preprocessing import build_feature_arrays, label_arrays
from ..models.boosted import SEQ_LEN, load_package, make_context, window_inputs
from ..paths import MODEL_FILENAME


def load_model(model_path: str | Path = MODEL_FILENAME) -> dict[str, Any]:
    """The model package written by terra-trends-train (see models.boosted.save_package)."""
    return load_package(model_path)


def forecast_probabilities(df: pd.DataFrame, package: dict[str, Any]) -> np.ndarray:
    """Class probabilities [counties * sectors, steps, 4] for forecasts made after the last year in df.

    Series are ordered county-major (county 0's sectors, then county 1's, ...), counties in the
    model's county order. Inputs are built with the scalers fitted at training time and the same
    functions training uses, so a re-downloaded or revised table cannot silently shift them.
    """
    county2idx = package["county2idx"]
    counties = sorted(county2idx, key=county2idx.__getitem__)
    years = sorted(int(y) for y in df["Year"].unique())
    if len(years) < SEQ_LEN:
        raise ValueError(f"need at least {SEQ_LEN} years of data, got {len(years)}")
    arrays = build_feature_arrays(
        df,
        counties,
        years,
        package["county2fips"],
        package["neighbors"],
        package["statistics"],
    )
    label_arr, _ = label_arrays(arrays.winsorized, package["class_bins"])
    context = make_context(arrays, label_arr)
    n_counties, n_sectors = label_arr.shape[0], label_arr.shape[2]
    county = np.repeat(np.arange(n_counties), n_sectors)
    sector = np.tile(np.arange(n_sectors), n_counties)
    start = np.full(len(county), len(years) - SEQ_LEN)
    return package["model"].predict_proba(window_inputs(context, county, sector, start))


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
