"""Survival probability from each county-sector's own closure record (Census BDS).

This replaces the hand-set county adjustment in `models/survival.py`, which ranked counties
backwards against real closures (see `evaluation/closure_backtest.py` and Felix Li's report).

For a county and sector the model needs one number, the relative closure risk

    ratio = (county-sector's past yearly closure rate) / (the sector's national rate)

where the county's rate is pulled toward the national rate when the county has few
establishments (a small county with 3 closures out of 20 tells us little). The sector's national
survival curve (BLS Business Employment Dynamics) is then bent by that ratio:

    P(survive h years) = base[sector, h] ** (ratio ** RISK_EXPONENT[h])

so a county with twice the usual closure risk (after RISK_EXPONENT damping) has twice the
cumulative hazard. A ratio of 1, or no BDS record at all, returns the national curve unchanged.

Business age and size still shift the result with the original multipliers. Those two tables are
hand-set and have not been tested against outcomes.

PRIOR_STRENGTH, HISTORY_YEARS and RISK_EXPONENT were chosen in `evaluation/closure_backtest.py`
on decision years held out from the reported test years.
"""

import numpy as np
import pandas as pd

from .survival import (
    AGE_MULTIPLIERS,
    DEFAULT_SURVIVAL,
    SIZE_MULTIPLIERS,
    SURVIVAL_RATES,
    _get_range_multiplier,
)

PUBLICATION_LAG = 2  # BDS closures for year t are public by t + 2
FIRST_BDS_YEAR = 2002

# Chosen by the national backtest (validation decision years 2012-2014).
PRIOR_STRENGTH = (
    100.0  # establishment-years of national-rate evidence added to every county
)
HISTORY_YEARS: int | None = None  # published years pooled; None = all since 2002
# Damping of the ratio when it scales the hazard, fitted for 1 and 3 years. There are too few
# 5-year outcomes after the validation years to fit one, so 5y reuses the 3-year value.
RISK_EXPONENT = {"1y": 0.86, "3y": 0.95, "5y": 0.95}

RATIO_LIMITS = (0.25, 4.0)  # guard against absurd ratios from tiny reference rates
PROBABILITY_LIMITS = (0.01, 0.98)


def closure_record(
    sector_out: pd.DataFrame,
    as_of: int,
    prior_strength: float = PRIOR_STRENGTH,
    history_years: int | None = HISTORY_YEARS,
) -> pd.DataFrame:
    """Each county-sector's published closure record as of a year, indexed by (GeoID, Sector).

    `sector_out` is `bds.sector_outcomes` output (GeoID, Sector, Year, estabs, exits_1y). A yearly
    observation pairs establishments in year Y with closures in BDS year Y+1, so it is public once
    Y + 1 <= as_of - PUBLICATION_LAG.

    Columns: n (establishment-years), k (closures), raw_rate (k / n), ref_rate (the sector's rate
    over all counties passed in), rate (raw rate pulled toward ref_rate) and ratio (rate / ref_rate).
    """
    last_y = as_of - PUBLICATION_LAG - 1
    first_y = FIRST_BDS_YEAR if history_years is None else last_y - history_years + 1
    rows = sector_out[sector_out["Year"].between(max(first_y, FIRST_BDS_YEAR), last_y)]
    rows = rows.dropna(subset=["estabs", "exits_1y"])
    rows = rows[rows["estabs"] > 0]
    cells = rows.groupby(["GeoID", "Sector"])[["estabs", "exits_1y"]].sum()
    cells.columns = ["n", "k"]
    sectors = rows.groupby("Sector")[["estabs", "exits_1y"]].sum()
    ref = (sectors["exits_1y"] / sectors["estabs"]).rename("ref_rate")
    out = cells.join(ref, on="Sector")
    out["raw_rate"] = out["k"] / out["n"]
    out["rate"] = (out["k"] + prior_strength * out["ref_rate"]) / (
        out["n"] + prior_strength
    )
    out["ratio"] = (out["rate"] / out["ref_rate"]).clip(*RATIO_LIMITS)
    return out


def base_survival(sector: str, horizon: str) -> float:
    """National share of new firms in the sector still alive after the horizon (BLS BED)."""
    rates = SURVIVAL_RATES.get(sector, DEFAULT_SURVIVAL)
    return rates.get(horizon, DEFAULT_SURVIVAL[horizon])


def county_survival(base, ratio, horizon: str):
    """Bend the national survival curve by a county's relative closure risk.

    Works on scalars or arrays. A missing ratio (NaN) is treated as 1: the national curve.
    """
    r = np.where(np.isnan(ratio), 1.0, np.clip(ratio, *RATIO_LIMITS))
    return np.asarray(base, dtype=float) ** (r ** RISK_EXPONENT[horizon])


def business_adjusted(
    county_prob: float, business_age_years: float, employee_count: int
) -> float:
    """Shift a county survival probability for the business's own age and size (hand-set tables)."""
    age = _get_range_multiplier(business_age_years, AGE_MULTIPLIERS)
    size = _get_range_multiplier(employee_count, SIZE_MULTIPLIERS)
    logit = np.log(county_prob / (1.0 - county_prob)) + np.log(age) + np.log(size)
    return float(np.clip(1.0 / (1.0 + np.exp(-logit)), *PROBABILITY_LIMITS))
