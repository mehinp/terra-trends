"""Probability that a new business survives 1, 3 or 5 years in a county.

A national base rate for the sector (BLS Business Employment Dynamics) is
adjusted in logit space by the business's age and size and by five county x
sector signals:

  emp_trend_3yr     3-year average employment growth of the sector in the county
  wage_ratio        sector average wage vs the state median for the sector
  pci_ratio         per-capita personal income vs the state median
  saturation_ratio  establishments per 10k people vs the state median for the sector
  emp_volatility    5-year standard deviation of the sector's employment growth

The signals are computed for every county by terra-trends-build-bundle
(pipeline/national_bundle.py) and stored in the bundle's signals.bin. A missing
signal (QCEW suppresses ~30% of county-sector cells) is neutral (1.0x).

Note: the website and API no longer score with `survival_probability` below. Survival
now comes from each county-sector's closure record (`closure_survival.py`), because this
hand-set county adjustment ranked counties backwards against real closures. This module
still provides the national base rates and the age and size tables.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

SIGNAL_COLUMNS = [
    "emp_trend_3yr",
    "wage_ratio",
    "pci_ratio",
    "saturation_ratio",
    "emp_volatility",
]

# -------------------------------------------------------------------
# BLS BED National Survival Rates (unchanged from v1)
# P(firm alive at year X | founded at year 0)
# Source: BLS Table 7, cohorts 2000-2019 average
# -------------------------------------------------------------------
SURVIVAL_RATES = {
    "Accommodation and food services": {"1y": 0.79, "3y": 0.54, "5y": 0.41},
    "Administrative and support and waste management and remediation services": {
        "1y": 0.81,
        "3y": 0.57,
        "5y": 0.44,
    },
    "Agriculture, forestry, fishing and hunting": {"1y": 0.85, "3y": 0.65, "5y": 0.53},
    "Arts, entertainment, and recreation": {"1y": 0.80, "3y": 0.55, "5y": 0.42},
    "Construction": {"1y": 0.80, "3y": 0.55, "5y": 0.42},
    "Durable goods manufacturing": {"1y": 0.83, "3y": 0.61, "5y": 0.49},
    "Educational services": {"1y": 0.84, "3y": 0.63, "5y": 0.51},
    "Finance and insurance": {"1y": 0.84, "3y": 0.63, "5y": 0.50},
    "Government and government enterprises": {"1y": 0.95, "3y": 0.88, "5y": 0.82},
    "Health care and social assistance": {"1y": 0.85, "3y": 0.65, "5y": 0.53},
    "Information": {"1y": 0.79, "3y": 0.53, "5y": 0.40},
    "Natural resources and mining": {"1y": 0.83, "3y": 0.61, "5y": 0.48},
    "Nondurable goods manufacturing": {"1y": 0.82, "3y": 0.59, "5y": 0.47},
    "Other services (except government and government enterprises)": {
        "1y": 0.81,
        "3y": 0.57,
        "5y": 0.44,
    },
    "Private industries": {"1y": 0.81, "3y": 0.57, "5y": 0.44},
    "Professional and business services": {"1y": 0.82, "3y": 0.59, "5y": 0.47},
    "Real estate and rental and leasing": {"1y": 0.82, "3y": 0.60, "5y": 0.47},
    "Retail trade": {"1y": 0.79, "3y": 0.54, "5y": 0.41},
    "Transportation and warehousing": {"1y": 0.81, "3y": 0.57, "5y": 0.44},
    "Utilities": {"1y": 0.88, "3y": 0.71, "5y": 0.59},
    "Wholesale trade": {"1y": 0.82, "3y": 0.60, "5y": 0.48},
}
DEFAULT_SURVIVAL = {"1y": 0.81, "3y": 0.57, "5y": 0.44}

AGE_MULTIPLIERS = {
    (0, 1): 1.00,
    (2, 3): 1.08,
    (4, 5): 1.14,
    (6, 10): 1.20,
    (11, 20): 1.28,
    (21, 999): 1.35,
}

SIZE_MULTIPLIERS = {
    (1, 4): 0.90,
    (5, 19): 1.00,
    (20, 49): 1.08,
    (50, 99): 1.14,
    (100, 249): 1.20,
    (250, 999): 1.26,
    (1000, 99999): 1.32,
}


def _get_range_multiplier(value: float, lookup: dict) -> float:
    for (lo, hi), mult in lookup.items():
        if lo <= value <= hi:
            return mult
    return 1.0


# -------------------------------------------------------------------
# QCEW signal multiplier functions
# Each takes a raw signal value and returns a logit-space multiplier.
# NaN / missing -> returns 1.0 (neutral, no adjustment)
# All outputs are clipped to prevent any single signal from dominating.
# -------------------------------------------------------------------


def _emp_trend_mult(emp_trend_3yr) -> float:
    """
    3-year rolling average employment growth rate for the sector in this county.
    Data range: p5=-0.13, p50=0.01, p95=0.23
    +15% trend -> 1.25x boost. -15% trend -> 0.80x penalty.
    """
    if pd.isna(emp_trend_3yr):
        return 1.0
    mult = 1.0 + (float(emp_trend_3yr) * 1.67)
    return float(np.clip(mult, 0.80, 1.25))


def _wage_health_mult(wage_ratio) -> float:
    """
    County sector avg wage / state sector median wage.
    Higher relative wages = healthier, more productive sector.
    Data range: p5=0.64, p50=1.00, p95=1.56
    Uses dampened power function to compress extremes.
    """
    if pd.isna(wage_ratio) or wage_ratio <= 0:
        return 1.0
    mult = float(wage_ratio) ** 0.20
    return float(np.clip(mult, 0.90, 1.15))


def _income_mult(pci_ratio) -> float:
    """
    County per-capita personal income / state median PCI.
    Higher local income = more spending power = better survival environment.
    Data range: p5=0.79, p50=1.00, p95=1.43
    Available for every county (BEA income data).
    """
    if pd.isna(pci_ratio) or pci_ratio <= 0:
        return 1.0
    mult = float(pci_ratio) ** 0.25
    return float(np.clip(mult, 0.88, 1.18))


def _saturation_mult(saturation_ratio) -> float:
    """
    County establishments per 10k pop / state median for that sector/year.
    Below median (underserved market) = slight boost.
    Above median (saturated) = slight penalty.
    Capped conservatively — saturation is a noisy signal.
    Data range: p5=0.42, p50=1.00, p95=2.11
    """
    if pd.isna(saturation_ratio) or saturation_ratio <= 0:
        return 1.0
    mult = 1.0 + (1.0 - float(saturation_ratio)) * 0.08
    return float(np.clip(mult, 0.92, 1.08))


def _volatility_mult(emp_volatility) -> float:
    """
    Rolling 5-year std dev of employment growth rate.
    Penalizes high-volatility environments (only penalizes, never boosts).
    Median volatility ~0.09 -> 1.0x. High (0.30+) -> 0.85x.
    """
    if pd.isna(emp_volatility):
        return 1.0
    penalty = max(0.0, (float(emp_volatility) - 0.09) * 0.50)
    return float(np.clip(1.0 - penalty, 0.85, 1.00))


def survival_probability(
    sector: str,
    business_age_years: float,
    employee_count: int,
    horizon: str,
    signals: Mapping[str, float],
) -> float:
    """Adjusted survival probability in [0.01, 0.98] for one county and sector."""
    rates = SURVIVAL_RATES.get(sector, DEFAULT_SURVIVAL)
    base = rates.get(horizon, DEFAULT_SURVIVAL[horizon])

    multipliers = [
        _get_range_multiplier(business_age_years, AGE_MULTIPLIERS),
        _get_range_multiplier(employee_count, SIZE_MULTIPLIERS),
        _emp_trend_mult(signals.get("emp_trend_3yr")),
        _wage_health_mult(signals.get("wage_ratio")),
        _income_mult(signals.get("pci_ratio")),
        _saturation_mult(signals.get("saturation_ratio")),
        _volatility_mult(signals.get("emp_volatility")),
    ]
    # Combine in logit space so no combination can push the probability past 1.
    logit = np.log(base / (1.0 - base)) + sum(np.log(m) for m in multipliers)
    adjusted = 1.0 / (1.0 + np.exp(-logit))
    return float(np.clip(adjusted, 0.01, 0.98))
