"""Model inputs for each county, sector and year, built only from published BEA contributions.

`build_cell_features` works on `visible()` data, so it can only see years up to the fold's last published
year, and it only returns those years. A row for year `y` describes what was known once year `y` was out, so
a forecast made at origin `o` reads the row for year `o - lag` (see `at_origin`).
"""

from dataclasses import dataclass
import warnings

import numpy as np

from ..evaluation.backtest import Fold, visible
from ..models.kalman import KalmanLevels, kalman_cube, standardise
from .contributions import ContributionPanel

FEATURE_NAMES = (
    "own",  # the cell's contribution, standardised per sector
    "missing",  # 1 where that value is unpublished
    "share",  # sector's share of the county's real GDP
    "county_growth",  # whole-county real GDP growth, scaled
    "national_mean",  # mean of the same sector in all other counties, same year
    "state_mean",  # mean of the same sector in other counties of the same state
    "mean3",  # trailing 3-, 5- and 10-year averages
    "mean5",
    "mean10",
    "volatility5",  # standard deviation over the last 5 years
    "kalman_level",  # smoothed level and its uncertainty
    "kalman_sd",
)
CLIP_GROWTH = 30.0  # county growth is clipped to +/- this many percent
GROWTH_SCALE = 5.0


@dataclass
class CellFeatures:
    years: list[int]  # visible years only
    names: tuple[str, ...]
    values: np.ndarray  # [county, year, sector, feature]
    kalman: KalmanLevels


def _nanmean(a: np.ndarray, axis) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanstd(a: np.ndarray, axis) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(a, axis=axis)


def _trailing(scaled: np.ndarray, width: int, fn) -> np.ndarray:
    """fn over the last `width` years ending at each year (a shorter window in the first years)."""
    out = np.full_like(scaled, np.nan)
    for y in range(scaled.shape[1]):
        out[:, y, :] = fn(scaled[:, max(0, y - width + 1) : y + 1, :], 1)
    return out


def _leave_one_out_mean(scaled: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """For each cell: mean of the same sector and year over the other counties in its group."""
    own = np.nan_to_num(scaled)
    seen = np.isfinite(scaled).astype(float)
    out = np.zeros_like(scaled)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        total, count = own[idx].sum(axis=0), seen[idx].sum(axis=0)
        out[idx] = (total[None] - own[idx]) / np.maximum(count[None] - seen[idx], 1)
    return out


def build_cell_features(panel: ContributionPanel, fold: Fold) -> CellFeatures:
    """All features for years up to `fold.known_through`, from published values only."""
    keep = [i for i, y in enumerate(panel.years) if y <= fold.known_through]
    years = [panel.years[i] for i in keep]
    contrib = visible(panel.contrib, panel.years, fold)[:, keep, :]
    level = panel.level[:, keep, :]
    total_level = panel.total_level[:, keep]
    total_growth = panel.total_growth[:, keep]

    # contributions start later than the table's first year; fit only where there is data
    has_data = np.isfinite(contrib).any(axis=(0, 2))
    first = int(np.argmax(has_data))
    fit = slice(first, len(years))
    scaled = standardise(contrib, fit)  # NaN where unpublished

    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.nan_to_num(
            level
            / np.where(total_level[:, :, None] > 0, total_level[:, :, None], np.nan)
        )
    growth = np.nan_to_num(
        np.clip(total_growth, -CLIP_GROWTH, CLIP_GROWTH) / GROWTH_SCALE
    )
    growth = np.broadcast_to(growth[:, :, None], scaled.shape)
    states = np.array([f[:2] for f in panel.fips])
    kalman = kalman_cube(scaled, fit)

    channels = [
        np.nan_to_num(scaled),
        np.isnan(scaled).astype(float),
        share,
        growth,
        _leave_one_out_mean(scaled, np.zeros(len(states))),
        _leave_one_out_mean(scaled, states),
        *[np.nan_to_num(_trailing(scaled, k, _nanmean)) for k in (3, 5, 10)],
        np.nan_to_num(_trailing(scaled, 5, _nanstd)),
        kalman.level,
        np.sqrt(kalman.variance),
    ]
    assert len(channels) == len(FEATURE_NAMES)
    return CellFeatures(years, FEATURE_NAMES, np.stack(channels, axis=-1), kalman)


def at_origin(features: CellFeatures, origin: int, lag: int) -> np.ndarray:
    """The [county, sector, feature] rows a forecaster at `origin` can use: those for year `origin - lag`."""
    year = origin - lag
    if year not in features.years:
        raise ValueError(f"year {year} is not visible in these features")
    return features.values[:, features.years.index(year), :, :]
