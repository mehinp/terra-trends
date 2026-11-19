"""Prepare training features and samples without running model training."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

from ..paths import NATIONAL_DATA_PATH, NEIGHBORS_PATH

# Labels are ignored by the loss and metrics when no growth data exists.
IGNORE_INDEX = -100

# A label is the mean growth over this many years starting at the target year,
# so it only uses years after the end of the input window.
LABEL_WINDOW = 3

# Scalers, winsorization bounds, and class weights are fit on years up to
# TRAIN_END_YEAR. Validation labels end by VAL_END_YEAR; later labels are test.
TRAIN_END_YEAR = 2018
VAL_END_YEAR = 2020

# Class bins applied to RAW (un-normalized) forward-looking average growth rates
CLASS_BINS = [-np.inf, -0.05, 0.05, 0.20, np.inf]
CLASS_LABELS = ["shrinking", "flat", "moderate", "strong"]


CLASS_GROWTH_RATES = {
    0: -0.05,  # shrinking sector growth → business ~-5%/yr
    1: 0.02,  # flat sector → business ~+2%/yr (roughly inflation)
    2: 0.06,  # moderate sector growth → business ~+6%/yr
    3: 0.12,  # strong sector growth → business ~+12%/yr
    # 3-year compounded: -14% / +6% / +19% / +40%
}

# County-year inputs shared by every sector. BEA publishes these for every county;
# unemployment and education shares are not available nationwide in bulk.
MACRO_FEATURES = [
    "Per_Capita_Personal_Income",
    "Real_GDP",
    "Percent_Change_Real_GDP",
]

SECTOR_COLS = [
    "Accommodation and food services",
    "Administrative and support and waste management and remediation services",
    "Agriculture, forestry, fishing and hunting",
    "Arts, entertainment, and recreation",
    "Construction",
    "Durable goods manufacturing",
    "Educational services",
    "Finance and insurance",
    "Government and government enterprises",
    "Health care and social assistance",
    "Information",
    "Natural resources and mining",
    "Nondurable goods manufacturing",
    "Other services (except government and government enterprises)",
    "Professional and business services",
    "Real estate and rental and leasing",
    "Retail trade",
    "Transportation and warehousing",
    "Utilities",
    "Wholesale trade",
]

# Maps BEA sector name → QCEW column prefix
# Sectors with no QCEW coverage get None (will use 0.0 at input time)
SECTOR_TO_QCEW = {
    "Accommodation and food services": "accom",
    "Administrative and support and waste management and remediation services": "admin",
    "Agriculture, forestry, fishing and hunting": None,
    "Arts, entertainment, and recreation": "arts",
    "Construction": "const",
    "Durable goods manufacturing": None,
    "Educational services": "edu",
    "Finance and insurance": "finance",
    "Government and government enterprises": "govt",
    "Health care and social assistance": "health",
    "Information": "info",
    "Natural resources and mining": None,
    "Nondurable goods manufacturing": None,
    "Other services (except government and government enterprises)": "other_svc",
    "Professional and business services": "professional",
    "Real estate and rental and leasing": "realestate",
    "Retail trade": "retail",
    "Transportation and warehousing": "transport",
    "Utilities": "utilities",
    "Wholesale trade": "wholesale",
}


@dataclass
class Statistics:
    """Scalers and bounds fit on the training years only."""

    sector_scalers: dict[str, StandardScaler]
    macro_scalers: dict[str, StandardScaler]
    sector_winsor_bounds: dict[str, tuple[float, float]]
    qcew_scalers: dict[tuple[str, int], StandardScaler]
    sector_extra_scalers: dict[str, StandardScaler] = field(default_factory=dict)


@dataclass
class FeatureArrays:
    """Normalized model inputs on a complete county x year grid."""

    sector_arr: np.ndarray  # [C, Y, S] winsorized, forward-filled, scaled growth
    imputed_arr: np.ndarray  # [C, Y, S] 1.0 where the sector value was missing
    neighbor_arr: np.ndarray  # [C, Y, S] mean scaled value of observed neighbors
    macro_arr: np.ndarray  # [C, Y, M]
    qcew_arr: np.ndarray  # [C, Y, S, 2] employment and wage growth
    winsorized: np.ndarray  # [C, Y, S] clipped raw growth, NaN where missing
    # [C, Y, S, K] optional per county-sector-year features (scaled, 0 if absent)
    extra_arr: np.ndarray | None = None


@dataclass
class TrainingData:
    """Prepared arrays, mappings, and scalers used by training and checkpoints."""

    counties: list[str]
    years: list[int]
    county2idx: dict[str, int]
    year2idx: dict[int, int]
    county2fips: dict[str, int]
    fips2ci: dict[int, int]
    neighbors: dict[int, list[int]]
    sector_scalers: dict[str, StandardScaler]
    macro_scalers: dict[str, StandardScaler]
    sector_winsor_bounds: dict[str, tuple[float, float]]
    qcew_scalers: dict[tuple[str, int], StandardScaler]
    macro_features: list[str]
    class_bins: list[float]
    sector_extra_scalers: dict[str, StandardScaler]
    extra_arr: np.ndarray | None
    sector_arr: np.ndarray
    imputed_arr: np.ndarray
    neighbor_arr: np.ndarray
    macro_arr: np.ndarray
    label_arr: np.ndarray
    persistence_arr: np.ndarray
    qcew_arr: np.ndarray
    class_weights: torch.Tensor
    input_size: int


def _moments(scaler: StandardScaler) -> tuple[float, float]:
    """Fitted mean and scale (scikit-learn types them as optional)."""
    assert scaler.mean_ is not None and scaler.scale_ is not None
    return float(scaler.mean_[0]), float(scaler.scale_[0])


def _grid(df: pd.DataFrame, column: str, counties: list[str], years: list[int]):
    """Return one column as a [counties, years] float array with NaN gaps."""
    if column not in df.columns:
        return np.full((len(counties), len(years)), np.nan)
    wide = df.pivot(index="County", columns="Year", values=column)
    return wide.reindex(index=counties, columns=years).to_numpy(dtype=float)


def _ffill_years(values: np.ndarray) -> np.ndarray:
    """Carry the last observation forward along the year axis (axis 1)."""
    position = np.arange(values.shape[1]).reshape((1, -1) + (1,) * (values.ndim - 2))
    index = np.where(np.isnan(values), 0, position)
    np.maximum.accumulate(index, axis=1, out=index)
    return np.take_along_axis(values, index, axis=1)


def _window_mean(values: np.ndarray, offsets, min_periods=2) -> np.ndarray:
    """Mean over year offsets (axis 1), ignoring NaN, needing min_periods."""
    n_years = values.shape[1]
    shifted = []
    for offset in offsets:
        moved = np.full_like(values, np.nan)
        if offset >= 0:
            moved[:, : n_years - offset] = values[:, offset:]
        else:
            moved[:, -offset:] = values[:, : n_years + offset]
        shifted.append(moved)
    stack = np.stack(shifted)
    count = (~np.isnan(stack)).sum(axis=0)
    total = np.nansum(stack, axis=0)
    return np.where(count >= min_periods, total / np.maximum(count, 1), np.nan)


def _classify(rates: np.ndarray, missing_value: int, bins=CLASS_BINS) -> np.ndarray:
    classes = np.searchsorted(bins[1:-1], rates).astype(np.int64)
    return np.where(np.isnan(rates), missing_value, classes)


def fit_statistics(
    df: pd.DataFrame,
    train_end_year: int = TRAIN_END_YEAR,
    macro_features: list[str] | None = None,
    sector_extra: pd.DataFrame | None = None,
    sector_extra_names: list[str] | None = None,
) -> Statistics:
    """Fit winsorization bounds and scalers using only the training years."""
    train = df[df["Year"] <= train_end_year]
    if train.empty:
        raise ValueError(f"No rows at or before training end year {train_end_year}")

    def fit(values: pd.Series, name: str) -> StandardScaler:
        values = values.dropna()
        if values.empty:
            raise ValueError(f"No training values for {name}")
        return StandardScaler().fit(values.to_numpy().reshape(-1, 1))

    bounds = {}
    sector_scalers = {}
    for sector in SECTOR_COLS:
        vals = train[sector].dropna()
        if vals.empty:
            raise ValueError(f"No training values for {sector}")
        lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
        bounds[sector] = (lo, hi)
        sector_scalers[sector] = fit(train[sector].clip(lo, hi), sector)

    macro_features = MACRO_FEATURES if macro_features is None else macro_features
    macro_scalers = {feat: fit(train[feat], feat) for feat in macro_features}
    extra_scalers = {}
    if sector_extra is not None:
        extra_train = sector_extra[sector_extra["Year"] <= train_end_year]
        for name in sector_extra_names or []:
            extra_scalers[name] = fit(extra_train[name], name)

    qcew_scalers = {}
    for sector in SECTOR_COLS:
        prefix = SECTOR_TO_QCEW.get(sector)
        if prefix is None:
            continue
        for feat_idx, kind in enumerate(("employment", "wage")):
            column = f"{prefix}_{kind}_growth_rate"
            qcew_scalers[(sector, feat_idx)] = fit(train[column], column)
    return Statistics(
        sector_scalers, macro_scalers, bounds, qcew_scalers, extra_scalers
    )


def neighbor_indices(
    county: str,
    county2fips: dict[str, int],
    fips2ci: dict[int, int],
    neighbors: dict[int, list[int]],
    n: int | None = None,
) -> list[int]:
    """Indices of adjacent counties present in the data (all unless n is set)."""
    fips = county2fips.get(county)
    if not fips:
        return []
    adjacent = neighbors.get(fips, [])
    if n is not None:
        adjacent = adjacent[:n]
    return [fips2ci[f] for f in adjacent if f in fips2ci]


def build_feature_arrays(
    df: pd.DataFrame,
    counties: list[str],
    years: list[int],
    county2fips: dict[str, int],
    neighbors: dict[int, list[int]],
    stats: Statistics,
    n_neighbors: int | None = None,
    sector_extra: pd.DataFrame | None = None,
) -> FeatureArrays:
    """Build model inputs; shared by training and checkpoint inference.

    Missing values are carried forward within each county (never backward, so
    nothing leaks from the future); values with no earlier observation become
    the training mean, which is 0 after scaling. Neighbor averages use only
    adjacent counties that actually reported the value.
    """
    sector_raw = np.stack(
        [_grid(df, sector, counties, years) for sector in SECTOR_COLS], axis=-1
    )
    lows = np.array([stats.sector_winsor_bounds[s][0] for s in SECTOR_COLS])
    highs = np.array([stats.sector_winsor_bounds[s][1] for s in SECTOR_COLS])
    winsorized = np.clip(sector_raw, lows, highs)
    missing = np.isnan(winsorized)

    means = np.array([_moments(stats.sector_scalers[s])[0] for s in SECTOR_COLS])
    scales = np.array([_moments(stats.sector_scalers[s])[1] for s in SECTOR_COLS])
    sector_arr = (_ffill_years(winsorized) - means) / scales
    sector_arr = np.nan_to_num(sector_arr, nan=0.0)

    macro_features = list(stats.macro_scalers)
    macro_raw = np.stack(
        [_grid(df, feat, counties, years) for feat in macro_features], axis=-1
    )
    macro_means = np.array(
        [_moments(stats.macro_scalers[f])[0] for f in macro_features]
    )
    macro_scales = np.array(
        [_moments(stats.macro_scalers[f])[1] for f in macro_features]
    )
    macro_arr = np.nan_to_num((_ffill_years(macro_raw) - macro_means) / macro_scales)

    qcew_arr = np.zeros((len(counties), len(years), len(SECTOR_COLS), 2))
    for si, sector in enumerate(SECTOR_COLS):
        prefix = SECTOR_TO_QCEW.get(sector)
        if prefix is None:
            continue  # stays 0.0
        for feat_idx, kind in enumerate(("employment", "wage")):
            scaler = stats.qcew_scalers[(sector, feat_idx)]
            raw = _grid(df, f"{prefix}_{kind}_growth_rate", counties, years)
            mean, scale = _moments(scaler)
            scaled = (_ffill_years(raw) - mean) / scale
            qcew_arr[:, :, si, feat_idx] = np.nan_to_num(scaled)

    county_index = {county: i for i, county in enumerate(counties)}
    fips2ci = {county2fips[c]: county_index[c] for c in counties if county2fips.get(c)}
    neighbor_arr = np.zeros_like(sector_arr)
    observed = ~missing
    for county, ci in county_index.items():
        adjacent = neighbor_indices(
            county, county2fips, fips2ci, neighbors, n_neighbors
        )
        if not adjacent:
            continue
        counts = observed[adjacent].sum(axis=0)
        totals = (sector_arr[adjacent] * observed[adjacent]).sum(axis=0)
        neighbor_arr[ci] = np.where(counts > 0, totals / np.maximum(counts, 1), 0.0)

    extra_arr = None
    if sector_extra is not None and stats.sector_extra_scalers:
        extra_arr = _build_sector_extras(
            sector_extra, counties, years, stats.sector_extra_scalers
        )

    return FeatureArrays(
        extra_arr=extra_arr,
        sector_arr=sector_arr.astype(np.float32),
        imputed_arr=missing.astype(np.float32),
        neighbor_arr=neighbor_arr.astype(np.float32),
        macro_arr=macro_arr.astype(np.float32),
        qcew_arr=qcew_arr.astype(np.float32),
        winsorized=winsorized,
    )


def _build_sector_extras(
    sector_extra: pd.DataFrame,
    counties: list[str],
    years: list[int],
    scalers: dict[str, StandardScaler],
) -> np.ndarray:
    """Scale per county-sector-year features onto the full [C, Y, S, K] grid."""
    index = pd.MultiIndex.from_product([counties, SECTOR_COLS])
    channels = []
    for name, scaler in scalers.items():
        wide = sector_extra.pivot_table(
            index=["County", "Sector"], columns="Year", values=name, aggfunc="first"
        )
        grid = wide.reindex(index=index, columns=years).to_numpy(dtype=float)
        grid = grid.reshape(len(counties), len(SECTOR_COLS), len(years))
        grid = np.transpose(grid, (0, 2, 1))  # [C, Y, S]
        mean, scale = _moments(scaler)
        channels.append(np.nan_to_num((_ffill_years(grid) - mean) / scale))
    return np.stack(channels, axis=-1).astype(np.float32)


def feature_tensor(arrays: FeatureArrays) -> np.ndarray:
    """Stack inputs into [counties, years, sectors, features] in model order.

    Feature order: macro features, sector growth, neighbor growth, imputed flag,
    QCEW employment growth, QCEW wage growth.
    """
    n_counties, n_years, n_sectors = arrays.sector_arr.shape
    macro = np.broadcast_to(
        arrays.macro_arr[:, :, None, :],
        (n_counties, n_years, n_sectors, arrays.macro_arr.shape[-1]),
    )
    parts = [
        macro,
        arrays.sector_arr[..., None],
        arrays.neighbor_arr[..., None],
        arrays.imputed_arr[..., None],
        arrays.qcew_arr,
    ]
    if arrays.extra_arr is not None:
        parts.append(arrays.extra_arr)
    return np.concatenate(parts, axis=-1).astype(np.float32)


def load_neighbors(path: str | Path = NEIGHBORS_PATH) -> dict[int, list[int]]:
    """County FIPS -> adjacent county FIPS, from the national adjacency table."""
    return {int(k): v for k, v in json.loads(Path(path).read_text()).items()}


def prepare_data(
    data_path: str | Path = NATIONAL_DATA_PATH,
    n_classes: int = 4,
    neighbors: dict[int, list[int]] | None = None,
    train_end_year: int = TRAIN_END_YEAR,
    label_mode: str = "absolute",
    extra_county_features: pd.DataFrame | None = None,
    extra_sector_features: pd.DataFrame | None = None,
    macro_features: list[str] | None = None,
) -> TrainingData:
    """Load the training data, fitting every statistic on training years only.

    label_mode "absolute" bins each series' own forward growth. "relative"
    subtracts the cross-county mean growth of the same sector and year first, so
    shocks that hit every county at once (COVID, 2008) drop out of the labels.
    Extra county-year columns are appended to the macro inputs; extra
    county-sector-year columns become per-sector inputs.
    """
    if neighbors is None:
        neighbors = load_neighbors()
    if label_mode not in ("absolute", "relative"):
        raise ValueError("label_mode must be 'absolute' or 'relative'")

    print("\nLoading data...")
    df = pd.read_csv(data_path)
    macro_features = list(MACRO_FEATURES if macro_features is None else macro_features)
    if extra_county_features is not None:
        added = [
            c for c in extra_county_features.columns if c not in ("County", "Year")
        ]
        df = df.merge(extra_county_features, on=["County", "Year"], how="left")
        macro_features += added
    sector_extra_names = []
    if extra_sector_features is not None:
        sector_extra_names = [
            c
            for c in extra_sector_features.columns
            if c not in ("County", "Year", "Sector")
        ]

    counties = sorted(df["County"].unique())
    county2idx = {c: i for i, c in enumerate(counties)}
    first_rows = df.drop_duplicates("County")
    county2fips = {c: int(g) for c, g in zip(first_rows["County"], first_rows["GeoID"])}
    fips2ci = {fips: county2idx[c] for c, fips in county2fips.items()}

    years = sorted(int(y) for y in df["Year"].unique())
    year2idx = {y: i for i, y in enumerate(years)}
    print(f"✓ {len(counties)} counties, {len(SECTOR_COLS)} sectors, {len(years)} years")
    print(
        f"  {len(macro_features)} county-year inputs, {len(sector_extra_names)} sector extras"
    )

    print(f"Fitting winsor bounds and scalers on years <= {train_end_year}...")
    stats = fit_statistics(
        df, train_end_year, macro_features, extra_sector_features, sector_extra_names
    )

    print("Building features...")
    arrays = build_feature_arrays(
        df,
        counties,
        years,
        county2fips,
        neighbors,
        stats,
        sector_extra=extra_sector_features,
    )

    # Labels: mean growth over the target year and the following years, so they
    # never reuse growth values from the input window. Missing -> ignored.
    growth = arrays.winsorized
    if label_mode == "relative":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            growth = growth - np.nanmean(growth, axis=0, keepdims=True)
    forward = _window_mean(growth, range(LABEL_WINDOW))
    trailing = _window_mean(growth, range(-(LABEL_WINDOW - 1), 1))

    # Last year any label depends on; used for training-only statistics.
    last_year = np.array(
        [years[min(i + LABEL_WINDOW - 1, len(years) - 1)] for i in range(len(years))]
    )
    train_forward = forward[:, last_year <= train_end_year, :]
    if label_mode == "relative":
        # Quartile cut points from training labels keep the classes balanced.
        cuts = np.nanquantile(train_forward, [0.25, 0.5, 0.75]).tolist()
        class_bins = [-np.inf, *cuts, np.inf]
    else:
        class_bins = list(CLASS_BINS)
    label_arr = _classify(forward, IGNORE_INDEX, class_bins)
    # Persistence baseline: class of the trailing 3-year average (-1 = unknown).
    persistence_arr = _classify(trailing, -1, class_bins)

    # Class weights use only labels fully contained in the training years.
    train_labels = label_arr[:, last_year <= train_end_year, :].ravel()
    train_labels = train_labels[train_labels != IGNORE_INDEX]
    class_counts = np.bincount(train_labels, minlength=n_classes).astype(float)
    for label, count in zip(CLASS_LABELS, class_counts):
        print(f"  {label}: {int(count):,} ({count / class_counts.sum() * 100:.1f}%)")
    frequency = np.maximum(class_counts, 1.0) / np.maximum(class_counts.sum(), 1.0)
    class_weights = torch.tensor(1.0 / frequency, dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * n_classes
    print(f"Class weights: {class_weights.numpy().round(3)}")

    input_size = len(macro_features) + 5 + len(sector_extra_names)
    return TrainingData(
        counties=counties,
        years=years,
        county2idx=county2idx,
        year2idx=year2idx,
        county2fips=county2fips,
        fips2ci=fips2ci,
        neighbors=neighbors,
        sector_scalers=stats.sector_scalers,
        macro_scalers=stats.macro_scalers,
        sector_winsor_bounds=stats.sector_winsor_bounds,
        qcew_scalers=stats.qcew_scalers,
        macro_features=macro_features,
        class_bins=class_bins,
        sector_extra_scalers=stats.sector_extra_scalers,
        extra_arr=arrays.extra_arr,
        sector_arr=arrays.sector_arr,
        imputed_arr=arrays.imputed_arr,
        neighbor_arr=arrays.neighbor_arr,
        macro_arr=arrays.macro_arr,
        label_arr=label_arr,
        persistence_arr=persistence_arr,
        qcew_arr=arrays.qcew_arr,
        class_weights=class_weights,
        input_size=input_size,
    )


def get_neighbor_avg(data: TrainingData, ci, si, yi, n=None):
    """Mean scaled value of adjacent counties that reported (all unless n)."""
    adjacent = neighbor_indices(
        data.counties[ci], data.county2fips, data.fips2ci, data.neighbors, n
    )
    values = [
        data.sector_arr[nci, yi, si]
        for nci in adjacent
        if not data.imputed_arr[nci, yi, si]
    ]
    return float(np.mean(values)) if values else 0.0


class TerraDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ci, si, yi_start, x_seq, y_labels = self.samples[idx]
        return (
            torch.tensor(ci, dtype=torch.long),
            torch.tensor(si, dtype=torch.long),
            torch.tensor(yi_start, dtype=torch.long),
            torch.tensor(x_seq, dtype=torch.float32),
            torch.tensor(y_labels, dtype=torch.long),
        )


def split_for_window(last_label_year: int) -> str:
    """Assign a sample by the last year any of its labels depends on."""
    if last_label_year <= TRAIN_END_YEAR:
        return "train"
    if last_label_year <= VAL_END_YEAR:
        return "val"
    return "test"


def build_samples(data: TrainingData, split="train", seq_len=10, forecast_horizon=3):
    """Windows whose labels fall entirely within the requested split's era.

    Splits are chronological by the last year any label uses, so training
    labels never contain validation or test years.
    """
    samples = []
    n_years = len(data.years)
    max_start = n_years - seq_len - forecast_horizon
    features = feature_tensor(
        FeatureArrays(
            sector_arr=data.sector_arr,
            imputed_arr=data.imputed_arr,
            neighbor_arr=data.neighbor_arr,
            macro_arr=data.macro_arr,
            qcew_arr=data.qcew_arr,
            winsorized=np.empty(0),
            extra_arr=data.extra_arr,
        )
    )

    for t in range(max_start + 1):
        target_start = t + seq_len
        last_index = min(
            target_start + forecast_horizon + LABEL_WINDOW - 2, n_years - 1
        )
        if split_for_window(data.years[last_index]) != split:
            continue
        for ci in range(len(data.counties)):
            for si in range(len(SECTOR_COLS)):
                y_labels = data.label_arr[
                    ci, target_start : target_start + forecast_horizon, si
                ]
                if len(y_labels) < forecast_horizon or (y_labels == IGNORE_INDEX).all():
                    continue
                samples.append((ci, si, t, features[ci, t : t + seq_len, si], y_labels))

    return samples
