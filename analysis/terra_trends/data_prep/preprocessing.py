"""Prepare training features and samples without running model training."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

from .geography import GA_NEIGHBORS
from ..paths import MERGED_DATA_PATH

# Class bins applied to RAW (un-normalized) rolling-avg growth rates
CLASS_BINS = [-np.inf, -0.05, 0.05, 0.20, np.inf]
CLASS_LABELS = ["shrinking", "flat", "moderate", "strong"]


CLASS_GROWTH_RATES = {
    0: -0.05,  # shrinking sector growth → business ~-5%/yr
    1: 0.02,  # flat sector → business ~+2%/yr (roughly inflation)
    2: 0.06,  # moderate sector growth → business ~+6%/yr
    3: 0.12,  # strong sector growth → business ~+12%/yr
    # 3-year compounded: -14% / +6% / +19% / +40%
}

MACRO_FEATURES = [
    "Unemployment_Rate",
    "Per_Capita_Personal_Income",
    "Real_GDP",
    "Percent_Change_Real_GDP",
    "Bachelor_Degree_or_Higher_Pct",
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


@dataclass(frozen=True)
class SplitYears:
    """Year ranges for each split; every statistic is learned from train years only.

    Train targets lie in [train_start, train_end], validation targets end in
    (train_end, val_end], and test targets start after val_end.
    """

    train_start: int = 2002
    train_end: int = 2018
    val_end: int = 2019

    def __post_init__(self):
        if not self.train_start <= self.train_end < self.val_end:
            raise ValueError("Need train_start <= train_end < val_end")

    @property
    def test_start(self) -> int:
        return self.val_end + 1


@dataclass
class FittedStats:
    """Everything learned from the training years, reusable on any year."""

    split_years: SplitYears
    sector_winsor_bounds: dict[str, tuple[float, float]]
    sector_scalers: dict[str, StandardScaler]
    macro_scalers: dict[str, StandardScaler]
    qcew_scalers: dict[tuple[str, int], StandardScaler]
    # Fallback for a county with no observed value in a column (keyed by column).
    fill_means: dict[str, float]


@dataclass
class TrainingData:
    """Prepared arrays, mappings, and scalers used by training and checkpoints."""

    counties: list[str]
    years: list[int]
    county2idx: dict[str, int]
    year2idx: dict[int, int]
    county2fips: dict[str, int]
    fips2ci: dict[int, int]
    sector_scalers: dict[str, StandardScaler]
    macro_scalers: dict[str, StandardScaler]
    sector_winsor_bounds: dict[str, tuple[float, float]]
    qcew_scalers: dict[tuple[str, int], StandardScaler]
    sector_arr: np.ndarray
    rolling_arr: np.ndarray
    macro_arr: np.ndarray
    label_arr: np.ndarray
    qcew_arr: np.ndarray
    class_weights: torch.Tensor
    input_size: int
    split_years: SplitYears = SplitYears()


def load_data(data_path: str | Path = MERGED_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(data_path)


def _qcew_columns(sector: str) -> list[str]:
    prefix = SECTOR_TO_QCEW.get(sector)
    if prefix is None:
        return []
    return [f"{prefix}_employment_growth_rate", f"{prefix}_wage_growth_rate"]


def fit_statistics(
    df: pd.DataFrame, split_years: SplitYears = SplitYears()
) -> FittedStats:
    """Learn winsor bounds, scalers, and fallback fill values from train years only."""

    in_train = (df["Year"] >= split_years.train_start) & (
        df["Year"] <= split_years.train_end
    )
    train_df = df[in_train]
    if train_df.empty:
        raise ValueError("No rows fall inside the training years")
    print(
        f"\nFitting statistics on {split_years.train_start}-{split_years.train_end} "
        f"({len(train_df)} of {len(df)} rows)..."
    )

    def fit_scaler(values: pd.Series) -> StandardScaler:
        scaler = StandardScaler()
        scaler.fit(values.dropna().to_numpy().reshape(-1, 1))
        return scaler

    # Winsorize per-sector at p2/p98 so extreme rural-county outliers (e.g.
    # Agriculture 429%) don't distort scalers or neighbor features.
    sector_winsor_bounds = {}
    sector_scalers = {}
    fill_means = {}
    for sector in SECTOR_COLS:
        vals = train_df[sector].dropna()
        lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
        sector_winsor_bounds[sector] = (lo, hi)
        clipped = train_df[sector].clip(lo, hi)
        sector_scalers[sector] = fit_scaler(clipped)
        fill_means[sector] = float(clipped.mean())

    macro_scalers = {}
    for feat in MACRO_FEATURES:
        macro_scalers[feat] = fit_scaler(train_df[feat])
        fill_means[feat] = float(train_df[feat].mean())

    qcew_scalers = {}
    for sector in SECTOR_COLS:
        for feat_idx, col in enumerate(_qcew_columns(sector)):
            qcew_scalers[(sector, feat_idx)] = fit_scaler(train_df[col])
            fill_means[col] = float(train_df[col].mean())

    return FittedStats(
        split_years=split_years,
        sector_winsor_bounds=sector_winsor_bounds,
        sector_scalers=sector_scalers,
        macro_scalers=macro_scalers,
        qcew_scalers=qcew_scalers,
        fill_means=fill_means,
    )


def prepare_data(
    data_path: str | Path = MERGED_DATA_PATH,
    n_classes: int = 4,
    split_years: SplitYears = SplitYears(),
) -> TrainingData:
    """Fit on the train years, then apply to all years (fit_statistics + apply_statistics)."""

    df = load_data(data_path)
    return apply_statistics(df, fit_statistics(df, split_years), n_classes)


def apply_statistics(
    df: pd.DataFrame, stats: FittedStats, n_classes: int = 4
) -> TrainingData:
    """Apply already-fitted statistics identically to every year in df."""

    print("\nBuilding arrays...")

    counties = sorted(df["County"].unique())
    county2idx = {c: i for i, c in enumerate(counties)}
    fips2county = dict(zip(df["GeoID"], df["County"]))
    county2fips = {v: k for k, v in fips2county.items()}

    years = sorted(df["Year"].unique())
    year2idx = {y: i for i, y in enumerate(years)}
    N_YEARS = len(years)
    N_COUNTIES = len(counties)
    N_SECTORS = len(SECTOR_COLS)

    print(f"✓ {N_COUNTIES} counties, {N_SECTORS} sectors, {N_YEARS}")

    # -------------------------------------------------------------------
    # FIX 1: Winsorize per-sector at p2/p98 BEFORE any other processing
    # This prevents extreme rural-county outliers (e.g. Agriculture 429%)
    # from distorting scalers and neighbor features.
    # Labels and inputs both use winsorized values.
    # -------------------------------------------------------------------
    print("\nWinsorizing outliers (p2/p98 per sector, fitted on train years)...")
    df_wins = df.copy()
    sector_winsor_bounds = stats.sector_winsor_bounds
    for sector in SECTOR_COLS:
        lo, hi = sector_winsor_bounds[sector]
        df_wins[sector] = df_wins[sector].clip(lo, hi)

    # -------------------------------------------------------------------
    # Compute 3-year rolling average growth rates on winsorized values
    # -------------------------------------------------------------------
    print("Computing 3yr rolling averages...")
    rolling_df = df_wins.copy()
    for sector in SECTOR_COLS:
        for county in counties:
            mask = rolling_df["County"] == county
            rolling_df.loc[mask, sector] = (
                rolling_df.loc[mask, sector].rolling(3, min_periods=2).mean()
            )

    # -------------------------------------------------------------------
    # Per-sector scalers (fit on winsorized raw values for input features)
    # -------------------------------------------------------------------
    sector_scalers = stats.sector_scalers
    macro_scalers = stats.macro_scalers

    # -------------------------------------------------------------------
    # Imputation (on winsorized data)
    # -------------------------------------------------------------------
    print("Imputing...")
    df_imp = df_wins.copy()
    rolling_imp = rolling_df.copy()

    for sector in SECTOR_COLS:
        for county in counties:
            mask = df_imp["County"] == county
            df_imp.loc[mask, sector] = df_imp.loc[mask, sector].ffill().bfill()
            rolling_imp.loc[mask, sector] = (
                rolling_imp.loc[mask, sector].ffill().bfill()
            )
        df_imp[sector] = df_imp[sector].fillna(stats.fill_means[sector])
        rolling_imp[sector] = rolling_imp[sector].fillna(stats.fill_means[sector])

    for feat in MACRO_FEATURES:
        for county in counties:
            mask = df_imp["County"] == county
            df_imp.loc[mask, feat] = df_imp.loc[mask, feat].ffill().bfill()
        df_imp[feat] = df_imp[feat].fillna(stats.fill_means[feat])

    # Build arrays
    # sector_arr    [N_COUNTIES, N_YEARS, N_SECTORS] — normalized raw growth rates
    # rolling_arr   [N_COUNTIES, N_YEARS, N_SECTORS] — normalized 3yr rolling avg
    # macro_arr     [N_COUNTIES, N_YEARS, N_MACRO]
    # label_arr     [N_COUNTIES, N_YEARS, N_SECTORS] — class labels 0-3
    #
    sector_arr = np.zeros((N_COUNTIES, N_YEARS, N_SECTORS), dtype=np.float32)
    rolling_arr = np.zeros((N_COUNTIES, N_YEARS, N_SECTORS), dtype=np.float32)
    macro_arr = np.zeros((N_COUNTIES, N_YEARS, len(MACRO_FEATURES)), dtype=np.float32)
    label_arr = np.zeros((N_COUNTIES, N_YEARS, N_SECTORS), dtype=np.int64)

    for county in counties:
        ci = county2idx[county]
        cdf = df_imp[df_imp["County"] == county].sort_values("Year")
        crdf = rolling_imp[rolling_imp["County"] == county].sort_values("Year")

        for year in years:
            yi = year2idx[year]
            row = cdf[cdf["Year"] == year]
            rrow = crdf[crdf["Year"] == year]
            if row.empty:
                continue

            for si, sector in enumerate(SECTOR_COLS):
                raw = row[sector].values[0]
                rol = rrow[sector].values[0]  # raw rolling-avg growth rate

                # Input features: normalize for LSTM
                sector_arr[ci, yi, si] = sector_scalers[sector].transform([[raw]])[0][0]
                rolling_arr[ci, yi, si] = sector_scalers[sector].transform([[rol]])[0][
                    0
                ]

                # CLASS_BINS[-inf, -0.05, 0.05, 0.20, +inf] are growth-rate thresholds
                label_arr[ci, yi, si] = np.searchsorted(CLASS_BINS[1:-1], rol)

            for fi, feat in enumerate(MACRO_FEATURES):
                raw = row[feat].values[0]
                macro_arr[ci, yi, fi] = macro_scalers[feat].transform([[raw]])[0][0]

    print(f"✓ Arrays: sector={sector_arr.shape}, labels={label_arr.shape}")

    # -------------------------------------------------------------------
    # QCEW arrays: employment_growth_rate and wage_growth_rate per sector
    # Shape: [N_COUNTIES, N_YEARS, N_SECTORS, 2]
    # For sectors with no QCEW coverage, values stay 0.0
    # -------------------------------------------------------------------
    print("Building QCEW arrays...")
    qcew_scalers = stats.qcew_scalers  # key: (sector, feature_type) → StandardScaler
    qcew_arr = np.zeros((N_COUNTIES, N_YEARS, N_SECTORS, 2), dtype=np.float32)

    for si, sector in enumerate(SECTOR_COLS):
        prefix = SECTOR_TO_QCEW.get(sector)
        if prefix is None:
            continue  # stays 0.0

        emp_col = f"{prefix}_employment_growth_rate"
        wage_col = f"{prefix}_wage_growth_rate"

        # Impute: ffill/bfill within county, then global mean
        df_qcew = df.copy()
        for col in [emp_col, wage_col]:
            for county in counties:
                mask = df_qcew["County"] == county
                df_qcew.loc[mask, col] = df_qcew.loc[mask, col].ffill().bfill()
            df_qcew[col] = df_qcew[col].fillna(stats.fill_means[col])

        # Fill array
        for county in counties:
            ci = county2idx[county]
            cdf = df_qcew[df_qcew["County"] == county].sort_values("Year")
            for year in years:
                yi = year2idx[year]
                row = cdf[cdf["Year"] == year]
                if row.empty:
                    continue
                for feat_idx, col in enumerate([emp_col, wage_col]):
                    raw = row[col].values[0]
                    norm = qcew_scalers[(sector, feat_idx)].transform([[raw]])[0][0]
                    qcew_arr[ci, yi, si, feat_idx] = norm

    print(f"✓ QCEW array built: {qcew_arr.shape}")

    # Verify corrected label distribution
    all_labels = label_arr.flatten()
    class_counts = np.bincount(all_labels, minlength=n_classes).astype(int)
    for i, (label, count) in enumerate(zip(CLASS_LABELS, class_counts)):
        print(f"  {label}: {count:,} ({count / len(all_labels) * 100:.1f}%)")

    # -------------------------------------------------------------------
    # Neighbor feature lookup
    # -------------------------------------------------------------------
    fips2ci = {}
    for county in counties:
        fips = county2fips.get(county)
        if fips:
            fips2ci[fips] = county2idx[county]

    # class weights
    # (train years only, so val/test labels never influence the loss weights)
    train_year_idx = [
        year2idx[y]
        for y in years
        if stats.split_years.train_start <= y <= stats.split_years.train_end
    ]
    class_counts_float = np.bincount(
        label_arr[:, train_year_idx, :].flatten(), minlength=n_classes
    ).astype(float)
    class_weights = torch.tensor(
        1.0 / (class_counts_float / class_counts_float.sum()), dtype=torch.float32
    )
    class_weights = class_weights / class_weights.sum() * n_classes
    print(f"\nClass weights: {class_weights.numpy().round(3)}")

    input_size = len(MACRO_FEATURES) + 1 + 1 + 1 + 2
    return TrainingData(
        counties=counties,
        years=years,
        county2idx=county2idx,
        year2idx=year2idx,
        county2fips=county2fips,
        fips2ci=fips2ci,
        sector_scalers=sector_scalers,
        macro_scalers=macro_scalers,
        sector_winsor_bounds=sector_winsor_bounds,
        qcew_scalers=qcew_scalers,
        sector_arr=sector_arr,
        rolling_arr=rolling_arr,
        macro_arr=macro_arr,
        label_arr=label_arr,
        qcew_arr=qcew_arr,
        class_weights=class_weights,
        input_size=input_size,
        split_years=stats.split_years,
    )


def get_neighbor_avg(data: TrainingData, ci, si, yi, n=3):
    county = data.counties[ci]
    fips = data.county2fips.get(county)
    if not fips:
        return 0.0
    neighbor_fips = GA_NEIGHBORS.get(fips, [])
    vals = []
    for nf in neighbor_fips[:n]:
        nci = data.fips2ci.get(nf)
        if nci is not None:
            vals.append(data.sector_arr[nci, yi, si])
    return float(np.mean(vals)) if vals else 0.0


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


def build_samples(
    data: TrainingData, split="train", seq_len=10, forecast_horizon=3, n_neighbors=3
):
    samples = []
    years_cfg = data.split_years
    max_start = len(data.years) - seq_len - forecast_horizon

    for ci in range(len(data.counties)):
        for si in range(len(SECTOR_COLS)):
            for t in range(max_start + 1):
                target_start = t + seq_len

                # A sample belongs to a split only if all its target years do.
                first_target = data.years[target_start]
                last_target = data.years[target_start + forecast_horizon - 1]
                if split == "train" and (
                    first_target >= years_cfg.train_start
                    and last_target <= years_cfg.train_end
                ):
                    pass
                elif split == "val" and (
                    years_cfg.train_end < last_target <= years_cfg.val_end
                ):
                    pass
                elif split == "test" and first_target >= years_cfg.test_start:
                    pass
                else:
                    continue

                x_seq = []
                for ti in range(t, t + seq_len):
                    macro_vec = data.macro_arr[ci, ti, :].tolist()
                    sector_val = float(data.sector_arr[ci, ti, si])
                    neighbor_val = get_neighbor_avg(data, ci, si, ti, n_neighbors)
                    imputed_mask = 0.0
                    # QCEW: employment_growth_rate and wage_growth_rate for this sector
                    qcew_emp = float(data.qcew_arr[ci, ti, si, 0])
                    qcew_wage = float(data.qcew_arr[ci, ti, si, 1])
                    x_seq.append(
                        macro_vec
                        + [sector_val, neighbor_val, imputed_mask, qcew_emp, qcew_wage]
                    )

                y_labels = data.label_arr[
                    ci, target_start : target_start + forecast_horizon, si
                ]
                if len(y_labels) < forecast_horizon:
                    continue

                samples.append((ci, si, t, np.array(x_seq, dtype=np.float32), y_labels))

    return samples
