"""Monthly county-sector employment forecaster (QCEW target, no annual inputs).

Every input and label is monthly (QCEW wages and establishment counts are
quarterly and carried forward through each quarter).

Task
  For a county and private NAICS sector, a 24-month history predicts whether
  employment growth over the next 3, 6 and 12 months lands in the bottom,
  lower-middle, upper-middle or top quarter of training outcomes.

Labels
  y_h(t) = log(level[t+h] / level[t]) with level = trailing 3-month mean of
  employment. Both levels use only months at or before their own date, so the
  label never reuses a month that is part of the input window.
  label_mode "relative" subtracts the same-sector cross-county mean for the same
  months, removing shocks every county shares (seasonality, 2008, COVID).

Splits (chronological by the last month a label uses)
  train  label ends by 2018-12
  val    label ends 2019-01 .. 2020-12
  test   label ends after 2020-12
All scalers, winsor bounds and class cut points use training months only.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data_prep.external_features import EXTERNAL_DIR
from ..data_prep.geography import GA_NEIGHBORS
from ..models.model import TerraLSTM
from ..paths import MERGED_DATA_PATH
from ..data_prep.preprocessing import IGNORE_INDEX, _ffill_years, _window_mean
from .training import (
    multi_step_loss,
    rank_correlation,
    score,
    select_device,
)

SECTORS = [
    "11", "21", "22", "23", "31-33", "42", "44-45", "48-49", "51", "52",
    "53", "54", "55", "56", "61", "62", "71", "72", "81",
]  # fmt: skip
FIRST_YEAR = 2002
N_MONTHS = 22 * 12
HORIZONS = (3, 6, 12)
SEQ_LEN = 24
MIN_LEVEL = 10  # ignore county-sector cells with fewer than 10 jobs
TRAIN_END = (2018 - FIRST_YEAR) * 12 + 11  # index of 2018-12
VAL_END = (2020 - FIRST_YEAR) * 12 + 11  # index of 2020-12
FIRST_ORIGIN = 35  # needs 12 months of history before the first window month
N_CLASSES = 4
GROUPS = ("macro_national", "macro_state", "bizapps", "local")


def month_index(year, month):
    return (np.asarray(year) - FIRST_YEAR) * 12 + (np.asarray(month) - 1)


def log_change(level: np.ndarray, lag: int) -> np.ndarray:
    """log(level[t] / level[t-lag]) along axis 1; NaN where undefined."""
    out = np.full(level.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = level[:, lag:] / level[:, :-lag]
        out[:, lag:] = np.where(ratio > 0, np.log(ratio), np.nan)
    return out


@dataclass
class MonthlyData:
    counties: list[str]
    features: torch.Tensor  # [C, M, S, F]
    feature_names: list[str]
    labels: np.ndarray  # [C, M, S, H] class ids or IGNORE_INDEX
    persistence: np.ndarray  # [C, M, S, H] class of trailing growth, -1 unknown
    valid: np.ndarray  # [C, M, S] origin usable (level, window coverage)
    cuts: np.ndarray  # [H, 3] training quartile cut points
    class_growth: np.ndarray  # [H, 4] mean training growth per class
    scalers: dict


def _qcew(counties: list[str], geoids: dict[str, int]):
    """Monthly employment [C,M,S], quarterly establishments and wages ffilled."""
    q = pd.concat(
        pd.read_parquet(p) for p in sorted((EXTERNAL_DIR / "qcew").glob("*.parquet"))
    )
    q["area_fips"] = q["area_fips"].astype(int)
    index = {geoids[c]: i for i, c in enumerate(counties)}
    sector_index = {s: i for i, s in enumerate(SECTORS)}
    shape = (len(counties), N_MONTHS, len(SECTORS))
    emp, estabs, wage = (np.full(shape, np.nan) for _ in range(3))
    rows = q[(q["own_code"] == 5) & (q["agglvl_code"] == 74)]
    rows = rows[rows["industry_code"].isin(SECTORS) & rows["area_fips"].isin(index)]
    ci = rows["area_fips"].map(index).to_numpy()
    si = rows["industry_code"].map(sector_index).to_numpy()
    for k in (1, 2, 3):
        month = month_index(rows["year"], (rows["qtr"] - 1) * 3 + k)
        level = rows[f"month{k}_emplvl"].to_numpy(dtype=float)
        keep = level > 0
        emp[ci[keep], month[keep], si[keep]] = level[keep]
        for target, column in ((estabs, "qtrly_estabs"), (wage, "avg_wkly_wage")):
            values = rows[column].to_numpy(dtype=float)
            ok = values > 0
            target[ci[ok], month[ok], si[ok]] = values[ok]
    totals = np.full((len(counties), N_MONTHS), np.nan)
    rows = q[
        (q["own_code"] == 0) & (q["agglvl_code"] == 70) & q["area_fips"].isin(index)
    ]
    ci = rows["area_fips"].map(index).to_numpy()
    for k in (1, 2, 3):
        month = month_index(rows["year"], (rows["qtr"] - 1) * 3 + k)
        level = rows[f"month{k}_emplvl"].to_numpy(dtype=float)
        keep = level > 0
        totals[ci[keep], month[keep]] = level[keep]
    return emp, _ffill_years(estabs), _ffill_years(wage), totals


def _national_series() -> dict[str, np.ndarray]:
    series = pd.read_csv(EXTERNAL_DIR / "bls_series.csv")
    series = series[series["year"] <= FIRST_YEAR + 21]
    series["m"] = month_index(series["year"], series["month"])
    wide = series.pivot_table(index="m", columns="series", values="value")
    return {str(name): wide[name].reindex(range(N_MONTHS)).to_numpy() for name in wide}


def _exogenous(group: str, counties: list[str], geoids, emp_total) -> dict:
    """Monthly exogenous channels: name -> [M] or [C, M] arrays (unscaled)."""
    channels: dict[str, np.ndarray] = {}

    def growth(a, lag=12):
        return log_change(a[None, :], lag)[0]

    if group in ("macro_national", "macro_state"):
        s = _national_series()
        if group == "macro_national":
            channels["us_unrate"] = s["US_UNRATE"]
            channels["us_unrate_chg12"] = s["US_UNRATE"] - np.roll(s["US_UNRATE"], 12)
            channels["us_cpi_12m"] = growth(s["US_CPI"])
            channels["us_payroll_12m"] = growth(s["US_NONFARM"])
            channels["us_openings"] = s["US_JOLTS_OPENINGS_RATE"]
            months = pd.period_range("2002-01", periods=N_MONTHS, freq="M")
            recession = np.zeros(N_MONTHS)
            for start, end in (("2007-12", "2009-06"), ("2020-02", "2020-04")):
                recession[(months >= pd.Period(start)) & (months <= pd.Period(end))] = 1
            channels["us_recession"] = recession
        else:
            channels["ga_unrate"] = s["GA_UNRATE"]
            channels["ga_unrate_chg12"] = s["GA_UNRATE"] - np.roll(s["GA_UNRATE"], 12)
            channels["ga_payroll_12m"] = growth(s["GA_NONFARM"])
            channels["ga_employment_12m"] = growth(s["GA_EMPLOYMENT"])
    elif group == "bizapps":
        bfs = pd.read_csv(EXTERNAL_DIR / "bfs_monthly.csv")
        bfs = bfs[(bfs["sa"] == "U") & (bfs["naics_sector"] == "TOTAL")]
        names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]  # fmt: skip
        out = {}
        for series in ("BA_BA", "BA_HBA"):
            row = bfs[(bfs["geo"] == "GA") & (bfs["series"] == series)]
            values = np.full(N_MONTHS, np.nan)
            for _, r in row.iterrows():
                for k, name in enumerate(names):
                    m = (int(r["year"]) - FIRST_YEAR) * 12 + k
                    if 0 <= m < N_MONTHS:
                        values[m] = pd.to_numeric(r[name], errors="coerce")
            out[series] = values
        channels["ga_applications_12m"] = growth(out["BA_BA"])
        channels["ga_applications_log"] = np.log(out["BA_BA"])
        channels["ga_high_propensity"] = out["BA_HBA"] / out["BA_BA"]
    elif group == "local":
        zillow = pd.read_csv(EXTERNAL_DIR / "zillow_zhvi_county.csv")
        zillow = zillow[zillow["StateCodeFIPS"] == 13]
        zillow["GeoID"] = 13000 + zillow["MunicipalCodeFIPS"].astype(int)
        homes = np.full((len(counties), N_MONTHS), np.nan)
        position = {geoids[c]: i for i, c in enumerate(counties)}
        dates = [c for c in zillow.columns if c[:2] in ("19", "20") and c[4] == "-"]
        for _, row in zillow.iterrows():
            if row["GeoID"] not in position:
                continue
            for d in dates:
                m = (int(d[:4]) - FIRST_YEAR) * 12 + int(d[5:7]) - 1
                if 0 <= m < N_MONTHS:
                    homes[position[row["GeoID"]], m] = row[d]
        channels["home_value_12m"] = log_change(homes, 12)
        # Permits: only counties reporting steadily (coverage jumps in 2022).
        files = sorted((EXTERNAL_DIR / "bps").glob("*.parquet"))
        permits = pd.concat(pd.read_parquet(p) for p in files)
        permits["GeoID"] = permits["county_fips"].astype(int)
        permits["units"] = permits[
            ["units_1unit", "units_2", "units_3_4", "units_5plus"]
        ].sum(axis=1)
        steady = permits[permits["year"] <= 2021].groupby("GeoID")["year"].nunique()
        steady = set(steady[steady >= 18].index)
        units = np.full((len(counties), N_MONTHS), np.nan)
        for _, r in permits[permits["GeoID"].isin(steady)].iterrows():
            if r["GeoID"] in position:
                units[position[r["GeoID"]], int(month_index(r["year"], r["month"]))] = (
                    r["units"]
                )
        trailing = _window_mean(np.nan_to_num(units)[:, :, None], range(-11, 1), 12)[
            :, :, 0
        ]
        trailing[np.isnan(units).all(axis=1)] = np.nan
        jobs = emp_total
        channels["permits_per_1k_jobs"] = trailing * 12 / jobs * 1000
    return channels


def build_monthly(
    groups: tuple[str, ...] = (),
    label_mode: str = "relative",
    merged_path: str | Path = MERGED_DATA_PATH,
    drop: tuple[str, ...] = (),
) -> MonthlyData:
    if label_mode not in ("absolute", "relative"):
        raise ValueError("label_mode must be 'absolute' or 'relative'")
    frame = pd.read_csv(merged_path, usecols=["GeoID", "County"]).drop_duplicates()
    counties = sorted(frame["County"])
    geoids = dict(zip(frame["County"], frame["GeoID"].astype(int)))
    C, S, M, H = len(counties), len(SECTORS), N_MONTHS, len(HORIZONS)

    emp, estabs, wage, totals = _qcew(counties, geoids)
    level = _window_mean(emp, range(-2, 1), 2)  # trailing 3-month mean
    level_total = _window_mean(totals[:, :, None], range(-2, 1), 2)[:, :, 0]
    level = np.where(level >= MIN_LEVEL, level, np.nan)

    # ---- features (unscaled) ----
    own = {
        "g1": log_change(level, 1),
        "g3": log_change(level, 3),
        "g6": log_change(level, 6),
        "g12": log_change(level, 12),
        "size": np.log(level),
        "estabs_g12": log_change(estabs, 12),
        "wage_g12": log_change(wage, 12),
    }
    total_g3 = log_change(level_total[:, :, None], 3)[:, :, 0]
    total_g12 = log_change(level_total[:, :, None], 12)[:, :, 0]

    fips = {geoids[c]: i for i, c in enumerate(counties)}
    neighbors = [
        [fips[f] for f in GA_NEIGHBORS.get(geoids[c], []) if f in fips]
        for c in counties
    ]

    def neighbor_mean(a):
        out = np.full(a.shape, np.nan)
        for ci, adjacent in enumerate(neighbors):
            if adjacent:
                with np.errstate(all="ignore"):
                    out[ci] = np.nanmean(a[adjacent], axis=0)
        return out

    import warnings

    warnings.simplefilter("ignore", RuntimeWarning)
    own["nb_g3"] = neighbor_mean(own["g3"])
    own["nb_g12"] = neighbor_mean(own["g12"])

    names = list(own)
    names += ["county_g3", "county_g12", "imputed", "month_sin", "month_cos"]
    cols = [own[n] for n in own]
    cols += [
        np.broadcast_to(total_g3[:, :, None], (C, M, S)),
        np.broadcast_to(total_g12[:, :, None], (C, M, S)),
        np.isnan(emp).astype(float),
    ]
    month_of_year = np.arange(M) % 12
    for fn in (np.sin, np.cos):
        cols.append(
            np.broadcast_to(
                fn(2 * np.pi * month_of_year / 12)[None, :, None], (C, M, S)
            )
        )
    for group in groups:
        for name, series in _exogenous(group, counties, geoids, level_total).items():
            full = series if series.ndim == 2 else series[None, :]
            cols.append(np.broadcast_to(full[:, :, None], (C, M, S)))
            names.append(name)
    keep = [k for k, name in enumerate(names) if name not in drop]
    names = [names[k] for k in keep]
    stack = np.stack([cols[k] for k in keep], axis=-1).astype(float)

    # ---- scale on training months only; flags/seasonal columns stay as is ----
    train_months = np.arange(M) <= TRAIN_END
    scalers = {}
    passthrough = {"imputed", "month_sin", "month_cos"}
    for k, name in enumerate(names):
        if name in passthrough:
            continue
        channel = stack[:, :, :, k]
        sample = channel[:, train_months]
        sample = sample[np.isfinite(sample)]
        if sample.size == 0:
            scalers[name] = (0.0, 1.0, -np.inf, np.inf)
            stack[:, :, :, k] = 0.0
            continue
        lo, hi = np.percentile(sample, [1, 99])
        clipped = np.clip(sample, lo, hi)
        mean, std = float(clipped.mean()), float(clipped.std()) or 1.0
        scalers[name] = (mean, std, float(lo), float(hi))
        stack[:, :, :, k] = np.nan_to_num((np.clip(channel, lo, hi) - mean) / std)
    features = torch.tensor(stack.astype(np.float32))

    # ---- labels and baseline ----
    labels = np.full((C, M, S, H), IGNORE_INDEX, dtype=np.int64)
    persistence = np.full((C, M, S, H), -1, dtype=np.int64)
    cuts = np.zeros((H, 3))
    class_growth = np.zeros((H, N_CLASSES))
    origins = np.arange(M)
    for hi, h in enumerate(HORIZONS):
        future = np.full(level.shape, np.nan)
        future[:, : M - h] = log_change(level, h)[:, h:]  # growth t -> t+h at t
        trailing = log_change(level, h)  # growth t-h -> t at t
        if label_mode == "relative":
            for array in (future, trailing):
                counts = np.isfinite(array).sum(axis=0, keepdims=True)
                mean = np.nanmean(array, axis=0, keepdims=True)
                array -= np.where(counts >= 10, mean, np.nan)
        usable = (origins + h <= TRAIN_END) & (origins >= FIRST_ORIGIN)
        train_values = future[:, usable][np.isfinite(future[:, usable])]
        cuts[hi] = np.quantile(train_values, [0.25, 0.5, 0.75])
        classes = np.searchsorted(cuts[hi], future)
        labels[:, :, :, hi] = np.where(np.isfinite(future), classes, IGNORE_INDEX)
        persist = np.searchsorted(cuts[hi], trailing)
        persistence[:, :, :, hi] = np.where(np.isfinite(trailing), persist, -1)
        train_classes = classes[:, usable][np.isfinite(future[:, usable])]
        for c in range(N_CLASSES):
            class_growth[hi, c] = train_values[train_classes == c].mean()

    # An origin is usable with a valid level now and a mostly observed window.
    present = np.isfinite(emp).astype(float)
    csum = np.concatenate([np.zeros((C, 1, S)), np.cumsum(present, axis=1)], axis=1)
    covered = np.zeros((C, M, S))
    covered[:, SEQ_LEN - 1 :] = csum[:, SEQ_LEN:] - csum[:, : M - SEQ_LEN + 1]
    valid = np.isfinite(level) & (covered >= SEQ_LEN // 2)

    return MonthlyData(
        counties,
        features,
        names,
        labels,
        persistence,
        valid,
        cuts,
        class_growth,
        scalers,
    )


def split_origins(split: str, stride: int) -> np.ndarray:
    """Origin months whose labels (up to 12 months ahead) fall in the split."""
    last = np.arange(N_MONTHS) + max(HORIZONS)
    origin = np.arange(N_MONTHS)
    ok = (origin >= FIRST_ORIGIN) & (last < N_MONTHS)
    if split == "train":
        ok &= last <= TRAIN_END
    elif split == "val":
        ok &= (last > TRAIN_END) & (last <= VAL_END)
    else:
        ok &= last > VAL_END
    return origin[ok][::stride]


def select_samples(
    data: MonthlyData, split: str, stride: int, december_only: bool = False
):
    origins = split_origins(split, 1)
    if december_only:
        origins = origins[origins % 12 == 11]  # one origin per year, like the BEA data
    else:
        origins = origins[::stride]
    mask = data.valid[:, origins, :] & (
        data.labels[:, origins, :, :] != IGNORE_INDEX
    ).any(axis=-1)
    ci, ti, si = np.nonzero(mask)
    return ci, origins[ti], si


def gather(data: MonthlyData, ci, t, si, device):
    """Input windows [B, SEQ_LEN, F] for sample indices."""
    steps = torch.as_tensor(t)[:, None] + torch.arange(-SEQ_LEN + 1, 1)[None, :]
    x = data.features[torch.as_tensor(ci)[:, None], steps, torch.as_tensor(si)[:, None]]
    y = torch.as_tensor(data.labels[ci, t, si])
    return x.to(device), y.to(device)


def evaluate(model, data, split, stride, device, batch=4096):
    ci, t, si = select_samples(data, split, stride)
    model.eval()
    predicted, expected = [], []
    with torch.no_grad():
        for start in range(0, len(ci), batch):
            sl = slice(start, start + batch)
            x, _ = gather(data, ci[sl], t[sl], si[sl], device)
            logits = model(
                torch.as_tensor(ci[sl]).to(device),
                torch.as_tensor(si[sl]).to(device),
                torch.zeros(len(x), dtype=torch.long, device=device),
                x,
            ).cpu()
            probabilities = torch.softmax(logits, dim=-1)
            predicted.append(logits.argmax(-1).numpy())
            classes = torch.arange(N_CLASSES, dtype=probabilities.dtype)
            expected.append((probabilities * classes).sum(-1).numpy())
    pred, exp = np.concatenate(predicted), np.concatenate(expected)
    truth = data.labels[ci, t, si]
    persist = data.persistence[ci, t, si]
    persist = np.where(persist < 0, 1, persist)
    years = FIRST_YEAR + t // 12
    result = {
        "N": int(len(ci)),
        "model": score(truth, pred),
        "baseline_persistence": score(truth, persist),
        "rank_corr": rank_correlation(si, t, truth, exp),
        "rank_corr_persistence": rank_correlation(si, t, truth, persist.astype(float)),
        "per_horizon": {
            f"+{h}m": {
                "model": score(truth[:, k], pred[:, k]),
                "persistence": score(truth[:, k], persist[:, k]),
            }
            for k, h in enumerate(HORIZONS)
        },
        "by_origin_year": {
            str(y): {
                "F1": score(truth[years == y], pred[years == y]).get("F1_macro"),
                "persistence_F1": score(truth[years == y], persist[years == y]).get(
                    "F1_macro"
                ),
                "rank_corr": rank_correlation(si, t, truth, exp, years == y),
            }
            for y in sorted(set(years.tolist()))
        },
    }
    crash = (years == 2020) & (t % 12 < 6)
    if crash.any():
        result["covid_origins_2020_h1"] = {
            "F1": score(truth[crash], pred[crash]).get("F1_macro"),
            "persistence_F1": score(truth[crash], persist[crash]).get("F1_macro"),
            "rank_corr": rank_correlation(si, t, truth, exp, crash),
        }
    return result


def train_monthly(
    groups: tuple[str, ...] = (),
    label_mode: str = "relative",
    epochs: int = 25,
    stride: int = 2,
    seed: int = 0,
    patience: int = 5,
    data: MonthlyData | None = None,
    december_only: bool = False,
    drop: tuple[str, ...] = (),
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device()
    data = data or build_monthly(groups, label_mode, drop=drop)
    config = {
        "hidden_size": 64, "num_layers": 2, "dropout": 0.4,
        "sector_emb_dim": 8, "county_emb_dim": 16, "year_emb_dim": 0,
        "input_size": data.features.shape[-1], "forecast_horizon": len(HORIZONS),
        "seq_len": SEQ_LEN, "n_sectors": len(SECTORS),
        "n_counties": len(data.counties), "n_years": 22, "n_classes": N_CLASSES,
    }  # fmt: skip
    model = TerraLSTM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    train = select_samples(data, "train", stride, december_only)
    val = select_samples(data, "val", stride, december_only)
    batch = 1024
    best, best_state, stale = float("inf"), None, 0
    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(train[0]))
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            ci, t, si = train[0][idx], train[1][idx], train[2][idx]
            x, y = gather(data, ci, t, si, device)
            logits = model(
                torch.as_tensor(ci).to(device),
                torch.as_tensor(si).to(device),
                torch.zeros(len(idx), dtype=torch.long, device=device),
                x,
            )
            loss = multi_step_loss(criterion, logits, y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            total, count = 0.0, 0
            for start in range(0, len(val[0]), 4096):
                sl = slice(start, start + 4096)
                x, y = gather(data, val[0][sl], val[1][sl], val[2][sl], device)
                logits = model(
                    torch.as_tensor(val[0][sl]).to(device),
                    torch.as_tensor(val[2][sl]).to(device),
                    torch.zeros(len(x), dtype=torch.long, device=device),
                    x,
                )
                total += multi_step_loss(criterion, logits, y).item() * len(x)
                count += len(x)
        val_loss = total / count
        if val_loss < best:
            best, stale = val_loss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    metrics = {
        "groups": list(groups),
        "label_mode": label_mode,
        "december_only": december_only,
        "n_inputs": config["input_size"],
        "epochs_run": epoch,
        "best_val_loss": best,
        "n_train": int(len(train[0])),
        "val": evaluate(model, data, "val", stride, device),
        "test": evaluate(model, data, "test", stride, device),
    }
    return model, config, data, metrics


def main():
    parser = argparse.ArgumentParser(description="Monthly QCEW employment forecaster")
    parser.add_argument("--out", default="monthly_results")
    parser.add_argument("--labels", nargs="+", default=["relative", "absolute"])
    parser.add_argument(
        "--groups", nargs="*", default=None,
        help="Exogenous groups per run, e.g. --groups none local macro_national+macro_state",
    )  # fmt: skip
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = args.groups if args.groups else ["none"]
    results = []
    for label_mode in args.labels:
        for spec in specs:
            groups = () if spec == "none" else tuple(spec.split("+"))
            started = time.time()
            _, _, _, metrics = train_monthly(
                groups, label_mode, args.epochs, args.stride
            )
            metrics["seconds"] = round(time.time() - started)
            results.append(metrics)
            t = metrics["test"]
            print(
                f"{label_mode:<9} {spec:<28} in={metrics['n_inputs']:>2} "
                f"test F1={t['model']['F1_macro']:.3f} (persist {t['baseline_persistence']['F1_macro']:.3f}) "
                f"rank={t['rank_corr']:.3f} (persist {t['rank_corr_persistence']:.3f}) "
                f"{metrics['seconds']}s",
                flush=True,
            )
            (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
