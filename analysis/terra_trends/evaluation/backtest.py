"""Rolling labels and a leak-free backtest for the four growth buckets.

A forecast is made "at an origin year". BEA county GDP is published about two years late, so at origin
`o` the latest contribution value we can see is for year `o - LAG`. For horizon `h` the answer is the bucket
of the average contribution over the three years ending at `o + h`. Everything a model uses must come from
`visible()`, which hides every year after the last published one.
"""

from collections.abc import Callable
from dataclasses import dataclass
import warnings

import numpy as np

from ..data_prep.preprocessing import CLASS_BINS

LAG = 2  # years between an origin and the latest published county GDP year
HORIZONS = (1, 2, 3)
WINDOW = 3  # years averaged into one label
MIN_KNOWN = 2  # a label needs at least this many published years in its window
SHRINK_WEIGHT = 5  # pseudo-years of sector average mixed into a cell's own average
INVALID = -1

# predict(visible_contrib, years, fold, horizon) -> (bucket per [county, sector], confidence or None)
Predictor = Callable[
    [np.ndarray, list[int], "Fold", int], tuple[np.ndarray, np.ndarray | None]
]


@dataclass(frozen=True)
class Fold:
    origin: int
    lag: int = LAG

    @property
    def known_through(self) -> int:
        """Last year whose contribution value is published at this origin."""
        return self.origin - self.lag


def _nanmean(a: np.ndarray, axis) -> np.ndarray:
    """nanmean that returns NaN, without a warning, where nothing is finite."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def bucket(values: np.ndarray) -> np.ndarray:
    """Bucket 0-3 using the same cutoffs as the current model; NaN becomes INVALID."""
    out = np.searchsorted(CLASS_BINS[1:-1], values).astype(int)
    return np.where(np.isfinite(values), out, INVALID)


def make_folds(
    years: list[int],
    first_origin: int,
    last_origin: int | None = None,
    lag: int = LAG,
) -> list[Fold]:
    """One fold per origin year. The last origin leaves at least one year of answers to score."""
    last = last_origin if last_origin is not None else years[-1] - 1
    return [Fold(o, lag) for o in years if first_origin <= o <= last]


def visible(contrib: np.ndarray, years: list[int], fold: Fold) -> np.ndarray:
    """Copy of `contrib` [county, year, sector] with every year after `known_through` set to NaN."""
    out = contrib.copy()
    out[:, np.array(years) > fold.known_through, :] = np.nan
    return out


def rolling_label_values(
    contrib: np.ndarray,
    years: list[int],
    origin: int,
    horizon: int,
    known_through: int | None = None,
) -> np.ndarray:
    """Average contribution over the window ending at `origin + horizon`, [county, sector].

    Years after `known_through` count as unknown (None: use everything, which gives the truth to score
    against). Cells with fewer than MIN_KNOWN usable years are NaN.
    """
    target = origin + horizon
    cols = [
        years.index(y) for y in range(target - WINDOW + 1, target + 1) if y in years
    ]
    window = contrib[:, cols, :].copy()
    if known_through is not None:
        late = np.array([years[c] > known_through for c in cols])
        window[:, late, :] = np.nan
    n = np.isfinite(window).sum(axis=1)
    return np.where(n >= MIN_KNOWN, _nanmean(window, axis=1), np.nan)


def truth_buckets(
    contrib: np.ndarray, years: list[int], fold: Fold, horizon: int
) -> np.ndarray:
    """The bucket to score against, from all published values. INVALID where the window has too few values."""
    return bucket(rolling_label_values(contrib, years, fold.origin, horizon))


def training_labels(
    contrib: np.ndarray, years: list[int], fold: Fold, horizon: int
) -> dict[int, np.ndarray]:
    """Label values for earlier origins that were fully answered by `known_through`: {origin: [county, sector]}.

    Uses only visible years, so none of these labels depends on data a forecaster could not have had.
    """
    seen = visible(contrib, years, fold)
    return {
        t: rolling_label_values(seen, years, t, horizon, fold.known_through)
        for t in years
        if t + horizon <= fold.known_through
    }


def _sector_average(seen: np.ndarray) -> np.ndarray:
    return _nanmean(seen, axis=(0, 1))  # [sector]


def baseline_predictor(shrunk_cell_average: bool) -> Predictor:
    """The bar to beat. Known years in the window use the published value; unknown years use an average.

    The fill is the sector's average yearly contribution over visible years, or (shrunk_cell_average) the
    cell's own visible average pulled toward the sector average. No confidence is returned.
    """

    def predict(
        seen: np.ndarray, years: list[int], fold: Fold, horizon: int
    ) -> tuple[np.ndarray, np.ndarray | None]:
        sector_avg = _sector_average(seen)  # [S]
        fill = np.broadcast_to(sector_avg, seen.shape[::2]).copy()  # [C, S]
        if shrunk_cell_average:
            n = np.isfinite(seen).sum(axis=1)
            own = np.nan_to_num(_nanmean(seen, axis=1))
            fill = (n * own + SHRINK_WEIGHT * sector_avg) / (n + SHRINK_WEIGHT)
        target = fold.origin + horizon
        parts = []
        for y in range(target - WINDOW + 1, target + 1):
            known = (
                seen[:, years.index(y), :] if y in years else np.full_like(fill, np.nan)
            )
            parts.append(np.where(np.isfinite(known), known, fill))
        return bucket(np.mean(parts, axis=0)), None

    return predict


def score(
    pred: np.ndarray,
    truth: np.ndarray,
    confidence: np.ndarray | None = None,
    shares: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4),
) -> dict[str, float]:
    """Accuracy over cells with a valid truth. With confidence: accuracy on the most confident `shares`,
    and the share of cells that can be answered while staying at 80% accuracy (cov_at_80)."""
    ok = truth != INVALID
    hit = (pred == truth)[ok]
    out = {"n": float(ok.sum()), "accuracy": float(hit.mean()) if ok.any() else np.nan}
    if confidence is not None and ok.any():
        order = np.argsort(-confidence[ok], kind="stable")
        ranked = hit[order]
        for s in shares:
            k = max(int(s * len(ranked)), 1)
            out[f"top{int(s * 100)}"] = float(ranked[:k].mean())
        running = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
        reach = np.where(running >= 0.8)[0]
        out["cov_at_80"] = float((reach.max() + 1) / len(ranked)) if len(reach) else 0.0
    return out


def run_backtest(
    contrib: np.ndarray,
    years: list[int],
    folds: list[Fold],
    predict: Predictor,
    groups: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """Score `predict` on every fold and horizon. `groups` maps a name to a boolean mask over counties.

    Returns one row per (origin, horizon, group) with the `score` fields.
    """
    groups = {"all": np.ones(contrib.shape[0], bool), **(groups or {})}
    rows = []
    for fold in folds:
        seen = visible(contrib, years, fold)
        for h in HORIZONS:
            if fold.origin + h > years[-1]:
                continue
            pred, conf = predict(seen, years, fold, h)
            truth = truth_buckets(contrib, years, fold, h)
            for name, mask in groups.items():
                m = mask[:, None] & np.ones(truth.shape, bool)
                s = score(pred[m], truth[m], conf[m] if conf is not None else None)
                rows.append({"origin": fold.origin, "horizon": h, "group": name, **s})
    return rows


def summarise(
    rows: list[dict], key: str = "accuracy"
) -> dict[tuple[str, int], tuple[float, float]]:
    """Mean and standard deviation of `key` across origins, per (group, horizon)."""
    out: dict[tuple[str, int], tuple[float, float]] = {}
    for g, h in sorted({(r["group"], r["horizon"]) for r in rows}):
        vals = [
            r[key] for r in rows if r["group"] == g and r["horizon"] == h and key in r
        ]
        out[(g, h)] = (float(np.mean(vals)), float(np.std(vals)))
    return out
