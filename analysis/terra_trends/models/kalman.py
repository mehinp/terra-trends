"""Causal Kalman smoothing of the noisy county x sector contribution series.

Each county-sector series is modelled as a slowly moving level (AR(1)) observed with noise. The
filtered level is a denoised summary of a cell's own history that can be fed to a classifier.
The filter only looks backward in time, and its two parameters are chosen per sector from the
visible years, so values for a given year never depend on later data.
"""

from dataclasses import dataclass

import numpy as np

PHI_GRID = (0.0, 0.3, 0.6, 0.8, 0.9, 0.97)  # persistence of the level
V_GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)  # share of variance that is real signal


@dataclass
class KalmanLevels:
    level: np.ndarray  # filtered level [county, year, sector], in standardised units
    variance: np.ndarray  # variance of the filtered level, same shape
    phi: np.ndarray  # chosen persistence per sector
    signal_share: (
        np.ndarray
    )  # chosen share of variance treated as real signal (v) per sector


def standardise(
    contrib: np.ndarray, fit: slice, winsor: tuple[float, float] = (1, 99)
) -> np.ndarray:
    """Clip each sector to its percentile range and z-score it, using only the years in `fit`."""
    lo = np.nanpercentile(contrib[:, fit], winsor[0], axis=(0, 1))
    hi = np.nanpercentile(contrib[:, fit], winsor[1], axis=(0, 1))
    clipped = np.clip(contrib, lo, hi)
    sd = np.nanstd(clipped[:, fit], axis=(0, 1))
    sd = np.where(sd > 0, sd, 1.0)
    mu = np.nanmean(clipped[:, fit], axis=(0, 1))
    return (clipped - mu) / sd


def kalman_cube(scaled: np.ndarray, fit: slice) -> KalmanLevels:
    """Run the filter on standardised series `scaled` [county, year, sector] (NaN = missing).

    For each sector, (phi, v) is picked from the grids by one-step-ahead prediction error over the
    years in `fit` only. Noise variances follow from the standardisation: R = 1 - v, Q = v (1 - phi^2).
    """
    n_county, n_year, n_sector = scaled.shape
    level = np.zeros((n_county, n_year, n_sector))
    variance = np.ones((n_county, n_year, n_sector))
    phis = np.zeros(n_sector)
    shares = np.zeros(n_sector)
    for s in range(n_sector):
        x = scaled[:, :, s]
        best: tuple[float, float, float, np.ndarray, np.ndarray] | None = None
        for phi in PHI_GRID:
            for v in V_GRID:
                noise, drift = 1.0 - v, v * (1 - phi**2)
                m = np.zeros(n_county)
                p = np.full(n_county, v)
                lv = np.zeros((n_county, n_year))
                vr = np.zeros((n_county, n_year))
                err, cnt = 0.0, 0
                for t in range(n_year):
                    m_pred, p_pred = phi * m, phi**2 * p + drift
                    seen = np.isfinite(x[:, t])
                    if fit.start < t < fit.stop:
                        err += float(((x[seen, t] - m_pred[seen]) ** 2).sum())
                        cnt += int(seen.sum())
                    gain = p_pred / (p_pred + noise)
                    m = np.where(
                        seen, m_pred + gain * (np.nan_to_num(x[:, t]) - m_pred), m_pred
                    )
                    p = np.where(seen, (1 - gain) * p_pred, p_pred)
                    lv[:, t], vr[:, t] = m, p
                score = err / max(cnt, 1)
                if best is None or score < best[0]:
                    best = (score, phi, v, lv, vr)
        assert best is not None
        _, phis[s], shares[s], level[:, :, s], variance[:, :, s] = best
    return KalmanLevels(level=level, variance=variance, phi=phis, signal_share=shares)
