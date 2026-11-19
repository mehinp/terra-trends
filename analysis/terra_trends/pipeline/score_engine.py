"""Rank every U.S. county for a business profile from the precomputed bundle.

The bundle (terra-trends-build-bundle) holds LSTM growth forecasts and survival
signals for every county, sector and horizon. A county's expected value is

    compound growth multiplier x survival probability

normalized to a 0-100 score across the counties ranked. The website's
scoreEngine.ts implements the same ranking in the browser from the same files,
so the API and the site agree.
"""

import argparse
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from ..models.survival import survival_probability
from ..paths import RUNTIME_BUNDLE_DIR

HORIZONS = ["1y", "3y", "5y"]

# Counties below this population have class probabilities pulled toward uniform
# when the bundle is built; they are flagged in the output notes.
POP_DAMPEN_THRESHOLD = 40_000


@dataclass(frozen=True)
class Bundle:
    sectors: list[str]
    horizons: list[str]
    forecast_fields: list[str]
    signal_fields: list[str]
    areas: list[dict]
    forecasts: np.ndarray  # [area, sector, horizon, field]
    signals: np.ndarray  # [area, sector, signal]


@lru_cache(maxsize=4)
def load_bundle(bundle_dir: str | Path = RUNTIME_BUNDLE_DIR) -> Bundle:
    bundle_dir = Path(bundle_dir)
    meta = json.loads((bundle_dir / "counties.json").read_text())
    n_areas, n_sectors = len(meta["areas"]), len(meta["sectors"])
    forecasts = np.fromfile(bundle_dir / "forecasts.bin", dtype="<f4").reshape(
        n_areas, n_sectors, len(meta["horizons"]), len(meta["forecast_fields"])
    )
    signals = np.fromfile(bundle_dir / "signals.bin", dtype="<f4").reshape(
        n_areas, n_sectors, len(meta["signal_fields"])
    )
    return Bundle(
        sectors=meta["sectors"],
        horizons=meta["horizons"],
        forecast_fields=meta["forecast_fields"],
        signal_fields=meta["signal_fields"],
        areas=meta["areas"],
        forecasts=forecasts,
        signals=signals,
    )


def _tier(expected_value: float) -> str:
    if expected_value >= 0.9:
        return "Strong Expand"
    if expected_value >= 0.7:
        return "Cautious Expand"
    if expected_value >= 0.5:
        return "Watch"
    return "Avoid"


def score_all_counties(
    sector: str,
    current_revenue: float,
    employee_count: int,
    founding_year: int,
    horizon: str = "3y",
    bundle: Bundle | None = None,
    current_year: int | None = None,
) -> list[dict]:
    """Ranked counties (best first); counties without a forecast come last."""
    bundle = bundle or load_bundle()
    if sector not in bundle.sectors or horizon not in bundle.horizons:
        raise ValueError(f"Unsupported sector or horizon: {sector} / {horizon}")
    s, h = bundle.sectors.index(sector), bundle.horizons.index(horizon)
    field = {name: i for i, name in enumerate(bundle.forecast_fields)}
    business_age = max(0, (current_year or date.today().year) - founding_year)

    rows = []
    for a, area in enumerate(bundle.areas):
        values = bundle.forecasts[a, s, h]
        pop = area["pop"]
        row = {
            "rank": 0,
            "id": a + 1,
            "fips": area["fips"],
            "state": area["state"],
            "county": area["name"],
            "population": int(pop) if pop else 0,
        }
        compound = float(values[field["compound_multiplier"]])
        if np.isnan(compound):
            rows.append(
                row
                | {
                    "score": 0.0,
                    "tier": "",
                    "survival_prob": 0.0,
                    "revenue_score": 0.0,
                    "projected_revenue": 0.0,
                    "sector_growth_pct": 0.0,
                    "annual_growth_rate": 0.0,
                    "economic_adjustment": 0.0,
                    "p_shrinking": 0.0,
                    "p_flat": 0.0,
                    "p_moderate": 0.0,
                    "p_strong": 0.0,
                    "status": "error",
                    "notes": f"No forecast for ({area['name']}, {sector}, {horizon})",
                    "_expected": np.nan,
                }
            )
            continue

        signals = {
            name: float(bundle.signals[a, s, k])
            for k, name in enumerate(bundle.signal_fields)
        }
        p_survival = survival_probability(
            sector, business_age, employee_count, horizon, signals
        )

        def f(name: str, digits: int, scale: float = 1.0) -> float:
            return round(float(values[field[name]]) * scale, digits)

        rows.append(
            row
            | {
                "score": 0.0,
                "tier": "",
                "survival_prob": round(p_survival, 4),
                "revenue_score": f("revenue_score", 4),
                "projected_revenue": round(current_revenue * compound, 2)
                if current_revenue > 0
                else 0.0,
                "sector_growth_pct": f("total_growth", 2, 100),
                "annual_growth_rate": f("annual_growth_rate", 2, 100),
                "economic_adjustment": f("economic_adjustment", 3),
                "p_shrinking": f("p_shrinking", 3),
                "p_flat": f("p_flat", 3),
                "p_moderate": f("p_moderate", 3),
                "p_strong": f("p_strong", 3),
                "status": "ok",
                "notes": "pop_dampened"
                if pop is not None and pop < POP_DAMPEN_THRESHOLD
                else "",
                "_expected": compound * p_survival,
            }
        )

    ok = [r for r in rows if r["status"] == "ok"]
    if ok:
        low = min(r["_expected"] for r in ok)
        high = max(r["_expected"] for r in ok)
        spread = high - low if high > low else 1.0
        for r in ok:
            r["score"] = round((r["_expected"] - low) / spread * 100, 2)
            r["tier"] = _tier(r["_expected"])

    rows.sort(key=lambda r: (r["status"] != "ok", -r["score"]))
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
        del r["_expected"]
    return rows


def predict(
    sector: str,
    current_revenue: float,
    employee_count: int,
    founding_year: int,
    horizon: str = "3y",
) -> list[dict]:
    """API entry point: every county ranked for the given business."""
    return score_all_counties(
        sector, current_revenue, employee_count, founding_year, horizon
    )


def print_summary(rows: list[dict], sector: str, horizon: str, top_n: int = 10):
    ranked = [r for r in rows if r["status"] == "ok"]
    print(f"\n{sector} — {horizon} horizon — {len(ranked):,} counties ranked")
    header = f"  {'Rank':<5} {'County':<32} {'Score':>6}  {'Survival':>8}  {'Growth':>7}  {'Tier':<16}  {'Pop':>10}"

    def show(r: dict) -> None:
        print(
            f"  {r['rank']:<5} {r['county']:<32} {r['score']:>6.1f}  "
            f"{r['survival_prob']:>8.3f}  {r['sector_growth_pct']:>6.1f}%  "
            f"{r['tier']:<16}  {r['population']:>10,}"
        )

    print(header)
    for r in ranked[:top_n]:
        show(r)
    print("  ...")
    for r in ranked[-5:]:
        show(r)


def main():
    parser = argparse.ArgumentParser(description="Rank U.S. counties for a business")
    parser.add_argument("--sector", required=True, help="Business sector")
    parser.add_argument("--revenue", type=float, default=500000)
    parser.add_argument("--employees", type=int, default=10)
    parser.add_argument("--founding-year", type=int, default=2015)
    parser.add_argument("--horizon", default="3y", choices=HORIZONS)
    args = parser.parse_args()
    rows = predict(
        args.sector, args.revenue, args.employees, args.founding_year, args.horizon
    )
    print_summary(rows, args.sector, args.horizon)


if __name__ == "__main__":
    main()
