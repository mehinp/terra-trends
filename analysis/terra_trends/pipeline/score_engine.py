"""Rank every U.S. county for a business profile from the precomputed bundle.

This is the command-line and API entry point. The scoring itself is
`bundle_scoring.score_bundle`: growth multiplier x survival probability, rescaled
to 0-100 across the counties ranked. The website's scoreEngine.ts reads the same
bundle and the same constants, and a parity fixture checked by both test suites
keeps the API and the site in agreement.
"""

import argparse
from functools import lru_cache
from pathlib import Path

from ..paths import RUNTIME_BUNDLE_DIR
from .bundle_scoring import Bundle, score_bundle

HORIZONS = ["1y", "3y", "5y"]


@lru_cache(maxsize=4)
def load_bundle(bundle_dir: str | Path = RUNTIME_BUNDLE_DIR) -> Bundle:
    return Bundle(bundle_dir)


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
    return score_bundle(
        sector,
        current_revenue,
        employee_count,
        founding_year,
        horizon,
        bundle or load_bundle(),
        current_year,
    )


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
