"""Rank every US county area for a business, from the data bundle.

This is the command-line and API entry point. The scoring itself lives in
`bundle_scoring.py`, which is the same arithmetic the browser runs, so the API, the CLI and
the website always agree.
"""

import argparse

from .bundle_scoring import Bundle, score_bundle

HORIZONS = ["1y", "3y", "5y"]

_bundle: Bundle | None = None


def _load_bundle() -> Bundle:
    global _bundle
    if _bundle is None:
        _bundle = Bundle()
    return _bundle


def print_summary(rows: list[dict], sector: str, horizon: str, top_n: int = 10):
    ok = [r for r in rows if r["status"] == "ok"]
    print(f"\n{'=' * 78}")
    print(f"  TOP {top_n} OF {len(ok):,} AREAS - {sector[:40]} ({horizon})")
    print(f"{'=' * 78}")
    print(
        f"  {'Rank':<5} {'County':<28} {'Score':>6}  {'Survival':>8}  "
        f"{'Growth':>7}  {'Tier':<16} {'Pop':>10}"
    )
    print(f"  {'-' * 74}")
    for r in ok[:top_n] + ok[-5:]:
        print(
            f"  {r['rank']:<5} {r['county'][:28]:<28} {r['score']:>6.1f}  "
            f"{r['survival_prob']:>8.3f}  {r['sector_growth_pct']:>6.1f}%  "
            f"{r['tier']:<16} {r['population']:>10,}"
        )
    print()


def predict(
    sector: str,
    current_revenue: float,
    employee_count: int,
    founding_year: int,
    horizon: str = "3y",
) -> list[dict]:
    """Ranked areas, best first, in the shape the frontend's RankedCounty expects."""
    return score_bundle(
        sector,
        current_revenue,
        employee_count,
        founding_year,
        horizon,
        _load_bundle(),
    )


def main():
    parser = argparse.ArgumentParser(description="TerraTrends County Expansion Ranker")
    parser.add_argument("--sector", type=str, required=True, help="Business sector")
    parser.add_argument(
        "--revenue", type=float, default=500000, help="Current annual revenue"
    )
    parser.add_argument("--employees", type=int, default=10, help="Employee count")
    parser.add_argument("--founding-year", type=int, default=2015, help="Year founded")
    parser.add_argument("--horizon", type=str, default="3y", choices=HORIZONS)
    args = parser.parse_args()
    rows = predict(
        args.sector, args.revenue, args.employees, args.founding_year, args.horizon
    )
    print_summary(rows, args.sector, args.horizon)


if __name__ == "__main__":
    main()
