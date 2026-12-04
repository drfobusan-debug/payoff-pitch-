"""Write ``cbb_engine/params/pace_2025.json``: 2024-25 league pace and shooting by week beside its bought closes.

The audit's weekly pace table prints these as the "2024-25 same week" columns.

    python scripts/cbb/pace_baseline.py --logs getgamestats_2025.csv --games games.csv

``--games`` is ``band_backtest.py --games``: one row per graded game, its last pre-tip hist close and ESPN final.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date as Date
from pathlib import Path

from cbb_engine import bands, pace
from cbb_engine.output import teamstats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--logs", type=Path, required=True, help="Torvik getgamestats.php?year=2025&csv=1"
    )
    ap.add_argument("--games", type=Path, required=True, help="band_backtest.py --games output")
    ap.add_argument("--out", type=Path, default=pace.BASELINE)
    args = ap.parse_args()
    logs = bands.parse_logs(teamstats.read_logs(args.logs))
    totals = []
    with args.games.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["total_line"] and r["home_pts"] and r["away_pts"]:
                totals.append(
                    (
                        Date.fromisoformat(r["game_date"]),
                        float(r["total_line"]),
                        float(r["home_pts"]) + float(r["away_pts"]),
                    )
                )
    weeks = pace.weekly(logs, totals)
    args.out.write_text(
        pace.dump(
            weeks,
            "2024-25",
            "Torvik game logs; bought hist closes (last pre-tip pass, median line); ESPN finals",
        )
    )
    print(f"{sum(w.index >= 0 for w in weeks)} weeks, {len(totals)} games -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
