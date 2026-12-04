"""League pace and shooting by week beside the closing totals (graded only; prices nothing).

Fewer possessions should mean lower totals; a rising eFG% / points per possession pushes them back up. Each week
shows Torvik's league pace and shooting (every logged team-game) next to the mean closing total and final of the
games the audit graded with a timely close, so a market slow to follow an efficiency rise shows as actual - close
above zero. The 2024-25 columns are that season's same week, measured on its bought closes
(``params/pace_2025.json``, written by ``scripts/cbb/pace_baseline.py``).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date as Date
from datetime import timedelta
from pathlib import Path
from statistics import fmean, pstdev

from cbb_engine.bands import LogGame

BASELINE = Path(__file__).parent / "params" / "pace_2025.json"
HEAD = (
    "week of",
    "games",
    "poss/team",
    "eFG%",
    "PPP",
    "close total",
    "actual",
    "actual - close",
    "Over-Under",
    "2024-25 poss",
    "2024-25 eFG%",
    "2024-25 actual - close",
)
NOTE = (
    "Poss/team, eFG% and PPP: every Torvik team-game of the week. Close total, actual and Over-Under: games with a "
    "timely close and an ESPN final (one row per game, a push counts neither way); actual - close is the mean "
    "± one standard error. 2024-25 columns: that season's same week of the season at its bought closes. "
    "At -110 the Over needs 52.4% to break even."
)


@dataclass(frozen=True)
class Week:
    start: Date
    index: int  # weeks since the week holding 1 November, so two seasons line up
    team_games: int
    poss: float
    efg: float
    ppp: float
    games: int = 0
    close: float | None = None
    actual: float | None = None
    diff: float | None = None
    se: float | None = None
    overs: int = 0
    unders: int = 0


def week_start(d: Date) -> Date:
    return d - timedelta(days=d.weekday())


def season_week(d: Date) -> int:
    year = d.year if d.month >= 7 else d.year - 1
    return (week_start(d) - week_start(Date(year, 11, 1))).days // 7


def weekly(logs: Iterable[LogGame], totals: Iterable[tuple[Date, float, float]]) -> list[Week]:
    """One row per Monday-start week with logged games, plus a season-to-date row (index -1) when there are two or
    more weeks. ``totals`` holds (game day, closing total, final points), one per game."""
    shots: dict[Date, list[float]] = defaultdict(lambda: [0.0] * 5)
    for g in logs:
        a = shots[week_start(g.day)]
        a[0] += 1
        a[1] += g.poss
        a[2] += g.pts
        a[3] += g.two[0] + 1.5 * g.three[0]
        a[4] += g.two[1] + g.three[1]
    games: dict[Date, list[tuple[float, float]]] = defaultdict(list)
    for d, close, points in totals:
        games[week_start(d)].append((close, points))
    out = [_week(w, [shots[w]], games.get(w, [])) for w in sorted(shots)]
    if len(out) > 1:
        out.append(_week(None, list(shots.values()), [x for xs in games.values() for x in xs]))
    return out


def _week(
    start: Date | None, acc: Sequence[Sequence[float]], games: Sequence[tuple[float, float]]
) -> Week:
    n, poss, pts, made, tried = (sum(a[i] for a in acc) for i in range(5))
    diff = [p - c for c, p in games]
    return Week(
        start or Date.min,
        season_week(start) if start else -1,
        int(n),
        poss / n if n else 0.0,
        made / tried if tried else 0.0,
        pts / poss if poss else 0.0,
        len(games),
        fmean(c for c, _ in games) if games else None,
        fmean(p for _, p in games) if games else None,
        fmean(diff) if diff else None,
        pstdev(diff) / math.sqrt(len(diff)) if len(diff) > 1 else None,
        sum(x > 0 for x in diff),
        sum(x < 0 for x in diff),
    )


def dump(weeks: Sequence[Week], season: str, source: str) -> str:
    rows = [{**asdict(w), "start": w.start.isoformat()} for w in weeks if w.index >= 0]
    return json.dumps({"season": season, "source": source, "weeks": rows}, indent=1) + "\n"


def baseline(path: Path = BASELINE) -> dict[int, Week]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {
        int(w["index"]): Week(**{**w, "start": Date.fromisoformat(w["start"])})
        for w in raw["weeks"]
    }


def through(base: Mapping[int, Week], last: int) -> Week | None:
    """The baseline's season-to-date row up to and including week ``last``, weighted as ``weekly`` weights."""
    ws = [w for i, w in base.items() if 0 <= i <= last]
    if not ws:
        return None
    n = sum(w.team_games for w in ws)
    poss = sum(w.poss * w.team_games for w in ws)
    g = sum(w.games for w in ws)
    return Week(
        Date.min,
        -1,
        n,
        poss / n,
        sum(w.efg * w.team_games for w in ws) / n,  # FGA-weighting is within 0.1 pt of this
        sum(w.ppp * w.poss * w.team_games for w in ws) / poss,
        g,
        None,
        None,
        sum((w.diff or 0.0) * w.games for w in ws) / g if g else None,
    )


def _f(x: float | None, spec: str) -> str:
    return "-" if x is None else format(x, spec)


def table(weeks: Sequence[Week], base: Mapping[int, Week] | None = None) -> list[tuple[str, ...]]:
    base = baseline() if base is None else base
    last = max((w.index for w in weeks), default=-1)
    rows: list[tuple[str, ...]] = []
    for w in weeks:
        ly = base.get(w.index) if w.index >= 0 else through(base, last)
        rows.append(
            (
                w.start.isoformat() if w.index >= 0 else "season to date",
                str(w.games),
                f"{w.poss:.1f}",
                f"{100 * w.efg:.1f}",
                f"{w.ppp:.3f}",
                _f(w.close, ".1f"),
                _f(w.actual, ".1f"),
                "-"
                if w.diff is None
                else f"{w.diff:+.1f}" + (f" ± {w.se:.1f}" if w.se is not None else ""),
                f"{w.overs}-{w.unders}"
                + (f" ({w.overs / (w.overs + w.unders):.0%})" if w.overs + w.unders else ""),
                _f(ly.poss if ly else None, ".1f"),
                _f(100 * ly.efg if ly else None, ".1f"),
                _f(ly.diff if ly else None, "+.1f"),
            )
        )
    return rows


__all__ = [
    "BASELINE",
    "HEAD",
    "NOTE",
    "Week",
    "baseline",
    "dump",
    "season_week",
    "table",
    "through",
    "week_start",
    "weekly",
]
