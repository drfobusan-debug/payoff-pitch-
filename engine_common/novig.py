"""Novig's price beside each engine's bets: capture at card time, value at the close.

Novig is a no-vig exchange. Each engine pulls Novig's board once per card run
(a ``bookmakers=novig`` request, one region's cost) and appends its quotes,
keyed in the engine's own vocabulary, to ``novig_<date>.jsonl``. The report pairs
every graded row with the latest Novig quote on the same side **at the same
line** captured before the game started, and values that price against the
engine's own close:

    close EV at Novig = (1 + close EV at the book) x decimal(Novig) / decimal(book) - 1

which holds because both prices are on the same line and settle on the same
outcome. A Novig quote at a different number is not paired (the row is counted
as uncovered). Quotes carry no depth. Nothing here is read by pricing.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

BOOK = "novig"
BAR_BUYS = 150
CALL_SE = 2.0
MAX_PRICE = 2000.0
MAX_BOOK = 1.10


def decimal(american: float) -> float:
    return 1.0 + (american / 100.0 if american > 0 else 100.0 / -american)


def key(*parts: object) -> str:
    return "|".join("" if p is None else str(p) for p in parts)


def _utc(stamp: str) -> datetime | None:
    try:
        t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def record(
    k: str,
    line: float | None,
    american: float,
    opposite: float | None,
    captured_at: str,
    tip: str,
) -> dict[str, object]:
    return {
        "key": k,
        "line": line,
        "american": american,
        "opposite": opposite,
        "captured_at": captured_at,
        "tip": tip,
    }


def _implied(american: float) -> float:
    return 1.0 / decimal(american)


def tradable(american: object, opposite: object) -> bool:
    """A real two-way quote, not an empty book's placeholder.

    Novig's board carries -9900 / -99900 / -100000 stand-ins where nobody is
    quoting; those, and two-way pairs holding over 10%, are not a price.
    """
    if not isinstance(american, int | float) or abs(american) > MAX_PRICE or abs(american) < 100:
        return False
    if opposite is None:
        return True
    if not isinstance(opposite, int | float) or abs(opposite) > MAX_PRICE or abs(opposite) < 100:
        return False
    return _implied(american) + _implied(opposite) <= MAX_BOOK


def append(path: Path, records: Iterable[Mapping[str, object]]) -> int:
    """Append tradable pregame quotes (seen before ``tip``); returns how many were kept.

    A pregame side Novig showed only a placeholder for is written as ``withdrawn``
    (no price), so it retires that side's older quotes.
    """
    kept, lines = 0, []
    for r in records:
        seen, tip = _utc(str(r.get("captured_at", ""))), _utc(str(r.get("tip", "")))
        if seen is None or (tip is not None and seen >= tip):
            continue
        if tradable(r.get("american"), r.get("opposite")):
            kept += 1
            lines.append(json.dumps(dict(r), sort_keys=True))
        else:
            stub = {"key": r.get("key"), "captured_at": r.get("captured_at"), "withdrawn": True}
            lines.append(json.dumps(stub, sort_keys=True))
    if lines:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.writelines(f"{line}\n" for line in lines)
    return kept


@dataclass
class Index:
    """Novig's quotes by (key, line) and pull stamp, and the pulls that quoted each key."""

    quotes: dict[tuple[str, float | None], dict[str, dict[str, object]]]
    pulls: dict[str, list[str]]


def load(path: Path) -> Index:
    quotes: dict[tuple[str, float | None], dict[str, dict[str, object]]] = defaultdict(dict)
    pulls: dict[str, set[str]] = defaultdict(set)
    if path.exists():
        for raw in path.read_text().splitlines():
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            k, line, seen = str(r.get("key", "")), r.get("line"), str(r.get("captured_at", ""))
            pulls[k].add(seen)
            if not r.get("withdrawn"):
                quotes[(k, None if line is None else float(line))][seen] = r
    floor = datetime.min.replace(tzinfo=timezone.utc)
    return Index(
        dict(quotes),
        {k: sorted(ts, key=lambda t: _utc(t) or floor) for k, ts in pulls.items()},
    )


def as_of(index: Index, k: str, line: float | None, when: str) -> dict[str, object] | None:
    """Novig's quote on (``k``, ``line``) from the latest pull at or before ``when`` (the bet)
    that quoted ``k`` at any line.

    If Novig had moved ``k`` off ``line``, or showed only a placeholder on it, by the
    time of the bet, the older quote on ``line`` was not available. Pulls of other slates do not retire it. With no
    ``when`` the latest such pull stands in.
    """
    at = _utc(when) if when else None
    pull = None
    for t in index.pulls.get(k, []):
        seen = _utc(t)
        if at is None or (seen is not None and seen <= at):
            pull = t
    return None if pull is None else index.quotes.get((k, line), {}).get(pull)


def close_ev_at_novig(book_american: float, book_close_ev: float, novig_american: float) -> float:
    return (1.0 + book_close_ev) * decimal(novig_american) / decimal(book_american) - 1.0


@dataclass(frozen=True)
class Pair:
    """One graded row: its group, game, and EV at the close at the book (and at Novig if quoted)."""

    group: str
    game: str
    buy: bool
    book_ev: float
    novig_ev: float | None


@dataclass(frozen=True)
class Compare:
    label: str
    n: int
    of: int
    book_ev: float | None
    novig_ev: float | None
    gain: float | None
    gain_se: float | None

    @property
    def verdict(self) -> str:
        if self.gain is None or self.gain_se is None:
            return "no Novig quotes yet"
        if self.n < BAR_BUYS:
            return f"needs {BAR_BUYS - self.n} more"
        if abs(self.gain) <= CALL_SE * self.gain_se:
            return f"within {CALL_SE:g} se"
        return f"Novig {'ahead' if self.gain > 0 else 'behind'} by > {CALL_SE:g} se"


def _clustered(rows: list[tuple[str, float]]) -> tuple[float, float | None]:
    vals = [v for _, v in rows]
    mean = sum(vals) / len(vals)
    games: dict[str, float] = defaultdict(float)
    for g, v in rows:
        games[g] += v - mean
    k = len(games)
    if k < 2:
        return mean, None
    return mean, math.sqrt(k / (k - 1) * sum(s * s for s in games.values())) / len(vals)


def compare_one(label: str, pairs: list[Pair]) -> Compare:
    quoted = [p for p in pairs if p.novig_ev is not None]
    if not quoted:
        return Compare(label, 0, len(pairs), None, None, None, None)
    gain, se = _clustered([(p.game, (p.novig_ev or 0.0) - p.book_ev) for p in quoted])
    return Compare(
        label,
        len(quoted),
        len(pairs),
        sum(p.book_ev for p in quoted) / len(quoted),
        sum(p.novig_ev or 0.0 for p in quoted) / len(quoted),
        gain,
        se,
    )


def compare(pairs: list[Pair]) -> list[Compare]:
    """Buys (the pre-registered row), buys by group, and every graded row."""
    buys = [p for p in pairs if p.buy]
    out = [compare_one("Buys", buys)]
    for g in sorted({p.group for p in buys}):
        out.append(compare_one(f"Buys, {g}", [p for p in buys if p.group == g]))
    out.append(compare_one("Every graded row", pairs))
    return out


def render(rows: list[Compare]) -> str:
    def pct(v: float | None) -> str:
        return "" if v is None else f"{v:+.2%}"

    lines = [
        f"{'rows':24s} {'with Novig':>12s} {'EV@close book':>13s} {'Novig':>8s} {'gain':>18s}  verdict"
    ]
    for r in rows:
        gain = "" if r.gain is None else f"{r.gain:+.2%} ± {r.gain_se or 0:.2%}"
        lines.append(
            f"{r.label:24s} {f'{r.n} of {r.of}':>12s} {pct(r.book_ev):>13s} {pct(r.novig_ev):>8s} "
            f"{gain:>18s}  {r.verdict}"
        )
    lines.append(
        f"Same side, same line, the Novig quote seen at or before the bet; valued at the close. "
        f"Pre-registered: Novig improves EV at the close if the buys' gain is beyond {CALL_SE:g} SE "
        f"over {BAR_BUYS} buys. Quotes carry no depth; graded only."
    )
    return "\n".join(lines)


__all__ = [
    "BOOK",
    "Compare",
    "Index",
    "Pair",
    "append",
    "as_of",
    "close_ev_at_novig",
    "compare",
    "compare_one",
    "key",
    "load",
    "record",
    "render",
    "tradable",
]
