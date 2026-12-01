"""§5 cadence table as code: which pass is due for a game at a given time-to-tip.

The clocks are the ones ``engine_runtime.quotes.expected_passes`` counts gaps
against; both read the same ``Cadence``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone

from cbb_engine.config import Cadence

UTC = timezone.utc


def parse_utc(raw: str) -> datetime | None:
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def board_interval(tip: datetime, now: datetime, cad: Cadence) -> int:
    """Minutes between board passes for this game right now (60 / 30 / 15)."""
    hours = (tip - now).total_seconds() / 3600
    if hours > cad.mid_window_h:
        return cad.board_far
    if hours > cad.featured_window_h:
        return cad.board_mid
    return cad.board_near


def slate_board_interval(tips: Iterable[datetime], now: datetime, cad: Cadence) -> int:
    """The board is one request for every game, so it runs on the fastest clock any game needs."""
    future = [t for t in tips if t > now]
    return min((board_interval(t, now, cad) for t in future), default=cad.board_far)


def featured_due(tips: Iterable[datetime], now: datetime, cad: Cadence) -> bool:
    return any(0 < (t - now).total_seconds() <= cad.featured_window_h * 3600 for t in tips)


def close_due(tips: Mapping[str, datetime], now: datetime, cad: Cadence) -> list[str]:
    """Event ids inside the close window (T-12 -> T-3): every 5-minute tick lands in it once."""
    lo, hi = timedelta(minutes=cad.close_last_min), timedelta(minutes=cad.close_first_min)
    return sorted(e for e, t in tips.items() if lo <= t - now <= hi)


def stalled(last_tick: datetime | None, now: datetime, cad: Cadence) -> bool:
    """No pass of any kind for ``stall_min``: inside T-3h featured alone runs every 10, so the clock slipped."""
    return last_tick is None or now - last_tick > timedelta(minutes=cad.stall_min)


def catchup_close_due(
    tips: Mapping[str, datetime],
    taken: Iterable[str],
    last_tick: datetime | None,
    now: datetime,
    cad: Cadence,
) -> list[str]:
    """After a stall, games with no close yet inside T-``close_catchup_min`` -> T-``close_last_min``:
    the next tick may land after tip, and a T-40 close still grades (the audit keeps closes within 45)."""
    if not stalled(last_tick, now, cad):
        return []
    lo, hi = timedelta(minutes=cad.close_last_min), timedelta(minutes=cad.close_catchup_min)
    done = set(taken)
    return sorted(e for e, t in tips.items() if e not in done and lo <= t - now <= hi)


def due(last: datetime | None, interval_min: int, now: datetime) -> bool:
    return last is None or now - last >= timedelta(minutes=interval_min)


def daily_budget(
    n_games: int,
    cad: Cadence,
    *,
    featured_cost: int = 3,
    event_cost: int = 0,
    regions: int = 1,
    novig_cost: int = 0,
) -> dict[str, int]:
    """Credits one slate day costs under the cadence table, by pass_kind.

    A typical game is posted ~30h out: 24 board passes at 60 min, 6 at 30 min,
    12 at 15 min; 18 featured passes inside T-3h. Board, featured and close
    passes are one request for the whole slate; a close pass covers every game
    tipping in its window, so one per game is the ceiling. Per-event markets
    are per game.
    """
    board_passes = (
        (cad.horizon_hours - cad.mid_window_h) * 60 / cad.board_far
        + (cad.mid_window_h - cad.featured_window_h) * 60 / cad.board_mid
        + cad.featured_window_h * 60 / cad.board_near
    )
    featured_passes = cad.featured_window_h * 60 / cad.featured
    out = {
        "board": int(round(board_passes * featured_cost * regions)),
        "featured": int(round(featured_passes * featured_cost * regions)),
        "close": featured_cost * regions * n_games,
        "event_markets": int(event_cost * regions * n_games * board_passes) if event_cost else 0,
        # One named bookmaker costs one region, whatever ``regions`` is.
        "novig": int(round(board_passes * novig_cost)),
    }
    out["total"] = sum(out.values())
    return out


def novig_cost() -> int:
    """Credits the Novig twin of a board pass costs (h2h/spreads/totals); 0 with CBBE_NOVIG=0."""
    return 0 if os.getenv("CBBE_NOVIG", "1") == "0" else 3


__all__ = [
    "UTC",
    "novig_cost",
    "board_interval",
    "catchup_close_due",
    "close_due",
    "daily_budget",
    "due",
    "featured_due",
    "parse_utc",
    "stalled",
    "slate_board_interval",
]
