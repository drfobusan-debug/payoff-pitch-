"""Availability log (§5.7): every absence is a line on the card and nothing else.

Append-only JSONL under ``<data_dir>/availability/<slate>.jsonl``. A record is
written when a player is first seen as out/doubtful/returning and again when
the status changes; nothing is edited in place. Each record carries the
market's own read of the game (the latest archived home moneyline for that
matchup) at ``seen_at`` so the later study -- did the market already know? --
has both halves of the answer without reconstruction.

Sources this block:

* ``nhl_api_roster`` -- players on the team's previous game roster who are
  not in tonight's gamecenter ``rosterSpots`` (``derive_from_rosters``); the
  pre-drop pass stamps ``minutes_to_drop`` so the audit knows how much lead
  time it had. The boxscore, not this log, is the roster of record.
* ``manual`` -- ``nhl availability add`` from the CLI.
* ``rotowire`` -- the injury list on RotoWire's NHL lineups page
  (``features/lineup_feed.py``); IR/OUT map to ``out``, DTD to ``questionable``.
  A name that does not resolve to an NHL id is logged with ``player_id`` 0 and
  keyed by name, so it still appears on the card but is never scored.

No record here changes a price. The lineup rebuild reads ``out`` players from
this log and sizes them by fitted isolated impact; a player without a fitted
impact contributes 0 and the card tags him ``[reported, not scored]``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nhl_engine.data.capture import QuoteRow, last_quotes
from nhl_engine.data.nhlapi import NHLAPIClient, RosterSpot


def _parse_utc(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)

STATUSES = ("out", "doubtful", "questionable", "scratched", "returning", "in")
ROLES = ("G1", "G2", "F", "D", "")
NOT_SCORED = "[reported, not scored]"
PRICED_IN = "[already priced in]"


@dataclass(frozen=True)
class Availability:
    slate: str
    team: str
    player_id: int
    name: str
    status: str
    source: str
    posted_at: str  # when the source published (ISO UTC) -- '' if unknown
    seen_at: str  # when we first saw it
    role: str = ""  # G1 / G2 / F / D
    replacement: str = ""
    minutes_to_drop: float | None = None
    market_home_ml: float | None = None  # latest archived home ML when seen
    market_book: str = ""
    tag: str = NOT_SCORED
    note: str = ""

    @property
    def key(self) -> tuple[str, int | str, str]:
        who: int | str = self.player_id if self.player_id else self.name
        return (self.team, who, self.status)


def availability_dir(data_dir: Path) -> Path:
    return data_dir / "availability"


def log_path(data_dir: Path, slate: Date) -> Path:
    return availability_dir(data_dir) / f"{slate.isoformat()}.jsonl"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_log(data_dir: Path, slate: Date) -> list[Availability]:
    path = log_path(data_dir, slate)
    if not path.exists():
        return []
    out: list[Availability] = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(Availability(**json.loads(line)))
    return out


def append(data_dir: Path, records: Iterable[Availability]) -> list[Availability]:
    """Append records whose (team, player, status) is not already logged for the slate."""
    written: list[Availability] = []
    by_slate: dict[str, list[Availability]] = {}
    for r in records:
        by_slate.setdefault(r.slate, []).append(r)
    for slate, recs in by_slate.items():
        path = log_path(data_dir, Date.fromisoformat(slate))
        seen = {r.key for r in read_log(data_dir, Date.fromisoformat(slate))}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            for r in recs:
                if r.key in seen:
                    continue
                fh.write(json.dumps(asdict(r), sort_keys=True) + "\n")
                seen.add(r.key)
                written.append(r)
    return written


def current_out(records: Sequence[Availability], team: str) -> dict[int, Availability]:
    """Latest status per player for ``team``; only those not expected to play."""
    latest: dict[int, Availability] = {}
    for r in sorted(records, key=lambda r: r.seen_at):
        if r.team == team:
            latest[r.player_id] = r
    return {pid: r for pid, r in latest.items() if r.status in ("out", "doubtful", "scratched")}


def market_snapshot(rows: Sequence[QuoteRow], matchup: str) -> tuple[float | None, str]:
    """Latest archived home moneyline for ``matchup`` (``AWAY @ HOME`` or ``AWAY@HOME``), any book."""
    best: QuoteRow | None = None
    home = matchup.split("@")[-1].strip()
    target = matchup.replace(" ", "")
    for row in last_quotes(list(rows)).values():
        if row.matchup.replace(" ", "") == target and row.market == "game_ml" and row.side == home:
            if best is None or row.captured_at > best.captured_at:
                best = row
    return (best.american, best.book) if best else (None, "")


def derive_from_rosters(
    slate: Date,
    team: str,
    previous: Sequence[RosterSpot],
    tonight: Sequence[RosterSpot],
    *,
    minutes_to_drop: float | None,
    market: tuple[float | None, str] = (None, ""),
    seen_at: str | None = None,
) -> list[Availability]:
    """Players dressed last game and absent from tonight's gamecenter roster."""
    now = seen_at or now_utc()
    here = {r.player_id for r in tonight if r.team == team}
    out: list[Availability] = []
    for spot in previous:
        if spot.team != team or spot.player_id in here:
            continue
        role = "G1" if spot.position == "G" else ("D" if spot.position == "D" else "F")
        out.append(
            Availability(
                slate=slate.isoformat(),
                team=team,
                player_id=spot.player_id,
                name=spot.name,
                status="scratched",
                source="nhl_api_roster",
                posted_at="",
                seen_at=now,
                role=role,
                minutes_to_drop=minutes_to_drop,
                market_home_ml=market[0],
                market_book=market[1],
            )
        )
    return out


MIN_POSTED_ROSTER_SPOTS = 15
PREDROP_WINDOW_MIN = 90
PREV_GAME_LOOKBACK_DAYS = 7


def _last_game_id(nhl: NHLAPIClient, team: str, slate: Date, lookback_days: int) -> int | None:
    """Most recent ``nhl_game_id`` for ``team`` strictly before ``slate``."""
    for offset in range(1, lookback_days + 1):
        day = slate - timedelta(days=offset)
        for game in nhl.schedule(day):
            if game.nhl_game_id is not None and team in (game.home, game.away):
                return game.nhl_game_id
    return None


def capture_predrop_rosters(
    data_dir: Path,
    slate: Date,
    nhl: NHLAPIClient,
    rows: Sequence[QuoteRow],
    *,
    seen_at: str | None = None,
    window_min: int = PREDROP_WINDOW_MIN,
    lookback_days: int = PREV_GAME_LOOKBACK_DAYS,
) -> list[Availability]:
    """Log pre-drop NHL API roster scratches for games within ``window_min`` of puck drop.

    Uses only free NHL API gamecenter endpoints (0 Odds API credits) and skips any
    team whose gamecenter roster has fewer than ``MIN_POSTED_ROSTER_SPOTS`` players
    posted so unannounced warmups never emit false scratches.
    """
    now_str = seen_at or now_utc()
    now_dt = _parse_utc(now_str)
    if now_dt is None:
        return []
    records: list[Availability] = []
    for game in nhl.schedule(slate):
        if game.nhl_game_id is None or not game.start_utc:
            continue
        drop = _parse_utc(game.start_utc)
        if drop is None:
            continue
        mtd = (drop - now_dt).total_seconds() / 60.0
        if not (0.0 < mtd <= window_min):
            continue
        tonight = nhl.roster(game.nhl_game_id, final=False)
        if not tonight:
            continue
        market = market_snapshot(rows, game.matchup)
        for team in (game.away, game.home):
            if sum(1 for r in tonight if r.team == team) < MIN_POSTED_ROSTER_SPOTS:
                continue
            prev_gid = _last_game_id(nhl, team, slate, lookback_days)
            if prev_gid is None:
                continue
            previous = nhl.roster(prev_gid, final=True)
            if not previous:
                continue
            records.extend(
                derive_from_rosters(
                    slate,
                    team,
                    previous,
                    tonight,
                    minutes_to_drop=round(mtd, 1),
                    market=market,
                    seen_at=now_str,
                )
            )
    return append(data_dir, records) if records else []


__all__ = [
    "MIN_POSTED_ROSTER_SPOTS",
    "NOT_SCORED",
    "PREDROP_WINDOW_MIN",
    "PRICED_IN",
    "ROLES",
    "STATUSES",
    "Availability",
    "append",
    "availability_dir",
    "capture_predrop_rosters",
    "current_out",
    "derive_from_rosters",
    "log_path",
    "market_snapshot",
    "read_log",
]
