"""ESPN men's college basketball scoreboard: schedule, tips, neutral site, finals, half scores.

Free; the grading feed. Raw payloads are archived per fetch so an as-of replay
reads the original, not today's ESPN.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path

import requests

from mlb_engine.data import http

log = logging.getLogger(__name__)
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
D1_GROUP = "50"


@dataclass(frozen=True)
class Game:
    espn_id: str
    start_utc: str
    away: str
    home: str
    state: str  # STATUS_SCHEDULED | STATUS_IN_PROGRESS | STATUS_FINAL ...
    neutral: bool
    conference_game: bool
    away_halves: tuple[int, ...] = ()
    home_halves: tuple[int, ...] = ()
    away_rank: int | None = None  # AP rank on the day; None unranked
    home_rank: int | None = None

    @property
    def is_final(self) -> bool:
        return self.state == "STATUS_FINAL"

    @property
    def final(self) -> tuple[int, int] | None:
        if not self.is_final or not self.away_halves:
            return None
        return sum(self.away_halves), sum(self.home_halves)


class ESPNClient:
    def __init__(self, timeout: int = 25) -> None:
        self._session = http.session(user_agent="cbb-engine/0.1", timeout=timeout)

    def _get(self, url: str, **params: str) -> dict[str, object] | None:
        try:
            resp = self._session.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            log.warning("ESPN request failed (%s): %s", url.rsplit("/", 1)[-1], exc)
            return None
        return payload if isinstance(payload, dict) else None

    def scoreboard_raw(self, day: Date) -> dict[str, object] | None:
        return self._get(
            f"{SITE}/scoreboard", dates=day.strftime("%Y%m%d"), groups=D1_GROUP, limit="400"
        )

    def summary_raw(self, espn_id: str) -> dict[str, object] | None:
        return self._get(f"{SITE}/summary", event=espn_id)

    def scoreboard(self, day: Date, archive: Path | None = None) -> list[Game]:
        payload = self.scoreboard_raw(day)
        if payload is None:
            return []
        if archive is not None:
            archive_raw(archive, day, payload)
        return parse_scoreboard(payload)


def archive_raw(root: Path, day: Date, payload: dict[str, object]) -> Path:
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / "espn" / day.isoformat() / f"scoreboard_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def _halves(side: dict[str, object]) -> tuple[int, ...]:
    ls = side.get("linescores")
    if not isinstance(ls, list):
        return ()
    out = []
    for q in ls:
        v = q.get("value", 0) if isinstance(q, dict) else 0
        out.append(int(float(v)) if isinstance(v, (int, float, str)) and str(v) != "" else 0)
    return tuple(out)


def _rank(side: dict[str, object]) -> int | None:
    """ESPN's curated (AP) rank; unranked teams carry 99."""
    cur = side.get("curatedRank")
    rank = cur.get("current") if isinstance(cur, dict) else None
    return rank if isinstance(rank, int) and 1 <= rank <= 25 else None


def parse_scoreboard(payload: dict[str, object]) -> list[Game]:
    out: list[Game] = []
    events = payload.get("events")
    if not isinstance(events, list):
        return out
    for ev in events:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        sides = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        home, away = sides.get("home"), sides.get("away")
        if home is None or away is None:
            continue
        out.append(
            Game(
                espn_id=str(ev.get("id", "")),
                start_utc=str(ev.get("date", "")),
                away=str(away.get("team", {}).get("displayName", "")),
                home=str(home.get("team", {}).get("displayName", "")),
                state=str(ev.get("status", {}).get("type", {}).get("name", "")),
                neutral=bool(comp.get("neutralSite", False)),
                conference_game=bool(comp.get("conferenceCompetition", False)),
                away_halves=_halves(away),
                home_halves=_halves(home),
                away_rank=_rank(away),
                home_rank=_rank(home),
            )
        )
    return out


@dataclass(frozen=True)
class KillShotGame:
    """Count of 10-0+ unanswered scoring runs per side in one finished ESPN game."""

    espn_id: str
    day: Date
    home: str
    away: str
    ks_home: int | None
    ks_away: int | None


def parse_killshots(plays: Sequence[Mapping[str, object]]) -> tuple[int, int] | None:
    """Count 10-0+ unanswered runs (EvanMiya Kill Shots) for (home, away) from ESPN play-by-play.

    Returns ``None`` when no scoring plays are present (missing play-by-play)."""
    if not plays:
        return None
    indexed: list[tuple[int, int, Mapping[str, object]]] = []
    for i, p in enumerate(plays):
        seq = p.get("sequenceNumber")
        try:
            seq_num = int(seq) if isinstance(seq, (int, str)) else i
        except ValueError:
            seq_num = i
        indexed.append((seq_num, i, p))
    indexed.sort(key=lambda x: (x[0], x[1]))

    prev_h = prev_a = 0
    run_team: str | None = None
    run_pts = 0
    counted10 = False
    ks_h = ks_a = 0
    score_events = 0

    for _, _, p in indexed:
        h, a = p.get("homeScore"), p.get("awayScore")
        if not isinstance(h, (int, float)) or not isinstance(a, (int, float)):
            continue
        hi, ai = int(h), int(a)
        dh, da = hi - prev_h, ai - prev_a
        if dh < 0 or da < 0 or (dh == 0 and da == 0):
            continue
        score_events += 1
        prev_h, prev_a = hi, ai
        if dh > 0 and da == 0:
            if run_team == "home":
                run_pts += dh
            else:
                run_team, run_pts, counted10 = "home", dh, False
            if run_pts >= 10 and not counted10:
                ks_h += 1
                counted10 = True
        elif da > 0 and dh == 0:
            if run_team == "away":
                run_pts += da
            else:
                run_team, run_pts, counted10 = "away", da, False
            if run_pts >= 10 and not counted10:
                ks_a += 1
                counted10 = True
        else:
            run_team, run_pts, counted10 = None, 0, False
    return (ks_h, ks_a) if score_events else None


def killshots_path(root: Path) -> Path:
    return root / "espn" / "killshots.jsonl"


def read_killshots(root: Path) -> list[KillShotGame]:
    path = killshots_path(root)
    if not path.exists():
        return []
    out: list[KillShotGame] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            out.append(
                KillShotGame(
                    espn_id=str(raw["espn_id"]),
                    day=Date.fromisoformat(str(raw["day"])),
                    home=str(raw["home"]),
                    away=str(raw["away"]),
                    ks_home=None if raw.get("ks_home") is None else int(raw["ks_home"]),
                    ks_away=None if raw.get("ks_away") is None else int(raw["ks_away"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def sync_killshots(
    root: Path,
    boards: Mapping[Date, Sequence[Game]],
    *,
    client: ESPNClient | None = None,
    max_workers: int = 8,
) -> list[KillShotGame]:
    """Incrementally fetch and cache Kill Shot counts for finished ESPN games not yet in ``killshots.jsonl``."""
    existing = read_killshots(root)
    seen = {g.espn_id for g in existing}
    missing: list[tuple[Date, Game]] = []
    for d in sorted(boards):
        for g in boards[d]:
            if g.is_final and g.espn_id and g.espn_id not in seen:
                seen.add(g.espn_id)
                missing.append((d, g))
    if not missing:
        return existing

    def _fetch(item: tuple[Date, Game]) -> KillShotGame | None:
        d, g = item
        cli = client if client is not None else ESPNClient()
        payload = cli.summary_raw(g.espn_id)
        if payload is None:
            return None
        plays = payload.get("plays")
        parsed = parse_killshots(plays) if isinstance(plays, list) else None
        ks_h, ks_a = parsed if parsed is not None else (None, None)
        return KillShotGame(g.espn_id, d, g.home, g.away, ks_h, ks_a)

    added: list[KillShotGame] = []
    if client is not None or max_workers <= 1:
        for item in missing:
            res = _fetch(item)
            if res is not None:
                added.append(res)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for res in pool.map(_fetch, missing):
                if res is not None:
                    added.append(res)
    if added:
        path = killshots_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            for r in added:
                fh.write(
                    json.dumps({
                        "espn_id": r.espn_id,
                        "day": r.day.isoformat(),
                        "home": r.home,
                        "away": r.away,
                        "ks_home": r.ks_home,
                        "ks_away": r.ks_away,
                    })
                    + "\n"
                )
    return existing + added


__all__ = [
    "D1_GROUP",
    "SITE",
    "ESPNClient",
    "Game",
    "KillShotGame",
    "archive_raw",
    "killshots_path",
    "parse_killshots",
    "parse_scoreboard",
    "read_killshots",
    "sync_killshots",
]
