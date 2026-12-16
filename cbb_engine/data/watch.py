"""The 5-minute watch: ESPN scoreboard + RotoWire lineups page, archived and diffed.

Spends no Odds API credits and never pulls a board. A hit (a game's status or
the lineups page changed since the last tick) is written to ``watch/<day>/hits.jsonl``
and ``featured_pull_forward`` tells the next capture tick to run the featured
pass now instead of waiting for its clock.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from datetime import date as Date
from pathlib import Path

import requests

from cbb_engine.data import injuries, player_impact
from cbb_engine.data.espn import Game
from cbb_engine.data.player_impact import PlayerImpact
from cbb_engine.output import teamstats
from mlb_engine.data import http

log = logging.getLogger(__name__)
ROTOWIRE_LINEUPS = "https://www.rotowire.com/basketball/college-lineups.php"


def _dir(root: Path, day: Date) -> Path:
    d = root / "watch" / day.isoformat()
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch_rotowire(timeout: int = 25) -> str | None:
    try:
        resp = http.session(user_agent="cbb-engine/0.1", timeout=timeout).get(ROTOWIRE_LINEUPS)
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.warning("RotoWire lineups failed: %s", exc)
        return None
    return resp.text


def _on_slate(team: str, games: Sequence[Game], extra_teams: Iterable[str] = ()) -> bool:
    """True when ``team`` matches any home/away team on today's ESPN board or Eastern slate."""
    slate_teams = sorted({g.home for g in games} | {g.away for g in games} | set(extra_teams))
    if not slate_teams:
        return False
    if teamstats.match_team(team, slate_teams) is not None:
        return True
    return any(teamstats.match_team(t, [team]) is not None for t in slate_teams)


def tick(
    root: Path,
    day: Date,
    games: list[Game],
    rotowire_html: str | None,
    *,
    at: str,
    injury_payload: list[dict[str, object]] | None = None,
    players: Sequence[PlayerImpact] = (),
    slate_teams: Iterable[str] = (),
) -> list[dict[str, object]]:
    """Archive this look, compare with the last one, return the hits.

    When structured ``injury_payload`` (RotoWire JSON) is supplied, per-player status
    transitions are sized via ``player_impact``: ``noise`` transitions (``|Δspread| < 0.5``
    and ``min_share < 0.30``) are archived to ``hits.jsonl`` without firing
    ``featured_pull_forward``, while ``material``/``major`` transitions and ESPN status
    changes trigger pull-forward as before.
    """
    d = _dir(root, day)
    hits: list[dict[str, object]] = []
    should_pull_forward = False
    state_path = d / "last_state.json"
    prev: dict[str, str] = json.loads(state_path.read_text()) if state_path.exists() else {}
    cur: dict[str, str] = {g.espn_id: g.state for g in games}
    for eid, st in cur.items():
        if eid in prev and prev[eid] != st:
            hits.append(
                {"at": at, "kind": "espn_status", "espn_id": eid, "from": prev[eid], "to": st}
            )
            should_pull_forward = True
    if injury_payload is not None:
        inj_state_path = d / "last_injuries.json"
        has_prev_inj = inj_state_path.exists()
        prev_inj = injuries.parse(json.loads(inj_state_path.read_text())) if has_prev_inj else []
        cur_inj = injuries.parse(injury_payload)
        if not has_prev_inj or cur_inj != prev_inj:
            injuries.archive(root, day, injury_payload, at=at)
            inj_state_path.write_text(json.dumps(injury_payload))
        if has_prev_inj and cur_inj != prev_inj:
            for tr in player_impact.diff_injuries(prev_inj, cur_inj, players):
                on_slate = _on_slate(tr.team, games, slate_teams)
                hits.append(
                    {
                        "at": at,
                        "kind": "injury_transition",
                        "team": tr.team,
                        "player": tr.player,
                        "from": tr.before,
                        "to": tr.after,
                        "delta_p": tr.delta_p,
                        "spread_pts": tr.spread_pts,
                        "total_pts": tr.total_pts,
                        "min_share": tr.min_share,
                        "tier": tr.tier,
                        "on_slate": on_slate,
                        "source": tr.source,
                        "net_100": tr.net_100,
                        "off_100": tr.off_100,
                        "def_100": tr.def_100,
                    }
                )
                if tr.tier in ("material", "major") and on_slate:
                    should_pull_forward = True
    if rotowire_html is not None:
        digest = hashlib.sha256(rotowire_html.encode()).hexdigest()
        (d / f"rotowire_{at.replace(':', '')}.html").write_text(rotowire_html)
        if prev.get("_rotowire") not in (None, digest):
            hits.append({"at": at, "kind": "rotowire_change", "sha": digest})
            if injury_payload is None:
                should_pull_forward = True
        cur["_rotowire"] = digest
    elif "_rotowire" in prev:
        cur["_rotowire"] = prev["_rotowire"]
    state_path.write_text(json.dumps(cur, sort_keys=True))
    if hits:
        with (d / "hits.jsonl").open("a") as fh:
            for h in hits:
                fh.write(json.dumps(h) + "\n")
    if should_pull_forward:
        (d / "featured_pull_forward").write_text(at)
    return hits


def pull_forward(root: Path, day: Date) -> bool:
    """True once, if a watch hit asked for the next featured pass early."""
    flag = root / "watch" / day.isoformat() / "featured_pull_forward"
    if flag.exists():
        flag.unlink()
        return True
    return False


__all__ = ["ROTOWIRE_LINEUPS", "fetch_rotowire", "pull_forward", "tick"]
