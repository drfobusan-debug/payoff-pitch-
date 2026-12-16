"""Tests for pre-drop NHL API roster scratch capture in ``nhl_engine.data.availability``."""

from __future__ import annotations

from datetime import date as Date
from pathlib import Path

from nhl_engine.data import availability
from nhl_engine.data.capture import QuoteRow
from nhl_engine.data.nhlapi import RosterSpot
from nhl_engine.schemas import Game


class _FakeNHL:
    def __init__(
        self,
        schedules: dict[Date, list[Game]],
        rosters: dict[int, list[RosterSpot]],
    ) -> None:
        self._schedules = schedules
        self._rosters = rosters

    def schedule(self, day: Date) -> list[Game]:
        return self._schedules.get(day, [])

    def roster(self, game_id: int, *, final: bool = True) -> list[RosterSpot]:
        return self._rosters.get(game_id, [])


def _spots(team: str, ids: list[int]) -> list[RosterSpot]:
    return [
        RosterSpot(player_id=pid, team=team, name=f"Player {pid}", position="F")
        for pid in ids
    ]


def _quote(matchup: str, home: str, american: float = -135.0) -> QuoteRow:
    return QuoteRow(
        captured_at="2026-12-16T23:15:00Z",
        game_date="2026-12-16",
        matchup=matchup,
        event_id="ev1",
        market="game_ml",
        side=home,
        entity="",
        line=None,
        book="draftkings",
        american=american,
        opposite_american=115.0,
        source="oddsapi",
    )


def test_capture_predrop_rosters_logs_scratches_with_market_and_dedups(tmp_path: Path) -> None:
    slate = Date(2026, 12, 16)
    prev_day = Date(2026, 12, 14)

    in_window = Game(
        event_id="ev1",
        game_date=slate,
        home="BOS",
        away="TOR",
        start_utc="2026-12-17T00:00:00Z",
        nhl_game_id=2026020500,
    )
    too_early = Game(
        event_id="ev2",
        game_date=slate,
        home="EDM",
        away="CGY",
        start_utc="2026-12-17T03:00:00Z",
        nhl_game_id=2026020501,
    )
    prev_bos = Game(
        event_id="ev0",
        game_date=prev_day,
        home="BOS",
        away="MTL",
        start_utc="2026-12-15T00:00:00Z",
        nhl_game_id=2026020400,
    )

    # BOS dresses 18 players tonight (missing player 101 from previous game);
    # TOR only has 5 players posted (unposted warmup -> must be skipped)
    prev_roster = _spots("BOS", list(range(101, 120)))
    tonight_roster = _spots("BOS", list(range(102, 120))) + _spots("TOR", list(range(201, 206)))

    nhl = _FakeNHL(
        schedules={slate: [in_window, too_early], prev_day: [prev_bos]},
        rosters={2026020400: prev_roster, 2026020500: tonight_roster},
    )
    rows = [_quote("TOR @ BOS", "BOS", -140.0)]

    seen_at = "2026-12-16T23:15:00Z"  # 45 min before 00:00Z puck drop
    written = availability.capture_predrop_rosters(
        tmp_path, slate, nhl, rows, seen_at=seen_at
    )
    assert len(written) == 1
    rec = written[0]
    assert rec.team == "BOS"
    assert rec.player_id == 101
    assert rec.status == "scratched"
    assert rec.source == "nhl_api_roster"
    assert rec.minutes_to_drop == 45.0
    assert rec.market_home_ml == -140.0
    assert rec.market_book == "draftkings"

    # Re-running on the next capture tick deduplicates cleanly
    again = availability.capture_predrop_rosters(
        tmp_path, slate, nhl, rows, seen_at="2026-12-16T23:30:00Z"
    )
    assert again == []


def test_pregame_play_by_play_does_not_poison_final_cache(tmp_path: Path, monkeypatch) -> None:
    from nhl_engine.data import nhlapi

    calls = []

    class _Resp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return self._payload

    def _fake_get(url: str, timeout: int = 20):
        calls.append(url)
        if len(calls) == 1:
            return _Resp({"gameState": "PRE", "rosterSpots": []})
        return _Resp({"gameState": "FINAL", "rosterSpots": [{"playerId": 1}]})

    monkeypatch.setattr(nhlapi.http, "get", _fake_get)
    client = nhlapi.NHLAPIClient(cache_dir=tmp_path)

    pre = client.play_by_play(2026020500, final=False)
    assert pre == {"gameState": "PRE", "rosterSpots": []}
    # Final read must not reuse the pregame response; subsequent final read hits disk cache
    fin1 = client.play_by_play(2026020500, final=True)
    fin2 = client.play_by_play(2026020500, final=True)
    assert fin1 == {"gameState": "FINAL", "rosterSpots": [{"playerId": 1}]}
    assert fin2 == fin1
    assert len(calls) == 2
