"""Tests for point-in-time DARKO archive, star-out total watch, and graded-only audit."""

from __future__ import annotations

import csv
from datetime import date as Date
from pathlib import Path

from nba_engine import state
from nba_engine.audit import darko_bands
from nba_engine.audit.ledger import LedgerRow
from nba_engine.data import darko
from nba_engine.data.darko import DarkoPlayer
from nba_engine.output.card import build_card, render_html, render_text
from nba_engine.output.context import GameContext, Injury


def _ledger_row(**overrides) -> LedgerRow:
    base = dict(
        slate_date="2026-12-14",
        tip_utc="2026-12-15T00:00:00Z",
        event_id="ev1",
        espn_id="401",
        matchup="DEN @ LAL",
        market="game_total",
        ot_rule="incl_ot",
        side="under",
        entity="",
        line=228.5,
        book="draftkings",
        american=-110.0,
        opposite_american=-110.0,
        exec_books=2,
        exec_prices="draftkings:-110;betmgm:-110",
        books=5,
        paired_books=5,
        fair=0.5,
        model_prob=None,
        edge=None,
        ev=-0.045,
        tier="Pass",
        gates="no_model",
        priced_at="2026-12-14T18:00:00Z",
        pass_tag="early",
        versions="",
        mode="paper",
        outcome="win",
        pnl=0.909,
        void_reason="",
        away_score=108,
        home_score=112,
        close_fair=0.52,
        clv=0.02,
        clv_ev=0.01,
        close_status="ok",
        close_captured_at="2026-12-14T23:55:00Z",
        graded_at="2026-12-15T06:00:00Z",
    )
    base.update(overrides)
    return LedgerRow(**base)


def test_parse_payload_and_norm_name() -> None:
    payload = {
        "type": "data",
        "nodes": [
            None,
            {
                "type": "data",
                "data": [
                    {"players": 1},
                    {"keys": 2, "values": 9},
                    [3, 4, 5, 6, 7, 8],
                    "player_name",
                    "team_name",
                    "dpm",
                    "o_dpm",
                    "d_dpm",
                    "x_minutes",
                    [10, 11, 12, 13, 14, 15],
                    [16, 17],
                    [18, 19],
                    [20, 21],
                    [22, 23],
                    [24, 25],
                    [26, 27],
                    "Nikola Jokić",
                    "Jaren Jackson Jr.",
                    "Denver Nuggets",
                    "Memphis Grizzlies",
                    7.0,
                    2.1,
                    5.2,
                    -0.3,
                    1.8,
                    2.4,
                    36.0,
                    30.0,
                ],
            },
        ],
    }
    players = darko.parse_payload(payload)
    assert len(players) == 2
    assert darko.norm_name(players[0].name) == "nikola jokic"
    assert darko.norm_name(players[1].name) == "jaren jackson"
    assert darko_bands.classify_player(players[0]) == "under"
    assert darko_bands.classify_player(players[1]) == "over"


def test_as_of_zero_lookahead_and_immutability(tmp_path: Path) -> None:
    d1 = Date(2026, 11, 1)
    d2 = Date(2026, 11, 10)
    p1 = [DarkoPlayer("Star One", "BOS", 4.0, 3.5, 0.5, 34.0)]
    p2 = [DarkoPlayer("Star One", "BOS", 5.0, 4.5, 0.5, 36.0)]
    darko.save(tmp_path, d1, p1)
    # Never overwrites existing date
    darko.save(tmp_path, d1, p2)
    assert darko.as_of(tmp_path, d1)["star one"].o_dpm == 3.5

    darko.save(tmp_path, d2, p2)
    assert darko.as_of(tmp_path, Date(2026, 11, 5))["star one"].o_dpm == 3.5
    assert darko.as_of(tmp_path, Date(2026, 11, 12))["star one"].o_dpm == 4.5
    assert darko.as_of(tmp_path, Date(2026, 10, 20)) == {}


def test_daily_picks_and_card_render(tmp_path: Path) -> None:
    day = Date(2026, 12, 14)
    darko.save(
        tmp_path,
        day,
        [
            DarkoPlayer("Nikola Jokic", "Denver Nuggets", 6.8, 4.8, 2.0, 36.0),
            DarkoPlayer("Rudy Gobert", "Minnesota Timberwolves", 2.4, -0.5, 2.9, 32.0),
            DarkoPlayer("Bench Guy", "Denver Nuggets", -1.2, -0.6, -0.6, 10.0),
        ],
    )
    # Write a price snapshot where DK Under 229.5 is +1.0 pt above 228.5 consensus
    pdir = tmp_path / "prices" / day.isoformat()
    pdir.mkdir(parents=True)
    with (pdir / "snap.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "captured_at",
                "game_date",
                "matchup",
                "event_id",
                "market",
                "side",
                "entity",
                "line",
                "book",
                "american",
                "opposite_american",
                "source",
            ]
        )
        for bk, line in (("fanduel", 228.5), ("circa", 228.5), ("pinnacle", 228.5), ("draftkings", 229.5)):
            w.writerow(
                [
                    "2026-12-14T20:00:00Z",
                    day.isoformat(),
                    "DEN @ LAL",
                    "ev1",
                    "game_total",
                    "under",
                    "",
                    line,
                    bk,
                    -110,
                    -110,
                    "oddsapi",
                ]
            )
            w.writerow(
                [
                    "2026-12-14T20:00:00Z",
                    day.isoformat(),
                    "DEN @ LAL",
                    "ev1",
                    "game_total",
                    "over",
                    "",
                    line,
                    bk,
                    -110,
                    -110,
                    "oddsapi",
                ]
            )

    rows = [_ledger_row()]
    ctx = {
        "ev1": GameContext(
            injuries=(
                Injury("espn", "DEN", "Nikola Jokić", "Out", "", "2026-12-14T19:00:00Z"),
                Injury("espn", "MIN", "Rudy Gobert", "Questionable", "", "2026-12-14T19:00:00Z"),
                Injury("espn", "DEN", "Bench Guy", "Out", "", "2026-12-14T19:00:00Z"),
            )
        )
    }
    picks = darko_bands.daily_picks(tmp_path, day, rows, ctx)
    assert len(picks) == 2
    assert picks[0].player == "Nikola Jokić"
    assert picks[0].side == "under"
    assert picks[0].tag == "ACTIVE (stale)"
    assert picks[0].stale_gap == 1.0
    assert picks[1].player == "Rudy Gobert"
    assert picks[1].side == "over"
    assert picks[1].tag == "MONITOR (GTD)"

    card = build_card(rows, day=day, context=ctx, darko_picks=picks)
    assert card.buys() == []  # research-only: never creates a buy
    html_out = render_html(card)
    text_out = render_text(card)
    assert "DARKO Star-Out Total Watch" in html_out
    assert "ACTIVE (stale)" in html_out
    assert "Nikola Jokić" in text_out


def test_read_bands_pre_tip_only_and_state_tree(tmp_path: Path) -> None:
    day = Date(2026, 12, 14)
    darko.save(tmp_path, day, [DarkoPlayer("Nikola Jokic", "Denver Nuggets", 6.8, 4.8, 2.0, 36.0)])

    # Pre-tip alert at 20:00Z (tip is 00:00Z next day)
    adir = tmp_path / "alerts" / day.isoformat()
    adir.mkdir(parents=True)
    with (adir / "a1.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["detected_at", "game_date", "event_id", "matchup", "kind", "detail", "before", "after"])
        w.writerow(
            [
                "2026-12-14T20:00:00Z",
                day.isoformat(),
                "ev1",
                "DEN @ LAL",
                "injury",
                "DEN Nikola Jokic: Day-To-Day -> Out",
                "Day-To-Day",
                "Out",
            ]
        )

    pdir = tmp_path / "prices" / day.isoformat()
    pdir.mkdir(parents=True)
    with (pdir / "p1.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "captured_at",
                "game_date",
                "matchup",
                "event_id",
                "market",
                "side",
                "entity",
                "line",
                "book",
                "american",
                "opposite_american",
                "source",
            ]
        )
        for bk, line in (("fanduel", 228.5), ("pinnacle", 228.5), ("draftkings", 229.5)):
            w.writerow(
                [
                    "2026-12-14T20:05:00Z",
                    day.isoformat(),
                    "DEN @ LAL",
                    "ev1",
                    "game_total",
                    "under",
                    "",
                    line,
                    bk,
                    -110,
                    -110,
                    "oddsapi",
                ]
            )

    graded = [_ledger_row(away_score=108, home_score=112)]  # total = 220 < 229.5 -> Under win
    reads = darko_bands.read_bands(tmp_path, graded)
    assert len(reads) == 4
    off_stale, off_all = reads[0], reads[1]
    assert off_stale.n == 1
    assert off_stale.record == "1-0"
    assert off_all.n == 1
    assert "darko" in state.TREES
    assert "darko" in state.LIVE
