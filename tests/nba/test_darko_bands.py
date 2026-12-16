"""Tests for graded-only DARKO star-out total watch and daily card audit."""

from __future__ import annotations

import csv
from datetime import date as Date
from pathlib import Path

from nba_engine.audit import darko_bands
from nba_engine.audit.ledger import LedgerRow
from nba_engine.data import darko
from nba_engine.data.darko import DarkoPlayer
from nba_engine.output.card import build_card, render_html, render_text
from nba_engine.output.context import GameContext, Injury


def _player(
    name: str,
    team: str,
    *,
    o_dpm: float,
    d_dpm: float,
    x_minutes: float,
    asof: str = "2026-12-14",
) -> DarkoPlayer:
    return DarkoPlayer(
        asof_date=asof,
        nba_id=1,
        player=name,
        norm_name=darko.normalize_injury_name(name),
        team=team,
        position="C",
        dpm=o_dpm + d_dpm,
        o_dpm=o_dpm,
        d_dpm=d_dpm,
        x_minutes=x_minutes,
        x_pace=99.0,
        x_pts_100=30.0,
        x_ast_100=8.0,
        season_games=20,
    )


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


def test_classify_player() -> None:
    off_star = _player("Nikola Jokic", "DEN", o_dpm=5.2, d_dpm=1.8, x_minutes=36.0)
    def_anchor = _player("Rudy Gobert", "MIN", o_dpm=-0.5, d_dpm=2.9, x_minutes=32.0)
    bench = _player("Bench Guy", "DEN", o_dpm=-0.6, d_dpm=-0.6, x_minutes=10.0)
    assert darko_bands.classify_player(off_star) == "under"
    assert darko_bands.classify_player(def_anchor) == "over"
    assert darko_bands.classify_player(bench) is None


def test_daily_picks_and_card_render(tmp_path: Path) -> None:
    day = Date(2026, 12, 14)
    darko.write_snapshot(
        tmp_path,
        day,
        [
            _player("Nikola Jokic", "DEN", o_dpm=4.8, d_dpm=2.0, x_minutes=36.0),
            _player("Rudy Gobert", "MIN", o_dpm=-0.5, d_dpm=2.9, x_minutes=32.0),
            _player("Bench Guy", "DEN", o_dpm=-0.6, d_dpm=-0.6, x_minutes=10.0),
        ],
    )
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
            for side in ("under", "over"):
                w.writerow(
                    [
                        "2026-12-14T20:00:00Z",
                        day.isoformat(),
                        "DEN @ LAL",
                        "ev1",
                        "game_total",
                        side,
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
    assert card.buys() == []
    html_out = render_html(card)
    text_out = render_text(card)
    assert "DARKO Star-Out Total Watch" in html_out
    assert "ACTIVE (stale)" in html_out
    assert "Nikola Jokić" in text_out


def test_read_bands_pre_tip_only(tmp_path: Path) -> None:
    day = Date(2026, 12, 14)
    darko.write_snapshot(
        tmp_path, day, [_player("Nikola Jokic", "DEN", o_dpm=4.8, d_dpm=2.0, x_minutes=36.0)]
    )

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

    graded = [_ledger_row(away_score=108, home_score=112)]
    reads = darko_bands.read_bands(tmp_path, graded)
    assert len(reads) == 4
    off_stale, off_all = reads[0], reads[1]
    assert off_stale.n == 1
    assert off_stale.record == "1-0"
    assert off_all.n == 1


def test_read_bands_official_alert_post_alert_only_and_matching_close_line(tmp_path: Path) -> None:
    day = Date(2026, 12, 14)
    darko.write_snapshot(
        tmp_path, day, [_player("Nikola Jokic", "DEN", o_dpm=4.8, d_dpm=2.0, x_minutes=36.0)]
    )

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
                "injury_official",
                "DEN Nikola Jokic: Questionable -> Out",
                "Questionable",
                "Out",
            ]
        )

    pdir = tmp_path / "prices" / day.isoformat()
    pdir.mkdir(parents=True)
    header = [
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
    # Pre-alert snapshot at 20:00:00Z (same timestamp as alert) must be ignored
    with (pdir / "p0_pre.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for bk, line in (("fanduel", 230.5), ("draftkings", 232.0)):
            w.writerow(["2026-12-14T20:00:00Z", day.isoformat(), "DEN @ LAL", "ev1", "game_total", "under", "", line, bk, -110, -110, "oddsapi"])
    # Post-alert snapshot at 20:02:00Z (DK 229.5 vs 228.5 consensus -> stale +1.0p)
    with (pdir / "p1_post.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for bk, line in (("fanduel", 228.5), ("pinnacle", 228.5), ("draftkings", 229.5)):
            w.writerow(["2026-12-14T20:02:00Z", day.isoformat(), "DEN @ LAL", "ev1", "game_total", "under", "", line, bk, -110, -110, "oddsapi"])
    # Closing snapshot at 23:55:00Z moved to 227.5 (different line -> close_roi skipped, not mismatched)
    with (pdir / "p2_close.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for bk in ("fanduel", "pinnacle", "draftkings"):
            w.writerow(["2026-12-14T23:55:00Z", day.isoformat(), "DEN @ LAL", "ev1", "game_total", "under", "", 227.5, bk, -110, -110, "oddsapi"])

    reads = darko_bands.read_bands(tmp_path, [_ledger_row(away_score=108, home_score=112)])
    off_stale = reads[0]
    assert off_stale.n == 1
    assert off_stale.record == "1-0"
    assert off_stale.close_rois == []

    # When closing snapshot also carries alt_total for the original 229.5 line, close_roi is computed
    with (pdir / "p2_close.csv").open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["2026-12-14T23:55:00Z", day.isoformat(), "DEN @ LAL", "ev1", "alt_total", "under", "", 229.5, "pinnacle", -135, 115, "oddsapi"])

    reads_alt = darko_bands.read_bands(tmp_path, [_ledger_row(away_score=108, home_score=112)])
    assert len(reads_alt[0].close_rois) == 1
    assert reads_alt[0].close_rois[0] > 0
