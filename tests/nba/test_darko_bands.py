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


def test_daily_pos_clv_team_darko_and_card_render(tmp_path: Path) -> None:
    day = Date(2026, 12, 16)
    darko.write_snapshot(
        tmp_path,
        day,
        [
            _player("Bam Adebayo", "MIA", o_dpm=1.2, d_dpm=2.0, x_minutes=34.0),
            _player("Tyler Herro", "MIA", o_dpm=2.4, d_dpm=-0.8, x_minutes=34.0),
            _player("Ja Morant", "MEM", o_dpm=3.0, d_dpm=-0.4, x_minutes=34.0),
            _player("Jaren Jackson Jr.", "MEM", o_dpm=0.4, d_dpm=2.6, x_minutes=32.0),
        ],
    )
    pdir = tmp_path / "prices" / day.isoformat()
    pdir.mkdir(parents=True)
    header = [
        "captured_at", "game_date", "matchup", "event_id", "market", "side",
        "entity", "line", "book", "american", "opposite_american", "source",
    ]
    with (pdir / "board_20261216T183000Z.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        # Sharp consensus Total = 226.5, DraftKings stale at 227.5 (-113)
        for bk, ln, u_am, o_am in (
            ("fanduel", 226.5, -110, -110),
            ("pinnacle", 226.5, -108, -108),
            ("betmgm", 226.5, -108, -110),
            ("draftkings", 227.5, -113, -107),
        ):
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_mm", "game_total", "under", "", ln, bk, u_am, o_am, "oddsapi"])
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_mm", "game_total", "over", "", ln, bk, o_am, u_am, "oddsapi"])
        # Sharp consensus ATS = MEM +1.5, BetMGM stale at MEM +2.0 (-110)
        for bk, h_ln in (("fanduel", 1.5), ("pinnacle", 1.5), ("draftkings", 1.5), ("betmgm", 2.0)):
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_mm", "game_ats", "MEM", "", h_ln, bk, -110, -110, "oddsapi"])
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_mm", "game_ats", "MIA", "", -h_ln, bk, -110, -110, "oddsapi"])
        # Sharp consensus ML = MIA -130 / MEM +110, DraftKings stale at MIA -115
        for bk, m_am, a_am in (("fanduel", 110, -130), ("pinnacle", 110, -130), ("draftkings", 100, -115)):
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_mm", "game_ml", "MEM", "", "", bk, m_am, a_am, "oddsapi"])
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_mm", "game_ml", "MIA", "", "", bk, a_am, m_am, "oddsapi"])

    row = _ledger_row(
        slate_date=day.isoformat(),
        event_id="ev_mm",
        matchup="MIA @ MEM",
        tip_utc="2026-12-17T01:00:00Z",
        line=227.5,
    )
    plays = darko_bands.daily_pos_clv(tmp_path, day, [row])
    markets = {p.market for p in plays}
    assert {"Total", "ATS", "ML"} <= markets

    td = darko_bands.team_darko_metrics(tmp_path, day)
    assert "MIA" in td and "MEM" in td
    assert td["MIA"].top_player == "Bam Adebayo"
    assert td["MEM"].top_player == "Jaren Jackson Jr."

    card = build_card([row], day=day, pos_clv_plays=plays, team_darko=td)
    html = render_html(card)
    txt = render_text(card)
    assert "<b>+CLV PLAY:" in html
    assert "TOTAL Under 227.5" in html
    assert "ATS MEM +2" in html
    assert "ML MIA ML" in html
    assert "<b>Team DARKO</b>" in html
    assert "MIA: Net" in html and "MEM: Net" in html
    assert "Daily +CLV Plays" in html
    assert "+CLV PLAY:" in txt
    assert "Team DARKO:" in txt


def test_straddle_suppressed_steam_excluded_and_buyback_watch(tmp_path: Path) -> None:
    day = Date(2026, 12, 16)
    pdir = tmp_path / "prices" / day.isoformat()
    pdir.mkdir(parents=True)
    header = [
        "captured_at", "game_date", "matchup", "event_id", "market", "side",
        "entity", "line", "book", "american", "opposite_american", "source",
    ]
    # Opening board at 16:00Z: total = 227.0 across books
    with (pdir / "board_20261216T160000Z.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for bk in ("fanduel", "pinnacle", "draftkings", "betmgm"):
            w.writerow(["2026-12-16T16:00:00Z", day.isoformat(), "MIA @ MEM", "ev_st", "game_total", "under", "", 227.0, bk, -110, -110, "oddsapi"])
            w.writerow(["2026-12-16T16:00:00Z", day.isoformat(), "MIA @ MEM", "ev_st", "game_total", "over", "", 227.0, bk, -110, -110, "oddsapi"])
    # Latest board at 18:30Z: steamed down to 224.0; DK at 223.5 and BetMGM at 224.5 (whole-number straddle)
    with (pdir / "board_20261216T183000Z.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for bk, ln in (("fanduel", 224.0), ("pinnacle", 224.0), ("draftkings", 223.5), ("betmgm", 224.5)):
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_st", "game_total", "under", "", ln, bk, -110, -110, "oddsapi"])
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_st", "game_total", "over", "", ln, bk, -110, -110, "oddsapi"])
    # Alt total snapshot: includes 225.5 (must be ignored since < 227), 227.5 (-138), and 230.0 (-175)
    with (pdir / "alt_20261216T183000Z.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for bk, ln, am in (
            ("draftkings", 225.5, -120),
            ("betmgm", 227.5, -138),
            ("draftkings", 230.0, -175),
        ):
            w.writerow(["2026-12-16T18:30:00Z", day.isoformat(), "MIA @ MEM", "ev_st", "alt_total", "under", "", ln, bk, am, 100, "oddsapi"])

    row = _ledger_row(
        slate_date=day.isoformat(),
        event_id="ev_st",
        matchup="MIA @ MEM",
        tip_utc="2026-12-17T01:00:00Z",
        line=224.0,
        away_score=106,
        home_score=113,
    )
    # 1. Both-sides +-0.5 straddle AND already-priced steam must produce ZERO bold +CLV plays
    plays = darko_bands.daily_pos_clv(tmp_path, day, [row])
    assert plays == []

    # 2. Steamed buy-back strictly recommends >= 227 (227.5) and +1 poss (230.0)
    sbs = darko_bands.daily_steam_buybacks(tmp_path, day, [row])
    assert len(sbs) == 1
    assert sbs[0].side == "under"
    assert sbs[0].at_open_line == 227.5
    assert sbs[0].at_open_american == -138.0
    assert sbs[0].plus1p_line == 230.0
    assert sbs[0].plus1p_american == -175.0

    # 3. Season audit grades all three cohorts (total = 219 -> all 3 win)
    sbands = darko_bands.read_steam_buyback_bands(tmp_path, [row])
    assert [b.n for b in sbands] == [1, 1, 1]
    assert all(b.record == "1-0" for b in sbands)

    # 4. Card HTML & TXT render the steamed buy-back line and section
    card = build_card([row], day=day, pos_clv_plays=plays, steam_buybacks=sbs, steam_bands=sbands)
    html = render_html(card)
    txt = render_text(card)
    assert "Steamed buy-back (alt)" in html
    assert "Under 227.5 (-138, BetMGM)" in html
    assert "Under 230 (-175, DraftKings)" in html
    assert "Steamed Total Buy-Back Watch" in html
    assert "Steamed buy-back (227->224):" in txt
