from __future__ import annotations

from pathlib import Path

from cbb_engine import bandwatch, parlay_picks
from engine_common.bands import BandRead
from engine_runtime import ledger, quotes


def _read(name: str, wins: int, losses: int, *, mirror_of: str = "") -> BandRead:
    # Interleave wins and losses across both halves so halves check passes in BandRead.verdict
    w1, l1 = wins // 2, losses // 2
    pnls = [0.91] * w1 + [-1.0] * l1 + [0.91] * (wins - w1) + [-1.0] * (losses - l1)
    exp = [-0.045] * (wins + losses)
    return BandRead(name=name, pnls=pnls, games=list(pnls), expected=exp, expected_games=list(exp), mirror_of=mirror_of)


def _row(
    eid: str,
    tip_utc: str,
    market: str,
    side: str,
    line: float,
    book: str = "draftkings",
    american: float = -110.0,
    p_fair: float = 0.50,
) -> ledger.Row:
    return ledger.Row(
        slate_date="2026-12-13",
        event_id=eid,
        tip_utc=tip_utc,
        market=market,
        side=side,
        line=line,
        book=book,
        pass_id="featured_1",
        pass_kind="featured",
        bet_of_record=True,
        status="research",
        stale_flag=False,
        quote_shard="featured_1",
        american=american,
        p_fair=p_fair,
    )


def _quote(
    eid: str,
    tip_utc: str,
    market: str,
    side: str,
    book: str,
    line: float,
    american: float = -110.0,
    opp: float = -110.0,
    captured_at: str = "2026-12-13T16:00:00Z",
) -> quotes.Quote:
    return quotes.Quote(
        captured_at=captured_at,
        game_date="2026-12-13",
        event_id=eid,
        tip_utc=tip_utc,
        market=market,
        side=side,
        entity="",
        line=line,
        book=book,
        american=american,
        opposite_american=opp,
        pass_id="board_1",
        pass_kind="board",
        source="oddsapi",
    )


def test_select_legs_filters_refusal_negative_clv_and_heavy_juice() -> None:
    called_pos = _read("Power vs mid-major (fav 10-29.5): Under", 120, 60)
    refusal = _read("Weak game (both Torvik > 200) fav ATS", 55, 125)
    watches = [
        # e1: qualifies (Under 148.5 at BetMGM vs 147.5 Circa/LowVig = +1.0 pt)
        bandwatch.Watch(called_pos.name, called_pos, _row("e1", "2026-12-13T19:00:00Z", "game_total", "under", 148.5, "betmgm", -110), "Home1", "Away1", False),
        # e2: excluded because refusal candidate hits same side
        bandwatch.Watch(called_pos.name, called_pos, _row("e2", "2026-12-13T20:00:00Z", "game_ats", "away", 4.5, "betmgm", -110), "Home2", "Away2", False),
        bandwatch.Watch(refusal.name, refusal, _row("e2", "2026-12-13T20:00:00Z", "game_ats", "away", 4.5, "betmgm", -110), "Home2", "Away2", False),
        # e3: excluded because negative CLV (DK +3.5 vs Circa +4.5 = -1.0 pt)
        bandwatch.Watch(called_pos.name, called_pos, _row("e3", "2026-12-13T21:00:00Z", "game_ats", "away", 3.5, "draftkings", -110), "Home3", "Away3", False),
        # e4: excluded because juice -130 < MAX_JUICE (-125)
        bandwatch.Watch(called_pos.name, called_pos, _row("e4", "2026-12-13T22:00:00Z", "game_ats", "away", 5.5, "betmgm", -130), "Home4", "Away4", False),
        # e5: excluded because +0.5 pt ATS is below MIN_ATS_LINE_EDGE (1.0 pt)
        bandwatch.Watch(called_pos.name, called_pos, _row("e5", "2026-12-13T22:30:00Z", "game_ats", "away", 5.0, "betmgm", -110), "Home5", "Away5", False),
    ]
    qs = [
        _quote("e1", "2026-12-13T19:00:00Z", "game_total", "under", "circasports", 147.5),
        _quote("e1", "2026-12-13T19:00:00Z", "game_total", "under", "lowvig", 147.5),
        _quote("e1", "2026-12-13T19:00:00Z", "game_total", "under", "betmgm", 148.5, -110),
        _quote("e2", "2026-12-13T20:00:00Z", "game_ats", "away", "circasports", 3.5),
        _quote("e2", "2026-12-13T20:00:00Z", "game_ats", "away", "betmgm", 4.5, -110),
        _quote("e3", "2026-12-13T21:00:00Z", "game_ats", "away", "circasports", 4.5),
        _quote("e3", "2026-12-13T21:00:00Z", "game_ats", "away", "draftkings", 3.5, -110),
        _quote("e4", "2026-12-13T22:00:00Z", "game_ats", "away", "circasports", 4.5),
        _quote("e4", "2026-12-13T22:00:00Z", "game_ats", "away", "betmgm", 5.5, -130),
        _quote("e5", "2026-12-13T22:30:00Z", "game_ats", "away", "circasports", 4.5),
        _quote("e5", "2026-12-13T22:30:00Z", "game_ats", "away", "betmgm", 5.0, -110),
    ]
    snaps, _ = parlay_picks.latest_sharp_snapshots(qs)
    legs = parlay_picks.select_legs(watches, snaps)
    assert [c.event_id for c in legs] == ["e1"]
    assert legs[0].line_edge == 1.0
    assert legs[0].book == "betmgm"
    assert "Circa" in legs[0].blurb
    assert "+1 pt" in legs[0].blurb


def test_large_slate_splits_day_and_night_windows() -> None:
    called_pos = _read("Weak-game underdog ATS", 120, 60)
    # Two day games (night=False) and two night games (night=True), all at DraftKings with +1.0 pt edge
    watches = [
        bandwatch.Watch(called_pos.name, called_pos, _row("d1", "2026-12-13T18:00:00Z", "game_ats", "away", 5.5, "draftkings", -110), "HD1", "AD1", False),
        bandwatch.Watch(called_pos.name, called_pos, _row("d2", "2026-12-13T19:00:00Z", "game_ats", "away", 4.5, "draftkings", -110), "HD2", "AD2", False),
        bandwatch.Watch(called_pos.name, called_pos, _row("n1", "2026-12-14T00:00:00Z", "game_ats", "away", 6.5, "draftkings", -108), "HN1", "AN1", True),
        bandwatch.Watch(called_pos.name, called_pos, _row("n2", "2026-12-14T01:00:00Z", "game_total", "under", 142.5, "draftkings", -112), "HN2", "AN2", True),
    ]
    qs = [
        _quote("d1", "2026-12-13T18:00:00Z", "game_ats", "away", "circasports", 4.5),
        _quote("d1", "2026-12-13T18:00:00Z", "game_ats", "away", "draftkings", 5.5, -110),
        _quote("d2", "2026-12-13T19:00:00Z", "game_ats", "away", "circasports", 3.5),
        _quote("d2", "2026-12-13T19:00:00Z", "game_ats", "away", "draftkings", 4.5, -110),
        _quote("n1", "2026-12-14T00:00:00Z", "game_ats", "away", "circasports", 5.5),
        _quote("n1", "2026-12-14T00:00:00Z", "game_ats", "away", "draftkings", 6.5, -108),
        _quote("n2", "2026-12-14T01:00:00Z", "game_total", "under", "circasports", 141.5),
        _quote("n2", "2026-12-14T01:00:00Z", "game_total", "under", "draftkings", 142.5, -112),
    ]
    rep_large = parlay_picks.build_report("2026-12-13", total_games=65, watches=watches, day_quotes=qs)
    assert rep_large.split_day_night is True
    assert len(rep_large.tickets) == 2
    assert rep_large.tickets[0].window == "Day (before 6 PM ET)"
    assert all(not leg.night for leg in rep_large.tickets[0].legs)
    assert rep_large.tickets[1].window == "Night (6 PM ET+)"
    assert all(leg.night for leg in rep_large.tickets[1].legs)
    assert rep_large.tickets[0].book == "DraftKings"
    assert rep_large.tickets[0].combined_american == parlay_picks.combine_american(-110, -110)

    rep_small = parlay_picks.build_report("2026-12-13", total_games=20, watches=watches, day_quotes=qs)
    assert rep_small.split_day_night is False
    assert all(t.window == "Full slate" for t in rep_small.tickets)

    txt = parlay_picks.render_text(rep_large)
    html = parlay_picks.render_html(rep_large)
    assert "Day (before 6 PM ET)" in txt and "Night (6 PM ET+)" in txt
    assert "Why:" in txt
    assert "CBB +CLV band picks" in html
    assert "<table>" in html


def test_same_book_pairing_preferred() -> None:
    called_pos = _read("Weak-game underdog ATS", 120, 60)
    watches = [
        bandwatch.Watch(called_pos.name, called_pos, _row("e1", "2026-12-13T18:00:00Z", "game_ats", "away", 5.5, "draftkings", -110), "H1", "A1", False),
        bandwatch.Watch(called_pos.name, called_pos, _row("e2", "2026-12-13T19:00:00Z", "game_ats", "away", 4.5, "betmgm", -110), "H2", "A2", False),
        bandwatch.Watch(called_pos.name, called_pos, _row("e3", "2026-12-13T20:00:00Z", "game_ats", "away", 6.5, "draftkings", -110), "H3", "A3", False),
        bandwatch.Watch(called_pos.name, called_pos, _row("e4", "2026-12-13T21:00:00Z", "game_ats", "away", 7.5, "betmgm", -110), "H4", "A4", False),
    ]
    qs = [
        _quote("e1", "2026-12-13T18:00:00Z", "game_ats", "away", "circasports", 4.5),
        _quote("e1", "2026-12-13T18:00:00Z", "game_ats", "away", "draftkings", 5.5, -110),
        _quote("e2", "2026-12-13T19:00:00Z", "game_ats", "away", "circasports", 3.5),
        _quote("e2", "2026-12-13T19:00:00Z", "game_ats", "away", "betmgm", 4.5, -110),
        _quote("e3", "2026-12-13T20:00:00Z", "game_ats", "away", "circasports", 5.5),
        _quote("e3", "2026-12-13T20:00:00Z", "game_ats", "away", "draftkings", 6.5, -110),
        _quote("e4", "2026-12-13T21:00:00Z", "game_ats", "away", "circasports", 6.5),
        _quote("e4", "2026-12-13T21:00:00Z", "game_ats", "away", "betmgm", 7.5, -110),
    ]
    rep = parlay_picks.build_report("2026-12-13", total_games=30, watches=watches, day_quotes=qs)
    assert len(rep.tickets) == 2
    assert {t.book for t in rep.tickets} == {"DraftKings", "BetMGM"}


def test_parlay_audit_save_grade_and_render(tmp_path: Path) -> None:
    called_pos = _read("Power vs mid-major: Under", 120, 60)
    # Day 1: 2-pick parlay wins (both legs win, +CLV at close)
    w1 = [
        bandwatch.Watch(called_pos.name, called_pos, _row("d1_a", "2026-12-12T18:00:00Z", "game_total", "under", 145.5, "draftkings", -110), "H1", "A1", False),
        bandwatch.Watch(called_pos.name, called_pos, _row("d1_b", "2026-12-12T19:00:00Z", "game_ats", "away", 5.5, "draftkings", -110), "H2", "A2", False),
    ]
    q1 = [
        _quote("d1_a", "2026-12-12T18:00:00Z", "game_total", "under", "circasports", 144.5, captured_at="2026-12-12T16:00:00Z"),
        _quote("d1_a", "2026-12-12T18:00:00Z", "game_total", "under", "draftkings", 145.5, -110, captured_at="2026-12-12T16:00:00Z"),
        _quote("d1_b", "2026-12-12T19:00:00Z", "game_ats", "away", "circasports", 4.5, captured_at="2026-12-12T16:00:00Z"),
        _quote("d1_b", "2026-12-12T19:00:00Z", "game_ats", "away", "draftkings", 5.5, -110, captured_at="2026-12-12T16:00:00Z"),
    ]
    rep1 = parlay_picks.build_report("2026-12-12", total_games=20, watches=w1, day_quotes=q1)
    p1 = tmp_path / "2026-12-12.json"
    parlay_picks.save_snapshot(rep1, p1)

    # Day 2: 2-pick parlay loses (1 win, 1 loss)
    w2 = [
        bandwatch.Watch(called_pos.name, called_pos, _row("d2_a", "2026-12-13T18:00:00Z", "game_total", "under", 140.5, "betmgm", -110), "H3", "A3", False),
        bandwatch.Watch(called_pos.name, called_pos, _row("d2_b", "2026-12-13T19:00:00Z", "game_ats", "away", 6.5, "betmgm", -110), "H4", "A4", False),
    ]
    q2 = [
        _quote("d2_a", "2026-12-13T18:00:00Z", "game_total", "under", "circasports", 139.5),
        _quote("d2_a", "2026-12-13T18:00:00Z", "game_total", "under", "betmgm", 140.5, -110),
        _quote("d2_b", "2026-12-13T19:00:00Z", "game_ats", "away", "circasports", 5.5),
        _quote("d2_b", "2026-12-13T19:00:00Z", "game_ats", "away", "betmgm", 6.5, -110),
    ]
    rep2 = parlay_picks.build_report("2026-12-13", total_games=25, watches=w2, day_quotes=q2)
    p2 = tmp_path / "2026-12-13.json"
    parlay_picks.save_snapshot(rep2, p2)

    finals = {
        ("2026-12-12", "H1", "A1"): (65, 70),  # total 135 < 145.5 -> win
        ("2026-12-12", "H2", "A2"): (70, 72),  # away -2 + 5.5 = +3.5 -> win
        ("2026-12-13", "H3", "A3"): (60, 65),  # total 125 < 140.5 -> win
        ("2026-12-13", "H4", "A4"): (60, 80),  # away -20 + 6.5 = -13.5 -> loss
    }
    closes = {
        ("2026-12-12", "d1_a", "game_total", "under"): 144.0,  # +1.5 realised CLV
        ("2026-12-12", "d1_b", "game_ats", "away"): 4.0,       # +1.5 realised CLV
        ("2026-12-13", "d2_a", "game_total", "under"): 139.0,  # +1.5 realised CLV
        ("2026-12-13", "d2_b", "game_ats", "away"): 7.0,       # -0.5 realised CLV
    }
    audit = parlay_picks.grade_snapshots(
        "2026-12-13",
        [p1, p2],
        lambda d, h, a: finals.get((d, h, a)),
        lambda d, eid, m, s: closes.get((d, eid, m, s)),
    )
    assert len(audit.day_tickets) == 1
    assert audit.day_tickets[0].outcome == "loss"
    assert audit.day_tickets[0].pnl == -1.0

    season_t = parlay_picks.summarize_tickets(audit.season_tickets)
    assert (season_t.wins, season_t.losses) == (1, 1)
    assert season_t.units > 1.5  # ~+2.64 - 1.00 = +1.64u

    season_l = parlay_picks.summarize_legs(audit.season_legs)
    assert (season_l.wins, season_l.losses) == (3, 1)

    txt = parlay_picks.render_audit_text(audit)
    html = parlay_picks.render_audit_html(audit)
    assert "CBB +CLV parlay audit — 2026-12-13" in txt
    assert "Realised +CLV at close: 3/4 legs (75%)" in txt
    assert "Season-to-date summary" in html
    assert "<table>" in html


def test_parlay_audit_matches_history_match_final_orientation(tmp_path: Path) -> None:
    from cbb_engine import history
    from cbb_engine.data import espn

    called_pos = _read("Away underdog ATS", 120, 60)
    w = [
        bandwatch.Watch(
            called_pos.name,
            called_pos,
            _row("g1", "2026-12-15T03:00:00Z", "game_ats", "away", 1.5, "betmgm", -125),
            "Oregon State Beavers",
            "Arizona State Sun Devils",
            True,
        ),
        bandwatch.Watch(
            called_pos.name,
            called_pos,
            _row("g2", "2026-12-15T02:00:00Z", "game_ats", "away", 4.5, "betmgm", -118),
            "Santa Clara Broncos",
            "McNeese Cowboys",
            True,
        ),
    ]
    q = [
        _quote("g1", "2026-12-15T03:00:00Z", "game_ats", "away", "circasports", 0.0, captured_at="2026-12-14T15:50:00Z"),
        _quote("g1", "2026-12-15T03:00:00Z", "game_ats", "away", "betmgm", 1.5, -125, captured_at="2026-12-14T15:50:00Z"),
        _quote("g2", "2026-12-15T02:00:00Z", "game_ats", "away", "circasports", 3.5, captured_at="2026-12-14T15:50:00Z"),
        _quote("g2", "2026-12-15T02:00:00Z", "game_ats", "away", "betmgm", 4.5, -118, captured_at="2026-12-14T15:50:00Z"),
    ]
    rep = parlay_picks.build_report("2026-12-14", total_games=10, watches=w, day_quotes=q)
    snap = tmp_path / "2026-12-14.json"
    parlay_picks.save_snapshot(rep, snap)

    games = [
        # Away (Arizona State) lost 81-83 -> +1.5 must grade as LOSS
        espn.Game("1", "2026-12-15T03:00Z", "Arizona State Sun Devils", "Oregon State Beavers", "STATUS_FINAL", False, False, (34, 47), (39, 44)),
        # Neutral: ESPN reversed home/away; McNeese won 86-84 -> +4.5 must grade as WIN
        espn.Game("2", "2026-12-15T02:00Z", "Santa Clara Broncos", "McNeese Cowboys", "STATUS_FINAL", True, False, (44, 40), (54, 32)),
    ]
    audit = parlay_picks.grade_snapshots(
        "2026-12-14",
        [snap],
        lambda _d, home, away: history.match_final(home, away, games),
        lambda _d, _eid, _m, _s: None,
    )
    by_eid = {g.leg.event_id: g for g in audit.day_legs}
    assert by_eid["g1"].final == (81, 83)
    assert by_eid["g1"].outcome == "loss"
    assert by_eid["g2"].final == (86, 84)
    assert by_eid["g2"].outcome == "win"
    assert audit.day_tickets[0].outcome == "loss"
    assert audit.day_tickets[0].pnl == -1.0


def test_render_text_and_html_include_season_reminder() -> None:
    from html import escape

    rep = parlay_picks.ParlayReport(
        day="2026-12-28",
        total_games=12,
        split_day_night=False,
        legs=(),
        tickets=(),
    )
    txt = parlay_picks.render_text(rep)
    html = parlay_picks.render_html(rep)
    assert parlay_picks.SEASON_REMINDER_TITLE in txt
    assert escape(parlay_picks.SEASON_REMINDER_TITLE) in html
    for heading, _ in parlay_picks.SEASON_REMINDER:
        assert heading in txt
        assert escape(heading) in html

