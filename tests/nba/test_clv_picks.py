"""Tests for research-only NBA daily +CLV scanner and graded audit."""

from __future__ import annotations

from datetime import date as Date
from pathlib import Path

from nba_engine import clv_picks
from nba_engine.audit import schedule_bands
from nba_engine.data import boxes, capture
from nba_engine.data.capture import QuoteRow
from nba_engine.schemas import GameResult, PlayerLine


def _q(
    *,
    ts: str = "2026-12-16T18:00:00Z",
    day: str = "2026-12-16",
    matchup: str = "MIA @ MEM",
    eid: str = "g1",
    market: str = "game_ats",
    side: str = "home",
    entity: str = "MEM",
    line: float = 2.5,
    book: str = "betmgm",
    american: float = -115.0,
    opp: float = -105.0,
) -> QuoteRow:
    return QuoteRow(
        captured_at=ts,
        game_date=day,
        matchup=matchup,
        event_id=eid,
        market=market,
        side=side,
        entity=entity,
        line=line,
        book=book,
        american=american,
        opposite_american=opp,
        source="oddsapi",
    )


def test_ats_requires_one_point_vs_sharp_and_juice_cap() -> None:
    rows = [
        # Sharp consensus at +1.5 (MEM)
        _q(book="circasports", line=1.5, american=-110.0),
        _q(book="lowvig", line=1.5, american=-105.0),
        _q(book="betonlineag", line=1.5, american=-108.0),
        # BetMGM at +2.5 (-118) -> +1.0 pt edge, clears!
        _q(book="betmgm", line=2.5, american=-118.0),
        # Game 2: only +0.5 pt ATS edge -> rejected
        _q(eid="g2", matchup="CLE @ ORL", book="circasports", line=4.0, american=-110.0),
        _q(eid="g2", matchup="CLE @ ORL", book="lowvig", line=4.0, american=-105.0),
        _q(eid="g2", matchup="CLE @ ORL", book="draftkings", line=4.5, american=-110.0),
        # Game 3: +1.0 pt edge but juice -130 -> rejected
        _q(eid="g3", matchup="UTA @ CHI", book="circasports", line=0.0, american=-110.0),
        _q(eid="g3", matchup="UTA @ CHI", book="lowvig", line=0.0, american=-106.0),
        _q(eid="g3", matchup="UTA @ CHI", book="betmgm", line=1.0, american=-130.0),
    ]
    rep = clv_picks.scan_day("2026-12-16", rows)
    assert rep.games == 3
    assert len(rep.picks) == 1
    p = rep.picks[0]
    assert p.event_id == "g1"
    assert p.book == "betmgm"
    assert p.edge_pts == 1.0
    assert p.trigger == "sharp_edge"


def test_totals_sharp_edge_steam_and_reject_worse_than_sharp() -> None:
    rows = [
        # Game 1: Over 226.5 at BetMGM vs sharp 227.5 -> +1.0 pt edge
        _q(eid="t1", market="game_total", side="over", entity="", book="circasports", line=227.5),
        _q(eid="t1", market="game_total", side="over", entity="", book="lowvig", line=227.5),
        _q(eid="t1", market="game_total", side="over", entity="", book="betmgm", line=226.5, american=-112.0),
        # Game 2: Under steamed 220 -> 218.5 (+1.5 pt toward Under), DK still at sharp 218.5 -> qualifies via steam
        _q(ts="2026-12-16T14:00:00Z", eid="t2", matchup="WAS @ BOS", market="game_total", side="under", entity="", book="circasports", line=220.0),
        _q(ts="2026-12-16T14:00:00Z", eid="t2", matchup="WAS @ BOS", market="game_total", side="under", entity="", book="lowvig", line=220.0),
        _q(ts="2026-12-16T18:00:00Z", eid="t2", matchup="WAS @ BOS", market="game_total", side="under", entity="", book="circasports", line=218.5),
        _q(ts="2026-12-16T18:00:00Z", eid="t2", matchup="WAS @ BOS", market="game_total", side="under", entity="", book="lowvig", line=218.5),
        _q(ts="2026-12-16T18:00:00Z", eid="t2", matchup="WAS @ BOS", market="game_total", side="under", entity="", book="draftkings", line=218.5, american=-110.0),
        # Game 3: Under steamed 220 -> 218.5, but DK overshot to 218.0 (-0.5 pt worse than sharp) -> REJECTED
        _q(ts="2026-12-16T14:00:00Z", eid="t3", matchup="PHX @ DET", market="game_total", side="under", entity="", book="circasports", line=220.0),
        _q(ts="2026-12-16T14:00:00Z", eid="t3", matchup="PHX @ DET", market="game_total", side="under", entity="", book="lowvig", line=220.0),
        _q(ts="2026-12-16T18:00:00Z", eid="t3", matchup="PHX @ DET", market="game_total", side="under", entity="", book="circasports", line=218.5),
        _q(ts="2026-12-16T18:00:00Z", eid="t3", matchup="PHX @ DET", market="game_total", side="under", entity="", book="lowvig", line=218.5),
        _q(ts="2026-12-16T18:00:00Z", eid="t3", matchup="PHX @ DET", market="game_total", side="under", entity="", book="draftkings", line=218.0, american=-110.0),
    ]
    rep = clv_picks.scan_day("2026-12-16", rows)
    by_eid = {p.event_id: p for p in rep.picks}
    assert set(by_eid) == {"t1", "t2"}
    assert by_eid["t1"].edge_pts == 1.0
    assert by_eid["t2"].trigger == "steam"
    assert by_eid["t2"].steam_pts == 1.5
    assert "t3" not in by_eid


def test_save_load_render_and_audit_grading(tmp_path: Path) -> None:
    day = Date(2026, 12, 15)
    card_rows = [
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="home", book="circasports", line=1.5),
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="home", book="lowvig", line=1.5),
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="home", book="betmgm", line=2.5, american=-110.0),
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_total", side="over", entity="", book="circasports", line=227.5),
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_total", side="over", entity="", book="lowvig", line=227.5),
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_total", side="over", entity="", book="betmgm", line=226.5, american=-110.0),
    ]
    rep = clv_picks.scan_day("2026-12-15", card_rows)
    saved = clv_picks.save_report(rep, tmp_path)
    reloaded = clv_picks.load_report(saved)
    assert reloaded == rep
    assert "MEM +2.5" in clv_picks.render_scan_text(rep)
    assert "MEM +2.5" in clv_picks.render_scan_html(rep)

    # Write closing sharp quotes (MEM closed +1.0 -> +1.5 pt CLV; Total closed 228.0 -> +1.5 pt CLV)
    close_rows = [
        _q(ts="2026-12-15T23:55:00Z", day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="home", book="circasports", line=1.0),
        _q(ts="2026-12-15T23:55:00Z", day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="home", book="lowvig", line=1.0),
        _q(ts="2026-12-15T23:55:00Z", day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_total", side="over", entity="", book="circasports", line=228.0),
        _q(ts="2026-12-15T23:55:00Z", day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_total", side="over", entity="", book="lowvig", line=228.0),
    ]
    capture.write_snapshot(close_rows, tmp_path, day, label="close-g1", captured_at="2026-12-15T23:55:00Z")

    # Write ESPN final: MIA 112 @ MEM 111 (MEM +2.5 WINS, Over 226.5 LOSS since total=223)
    boxes.write_results(
        tmp_path,
        day,
        [
            GameResult(
                espn_id="e1",
                game_date=day,
                away="MIA",
                home="MEM",
                state="STATUS_FINAL",
                away_q=(28, 28, 28, 28),
                home_q=(27, 28, 28, 28),
            )
        ],
    )

    audit = clv_picks.audit_picks(tmp_path, Date(2026, 12, 16))
    assert audit.yesterday_summary.wins == 1
    assert audit.yesterday_summary.losses == 1
    assert audit.yesterday_summary.clv_beat == 2
    assert audit.yesterday_summary.avg_clv_pts == 1.5
    assert audit.ats_summary.wins == 1
    assert audit.total_summary.losses == 1
    txt = clv_picks.render_audit_text(audit)
    assert "closed +CLV 2/2" in txt
    assert "Yesterday's Picks" in clv_picks.render_audit_html(audit)


def test_post_tip_and_out_of_sync_live_quotes_are_ignored() -> None:
    # Sharp books quoted pre-game at 224.0 (23:00Z); BetMGM kept quoting in-play at 233.5 (03:50Z)
    rows = [
        _q(ts="2026-12-15T23:00:00Z", eid="g_live", market="game_total", side="under", entity="", book="circasports", line=224.0),
        _q(ts="2026-12-15T23:00:00Z", eid="g_live", market="game_total", side="under", entity="", book="lowvig", line=224.0),
        _q(ts="2026-12-16T03:50:00Z", eid="g_live", market="game_total", side="under", entity="", book="betmgm", line=233.5, american=-105.0),
    ]
    # Rejected by timestamp-sync guard even without tips_by_event
    assert clv_picks.scan_day("2026-12-15", rows).picks == ()
    # Also rejected by tips_by_event pre-tip filter
    assert clv_picks.scan_day("2026-12-15", rows, tips_by_event={"g_live": "2026-12-16T00:00:00Z"}).picks == ()


def test_away_team_code_spread_label_and_grading(tmp_path: Path) -> None:
    day = Date(2026, 12, 15)
    # OddsAPI stores team code ("MIA") in QuoteRow.side, not "away"
    rows = [
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="MIA", book="circasports", line=2.5),
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="MIA", book="lowvig", line=2.5),
        _q(day="2026-12-15", matchup="MIA @ MEM", eid="g1", market="game_ats", side="MIA", book="draftkings", line=3.5, american=-110.0),
    ]
    rep = clv_picks.scan_day("2026-12-15", rows)
    assert len(rep.picks) == 1
    assert rep.picks[0].label == "MIA +3.5"
    clv_picks.save_report(rep, tmp_path)

    # MIA loses by 2 (108-110) -> MIA +3.5 WINS (whereas MEM +3.5 would also win, so test MIA losing by 5 -> LOSS!)
    boxes.write_results(
        tmp_path,
        day,
        [
            GameResult(
                espn_id="e1",
                game_date=day,
                away="MIA",
                home="MEM",
                state="STATUS_FINAL",
                away_q=(25, 25, 25, 25),
                home_q=(26, 26, 26, 27),
            )
        ],
    )
    audit = clv_picks.audit_picks(tmp_path, Date(2026, 12, 16))
    assert audit.yesterday_summary.losses == 1
    assert audit.yesterday_summary.wins == 0


def test_started_games_excluded_and_ungraded_has_no_realised_clv(tmp_path: Path) -> None:
    day = Date(2026, 12, 16)
    rows = [
        _q(ts="2026-12-16T17:00:00Z", day="2026-12-16", matchup="MIA @ MEM", eid="g_early", market="game_ats", side="MEM", book="circasports", line=1.5),
        _q(ts="2026-12-16T17:00:00Z", day="2026-12-16", matchup="MIA @ MEM", eid="g_early", market="game_ats", side="MEM", book="lowvig", line=1.5),
        _q(ts="2026-12-16T17:00:00Z", day="2026-12-16", matchup="MIA @ MEM", eid="g_early", market="game_ats", side="MEM", book="betmgm", line=2.5, american=-110.0),
    ]
    # Game tipped at 18:00Z; card runs at 19:00Z -> must be skipped
    assert clv_picks.scan_day(
        "2026-12-16",
        rows,
        tips_by_event={"g_early": "2026-12-16T18:00:00Z"},
        now_utc="2026-12-16T19:00:00Z",
    ).picks == ()

    # Save before tip, audit before final -> realised_clv_pts must be None (not provisional quote)
    rep = clv_picks.scan_day(
        "2026-12-16",
        rows,
        tips_by_event={"g_early": "2026-12-16T23:00:00Z"},
        now_utc="2026-12-16T17:30:00Z",
    )
    clv_picks.save_report(rep, tmp_path)
    capture.write_snapshot(rows, tmp_path, day, label="card", captured_at="2026-12-16T17:00:00Z")
    audit = clv_picks.audit_picks(tmp_path, day)
    assert audit.season_summary.clv_n == 0


def test_pra_under_watchlist_props_band_overlap_and_pdf(tmp_path: Path) -> None:
    day = Date(2026, 12, 15)
    rows = [
        # 1. PRA Under via +1.0 pt line edge (Jalen Green Under 22.5 DK vs 21.5 consensus)
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_pra", side="under", entity="Jalen Green", book="betonlineag", line=21.5, american=-115.0, opp=-115.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_pra", side="under", entity="Jalen Green", book="fanduel", line=21.5, american=-112.0, opp=-118.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_pra", side="under", entity="Jalen Green", book="draftkings", line=22.5, american=-110.0, opp=-110.0),
        # 2. PRA Under via >= +3.0% no-vig prob edge at same line (consensus -145/+115 -> fair ~56.3% vs DK -110 -> 52.4% => +3.9%)
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_pra", side="under", entity="Paolo Banchero", book="betonlineag", line=35.5, american=-145.0, opp=115.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_pra", side="under", entity="Paolo Banchero", book="fanduel", line=35.5, american=-145.0, opp=115.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_pra", side="under", entity="Paolo Banchero", book="draftkings", line=35.5, american=-110.0, opp=-110.0),
        # 3. Watchlist: Cade Cunningham REB Under 6.5 (DK -105 vs consensus 6.5 -120/-110 -> positive no-vig edge)
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_reb", side="under", entity="Cade Cunningham", book="circasports", line=6.5, american=-120.0, opp=-100.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_reb", side="under", entity="Cade Cunningham", book="betonlineag", line=6.5, american=-120.0, opp=-100.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_reb", side="under", entity="Cade Cunningham", book="draftkings", line=6.5, american=-105.0, opp=-115.0),
        # 4. Watchlist: Tristan da Silva 3PM Under 1.5 (BetMGM +105 vs consensus 1.5 -115/-115 -> positive edge)
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_3pm", side="under", entity="Tristan da Silva", book="circasports", line=1.5, american=-115.0, opp=-105.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_3pm", side="under", entity="Tristan da Silva", book="betonlineag", line=1.5, american=-115.0, opp=-105.0),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="pl_3pm", side="under", entity="Tristan da Silva", book="betmgm", line=1.5, american=105.0, opp=-130.0),
        # 5. Game Total Under overlapping rested_visitor_under band (+1.0 pt vs sharp)
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="game_total", side="under", entity="", book="circasports", line=217.5),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="game_total", side="under", entity="", book="lowvig", line=217.5),
        _q(day="2026-12-15", matchup="DET @ ORL", eid="p1", market="game_total", side="under", entity="", book="draftkings", line=218.5, american=-110.0),
    ]
    # Build a schedule where DET has 2 days rest (played Dec 12) and ORL plays 3rd home game in 4 days (Dec 12, 14, 15)
    sched = schedule_bands.Schedule()
    sched.add(Date(2026, 12, 12), "DET", "BOS")
    sched.add(Date(2026, 12, 12), "MIA", "ORL")
    sched.add(Date(2026, 12, 14), "NYK", "ORL")
    sched.add(Date(2026, 12, 15), "DET", "ORL")

    rep = clv_picks.scan_day("2026-12-15", rows, schedule=sched)
    by_label = {p.label: p for p in rep.picks}
    assert "Jalen Green PRA Under 22.5" in by_label
    assert "Paolo Banchero PRA Under 35.5" in by_label
    assert "Cade Cunningham REB Under 6.5" in by_label
    assert "Tristan da Silva 3PM Under 1.5" in by_label
    assert "DET @ ORL Under 218.5" in by_label
    assert by_label["Cade Cunningham REB Under 6.5"].trigger == "watchlist"
    assert by_label["Tristan da Silva 3PM Under 1.5"].trigger == "watchlist"
    assert clv_picks.BAND_PRA_UNDER in by_label["Jalen Green PRA Under 22.5"].bands
    assert clv_picks.BAND_RESTED_VISITOR_UNDER in by_label["DET @ ORL Under 218.5"].bands

    # PDF renders cleanly
    scan_pdf = clv_picks.render_scan_pdf(rep)
    assert scan_pdf.startswith(b"%PDF-")

    # Save & grade against player box lines (including a DNP void for da Silva)
    clv_picks.save_report(rep, tmp_path)
    boxes.write_results(
        tmp_path,
        day,
        [
            GameResult(
                espn_id="e2",
                game_date=day,
                away="DET",
                home="ORL",
                state="STATUS_FINAL",
                away_q=(25, 25, 25, 25),
                home_q=(26, 26, 26, 26),
                players=(
                    PlayerLine("1", "DET", "Jalen Green", 32, 14, 3, 2, 2),  # PRA=19 -> WIN
                    PlayerLine("2", "ORL", "Paolo Banchero", 36, 28, 7, 5, 2),  # PRA=40 -> LOSS
                    PlayerLine("3", "DET", "Cade Cunningham", 34, 22, 5, 8, 2),  # REB=5 -> WIN
                    PlayerLine("4", "ORL", "Tristan da Silva", 0, 0, 0, 0, 0, dnp=True),  # DNP -> PUSH
                ),
            )
        ],
    )
    audit = clv_picks.audit_picks(tmp_path, Date(2026, 12, 16))
    assert audit.pra_summary.wins == 1
    assert audit.pra_summary.losses == 1
    assert audit.watchlist_summary.wins == 1
    assert audit.watchlist_summary.n == 1  # DNP void excluded from staked count / ROI
    assert audit.band_clv_summary.wins == 2  # Jalen Green PRA Under + DET@ORL Under (204 < 218.5)
    assert audit.band_clv_summary.losses == 1  # Banchero PRA Under
    audit_pdf = clv_picks.render_audit_pdf(audit)
    assert audit_pdf.startswith(b"%PDF-")


def test_player_alias_and_per_book_pra_eligibility(tmp_path: Path) -> None:
    day = Date(2026, 12, 15)
    # DK has +0.5 pt line (22.0 vs 21.5) which fails both >=+1pt and same-line prob test,
    # while BetMGM has 21.5 at -105 vs consensus -145/+115 -> +5.1% prob edge and MUST qualify!
    rows = [
        _q(day="2026-12-15", matchup="WAS @ BOS", eid="a1", market="pl_pra", side="under", entity="Carlton Carrington", book="betonlineag", line=21.5, american=-145.0, opp=115.0),
        _q(day="2026-12-15", matchup="WAS @ BOS", eid="a1", market="pl_pra", side="under", entity="Carlton Carrington", book="fanduel", line=21.5, american=-145.0, opp=115.0),
        _q(day="2026-12-15", matchup="WAS @ BOS", eid="a1", market="pl_pra", side="under", entity="Carlton Carrington", book="draftkings", line=22.0, american=-115.0, opp=-105.0),
        _q(day="2026-12-15", matchup="WAS @ BOS", eid="a1", market="pl_pra", side="under", entity="Carlton Carrington", book="betmgm", line=21.5, american=-105.0, opp=-115.0),
    ]
    rep = clv_picks.scan_day("2026-12-15", rows)
    assert len(rep.picks) == 1
    assert rep.picks[0].book == "betmgm"
    clv_picks.save_report(rep, tmp_path)

    # ESPN box lists him as "Bub Carrington" -> settle.find_player resolves alias!
    boxes.write_results(
        tmp_path,
        day,
        [
            GameResult(
                espn_id="e3",
                game_date=day,
                away="WAS",
                home="BOS",
                state="STATUS_FINAL",
                away_q=(25, 25, 25, 25),
                home_q=(26, 26, 26, 26),
                players=(PlayerLine("9", "WAS", "Bub Carrington", 30, 10, 4, 4, 1),),  # PRA=18 -> WIN
            )
        ],
    )
    audit = clv_picks.audit_picks(tmp_path, Date(2026, 12, 16))
    assert audit.pra_summary.wins == 1


def test_pra_z_score_leaders_paired_with_clv_and_audited(tmp_path: Path) -> None:
    day = Date(2026, 12, 15)
    z_leaders = (
        clv_picks.PraZLeader("DeMar DeRozan", n=15, wins=13, losses=2, z_score=2.85, units=9.79, roi=0.653),
    )
    # DeRozan has +0.5 pt Under edge (below general +1.0 pt bar, but qualifies via PRA Z-screen + +CLV!)
    rows = [
        _q(day="2026-12-15", matchup="SAC @ LAL", eid="z1", market="pl_pra", side="under", entity="DeMar DeRozan", book="betonlineag", line=28.5, american=-115.0, opp=-115.0),
        _q(day="2026-12-15", matchup="SAC @ LAL", eid="z1", market="pl_pra", side="under", entity="DeMar DeRozan", book="fanduel", line=28.5, american=-112.0, opp=-118.0),
        _q(day="2026-12-15", matchup="SAC @ LAL", eid="z1", market="pl_pra", side="under", entity="DeMar DeRozan", book="draftkings", line=29.0, american=-110.0, opp=-110.0),
    ]
    rep = clv_picks.scan_day("2026-12-15", rows, pra_z_leaders=z_leaders)
    assert len(rep.picks) == 1
    p = rep.picks[0]
    assert p.trigger == "pra_z_clv"
    assert any("PRA Z-screen" in b for b in p.bands)
    saved = clv_picks.save_report(rep, tmp_path)
    assert clv_picks.load_report(saved) == rep
    assert "DeMar DeRozan" in clv_picks.render_scan_text(rep)
    assert "PRA Under Z-Score Monitor" in clv_picks.render_scan_html(rep)

    boxes.write_results(
        tmp_path,
        day,
        [
            GameResult(
                espn_id="e4",
                game_date=day,
                away="SAC",
                home="LAL",
                state="STATUS_FINAL",
                away_q=(25, 25, 25, 25),
                home_q=(26, 26, 26, 26),
                players=(PlayerLine("10", "SAC", "DeMar DeRozan", 34, 18, 4, 3, 0),),  # PRA=25 -> WIN
            )
        ],
    )
    audit = clv_picks.audit_picks(tmp_path, Date(2026, 12, 16))
    assert audit.pra_z_summary.wins == 1
    assert audit.band_clv_summary.wins == 1


def test_tightened_filters_reject_half_pt_totals_adverse_steam_and_neg_ev_props() -> None:
    rows = [
        # 1. Total with only +0.5 pt vs sharp -> REJECTED (MIN_TOTAL_EDGE = 1.0)
        _q(eid="t_half", market="game_total", side="over", entity="", book="circasports", line=236.0),
        _q(eid="t_half", market="game_total", side="over", entity="", book="lowvig", line=236.0),
        _q(eid="t_half", market="game_total", side="over", entity="", book="betmgm", line=235.5, american=-112.0),
        # 2. Total with +1.0 pt vs sharp BUT sharp open->now steamed -0.5 pt against Over -> REJECTED
        _q(ts="2026-12-16T14:00:00Z", eid="t_adv", matchup="DEN @ GSW", market="game_total", side="over", entity="", book="circasports", line=237.0),
        _q(ts="2026-12-16T14:00:00Z", eid="t_adv", matchup="DEN @ GSW", market="game_total", side="over", entity="", book="lowvig", line=237.0),
        _q(ts="2026-12-16T18:00:00Z", eid="t_adv", matchup="DEN @ GSW", market="game_total", side="over", entity="", book="circasports", line=236.5),
        _q(ts="2026-12-16T18:00:00Z", eid="t_adv", matchup="DEN @ GSW", market="game_total", side="over", entity="", book="lowvig", line=236.5),
        _q(ts="2026-12-16T18:00:00Z", eid="t_adv", matchup="DEN @ GSW", market="game_total", side="over", entity="", book="betmgm", line=235.5, american=-110.0),
        # 3. PRA Under with +1.0 pt line edge BUT negative no-vig edge at -124 -> REJECTED
        _q(eid="p_neg", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Ayo Dosunmu", book="betonlineag", line=26.5, american=-110.0, opp=-110.0),
        _q(eid="p_neg", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Ayo Dosunmu", book="fanduel", line=26.5, american=-110.0, opp=-110.0),
        _q(eid="p_neg", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Ayo Dosunmu", book="bovada", line=27.5, american=-110.0, opp=-110.0),
        _q(eid="p_neg", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Ayo Dosunmu", book="draftkings", line=27.5, american=-124.0, opp=-106.0),
        # 4. PRA Under with +1.0 pt line edge BUT consensus open->now moved 0.5 pt against Under -> REJECTED
        _q(ts="2026-12-16T14:00:00Z", eid="p_adv", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Jaden McDaniels", book="betonlineag", line=21.0, american=-110.0, opp=-110.0),
        _q(ts="2026-12-16T14:00:00Z", eid="p_adv", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Jaden McDaniels", book="fanduel", line=21.0, american=-110.0, opp=-110.0),
        _q(ts="2026-12-16T18:00:00Z", eid="p_adv", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Jaden McDaniels", book="betonlineag", line=21.5, american=-110.0, opp=-110.0),
        _q(ts="2026-12-16T18:00:00Z", eid="p_adv", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Jaden McDaniels", book="fanduel", line=21.5, american=-110.0, opp=-110.0),
        _q(ts="2026-12-16T18:00:00Z", eid="p_adv", matchup="OKC @ MIN", market="pl_pra", side="under", entity="Jaden McDaniels", book="draftkings", line=22.5, american=-110.0, opp=-110.0),
    ]
    assert clv_picks.scan_day("2026-12-16", rows).picks == ()
