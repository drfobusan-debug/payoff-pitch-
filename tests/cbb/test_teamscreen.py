from __future__ import annotations

from cbb_engine import audit, teamscreen
from cbb_engine.teamscreen import SCREENS, GameResult
from engine_runtime import ledger


def _row(eid: str, market: str, side: str, line: float | None, outcome: str, *, day: str = "2026-11-20",
         tip: str = "2026-11-21T00:00:00Z", american: float = -110, p: float = 0.5, book: str = "dk") -> ledger.Row:
    r = ledger.Row(slate_date=day, event_id=eid, tip_utc=tip, market=market, side=side, line=line, book=book,
                   pass_id="p", pass_kind="featured", bet_of_record=True, status="live", american=american, p_fair=p)
    r.outcome = outcome
    r.pnl = audit.pnl(r, outcome)
    return r


def _game(eid: str, day: str, home: str, away: str, hp: int, ap: int, home_line: float, total: float) -> GameResult:
    cover = hp - ap + home_line
    h = "win" if cover > 0 else "loss" if cover < 0 else "push"
    a = {"win": "loss", "loss": "win", "push": "push"}[h]
    over = "win" if hp + ap > total else "loss" if hp + ap < total else "push"
    rows = {
        ("game_ats", "home"): _row(eid, "game_ats", "home", home_line, h, day=day),
        ("game_ats", "away"): _row(eid, "game_ats", "away", -home_line, a, day=day),
        ("game_ml", "home"): _row(eid, "game_ml", "home", None, "win" if hp > ap else "loss", day=day),
        ("game_ml", "away"): _row(eid, "game_ml", "away", None, "win" if ap > hp else "loss", day=day),
        ("game_total", "over"): _row(eid, "game_total", "over", total, over, day=day),
        ("game_total", "under"): _row(eid, "game_total", "under", total,
                                      {"win": "loss", "loss": "win", "push": "push"}[over], day=day),
    }
    return GameResult(eid, day, True, home, away, hp, ap, rows)


def _season() -> list[GameResult]:
    """'Hot' covers by 10 every game; 'Cold' misses by 10; the rest split around zero."""
    out = []
    for i in range(8):
        day = f"2026-11-{10 + i:02d}"
        out.append(_game(f"h{i}", day, "Hot", f"Opp{i}", 80, 70, 0.0, 140.0))
        out.append(_game(f"c{i}", day, "Cold", f"Foe{i}", 60, 70, 0.0, 140.0))
        out.append(_game(f"n{i}", day, "Mid", f"Nob{i}", 71 if i % 2 else 69, 70, 0.0, 141.0 if i % 2 else 139.0))
    return out


def test_ats_screen_flags_best_and_worst_at_the_bar_from_games_before_the_day() -> None:
    games = _season()
    reads = teamscreen.read(games, "game_ats", {}, "2026-11-30")
    best = teamscreen.flagged(reads, SCREENS[0])
    worst = teamscreen.flagged(reads, SCREENS[1])
    assert "Hot" in best and "Cold" not in best
    assert "Cold" in worst and "Hot" not in worst
    assert best["Hot"].record == (8, 0, 0)
    assert "Mid" not in best and "Mid" not in worst
    # Nothing played before the 14th counts on the 14th, and four games miss the five-game minimum.
    assert not teamscreen.read(games, "game_ats", {}, "2026-11-14")


def test_the_adjustment_takes_off_the_opponent_tier_mean() -> None:
    games = [_game(f"g{i}", f"2026-11-{10 + i}", "Dog", "Top", 70, 75, 10.0, 140.0) for i in range(6)]
    games += [_game(f"x{i}", f"2026-11-{10 + i}", "Other", f"Weak{i}", 70, 70, 0.0, 140.0) for i in range(6)]
    rank = {"Top": 5, **{f"Weak{i}": 300 for i in range(6)}}
    reads = {t.team: t for t in teamscreen.read(games, "game_ats", rank, "2026-12-01")}
    # Every team facing a top-50 opponent covered by 5, so Dog's +5 is the tier's norm, not an edge.
    assert reads["Dog"].raw == 5.0 and abs(reads["Dog"].adj) < 1e-9


def test_picks_list_the_days_games_and_the_side_each_screen_monitors() -> None:
    games = _season()
    reads = {m: teamscreen.read(games, m, {}, "2026-11-30") for m in teamscreen.MARKETS}
    flags = {s: teamscreen.flagged(reads[s.market], s, 1.5) for s in SCREENS}
    tip = "2026-12-01T01:00:00Z"  # 8 PM ET on the 30th
    today = [
        _row("t1", "game_ats", "home", -3.5, "", day="2026-11-30", tip=tip),
        _row("t1", "game_ats", "away", 3.5, "", day="2026-11-30", tip=tip),
        _row("t1", "game_ml", "away", None, "", day="2026-11-30", tip=tip, american=150),
        _row("t1", "game_ml", "home", None, "", day="2026-11-30", tip=tip, american=-170),
        _row("t1", "game_total", "under", 141.5, "", day="2026-11-30", tip=tip),
        _row("t1", "game_total", "over", 141.5, "", day="2026-11-30", tip=tip),
        _row("t2", "game_ats", "home", -1.5, "", day="2026-11-30", tip="2026-12-02T01:00:00Z"),
    ]
    ps = teamscreen.picks("2026-11-30", today, {"t1": ("Hot", "Cold"), "t2": ("Hot", "Mid")}, flags)
    sides = {(p.screen.name, p.side) for p in ps}
    assert (SCREENS[0].name, "home") in sides  # back Hot -3.5
    assert (SCREENS[1].name, "home") in sides  # fade Cold: Cold is away, so the home side
    assert all(p.event_id == "t1" and p.night for p in ps)  # t2 tips tomorrow


def test_forward_record_grades_flags_read_before_each_day() -> None:
    games = _season() + [_game("f1", "2026-11-30", "Hot", "Late", 60, 70, 0.0, 140.0)]
    graded = teamscreen.forward(games, lambda d: {}, start="2026-11-30")
    best = [g for g in graded if g.screen == SCREENS[0]]
    assert [(g.team, g.outcome) for g in best] == [("Hot", "loss")]
    text = teamscreen.render_text(teamscreen.Report("2026-11-30", 1.5, {}, {}, [], graded))
    assert "GRADED ONLY, NOT BETS" in text and "0-1, -1.0u" in text


def test_evening_puts_a_late_tip_on_the_night_before() -> None:
    assert teamscreen.evening("2026-12-01T05:30:00Z") == ("2026-11-30", True)  # 12:30 AM ET
    assert teamscreen.evening("2026-11-30T17:00:00Z") == ("2026-11-30", False)  # noon ET


def test_chance_count_is_one_tail() -> None:
    assert round(teamscreen.expected_by_chance(365, 1.5)) == 24
    assert round(teamscreen.expected_by_chance(365, 2.0)) == 8


def test_two_over_teams_in_one_game_settle_the_over_once() -> None:
    games = []
    for i in range(6):
        day = f"2026-11-{10 + i:02d}"
        games.append(_game(f"a{i}", day, "Fast", f"X{i}", 90, 80, 0.0, 140.0))
        games.append(_game(f"b{i}", day, "Quick", f"Y{i}", 90, 80, 0.0, 140.0))
        games.append(_game(f"c{i}", day, "Slow", f"Z{i}", 60, 60, 0.0, 140.0))
    games.append(_game("both", "2026-11-30", "Fast", "Quick", 80, 75, 0.0, 140.0))
    over = [g for g in teamscreen.forward(games, lambda d: {}, start="2026-11-30") if g.screen == SCREENS[4]]
    assert [(g.event_id, g.outcome) for g in over] == [("both", "win")]
    reads = {m: teamscreen.read(games, m, {}, "2026-11-30") for m in teamscreen.MARKETS}
    flags = {SCREENS[4]: teamscreen.flagged(reads["game_total"], SCREENS[4])}
    tip = "2026-12-01T01:00:00Z"
    today = [_row("t", "game_total", "over", 150.5, "", day="2026-11-30", tip=tip)]
    assert len(teamscreen.picks("2026-11-30", today, {"t": ("Fast", "Quick")}, flags)) == 1


def test_top_ten_lists_each_screen_with_todays_teams_in_bold() -> None:
    games = _season()
    reads = {m: teamscreen.read(games, m, {}, "2026-11-30") for m in teamscreen.MARKETS}
    assert [t.team for t in teamscreen.top(reads["game_ats"], SCREENS[0])][:1] == ["Hot"]
    assert [t.team for t in teamscreen.top(reads["game_ats"], SCREENS[1])][:1] == ["Cold"]
    tip = "2026-12-01T01:00:00Z"
    today = [
        _row("t1", "game_ats", "home", -3.5, "", day="2026-11-30", tip=tip),
        _row("t2", "game_ats", "home", -1.5, "", day="2026-11-30", tip="2026-12-02T01:00:00Z"),
    ]
    on = teamscreen.playing("2026-11-30", today, {"t1": ("Hot", "Opp1"), "t2": ("Cold", "Mid")})
    assert on == {"Hot", "Opp1"}
    rep = teamscreen.Report("2026-11-30", 1.5, reads, {}, [], [], playing=on)
    html = teamscreen.render_html(rep)
    assert "<td><b>Hot</b></td>" in html and "<td>Cold</td>" in html
    text = teamscreen.render_text(rep)
    assert "► 1. Hot:" in text and "  1. Cold:" in text


def test_each_pick_carries_the_dk_price_and_the_no_vig_fair() -> None:
    games = _season()
    reads = {m: teamscreen.read(games, m, {}, "2026-11-30") for m in teamscreen.MARKETS}
    flags = {SCREENS[0]: teamscreen.flagged(reads["game_ats"], SCREENS[0], 1.5)}
    tip = "2026-12-01T01:00:00Z"
    today = [
        _row("t1", "game_ats", "home", -3.5, "", day="2026-11-30", tip=tip, american=-108, p=0.512, book="betmgm"),
        _row("t1", "game_ats", "home", -3.5, "", day="2026-11-30", tip=tip, american=-110, p=0.512, book="fanduel"),
        _row("t1", "game_ats", "home", -3.5, "", day="2026-11-30", tip=tip, american=-112, p=0.512, book="draftkings"),
        _row("t1", "game_ats", "home", -4.0, "", day="2026-11-30", tip=tip, american=-102, p=0.49, book="draftkings"),
        _row("t2", "game_ats", "home", -1.5, "", day="2026-11-30", tip=tip, american=-105, p=0.5, book="betmgm"),
        _row("t2", "game_ats", "home", -1.5, "", day="2026-11-30", tip=tip, american=-115, p=0.5, book="fanduel"),
        _row("t2", "game_ats", "home", -2.5, "", day="2026-11-30", tip=tip, american=+100, p=0.47, book="draftkings"),
    ]
    teams = {"t1": ("Hot", "Opp1"), "t2": ("Hot", "Opp2")}
    by_event = {p.event_id: p for p in teamscreen.picks("2026-11-30", today, teams, flags)}
    # DK at the card's line: just its price. DK only on another line: the line too. Fair is the card line's no-vig.
    assert teamscreen.dk_label(by_event["t1"].dk, by_event["t1"]) == "-112"
    assert teamscreen.dk_label(by_event["t2"].dk, by_event["t2"]) == "-2.5 +100"
    assert teamscreen.fair_label(by_event["t1"].p_fair) == "51.2%"
    assert teamscreen.dk_label(None, by_event["t1"]) == "-" and teamscreen.fair_label(None) == "-"
    rep = teamscreen.Report("2026-11-30", 1.5, reads, flags, list(by_event.values()), [])
    assert "DK -112; fair 51.2%" in teamscreen.render_text(rep)
    html = teamscreen.render_html(rep)
    assert "<th>DK</th><th>No-vig fair</th>" in html and "<td>-2.5 +100</td><td>50.0%</td>" in html


def test_season_reads_set_each_screen_and_the_pool_against_the_no_vig_baseline() -> None:
    games = _season() + [_game("f1", "2026-11-30", "Hot", "Cold", 80, 70, 0.0, 140.0)]
    reads = {b.name: b for b in teamscreen.season_reads(teamscreen.forward(games, lambda d: {}, start="2026-11-30"))}
    assert list(reads) == [s.name for s in SCREENS] + [teamscreen.ALL_SCREENS]
    best, worst, pooled = reads[SCREENS[0].name], reads[SCREENS[1].name], reads[teamscreen.ALL_SCREENS]
    # Back Hot and fade Cold are the same side of one game: two bets, one game in the pool.
    assert best.record == worst.record == "1-0"
    assert pooled.n == sum(b.n for n, b in reads.items() if n != teamscreen.ALL_SCREENS)
    assert len(pooled.games) < pooled.n
    # A -110 side at a 50% no-vig chance expects to lose the vig.
    assert abs(best.market_units - (0.5 * 100 / 110 - 0.5)) < 1e-9
    assert abs(best.excess - (100 / 110 - best.market_units)) < 1e-9


def test_process_bands_grade_and_render_good_vs_poor_process() -> None:
    # Build 5 prior days where HotGood, HotPoor, and HotMid all crush the spread (+10 each game)
    # against unranked opponents so all three exceed z >= 1.5 before 2026-12-28.
    games: list[GameResult] = []
    for i in range(1, 6):
        day = f"2026-12-2{i}"
        for idx, team in enumerate(("HotGood", "HotPoor", "HotMid")):
            games.append(_game(f"e_{team}_{i}", day, team, f"Opp{idx}_{i}", 82, 70, -2.0, 145.0))
        games.append(_game(f"e_ctrl_{i}", day, "CtrlA", "CtrlB", 68, 72, 0.0, 145.0))

    # Clean-start day 2026-12-28: fading HotGood wins (away +5.5 covers), fading HotPoor loses, HotMid skipped
    games.append(_game("final_HotGood", "2026-12-28", "HotGood", "Fader_Good", 75, 72, -5.5, 145.0))
    games.append(_game("final_HotPoor", "2026-12-28", "HotPoor", "Fader_Poor", 82, 70, -5.5, 145.0))
    games.append(_game("final_HotMid", "2026-12-28", "HotMid", "Fader_Mid", 75, 72, -5.5, 145.0))

    proc = {"HotGood": 0.95, "HotPoor": -1.40, "HotMid": 0.10}
    reads = teamscreen.process_band_reads(games, lambda _d: {}, lambda _d: proc, clean_start="2026-12-28")
    by_key = {b.key: (sr, cr) for b, sr, cr in reads}

    assert by_key["good"][1].n == 1
    assert abs(by_key["good"][1].units - 100 / 110) < 1e-9
    assert by_key["poor"][1].n == 1
    assert by_key["poor"][1].units == -1.0

    # Today's picks include HotGood and HotPoor fades (monitoring opponent ATS) and skip HotMid
    ats_reads = teamscreen.read(games, "game_ats", {}, "2026-12-28")
    ats_flags = teamscreen.flagged(ats_reads, SCREENS[0], teamscreen.Z_BAR)
    today_rows = [
        _row("t1", "game_ats", "away", 4.5, "", day="2026-12-28", tip="2026-12-29T00:00:00Z"),
        _row("t2", "game_ats", "away", 18.5, "", day="2026-12-28", tip="2026-12-29T01:00:00Z"),
        _row("t3", "game_ats", "away", 3.5, "", day="2026-12-28", tip="2026-12-29T02:00:00Z"),
    ]
    tv_teams = {"t1": ("HotGood", "Opp1"), "t2": ("HotPoor", "Opp2"), "t3": ("HotMid", "Opp3")}
    today_picks = teamscreen.process_band_picks("2026-12-28", today_rows, tv_teams, ats_flags, proc)
    assert [pp.pick.away for pp in today_picks["good"]] == ["Opp1"]
    assert [pp.pick.away for pp in today_picks["poor"]] == ["Opp2"]

    txt = teamscreen.render_process_bands_text(reads, today_picks)
    html = teamscreen.render_process_bands_html(reads, today_picks)
    assert "Hot ATS x Defensive Process SD Monitored Bands" in txt
    assert "Fade hot ATS (z >= 1.5) + good process" in txt
    assert "Fade hot ATS (z >= 1.5) + poor process" in txt
    assert "Opp1 +4.5" in txt and "Opp2 +18.5" in txt
    assert "Hot ATS &times; Defensive Process SD Monitored Bands" in html
    assert "Opp1 +4.5" in html and "Opp2 +18.5" in html

