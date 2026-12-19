from __future__ import annotations

from datetime import date as Date

import pytest

from cbb_engine import audit, bands, history
from cbb_engine.data import espn
from engine_runtime import ledger, quotes

DAY = "2025-01-10"


def _row(eid: str, market: str, side: str, line: float | None, *, american: float = -110, p: float = 0.5,
         outcome: str = "win", day: str = DAY, book: str = "dk") -> ledger.Row:
    r = ledger.Row(slate_date=day, event_id=eid, tip_utc=f"{day}T23:00:00Z", market=market, side=side, line=line,
                   book=book, pass_id="p", pass_kind="board", bet_of_record=True, status="live", american=american, p_fair=p)
    r.outcome = outcome
    r.pnl = audit.pnl(r, outcome)
    return r


def _game(home: str, away: str, *, home_rank: int | None = None, away_rank: int | None = None,
          neutral: bool = False, conference: bool = False) -> espn.Game:
    return espn.Game("1", f"{DAY}T23:00Z", away, home, "STATUS_FINAL", neutral, conference, (30, 30), (35, 35),
                     away_rank=away_rank, home_rank=home_rank)


def test_scoreboard_reads_ap_rank_and_unranked_99_is_none() -> None:
    comp = {"competitors": [
        {"homeAway": "home", "team": {"displayName": "Kentucky Wildcats"}, "curatedRank": {"current": 17}},
        {"homeAway": "away", "team": {"displayName": "Toledo Rockets"}, "curatedRank": {"current": 99}},
    ]}
    (g,) = espn.parse_scoreboard({"events": [{"id": "9", "competitions": [comp]}]})
    assert (g.home_rank, g.away_rank) == (17, None)


def test_match_game_returns_the_game_and_match_final_its_score() -> None:
    games = [_game("Michigan St Spartans", "Iowa Hawkeyes"), _game("Duke Blue Devils", "UNC Tar Heels")]
    assert history.match_game("Michigan State Spartans", "Iowa Hawkeyes", games) is games[0]
    assert history.match_final("Michigan State Spartans", "Iowa Hawkeyes", games) == (60, 70)


def test_main_rows_keep_one_row_per_side_at_the_most_quoted_line_and_median_price() -> None:
    rows = [_row("e", "game_ats", "home", -3.0, american=a, book=b) for a, b in ((-105, "a"), (-110, "b"), (-115, "c"))]
    rows.append(_row("e", "game_ats", "home", -2.5, american=-130, book="d"))
    rows.append(_row("e", "game_ats", "home", -3.0, american=-110, book="x", outcome=""))  # ungraded
    (r,) = bands.main_rows(rows)
    assert (r.line, r.american) == (-3.0, -110)


def test_market_expected_is_the_vig_and_a_push_expects_nothing() -> None:
    assert bands.market_expected(_row("e", "game_ats", "home", -3.0)) == pytest.approx(0.5 * 100 / 110 - 0.5)
    assert bands.market_expected(_row("e", "game_ats", "home", -3.0, outcome="push")) == 0.0


def test_rest_days_counts_back_to_the_previous_board_with_the_team() -> None:
    boards = {Date(2025, 1, 9): [_game("A Team", "B Team")], Date(2025, 1, 7): [_game("C Team", "D Team")]}
    assert bands.rest_days("A Team", Date(2025, 1, 10), boards) == 1
    assert bands.rest_days("D Team", Date(2025, 1, 10), boards) == 3
    assert bands.rest_days("E Team", Date(2025, 1, 10), boards) is None


def test_last_results_read_the_latest_game_before_the_day() -> None:
    logs = [
        bands.LogGame(Date(2025, 1, 1), "A", 80, 90, 70),
        bands.LogGame(Date(2025, 1, 5), "A", 70, 60, 70),  # latest before the day: a loss
        bands.LogGame(Date(2025, 1, 1), "B", 60, 60, 50),
        bands.LogGame(Date(2025, 1, 10), "B", 60, 40, 120),  # same day: not yet known
    ]
    assert bands.last_results(logs, Date(2025, 1, 10)) == {"A": True, "B": False}


def test_openers_take_the_earliest_pass_and_movement_reads_toward_the_side() -> None:
    def q(pid: str, at: str, market: str, side: str, line: float) -> quotes.Quote:
        return quotes.Quote(at, DAY, "e", f"{DAY}T23:00:00Z", market, side, "", line, "dk", -110, -110, pid, "board")
    shards = [q("late", "2025-01-10T20:00:00Z", "game_ats", "home", -3.0), q("early", "2025-01-10T12:00:00Z", "game_ats", "home", -1.5),
              q("early", "2025-01-10T12:00:00Z", "game_total", "over", 148.0)]
    op = bands.openers(shards)["e"]
    assert op == {("game_ats", "home"): -1.5, ("game_total", "over"): 148.0}
    ctx = {"e": bands.GameCtx(opener=op)}
    reads = {b.name: b for b in bands.read_bands([_row("e", "game_ats", "home", -3.0), _row("e", "game_total", "over", 149.0)], ctx)}
    assert reads["line moved >= 1 toward the side ATS"].n == 1
    assert reads["line moved >= 1 toward the side total"].n == 1


def test_read_bands_rest_spots_and_per_game_sums() -> None:
    rested = bands.Team(rest=3)
    tired = bands.Team(rest=1)
    ctx = {"e": bands.GameCtx(home=rested, away=tired), "f": bands.GameCtx(home=tired, away=rested)}
    rows = [_row("e", "game_ats", "home", -2.0), _row("e", "game_ats", "away", 2.0, outcome="loss"),
            _row("f", "game_ats", "away", -4.0, outcome="loss"), _row("g", "game_ats", "home", -1.0)]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    rv = reads["rested (2+ days) vs a back-to-back ATS"]
    assert (rv.n, rv.record, len(rv.games)) == (2, "1-1", 2)
    assert reads["team on a back-to-back ATS"].record == "0-1"
    assert reads["home favourite ATS"].n == 1  # event g has no context and is left out


def test_context_reads_rank_venue_power_torvik_rank_tempo_and_last_result() -> None:
    board = [_game("Kentucky Wildcats", "Toledo Rockets", home_rank=17, neutral=True, conference=False)]
    logs = [bands.LogGame(Date(2025, 1, 1), "Kentucky", 70, 90, 60), bands.LogGame(Date(2025, 1, 1), "Toledo", 70, 60, 90)]
    ctx = bands.context({"e": ("Kentucky Wildcats", "Toledo Rockets")}, Date(2025, 1, 10), {Date(2025, 1, 10): board},
                        logs, {"Kentucky": "SEC", "Toledo": "MAC"}, tempo={"Toledo": "slow"},
                        ranks={"Kentucky": 5, "Toledo": 250})["e"]
    assert ctx.neutral and not ctx.conference
    assert (ctx.home.ap, ctx.home.power, ctx.home.net_rank, ctx.home.off_loss) == (17, True, 5, False)
    assert (ctx.away.ap, ctx.away.power, ctx.away.net_rank, ctx.away.off_loss) == (None, False, 250, True)
    assert (ctx.home.slow, ctx.away.slow) == (None, True)


def test_a_logged_margin_never_stands_in_for_torvik_rank() -> None:
    board = [_game("Kentucky Wildcats", "Toledo Rockets")]
    logs = [bands.LogGame(Date(2025, 1, 1), "Kentucky", 70, 90, 60)]
    ctx = bands.context({"e": ("Kentucky Wildcats", "Toledo Rockets")}, Date(2025, 1, 10), {Date(2025, 1, 10): board},
                        logs, {"Kentucky": "SEC", "Toledo": "MAC"})["e"]
    assert ctx.home.net_rank is None and ctx.away.net_rank is None
    assert bands.torvik_ranks([{"team": "A", "rank": "3"}, {"team": "B", "rank": ""}]) == {"A": 3}


def test_bounce_back_and_weak_game_bands() -> None:
    weak_loser = bands.Team(net_rank=250, off_loss=True)
    weak_winner = bands.Team(net_rank=300, off_loss=False)
    good_loser = bands.Team(net_rank=50, off_loss=True)
    ctx = {"e": bands.GameCtx(home=weak_loser, away=weak_winner), "f": bands.GameCtx(home=good_loser, away=weak_loser)}
    rows = [_row("e", "game_ats", "home", -3.0), _row("e", "game_ats", "away", 3.0, outcome="loss"),
            _row("f", "game_ats", "home", -8.0), _row("f", "game_ats", "away", 8.0, outcome="loss")]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["weak game (both Torvik rank > 200) favourite ATS"].record == "1-0"
    assert reads["weak game (both Torvik rank > 200) underdog ATS"].record == "0-1"
    assert reads["bounce back: side off a loss ATS"].record == "1-0"  # e home only; f has both off a loss
    assert reads["bounce back: both off a loss, favourite ATS"].record == "1-0"
    assert reads["bounce back: both off a loss, underdog ATS"].record == "0-1"


def _on(day: str, tip: str, **kw: object) -> ledger.Row:
    r = _row("e", "game_total", "over", 140.5, day=day, **kw)  # type: ignore[arg-type]
    r.tip_utc = tip
    return r


def test_a_game_on_three_slates_counts_once_from_its_own_tip_day() -> None:
    tip = "2026-11-03T00:30:00Z"  # Monday 7:30 pm ET, so Monday Nov 2 is its slate
    rows = [_on(d, tip) for d in ("2026-11-01", "2026-11-02", "2026-11-03")]
    (r,) = bands.main_rows(rows)
    assert r.slate_date == "2026-11-02"


def test_without_its_tip_day_slate_the_latest_earlier_slate_wins() -> None:
    tip = "2026-11-03T00:30:00Z"
    assert [r.slate_date for r in bands.one_slate_per_game([_on(d, tip) for d in ("2026-11-01", "2026-11-03")])] == [
        "2026-11-01"
    ]
    assert [r.slate_date for r in bands.one_slate_per_game([_on("2026-11-04", tip)])] == ["2026-11-04"]


def _shot_game(day: Date, team: str, two: tuple[float, float], three: tuple[float, float]) -> bands.LogGame:
    return bands.LogGame(day, team, 70, 70, 70, two, three, (10.0, 20.0), (5.0, 15.0))


def test_shooting_gaps_need_ten_prior_games_and_pool_over_shots() -> None:
    logs = [_shot_game(Date(2025, 1, d), "A", (12.0, 20.0), (4.0, 20.0)) for d in range(1, 10)]
    assert bands.shooting(logs, Date(2025, 1, 20)) == {}  # nine games
    logs.append(_shot_game(Date(2025, 1, 10), "A", (12.0, 20.0), (4.0, 20.0)))
    assert bands.shooting(logs, Date(2025, 1, 10)) == {}  # the tenth is on the day itself
    two, three = bands.shooting(logs, Date(2025, 1, 11))["A"]
    assert two == pytest.approx(0.6 - 0.5) and three == pytest.approx(0.2 - 1 / 3)


def test_exploratory_inside_shooting_band_takes_only_the_underdog() -> None:
    inside = bands.Team(two=0.05, three=-0.03)
    outside = bands.Team(two=-0.02, three=0.04)
    ctx = {"e": bands.GameCtx(home=outside, away=inside), "f": bands.GameCtx(home=inside, away=outside),
           "g": bands.GameCtx(home=outside, away=bands.Team(two=0.05))}
    rows = [_row("e", "game_ats", "home", -4.0, outcome="loss"), _row("e", "game_ats", "away", 4.0),
            _row("f", "game_ats", "home", -4.0), _row("f", "game_ats", "away", 4.0, outcome="loss"),
            _row("g", "game_ats", "away", 4.0)]
    band = {b.name: b for b in bands.read_bands(rows, ctx)}["exploratory: underdog better 2P%, worse 3P% (10+ games) ATS"]
    assert (band.n, band.record) == (1, "1-0")  # e's away dog; f's inside team is the favourite; g has no 3P gap


def test_three_luck_scores_made_and_allowed_threes_against_the_league_rate() -> None:
    def g(d: int, team: str, own: tuple[float, float], opp: tuple[float, float]) -> bands.LogGame:
        return bands.LogGame(Date(2025, 1, d), team, 70, 70, 70, (10.0, 20.0), own, (10.0, 20.0), opp)

    logs = [g(d, "A", (8.0, 20.0), (4.0, 20.0)) for d in range(1, 6)] + [g(d, "B", (4.0, 20.0), (8.0, 20.0)) for d in range(1, 6)]
    assert bands.three_luck(logs, Date(2025, 1, 5)) == {}  # four games before the day
    luck = bands.three_luck(logs, Date(2025, 1, 6))  # league 3P% pools both teams' threes: 60 of 200
    assert luck["A"] == pytest.approx(3 * ((8 - 6) - (4 - 6))) and luck["B"] == pytest.approx(-12.0)


def test_mid_tier_bands_take_games_with_both_ranks_101_to_200() -> None:
    ctx = {"a": bands.GameCtx(home=bands.Team(net_rank=101), away=bands.Team(net_rank=200)),  # in
           "b": bands.GameCtx(home=bands.Team(net_rank=100), away=bands.Team(net_rank=150)),  # top-100 side: out
           "c": bands.GameCtx(home=bands.Team(net_rank=150), away=bands.Team(net_rank=201)),  # 200+ side: out
           "d": bands.GameCtx(home=bands.Team(net_rank=150), away=bands.Team())}  # no rank: out
    rows = []
    for eid in ctx:
        rows += [_row(eid, "game_ats", "home", -4.0), _row(eid, "game_ats", "away", 4.0, outcome="loss")]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["mid tier (both Torvik rank 101-200) favourite ATS"].record == "1-0"
    assert reads["mid tier (both Torvik rank 101-200) underdog ATS"].record == "0-1"
    assert reads["mid tier (both Torvik rank 101-200) underdog ATS"].mirror_of.startswith("mirror of")
    start = bands.CLEAN_STARTS["mid tier (both Torvik rank 101-200) favourite ATS"]
    assert reads[bands.clean_start_name("mid tier (both Torvik rank 101-200) favourite ATS", start)].n == 0


def test_context_reads_expected_possessions_from_both_adjusted_tempos() -> None:
    board = [_game("Kentucky Wildcats", "Toledo Rockets")]
    adjt = {"Kentucky": 60.0, "Toledo": 70.0, "Duke": 80.0}  # table mean 70
    ctx = bands.context({"e": ("Kentucky Wildcats", "Toledo Rockets"), "f": ("Kentucky Wildcats", "Nowhere Owls")},
                        Date(2025, 1, 10), {Date(2025, 1, 10): board}, [], {}, adjt=adjt)
    assert (ctx["e"].home.adjt, ctx["e"].away.adjt) == (60.0, 70.0)
    assert ctx["e"].poss == 60.0
    assert ctx["f"].poss is None  # one side has no tempo
    assert bands.adj_tempo([{"team": "A", "adjt": "66.5"}, {"team": "B", "adjt": ""}]) == {"A": 66.5}


def test_slow_game_away_favourite_bands_take_games_under_the_possession_cut() -> None:
    ctx = {"a": bands.GameCtx(poss=68.3), "b": bands.GameCtx(poss=68.4), "c": bands.GameCtx()}
    rows = []
    for eid in ctx:
        rows += [_row(eid, "game_ats", "away", -6.0, outcome="loss"), _row(eid, "game_ats", "home", 6.0)]
    rows += [_row("d", "game_ats", "home", -6.0), _row("d", "game_ats", "away", 6.0, outcome="loss")]
    ctx["d"] = bands.GameCtx(poss=60.0)  # slow, but the favourite is at home
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["slow game (< 68.4 expected possessions) away favourite ATS"].record == "0-1"
    assert reads["slow game (< 68.4 expected possessions) home underdog ATS"].record == "1-0"
    assert reads["slow game (< 68.4 expected possessions) home underdog ATS"].mirror_of.startswith("mirror of")
    start = bands.CLEAN_STARTS["slow game (< 68.4 expected possessions) away favourite ATS"]
    assert reads[bands.clean_start_name("slow game (< 68.4 expected possessions) away favourite ATS", start)].n == 0


def test_home_favourite_of_seven_bands_take_lines_7_to_7_5() -> None:
    ctx = {e: bands.GameCtx() for e in "abcde"}
    rows = []
    for eid, line in (("a", -7.0), ("b", -7.5), ("c", -6.5), ("d", -8.0)):
        rows += [_row(eid, "game_ats", "home", line, outcome="loss"), _row(eid, "game_ats", "away", -line)]
    rows += [_row("e", "game_ats", "away", -7.5), _row("e", "game_ats", "home", 7.5, outcome="loss")]  # away favourite
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["home favourite of 7-7.5 ATS"].record == "0-2"
    assert reads["away underdog of 7-7.5 ATS"].record == "2-0"
    assert reads["away underdog of 7-7.5 ATS"].mirror_of.startswith("mirror of")
    start = bands.CLEAN_STARTS["home favourite of 7-7.5 ATS"]
    assert reads[bands.clean_start_name("home favourite of 7-7.5 ATS", start)].n == 0


def test_colder_three_luck_band_takes_the_side_four_points_colder() -> None:
    ctx = {"e": bands.GameCtx(home=bands.Team(luck3=3.0), away=bands.Team(luck3=-1.5)),
           "f": bands.GameCtx(home=bands.Team(luck3=1.0), away=bands.Team(luck3=-2.9)),
           "g": bands.GameCtx(home=bands.Team(luck3=-5.0), away=bands.Team())}
    rows = [_row("e", "game_ats", "home", -4.0, outcome="loss"), _row("e", "game_ats", "away", 4.0),
            _row("f", "game_ats", "home", -4.0), _row("f", "game_ats", "away", 4.0, outcome="loss"),
            _row("g", "game_ats", "home", -4.0)]
    band = {b.name: b for b in bands.read_bands(rows, ctx)}["colder 3-pt luck side (gap 4+ pts/game) ATS"]
    assert (band.n, band.record) == (1, "1-0")  # e's away side; f's gap is 3.9; g's away has no luck yet


def test_context_carries_shooting_gaps() -> None:
    board = [_game("Kentucky Wildcats", "Toledo Rockets")]
    logs = [_shot_game(Date(2025, 1, d), "Kentucky", (12.0, 20.0), (4.0, 20.0)) for d in range(1, 11)]
    ctx = bands.context({"e": ("Kentucky Wildcats", "Toledo Rockets")}, Date(2025, 1, 12), {Date(2025, 1, 12): board},
                        logs, {"Kentucky": "SEC", "Toledo": "MAC"})["e"]
    assert ctx.home.two == pytest.approx(0.1) and ctx.away.two is None
    assert ctx.home.luck3 == pytest.approx(3 * (0 - (5 - 3))) and ctx.away.luck3 is None  # league 3P% is 4 of 20


def test_books_disagreeing_on_the_favourite_give_the_game_one_underdog() -> None:
    # DraftKings had Albany -1.5 and BetMGM Dartmouth -1.5, so each side's best line was +1.5.
    weak = bands.Team(net_rank=300)
    ctx = {"e": bands.GameCtx(home=weak, away=weak), "f": bands.GameCtx(home=weak, away=weak)}
    rows = [_row("e", "game_ats", "home", 1.5, american=-120, p=0.55, outcome="loss"),
            _row("e", "game_ats", "away", 1.5, american=-125, p=0.47),
            _row("f", "game_ats", "home", 0.0, p=0.5), _row("f", "game_ats", "away", 0.0, p=0.5, outcome="loss")]
    assert bands.ats_favourites(rows) == {"e": "home"}
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["weak game (both Torvik rank > 200) favourite ATS"].record == "0-1"
    assert reads["weak game (both Torvik rank > 200) underdog ATS"].record == "2-1"  # e away; f is a dead tie


def test_neutral_court_big_underdog_bands() -> None:
    mid, power = bands.Team(power=False), bands.Team(power=True)
    ctx = {
        "a": bands.GameCtx(home=mid, away=mid, neutral=True),  # mid-majors, 16: both bands
        "b": bands.GameCtx(home=power, away=mid, neutral=True),  # 16 with a power team: 15+ only
        "c": bands.GameCtx(home=mid, away=mid, neutral=True),  # mid-majors, 10: 9+ only
        "d": bands.GameCtx(home=mid, away=mid),  # home court: neither
        "e": bands.GameCtx(home=mid, away=bands.Team(), neutral=True),  # unknown conference: 15+ only
    }
    rows = []
    for eid, line in (("a", 16.0), ("b", 16.0), ("c", 10.0), ("d", 16.0), ("e", 16.0)):
        rows += [_row(eid, "game_ats", "home", -line, outcome="loss"), _row(eid, "game_ats", "away", line)]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["neutral court: underdog of 15+ ATS"].record == "3-0"
    assert reads["neutral court, both mid-major: underdog of 9+ ATS"].record == "2-0"


def test_power_favourite_of_a_mid_major_under_band() -> None:
    mid, power = bands.Team(power=False), bands.Team(power=True)
    ctx = {
        "a": bands.GameCtx(home=power, away=mid),  # Power home lays 12: in
        "b": bands.GameCtx(home=mid, away=power),  # Power away lays 10: in
        "c": bands.GameCtx(home=mid, away=power),  # mid-major home lays 12: out
        "d": bands.GameCtx(home=power, away=mid),  # Power lays 31: out
        "e": bands.GameCtx(home=power, away=power),  # Power vs Power: out
        "f": bands.GameCtx(home=power, away=bands.Team()),  # unknown conference: out
        "g": bands.GameCtx(home=power, away=mid),  # Power lays 29.5 on ungraded research spread rows: in
    }
    rows = []
    for eid, home_line in (("a", -12.0), ("b", 10.0), ("c", -12.0), ("d", -31.0), ("e", -12.0), ("f", -12.0), ("g", -29.5)):
        rows += [_row(eid, "game_ats", "home", home_line), _row(eid, "game_ats", "away", -home_line),
                 _row(eid, "game_total", "under", 145.5), _row(eid, "game_total", "over", 145.5, outcome="loss")]
    for r in rows:
        if r.event_id == "g" and r.market == "game_ats":
            r.outcome, r.pnl, r.status = "", None, "research"
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["Power vs mid-major, Power fav 10-29.5: Under"].record == "3-0"


def test_a_band_picked_from_this_season_also_reads_from_its_clean_start() -> None:
    name = "weak game (both Torvik rank > 200) underdog ATS"
    start = bands.CLEAN_STARTS[name]
    weak = bands.Team(net_rank=250)
    ctx = {"old": bands.GameCtx(home=weak, away=weak), "new": bands.GameCtx(home=weak, away=weak)}
    rows = []
    for eid, day, dog in (("old", "2026-11-29", "win"), ("new", start, "loss")):
        rows += [_row(eid, "game_ats", "home", -3.0, day=day, outcome="loss" if dog == "win" else "win"),
                 _row(eid, "game_ats", "away", 3.0, day=day, outcome=dog)]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads[name].record == "1-1"
    assert reads[bands.clean_start_name(name, start)].record == "0-1"
    assert reads["Power vs mid-major, Power fav 10-29.5: Under, from 2026-11-21 (clean start)"].n == 0
    assert "weak game (both Torvik rank > 200) favourite ATS, from" not in " ".join(reads)


def test_away_underdog_is_read_as_the_mirror_of_home_favourite_and_chance_calls_are_printed() -> None:
    ctx = {e: bands.GameCtx(home=bands.Team(), away=bands.Team()) for e in "abc"}
    rows = []
    for e in "abc":
        rows += [_row(e, "game_ats", "home", -3.0), _row(e, "game_ats", "away", 3.0, outcome="loss")]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["home favourite ATS"].mirror_of == ""
    assert reads["away underdog ATS"].verdict == "mirror of home favourite ATS"
    assert reads["home underdog ATS"].mirror_of == ""  # empty: nothing to mirror
    text = bands.render(list(reads.values()))
    assert "0 independent band(s) at 150+ games: chance alone would call up to ~0.0 of them; 0 called" in text


def test_expected_false_calls_counts_each_independent_band_once() -> None:
    from engine_common.bands import FALSE_CALL, BandRead, expected_false_calls

    def band(name: str, mirror: str = "") -> BandRead:
        b = BandRead(name, mirror_of=mirror)
        b.games = [0.0] * 150
        return b

    tested, chance, called = expected_false_calls([band("a"), band("b", mirror="mirror of a"), BandRead("c")])
    assert (tested, called) == (1, 0) and chance == pytest.approx(FALSE_CALL) and 0.045 < FALSE_CALL < 0.046


def test_the_larger_of_two_mirror_bands_stands_for_both() -> None:
    ctx = {e: bands.GameCtx(home=bands.Team(), away=bands.Team()) for e in "abcdefghijk"}
    rows = [_row(e, "game_ats", "home", -3.0) for e in "abcdefghij"]
    rows += [_row(e, "game_ats", "away", 3.0, outcome="loss") for e in "abcdefghijk"]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["away underdog ATS"].n == 11 and reads["away underdog ATS"].mirror_of == ""
    assert reads["home favourite ATS"].verdict == "mirror of away underdog ATS"


def test_over_and_under_at_different_totals_are_not_mirrors() -> None:
    ctx = {e: bands.GameCtx(home=bands.Team(), away=bands.Team()) for e in "ab"}
    rows = [r for e in "ab" for r in (_row(e, "game_total", "over", 140.5), _row(e, "game_total", "under", 141.5))]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert not any(b.mirror_of for b in reads.values() if "Over" in b.name)


def test_a_band_with_the_same_bets_as_an_earlier_one_is_no_separate_test() -> None:
    ctx = {e: bands.GameCtx(home=bands.Team(), away=bands.Team()) for e in "ab"}
    rows = [r for e in "ab" for r in (_row(e, "game_total", "over", 140.5), _row(e, "game_total", "under", 140.5))]
    reads = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert reads["non-conference Under"].mirror_of == ""
    assert reads["every Under"].verdict == "same bets as non-conference Under"


def test_shadows_point_at_a_kept_band_and_kept_bands_never_shadow_each_other() -> None:
    from cbb_engine.bands import _mark_shadows, _shadow
    from engine_common.bands import BandRead

    def sides(side: str, games: str) -> dict[tuple[str, str, str], tuple[str, float | None]]:
        return {("d", e, "game_total"): (side, 140.5) for e in games}

    a = (BandRead("small under"), sides("under", "abcdefghijklmnopqrs"))
    b = (BandRead("over"), sides("over", "abcdefghijklmnopqrst"))
    c = (BandRead("big under"), sides("under", "abcdefghijklmnopqrstu"))
    _mark_shadows([a, b, c])
    assert c[0].mirror_of == ""
    assert b[0].mirror_of == "mirror of big under"
    assert a[0].mirror_of == "same bets as big under"
    kept = [x for x in (a, b, c) if not x[0].mirror_of]
    assert not any(_shadow(x[1], y[1]) for x in kept for y in kept if x is not y)


def test_three_heat_ranks_own_threes_and_attempt_rate() -> None:
    def g(d: int, team: str, two_a: float, three: tuple[float, float]) -> bands.LogGame:
        return bands.LogGame(Date(2025, 1, d), team, 70, 70, 70, (10.0, two_a), three, (10.0, 20.0), (6.0, 20.0))

    spec = {"A": (40.0, (8.0, 10.0)), "B": (30.0, (6.0, 20.0)), "C": (15.0, (9.0, 30.0)),
            "D": (30.0, (4.0, 20.0)), "E": (20.0, (6.0, 30.0))}
    logs = [g(d, t, a2, three) for t, (a2, three) in spec.items() for d in range(1, 6)]
    assert bands.three_heat(logs, Date(2025, 1, 5)) == {}  # four games before the day
    heat = bands.three_heat(logs, Date(2025, 1, 6))  # league 3P%: 33 of 110; A makes 8 of 10 on a 20% 3PA rate
    assert heat["A"] == (True, "low")
    assert [heat[t][0] for t in "BCDE"] == [False] * 4 and heat["C"][1] == "high"


def test_hot_three_volume_bands() -> None:
    hot_low, hot_high, cold = bands.Team(hot3=True, vol3="low"), bands.Team(hot3=True, vol3="high"), bands.Team(hot3=False, vol3="low")
    ctx = {"e": bands.GameCtx(home=hot_low, away=cold), "f": bands.GameCtx(home=hot_high, away=cold),
           "g": bands.GameCtx(home=hot_low, away=hot_low)}
    rows = [_row("e", "game_ats", "home", -4.0, outcome="loss"), _row("e", "game_ats", "away", 4.0),
            _row("f", "game_ats", "home", -4.0), _row("f", "game_ats", "away", 4.0, outcome="loss"),
            _row("f", "game_total", "over", 150.0), _row("e", "game_total", "over", 150.0, outcome="loss"),
            _row("g", "game_ats", "home", -4.0), _row("g", "game_ats", "away", 4.0, outcome="loss")]
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert (read["fade a hot 3-pt team on a low 3PA rate ATS"].n, read["fade a hot 3-pt team on a low 3PA rate ATS"].record) == (1, "1-0")  # g: both hot
    assert (read["hot 3-pt team on a high 3PA rate ATS"].n, read["hot 3-pt team on a high 3PA rate ATS"].record) == (1, "1-0")
    assert (read["hot 3-pt team on a high 3PA rate: Over"].n, read["hot 3-pt team on a high 3PA rate: Over"].record) == (1, "1-0")


def test_def_combo_ranks_teams_with_sos_adjustment_and_sd_from_median() -> None:
    def g(d: int, team: str, opp: str, drb: float, opp_orb: float, opp_2a: float, opp_3a: float,
          orb: float = 10.0, opp_drb: float = 20.0, own_2a: float = 30.0, own_3a: float = 20.0) -> bands.LogGame:
        return bands.LogGame(
            Date(2025, 1, d), team, 70, 70, 70,
            (10.0, own_2a), (6.0, own_3a), (10.0, opp_2a), (6.0, opp_3a),
            drb=drb, opp_orb=opp_orb, opp=opp, orb=orb, opp_drb=opp_drb,
        )

    # ToughOpp crashes the glass (50% ORB) & fires threes (60% 3PA); WeakOpp does neither (10% ORB, 20% 3PA).
    # Team A and Team B post identical raw DRB% (75%) and raw opp 3PA% (35%), but A played ToughOpp while B played WeakOpp.
    logs = []
    for d in range(1, 6):
        logs.append(g(d, "ToughOpp", "Mid", 20, 10, 30, 20, orb=15, opp_drb=15, own_2a=20, own_3a=30))
        logs.append(g(d, "WeakOpp", "Mid", 20, 10, 30, 20, orb=3, opp_drb=27, own_2a=40, own_3a=10))
        logs.append(g(d, "Mid", "Mid", 22, 8, 30, 20, orb=9, opp_drb=21, own_2a=30, own_3a=20))
        logs.append(g(d, "TeamA", "ToughOpp", 24, 8, 26, 14))
        logs.append(g(d, "TeamB", "WeakOpp", 24, 8, 26, 14))

    assert bands.def_combo(logs, Date(2025, 1, 5)) == []  # only 4 games before Jan 5
    ranked = bands.def_combo(logs, Date(2025, 1, 6))
    by_team = {r.team: r for r in ranked}
    assert len(ranked) == 5
    assert by_team["TeamA"].drb_rate > by_team["TeamB"].drb_rate
    assert by_team["TeamA"].opp_3pa_rate < by_team["TeamB"].opp_3pa_rate
    assert by_team["TeamA"].score > by_team["TeamB"].score
    assert ranked[0].team == "TeamA"
    assert ranked[-1].team == "TeamB"
    assert by_team["TeamA"].score_sd > 0 and by_team["TeamB"].score_sd < 0


def test_def_combo_watch_band_grades_ats_sides_above_threshold() -> None:
    # Balanced team (both >= 0.5 SD & comb >= 2.0) is watched; one-dimensional team is not.
    balanced = bands.DefCombo("Bal", 8, 0.77, 0.34, 1.4, 1.0, 2.4, 1.7)
    one_dim = bands.DefCombo("OneDim", 8, 0.70, 0.29, 0.4, 2.2, 2.6, 1.8)
    assert balanced.watched is True and one_dim.watched is False

    ctx = {
        "e": bands.GameCtx(home=bands.Team(def_combo=2.4, def_combo_watch=True), away=bands.Team(def_combo=0.1, def_combo_watch=False)),
        "f": bands.GameCtx(home=bands.Team(def_combo=2.6, def_combo_watch=False), away=bands.Team(def_combo=-0.5, def_combo_watch=False)),
    }
    rows = [
        _row("e", "game_ats", "home", -3.5, outcome="win"),
        _row("e", "game_ats", "away", 3.5, outcome="loss"),
        _row("f", "game_ats", "home", -3.5, outcome="loss"),
        _row("f", "game_ats", "away", 3.5, outcome="win"),
    ]
    band_name = "strong DRB% + 3P-rate D combo (both >= 0.5 SD, comb >= 2.0) ATS"
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    b = read[band_name]
    assert (b.n, b.record) == (1, "1-0")
    assert band_name in bands.CLEAN_STARTS


def test_fade_poor_drb_favourite_band() -> None:
    ctx = {
        "e": bands.GameCtx(home=bands.Team(drb_sd=-0.8), away=bands.Team(drb_sd=0.2)),  # home fav with poor DRB -> fade (away dog)
        "f": bands.GameCtx(home=bands.Team(drb_sd=0.4), away=bands.Team(drb_sd=-0.5)),  # away fav at -0.5 SD -> fade (home dog)
        "g": bands.GameCtx(home=bands.Team(drb_sd=-0.4), away=bands.Team(drb_sd=-1.2)),  # home fav above -0.5 -> out
        "h": bands.GameCtx(home=bands.Team(drb_sd=-1.0), away=bands.Team(drb_sd=-1.0)),  # pick'em 0.0 -> out
    }
    rows = [
        _row("e", "game_ats", "home", -5.5, outcome="loss"), _row("e", "game_ats", "away", 5.5, outcome="win"),
        _row("f", "game_ats", "home", 3.5, outcome="loss"), _row("f", "game_ats", "away", -3.5, outcome="win"),
        _row("g", "game_ats", "home", -4.0, outcome="loss"), _row("g", "game_ats", "away", 4.0, outcome="win"),
        _row("h", "game_ats", "home", 0.0, outcome="win"), _row("h", "game_ats", "away", 0.0, outcome="loss"),
    ]
    band_name = "fade poor SOS-DRB% favourite (<= -0.5 SD) ATS"
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    b = read[band_name]
    assert (b.n, b.record) == (2, "1-1")
    assert bands.CLEAN_STARTS[band_name] == "2026-12-10"


def test_parse_killshots_counts_10_0_runs_and_ignores_glitches() -> None:
    assert espn.parse_killshots([]) is None
    assert espn.parse_killshots([{"sequenceNumber": "1", "homeScore": 0, "awayScore": 0}]) is None
    plays = [
        {"sequenceNumber": "1", "homeScore": 3, "awayScore": 0},
        {"sequenceNumber": "2", "homeScore": 6, "awayScore": 0},
        {"sequenceNumber": "3", "homeScore": 9, "awayScore": 0},   # 9-0 not a Kill Shot
        {"sequenceNumber": "4", "homeScore": 7, "awayScore": 0},   # backward score glitch ignored
        {"sequenceNumber": "5", "homeScore": 12, "awayScore": 0},  # 12-0 -> home KS #1
        {"sequenceNumber": "6", "homeScore": 20, "awayScore": 0},  # same run -> still 1
        {"sequenceNumber": "7", "homeScore": 20, "awayScore": 4},  # away breaks run
        {"sequenceNumber": "8", "homeScore": 20, "awayScore": 10}, # 10-0 -> away KS #1
        {"sequenceNumber": "9", "homeScore": 20, "awayScore": 14}, # same run -> still 1
        {"sequenceNumber": "10", "homeScore": 22, "awayScore": 14},
        {"sequenceNumber": "11", "homeScore": 32, "awayScore": 14}, # 12-0 -> home KS #2
        {"sequenceNumber": "0", "homeScore": 42, "awayScore": 14},  # wrapped seq stays in array order (same run)
    ]
    assert espn.parse_killshots(plays) == (2, 1)


def test_sync_and_read_killshots_caches_incrementally(tmp_path) -> None:
    class _StubClient:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def summary_raw(self, espn_id: str) -> dict[str, object] | None:
            self.calls.append(espn_id)
            if espn_id == "g1":
                return {"plays": [{"sequenceNumber": "1", "homeScore": 10, "awayScore": 0}]}
            if espn_id == "g2":
                return {"plays": []}  # valid summary, missing PBP -> cached as None
            return None  # transient failure -> not cached

    boards = {
        Date(2026, 12, 1): [
            espn.Game("g1", "2026-12-01T23:00:00Z", "AwayA", "HomeA", "STATUS_FINAL", False, False),
            espn.Game("g2", "2026-12-01T23:00:00Z", "AwayB", "HomeB", "STATUS_FINAL", False, False),
            espn.Game("g3", "2026-12-01T23:00:00Z", "AwayC", "HomeC", "STATUS_FINAL", False, False),
            espn.Game("g4", "2026-12-01T23:00:00Z", "AwayD", "HomeD", "STATUS_SCHEDULED", False, False),
        ]
    }
    stub = _StubClient()
    first = espn.sync_killshots(tmp_path, boards, client=stub)
    assert stub.calls == ["g1", "g2", "g3"]
    assert [(g.espn_id, g.ks_home, g.ks_away) for g in first] == [("g1", 1, 0), ("g2", None, None)]

    # Second sync skips cached g1 & g2 and retries only failed g3.
    stub.calls.clear()
    second = espn.sync_killshots(tmp_path, boards, client=stub)
    assert stub.calls == ["g3"]
    assert len(second) == 2
    assert len(espn.read_killshots(tmp_path)) == 2


def test_kill_shot_sd_pre_game_window_and_context() -> None:
    games: list[espn.KillShotGame] = []
    for d in range(1, 6):
        games.append(espn.KillShotGame(f"a{d}", Date(2026, 12, d), "HighKS", "LowKS", 2, 0))
        games.append(espn.KillShotGame(f"b{d}", Date(2026, 12, d), "MidKS", "OtherKS", 1, 1))
    # Only 4 games before Dec 5 -> under KS_MIN_GAMES.
    assert bands.kill_shot_sd(games, Date(2026, 12, 5)) == {}
    # Prior-season games must not bleed into the new season.
    prior_season = [
        espn.KillShotGame(f"p{d}", Date(2026, 3, d), "HighKS", "LowKS", 0, 3) for d in range(1, 7)
    ]
    assert bands.kill_shot_sd(prior_season + games, Date(2026, 12, 5)) == {}
    sd = bands.kill_shot_sd(prior_season + games, Date(2026, 12, 6))
    assert sd["HighKS"] > 0 and sd["LowKS"] < bands.POOR_KS_FAV_SD and sd["MidKS"] == 0.0

    # Non-D-I opponents with 5+ games (unmatched or prefix-colliding) are excluded when d1_teams is given.
    non_d1 = [
        espn.KillShotGame(f"n{d}", Date(2026, 12, d), "HighKS", "NonD1Cupcake", 2, 0) for d in range(1, 6)
    ] + [
        espn.KillShotGame(f"s{d}", Date(2026, 12, d), "HighKS", "HighKS Hilo", 2, 0) for d in range(1, 6)
    ]
    d1_only = bands.kill_shot_sd(games + non_d1, Date(2026, 12, 6), d1_teams=["HighKS", "LowKS", "MidKS", "OtherKS"])
    assert set(d1_only) == {"HighKS", "LowKS", "MidKS", "OtherKS"}
    assert "NonD1Cupcake" not in d1_only and "HighKS Hilo" not in d1_only

    # Wired into bands.context via ESPN name (and falls back cleanly when unmatched).
    board = {Date(2026, 12, 6): [espn.Game("e1", "2026-12-06T23:00:00Z", "HighKS", "LowKS", "STATUS_SCHEDULED", False, False)]}
    ctx = bands.context({"e1": ("LowKS", "HighKS")}, Date(2026, 12, 6), board, [], {}, killshots=games)
    assert ctx["e1"].home.ks_for_sd == sd["LowKS"]
    assert ctx["e1"].away.ks_for_sd == sd["HighKS"]


def test_fade_poor_kill_shot_favourite_band() -> None:
    ctx = {
        "e": bands.GameCtx(home=bands.Team(ks_for_sd=-0.9), away=bands.Team(ks_for_sd=0.2)),   # home fav poor KS -> fade (away dog)
        "f": bands.GameCtx(home=bands.Team(ks_for_sd=0.4), away=bands.Team(ks_for_sd=-0.67)),  # away fav at -0.67 -> fade (home dog)
        "g": bands.GameCtx(home=bands.Team(ks_for_sd=-0.5), away=bands.Team(ks_for_sd=-1.2)),  # home fav above -0.67 -> out
        "h": bands.GameCtx(home=bands.Team(ks_for_sd=-1.0), away=bands.Team(ks_for_sd=-1.0)),  # pick'em 0.0 -> out
        "m": bands.GameCtx(home=bands.Team(ks_for_sd=None), away=bands.Team(ks_for_sd=0.0)),   # missing KS -> out
    }
    rows = [
        _row("e", "game_ats", "home", -5.5, outcome="loss"), _row("e", "game_ats", "away", 5.5, outcome="win"),
        _row("f", "game_ats", "home", 3.5, outcome="loss"), _row("f", "game_ats", "away", -3.5, outcome="win"),
        _row("g", "game_ats", "home", -4.0, outcome="loss"), _row("g", "game_ats", "away", 4.0, outcome="win"),
        _row("h", "game_ats", "home", 0.0, outcome="win"), _row("h", "game_ats", "away", 0.0, outcome="loss"),
        _row("m", "game_ats", "home", -6.0, outcome="loss"), _row("m", "game_ats", "away", 6.0, outcome="win"),
    ]
    band_name = "fade poor kill-shot favourite (KS_for <= -0.67 SD) ATS"
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    b = read[band_name]
    assert (b.n, b.record) == (2, "1-1")
    assert bands.CLEAN_STARTS[band_name] == "2026-12-11"


def test_conference_game_over_band_and_clean_start():
    ctx = {
        "c1": bands.GameCtx(conference=True),
        "c2": bands.GameCtx(conference=True),
        "nc": bands.GameCtx(conference=False),
    }
    rows = [
        _row("c1", "game_total", "over", 145.5, outcome="win", day="2026-12-18"),
        _row("c1", "game_total", "under", 145.5, outcome="loss", day="2026-12-18"),
        _row("c2", "game_total", "over", 150.5, outcome="win", day="2026-12-19"),
        _row("c2", "game_total", "under", 150.5, outcome="loss", day="2026-12-19"),
        _row("nc", "game_total", "over", 140.5, outcome="loss", day="2026-12-19"),
        _row("nc", "game_total", "under", 140.5, outcome="win", day="2026-12-19"),
    ]
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert (read["conference game Over"].n, read["conference game Over"].record) == (2, "2-0")
    assert read["conference game Over"].mirror_of == "mirror of conference game Under"
    assert bands.CLEAN_STARTS["conference game Over"] == "2026-12-19"
    clean = read[bands.clean_start_name("conference game Over", "2026-12-19")]
    assert (clean.n, clean.record) == (1, "1-0")


def test_conference_bottom_third_underdog_band_and_clean_start():
    # 9-team conference -> positions 7, 8, 9 are the bottom third; 2-team conf skipped
    ranks = {f"T{i}": i * 10 for i in range(1, 10)} | {"Ind1": 300, "Ind2": 310}
    confs = {f"T{i}": "C" for i in range(1, 10)} | {"Ind1": "Ind", "Ind2": "Ind"}
    bot3 = bands.conf_bottom_thirds(ranks, confs)
    assert [bot3[f"T{i}"] for i in range(1, 10)] == [False] * 6 + [True] * 3
    assert "Ind1" not in bot3 and "Ind2" not in bot3

    ctx = {
        "c1": bands.GameCtx(conference=True, home=bands.Team(conf_bottom_third=True), away=bands.Team(conf_bottom_third=True)),
        "c2": bands.GameCtx(conference=True, home=bands.Team(conf_bottom_third=True), away=bands.Team(conf_bottom_third=True)),
        "mix": bands.GameCtx(conference=True, home=bands.Team(conf_bottom_third=True), away=bands.Team(conf_bottom_third=False)),
        "nc": bands.GameCtx(conference=False, home=bands.Team(conf_bottom_third=True), away=bands.Team(conf_bottom_third=True)),
    }
    rows = [
        _row("c1", "game_ats", "home", -3.5, outcome="loss", day="2026-12-18"),
        _row("c1", "game_ats", "away", 3.5, outcome="win", day="2026-12-18"),
        _row("c2", "game_ats", "home", 4.5, outcome="win", day="2026-12-19"),
        _row("c2", "game_ats", "away", -4.5, outcome="loss", day="2026-12-19"),
        _row("mix", "game_ats", "home", 6.5, outcome="loss", day="2026-12-19"),
        _row("mix", "game_ats", "away", -6.5, outcome="win", day="2026-12-19"),
        _row("nc", "game_ats", "home", 2.5, outcome="loss", day="2026-12-19"),
        _row("nc", "game_ats", "away", -2.5, outcome="win", day="2026-12-19"),
    ]
    name = "conference bottom-33% (both Torvik bottom third of conf) underdog ATS"
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert (read[name].n, read[name].record) == (2, "2-0")
    assert bands.CLEAN_STARTS[name] == "2026-12-19"
    clean = read[bands.clean_start_name(name, "2026-12-19")]
    assert (clean.n, clean.record) == (1, "1-0")


def test_ftr_drb_def3pa_bands_and_clean_starts():
    # 5 games strictly before 2026-12-19 qualify; same-day game excluded; <5 games excluded
    logs = [
        bands.LogGame(
            Date(2026, 12, 10 + i), "TeamA", 70.0, 80.0, 70.0,
            two=(15.0, 30.0), three=(10.0, 30.0),
            opp_two=(15.0, 40.0), opp_three=(5.0, 10.0),
            drb=30.0, opp_orb=10.0, fta=24.0,
        )
        for i in range(5)
    ] + [
        # Same-day game must not leak into pre-tip rates
        bands.LogGame(
            Date(2026, 12, 19), "TeamA", 70.0, 80.0, 70.0,
            two=(15.0, 30.0), three=(10.0, 30.0),
            opp_two=(15.0, 10.0), opp_three=(5.0, 40.0),
            drb=5.0, opp_orb=35.0, fta=0.0,
        ),
        # Only 4 games -> excluded
        *[
            bands.LogGame(
                Date(2026, 12, 10 + i), "TeamShort", 70.0, 75.0, 70.0,
                two=(15.0, 30.0), three=(10.0, 30.0),
                opp_two=(15.0, 30.0), opp_three=(10.0, 30.0),
                drb=25.0, opp_orb=10.0, fta=20.0,
            )
            for i in range(4)
        ],
    ]
    rates = bands.three_way_rates(logs, Date(2026, 12, 19))
    assert "TeamShort" not in rates
    ftr, drb_pct, off_3pa, def_3pa = rates["TeamA"]
    assert abs(ftr - 24.0 / 60.0) < 1e-9
    assert abs(drb_pct - 30.0 / 40.0) < 1e-9
    assert abs(off_3pa - 30.0 / 60.0) < 1e-9
    assert abs(def_3pa - 10.0 / 50.0) < 1e-9

    good = bands.Team(net_rank=20, ftr=0.40, drb_pct=0.76, off_3pa=0.45, def_3pa=0.30)
    weak_metrics = bands.Team(net_rank=40, ftr=0.30, drb_pct=0.70, off_3pa=0.35, def_3pa=0.38)
    mid_top100 = bands.Team(net_rank=80, ftr=0.30, drb_pct=0.70, off_3pa=0.35, def_3pa=0.38)
    out_top100 = bands.Team(net_rank=120, ftr=0.30, drb_pct=0.70, off_3pa=0.35, def_3pa=0.38)
    mixed = bands.Team(net_rank=30, ftr=0.45, drb_pct=0.70, off_3pa=0.35, def_3pa=0.38)  # denies FTR edge

    ctx = {
        "c50": bands.GameCtx(conference=True, home=good, away=weak_metrics),
        "nc50": bands.GameCtx(conference=False, home=good, away=weak_metrics),
        "c100": bands.GameCtx(conference=True, home=good, away=mid_top100),
        "c_out": bands.GameCtx(conference=True, home=good, away=out_top100),
        "c_mix": bands.GameCtx(conference=True, home=good, away=mixed),
    }
    rows = [
        _row("c50", "game_ats", "home", -3.5, outcome="win", day="2026-12-18"),
        _row("c50", "game_ats", "away", 3.5, outcome="loss", day="2026-12-18"),
        _row("nc50", "game_ats", "home", -2.5, outcome="win", day="2026-12-19"),
        _row("nc50", "game_ats", "away", 2.5, outcome="loss", day="2026-12-19"),
        _row("c100", "game_ats", "home", -4.5, outcome="win", day="2026-12-19"),
        _row("c100", "game_ats", "away", 4.5, outcome="loss", day="2026-12-19"),
        _row("c_out", "game_ats", "home", -8.5, outcome="loss", day="2026-12-19"),
        _row("c_out", "game_ats", "away", 8.5, outcome="win", day="2026-12-19"),
        _row("c_mix", "game_ats", "home", -1.5, outcome="loss", day="2026-12-19"),
        _row("c_mix", "game_ats", "away", 1.5, outcome="win", day="2026-12-19"),
    ]
    c100_def = "conference Top-100 vs Top-100: edge in FTR + DRB% + Def 3PA ATS"
    t50_def = "Top-50 vs Top-50: edge in FTR + DRB% + Def 3PA ATS"
    c100_off = "conference Top-100 vs Top-100: edge in FTR + DRB% + Off 3PA ATS"
    t50_off = "Top-50 vs Top-50: edge in FTR + DRB% + Off 3PA ATS"
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    for name in (c100_def, t50_def, c100_off, t50_off):
        assert (read[name].n, read[name].record) == (2, "2-0")
        assert bands.CLEAN_STARTS[name] == "2026-12-19"
        clean = read[bands.clean_start_name(name, "2026-12-19")]
        assert (clean.n, clean.record) == (1, "1-0")


def test_tight_spread_ft_pct_band_and_clean_start():
    logs = [
        bands.LogGame(Date(2026, 12, 10 + i), "GoodFT", 70.0, 80.0, 70.0, fta=20.0, ftm=16.0)
        for i in range(5)
    ] + [
        # Same-day game must not leak
        bands.LogGame(Date(2026, 12, 19), "GoodFT", 70.0, 80.0, 70.0, fta=20.0, ftm=0.0),
        # Only 4 games -> excluded
        *[bands.LogGame(Date(2026, 12, 10 + i), "Short", 70.0, 80.0, 70.0, fta=20.0, ftm=18.0) for i in range(4)],
    ]
    ft = bands.ft_rates(logs, Date(2026, 12, 19))
    assert "Short" not in ft
    assert abs(ft["GoodFT"] - 0.80) < 1e-9

    hi = bands.Team(net_rank=30, ft_pct=0.78)
    lo = bands.Team(net_rank=60, ft_pct=0.72)
    close = bands.Team(net_rank=60, ft_pct=0.75)  # gap 3% < 5%
    out = bands.Team(net_rank=140, ft_pct=0.70)   # outside Top-100

    ctx = {
        "fav_ok": bands.GameCtx(home=hi, away=lo),
        "dog_ok": bands.GameCtx(home=lo, away=hi),
        "wide": bands.GameCtx(home=hi, away=lo),      # spread 6.5 > 4.5
        "small_gap": bands.GameCtx(home=hi, away=close),
        "outside": bands.GameCtx(home=hi, away=out),
    }
    rows = [
        _row("fav_ok", "game_ats", "home", -3.5, outcome="win", day="2026-12-18"),
        _row("fav_ok", "game_ats", "away", 3.5, outcome="loss", day="2026-12-18"),
        _row("dog_ok", "game_ats", "home", -2.5, outcome="loss", day="2026-12-19"),
        _row("dog_ok", "game_ats", "away", 2.5, outcome="win", day="2026-12-19"),
        _row("wide", "game_ats", "home", -6.5, outcome="loss", day="2026-12-19"),
        _row("wide", "game_ats", "away", 6.5, outcome="win", day="2026-12-19"),
        _row("small_gap", "game_ats", "home", -2.0, outcome="loss", day="2026-12-19"),
        _row("small_gap", "game_ats", "away", 2.0, outcome="win", day="2026-12-19"),
        _row("outside", "game_ats", "home", -2.0, outcome="loss", day="2026-12-19"),
        _row("outside", "game_ats", "away", 2.0, outcome="win", day="2026-12-19"),
    ]
    name = "Top-100 vs Top-100 (spread 1-4.5): FT% edge >= 5% ATS"
    read = {b.name: b for b in bands.read_bands(rows, ctx)}
    assert (read[name].n, read[name].record) == (2, "2-0")
    assert bands.CLEAN_STARTS[name] == "2026-12-19"
    clean = read[bands.clean_start_name(name, "2026-12-19")]
    assert (clean.n, clean.record) == (1, "1-0")




