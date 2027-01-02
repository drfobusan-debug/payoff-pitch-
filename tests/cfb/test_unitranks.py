"""Top-25 unit monitor: point-in-time ranks, ledger stamps and the graded-only rules."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from cfb_engine.audit.ledger import LedgerEntry, load_ledger, update_ledger
from cfb_engine.audit.probation import (
    CANDIDATE_SCREENS,
    PROMOTE,
    UNIT_RULES,
    WATCHING,
    candidate_probation,
    probation_rows,
    rule_probation,
)
from cfb_engine.audit.watchlist import watch_rows
from cfb_engine.data.cfbd import GameMeta
from cfb_engine.market import unitranks
from cfb_engine.market.tiers import Tier


def _row(team: str, off: float, deff: float, pass_off: float = 0.3) -> dict[str, object]:
    return {
        "team": team,
        "offense": {"ppa": off, "passingPlays": {"ppa": pass_off}, "rushingPlays": {"ppa": off}},
        "defense": {"ppa": deff, "passingPlays": {"ppa": deff}, "rushingPlays": {"ppa": deff}},
    }


def _meta(week: int, day: str) -> GameMeta:
    return GameMeta(
        home="A",
        away="B",
        neutral_site=False,
        venue_id=None,
        start_date=f"{day}T19:00:00Z",
        week=week,
        season_type="regular",
    )


def test_ranks_order_each_unit_the_right_way_round() -> None:
    ranks = unitranks.rank_teams([_row("Ohio State", 0.4, -0.1), _row("Rice", 0.1, 0.2)])
    assert ranks["Ohio State"]["off"] == 1 and ranks["Rice"]["off"] == 2
    assert ranks["Ohio State"]["def"] == 1 and ranks["Rice"]["def"] == 2
    assert unitranks.rank_teams([_row("A", 0.2, 0.0), _row("B", 0.2, 0.0)])["B"]["off"] == 1


def test_prior_week_stops_before_the_slate() -> None:
    schedule = [_meta(6, "2026-10-03"), _meta(7, "2026-10-08"), _meta(7, "2026-10-10")]
    assert unitranks.prior_week(schedule, date(2026, 10, 10)) == 6
    assert unitranks.prior_week(schedule, date(2026, 10, 3)) == 5
    assert unitranks.prior_week([_meta(1, "2026-08-29")], date(2026, 8, 29)) == 0


def test_side_and_opponent_come_from_the_ledger_labels() -> None:
    assert unitranks.side_team("game_ats", "Jacksonville S -3.0") == "Jacksonville S"
    assert unitranks.side_team("game_ml", "Navy ML") == "Navy"
    assert unitranks.side_team("game_total", "Over 47.5") is None
    assert unitranks.opponent("Tulsa @ Navy", "Navy") == "Tulsa"
    assert unitranks.opponent("Tulsa @ Navy", "Army") is None


def test_stamp_encodes_both_sides_and_an_unranked_opponent_reads_empty() -> None:
    ranks = unitranks.rank_teams([_row("Navy", 0.4, -0.1), _row("Tulsa", 0.1, 0.2)])
    mine, opp = unitranks.stamp("game_ml", "Navy ML", "Tulsa @ Navy", ranks) or ("", "")
    assert unitranks.decode(mine)["def"] == 1 and unitranks.decode(opp)["def"] == 2
    assert unitranks.stamp("game_ats", "Navy -3.0", "Holy Cross @ Navy", ranks) == (mine, "")
    assert unitranks.stamp("game_total", "Over 47.5", "Tulsa @ Navy", ranks) == (opp, mine)
    assert unitranks.stamp("game_total", "Over 47.5", "NoSeparator", ranks) is None
    assert unitranks.stamp("game_ml", "Navy ML", "Tulsa @ Navy", {}) is None


def test_picks_needs_a_top_unit_against_an_opponent_outside_it() -> None:
    assert unitranks.picks("def", "game_ats", "game_ats", "def:3", "def:40")
    assert unitranks.picks("def", "game_ats", "game_ats", "def:3", "")
    assert not unitranks.picks("def", "game_ats", "game_ats", "def:3", "def:12")
    assert not unitranks.picks("def", "game_ats", "game_ml", "def:3", "def:40")
    assert not unitranks.picks("def", "game_ats", "game_ats", None, None)


def _entry(day: int, result: str, market: str = "game_ats") -> LedgerEntry:
    selection = "Navy -3.0" if market == "game_ats" else "Navy ML"
    return LedgerEntry(
        date=f"2026-09-{day:02d}",
        matchup="Tulsa @ Navy",
        category="ATS",
        market=market,
        selection=selection,
        line=-3.0 if market == "game_ats" else None,
        book="pinnacle",
        odds=100.0,
        under_odds=-110,
        tier=Tier.PASS.value,
        model_prob=0.5,
        ev=0.0,
        result=result,
        pnl=1.0 if result == "win" else -1.0,
        unit_ranks="off:60 def:4 pass_def:30 rush_def:2",
        opp_unit_ranks="def:70",
    )


def test_each_unit_and_market_accrues_as_its_own_rule() -> None:
    names = {r.name for r in probation_rows([])}
    for unit in unitranks.UNITS:
        for market in unitranks.MARKETS:
            rule = unitranks.rule_name(unit, market)
            if rule in unitranks.PROMOTED_UNIT_RULES:
                assert rule not in names
            else:
                assert rule in names
    rows = [_entry(d, "win") for d in range(1, 21)] + [_entry(21, "loss", "game_ml")]
    by = {p.name: p for p in rule_probation(rows, UNIT_RULES, min_n=10)}
    assert by["def_top25_ats"].n == 20 and by["def_top25_ats"].status == PROMOTE
    assert by["rush_def_top25_ats"].n == 20
    assert by["off_top25_ats"].n == 0 and by["pass_def_top25_ats"].n == 0
    assert by["def_top25_ml"].n == 1 and by["def_top25_ml"].status == WATCHING


def test_rush_off_top25_ats_helper_and_card_badge(monkeypatch) -> None:
    from cfb_engine.output.card import _bet_label
    from cfb_engine.recommendations import Recommendation

    ranks = {
        "Navy": {"rush_off": 5},
        "Tulsa": {"rush_off": 80},
        "Army": {"rush_off": 12},
    }
    assert unitranks.rush_off_ats("game_ats", "Navy -3.0", "Tulsa @ Navy", ranks)
    assert not unitranks.rush_off_ats("game_ats", "Tulsa +3.0", "Tulsa @ Navy", ranks)
    assert not unitranks.rush_off_ats("game_ats", "Navy -3.0", "Army @ Navy", ranks)
    assert not unitranks.rush_off_ats("game_ml", "Navy ML", "Tulsa @ Navy", ranks)

    monkeypatch.setenv("CFBE_RUSH_OFF_TOP25_ATS", "0")
    assert not unitranks.rush_off_ats_enabled()
    monkeypatch.setenv("CFBE_RUSH_OFF_TOP25_ATS", "1")
    assert unitranks.rush_off_ats_enabled()

    rec = Recommendation(
        game_date=date(2026, 11, 7),
        game_id="g1",
        matchup="Tulsa @ Navy",
        market="game_ats",
        selection="Navy -3.0",
        model_prob=0.52,
        raw_prob=0.52,
        line=-3.0,
        book="draftkings",
        market_american=-110,
        opposite_american=-110,
        ev=0.0,
        edge=0.0,
        fair_prob=0.52,
        tier=Tier.MODERATE,
        reasons=[f"promoted rule: {unitranks.RUSH_OFF_ATS_RULE}"],
    )
    assert "Top-25 Rush ATS" in _bet_label(rec, ranks)


def test_pipeline_promotes_rush_off_top25_ats_and_respects_gates(monkeypatch) -> None:
    from types import SimpleNamespace

    from cfb_engine.calibration import Calibrator
    from cfb_engine.config import Config
    from cfb_engine.features.adjustments import Adjustment
    from cfb_engine.market.confidence import MatchupSignal
    from cfb_engine.market.drift import DriftGate
    from cfb_engine.market.ev import MarketQuote
    from cfb_engine.market.gradedonly import GradedOnly
    from cfb_engine.market.mlsharp import SharpGate
    from cfb_engine.market.priceband import PriceBand
    from cfb_engine.pipeline import Pipeline

    pipe = object.__new__(Pipeline)
    pipe.cfg = Config()
    pipe.calibrator = Calibrator.identity()
    pipe.shrink = None
    pipe.drift_gate = DriftGate(enabled=False)
    pipe.price_band = PriceBand()
    pipe.sharp_gate = SharpGate(enabled=False)
    pipe.graded_only = GradedOnly(markets=frozenset())
    pipe.splits = {}
    pipe._first_board = {}
    pipe._opener = {}
    pipe._novig = {}
    pipe._unit_ranks = {"Navy": {"rush_off": 5}, "Tulsa": {"rush_off": 80}}

    ctx = SimpleNamespace(
        game=SimpleNamespace(game_date=date(2026, 11, 7), game_id="g1", commence_time_utc=None),
        matchup="Tulsa @ Navy",
        home_ab="Navy",
        away_ab="Tulsa",
        adj=Adjustment(),
        signal=MatchupSignal(),
        sim=SimpleNamespace(exp_margin=3.0, exp_margin_sd=13.0, exp_total=48.0, exp_total_sd=10.0),
    )
    dk_quotes = [MarketQuote(book="draftkings", american=-110, opposite_american=-110)]
    non_exec = [MarketQuote(book="pinnacle", american=-110, opposite_american=-110)]

    # Raw prob 0.50 -> EV < 0 -> normally Tier.PASS, promoted to Tier.MODERATE by rush_off_top25_ats.
    monkeypatch.setenv("CFBE_RUSH_OFF_TOP25_ATS", "1")
    rec = pipe._make_rec(ctx, "game_ats", "Navy -3.0", 0.50, dk_quotes, line=-3.0, team_side="home", side="cover")
    assert rec.tier == Tier.MODERATE
    assert any(unitranks.RUSH_OFF_ATS_RULE in r for r in rec.reasons)

    # Opponent (outside top-25 rush_off) stays Tier.PASS.
    opp_rec = pipe._make_rec(ctx, "game_ats", "Tulsa +3.0", 0.50, dk_quotes, line=3.0, team_side="away", side="cover")
    assert opp_rec.tier == Tier.PASS

    # Non-executable book is still blocked by no_exec_book gate.
    blocked = pipe._make_rec(ctx, "game_ats", "Navy -3.0", 0.50, non_exec, line=-3.0, team_side="home", side="cover")
    assert blocked.tier == Tier.PASS and blocked.pass_gate == "no_exec_book"

    # Reversible via CFBE_RUSH_OFF_TOP25_ATS=0.
    monkeypatch.setenv("CFBE_RUSH_OFF_TOP25_ATS", "0")
    off_rec = pipe._make_rec(ctx, "game_ats", "Navy -3.0", 0.50, dk_quotes, line=-3.0, team_side="home", side="cover")
    assert off_rec.tier == Tier.PASS

    # Full school names prevent truncated-label collisions (e.g. "Florida Atlant" vs "Florida").
    monkeypatch.setenv("CFBE_RUSH_OFF_TOP25_ATS", "1")
    pipe._unit_ranks = {
        "Florida": {"rush_off": 5},
        "Florida Atlantic": {"rush_off": 95},
        "Tulsa": {"rush_off": 80},
    }
    fau_ctx = SimpleNamespace(
        game=SimpleNamespace(
            game_date=date(2026, 11, 7),
            game_id="g2",
            commence_time_utc=None,
            home=SimpleNamespace(name="Florida Atlantic Owls", abbrev="Florida Atlant"),
            away=SimpleNamespace(name="Tulsa Golden Hurricane", abbrev="Tulsa"),
        ),
        matchup="Tulsa @ Florida Atlant",
        home_ab="Florida Atlant",
        away_ab="Tulsa",
        adj=Adjustment(),
        signal=MatchupSignal(),
        sim=SimpleNamespace(exp_margin=3.0, exp_margin_sd=13.0, exp_total=48.0, exp_total_sd=10.0),
    )
    fau_rec = pipe._make_rec(
        fau_ctx, "game_ats", "Florida Atlant -3.0", 0.50, dk_quotes, line=-3.0, team_side="home", side="cover"
    )
    assert fau_rec.tier == Tier.PASS
    # Even on truncated labels directly, lookup prefers the longest matching school_key regardless of dict order.
    assert not unitranks.rush_off_ats(
        "game_ats", "Florida Atlant -3.0", "Tulsa @ Florida Atlant", pipe._unit_ranks
    )

    # _price_ats never emits opposing buys on the same spread.
    from cfb_engine.market.board import GameOdds

    pipe.cfg = Config(market_anchor=0.0)
    pipe._unit_ranks = {"Navy": {"rush_off": 5}, "Tulsa": {"rush_off": 80}}
    conflict_ctx = SimpleNamespace(
        game=SimpleNamespace(
            game_date=date(2026, 11, 7),
            game_id="g3",
            commence_time_utc=None,
            home=SimpleNamespace(name="Navy Midshipmen", abbrev="Navy"),
            away=SimpleNamespace(name="Tulsa Golden Hurricane", abbrev="Tulsa"),
        ),
        matchup="Tulsa @ Navy",
        home_ab="Navy",
        away_ab="Tulsa",
        adj=Adjustment(),
        signal=MatchupSignal(),
        shadow=None,
        # Model favours Tulsa (+3.0) at 55% (+5% edge) -> away is a model buy, home would be promoted.
        sim=SimpleNamespace(
            cover_prob=lambda _pt: 0.45,
            exp_margin=-1.0,
            exp_margin_sd=13.0,
            exp_total=48.0,
            exp_total_sd=10.0,
        ),
    )
    odds = GameOdds(
        matchup="Tulsa @ Navy",
        spreads={-3.0: {"Navy": dk_quotes, "Tulsa": dk_quotes}},
        totals={},
        ml={},
    )
    spread_recs = pipe._price_ats(conflict_ctx, odds)
    buys = [r for r in spread_recs if r.tier != Tier.PASS]
    assert len(buys) == 1 and buys[0].selection == "Tulsa +3.0"


def test_ledger_round_trips_the_stamps(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    stamped = _entry(1, "win")
    blank = _entry(2, "win")
    blank.unit_ranks, blank.opp_unit_ranks = "", ""
    update_ledger(path, [stamped], date(2026, 9, 1))
    update_ledger(path, [blank], date(2026, 9, 2))
    got = {e.date: e for e in load_ledger(path)}
    assert got["2026-09-01"].unit_ranks == stamped.unit_ranks
    assert got["2026-09-02"].unit_ranks == ""


WEAK = "off:90 def:80 pass_off:75 rush_off:70 pass_def:85 rush_def:60"
STRONG = "off:10 def:20 pass_off:15 rush_off:30 pass_def:25 rush_def:5"


def _buy(
    result: str, mine: str, opp: str, day: str = "2026-11-07", market: str = "game_ats"
) -> LedgerEntry:
    return LedgerEntry(
        date=day,
        matchup="Rice @ Navy",
        category="Spread (ATS)",
        market=market,
        selection="Navy -3.5",
        line=-3.5,
        book="draftkings",
        odds=-110,
        tier=Tier.STRONG.value,
        model_prob=0.56,
        ev=0.05,
        result=result,
        pnl=0.9091 if result == "win" else -1.0,
        unit_ranks=mine,
        opp_unit_ranks=opp,
    )


def test_weak_game_needs_both_sides_fully_ranked_and_averaging_72_or_worse() -> None:
    assert unitranks.weak_game("game_ats", "2026-11-07", WEAK, WEAK)
    assert not unitranks.weak_game("game_ats", "2026-11-07", WEAK, STRONG)
    assert not unitranks.weak_game("game_ats", "2026-11-07", WEAK, "")
    assert not unitranks.weak_game("game_ats", "2026-11-07", WEAK, "off:90 def:80")
    assert not unitranks.weak_game("game_ml", "2026-11-07", WEAK, WEAK)


def test_weak_game_screen_grades_only_slates_after_the_rows_it_was_cut_on() -> None:
    (screen,) = (c for c in CANDIDATE_SCREENS if c.name == unitranks.WEAK_GAME_RULE)
    rows = [
        _buy("loss", WEAK, WEAK),
        _buy("loss", WEAK, WEAK, day="2026-10-31"),
        _buy("loss", STRONG, WEAK),
        _buy("loss", WEAK, WEAK, market="game_ml"),
    ]
    (verdict,) = candidate_probation(rows, (screen,), min_n=50)
    assert verdict.n == 1 and verdict.status == WATCHING
    assert unitranks.WEAK_GAME_RULE in {p.name for p in probation_rows(rows)}


ELITE = "def:30 rush_def:12 pass_def:40"
LAX = "def:60 rush_def:70 pass_def:30"


def test_elite_defense_needs_a_defensive_unit_the_opponent_lacks() -> None:
    assert unitranks.elite_defense("game_ml", ELITE, LAX)
    assert not unitranks.elite_defense("game_ml", LAX, ELITE)
    assert not unitranks.elite_defense("game_ml", ELITE, ELITE)
    assert not unitranks.elite_defense("game_ats", ELITE, LAX)
    assert unitranks.elite_defense("game_ml", ELITE, "")


def test_price_end_is_plus_110_or_longer_or_minus_300_or_shorter() -> None:
    assert unitranks.price_end(110) and unitranks.price_end(250)
    assert unitranks.price_end(-300) and unitranks.price_end(-700)
    assert not unitranks.price_end(105) and not unitranks.price_end(-299)
    assert not unitranks.price_end(None)


def test_elite_defense_screens_grade_only_slates_after_the_cut() -> None:
    by = {c.name: c for c in CANDIDATE_SCREENS}
    screens = (by[unitranks.ELITE_DEF_RULE], by[unitranks.ELITE_DEF_PRICE_RULE])
    after = "2026-11-14"

    def ml(odds: float, mine: str = ELITE, day: str = after) -> LedgerEntry:
        e = _buy("loss", mine, LAX, day=day, market="game_ml")
        e.selection, e.line, e.odds = "Navy ML", None, odds
        return e

    rows = [ml(150), ml(-350), ml(-150), ml(150, mine=LAX), ml(150, day="2026-11-07")]
    got = {p.name: p.n for p in candidate_probation(rows, screens, min_n=50)}
    assert got == {unitranks.ELITE_DEF_RULE: 3, unitranks.ELITE_DEF_PRICE_RULE: 2}


POOR_PASS = "off:90 def:60 pass_off:95 rush_off:50 pass_def:60 rush_def:60"
GOOD_PASS = "off:30 def:60 pass_off:25 rush_off:50 pass_def:60 rush_def:60"


def test_both_poor_pass_under_requires_under_clean_start_and_both_over_75() -> None:
    assert unitranks.both_poor_pass_under(
        "game_total", "2026-12-26", "Under 48.5", POOR_PASS, POOR_PASS
    )
    assert not unitranks.both_poor_pass_under(
        "game_total", "2026-12-24", "Under 48.5", POOR_PASS, POOR_PASS
    )
    assert not unitranks.both_poor_pass_under(
        "game_total", "2026-12-26", "Over 48.5", POOR_PASS, POOR_PASS
    )
    assert not unitranks.both_poor_pass_under(
        "game_total", "2026-12-26", "Under 48.5", POOR_PASS, GOOD_PASS
    )
    assert not unitranks.both_poor_pass_under(
        "game_total", "2026-12-26", "Under 48.5", POOR_PASS, ""
    )
    assert not unitranks.both_poor_pass_under(
        "game_ats", "2026-12-26", "Under 48.5", POOR_PASS, POOR_PASS
    )


def test_both_poor_pass_under_accrues_in_probation_and_watchlist() -> None:
    (rule,) = (r for r in UNIT_RULES if r.name == unitranks.BOTH_POOR_PASS_RULE)

    def tot(selection: str, a: str, b: str, day: str = "2026-12-26") -> LedgerEntry:
        e = _buy("win", a, b, day=day, market="game_total")
        e.category, e.selection, e.line, e.tier = "Totals", selection, 48.5, Tier.PASS.value
        return e

    rows = [
        tot("Under 48.5", POOR_PASS, POOR_PASS),
        tot("Under 48.5", POOR_PASS, POOR_PASS, day="2026-12-24"),
        tot("Over 48.5", POOR_PASS, POOR_PASS),
        tot("Under 48.5", POOR_PASS, GOOD_PASS),
    ]
    (verdict,) = rule_probation(rows, (rule,), min_n=50)
    assert verdict.n == 1 and verdict.status == WATCHING
    assert unitranks.BOTH_POOR_PASS_RULE in {p.name for p in probation_rows(rows)}
    assert unitranks.BOTH_POOR_PASS_RULE in {w.name for w in watch_rows(rows)}
