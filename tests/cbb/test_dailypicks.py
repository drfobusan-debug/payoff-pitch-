from __future__ import annotations

from pathlib import Path

from cbb_engine import bandwatch, dailypicks, dailypicks_audit
from engine_common.bands import BandRead
from engine_runtime import ledger, quotes


def _called_read(name: str, wins: int, losses: int, *, mirror_of: str = "") -> BandRead:
    w1, l1 = wins // 2, losses // 2
    pnls = [0.91] * w1 + [-1.0] * l1 + [0.91] * (wins - w1) + [-1.0] * (losses - l1)
    exp = [-0.045] * (wins + losses)
    return BandRead(
        name=name,
        pnls=pnls,
        games=list(pnls),
        expected=exp,
        expected_games=list(exp),
        mirror_of=mirror_of,
    )


def _card(
    eid: str,
    market: str,
    side: str,
    line: float | None,
    *,
    tip: str = "2026-12-14T00:00:00Z",
    american: float = -110,
    p: float = 0.52,
) -> ledger.Row:
    return ledger.Row(
        slate_date="2026-12-14",
        event_id=eid,
        tip_utc=tip,
        market=market,
        side=side,
        line=line,
        book="draftkings",
        pass_id="p",
        pass_kind="featured",
        bet_of_record=True,
        status="live",
        american=american,
        p_fair=p,
    )


def _watch(
    band: str,
    row: ledger.Row,
    *,
    read: BandRead | None = None,
    roi_pnls: list[float] | None = None,
    home: str = "Home",
    away: str = "Away",
    night: bool = False,
) -> bandwatch.Watch:
    b = read if read is not None else BandRead(band, pnls=roi_pnls or [])
    return bandwatch.Watch(band, b, row, home, away, night)


def test_interim_clv_pts_totals_and_ats() -> None:
    over = _card("g1", "game_total", "over", 152.0)
    under = _card("g1", "game_total", "under", 150.0)
    dog_steamed_for = _card("g1", "game_ats", "away", 4.5)
    dog_steamed_against = _card("g1", "game_ats", "away", 1.5)
    opener = {
        ("game_total", "over"): 150.0,
        ("game_total", "under"): 152.0,
        ("game_ats", "away"): 5.5,
    }
    # Over steamed up 150 -> 152 => +2.0 steam toward Over.
    assert dailypicks.interim_clv_pts(over, opener) == 2.0
    # Under steamed down 152 -> 150 => +2.0 steam toward Under.
    assert dailypicks.interim_clv_pts(under, opener) == 2.0
    # Dog steamed +5.5 -> +4.5 => +1.0 steam toward the dog.
    assert dailypicks.interim_clv_pts(dog_steamed_for, opener) == 1.0
    # Regression (North Alabama): opened -1.5, steamed to +1.5 (against the side) => -3.0.
    assert dailypicks.interim_clv_pts(dog_steamed_against, {("game_ats", "away"): -1.5}) == -3.0


def test_build_picks_called_high_roi_bands_and_skips_ml_and_catchall() -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)  # +16% ROI, called
    called_under2 = _called_read("Slow-tempo Under", 115, 65)  # +11% ROI, called
    catchall_dog = _called_read("away underdog ATS", 734, 643)  # +2.3% ROI < 5% bar
    losing = _called_read("home favourite ATS", 60, 120)
    watches = [
        _watch(called_under.name, _card("g1", "game_total", "under", 140.5), read=called_under, away="A1", home="H1"),
        _watch(called_under2.name, _card("g2", "game_total", "under", 145.5, tip="2026-12-14T01:00:00Z"),
               read=called_under2, away="A2", home="H2"),
        _watch("away underdog ML", _card("g3", "game_ml", "away", None, american=220, p=0.28),
               read=called_under, away="A3", home="H3"),
        _watch(catchall_dog.name, _card("g4", "game_ats", "away", 4.5), read=catchall_dog, away="A4", home="H4"),
        _watch(losing.name, _card("g5", "game_ats", "home", -7.0), read=losing, away="A5", home="H5"),
    ]
    openers = {
        "g1": {("game_total", "under"): 142.5},  # steamed toward Under (+2)
        "g2": {("game_total", "under"): 146.5},  # steamed toward Under (+1)
        "g4": {("game_ats", "away"): 5.5},       # steamed +1, but catch-all +2.3% band rejected
    }
    rep = dailypicks.build("2026-12-14", watches, openers=openers)
    assert len(rep.parlays) == 1
    assert rep.parlays[0].name == "slate"
    assert {leg.event_id for leg in rep.parlays[0].legs} == {"g1", "g2"}
    assert all(leg.market == "game_total" for leg in rep.parlays[0].legs)


def test_ats_requires_favorable_steam_or_sharp_edge_and_allows_refusal_mirror() -> None:
    refusal = _called_read("weak game favourite ATS", 60, 120)
    assert "loses" in refusal.verdict
    mirror_dog = _called_read("weak game underdog ATS", 120, 60, mirror_of=f"mirror of {refusal.name}")
    row = _card("g1", "game_ats", "away", 4.5, p=0.50)
    w = _watch(mirror_dog.name, row, read=mirror_dog)
    ref_set = frozenset({refusal.name})
    # Steam against the side (opened +3.0 -> +4.5 = -1.5) is rejected!
    assert dailypicks.score_leg(w, opener={("game_ats", "away"): 3.0}, refusal_bands=ref_set) is None
    # Only +0.5 steam toward the side (opened +5.0 -> +4.5) is rejected.
    assert dailypicks.score_leg(w, opener={("game_ats", "away"): 5.0}, refusal_bands=ref_set) is None
    # +1.0 steam toward the side (opened +5.5 -> +4.5) passes on mirror of refusal candidate.
    leg = dailypicks.score_leg(w, opener={("game_ats", "away"): 5.5}, refusal_bands=ref_set)
    assert leg is not None and leg.interim_clv_pts == 1.0
    # Paying worse than sharp consensus (sharp +5.0 vs card +4.5 = -0.5) is rejected even with steam.
    assert dailypicks.score_leg(w, opener={("game_ats", "away"): 5.5}, sharp_line=5.0, refusal_bands=ref_set) is None


def test_chasing_total_steam_below_sharp_is_rejected() -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    # UNCG/Seton Hall case: opened 135.5, steamed to 133.5 DK, while sharp is 134.0 (-0.5 vs sharp)
    row_bad = _card("g_bad", "game_total", "under", 133.5)
    # Colorado case: opened 156.5, DK is 157.5 while sharp is 157.0 (+0.5 vs sharp)
    row_good = _card("g_good", "game_total", "under", 157.5)
    watches = [
        _watch(called_under.name, row_bad, read=called_under, away="UNCG", home="Hall"),
        _watch(called_under.name, row_good, read=called_under, away="Cal Poly", home="Colorado"),
    ]
    openers = {
        "g_bad": {("game_total", "under"): 135.5},
        "g_good": {("game_total", "under"): 156.5},
    }
    qs = [
        quotes.Quote("2026-12-14T16:00:00Z", "2026-12-14", "g_bad", "2026-12-15T00:00:00Z", "game_total", "under", "", 134.0, "circasports", -110.0, -110.0, "p", "featured"),
        quotes.Quote("2026-12-14T16:00:00Z", "2026-12-14", "g_bad", "2026-12-15T00:00:00Z", "game_total", "under", "", 133.5, "draftkings", -109.0, -111.0, "p", "featured"),
        quotes.Quote("2026-12-14T16:00:00Z", "2026-12-14", "g_good", "2026-12-15T02:00:00Z", "game_total", "under", "", 157.0, "lowvig", -103.0, -107.0, "p", "featured"),
        quotes.Quote("2026-12-14T16:00:00Z", "2026-12-14", "g_good", "2026-12-15T02:00:00Z", "game_total", "under", "", 157.5, "draftkings", -108.0, -112.0, "p", "featured"),
    ]
    rep = dailypicks.build("2026-12-14", watches, openers=openers, day_quotes=qs)
    assert rep.candidates == 1  # only g_good survives; g_bad rejected for -0.5 vs sharp


def test_big_slate_splits_day_and_night() -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    watches: list[bandwatch.Watch] = []
    # 51 unique games so the split triggers.
    for i in range(51):
        eid = f"g{i}"
        night = i >= 40
        tip = "2026-12-14T23:00:00Z" if night else "2026-12-14T17:00:00Z"
        row = _card(eid, "game_total", "under", 140.0 + i * 0.1, tip=tip)
        watches.append(_watch(called_under.name, row, read=called_under, night=night, away=f"A{i}", home=f"H{i}"))
    openers = {f"g{i}": {("game_total", "under"): 142.0 + i * 0.1} for i in range(51)}
    rep = dailypicks.build("2026-12-14", watches, openers=openers, big_slate=50)
    assert {p.name for p in rep.parlays} == {"day", "night"}
    assert all(not leg.night for leg in rep.parlays[0].legs)
    assert all(leg.night for leg in next(p for p in rep.parlays if p.name == "night").legs)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    watches = [
        _watch(called_under.name, _card("g1", "game_total", "under", 140.5), read=called_under, away="A1", home="H1"),
        _watch(called_under.name, _card("g2", "game_total", "under", 141.5, tip="2026-12-14T02:00:00Z"),
               read=called_under, away="A2", home="H2"),
    ]
    openers = {"g1": {("game_total", "under"): 141.5}, "g2": {("game_total", "under"): 142.5}}
    rep = dailypicks.build("2026-12-14", watches, openers=openers)
    path = dailypicks.save(rep, tmp_path)
    assert path.exists()
    loaded = dailypicks.load(tmp_path, "2026-12-14")
    assert loaded is not None and loaded.parlays[0].legs[0].event_id == "g1"


def test_picks_audit_grades_parlay_win_loss_and_season(tmp_path: Path) -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    watches = [
        _watch(called_under.name, _card("g1", "game_total", "under", 140.5), read=called_under, away="A1", home="H1"),
        _watch(called_under.name, _card("g2", "game_total", "under", 141.5, tip="2026-12-14T02:00:00Z"),
               read=called_under, away="A2", home="H2"),
    ]
    openers = {"g1": {("game_total", "under"): 141.5}, "g2": {("game_total", "under"): 142.5}}
    rep = dailypicks.build("2026-12-14", watches, openers=openers)
    dailypicks.save(rep, tmp_path)

    def graded(eid: str, side: str, outcome: str, pnl: float) -> ledger.Row:
        r = _card(eid, "game_total", side, 140.5 if eid == "g1" else 141.5)
        r.outcome = outcome
        r.pnl = pnl
        r.clv_consensus = 1.5 if outcome == "win" else -0.5
        return r

    rows = [graded("g1", "under", "win", 0.91), graded("g2", "under", "win", 0.91)]
    hit = dailypicks_audit.grade_day(tmp_path, "2026-12-14", rows)
    assert len(hit) == 1 and hit[0].outcome == "win" and hit[0].pnl is not None and hit[0].pnl > 0

    rows_l = [graded("g1", "under", "win", 0.91), graded("g2", "under", "loss", -1.0)]
    miss = dailypicks_audit.grade_day(tmp_path, "2026-12-14", rows_l)
    assert miss[0].outcome == "loss" and miss[0].pnl == -1.0

    text = dailypicks_audit.render_text(
        dailypicks_audit.AuditReport("2026-12-14", miss, miss)
    )
    assert "season" in text.lower() and "0-1" in text
