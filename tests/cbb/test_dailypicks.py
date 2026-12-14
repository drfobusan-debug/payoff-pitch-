from __future__ import annotations

from pathlib import Path

from cbb_engine import bandwatch, dailypicks, dailypicks_audit
from engine_common.bands import BandRead
from engine_runtime import ledger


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
    roi_pnls: list[float],
    home: str = "Home",
    away: str = "Away",
    night: bool = False,
) -> bandwatch.Watch:
    return bandwatch.Watch(band, BandRead(band, pnls=roi_pnls), row, home, away, night)


def test_interim_clv_pts_totals_and_ats() -> None:
    over = _card("g1", "game_total", "over", 150.0)
    under = _card("g1", "game_total", "under", 150.0)
    dog = _card("g1", "game_ats", "away", 6.5)
    opener = {
        ("game_total", "over"): 152.0,
        ("game_total", "under"): 152.0,
        ("game_ats", "away"): 5.5,
    }
    # Over got a lower number → +2 CLV vs open.
    assert dailypicks.interim_clv_pts(over, opener) == 2.0
    # Under got a lower number → −2 (worse for under).
    assert dailypicks.interim_clv_pts(under, opener) == -2.0
    # Dog got more points → +1.
    assert dailypicks.interim_clv_pts(dog, opener) == 1.0


def test_build_picks_positive_roi_totals_and_skips_ml_and_losing_bands() -> None:
    up_pnls = [0.91] * 40  # ROI > 0, n >= 30
    down_pnls = [-1.0] * 40
    watches = [
        _watch("every Under", _card("g1", "game_total", "under", 140.5), roi_pnls=up_pnls, away="A1", home="H1"),
        _watch("non-conference Under", _card("g2", "game_total", "under", 145.5, tip="2026-12-14T01:00:00Z"),
               roi_pnls=up_pnls, away="A2", home="H2"),
        _watch("away underdog ML", _card("g3", "game_ml", "away", None, american=220, p=0.28),
               roi_pnls=up_pnls, away="A3", home="H3"),
        _watch("home favourite ATS", _card("g4", "game_ats", "home", -7.0),
               roi_pnls=down_pnls, away="A4", home="H4"),
    ]
    openers = {
        "g1": {("game_total", "under"): 138.5},  # under improved (+2)
        "g2": {("game_total", "under"): 144.5},
    }
    rep = dailypicks.build("2026-12-14", watches, openers=openers)
    assert len(rep.parlays) == 1
    assert rep.parlays[0].name == "slate"
    assert {leg.event_id for leg in rep.parlays[0].legs} == {"g1", "g2"}
    assert all(leg.market == "game_total" for leg in rep.parlays[0].legs)


def test_ats_requires_one_point_favorable_move() -> None:
    up = [0.91] * 40
    row = _card("g1", "game_ats", "away", 6.5, p=0.48)
    w = _watch("away underdog ATS", row, roi_pnls=up)
    assert dailypicks.score_leg(w, opener={("game_ats", "away"): 6.0}) is None  # only +0.5
    leg = dailypicks.score_leg(w, opener={("game_ats", "away"): 5.5})  # +1.0
    assert leg is not None and leg.interim_clv_pts == 1.0


def test_big_slate_splits_day_and_night() -> None:
    up = [0.91] * 40
    watches: list[bandwatch.Watch] = []
    # 51 unique games so the split triggers; only four have qualifying legs.
    for i in range(51):
        eid = f"g{i}"
        night = i >= 40
        tip = "2026-12-14T23:00:00Z" if night else "2026-12-14T17:00:00Z"
        row = _card(eid, "game_total", "under", 140.0 + i * 0.1, tip=tip)
        watches.append(_watch("every Under", row, roi_pnls=up, night=night, away=f"A{i}", home=f"H{i}"))
    openers = {f"g{i}": {("game_total", "under"): 138.0} for i in range(51)}
    rep = dailypicks.build("2026-12-14", watches, openers=openers, big_slate=50)
    assert {p.name for p in rep.parlays} == {"day", "night"}
    assert all(not leg.night for leg in rep.parlays[0].legs)
    assert all(leg.night for leg in next(p for p in rep.parlays if p.name == "night").legs)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    up = [0.91] * 40
    watches = [
        _watch("every Under", _card("g1", "game_total", "under", 140.5), roi_pnls=up, away="A1", home="H1"),
        _watch("every Under", _card("g2", "game_total", "under", 141.5, tip="2026-12-14T02:00:00Z"),
               roi_pnls=up, away="A2", home="H2"),
    ]
    openers = {"g1": {("game_total", "under"): 139.5}, "g2": {("game_total", "under"): 140.5}}
    rep = dailypicks.build("2026-12-14", watches, openers=openers)
    path = dailypicks.save(rep, tmp_path)
    assert path.exists()
    loaded = dailypicks.load(tmp_path, "2026-12-14")
    assert loaded is not None and loaded.parlays[0].legs[0].event_id == "g1"


def test_picks_audit_grades_parlay_win_loss_and_season(tmp_path: Path) -> None:
    up = [0.91] * 40
    watches = [
        _watch("every Under", _card("g1", "game_total", "under", 140.5), roi_pnls=up, away="A1", home="H1"),
        _watch("every Under", _card("g2", "game_total", "under", 141.5, tip="2026-12-14T02:00:00Z"),
               roi_pnls=up, away="A2", home="H2"),
    ]
    openers = {"g1": {("game_total", "under"): 139.5}, "g2": {("game_total", "under"): 140.5}}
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
