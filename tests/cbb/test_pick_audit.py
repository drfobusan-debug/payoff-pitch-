from __future__ import annotations

from datetime import date as Date

import pytest

from cbb_engine import audit, audit_report, bands, pick_audit, teamscreen
from engine_runtime import ledger


def _row(
    day: str,
    eid: str,
    *,
    market: str = "game_ats",
    side: str = "away",
    line: float = 4.5,
    american: float = -110.0,
    p_fair: float = 0.5,
    outcome: str = "win",
    clv: float | None = 4.0,
    close_fair: float | None = 0.54,
    tip_utc: str | None = None,
) -> ledger.Row:
    r = ledger.Row(
        slate_date=day,
        event_id=eid,
        tip_utc=tip_utc or f"{day}T23:00:00Z",
        market=market,
        side=side,
        line=line,
        book="draftkings",
        pass_id="p",
        pass_kind="featured",
        bet_of_record=True,
        status="research",
        american=american,
        p_fair=p_fair,
        p_model=p_fair,
        tier="Pass",
        edge=0.0,
    )
    r.outcome = outcome
    r.pnl = audit.pnl(r, outcome)
    r.clv_consensus = clv
    r.close_consensus = close_fair if clv is not None else None
    r.close_status = "pre_tip" if clv is not None else "pulled"
    return r


def _weak_ctx() -> bands.GameCtx:
    return bands.GameCtx(
        home=bands.Team(net_rank=250),
        away=bands.Team(net_rank=260),
    )


def test_walk_forward_band_and_pos_clv_singles_and_parlays() -> None:
    rows: list[ledger.Row] = []
    ctx: dict[str, bands.GameCtx] = {}
    # Day 1: 4 weak-game away dogs all win -> builds positive prior ROI for weak-game underdog & away underdog.
    for i in range(4):
        eid = f"d1_{i}"
        ctx[eid] = _weak_ctx()
        rows.append(_row("2026-11-10", eid, side="away", line=4.5, outcome="win", clv=1.0))
        rows.append(_row("2026-11-10", eid, side="home", line=-4.5, outcome="loss", clv=-1.0))

    # Day 2: 3 weak-game away dogs; first 2 beat close vig (close_fair 0.55, 0.54 at -110 -> +EV),
    # third has positive consensus CLV (+1.0 pt, close_fair=0.51) but still -EV at -110 (breakeven 52.38%).
    for i, (out, clv, cf) in enumerate([("win", 5.0, 0.55), ("win", 4.0, 0.54), ("loss", 1.0, 0.51)]):
        eid = f"d2_{i}"
        ctx[eid] = _weak_ctx()
        rows.append(_row("2026-11-11", eid, side="away", line=3.5, outcome=out, clv=clv, close_fair=cf))
        rows.append(
            _row(
                "2026-11-11",
                eid,
                side="home",
                line=-3.5,
                outcome="loss" if out == "win" else "win",
                clv=-clv,
                close_fair=1.0 - cf,
            )
        )

    reads = {item.label: item for item in pick_audit.evaluate(rows, ctx, min_prior=3)}

    # Day 1 has 0 prior games -> no walk-forward band picks on day 1 (strictly no lookahead).
    # Day 2 has 2 qualifying band + close EV > 0 singles (d2_0, d2_1) -> 1 2-pick parlay, both win!
    # d2_2 had clv_consensus > 0 (+1.0) but close_ev < 0 (-2.6%) so it is excluded.
    both_s = reads["band/screen + close EV > 0: singles"]
    both_p = reads["band/screen + close EV > 0: 2-pick parlays"]
    assert both_s.read.n == 2 and both_s.read.record == "2-0"
    assert both_s.clv_n == 2 and both_s.clv_mean == pytest.approx(4.5)
    assert both_p.read.n == 1 and both_p.read.record == "1-0"
    d110 = 1.0 + 100.0 / 110.0
    assert both_p.read.units == pytest.approx(d110 * d110 - 1.0)

    # Without close-EV requirement, all 3 day-2 away dogs qualify as singles; first 2 pair into 1 parlay.
    sig_s = reads["band/screen (walk-forward): singles"]
    sig_p = reads["band/screen (walk-forward): 2-pick parlays"]
    assert sig_s.read.n == 3 and sig_s.read.record == "2-1"
    assert sig_p.read.n == 1 and sig_p.read.record == "1-0"

    # Benchmark excludes d2_2 (pos consensus CLV but -EV vs closing vig).
    ev_s = reads["close EV > 0 (beats close vig): singles"]
    assert ev_s.read.n == 6  # 4 on day 1 + 2 on day 2 (d2_2 excluded)


def test_parlay_push_reduction_and_loss_math() -> None:
    w = _row("2026-11-12", "g1", american=-110.0, outcome="win")
    p = _row("2026-11-12", "g2", american=-110.0, outcome="push")
    loss = _row("2026-11-12", "g3", american=-110.0, outcome="loss")

    assert pick_audit._parlay_pnl(w, p) == pytest.approx(100.0 / 110.0)
    assert pick_audit._parlay_pnl(p, w) == pytest.approx(100.0 / 110.0)
    assert pick_audit._parlay_pnl(p, p) == 0.0
    assert pick_audit._parlay_pnl(w, loss) == -1.0
    assert pick_audit._parlay_pnl(p, loss) == -1.0
    assert pick_audit._parlay_expected(p, p) == 0.0
    assert pick_audit._parlay_expected(w, p) == pytest.approx(bands.market_expected(w))


def test_big_slate_splits_parlays_day_vs_night() -> None:
    # 1 day pick (13:00 ET = 18:00 UTC) and 1 night pick (20:00 ET = next day 01:00 UTC).
    day_pick = _row("2026-12-12", "day1", tip_utc="2026-12-12T18:00:00Z")
    night_pick = _row("2026-12-12", "night1", tip_utc="2026-12-13T01:00:00Z")

    # Small slate (<= 50 games): paired across the full day -> 1 parlay.
    assert len(pick_audit._pair_day([day_pick, night_pick], day_games=20)) == 1
    assert len(pick_audit._pair_day([day_pick, night_pick], day_games=50)) == 1

    # Big slate (> 50 games): day and night do NOT cross-pair -> 0 parlays with 1 each.
    assert len(pick_audit._pair_day([day_pick, night_pick], day_games=51)) == 0

    # Add a second day pick and second night pick -> 1 day parlay + 1 night parlay.
    day_pick2 = _row("2026-12-12", "day2", tip_utc="2026-12-12T19:00:00Z")
    night_pick2 = _row("2026-12-12", "night2", tip_utc="2026-12-13T02:00:00Z")
    pairs = pick_audit._pair_day([day_pick, night_pick, day_pick2, night_pick2], day_games=80)
    assert len(pairs) == 2
    assert {pairs[0][0].event_id, pairs[0][1].event_id} == {"day1", "day2"}
    assert {pairs[1][0].event_id, pairs[1][1].event_id} == {"night1", "night2"}


def test_positive_roi_screen_qualifies_walk_forward() -> None:
    screen = teamscreen.SCREENS[0]  # Best ATS: back the team
    # Day 1: 3 winning screen picks build positive prior screen ROI.
    graded = [
        teamscreen.Graded(screen, "2026-12-01", f"T{i}", f"s1_{i}", False, "win", 100 / 110, -0.045, "home")
        for i in range(3)
    ]
    # Day 2: 2 screen picks with positive CLV.
    graded += [
        teamscreen.Graded(screen, "2026-12-02", "TA", "s2_0", False, "win", 100 / 110, -0.045, "home"),
        teamscreen.Graded(screen, "2026-12-02", "TB", "s2_1", False, "loss", -1.0, -0.045, "home"),
    ]
    rows = [
        _row("2026-12-02", "s2_0", market="game_ats", side="home", line=-2.5, outcome="win", clv=1.2),
        _row("2026-12-02", "s2_1", market="game_ats", side="home", line=-2.5, outcome="loss", clv=0.8),
    ]
    reads = {item.label: item for item in pick_audit.evaluate(rows, {}, screen_graded=graded, min_prior=3)}
    assert reads["band/screen + close EV > 0: singles"].read.record == "1-1"
    assert reads["band/screen + close EV > 0: 2-pick parlays"].read.record == "0-1"


def test_three_pick_parlay_pnl_and_pairing() -> None:
    w1 = _row("2026-11-18", "g1", outcome="win", american=-110.0)
    w2 = _row("2026-11-18", "g2", outcome="win", american=-110.0)
    w3 = _row("2026-11-18", "g3", outcome="win", american=-110.0)
    p = _row("2026-11-18", "g4", outcome="push", american=-110.0)
    loss = _row("2026-11-18", "g5", outcome="loss", american=-110.0)
    dec = 1.0 + 100.0 / 110.0
    assert pick_audit._parlay_pnl(w1, w2, w3) == pytest.approx(dec**3 - 1.0)
    # 1 push reduces 3-pick to 2-pick; 2 pushes reduce to 1-leg; any loss = -1.0.
    assert pick_audit._parlay_pnl(w1, w2, p) == pytest.approx(dec**2 - 1.0)
    assert pick_audit._parlay_pnl(w1, p, p) == pytest.approx(100.0 / 110.0)
    assert pick_audit._parlay_pnl(w1, w2, loss) == -1.0
    groups = pick_audit._pair_day([w1, w2, w3, p, loss], day_games=20, size=3)
    assert len(groups) == 1
    assert len(groups[0]) == 3


def test_audit_report_renders_pick_audit_table_and_findings() -> None:
    r1 = _row("2026-11-18", "g1", outcome="win", clv=4.0, close_fair=0.54)
    r2 = _row("2026-11-18", "g2", outcome="win", clv=3.0, close_fair=0.53)
    r3 = _row("2026-11-18", "g3", outcome="win", clv=2.0, close_fair=0.53)
    picks = [
        pick_audit._singles_read("band/screen + close EV > 0: singles", [r1, r2, r3]),
        pick_audit._parlays_read(
            "band/screen + close EV > 0: 2-pick parlays", {"2026-11-18": [r1, r2, r3]}, {"2026-11-18": 10}, size=2
        ),
        pick_audit._parlays_read(
            "band/screen + close EV > 0: 3-pick parlays", {"2026-11-18": [r1, r2, r3]}, {"2026-11-18": 10}, size=3
        ),
    ]
    rep = audit_report.build({"2026-11-18": [r1, r2, r3]}, Date(2026, 11, 20), picks=picks)
    text = audit_report.render_text(rep)
    html = audit_report.render_html(rep)
    assert "Single picks, 2-pick & 3-pick parlays: bands and positive close EV" in text
    assert "band/screen + close EV > 0: singles" in text
    assert "band/screen + close EV > 0: 2-pick parlays" in text
    assert "band/screen + close EV > 0: 3-pick parlays" in text
    assert "Pick audit (band/screen + close EV > 0: 3-pick parlays):" in text
    assert "Single picks, 2-pick &amp; 3-pick parlays: bands and positive close EV" in html
