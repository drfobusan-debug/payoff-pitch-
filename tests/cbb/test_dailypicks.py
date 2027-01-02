from __future__ import annotations

from pathlib import Path

from cbb_engine import bandwatch, dailypicks, dailypicks_audit
from cbb_engine.data.injuries import Injury
from cbb_engine.data.player_impact import PlayerImpact, norm_player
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
    # 51 unique games so the split triggers (40 day -> 20 parlays, 11 night -> 5 parlays).
    for i in range(51):
        eid = f"g{i}"
        night = i >= 40
        tip = "2026-12-14T23:00:00Z" if night else "2026-12-14T17:00:00Z"
        row = _card(eid, "game_total", "under", 140.0 + i * 0.1, tip=tip)
        watches.append(_watch(called_under.name, row, read=called_under, night=night, away=f"A{i}", home=f"H{i}"))
    openers = {f"g{i}": {("game_total", "under"): 142.0 + i * 0.1} for i in range(51)}
    rep = dailypicks.build("2026-12-14", watches, openers=openers, big_slate=50)
    day_parlays = [p for p in rep.parlays if p.name.startswith("day")]
    night_parlays = [p for p in rep.parlays if p.name.startswith("night")]
    assert len(day_parlays) == 20
    assert len(night_parlays) == 5
    day_parlays3 = [p for p in rep.parlays3 if p.name.startswith("day")]
    night_parlays3 = [p for p in rep.parlays3 if p.name.startswith("night")]
    assert len(day_parlays3) == 13  # 40 // 3
    assert len(night_parlays3) == 3  # 11 // 3
    assert all(len(p.legs) == 3 for p in rep.parlays3)
    assert all(not leg.night for p in day_parlays for leg in p.legs)
    assert all(leg.night for p in night_parlays for leg in p.legs)
    used_games = [leg.event_id for p in rep.parlays for leg in p.legs]
    assert len(used_games) == len(set(used_games)) == 50
    assert "25 2-pick + 16 3-pick" in rep.subject


def test_build_emits_all_non_overlapping_parlays_on_regular_slate(tmp_path: Path) -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    called_under2 = _called_read("Slow-tempo Under", 115, 65)
    # 5 distinct qualifying games + 1 duplicate-game second market -> 2 2-pick parlays and 1 3-pick parlay.
    watches = [
        _watch(called_under.name, _card("g1", "game_total", "under", 140.5), read=called_under, away="A1", home="H1"),
        _watch(called_under2.name, _card("g1", "game_ats", "away", 4.5), read=called_under2, away="A1", home="H1"),
        _watch(called_under.name, _card("g2", "game_total", "under", 141.5), read=called_under, away="A2", home="H2"),
        _watch(called_under2.name, _card("g3", "game_total", "under", 142.5), read=called_under2, away="A3", home="H3"),
        _watch(called_under.name, _card("g4", "game_total", "under", 143.5), read=called_under, away="A4", home="H4"),
        _watch(called_under2.name, _card("g5", "game_total", "under", 144.5), read=called_under2, away="A5", home="H5"),
    ]
    openers = {
        "g1": {("game_total", "under"): 142.5, ("game_ats", "away"): 5.5},
        "g2": {("game_total", "under"): 143.5},
        "g3": {("game_total", "under"): 144.5},
        "g4": {("game_total", "under"): 145.5},
        "g5": {("game_total", "under"): 146.5},
    }
    rep = dailypicks.build("2026-12-14", watches, openers=openers)
    assert [p.name for p in rep.parlays] == ["slate #1", "slate #2"]
    assert [p.name for p in rep.parlays3] == ["slate"]
    assert len(rep.parlays3[0].legs) == 3
    used = [leg.event_id for p in rep.parlays for leg in p.legs]
    assert len(used) == len(set(used)) == 4
    used3 = [leg.event_id for leg in rep.parlays3[0].legs]
    assert len(used3) == len(set(used3)) == 3
    text = dailypicks.render_text(rep)
    assert "2-pick parlays: 2  3-pick parlays: 1" in text
    assert "== slate #1 2-pick ==" in text
    assert "== slate #2 2-pick ==" in text
    assert "== slate 3-pick ==" in text

    # Roundtrip save/load and 3-pick grading in dailypicks_audit
    dailypicks.save(rep, tmp_path)
    loaded = dailypicks.load(tmp_path, "2026-12-14")
    assert loaded is not None and len(loaded.parlays3) == 1
    rows = []
    for eid in ("g1", "g2", "g3", "g4", "g5"):
        r = _card(eid, "game_total", "under", 140.5)
        r.outcome = "win"
        r.pnl = 0.909
        rows.append(r)
    graded3 = dailypicks_audit.grade_day_3pick(tmp_path, "2026-12-14", rows)
    assert len(graded3) == 1 and graded3[0].outcome == "win"
    assert graded3[0].pnl is not None and graded3[0].pnl > 5.0
    audit_txt = dailypicks_audit.render_text(
        dailypicks_audit.AuditReport("2026-12-14", [], [], graded3, graded3)
    )
    assert "3-pick parlays settled 1-0" in audit_txt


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
        r.clv_consensus = 4.0 if outcome == "win" else -0.5
        r.close_consensus = 0.54 if outcome == "win" else 0.495
        r.close_status = "pre_tip"
        return r

    rows = [graded("g1", "under", "win", 0.91), graded("g2", "under", "win", 0.91)]
    hit = dailypicks_audit.grade_day(tmp_path, "2026-12-14", rows)
    assert len(hit) == 1 and hit[0].outcome == "win" and hit[0].pnl is not None and hit[0].pnl > 0
    assert hit[0].legs[0].close_ev is not None and hit[0].legs[0].close_ev > 0

    rows_l = [graded("g1", "under", "win", 0.91), graded("g2", "under", "loss", -1.0)]
    miss = dailypicks_audit.grade_day(tmp_path, "2026-12-14", rows_l)
    assert miss[0].outcome == "loss" and miss[0].pnl == -1.0

    text = dailypicks_audit.render_text(
        dailypicks_audit.AuditReport("2026-12-14", miss, miss)
    )
    assert "season" in text.lower() and "0-1" in text
    assert "singles (legs): 1-1 (-0.09u" in text
    assert "beat close vig 1/2 (50%)" in text


def _player(
    name: str,
    team: str,
    *,
    off_100: float = 2.0,
    def_100: float = 2.0,
    net_100: float | None = None,
    min_share: float = 0.70,
    source: str = "torvik",
) -> PlayerImpact:
    net = net_100 if net_100 is not None else (off_100 + def_100)
    return PlayerImpact(
        player=name,
        norm_name=norm_player(name),
        team=team,
        conf="B10",
        position="G",
        off_100=off_100,
        def_100=def_100,
        net_100=net,
        min_share=min_share,
        prpg=3.5,
        mpg=30.0,
        gp=10,
        source=source,
    )


def _inj(team: str, player: str, status: str, injury: str = "ankle") -> Injury:
    return Injury(player=player, team=team, position="G", injury=injury, status=status)


def test_torvik_bpm_filter_rejects_adverse_uncertain_and_overcooked_scratches() -> None:
    called_ats = _called_read("weak game underdog ATS", 120, 60)
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    opener_ats = {("game_ats", "away"): 6.5}
    opener_tot = {("game_total", "under"): 150.5}

    # 1) Backed ATS team loses a high-BPM starter (~3.3 pt hit) -> rejected.
    row_ats = _card("g_adv", "game_ats", "away", 5.5, p=0.52)
    w_ats = _watch(called_ats.name, row_ats, read=called_ats, away="Oregon", home="USC")
    star_out = [_player("Star Guard", "Oregon", net_100=5.0, min_share=0.70)]
    inj_out = [_inj("Oregon", "Star Guard", "Out")]
    assert dailypicks.score_leg(w_ats, opener=opener_ats, injuries=inj_out, players=star_out) is None

    # 2) Under pick where a defensive anchor is Out (raises expected total by ~2.5 pts) -> rejected.
    row_tot = _card("g_tot", "game_total", "under", 149.5, p=0.52)
    w_tot = _watch(called_under.name, row_tot, read=called_under, away="Southern", home="Oregon")
    def_anchor = [_player("Rim Protector", "Oregon", off_100=-1.0, def_100=4.5, net_100=3.5, min_share=0.70)]
    inj_def = [_inj("Oregon", "Rim Protector", "Out", "knee")]
    assert dailypicks.score_leg(w_tot, opener=opener_tot, injuries=inj_def, players=def_anchor) is None

    # 3) High GTD/Questionable uncertainty (>= 2.0 pts uncertain mass) -> rejected.
    mega_star = [_player("Mega Star", "USC", net_100=12.0, min_share=0.80)]
    inj_q = [_inj("USC", "Mega Star", "Questionable", "hamstring")]
    assert dailypicks.score_leg(w_ats, opener=opener_ats, injuries=inj_q, players=mega_star) is None

    # 4) Severe overreaction: opponent rotation player Out (~0.95 pt BPM) but market steamed +3.5 pts -> rejected.
    role_opp = [_player("Role Wing", "USC", net_100=1.5, min_share=0.40)]
    inj_role = [_inj("USC", "Role Wing", "Out", "illness")]
    steamed_row = _card("g_over", "game_ats", "away", 3.0, p=0.52)
    w_over = _watch(called_ats.name, steamed_row, read=called_ats, away="Oregon", home="USC")
    assert dailypicks.score_leg(w_over, opener=opener_ats, injuries=inj_role, players=role_opp) is None


def test_torvik_bpm_filter_tags_undervalued_in_line_and_overreacting_and_renders() -> None:
    called_ats = _called_read("weak game underdog ATS", 120, 60)
    # Opponent star Out: net_100=5.0, min_share=0.70 -> ~3.34 pts expected toward backed side.
    opp_star = [_player("Opp Star", "USC", net_100=5.0, min_share=0.70)]
    inj_opp = [_inj("USC", "Opp Star", "Out")]

    # Undervalued: expected ~+3.34 pts, market only moved +1.0 pt (gap +2.34 >= 0.75).
    row_uv = _card("g_uv", "game_ats", "away", 5.5, p=0.52)
    w_uv = _watch(called_ats.name, row_uv, read=called_ats, away="Oregon", home="USC")
    leg_uv = dailypicks.score_leg(w_uv, opener={("game_ats", "away"): 6.5}, injuries=inj_opp, players=opp_star)
    assert leg_uv is not None
    assert leg_uv.injury_reaction == "undervalued"
    assert leg_uv.injury_expected_pts is not None and leg_uv.injury_expected_pts > 2.0
    assert "undervalued" in leg_uv.injury_note

    # In line: expected ~+3.34 pts, market moved +3.0 pts (|gap| < 0.75).
    row_il = _card("g_il", "game_ats", "away", 3.5, p=0.52)
    w_il = _watch(called_ats.name, row_il, read=called_ats, away="Oregon", home="USC")
    leg_il = dailypicks.score_leg(w_il, opener={("game_ats", "away"): 6.5}, injuries=inj_opp, players=opp_star)
    assert leg_il is not None
    assert leg_il.injury_reaction == "in line"

    # Mildly overreacting: opponent rotation player Out (~0.95 pt BPM), market moved +2.0 pts (gap -1.05, < 2.0 reject bar).
    opp_role = [_player("Role Wing", "USC", net_100=1.5, min_share=0.40)]
    inj_role = [_inj("USC", "Role Wing", "Out", "illness")]
    row_or = _card("g_or", "game_ats", "away", 4.5, p=0.52)
    w_or = _watch(called_ats.name, row_or, read=called_ats, away="Oregon", home="USC")
    leg_or = dailypicks.score_leg(w_or, opener={("game_ats", "away"): 6.5}, injuries=inj_role, players=opp_role)
    assert leg_or is not None
    assert leg_or.injury_reaction == "overreacting"

    # Full build + render_text shows clean vs tagged legs.
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    w_clean = _watch(called_under.name, _card("g_cln", "game_total", "under", 145.5, tip="2026-12-14T02:00:00Z"),
                     read=called_under, away="A2", home="H2")
    rep = dailypicks.build(
        "2026-12-14",
        [w_uv, w_clean],
        openers={"g_uv": {("game_ats", "away"): 6.5}, "g_cln": {("game_total", "under"): 146.5}},
        injuries=inj_opp,
        players=opp_star,
    )
    assert len(rep.parlays) == 1
    text = dailypicks.render_text(rep)
    assert "torvik bpm [undervalued]:" in text
    assert "torvik bpm: clean" in text


def test_unrated_injury_does_not_falsely_veto_steamed_leg() -> None:
    called_ats = _called_read("weak game underdog ATS", 120, 60)
    row = _card("g_unrated", "game_ats", "away", 4.0, p=0.52)
    w = _watch(called_ats.name, row, read=called_ats, away="Oregon", home="USC")
    # +2.5 pt favorable steam with an unrated Out player (no Torvik/EvanMiya match) must NOT veto.
    leg = dailypicks.score_leg(
        w,
        opener={("game_ats", "away"): 6.5},
        injuries=[_inj("USC", "Unknown Freshman", "Out")],
        players=[],
    )
    assert leg is not None
    assert leg.injury_reaction == "unrated"
    assert "unrated" in leg.injury_note


def test_already_priced_and_season_long_injuries_do_not_earn_undervalued_bonus() -> None:
    called_ats = _called_read("weak game underdog ATS", 120, 60)
    opp_star = [_player("Opp Star", "USC", net_100=5.0, min_share=0.70)]
    row = _card("g_old", "game_ats", "away", 5.5, p=0.52)
    w = _watch(called_ats.name, row, read=called_ats, away="Oregon", home="USC")
    opener = {("game_ats", "away"): 6.5}

    # Already Out yesterday -> already priced into today's opener -> clean (no undervalued bonus).
    inj_out = [_inj("USC", "Opp Star", "Out")]
    leg_old = dailypicks.score_leg(
        w, opener=opener, injuries=inj_out, prior_injuries=inj_out, players=opp_star
    )
    leg_clean = dailypicks.score_leg(w, opener=opener)
    assert leg_old is not None and leg_clean is not None
    assert leg_old.injury_reaction == "clean"
    assert leg_old.score == leg_clean.score

    # Out for season -> always treated as already priced -> clean.
    leg_szn = dailypicks.score_leg(
        w, opener=opener, injuries=[_inj("USC", "Opp Star", "Out for season")], players=opp_star
    )
    assert leg_szn is not None
    assert leg_szn.injury_reaction == "clean"

    # Unchanged Questionable (below 2.0 pt uncertainty bar) on a +2.5 pt steamed game must NOT veto as overreaction.
    inj_q = [_inj("USC", "Opp Star", "Questionable")]
    steamed_row = _card("g_unchanged_q", "game_ats", "away", 4.0, p=0.52)
    w_q = _watch(called_ats.name, steamed_row, read=called_ats, away="Oregon", home="USC")
    leg_q = dailypicks.score_leg(
        w_q, opener=opener, injuries=inj_q, prior_injuries=inj_q, players=opp_star
    )
    assert leg_q is not None
    assert leg_q.injury_reaction == "in line"


def test_build_singles_requires_pos_clv_dedupes_game_and_sorts_by_tipoff(tmp_path: Path) -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    called_ats = _called_read("fade poor SOS-DRB% fav ATS", 115, 65)
    refusal = _called_read("weak game favourite ATS", 60, 120)
    watches = [
        # Late game: total with +1.5 pt favorable steam (qualifies)
        _watch(
            called_under.name,
            _card("g_late", "game_total", "under", 140.5, tip="2026-12-15T02:00:00Z"),
            read=called_under,
            away="LateA",
            home="LateH",
            night=True,
        ),
        # Late game ALSO has an ATS side -> only 1 pick per game kept
        _watch(
            called_ats.name,
            _card("g_late", "game_ats", "away", 4.5, tip="2026-12-15T02:00:00Z"),
            read=called_ats,
            away="LateA",
            home="LateH",
            night=True,
        ),
        # Early game: ATS with +1.5 pt favorable steam (qualifies and should sort first)
        _watch(
            called_ats.name,
            _card("g_early", "game_ats", "away", 3.5, tip="2026-12-14T20:00:00Z"),
            read=called_ats,
            away="EarlyA",
            home="EarlyH",
            night=False,
        ),
        # Total with flat 0.0 pt steam and no sharp edge -> rejected for +CLV singles
        _watch(
            called_under.name,
            _card("g_flat", "game_total", "under", 145.0, tip="2026-12-14T21:00:00Z"),
            read=called_under,
            away="FlatA",
            home="FlatH",
        ),
        # Refusal side -> rejected
        _watch(
            refusal.name,
            _card("g_ref", "game_ats", "home", -6.0, tip="2026-12-14T22:00:00Z"),
            read=refusal,
            away="RefA",
            home="RefH",
        ),
    ]
    openers = {
        "g_late": {("game_total", "under"): 142.0, ("game_ats", "away"): 5.5},
        "g_early": {("game_ats", "away"): 5.0},
        "g_flat": {("game_total", "under"): 145.0},
        "g_ref": {("game_ats", "home"): -4.5},
    }
    rep = dailypicks.build_singles("2026-12-14", watches, openers=openers)
    assert [leg.event_id for leg in rep.legs] == ["g_early", "g_late"]
    assert rep.subject == "CBB research singles (+CLV) 2026-12-14: 2 picks"

    path = dailypicks.save_singles(rep, tmp_path)
    assert path.exists()
    loaded = dailypicks.load_singles(tmp_path, "2026-12-14")
    assert loaded is not None and [leg.event_id for leg in loaded.legs] == ["g_early", "g_late"]

    text = dailypicks.render_singles_text(rep)
    assert "Qualifying +CLV singles (tipoff order)" in text
    assert "EarlyA @ EarlyH" in text and "LateA @ LateH" in text
    assert text.index("EarlyA @ EarlyH") < text.index("LateA @ LateH")

    html = dailypicks.render_singles_html(rep)
    assert "CBB research singles (+CLV)" in html
    assert "EarlyA @ EarlyH" in html and "LateA @ LateH" in html


def test_build_singles_allows_total_with_sharp_edge_without_steam() -> None:
    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    w = _watch(
        called_under.name,
        _card("g1", "game_total", "under", 145.5, tip="2026-12-14T23:00:00Z"),
        read=called_under,
        away="A1",
        home="H1",
    )
    qs = [
        quotes.Quote("2026-12-14T16:00:00Z", "2026-12-14", "g1", "2026-12-14T23:00:00Z", "game_total", "under", "", 144.5, "circasports", -110.0, -110.0, "p1", "board"),
        quotes.Quote("2026-12-14T16:00:00Z", "2026-12-14", "g1", "2026-12-14T23:00:00Z", "game_total", "under", "", 145.5, "draftkings", -110.0, -110.0, "p1", "board"),
    ]
    rep = dailypicks.build_singles("2026-12-14", [w], openers={"g1": {("game_total", "under"): 145.5}}, day_quotes=qs)
    assert len(rep.legs) == 1
    assert rep.legs[0].sharp_edge_pts == 1.0


def test_singles_empty_report_and_cli_parser() -> None:
    from cbb_engine import cli

    rep = dailypicks.build_singles("2026-12-14", [])
    assert rep.subject == "CBB research singles (+CLV) 2026-12-14: no picks"
    assert "no qualifying +CLV single picks today" in dailypicks.render_singles_text(rep)
    assert "No qualifying +CLV single picks today." in dailypicks.render_singles_html(rep)

    args = cli.build_parser().parse_args(["singles", "--date", "2026-12-14", "--email", "--no-sync"])
    assert args.func is cli.cmd_singles
    assert args.date == "2026-12-14" and args.email is True and args.no_sync is True


def test_cmd_picks_attaches_singles_pdf(tmp_path: Path, monkeypatch) -> None:
    from cbb_engine import cli

    called_under = _called_read("Power vs mid-major: Under", 120, 60)
    row = _card("g1", "game_total", "under", 140.5, tip="2026-12-14T20:00:00Z")
    watches = [_watch(called_under.name, row, read=called_under, away="A1", home="H1")]

    monkeypatch.setenv("CBBE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ENGINE_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("CBBE_DRY_RUN", "0")

    monkeypatch.setattr(cli.ledger, "record", lambda root, sport, day: {("g1", "game_total", "under"): row})
    monkeypatch.setattr(cli, "_screen_season", lambda root, day, through=False: ([], {}, lambda d: {}))
    monkeypatch.setattr(cli, "_band_watches", lambda root, rows, today, teams, day: watches)
    monkeypatch.setattr(cli.quotes, "read_day", lambda root, sport, day: [])
    monkeypatch.setattr(cli.bands, "openers", lambda day_q: {"g1": {("game_total", "under"): 142.0}})
    monkeypatch.setattr(cli.injuries, "latest", lambda ddir, day: (None, []))
    monkeypatch.setattr(cli.player_impact, "load_as_of", lambda ddir, day: (None, []))
    monkeypatch.setattr(cli.pdf, "render_pdf", lambda html: b"%PDF-1.4\n" + html.encode("utf-8")[:32])

    sent_calls: list[dict] = []

    def _fake_send(cfg, *, subject, text, paths=None, to=None):
        sent_calls.append({"subject": subject, "text": text, "paths": dict(paths or {}), "to": to})
        return to or "test@example.com"

    monkeypatch.setattr(cli.email, "send", _fake_send)
    monkeypatch.setattr(cli, "load_config", lambda: object())

    # Pre-seed a stale pre-card PDF to verify cmd_picks refreshes it from the current slate.
    stale_dir = tmp_path / "data" / "singles"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "CBB_Singles_2026-12-14.pdf").write_bytes(b"STALE")

    args = cli.build_parser().parse_args(["picks", "--date", "2026-12-14", "--email", "--no-sync"])
    assert cli.cmd_picks(args) == 0
    assert len(sent_calls) == 1
    singles_pdf = sent_calls[0]["paths"].get("singles_pdf")
    assert singles_pdf is not None
    assert singles_pdf.name == "CBB_Singles_2026-12-14.pdf"
    assert singles_pdf.exists()
    assert singles_pdf.read_bytes().startswith(b"%PDF-1.4\n")
    assert (tmp_path / "data" / "singles" / "2026-12-14.json").exists()
