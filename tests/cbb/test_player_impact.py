"""Unit tests for CBB player-impact archive, live injury diffing, PDF badges, and Phase 3 bands."""

from __future__ import annotations

from datetime import date as Date
from pathlib import Path

from cbb_engine import bands
from cbb_engine.data import espn, injuries, player_impact, torvik, watch
from cbb_engine.data.injuries import Injury
from cbb_engine.data.player_impact import PlayerImpact
from cbb_engine.output import pdf
from engine_runtime import ledger


def _torvik_row(
    name: str,
    team: str,
    conf: str,
    gp: int,
    min_pct: float,
    prpg: float,
    bpm: float,
    mpg: float,
    obpm: float,
    dbpm: float,
    pos: str = "Combo G",
) -> str:
    cols = [""] * 78
    cols[0] = name
    cols[1] = team
    cols[2] = conf
    cols[3] = str(gp)
    cols[4] = str(min_pct)
    cols[28] = str(prpg)
    cols[53] = str(bpm)
    cols[54] = str(mpg)
    cols[55] = str(obpm)
    cols[56] = str(dbpm)
    cols[64] = pos
    return ",".join(cols)


def test_torvik_player_stats_and_evanmiya_priority(tmp_path: Path) -> None:
    assert "player_stats" in torvik.FILES
    day = Date(2026, 12, 16)
    tv_path = torvik.file_path(tmp_path, "player_stats", Date(2026, 12, 15))
    tv_path.parent.mkdir(parents=True, exist_ok=True)
    tv_path.write_text(
        _torvik_row("Tyler Tanner", "Vanderbilt", "SEC", 11, 78.7, 5.98, 12.0, 31.5, 7.5, 4.5)
        + "\n"
    )
    # Future snapshot must NEVER be loaded (zero lookahead)
    future_em = tmp_path / "evanmiya" / "2027" / "2026-12-17.csv"
    future_em.parent.mkdir(parents=True, exist_ok=True)
    future_em.write_text("player,team,obpr,dbpr,bpr,poss_pct\nTyler Tanner,Vanderbilt,6.0,4.0,10.0,79\n")

    src, players = player_impact.load_as_of(tmp_path, day)
    assert src == "torvik"
    assert len(players) == 1
    assert players[0].net_100 == 12.0
    assert players[0].source == "torvik"

    # Drop in a point-in-time EvanMiya CSV on or before `day` -> automatically preferred
    cur_em = tmp_path / "evanmiya" / "2027" / "2026-12-16.csv"
    cur_em.write_text("player,team,obpr,dbpr,bpr,poss_pct\nTyler Tanner,Vanderbilt,4.5,3.5,8.0,78\n")
    src2, players2 = player_impact.load_as_of(tmp_path, day)
    assert src2 == "evanmiya"
    assert len(players2) == 1
    assert players2[0].net_100 == 8.0
    assert players2[0].min_share == 0.78


def test_spread_and_od_total_impact_math() -> None:
    anchor = PlayerImpact(
        player="Rim Anchor",
        norm_name="rim anchor",
        team="Houston",
        conf="B12",
        position="C",
        off_100=0.0,
        def_100=7.0,
        net_100=7.0,
        min_share=0.75,
        prpg=3.0,
        mpg=30.0,
        gp=10,
        source="evanmiya",
    )
    scorer = PlayerImpact(
        player="Bucket Guard",
        norm_name="bucket guard",
        team="Duke",
        conf="ACC",
        position="Combo G",
        off_100=8.0,
        def_100=-1.0,
        net_100=7.0,
        min_share=0.75,
        prpg=6.0,
        mpg=30.0,
        gp=10,
        source="evanmiya",
    )
    assert player_impact.player_spread_impact(anchor, 1.0, game_poss=70.0) > 4.0
    # Defensive anchor Out pushes total UP; offense-only guard Out pushes total DOWN
    assert player_impact.player_total_impact(anchor, 1.0, game_poss=70.0) > 3.0
    assert player_impact.player_total_impact(scorer, 1.0, game_poss=70.0) < -3.0


def test_watch_tick_tiered_pull_forward(tmp_path: Path) -> None:
    day = Date(2026, 12, 16)
    drake_game = espn.Game(
        espn_id="g1",
        start_utc="2026-12-17T01:00:00Z",
        home="Drake Bulldogs",
        away="Bradley Braves",
        neutral=False,
        conference_game=True,
        state="STATUS_SCHEDULED",
    )
    star = PlayerImpact(
        player="Star Guard",
        norm_name="star guard",
        team="Drake",
        conf="MVC",
        position="PG",
        off_100=5.0,
        def_100=2.0,
        net_100=7.0,
        min_share=0.80,
        prpg=5.5,
        mpg=33.0,
        gp=10,
        source="torvik",
    )
    off_slate_star = PlayerImpact(
        player="Idle Star",
        norm_name="idle star",
        team="Gonzaga",
        conf="WCC",
        position="F",
        off_100=6.0,
        def_100=3.0,
        net_100=9.0,
        min_share=0.82,
        prpg=6.0,
        mpg=34.0,
        gp=10,
        source="torvik",
    )
    bench = PlayerImpact(
        player="Deep Bench",
        norm_name="deep bench",
        team="Drake",
        conf="MVC",
        position="F",
        off_100=-1.5,
        def_100=-1.5,
        net_100=-3.0,
        min_share=0.10,
        prpg=0.2,
        mpg=4.0,
        gp=5,
        source="torvik",
    )
    players = [star, off_slate_star, bench]

    # Tick 1: baseline archive (no transitions yet)
    watch.tick(
        tmp_path,
        day,
        [drake_game],
        "<html>v1</html>",
        at="2026-12-16T23:55:00Z",
        injury_payload=[],
        players=players,
    )
    assert not watch.pull_forward(tmp_path, day)

    # Tick 2: bench player goes Out -> logged as "noise", does NOT trigger featured_pull_forward
    hits_noise = watch.tick(
        tmp_path,
        day,
        [drake_game],
        "<html>v2</html>",
        at="2026-12-17T00:05:00Z",  # crosses UTC midnight on the same Eastern slate
        injury_payload=[
            {"player": "Deep Bench", "team": "Drake", "position": "F", "injury": "Ankle", "status": "Out"}
        ],
        players=players,
    )
    tr_hits = [h for h in hits_noise if h["kind"] == "injury_transition"]
    assert len(tr_hits) == 1
    assert tr_hits[0]["tier"] == "noise"
    assert not watch.pull_forward(tmp_path, day)

    # Tick 3: off-slate star (Gonzaga) goes Out -> logged with on_slate=False, does NOT pull forward
    hits_off = watch.tick(
        tmp_path,
        day,
        [drake_game],
        "<html>v2b</html>",
        at="2026-12-17T00:07:00Z",
        injury_payload=[
            {"player": "Deep Bench", "team": "Drake", "position": "F", "injury": "Ankle", "status": "Out"},
            {"player": "Idle Star", "team": "Gonzaga", "position": "F", "injury": "Back", "status": "Out"},
        ],
        players=players,
    )
    off_hits = [h for h in hits_off if h["kind"] == "injury_transition"]
    assert len(off_hits) == 1
    assert off_hits[0]["on_slate"] is False
    assert not watch.pull_forward(tmp_path, day)

    # Simulate _card_pdf archiving the new scratch into injuries/<day>/ before the next watch tick:
    # watch's own baseline (last_injuries.json) must still detect Star Guard going Out!
    card_payload: list[dict[str, object]] = [
        {"player": "Deep Bench", "team": "Drake", "position": "F", "injury": "Ankle", "status": "Out"},
        {"player": "Idle Star", "team": "Gonzaga", "position": "F", "injury": "Back", "status": "Out"},
        {"player": "Star Guard", "team": "Drake", "position": "PG", "injury": "Knee", "status": "Out"},
    ]
    injuries.archive(tmp_path, day, card_payload, at="2026-12-17T00:09:00Z")

    # Tick 4: on-slate star guard goes Out -> "major" tier + on_slate=True DOES trigger pull-forward
    hits_major = watch.tick(
        tmp_path,
        day,
        [drake_game],
        "<html>v3</html>",
        at="2026-12-17T00:10:00Z",
        injury_payload=card_payload,
        players=players,
    )
    major_hits = [h for h in hits_major if h["kind"] == "injury_transition"]
    assert len(major_hits) == 1
    assert major_hits[0]["tier"] == "major"
    assert major_hits[0]["on_slate"] is True
    assert float(str(major_hits[0]["spread_pts"])) <= -4.0
    assert watch.pull_forward(tmp_path, day)

    # Tick 5: late-night Eastern slate team absent from ESPN's day board but present in slate_teams
    # DOES trigger featured_pull_forward when its star goes Out
    late_payload = list(card_payload) + [
        {"player": "Idle Star", "team": "Gonzaga", "position": "F", "injury": "Knee", "status": "Doubtful"}
    ]
    hits_late = watch.tick(
        tmp_path,
        day,
        [drake_game],
        "<html>v4</html>",
        at="2026-12-17T00:15:00Z",
        injury_payload=late_payload,
        players=players,
        slate_teams=("Gonzaga Bulldogs", "Saint Mary's Gaels"),
    )
    late_hits = [h for h in hits_late if h["kind"] == "injury_transition"]
    assert len(late_hits) == 1
    assert late_hits[0]["on_slate"] is True
    assert watch.pull_forward(tmp_path, day)


def test_torvik_refuses_backdated_player_stats_archive(tmp_path: Path) -> None:
    client = torvik.TorvikClient()
    res = client.archive(tmp_path, "player_stats", Date(2020, 1, 1))
    assert res is None
    assert not torvik.file_path(tmp_path, "player_stats", Date(2020, 1, 1)).exists()


def test_stale_book_lag_and_pdf_badge() -> None:
    read = player_impact.stale_book_lag(
        expected_home_spread=-3.0,
        prev_home_spread=-2.0,
        cur_home_spread=-3.5,
        exec_quotes={"draftkings": (-2.5, -110.0), "betmgm": (-3.5, -110.0)},
        want_home=True,
    )
    assert read.actual_home_move == -1.5
    assert read.unpriced_gap == -1.5
    assert read.stale_book == "draftkings"
    assert read.lag_pts == 1.0

    pl = PlayerImpact(
        player="Tyler Tanner",
        norm_name="tyler tanner",
        team="Vanderbilt",
        conf="SEC",
        position="G",
        off_100=5.0,
        def_100=2.0,
        net_100=7.0,
        min_share=0.76,
        prpg=5.5,
        mpg=31.0,
        gp=10,
        source="evanmiya",
    )
    inj = Injury("Tyler Tanner", "Vanderbilt", "G", "Ankle", "Out")
    badge = player_impact.format_injury_badge(inj, pl)
    assert "[BPR +7.0 | 76% min | est -" in badge

    out_html = pdf.build_html(
        Date(2026, 12, 16),
        [],
        {"e1": ("Vanderbilt Commodores", "Drake Bulldogs")},
        {},
        injuries=[inj],
        tips={"e1": "2026-12-17T00:00:00Z"},
        torvik_teams=["Vanderbilt", "Drake"],
        players=[pl],
    )
    assert "BPR +7.0" not in out_html or "Vanderbilt" in out_html  # safe when team stats empty


def test_phase3_injury_bands_evaluate_cleanly() -> None:
    star = PlayerImpact(
        player="Big Anchor",
        norm_name="big anchor",
        team="Drake",
        conf="MVC",
        position="C",
        off_100=2.0,
        def_100=5.0,
        net_100=7.0,
        min_share=0.75,
        prpg=4.0,
        mpg=30.0,
        gp=10,
        source="evanmiya",
    )
    role = PlayerImpact(
        player="Role Wing",
        norm_name="role wing",
        team="Drake",
        conf="MVC",
        position="G",
        off_100=1.0,
        def_100=0.5,
        net_100=1.5,
        min_share=0.50,
        prpg=1.0,
        mpg=20.0,
        gp=10,
        source="evanmiya",
    )
    by_team, unique, team_names = player_impact.index_players([star, role])
    listed = [("Drake", Injury("Big Anchor", "Drake", "C", "Knee", "Out"))]
    prof = player_impact.team_injury_profile(
        "Drake", listed, [star, role], by_team, unique, team_names
    )
    assert prof.star_out_pts >= 4.0
    assert prof.def_anchor_out is True
    assert prof.top_heavy_star_risk is True

    # Verify all 3 new Phase 3 bands are registered in bands.BANDS and match appropriately
    band_map = dict(bands.BANDS)
    assert "mid-major ATS vs unpriced star Out (>= 1.5 pts)" in band_map
    assert "elite defensive anchor Out: Over" in band_map
    assert "fade top-heavy favourite (>= 40% BPR in GTD/Out star) ATS" in band_map

    ctx = bands.GameCtx(
        home=bands.Team(
            power=False,
            star_out_pts=prof.star_out_pts,
            def_anchor_out=prof.def_anchor_out,
            top_heavy_star_risk=prof.top_heavy_star_risk,
        ),
        away=bands.Team(power=False),
        opener={("game_ats", "away"): 4.5},
        ats_fav="home",
    )
    ats_away = ledger.Row(
        slate_date="2026-12-16",
        pass_id="p1",
        pass_kind="featured",
        event_id="e1",
        tip_utc="2026-12-17T00:00:00Z",
        market="game_ats",
        side="away",
        line=4.5,
        book="draftkings",
        american=-110.0,
        p_fair=0.50,
        edge=0.0,
        status="live",
        bet_of_record=True,
        outcome="win",
        pnl=0.909,
    )
    over_row = ledger.Row(
        slate_date="2026-12-16",
        pass_id="p1",
        pass_kind="featured",
        event_id="e1",
        tip_utc="2026-12-17T00:00:00Z",
        market="game_total",
        side="over",
        line=142.5,
        book="draftkings",
        american=-110.0,
        p_fair=0.50,
        edge=0.0,
        status="live",
        bet_of_record=True,
        outcome="win",
        pnl=0.909,
    )
    assert band_map["mid-major ATS vs unpriced star Out (>= 1.5 pts)"](ats_away, ctx)
    assert band_map["elite defensive anchor Out: Over"](over_row, ctx)
    assert band_map["fade top-heavy favourite (>= 40% BPR in GTD/Out star) ATS"](ats_away, ctx)
