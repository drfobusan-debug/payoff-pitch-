from __future__ import annotations

from datetime import date as Date
from pathlib import Path

from nba_engine import alarm, clv_picks
from nba_engine.audit import ledger, props
from nba_engine.data import boxes, capture, darko
from nba_engine.schemas import GameResult, PlayerLine


def _sample_darko_players(asof: str = "2026-12-15") -> list[darko.DarkoPlayer]:
    return [
        darko.DarkoPlayer(
            asof_date=asof,
            nba_id=1,
            player="Nikola Jokic",
            norm_name="nikola jokic",
            team="DEN",
            position="C",
            dpm=6.5,
            o_dpm=4.5,
            d_dpm=2.0,
            x_minutes=36.0,
            x_pace=100.0,
            x_pts_100=34.0,
            x_ast_100=12.0,
            season_games=20,
        ),
        darko.DarkoPlayer(
            asof_date=asof,
            nba_id=2,
            player="Rudy Gobert",
            norm_name="rudy gobert",
            team="MIN",
            position="C",
            dpm=3.0,
            o_dpm=-0.5,
            d_dpm=3.5,
            x_minutes=34.0,
            x_pace=100.0,
            x_pts_100=16.0,
            x_ast_100=2.0,
            season_games=20,
        ),
        darko.DarkoPlayer(
            asof_date=asof,
            nba_id=3,
            player="Jamal Murray",
            norm_name="jamal murray",
            team="DEN",
            position="G",
            dpm=2.2,
            o_dpm=2.4,
            d_dpm=-0.2,
            x_minutes=34.0,
            x_pace=100.0,
            x_pts_100=30.0,
            x_ast_100=9.0,
            season_games=20,
        ),
        darko.DarkoPlayer(
            asof_date=asof,
            nba_id=4,
            player="Bench Guard",
            norm_name="bench guard",
            team="DEN",
            position="G",
            dpm=-0.5,
            o_dpm=-0.2,
            d_dpm=-0.3,
            x_minutes=20.0,
            x_pace=98.0,
            x_pts_100=18.0,
            x_ast_100=4.0,
            season_games=18,
        ),
    ]


def _quote(
    *,
    eid: str = "ev1",
    matchup: str = "MIN @ DEN",
    market: str = "game_ats",
    side: str = "DEN",
    book: str = "circasports",
    line: float = -4.0,
    american: float = -110.0,
    opposite: float | None = -110.0,
    entity: str = "",
    captured_at: str = "2026-12-16T18:00:00Z",
) -> capture.QuoteRow:
    return capture.QuoteRow(
        captured_at=captured_at,
        game_date="2026-12-16",
        event_id=eid,
        matchup=matchup,
        market=market,
        side=side,
        entity=entity,
        line=line,
        book=book,
        american=american,
        opposite_american=opposite,
    )


def test_parse_payload_and_snapshot_roundtrip(tmp_path: Path) -> None:
    payload = {
        "nodes": [
            None,
            {
                "data": [
                    {"players": 1, "ratingsThrough": 2},
                    {"keys": 3, "values": 4},
                    "2026-12-15",
                    [5, 6, 7, 8, 9, 10, 11, 12],
                    [13, 14, 15, 16, 17, 18, 19, 20],
                    "nba_id",
                    "player_name",
                    "team_name",
                    "dpm",
                    "o_dpm",
                    "d_dpm",
                    "x_minutes",
                    "x_pace",
                    [21],
                    [22],
                    [23],
                    [24],
                    [25],
                    [26],
                    [27],
                    [28],
                    203999,
                    "Nikola Jokic",
                    "Denver Nuggets",
                    6.58,
                    4.44,
                    2.14,
                    35.5,
                    100.2,
                ]
            },
        ]
    }
    asof, players = darko.parse_darko_payload(payload)
    assert asof == "2026-12-15"
    assert len(players) == 1
    assert players[0].team == "DEN"
    assert players[0].norm_name == "nikola jokic"

    day = Date(2026, 12, 15)
    written = darko.write_snapshot(tmp_path, day, players)
    assert written is not None and written.exists()
    loaded = darko.read_snapshot(written)
    assert loaded == players
    # Strictly prior check for 2026-12-16 finds 2026-12-15; for 2026-12-15 inclusive=False finds none
    assert darko.latest_snapshot_before(tmp_path, Date(2026, 12, 16), inclusive=False) == players
    assert darko.latest_snapshot_before(tmp_path, Date(2026, 12, 15), inclusive=False) == []


def test_injury_delta_odpm_ddpm_total_direction_and_stale_book_alert(tmp_path: Path) -> None:
    players = _sample_darko_players()
    # Losing Rudy Gobert (high D-DPM +3.5, low O-DPM -0.5) pushes game total UP!
    active = [
        darko.ActiveInjury(
            team="MIN",
            player="Gobert, Rudy",
            norm_name=darko.normalize_injury_name("Gobert, Rudy"),
            status="Out",
            source="official",
        )
    ]
    delta = darko.game_injury_delta("MIN", "DEN", players, active)
    assert delta.away_out_pts > 2.5
    assert delta.net_home_swing > 2.5  # favors DEN
    assert delta.net_total_swing > 1.5  # defensive anchor out -> Over lean

    # Alert impact with DK lagging consensus by +1.0 pt toward DEN
    board = [
        _quote(book="circasports", side="DEN", line=-6.0),
        _quote(book="lowvig", side="DEN", line=-6.0),
        _quote(book="draftkings", side="DEN", line=-5.0, american=-110.0),
    ]
    imp = darko.alert_impact(
        detected_at="2026-12-16T18:05:00Z",
        game_date="2026-12-16",
        event_id="ev1",
        matchup="MIN @ DEN",
        detail="MIN Rudy Gobert: Questionable -> Out",
        before="Questionable",
        after="Out",
        players=players,
        prev_home_spread=-4.5,
        cur_rows=board,
    )
    assert imp is not None
    assert imp.expected_spread < -1.5  # home spread should drop (more negative)
    assert imp.stale_book == "draftkings"
    assert imp.lag_pts == 1.0

    # Sidecar archive stays separate from alarm.read_alerts
    day = Date(2026, 12, 16)
    p = alarm.write_impacts([imp], tmp_path, day, "2026-12-16T18:05:00Z")
    assert p is not None and p.name.startswith("darko_")
    assert alarm.read_alerts(tmp_path, day) == []
    assert len(alarm.read_impacts(tmp_path, day)) == 1


def test_clv_picks_darko_layoff_and_confirm_and_audit_split(tmp_path: Path) -> None:
    players = _sample_darko_players()
    # Jokic Out on DEN -> ATS pick on DEN is LAY OFF, and Murray PRA Under is LAY OFF (teammate usage vacuum)
    active = [
        darko.ActiveInjury(
            team="DEN",
            player="Jokic, Nikola",
            norm_name="nikola jokic",
            status="Out",
            source="official",
        )
    ]
    rows = [
        # Game ATS: DEN -3.0 at DK vs -4.0 sharp -> +1.0 pt edge, but Jokic Out => LAY OFF
        _quote(book="circasports", side="DEN", line=-4.0),
        _quote(book="lowvig", side="DEN", line=-4.0),
        _quote(book="draftkings", side="DEN", line=-3.0, american=-110.0),
        # Prop PRA Under on Jamal Murray (same team as Out Jokic => LAY OFF usage vacuum)
        _quote(
            market="pl_pra",
            side="under",
            entity="Jamal Murray",
            book="circasports",
            line=32.5,
            american=-110.0,
            opposite=-110.0,
        ),
        _quote(
            market="pl_pra",
            side="under",
            entity="Jamal Murray",
            book="lowvig",
            line=32.5,
            american=-110.0,
            opposite=-110.0,
        ),
        _quote(
            market="pl_pra",
            side="under",
            entity="Jamal Murray",
            book="draftkings",
            line=33.5,
            american=-110.0,
            opposite=-110.0,
        ),
        # Clean prop PRA Under on Rudy Gobert vs a team with no Out defensive anchor
        _quote(
            eid="ev2",
            matchup="MIN @ BOS",
            market="pl_pra",
            side="under",
            entity="Rudy Gobert",
            book="circasports",
            line=26.5,
            american=-110.0,
            opposite=-110.0,
        ),
        _quote(
            eid="ev2",
            matchup="MIN @ BOS",
            market="pl_pra",
            side="under",
            entity="Rudy Gobert",
            book="lowvig",
            line=26.5,
            american=-110.0,
            opposite=-110.0,
        ),
        _quote(
            eid="ev2",
            matchup="MIN @ BOS",
            market="pl_pra",
            side="under",
            entity="Rudy Gobert",
            book="draftkings",
            line=27.5,
            american=-110.0,
            opposite=-110.0,
        ),
    ]
    report = clv_picks.scan_day(
        "2026-12-16",
        rows,
        darko_players=players,
        active_injuries=active,
    )
    by_lbl = {p.label: p for p in report.picks}
    assert by_lbl["DEN -3"].darko_verdict == "layoff"
    assert by_lbl["Jamal Murray PRA Under 33.5"].darko_verdict == "layoff"
    assert by_lbl["Rudy Gobert PRA Under 27.5"].darko_verdict == "confirm"

    html_out = clv_picks.render_scan_html(report)
    assert "Laid Off / Caution" in html_out
    assert "CONFIRM" in html_out

    # Save, write final scores, and audit DARKO Clean vs Laid Off splits
    clv_picks.save_report(report, tmp_path)
    boxes.write_results(
        tmp_path,
        Date(2026, 12, 16),
        [
            GameResult(
                game_date=Date(2026, 12, 16),
                espn_id="e1",
                away="MIN",
                home="DEN",
                state="STATUS_FINAL",
                away_q=(30, 30, 25, 30),
                home_q=(25, 25, 25, 30),
                players=(
                    PlayerLine(
                        espn_id="p3",
                        name="Jamal Murray",
                        team="DEN",
                        minutes=38,
                        points=28,
                        rebounds=6,
                        assists=8,
                        threes=4,
                    ),
                ),
            ),
            GameResult(
                game_date=Date(2026, 12, 16),
                espn_id="e2",
                away="MIN",
                home="BOS",
                state="STATUS_FINAL",
                away_q=(25, 25, 25, 25),
                home_q=(28, 28, 25, 25),
                players=(
                    PlayerLine(
                        espn_id="p2",
                        name="Rudy Gobert",
                        team="MIN",
                        minutes=32,
                        points=12,
                        rebounds=11,
                        assists=1,
                        threes=0,
                    ),
                ),
            ),
        ],
    )
    audit = clv_picks.audit_picks(tmp_path, as_of=Date(2026, 12, 17))
    assert audit.darko_clean_summary.wins == 1
    assert audit.darko_clean_summary.losses == 0
    assert audit.darko_layoff_summary.wins == 0
    assert audit.darko_layoff_summary.losses == 2


def test_props_darko_pra_bands_splits_discovery_and_forward_oos(tmp_path: Path) -> None:
    players = _sample_darko_players(asof="2026-12-14")
    darko.write_snapshot(tmp_path, Date(2026, 12, 14), players)
    darko.write_snapshot(tmp_path, Date(2026, 12, 15), players)

    def _lrow(sdate: str, side: str, pnl: float) -> ledger.LedgerRow:
        return ledger.LedgerRow(
            slate_date=sdate,
            tip_utc=f"{sdate}T23:00:00Z",
            event_id=f"ev_{sdate}",
            espn_id="",
            matchup="MIN @ DEN",
            market="pl_pra",
            ot_rule="inc_ot",
            side=side,
            entity="Bench Guard",
            line=16.5,
            book="draftkings",
            american=-110.0,
            opposite_american=-110.0,
            exec_books=2,
            exec_prices="draftkings:-110",
            books=4,
            paired_books=4,
            fair=0.5,
            model_prob=None,
            edge=None,
            ev=None,
            tier="Pass",
            gates="no_model",
            priced_at=f"{sdate}T18:00:00Z",
            pass_tag="am",
            versions="",
            outcome="win" if pnl > 0 else "loss",
            pnl=pnl,
            close_fair=0.53,
            clv=0.03,
            close_captured_at=f"{sdate}T22:50:00Z",
        )

    lrows = [
        _lrow("2026-12-15", "over", -1.0),
        _lrow("2026-12-15", "under", 0.909),
        _lrow("2026-12-16", "over", -1.0),
        _lrow("2026-12-16", "under", 0.909),
    ]
    sections = props.darko_pra_bands(lrows, tmp_path, oos_start="2026-12-16")
    assert len(sections) == 2
    assert "discovery" in sections[0][0]
    assert "forward OOS" in sections[1][0]
    # Bench Guard has x_minutes=20 (< 26) and xPA ~ 9.0 / 16.5 = 0.54 (< 0.72) and CLV=+3%
    for _, bands in sections:
        by_name = {b.name: b for b in bands}
        assert by_name["PRA Under | xPA/Line<.72"].n == 1
        assert by_name["PRA Under | xMin < 26"].n == 1
        assert by_name["PRA Under | CLV+2 & DK"].n == 1


def test_darko_gauge_flags_fake_value_when_line_move_matches_star_out() -> None:
    players = _sample_darko_players()
    # Nikola Jokic (DEN, home) Out -> ~5.6 pts impact; spread moved +3.5 against DEN (-5.0 -> -1.5)
    active = [darko.ActiveInjury("DEN", "Nikola Jokic", "nikola jokic", "Out", "official")]
    gauge = darko.assess_game_filter("MIN", "DEN", players, active, spread_move=3.5)
    assert darko.FLAG_FAKE_VALUE in gauge.flags
    assert darko.FLAG_OVERREACTION not in gauge.flags
    assert "FAKE VALUE (DEN)" in gauge.summary_line()
    # Betting depleted DEN should lay off; betting MIN should not be laid off by FAKE_VALUE
    v_den, _ = darko.evaluate_game_pick("game_ats", "DEN", "MIN", "DEN", gauge.delta, gauge=gauge)
    v_min, _ = darko.evaluate_game_pick("game_ats", "MIN", "MIN", "DEN", gauge.delta, gauge=gauge)
    assert v_den == "layoff"
    assert v_min == "confirm"


def test_darko_gauge_flags_overreaction_when_move_exceeds_low_darko_out() -> None:
    players = [
        darko.DarkoPlayer(
            asof_date="2026-12-16",
            nba_id=10,
            player="Big Name Roleplayer",
            norm_name="big name roleplayer",
            team="DEN",
            position="G",
            dpm=-0.5,  # only +1.0 above replacement -> ~0.5 pts impact at 24 min
            o_dpm=-0.2,
            d_dpm=-0.3,
            x_minutes=24.0,
            x_pace=100.0,
            x_pts_100=18.0,
            x_ast_100=4.0,
            season_games=20,
        )
    ]
    active = [
        darko.ActiveInjury("DEN", "Big Name Roleplayer", "big name roleplayer", "Out", "official")
    ]
    # Spread moved +2.5 against DEN when DARKO impact is only ~0.5 pts
    gauge = darko.assess_game_filter("MIN", "DEN", players, active, spread_move=2.5)
    assert darko.FLAG_OVERREACTION in gauge.flags
    assert darko.FLAG_FAKE_VALUE not in gauge.flags
    assert "OVERREACTION (DEN)" in gauge.summary_line()
    # Chasing steam on MIN should lay off; fading the overreaction on DEN is not laid off
    v_chase, note = darko.evaluate_game_pick(
        "game_ats", "MIN", "MIN", "DEN", gauge.delta, gauge=gauge
    )
    v_fade, _ = darko.evaluate_game_pick(
        "game_ats", "DEN", "MIN", "DEN", gauge.delta, gauge=gauge
    )
    assert v_chase == "layoff"
    assert "OVERREACTION" in note
    assert v_fade != "layoff"


def test_darko_gauge_flags_multi_starter_gtd_uncertainty() -> None:
    names = ("Starter One", "Starter Two", "Starter Three")
    players = [
        darko.DarkoPlayer(
            asof_date="2026-12-16",
            nba_id=100 + i,
            player=name,
            norm_name=name.lower(),
            team="DEN" if i < 2 else "MIN",
            position="F",
            dpm=0.3,  # +1.8 above rep -> ~1.13 pts at 30 min (each < 1.5, sum ~3.4 >= 3.0)
            o_dpm=0.2,
            d_dpm=0.1,
            x_minutes=30.0,
            x_pace=100.0,
            x_pts_100=18.0,
            x_ast_100=4.0,
            season_games=20,
        )
        for i, name in enumerate(names)
    ]
    active = [
        darko.ActiveInjury(p.team, p.player, p.norm_name, "Questionable", "official")
        for p in players
    ]
    gauge = darko.assess_game_filter("MIN", "DEN", players, active, spread_move=0.0)
    assert darko.FLAG_UNCERTAINTY in gauge.flags
    assert gauge.gtd_uncertainty_pts >= 3.0
    v_ats, _ = darko.evaluate_game_pick("game_ats", "DEN", "MIN", "DEN", gauge.delta, gauge=gauge)
    v_tot, _ = darko.evaluate_game_pick("game_total", "over", "MIN", "DEN", gauge.delta, gauge=gauge)
    assert v_ats == "layoff"
    assert v_tot == "layoff"


def test_darko_gauge_clean_when_no_injuries_even_with_spread_move() -> None:
    players = _sample_darko_players()
    gauge = darko.assess_game_filter("MIN", "DEN", players, [], spread_move=2.5)
    assert not gauge.flagged
    assert gauge.badge_text() == "CLEAN"


def test_card_renders_darko_do_not_bet_filter_in_html_and_text() -> None:
    from nba_engine.output import card as nba_card
    from nba_engine.output.context import GameContext

    players = _sample_darko_players()
    active = [darko.ActiveInjury("DEN", "Nikola Jokic", "nikola jokic", "Out", "official")]
    gauge = darko.assess_game_filter("MIN", "DEN", players, active, spread_move=3.5)
    row = ledger.LedgerRow(
        slate_date="2026-12-16",
        tip_utc="2026-12-17T02:00:00Z",
        event_id="ev1",
        espn_id="",
        matchup="MIN @ DEN",
        market="game_ats",
        ot_rule="inc_ot",
        side="DEN",
        entity="",
        line=-1.5,
        book="draftkings",
        american=-110.0,
        opposite_american=-110.0,
        exec_books=2,
        exec_prices="draftkings:-110",
        books=4,
        paired_books=4,
        fair=0.5,
        model_prob=None,
        edge=None,
        ev=None,
        tier="Pass",
        gates="no_model",
        priced_at="2026-12-16T18:00:00Z",
        pass_tag="am",
        versions="",
    )
    sc = nba_card.build_card([row], day=Date(2026, 12, 16), context={"ev1": GameContext(darko=gauge)})
    html_out = nba_card.render_html(sc)
    text_out = nba_card.render_text(sc)
    assert "DARKO Do-Not-Bet Filter" in html_out
    assert "FAKE VALUE" in html_out
    assert "DARKO filter" in html_out
    assert "DARKO Do-Not-Bet Filter (1 flagged):" in text_out
    assert "FAKE VALUE" in text_out


def test_clv_picks_surfaces_darko_slate_flags_and_round_trips(tmp_path: Path) -> None:
    players = _sample_darko_players()
    active = [darko.ActiveInjury("DEN", "Nikola Jokic", "nikola jokic", "Out", "official")]
    # Open DEN -5.0 -> Current DEN -1.5 (+3.5 move matching Jokic Out)
    rows = [
        _quote(eid="ev1", matchup="MIN @ DEN", market="game_ats", side="DEN", book="circasports", line=-5.0, captured_at="2026-12-16T14:00:00Z"),
        _quote(eid="ev1", matchup="MIN @ DEN", market="game_ats", side="DEN", book="lowvig", line=-5.0, captured_at="2026-12-16T14:00:00Z"),
        _quote(eid="ev1", matchup="MIN @ DEN", market="game_ats", side="DEN", book="circasports", line=-1.5, captured_at="2026-12-16T19:00:00Z"),
        _quote(eid="ev1", matchup="MIN @ DEN", market="game_ats", side="DEN", book="lowvig", line=-1.5, captured_at="2026-12-16T19:00:00Z"),
        _quote(eid="ev1", matchup="MIN @ DEN", market="game_ats", side="DEN", book="draftkings", line=-0.5, captured_at="2026-12-16T19:00:00Z"),
    ]
    report = clv_picks.scan_day(
        "2026-12-16",
        rows,
        darko_players=players,
        active_injuries=active,
    )
    assert len(report.darko_flags) == 1
    assert report.darko_flags[0].badge == "FAKE VALUE"
    saved = clv_picks.save_report(report, tmp_path)
    loaded = clv_picks.load_report(saved)
    assert loaded.darko_flags == report.darko_flags
    assert "DARKO Do-Not-Bet Slate Filter" in clv_picks.render_scan_html(loaded)
    assert "DARKO Do-Not-Bet Slate Filter" in clv_picks.render_scan_text(loaded)


def test_load_active_injuries_fresh_only_excludes_prior_out(tmp_path: Path) -> None:
    from nba_engine.data import espn_injuries

    prev_day = Date(2026, 12, 20)
    day = Date(2026, 12, 21)

    prev_rows = [
        espn_injuries.FeedRow("MIN", "Anthony Edwards", "1", "Out", "2026-10-29T18:33Z", "knee"),
        espn_injuries.FeedRow("MIN", "Bones Hyland", "2", "Day-To-Day", "2026-12-20T18:00Z", "ankle"),
        espn_injuries.FeedRow("DEN", "Jamal Murray", "3", "Questionable", "2026-12-20T19:00Z", "hamstring"),
    ]
    espn_injuries.write_feed(prev_rows, tmp_path, prev_day, "2026-12-20T23:00:00Z")

    cur_rows = [
        # Already Out yesterday (even with a refreshed comment timestamp) -> stale
        espn_injuries.FeedRow("MIN", "Anthony Edwards", "1", "Out", "2026-12-21T16:00Z", "ruled out Mon"),
        # Upgraded from Day-To-Day yesterday to Out today -> fresh scratch
        espn_injuries.FeedRow("MIN", "Bones Hyland", "2", "Out", "2026-12-21T18:30Z", "ruled out Mon"),
        # Unresolved GTD status -> always kept
        espn_injuries.FeedRow("DEN", "Jamal Murray", "3", "Questionable", "2026-12-21T17:00Z", "hamstring"),
        # Newly Out today (not on yesterday's report) -> fresh scratch
        espn_injuries.FeedRow("SAS", "Victor Wembanyama", "4", "Out", "2026-12-21T18:00Z", "rest"),
    ]
    espn_injuries.write_feed(cur_rows, tmp_path, day, "2026-12-21T20:00:00Z")

    fresh = darko.load_active_injuries(tmp_path, day)
    assert {(r.team, r.player, r.status) for r in fresh} == {
        ("MIN", "Bones Hyland", "Out"),
        ("DEN", "Jamal Murray", "Questionable"),
        ("SAS", "Victor Wembanyama", "Out"),
    }

    all_rows = darko.load_active_injuries(tmp_path, day, fresh_only=False)
    assert {r.player for r in all_rows} == {
        "Anthony Edwards",
        "Bones Hyland",
        "Jamal Murray",
        "Victor Wembanyama",
    }


def test_load_active_injuries_fresh_only_falls_back_to_espn_updated_without_prior_archive(
    tmp_path: Path,
) -> None:
    from nba_engine.data import espn_injuries

    day = Date(2026, 12, 21)
    cur_rows = [
        espn_injuries.FeedRow("MIN", "Anthony Edwards", "1", "Out", "2026-10-29T18:33Z", "knee"),
        espn_injuries.FeedRow("SAS", "Victor Wembanyama", "4", "Out", "2026-12-21T18:00Z", "rest"),
        espn_injuries.FeedRow("DEN", "Jamal Murray", "3", "Questionable", "2026-12-20T18:00Z", "hamstring"),
    ]
    espn_injuries.write_feed(cur_rows, tmp_path, day, "2026-12-21T20:00:00Z")

    fresh = darko.load_active_injuries(tmp_path, day)
    assert {(r.team, r.player) for r in fresh} == {
        ("SAS", "Victor Wembanyama"),
        ("DEN", "Jamal Murray"),
    }


def _write_official_csv(tmp_path: Path, day: Date, rows: list[dict[str, str]]) -> None:
    import csv

    from nba_engine.data import injuries

    d = injuries.injuries_dir(tmp_path, day)
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"1700_{day.strftime('%Y%m%d')}T220000Z_test.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=injuries.FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in injuries.FIELDS})


def test_load_active_injuries_official_precedence_in_prior_day_and_no_archive(
    tmp_path: Path,
) -> None:
    from nba_engine.data import espn_injuries

    # Case 1: Yesterday ESPN had Out, but official report had Questionable.
    # Official takes precedence -> player was NOT Out yesterday -> today's Out is fresh.
    prev_day = Date(2026, 12, 20)
    day = Date(2026, 12, 21)
    espn_injuries.write_feed(
        [espn_injuries.FeedRow("DEN", "Nikola Jokic", "1", "Out", "2026-12-20T18:00Z", "knee")],
        tmp_path,
        prev_day,
        "2026-12-20T22:00:00Z",
    )
    _write_official_csv(
        tmp_path,
        prev_day,
        [{"team": "Denver Nuggets", "player": "Jokic, Nikola", "status": "Questionable"}],
    )
    _write_official_csv(
        tmp_path,
        day,
        [{"team": "Denver Nuggets", "player": "Jokic, Nikola", "status": "Out"}],
    )
    fresh = darko.load_active_injuries(tmp_path, day)
    assert [(r.team, r.norm_name, r.status, r.source) for r in fresh] == [
        ("DEN", "nikola jokic", "Out", "official"),
    ]

    # Case 2: No prior archive on disk; ESPN has old Questionable timestamp while
    # today's official report rules the player Out -> must NOT be dropped.
    no_prior = tmp_path / "no_prior"
    espn_injuries.write_feed(
        [
            espn_injuries.FeedRow(
                "DEN", "Nikola Jokic", "1", "Questionable", "2026-12-20T18:00Z", "knee"
            )
        ],
        no_prior,
        day,
        "2026-12-21T19:00:00Z",
    )
    _write_official_csv(
        no_prior,
        day,
        [{"team": "Denver Nuggets", "player": "Jokic, Nikola", "status": "Out"}],
    )
    fresh_no_prior = darko.load_active_injuries(no_prior, day)
    assert [(r.team, r.norm_name, r.status, r.source) for r in fresh_no_prior] == [
        ("DEN", "nikola jokic", "Out", "official"),
    ]
