"""Unit tests for the graded-only NHL Star-Out (RAPM/MoneyPuck) & Daily +CLV Watch."""

from __future__ import annotations

from datetime import date as Date
from pathlib import Path

import pandas as pd

from nhl_engine.audit import skater_watch
from nhl_engine.audit.ledger import LedgerRow
from nhl_engine.data.availability import Availability, append
from nhl_engine.data.capture import QuoteRow
from nhl_engine.features.starters import Starter
from nhl_engine.outputs import render_brief, render_card
from nhl_engine.pipeline import GameCard, SlateCard, TeamInputs
from nhl_engine.report import ReportContext, render_html


def _sample_skater_df() -> pd.DataFrame:
    rows = []
    # League baseline skaters + one elite offensive forward + one shutdown D + one depth F + one goalie
    players = [
        # (pid, name, team, pos, gp, toi_all_s, ixg, t5_s, xgf5, xga5, tpp_s, xgf_pp, tpk_s, xga_pk)
        (1, "Elite Scorer", "TOR", "C", 70, 70 * 21 * 60, 38.0, 70 * 16 * 60, 68.0, 46.0, 70 * 3.5 * 60, 45.0, 0.0, 0.0),
        (2, "Shutdown Dman", "BOS", "D", 70, 70 * 23 * 60, 5.0, 70 * 18 * 60, 46.0, 30.0, 0.0, 0.0, 70 * 3.5 * 60, 12.0),
        (3, "Depth Grinder", "TOR", "L", 60, 60 * 11 * 60, 6.0, 60 * 10 * 60, 23.0, 24.0, 0.0, 0.0, 0.0, 0.0),
        (4, "Backup Goalie", "BOS", "G", 30, 30 * 60 * 60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (5, "Avg Forward", "NYR", "C", 70, 70 * 16 * 60, 14.0, 70 * 14 * 60, 40.0, 40.0, 70 * 1.5 * 60, 11.0, 70 * 1.5 * 60, 11.0),
    ]
    for pid, name, team, pos, gp, tall, ixg, t5, xgf5, xga5, tpp, xgfpp, tpk, xgapk in players:
        rows.append(
            {
                "playerId": pid, "name": name, "team": team, "position": pos,
                "situation": "all", "games_played": gp, "icetime": tall,
                "I_F_xGoals": ixg, "OnIce_F_xGoals": xgf5 + xgfpp, "OnIce_A_xGoals": xga5 + xgapk,
            }
        )
        if t5 > 0:
            rows.append(
                {
                    "playerId": pid, "name": name, "team": team, "position": pos,
                    "situation": "5on5", "games_played": gp, "icetime": t5,
                    "I_F_xGoals": ixg * 0.6, "OnIce_F_xGoals": xgf5, "OnIce_A_xGoals": xga5,
                }
            )
        if tpp > 0:
            rows.append(
                {
                    "playerId": pid, "name": name, "team": team, "position": pos,
                    "situation": "5on4", "games_played": gp, "icetime": tpp,
                    "I_F_xGoals": ixg * 0.3, "OnIce_F_xGoals": xgfpp, "OnIce_A_xGoals": 1.0,
                }
            )
        if tpk > 0:
            rows.append(
                {
                    "playerId": pid, "name": name, "team": team, "position": pos,
                    "situation": "4on5", "games_played": gp, "icetime": tpk,
                    "I_F_xGoals": 0.5, "OnIce_F_xGoals": 1.0, "OnIce_A_xGoals": xgapk,
                }
            )
    return pd.DataFrame(rows)


def _ledger_row(
    *,
    slate: str = "2026-12-17",
    matchup: str = "TOR @ BOS",
    market: str = "game_total",
    side: str = "under",
    book: str = "draftkings",
    line: float | None = 6.0,
    american: float = -105.0,
    consensus: float = 0.54,
    close_consensus: float | None = 0.56,
    clv: float | None = 0.02,
    outcome: str | None = None,
    pnl: float | None = None,
) -> LedgerRow:
    away, home = [x.strip() for x in matchup.split("@")]
    return LedgerRow(
        slate_date=slate,
        matchup=matchup,
        away=away,
        home=home,
        market=market,
        side=side,
        entity="",
        line=line,
        ot_rule="incl_ot",
        book=book,
        american=american,
        books=5,
        consensus=consensus,
        model_prob=consensus,
        push_prob=0.05 if line == 6.0 else 0.0,
        edge=0.0,
        ev=-0.01,
        tier="Pass",
        pass_gate=False,
        gates=("edge",),
        kelly=0.0,
        away_goalie="G Away",
        home_goalie="G Home",
        goalie_status="confirmed",
        lineup_source="team_rate",
        priced_at=f"{slate}T21:00:00Z",
        card_tag="initial",
        close_consensus=close_consensus,
        clv=clv,
        outcome=outcome,
        pnl=pnl,
    )


def _game_card(matchup: str, rows: list[LedgerRow]) -> GameCard:
    away, home = [x.strip() for x in matchup.split("@")]
    g_est = Starter(
        team=away, player_id=99, name="Starter", status="confirmed", source="test", skill=None
    )
    g_est_h = Starter(
        team=home, player_id=100, name="Starter H", status="confirmed", source="test", skill=None
    )
    ti_a = TeamInputs(
        code=away,
        games=30,
        rates={"xgf60_5v5": 2.5, "xga60_5v5": 2.4},
        reliability={"xgf60_5v5": 0.8},
        starter=g_est,
        lineup_source="team_rate",
    )
    ti_h = TeamInputs(
        code=home,
        games=30,
        rates={"xgf60_5v5": 2.6, "xga60_5v5": 2.3},
        reliability={"xgf60_5v5": 0.8},
        starter=g_est_h,
        lineup_source="team_rate",
    )
    return GameCard(
        matchup=matchup,
        event_id="e1",
        away=away,
        home=home,
        away_in=ti_a,
        home_in=ti_h,
        rates=None,  # type: ignore[arg-type]
        sim=None,  # type: ignore[arg-type]
        summary={
            "home_win": 0.54,
            "home_reg_win": 0.43,
            "draw_reg": 0.22,
            "went_so": 0.08,
            "exp_away": 2.8,
            "exp_home": 3.1,
            "exp_total": 5.9,
            "sd_total": 2.3,
            "p1_exp_total": 1.9,
            "p2_exp_total": 2.0,
            "p3_exp_total": 2.0,
        },
        rows=rows,
    )


def test_build_skater_impacts_and_rapm_sign_convention() -> None:
    df = _sample_skater_df()
    # In lineup.py: off > 0 boosts xGF/60, dfn < 0 suppresses xGA/60
    by_id, by_name = skater_watch.build_skater_impacts(
        df, rapm_5v5={1: (0.85, 0.10), 2: (-0.15, -0.75)}
    )
    assert 4 not in by_id  # goalies excluded
    scorer = by_id[1]
    shutd = by_id[2]
    assert scorer.role_tag == "off_star"
    assert scorer.est_total_delta < 0  # offensive star Out pushes total Under
    assert scorer.source == "RAPM+MP"
    assert shutd.role_tag == "shutdown_d"
    assert shutd.est_total_delta > 0  # shutdown D Out pushes total Over
    assert "elite scorer" in by_name


def test_classify_reaction_states() -> None:
    # Under lean (-0.25g expected) — 4-tag playbook
    assert skater_watch.classify_reaction(-0.25, -0.05, is_stale=True) == "undervalued_stale"
    assert skater_watch.classify_reaction(-0.25, -0.05, is_stale=False) == "undervalued_settled"
    assert skater_watch.classify_reaction(-0.25, +0.10, is_stale=True) == "undervalued_stale"
    assert skater_watch.classify_reaction(-0.25, -0.25) == "inline"
    assert skater_watch.classify_reaction(-0.25, -0.45) == "inline"  # < 2.0x floor -> still inline
    assert skater_watch.classify_reaction(-0.25, -0.55) == "overreacting"  # >= 2.0x & >= 0.25g
    assert skater_watch.classify_reaction(-0.25, -0.05, is_stale=True, is_uncertain=True) == "uncertainty"
    # Over lean (+0.20g expected)
    assert skater_watch.classify_reaction(+0.20, +0.05, is_stale=True) == "undervalued_stale"
    assert skater_watch.classify_reaction(+0.20, +0.20) == "inline"
    assert skater_watch.classify_reaction(+0.20, +0.46) == "overreacting"


def test_pick_tonight_star_outs_and_pos_clv_and_render(tmp_path: Path) -> None:
    df = _sample_skater_df()
    by_id, by_name = skater_watch.build_skater_impacts(
        df, rapm_5v5={1: (0.85, 0.10), 2: (-0.15, -0.75)}
    )
    slate = Date(2026, 12, 17)
    rows = [
        _ledger_row(
            slate="2026-12-17", matchup="TOR @ BOS", market="game_total",
            side="over", book="draftkings", line=6.0, american=-108.0, consensus=0.46,
        ),
        # Stale DK Under 6.0 -105 (implied 51.2%) vs consensus 54.0% (+2.8% prob gap -> STALE!)
        _ledger_row(
            slate="2026-12-17", matchup="TOR @ BOS", market="game_total",
            side="under", book="draftkings", line=6.0, american=-105.0, consensus=0.54,
        ),
        _ledger_row(
            slate="2026-12-17", matchup="TOR @ BOS", market="game_ml",
            side="BOS", book="betmgm", line=None, american=-135.0, consensus=0.585,
        ),
    ]
    game = _game_card("TOR @ BOS", rows)
    card = SlateCard(
        slate_date=slate,
        season=2026,
        priced_at="2026-12-17T21:00:00Z",
        tag="initial",
        prior_version="test",
        games=[game],
    )

    # Morning quotes: Over 6.0 opened at 50% (same 6.0 line, moved down 4% = -0.25g -> INLINE)
    quotes = [
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_total", "over", "", 6.0, "draftkings", -110.0, -110.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_total", "under", "", 6.0, "draftkings", -110.0, -110.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_total", "over", "", 6.0, "betmgm", -110.0, -110.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_total", "under", "", 6.0, "betmgm", -110.0, -110.0, "oddsapi"),
        # ML opened at BOS 55% -> now 58.5% (+3.5% steam)
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_ml", "BOS", "", None, "draftkings", -125.0, 105.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_ml", "TOR", "", None, "draftkings", 105.0, -125.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_ml", "BOS", "", None, "betmgm", -125.0, 105.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_ml", "TOR", "", None, "betmgm", 105.0, -125.0, "oddsapi"),
    ]
    avail = [
        Availability("2026-12-17", "TOR", 1, "Elite Scorer", "scratched", "nhl_api_roster", "", "2026-12-17T20:30:00Z", role="F"),
        Availability("2026-12-17", "BOS", 4, "Backup Goalie", "scratched", "nhl_api_roster", "", "2026-12-17T20:30:00Z", role="G1"),
    ]

    star_games = skater_watch.pick_tonight_star_outs(card, avail, quotes, by_id, by_name)
    assert len(star_games) == 1
    sg = star_games[0]
    assert sg.matchup == "TOR @ BOS"
    assert sg.lean == "Under"
    assert sg.is_stale is True
    assert sg.reaction in ("inline", "undervalued", "overreacting")
    assert all("Goalie" not in m for m in sg.missing)

    clv_games = skater_watch.pick_tonight_pos_clv(card, quotes)
    assert len(clv_games) >= 2
    assert any(c.selection == "BOS ML" and "steam" in c.kind for c in clv_games)
    assert any(c.selection == "Under 6" and "stale" in c.kind for c in clv_games)

    # Render HTML, TXT, and MD with watch attached — verifies per-game slate badges & no buys changed
    watch = skater_watch.SkaterWatchReport(
        star_out_games=star_games,
        pos_clv_games=clv_games,
        audit_rows=[],
        impact_source="RAPM+MoneyPuck",
    )
    txt = render_card(card, watch=watch)
    md = render_brief(card, watch=watch)
    html = render_html(card, ReportContext(skater_watch=watch))
    assert "[STAR-OUT WATCH:" in txt
    assert "[+CLV WATCH]" in txt
    assert "Star-Out:" in md
    assert "+CLV:" in md
    assert "Star-Out (RAPM/MoneyPuck)" in html
    assert "+CLV Watch" in html


def test_audit_season_replay_oos_split_and_layoff_guard(tmp_path: Path) -> None:
    df = _sample_skater_df()
    by_id, by_name = skater_watch.build_skater_impacts(
        df, rapm_5v5={1: (0.85, 0.10), 2: (-0.15, -0.75)}
    )
    # Day 1 (baseline team seen): Depth Grinder out
    append(tmp_path, [Availability("2026-12-10", "TOR", 3, "Depth Grinder", "out", "rotowire", "", "2026-12-10T14:00:00Z")])
    # Day 2 (replay <= 2026-12-16): Elite Scorer fresh out -> Under win
    append(tmp_path, [Availability("2026-12-15", "TOR", 1, "Elite Scorer", "out", "rotowire", "", "2026-12-15T14:00:00Z")])
    # Day 3 (forward OOS >= 2026-12-17): Elite Scorer STILL out via rotowire (continuing IR -> skipped!),
    # while Shutdown Dman is fresh out via nhl_api_roster -> Over win
    append(tmp_path, [
        Availability("2026-12-18", "TOR", 1, "Elite Scorer", "out", "rotowire", "", "2026-12-18T14:00:00Z"),
        Availability("2026-12-18", "BOS", 2, "Shutdown Dman", "scratched", "nhl_api_roster", "", "2026-12-18T20:30:00Z"),
    ])
    graded = [
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total", side="over", line=6.0, american=-110.0, consensus=0.46, outcome="loss", pnl=-1.0),
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total", side="under", line=6.0, american=-105.0, consensus=0.54, close_consensus=0.56, clv=0.02, outcome="win", pnl=0.9524),
        # Duplicate alt row on same (book, line) must not double-count
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total_alt", side="under", line=6.0, american=-105.0, consensus=0.54, close_consensus=0.56, clv=0.02, outcome="win", pnl=0.9524),
        _ledger_row(slate="2026-12-18", matchup="TOR @ BOS", market="game_total", side="over", line=6.0, american=-108.0, consensus=0.54, close_consensus=0.55, clv=0.01, outcome="win", pnl=0.9259),
        _ledger_row(slate="2026-12-18", matchup="TOR @ BOS", market="game_total", side="under", line=6.0, american=-112.0, consensus=0.46, outcome="loss", pnl=-1.0),
    ]
    rows = skater_watch.audit_season(tmp_path, graded, by_id, by_name, before_slate=Date(2026, 12, 19))
    by_key = {(r.name, r.split): r for r in rows}
    assert by_key[("off_star_under_all", "replay")].n == 1
    assert by_key[("off_star_under_all", "replay")].wins == 1
    assert by_key[("off_star_under_stale", "replay")].n == 1
    assert by_key[("def_anchor_over_all", "oos")].n == 1
    assert by_key[("def_anchor_over_all", "oos")].wins == 1
    assert ("off_star_under_all", "oos") not in by_key  # continuing IR on 12-18 was skipped!


def test_review_regressions_lookahead_push_halfgoal_pl_and_force_snapshot(tmp_path: Path) -> None:
    from nhl_engine.data import capture

    df = _sample_skater_df()
    by_id, by_name = skater_watch.build_skater_impacts(
        df, rapm_5v5={1: (0.85, 0.10), 2: (-0.15, -0.75)}
    )

    # 1. Post-card scratch (23:00Z > 21:00Z priced_at) must NOT be graded at pre-news price;
    # 2. Pushed main total (6.0 push) must NOT fall back to an alt line (5.5 win).
    append(tmp_path, [Availability("2026-12-10", "TOR", 3, "Depth Grinder", "out", "rotowire", "", "2026-12-10T14:00:00Z")])
    append(tmp_path, [
        Availability("2026-12-15", "TOR", 1, "Elite Scorer", "out", "rotowire", "", "2026-12-15T14:00:00Z"),
        Availability("2026-12-18", "BOS", 2, "Shutdown Dman", "scratched", "nhl_api_roster", "", "2026-12-18T23:00:00Z"),
    ])
    graded = [
        # Main line 6.0 pushed; alt 5.5 won -> must NOT record alt 5.5 as a win
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total", side="over", line=6.0, american=-110.0, consensus=0.50, outcome="push", pnl=0.0),
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total", side="under", line=6.0, american=-110.0, consensus=0.50, outcome="push", pnl=0.0),
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total", side="over", line=5.5, american=-140.0, consensus=0.60, outcome="loss", pnl=-1.0),
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total", side="under", line=5.5, american=120.0, consensus=0.40, outcome="win", pnl=1.2),
        # Post-card scratch on 2026-12-18 (priced_at=21:00Z < seen_at=23:00Z)
        _ledger_row(slate="2026-12-18", matchup="TOR @ BOS", market="game_total", side="over", line=6.0, american=-108.0, consensus=0.50, outcome="win", pnl=0.9259),
        _ledger_row(slate="2026-12-18", matchup="TOR @ BOS", market="game_total", side="under", line=6.0, american=-112.0, consensus=0.50, outcome="loss", pnl=-1.0),
    ]
    audit = skater_watch.audit_season(tmp_path, graded, by_id, by_name, before_slate=Date(2026, 12, 19))
    by_key = {(r.name, r.split): r for r in audit}
    assert by_key[("off_star_under_all", "replay")].n == 0
    assert ("def_anchor_over_all", "oos") not in by_key

    # 3. Half-goal quote advantage (DK/BetMGM Under 6.5 vs consensus 6.0) must qualify as stale
    rows_half = [
        _ledger_row(slate="2026-12-17", matchup="TOR @ BOS", market="game_total", side="over", book="draftkings", line=6.0, american=-110.0, consensus=0.50),
        _ledger_row(slate="2026-12-17", matchup="TOR @ BOS", market="game_total", side="under", book="draftkings", line=6.0, american=-110.0, consensus=0.50),
        _ledger_row(slate="2026-12-17", matchup="TOR @ BOS", market="game_total", side="under", book="betmgm", line=6.5, american=-125.0, consensus=0.55),
    ]
    card_half = SlateCard(
        slate_date=Date(2026, 12, 17),
        season=2026,
        priced_at="2026-12-17T21:00:00Z",
        tag="initial",
        prior_version="test",
        games=[_game_card("TOR @ BOS", rows_half)],
    )
    stars = skater_watch.pick_tonight_star_outs(
        card_half,
        [Availability("2026-12-17", "TOR", 1, "Elite Scorer", "out", "rotowire", "", "2026-12-17T16:00:00Z")],
        [],
        by_id,
        by_name,
    )
    assert len(stars) == 1
    assert stars[0].is_stale is True
    assert "6.5" in stars[0].best_quote

    # 4. Puck-line steam (-1.5 vs +1.5 paired by |line|) must be detected
    pl_quotes = [
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_pl", "BOS", "", -1.5, "draftkings", 160.0, -190.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_pl", "TOR", "", 1.5, "draftkings", -190.0, 160.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_pl", "BOS", "", -1.5, "fanduel", 160.0, -190.0, "oddsapi"),
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_pl", "TOR", "", 1.5, "fanduel", -190.0, 160.0, "oddsapi"),
    ]
    pl_card = SlateCard(
        slate_date=Date(2026, 12, 17),
        season=2026,
        priced_at="2026-12-17T21:00:00Z",
        tag="initial",
        prior_version="test",
        games=[
            _game_card(
                "TOR @ BOS",
                [
                    _ledger_row(
                        slate="2026-12-17",
                        matchup="TOR @ BOS",
                        market="game_pl",
                        side="BOS",
                        book="draftkings",
                        line=-1.5,
                        american=135.0,
                        consensus=0.41,  # opened ~0.37 -> +4.0% steam
                    )
                ],
            )
        ],
    )
    pl_clv = skater_watch.pick_tonight_pos_clv(pl_card, pl_quotes)
    assert len(pl_clv) == 1
    assert pl_clv[0].market == "game_pl"
    assert pl_clv[0].move_prob is not None and pl_clv[0].move_prob >= 0.03

    # 5. force=True writes a second snapshot even when odds are unchanged
    p1 = capture.write_snapshot(pl_quotes, tmp_path, Date(2026, 12, 17), captured_at="2026-12-17T22:00:00Z")
    p2 = capture.write_snapshot(pl_quotes, tmp_path, Date(2026, 12, 17), captured_at="2026-12-17T22:01:00Z", force=True)
    assert p1 is not None and p2 is not None and p2 != p1

    # 6. Withdrawn total line (DK moved 6.5 -> 6.0 in latest snapshot) must not be shown as live
    dk_quotes = [
        QuoteRow("2026-12-17T15:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_total", "under", "", 6.5, "draftkings", -125.0, 105.0, "oddsapi"),
        QuoteRow("2026-12-17T20:00:00Z", "2026-12-17", "TOR @ BOS", "e1", "game_total", "under", "", 6.0, "draftkings", -110.0, -110.0, "oddsapi"),
    ]
    rows_withdrawn = [
        _ledger_row(slate="2026-12-17", matchup="TOR @ BOS", market="game_total", side="over", book="draftkings", line=6.0, american=-110.0, consensus=0.50),
        _ledger_row(slate="2026-12-17", matchup="TOR @ BOS", market="game_total", side="under", book="draftkings", line=6.0, american=-110.0, consensus=0.50),
        _ledger_row(slate="2026-12-17", matchup="TOR @ BOS", market="game_total", side="under", book="draftkings", line=6.5, american=-125.0, consensus=0.55),
    ]
    card_w = SlateCard(
        slate_date=Date(2026, 12, 17),
        season=2026,
        priced_at="2026-12-17T21:00:00Z",
        tag="initial",
        prior_version="test",
        games=[_game_card("TOR @ BOS", rows_withdrawn)],
    )
    stars_w = skater_watch.pick_tonight_star_outs(
        card_w,
        [Availability("2026-12-17", "TOR", 1, "Elite Scorer", "out", "rotowire", "", "2026-12-17T16:00:00Z")],
        dk_quotes,
        by_id,
        by_name,
    )
    assert len(stars_w) == 1
    assert "Under 6 " in stars_w[0].best_quote
    assert "6.5" not in stars_w[0].best_quote
    assert stars_w[0].is_stale is False

    # 7. Alternate-only totals (game_total_alt when no game_total exists) enter audit_season
    alt_only = [
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total_alt", side="over", line=6.0, american=-110.0, consensus=0.50, outcome="loss", pnl=-1.0),
        _ledger_row(slate="2026-12-15", matchup="TOR @ NYR", market="game_total_alt", side="under", line=6.0, american=-105.0, consensus=0.54, close_consensus=0.56, clv=0.02, outcome="win", pnl=0.9524),
    ]
    audit_alt = skater_watch.audit_season(tmp_path, alt_only, by_id, by_name, before_slate=Date(2026, 12, 16))
    alt_key = {(r.name, r.split): r for r in audit_alt}
    assert alt_key[("off_star_under_all", "replay")].n == 1
    assert alt_key[("Star-Out w/ +CLV (>0)", "replay")].n == 1
    assert alt_key[("Rx: UNDERVALUED (Stale)", "replay")].n == 1

    # 8. confirmed/confirmed goalie_status is recognized as confirmed (not UNCERTAINTY),
    # and a star who flips questionable -> scratched is no longer marked UNCERTAINTY.
    assert skater_watch._goalies_confirmed("confirmed/confirmed") is True
    assert skater_watch._goalies_confirmed("confirmed/projected") is False
    resolved_avail = [
        Availability("2026-12-17", "TOR", 1, "Elite Scorer", "questionable", "rotowire", "", "2026-12-17T14:00:00Z"),
        Availability("2026-12-17", "TOR", 1, "Elite Scorer", "scratched", "nhl_api_roster", "", "2026-12-17T20:30:00Z"),
    ]
    stars_res = skater_watch.pick_tonight_star_outs(card_half, resolved_avail, [], by_id, by_name)
    assert len(stars_res) == 1
    assert stars_res[0].reaction == "undervalued_stale"


def test_b2b_rested_fav_under_and_ml_watch_and_audit(tmp_path: Path) -> None:
    df = _sample_skater_df()
    by_id, by_name = skater_watch.build_skater_impacts(df)

    # Tonight (2026-12-17): TOR played yesterday (B2B), BOS is rested & home fav (58.5% ML)
    rows = [
        _ledger_row(
            slate="2026-12-17", matchup="TOR @ BOS", market="game_total",
            side="over", book="draftkings", line=6.0, american=-108.0, consensus=0.46,
        ),
        _ledger_row(
            slate="2026-12-17", matchup="TOR @ BOS", market="game_total",
            side="under", book="draftkings", line=6.0, american=-105.0, consensus=0.54,
        ),
        _ledger_row(
            slate="2026-12-17", matchup="TOR @ BOS", market="game_ml",
            side="BOS", book="betmgm", line=None, american=-135.0, consensus=0.585,
        ),
    ]
    card = SlateCard(
        slate_date=Date(2026, 12, 17),
        season=2026,
        priced_at="2026-12-17T21:00:00Z",
        tag="initial",
        prior_version="test",
        games=[_game_card("TOR @ BOS", rows)],
    )
    b2b = skater_watch.pick_tonight_b2b_favs(card, [], played_yesterday={"TOR"})
    assert len(b2b) == 1
    g = b2b[0]
    assert g.matchup == "TOR @ BOS"
    assert g.under_stale is True
    assert g.under_pos_clv is True
    assert g.ml_pos_clv is True  # -135 implied 57.4% < 58.5% consensus (+EV > 0)
    # Must NOT flag when home team also played yesterday
    assert skater_watch.pick_tonight_b2b_favs(card, [], played_yesterday={"TOR", "BOS"}) == []

    # Rendering in TXT, MD, and HTML includes B2B Rested Fav Watch
    watch = skater_watch.SkaterWatchReport([], [], [], "MoneyPuck", b2b_fav_games=b2b)
    assert "B2B RESTED FAV WATCH" in render_card(card, watch=watch)
    assert "B2B Rested Fav TOR @ BOS" in render_brief(card, watch=watch)
    html = render_html(card, ReportContext(skater_watch=watch))
    assert "Rested Home Fav vs. Away B2B Watch" in html
    assert "B2B Rested Fav Watch" in html

    # Audit: 2026-12-14 TOR played; 2026-12-15 TOR @ BOS (BOS rested home fav) -> Under + ML win w/ +CLV
    graded = [
        _ledger_row(slate="2026-12-14", matchup="TOR @ NYR", market="game_ml", side="NYR", line=None, american=-110.0, consensus=0.52, outcome="win", pnl=0.909),
        _ledger_row(slate="2026-12-15", matchup="TOR @ BOS", market="game_ml", side="BOS", line=None, american=-135.0, consensus=0.585, close_consensus=0.60, clv=0.015, outcome="win", pnl=0.7407),
        _ledger_row(slate="2026-12-15", matchup="TOR @ BOS", market="game_total", side="over", line=6.0, american=-110.0, consensus=0.46, outcome="loss", pnl=-1.0),
        _ledger_row(slate="2026-12-15", matchup="TOR @ BOS", market="game_total", side="under", line=6.0, american=-105.0, consensus=0.54, close_consensus=0.56, clv=0.02, outcome="win", pnl=0.9524),
    ]
    audit = skater_watch.audit_season(tmp_path, graded, by_id, by_name, before_slate=Date(2026, 12, 16))
    by_key = {(r.name, r.split): r for r in audit}
    assert by_key[("B2B Rested Fav Under — All", "replay")].n == 1
    assert by_key[("B2B Rested Fav Under — +CLV", "replay")].wins == 1
    assert by_key[("B2B Rested Fav ML — All", "replay")].n == 1
    assert by_key[("B2B Rested Fav ML — +CLV", "replay")].wins == 1

    # Regression 1: partial ledger + price quotes unioned so tired home team is NOT misclassified as rested
    from nhl_engine.data.capture import write_snapshot

    write_snapshot(
        [
            QuoteRow("2026-12-14T21:00:00Z", "2026-12-14", "BOS @ MTL", "e1", "game_ml", "BOS", "", None, "draftkings", -120.0, 100.0, "oddsapi"),
        ],
        tmp_path,
        Date(2026, 12, 14),
    )
    audit_both_b2b = skater_watch.audit_season(tmp_path, graded, by_id, by_name, before_slate=Date(2026, 12, 16))
    assert not any(r.name.startswith("B2B Rested Fav") and r.n > 0 for r in audit_both_b2b)

    # Regression 2: median consensus avoids false steam on unchanged skewed 3-book first capture
    q_skew = [
        QuoteRow("2026-12-17T14:00:00Z", "2026-12-17", "TOR @ BOS", "e2", "game_ml", "BOS", "", None, "draftkings", -120.0, 100.0, "oddsapi"),
        QuoteRow("2026-12-17T14:00:00Z", "2026-12-17", "TOR @ BOS", "e2", "game_ml", "TOR", "", None, "draftkings", 100.0, -120.0, "oddsapi"),
        QuoteRow("2026-12-17T14:00:00Z", "2026-12-17", "TOR @ BOS", "e2", "game_ml", "BOS", "", None, "fanduel", -120.0, 100.0, "oddsapi"),
        QuoteRow("2026-12-17T14:00:00Z", "2026-12-17", "TOR @ BOS", "e2", "game_ml", "TOR", "", None, "fanduel", 100.0, -120.0, "oddsapi"),
        QuoteRow("2026-12-17T14:00:00Z", "2026-12-17", "TOR @ BOS", "e2", "game_ml", "BOS", "", None, "pinnacle", 120.0, -140.0, "oddsapi"),
        QuoteRow("2026-12-17T14:00:00Z", "2026-12-17", "TOR @ BOS", "e2", "game_ml", "TOR", "", None, "pinnacle", -140.0, 120.0, "oddsapi"),
    ]
    series = skater_watch._consensus_from_quotes(q_skew)
    # Two books at ~0.5217, one outlier at ~0.4381 -> median is ~0.5217 (not mean ~0.4938)
    assert series[("TOR@BOS", "game_ml", None, "BOS")][0][1] > 0.52
