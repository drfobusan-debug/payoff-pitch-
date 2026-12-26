"""Tests for MLB engine_common.promotion audit and sharp-dislocation +CLV scanner."""

from __future__ import annotations

import csv
from pathlib import Path

from mlb_engine import clv_picks
from mlb_engine.audit import promotion as mlb_promotion
from mlb_engine.clv_picks import CandidateQuote


def _ledger_row(
    *,
    date: str = "2026-08-01",
    matchup: str = "NYY @ BOS",
    market: str = "game_ml",
    selection: str = "NYY",
    line: str = "",
    book: str = "betmgm",
    odds: str = "-105",
    under_odds: str = "-115",
    tier: str = "Strong buy",
    model_prob: str = "0.55",
    fair_prob: str = "0.53",
    close_prob: str = "0.54",
    result: str = "win",
    pnl: str = "0.9524",
    lineup_status: str = "posted",
    pass_gate: str = "",
    clv_quarantine: str = "clean",
) -> dict[str, str]:
    return {
        "date": date,
        "matchup": matchup,
        "category": "game",
        "market": market,
        "selection": selection,
        "line": line,
        "book": book,
        "odds": odds,
        "under_odds": under_odds,
        "tier": tier,
        "model_prob": model_prob,
        "ev": "0.05",
        "result": result,
        "pnl": pnl,
        "margin": "1",
        "veto_gate": "",
        "pass_gate": pass_gate,
        "raw_prob": model_prob,
        "fair_prob": fair_prob,
        "bet_prob": "0.5122",
        "close_odds": "-115",
        "close_prob": close_prob,
        "clv": "0.01",
        "clv_ev": "0.03",
        "lineup_status": lineup_status,
        "hours_to_first_pitch": "1.0",
        "batx_prob": "",
        "source": "live",
        "clv_quarantine": clv_quarantine,
    }


def test_mlb_promotion_audit_reads_bar_and_separates_posted_capped(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    # 120 posted game_ml wins/losses (mix of Strong buy + graded_only Pass) -> clears Lean (probation)
    for i in range(120):
        win = i % 10 < 6  # 60% win rate at -105 -> strongly positive ROI in both halves
        graded_only_row = i >= 60
        rows.append(
            _ledger_row(
                date=f"2026-08-{(i % 28) + 1:02d}",
                matchup=f"T{i}A @ T{i}H",
                market="game_ml",
                tier="Pass" if graded_only_row else "Strong buy",
                pass_gate="graded_only_game_ml" if graded_only_row else "",
                odds="-105",
                model_prob="0.60",
                fair_prob="0.54",
                close_prob="0.56",
                result="win" if win else "loss",
                pnl="0.9524" if win else "-1.0",
                lineup_status="posted",
            )
        )
    # Duplicate lower-edge graded_only candidate in the same game/market group -> must be deduplicated
    rows.append(
        _ledger_row(
            date=f"2026-08-{(60 % 28) + 1:02d}",
            matchup="T60A @ T60H",
            market="game_ml",
            selection="T60H",
            tier="Pass",
            pass_gate="graded_only_game_ml",
            odds="-105",
            model_prob="0.55",
            fair_prob="0.54",
            close_prob="0.54",
            result="loss",
            pnl="-1.0",
            lineup_status="posted",
        )
    )
    # Plus losing unposted longshot HR buys that should be excluded from posted_capped
    for _ in range(20):
        rows.append(
            _ledger_row(
                market="batter_hr",
                odds="+300",
                model_prob="0.30",
                fair_prob="0.22",
                close_prob="0.22",
                result="loss",
                pnl="-1.0",
                lineup_status="projected",
            )
        )

    ledger_path = tmp_path / "ledger.csv"
    with ledger_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rep = mlb_promotion.evaluate_ledger(ledger_path)
    by_mkt = {m.market: m for m in rep.markets}
    assert by_mkt["game_ml"].cleared is True
    assert by_mkt["game_ml"].status == "Lean (probation)"
    assert by_mkt["batter_hr"].cleared is False
    assert rep.posted_capped.n == 120
    assert rep.overall.n == 140
    txt = mlb_promotion.render_text(rep)
    assert "MLB Promotion Audit" in txt
    assert "game_ml" in txt


def test_clv_picks_scanner_enforces_execution_books_price_caps_ev_and_steam() -> None:
    quotes = [
        # 1. Valid BetMGM pick: +2.6% fairEV, posted lineup, flat/favorable sharp steam -> KEEP
        CandidateQuote(
            date="2026-08-15",
            matchup="LAD @ SD",
            market="game_ml",
            selection="LAD",
            line="",
            book="betmgm",
            odds=-105.0,
            fair_prob=0.525,
            open_fair_prob=0.515,
            lineup_status="posted",
        ),
        # 2. Same bet at DraftKings with lower EV -> deduplicated in favor of BetMGM
        CandidateQuote(
            date="2026-08-15",
            matchup="LAD @ SD",
            market="game_ml",
            selection="LAD",
            line="",
            book="draftkings",
            odds=-108.0,
            fair_prob=0.525,
            open_fair_prob=0.515,
            lineup_status="posted",
        ),
        # 3. Non-execution book (BetRivers) -> REJECT
        CandidateQuote(
            date="2026-08-15",
            matchup="NYY @ BOS",
            market="game_ml",
            selection="NYY",
            line="",
            book="betrivers",
            odds=-105.0,
            fair_prob=0.54,
            lineup_status="posted",
        ),
        # 4. One-way quote -> REJECT
        CandidateQuote(
            date="2026-08-15",
            matchup="NYY @ BOS",
            market="batter_h",
            selection="Aaron Judge Over 0.5",
            line="0.5",
            book="draftkings",
            odds=-110.0,
            fair_prob=0.56,
            two_sided=False,
            lineup_status="posted",
        ),
        # 5. Longshot > +150 -> REJECT
        CandidateQuote(
            date="2026-08-15",
            matchup="NYY @ BOS",
            market="batter_hr",
            selection="Aaron Judge Over 0.5",
            line="0.5",
            book="betmgm",
            odds=210.0,
            fair_prob=0.36,
            lineup_status="posted",
        ),
        # 6. Heavy juice < -135 -> REJECT
        CandidateQuote(
            date="2026-08-15",
            matchup="NYY @ BOS",
            market="game_ml",
            selection="NYY",
            line="",
            book="betmgm",
            odds=-145.0,
            fair_prob=0.62,
            lineup_status="posted",
        ),
        # 7. Adverse sharp open->now steam (fair_prob dropped from 0.55 to 0.53) -> REJECT
        CandidateQuote(
            date="2026-08-15",
            matchup="CHC @ STL",
            market="game_total",
            selection="Under 8.5",
            line="8.5",
            book="draftkings",
            odds=-105.0,
            fair_prob=0.53,
            open_fair_prob=0.55,
            lineup_status="posted",
        ),
        # 8. Valid projected-lineup pick -> KEEP with layoff_note
        CandidateQuote(
            date="2026-08-15",
            matchup="ATL @ PHI",
            market="f5_ml",
            selection="ATL",
            line="",
            book="draftkings",
            odds=110.0,
            fair_prob=0.49,
            lineup_status="projected",
        ),
    ]
    picks = clv_picks.scan_quotes(quotes)
    assert len(picks) == 2
    by_m = {p.matchup: p for p in picks}
    assert by_m["LAD @ SD"].book == "betmgm"
    assert by_m["LAD @ SD"].layoff_note == ""
    assert by_m["ATL @ PHI"].book == "draftkings"
    assert "projected" in by_m["ATL @ PHI"].layoff_note

    posted_only = clv_picks.scan_quotes(quotes, require_posted_lineup=True)
    assert len(posted_only) == 1
    assert posted_only[0].matchup == "LAD @ SD"


def test_clv_backtest_ledger_and_save_load(tmp_path: Path) -> None:
    rows = [
        _ledger_row(
            book="betmgm",
            odds="-105",
            fair_prob="0.53",
            close_prob="0.54",
            result="win",
            lineup_status="posted",
            clv_quarantine="clean",
        ),
        _ledger_row(
            book="draftkings",
            odds="+110",
            fair_prob="0.50",
            close_prob="0.51",
            result="win",
            lineup_status="projected",
            clv_quarantine="clean",
        ),
        # Blank lineup -> classified as "unknown", NOT "clean"
        _ledger_row(
            book="betmgm",
            odds="-105",
            fair_prob="0.53",
            close_prob="0.54",
            result="win",
            lineup_status="",
            clv_quarantine="clean",
        ),
        # Unstamped legacy close -> excluded (only judged "clean" closes count)
        _ledger_row(
            book="betmgm",
            odds="-105",
            fair_prob="0.53",
            close_prob="0.60",
            result="win",
            clv_quarantine="",
        ),
        # batter_hr -> excluded even when marked clean
        _ledger_row(
            market="batter_hr",
            book="betmgm",
            odds="-105",
            fair_prob="0.55",
            close_prob="0.55",
            result="loss",
            clv_quarantine="clean",
        ),
        # One-way quote (missing under_odds) -> excluded from backtest
        _ledger_row(
            book="betmgm",
            odds="-105",
            under_odds="",
            fair_prob="0.55",
            close_prob="0.55",
            result="loss",
            clv_quarantine="clean",
        ),
        _ledger_row(
            book="betrivers", odds="-105", fair_prob="0.55", close_prob="0.55", result="loss"
        ),
        _ledger_row(
            book="betmgm",
            odds="-105",
            fair_prob="0.55",
            close_prob="0.55",
            result="loss",
            clv_quarantine="stale",
        ),
    ]
    ledger_path = tmp_path / "ledger.csv"
    with ledger_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    bt = clv_picks.backtest_ledger(ledger_path)
    assert bt.overall.n == 3
    assert bt.overall.close_n == 3
    assert bt.overall.roi > 0
    assert bt.overall.close_roi > 0
    assert {p.market: p.n for p in bt.by_layoff} == {
        clv_picks.LAYOFF_CLEAN: 1,
        clv_picks.LAYOFF_AVOID: 1,
        clv_picks.LAYOFF_UNKNOWN: 1,
    }
    txt = clv_picks.render_backtest_text(bt)
    assert "MLB Sharp-Dislocation (+CLV) Offline Backtest" in txt
    assert "By posted-lineup + BAT X screen:" in txt


def test_mlb_layoff_filter_posted_batx_unknown_and_game_markets(tmp_path: Path) -> None:
    clean_prop = CandidateQuote(
        date="2027-04-10",
        matchup="NYY @ BOS",
        market="batter_h",
        selection="Judge H u1.5",
        line="1.5",
        book="betmgm",
        odds=-105.0,
        fair_prob=0.54,
        two_sided=True,
        lineup_status="posted",
        batx_prob=None,  # missing BAT X stays clean on posted prop
    )
    game_ignores_batx = CandidateQuote(
        date="2027-04-10",
        matchup="LAD @ SD",
        market="game_ml",
        selection="LAD",
        line="",
        book="betmgm",
        odds=-105.0,
        fair_prob=0.54,
        two_sided=True,
        lineup_status="posted",
        batx_prob=0.40,  # game markets never apply BAT X check
    )
    batx_trap_prop = CandidateQuote(
        date="2027-04-10",
        matchup="CHC @ STL",
        market="batter_tb",
        selection="Hitter TB u1.5",
        line="1.5",
        book="draftkings",
        odds=-105.0,
        fair_prob=0.54,
        two_sided=True,
        lineup_status="posted",
        batx_prob=0.48,
    )
    blank_lineup = CandidateQuote(
        date="2027-04-10",
        matchup="ATL @ PHI",
        market="pitcher_k",
        selection="Ace K u5.5",
        line="5.5",
        book="draftkings",
        odds=-105.0,
        fair_prob=0.54,
        two_sided=True,
        lineup_status="",
    )
    all_picks = clv_picks.scan_quotes([clean_prop, game_ignores_batx, batx_trap_prop, blank_lineup])
    assert len(all_picks) == 4
    by_m = {p.matchup: p for p in all_picks}
    assert by_m["NYY @ BOS"].layoff_status == clv_picks.LAYOFF_CLEAN
    assert by_m["LAD @ SD"].layoff_status == clv_picks.LAYOFF_CLEAN
    assert by_m["CHC @ STL"].layoff_status == clv_picks.LAYOFF_AVOID
    assert by_m["ATL @ PHI"].layoff_status == clv_picks.LAYOFF_UNKNOWN

    clean_only = clv_picks.scan_quotes(
        [clean_prop, game_ignores_batx, batx_trap_prop, blank_lineup],
        require_clean_layoff=True,
    )
    assert {p.matchup for p in clean_only} == {"NYY @ BOS", "LAD @ SD"}

    saved = clv_picks.save_picks(all_picks, tmp_path / "clv_picks" / "2027-04-10.json")
    assert clv_picks.load_picks(saved) == all_picks
