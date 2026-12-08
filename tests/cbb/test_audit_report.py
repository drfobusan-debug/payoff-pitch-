from __future__ import annotations

import argparse
from datetime import date as Date
from pathlib import Path

import pytest

from cbb_engine import audit, audit_report, cli
from engine_runtime import ledger

DAY = Date(2026, 11, 20)


def _row(day: str, eid: str, *, side: str = "over", outcome: str = "win", status: str = "live",
         market: str = "game_total", tier: str = "Moderate buy", gates: list[str] | None = None,
         clv: float | None = None, edge: float = 0.025, book: str = "draftkings") -> ledger.Row:
    r = ledger.Row(slate_date=day, event_id=eid, tip_utc=f"{day}T23:00:00Z", market=market, side=side,
                   line=140.5, book=book, pass_id="p", pass_kind="featured", bet_of_record=True,
                   status=status, american=-110, p_fair=0.5, p_model=0.52, tier=tier, edge=edge,
                   gates=list(gates or []))
    r.outcome, r.pnl, r.clv_consensus = outcome, audit.pnl(r, outcome), clv
    r.close_status = "pre_tip" if clv is not None else "pulled"
    return r


def _ledger() -> dict[str, list[ledger.Row]]:
    return {
        "2026-11-05": [_row("2026-11-05", "a", outcome="loss", clv=-1.0), _row("2026-11-05", "b", clv=2.0)],
        "2026-11-18": [
            _row("2026-11-18", "c", clv=1.0, tier="Strong buy", edge=0.06),
            _row("2026-11-18", "d", outcome="push"),
            _row("2026-11-18", "e", market="game_ats", side="home", status="research"),
            _row("2026-11-18", "f", tier="Pass", gates=["thin_market"], outcome="loss"),
        ],
        "2026-11-25": [_row("2026-11-25", "g")],  # after the audit day: never counted
    }


def test_segment_record_units_breakeven_and_clv() -> None:
    s = audit_report.segment("x", _ledger()["2026-11-05"])
    assert (s.record, s.n, s.units) == ("1-1", 2, round(100 / 110 - 1, 3))
    assert s.breakeven == pytest.approx(110 / 210)
    assert (s.clv_n, s.clv, s.beat) == (2, 0.5, 0.5)
    assert s.lo < s.roi < s.hi and s.verdict == "underpowered (2/100)"


def test_build_splits_last_seven_from_season_and_live_from_research_and_passes() -> None:
    rep = audit_report.build(_ledger(), DAY, checklist_lines=["LIVE CARD ALLOWED"])
    week, season, checks = rep.sections
    assert week.title.startswith("Last 7 days (2026-11-14") and season.title == "Season to date"
    live = {t.title: t for t in season.tables}["Live buys (full-game totals at DraftKings / BetMGM)"]
    assert live.rows[0][:3] == ("all live buys", "4", "2-1-1")  # the Pass and the research buy are out
    assert {r[0]: r[2] for r in live.rows}["Strong buy"] == "1-0"
    wk = {t.title: t for t in week.tables}["Live buys (full-game totals at DraftKings / BetMGM)"]
    assert wk.rows[0][2] == "1-0-1"
    paper = {t.title: t for t in season.tables}["Would-be buys in research markets (cleared every gate; not bet)"]
    assert [r[:3] for r in paper.rows] == [("game_ats", "1", "1-0")]
    assert checks.lines == ["LIVE CARD ALLOWED"]
    assert rep.subject == "CBB audit 2026-11-20 -- season buys 2-1-1, +0.82u [paper]"
    assert any("underpowered (3/100)" in f for f in rep.findings)
    text = audit_report.render_text(rep)
    assert "Grading coverage" in text and "2026-11-25" not in text


def test_empty_ledger_reports_nothing_graded_and_flags_ungraded_slates() -> None:
    r = _row("2026-11-01", "a", outcome="")
    r.pnl = None
    rep = audit_report.build({"2026-11-01": [r]}, DAY, bands=None)
    assert rep.findings[0] == "No graded live buys yet this season."
    assert any("nothing graded (2026-11-01)" in f for f in rep.findings)
    page = audit_report.render_html(rep)
    assert page.startswith("<!DOCTYPE html>") and "bands unavailable" in page


def test_capture_by_tip_day_flags_no_card_thin_card_and_missing_closes() -> None:
    rows = [_row("2026-11-17", e, clv=1.0) for e in "abcde"]
    rows += [_row("2026-11-19", "f", clv=1.0), _row("2026-11-19", "g")]  # 1 of 2 carded games closed
    listed = {"2026-11-17": set("abcde"), "2026-11-18": set("xyz"), "2026-11-19": set("fg") | set("pqrs")}
    cap = {c[0]: c for c in audit_report.capture(rows, listed, DAY)}
    assert list(cap) == ["2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]
    assert cap["2026-11-17"] == ("2026-11-17", "5", "5", "5 (100%)", "ok")
    assert cap["2026-11-18"][4] == "no card (3 games listed)"
    assert cap["2026-11-19"][4] == "card 2/6, close 1/2"
    assert cap["2026-11-20"][1:] == ("-", "0", "0", "no card")
    rep = audit_report.build({"2026-11-17": rows[:5], "2026-11-19": rows[5:]}, DAY, listed=listed)
    alarm = next(f for f in rep.findings if f.startswith("Capture outage"))
    assert "3 of the last 7 tip days" in alarm and "2026-11-19 (card 2/6, close 1/2)" in alarm


def test_capture_flags_listed_days_before_the_first_card() -> None:
    cap = audit_report.capture([], {"2026-11-19": set("ab")}, DAY)
    assert [c[4] for c in cap] == ["no card (2 games listed)", "no card"]


def test_capture_skips_rows_without_a_valid_tip() -> None:
    bad = _row("2026-11-19", "a")
    bad.tip_utc = "TBD"
    cap = audit_report.capture([bad], {"": {"b"}, "2026-11-19": {"c"}}, DAY)
    assert [c[0] for c in cap] == ["2026-11-19", "2026-11-20"]


def test_capture_counts_a_rescheduled_card_on_its_new_tip_day() -> None:
    rows = [_row("2026-11-19", "a", clv=1.0)]
    cap = {c[0]: c for c in audit_report.capture(rows, {"2026-11-20": {"a"}}, DAY)}
    assert "2026-11-19" not in cap and cap["2026-11-20"][1:] == ("1", "1", "1 (100%)", "ok")


def test_listed_games_buckets_quoted_events_by_latest_tip(tmp_path: Path) -> None:
    from engine_runtime import quotes

    def q(eid: str, tip: str, at: str) -> quotes.Quote:
        return quotes.Quote(at, "2026-11-19", eid, tip, "game_total", "over", "", 140.5, "draftkings",
                            -110, -110, f"board_{at}", "board")

    quotes.write_shard(tmp_path, "cbb", "2026-11-19",
                       [q("e1", "2026-11-19T23:00:00Z", "2026-11-19T12:00:00Z"),
                        q("e2", "2026-11-20T01:00:00Z", "2026-11-19T12:00:00Z")],
                       pass_id="board_a", pass_kind="board")
    quotes.write_shard(tmp_path, "cbb", "2026-11-19",  # e2 moved to the next ET night
                       [q("e2", "2026-11-21T01:00:00Z", "2026-11-19T18:00:00Z")],
                       pass_id="board_b", pass_kind="board")
    assert audit.listed_games(tmp_path, "2026-11-21") == {"2026-11-19": {"e1"}, "2026-11-20": {"e2"}}
    assert audit.listed_games(tmp_path, "2026-11-19") == {"2026-11-19": {"e1"}}
    (tmp_path / "quotes" / "cbb" / "2026-11-19" / "torn.parquet").write_bytes(b"PAR1 truncated")
    torn: list[str] = []
    assert audit.listed_games(tmp_path, "2026-11-19", torn) == {"2026-11-19": {"e1"}} and torn == ["2026-11-19"]
    rep = audit_report.build({}, Date(2026, 11, 20), listed={}, torn=torn)
    assert any(f.startswith("Quote shard(s) unreadable for slate day(s) 2026-11-19") for f in rep.findings)


def test_html_renders_to_pdf() -> None:
    pytest.importorskip("weasyprint")
    from cbb_engine.output import pdf

    try:
        body = pdf.render_pdf(audit_report.render_html(audit_report.build(_ledger(), DAY)))
    except OSError as exc:  # native Pango/GLib missing on this box
        pytest.skip(str(exc))
    assert body[:4] == b"%PDF"


def _run_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, pdf_ok: bool) -> dict[str, Path]:
    monkeypatch.setenv("ENGINE_RUNTIME_DIR", str(tmp_path / "rt"))
    monkeypatch.setenv("CBBE_DATA_DIR", str(tmp_path / "data"))
    day = "2026-11-18"
    ledger.write_once(tmp_path / "rt", "cbb", day, "p", [_row(day, "c", outcome="", clv=None)])
    sent: dict[str, Path] = {}
    monkeypatch.setattr(cli.checklist, "run", lambda *a, **k: [])
    monkeypatch.setattr(cli.checklist, "render", lambda *a, **k: "LIVE CARD ALLOWED")
    monkeypatch.setattr(cli, "_season_bands", lambda *a: [])

    def render(page: str) -> bytes:
        if not pdf_ok:
            raise OSError("no pango")
        return b"%PDF-fake"

    monkeypatch.setattr(cli.pdf, "render_pdf", render)
    monkeypatch.setattr(cli.email, "send", lambda cfg, **k: sent.update(k["paths"]) or "me@x")
    args = argparse.Namespace(date=day, offline=True, time_travel=False, email=True, to=None)
    assert cli.cmd_audit(args) == 0
    assert (tmp_path / "data" / "audit" / f"{day}.json").exists()
    assert (tmp_path / "data" / "audit" / f"cbb_audit_{day}.html").exists()
    return sent


def test_cmd_audit_emails_the_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _run_audit(tmp_path, monkeypatch, pdf_ok=True)
    assert list(sent) == ["audit_pdf"] and sent["audit_pdf"].read_bytes() == b"%PDF-fake"


def test_cmd_audit_falls_back_to_html_when_the_pdf_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _run_audit(tmp_path, monkeypatch, pdf_ok=False)
    assert list(sent) == ["audit_html"]


def test_a_buy_repeated_on_the_next_slate_counts_once() -> None:
    first, again = _row("2026-11-05", "a"), _row("2026-11-06", "a")
    first.tip_utc = again.tip_utc = "2026-11-06T00:30:00Z"  # Nov 5, 7:30 pm ET
    (r,) = audit_report.live_buys([first, again])
    assert r.slate_date == "2026-11-05"
    assert int(audit_report.briers([first, again])[0][1]) == 1
    assert [c[1] for c in audit_report.coverage([first, again])] == ["1", "1"]  # per-slate coverage is untouched


def test_coverage_counts_ungraded_games_that_tip_on_a_later_slate() -> None:
    today, later, missed = _row("2026-11-05", "a"), _row("2026-11-05", "b", outcome=""), _row("2026-11-05", "c", outcome="")
    later.tip_utc = "2026-11-07T00:00:00Z"  # Nov 6, 7 pm ET: priced in advance, graded on its own day
    ((_, n, graded, tips_later, *_),) = audit_report.coverage([today, later, missed])
    assert (n, graded, tips_later) == ("3", "1", "1")  # the third row is a real miss


def test_build_lists_the_team_screens_against_the_no_edge_baseline() -> None:
    from cbb_engine import teamscreen
    from engine_common.bands import BandRead

    pooled = BandRead(teamscreen.ALL_SCREENS, [0.91, -1.0, -1.0], [0.91, -2.0], [-0.03, -0.03, -0.03], [-0.03, -0.06])
    rep = audit_report.build(_ledger(), DAY, screens=[pooled])
    table = next(t for s in rep.sections for t in s.tables if t.title.startswith("Team screens since"))
    assert table.rows[0][:6] == (teamscreen.ALL_SCREENS, "3", "1-2", "-1.1", "-36.3%", "-0.1")
    assert any("Team screens pooled" in f and "-0.1u expected from luck alone" in f for f in rep.findings)
    none = audit_report.build(_ledger(), DAY)
    assert any("team-screen record unavailable" in t.note for s in none.sections for t in s.tables)
