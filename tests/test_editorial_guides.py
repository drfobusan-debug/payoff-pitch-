"""Tests for the every-3-weeks multi-league editorial PDF guide pipeline."""

from __future__ import annotations

import csv
import smtplib
from datetime import date as Date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pypdf import PdfReader

from engine_common.guides import cadence, cli, collectors, render
from engine_common.guides import email as email_mod


def _sample_guide(league: str = "nfl") -> render.EditorialGuide:
    return render.EditorialGuide(
        league=league,
        kicker="Test Kicker",
        title="Test Editorial Guide",
        dek="Plain-English test summary.",
        byline="By the Numbers Desk · 2026-12-30",
        footer="Payoff Pitch · Test Guide",
        headline_summary="10-5 buys (+4.20u, +28.0% ROI)",
        stat_cards=(
            render.StatCard("10-5", "Graded Buys", "+4.20u", "good"),
            render.StatCard("-4.1%", "Board Vig", "Main lines", "warn"),
        ),
        intro=("Intro paragraph explaining the season audit.",),
        sections=(
            render.Section(
                heading="1. Market Breakdown",
                paragraphs=("Summary of markets.",),
                table=render.TableBlock(
                    headers=("Market", "N", "ROI"),
                    rows=(("Totals", "15", "+12.5%"), ("Spreads", "20", "-4.0%")),
                    numeric_cols=frozenset({1, 2}),
                ),
                callout=render.CalloutBlock("Key Takeaway", "Shop prices.", "good"),
            ),
        ),
        checklist_title="Pre-Bet Checklist",
        checklist=("Check lineups.", "Shop prices."),
        disclaimer="Informational only.",
    )


def test_cadence_21_day_cycle(tmp_path: Path) -> None:
    state = tmp_path / "guides_cadence.json"
    d0 = Date(2026, 12, 30)
    assert cadence.is_due(d0, interval_days=21, path=state) is True
    assert cadence.days_until_due(d0, interval_days=21, path=state) == 0

    cadence.mark_sent(d0, leagues=("cfb", "nba"), recipient="test@example.com", path=state)
    loaded = cadence.load_state(state)
    assert loaded.last_sent == d0
    assert loaded.leagues == ("cfb", "nba")
    assert loaded.recipient == "test@example.com"

    assert cadence.is_due(Date(2027, 1, 19), interval_days=21, path=state) is False
    assert cadence.days_until_due(Date(2027, 1, 19), interval_days=21, path=state) == 1
    assert cadence.is_due(Date(2027, 1, 20), interval_days=21, path=state) is True


def test_render_html_and_pdf(tmp_path: Path) -> None:
    guide = _sample_guide("nhl")
    html = render.render_html(guide)
    assert "Test Editorial Guide" in html
    assert "+12.5%" in html
    assert "-4.0%" in html

    pdf_path = tmp_path / guide.pdf_name("2026-12-30")
    render.write_pdf(guide, pdf_path)
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 1000
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 1
    text = reader.pages[0].extract_text() or ""
    assert "Test Editorial Guide" in text


def test_email_builds_and_attaches_pdfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g1 = _sample_guide("cfb")
    g2 = _sample_guide("nba")
    p1 = tmp_path / g1.pdf_name("2026-12-30")
    p2 = tmp_path / g2.pdf_name("2026-12-30")
    p1.write_bytes(b"%PDF-1.4 dummy-cfb")
    p2.write_bytes(b"%PDF-1.4 dummy-nba")

    monkeypatch.setenv("GMAIL_USER", "sender@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "app-pass")
    monkeypatch.setenv("PAYOFF_GUIDES_EMAIL_TO", "reader@example.com")
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "465")

    fake_smtp = MagicMock()
    fake_smtp.__enter__.return_value = fake_smtp
    with patch.object(smtplib, "SMTP_SSL", return_value=fake_smtp) as mock_ssl:
        rcpt = email_mod.send_guides([(g1, p1), (g2, p2)], as_of=Date(2026, 12, 30))

    assert rcpt == "reader@example.com"
    mock_ssl.assert_called_once()
    fake_smtp.login.assert_called_once_with("sender@example.com", "app-pass")
    sent_msg = fake_smtp.send_message.call_args[0][0]
    assert sent_msg["To"] == "reader@example.com"
    assert "CFB, NBA" in sent_msg["Subject"]
    attachments = [part.get_filename() for part in sent_msg.iter_attachments()]
    assert attachments == [p1.name, p2.name]


def test_mlb_and_nfl_collectors_and_cadence_guard(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    mlb_dir = data_root / "mlb"
    mlb_dir.mkdir(parents=True)
    with (mlb_dir / "ledger.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["date", "tier", "market", "result", "pnl"])
        w.writeheader()
        w.writerow({"date": "2026-12-20", "tier": "Strong buy", "market": "moneyline", "result": "win", "pnl": "0.95"})
        w.writerow({"date": "2026-12-21", "tier": "Pass", "market": "total", "result": "loss", "pnl": "-1.0"})

    state = tmp_path / "cadence.json"
    out_dir = tmp_path / "out"

    # First run with --if-due should generate MLB PDF and stamp cadence
    built = cli.run_guides(
        leagues=("mlb",),
        as_of=Date(2026, 12, 30),
        out_dir=out_dir,
        data_root=data_root,
        if_due=True,
        send_email=False,
        state_path=state,
    )
    assert len(built) == 1
    assert built[0][1].exists()
    assert cadence.load_state(state).last_sent == Date(2026, 12, 30)

    # 10 days later: --if-due skips
    skipped = cli.run_guides(
        leagues=("mlb",),
        as_of=Date(2027, 1, 9),
        out_dir=out_dir,
        data_root=data_root,
        if_due=True,
        send_email=False,
        state_path=state,
    )
    assert skipped == []

    # 21 days later: due again (stale guard skips if max_age_days exceeded unless include_stale=True)
    stale_skip = cli.run_guides(
        leagues=("mlb",),
        as_of=Date(2027, 2, 20),
        out_dir=out_dir,
        data_root=data_root,
        if_due=True,
        max_age_days=30,
        send_email=False,
        state_path=state,
    )
    assert stale_skip == []

    forced = collectors.collect_guide(
        "mlb", Date(2027, 2, 20), data_root=data_root, max_age_days=30, include_stale=True
    )
    assert forced is not None
    assert forced.league == "mlb"


def test_email_refuses_plaintext_smtp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = _sample_guide("cfb")
    p = tmp_path / g.pdf_name("2026-12-30")
    p.write_bytes(b"%PDF-1.4 dummy")
    monkeypatch.setenv("GMAIL_USER", "sender@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "app-pass")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")

    fake_smtp = MagicMock()
    fake_smtp.__enter__.return_value = fake_smtp
    fake_smtp.has_extn.return_value = False
    with patch.object(smtplib, "SMTP", return_value=fake_smtp):
        with pytest.raises(RuntimeError, match="STARTTLS"):
            email_mod.send_guides([(g, p)], as_of=Date(2026, 12, 30))


def test_live_layout_paths_and_configured_data_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Configured env overrides are honored by _league_dir when data_root is None
    nba_custom = tmp_path / "custom_nba"
    cfb_custom = tmp_path / "custom_cfb"
    mlb_custom = tmp_path / "custom_mlb"
    monkeypatch.setenv("NBAE_DATA_DIR", str(nba_custom))
    monkeypatch.setenv("CFBE_DATA_DIR", str(cfb_custom))
    monkeypatch.setenv("MLBE_DATA_DIR", str(mlb_custom))
    assert collectors._league_dir("nba", None) == nba_custom
    assert collectors._league_dir("cfb", None) == cfb_custom
    assert collectors._league_dir("mlb", None) == mlb_custom

    # MLB reads audit/ledger.csv in the standard live layout
    audit_dir = mlb_custom / "audit"
    audit_dir.mkdir(parents=True)
    with (audit_dir / "ledger.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["date", "tier", "market", "result", "pnl"])
        w.writeheader()
        w.writerow({"date": "2026-12-25", "tier": "Strong buy", "market": "total", "result": "win", "pnl": "0.91"})
    guide = collectors.collect_guide("mlb", Date(2026, 12, 30))
    assert guide is not None
    assert "1-0" in guide.headline_summary

