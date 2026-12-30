"""SMTP delivery for the every-3-weeks multi-league editorial PDF guides."""

from __future__ import annotations

import os
import smtplib
import ssl
from collections.abc import Sequence
from datetime import date as Date
from email.message import EmailMessage
from pathlib import Path

from engine_common.guides.render import EditorialGuide


class EmailConfigError(RuntimeError):
    """Raised when required SMTP credentials or recipient settings are missing."""


def resolve_email_config(to_override: str | None = None) -> tuple[str, str, str, str, int]:
    user = os.environ.get("GMAIL_USER", "").strip()
    password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    to_addr = (
        (to_override or "").strip()
        or os.environ.get("PAYOFF_GUIDES_EMAIL_TO", "").strip()
        or os.environ.get("MLB_EMAIL_TO", "").strip()
        or user
    )
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    port = int(os.environ.get("SMTP_PORT", "465"))
    if not user or not password:
        raise EmailConfigError("GMAIL_USER and GMAIL_APP_PASSWORD must be set to send email.")
    if not to_addr:
        raise EmailConfigError("No recipient configured (set PAYOFF_GUIDES_EMAIL_TO or GMAIL_USER).")
    return user, password, to_addr, host, port


def build_message(
    items: Sequence[tuple[EditorialGuide, Path]],
    *,
    as_of: Date,
    sender: str,
    recipient: str,
) -> EmailMessage:
    league_names = ", ".join(g.league.upper() for g, _ in items)
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = f"Payoff Pitch 3-Week Betting Guides ({as_of.isoformat()}) — {league_names}"

    lines = [
        f"Payoff Pitch 3-Week Editorial Betting Guides ({as_of.isoformat()})",
        "",
        "Attached are the latest plain-English betting guides generated from each active league's graded audit:",
        "",
    ]
    for guide, pdf_path in items:
        lines.append(f"- {guide.league.upper()}: {guide.headline_summary} ({pdf_path.name})")
    lines.extend(
        [
            "",
            "Sent automatically every 3 weeks by Payoff Pitch.",
        ]
    )
    msg.set_content("\n".join(lines))

    for _, pdf_path in items:
        msg.add_attachment(
            pdf_path.read_bytes(),
            maintype="application",
            subtype="pdf",
            filename=pdf_path.name,
        )
    return msg


def send_guides(
    items: Sequence[tuple[EditorialGuide, Path]],
    *,
    as_of: Date,
    to_override: str | None = None,
) -> str:
    if not items:
        raise ValueError("No guide PDFs to send.")
    user, password, recipient, host, port = resolve_email_config(to_override)
    msg = build_message(items, as_of=as_of, sender=user, recipient=recipient)
    if port == 465:
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=30) as smtp:
            smtp.login(user, password)
            smtp.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=30) as smtp:
            smtp.ehlo()
            if not smtp.has_extn("starttls"):
                raise RuntimeError(
                    f"SMTP server {host}:{port} does not advertise STARTTLS; "
                    "refusing plaintext transmission."
                )
            smtp.starttls(context=ssl.create_default_context())
            smtp.ehlo()
            if user and password:
                smtp.login(user, password)
            smtp.send_message(msg)
    return recipient
