"""CLI entry point (`payoff-guides`) for every-3-weeks multi-league PDF guides."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import date as Date
from pathlib import Path

from engine_common.guides import DEFAULT_INTERVAL_DAYS, LEAGUES, collectors, render
from engine_common.guides import cadence as cadence_mod
from engine_common.guides import email as email_mod

log = logging.getLogger("payoff_guides")


def default_output_dir() -> Path:
    raw = os.environ.get("PAYOFF_GUIDES_OUT_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".payoff_pitch" / "guides"


def run_guides(
    *,
    leagues: Sequence[str] = LEAGUES,
    as_of: Date | None = None,
    out_dir: Path | None = None,
    data_root: Path | None = None,
    if_due: bool = False,
    force: bool = False,
    interval_days: int = DEFAULT_INTERVAL_DAYS,
    max_age_days: int = 45,
    include_stale: bool = False,
    send_email: bool = False,
    to_override: str | None = None,
    state_path: Path | None = None,
) -> list[tuple[render.EditorialGuide, Path]]:
    today = as_of or Date.today()
    if if_due and not force and not cadence_mod.is_due(
        today, interval_days=interval_days, path=state_path
    ):
        wait = cadence_mod.days_until_due(today, interval_days=interval_days, path=state_path)
        print(f"payoff-guides: not due yet ({wait} day(s) until next {interval_days}-day send).")
        return []

    target_dir = out_dir or default_output_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    built: list[tuple[render.EditorialGuide, Path]] = []
    for lg in leagues:
        guide = collectors.collect_guide(
            lg,
            today,
            data_root=data_root,
            max_age_days=max_age_days,
            include_stale=include_stale,
        )
        if guide is None:
            print(f"payoff-guides: skipped {lg.upper()} (no recent graded ledger data).")
            continue
        pdf_path = target_dir / guide.pdf_name(today.isoformat())
        render.write_pdf(guide, pdf_path)
        print(f"payoff-guides: wrote {pdf_path} ({guide.headline_summary})")
        built.append((guide, pdf_path))

    if not built:
        print("payoff-guides: no active leagues had graded data; nothing emailed.")
        return []

    recipient = ""
    if send_email:
        recipient = email_mod.send_guides(built, as_of=today, to_override=to_override)
        print(f"payoff-guides: emailed {len(built)} PDF(s) -> {recipient}")

    # Only advance the 21-day cadence stamp after delivery (or local build if --no-email)
    if if_due or send_email:
        cadence_mod.mark_sent(
            today,
            leagues=tuple(g.league for g, _ in built),
            recipient=recipient,
            path=state_path,
        )
    return built


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="payoff-guides",
        description="Generate and email VSiN/RotoWire-style editorial PDF betting guides every 3 weeks.",
    )
    p.add_argument(
        "--leagues",
        default=",".join(LEAGUES),
        help=f"Comma-separated leagues to include (default: {','.join(LEAGUES)})",
    )
    p.add_argument(
        "--as-of",
        default=None,
        help="Override report date (YYYY-MM-DD, default: today)",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for generated PDFs (default: ~/.payoff_pitch/guides)",
    )
    p.add_argument(
        "--data-root",
        default=None,
        help="Optional parent dir containing per-league subdirectories (for offline/test runs)",
    )
    p.add_argument(
        "--if-due",
        action="store_true",
        help="Run only if at least --interval-days have elapsed since the last send",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Ignore the 21-day cadence check even when --if-due is set",
    )
    p.add_argument(
        "--interval-days",
        type=int,
        default=DEFAULT_INTERVAL_DAYS,
        help=f"Cadence interval in days (default: {DEFAULT_INTERVAL_DAYS})",
    )
    p.add_argument(
        "--max-age-days",
        type=int,
        default=45,
        help="Skip leagues whose latest graded game is older than N days (default: 45)",
    )
    p.add_argument(
        "--include-stale",
        action="store_true",
        help="Include off-season/stale leagues regardless of --max-age-days",
    )
    p.add_argument(
        "--email",
        action="store_true",
        help="Email all generated PDFs using GMAIL_USER / GMAIL_APP_PASSWORD",
    )
    p.add_argument(
        "--to",
        default=None,
        help="Override recipient email address",
    )
    p.add_argument(
        "--state-file",
        default=None,
        help="Override cadence state JSON file path",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    leagues = [x.strip().lower() for x in args.leagues.split(",") if x.strip()]
    as_of = Date.fromisoformat(args.as_of) if args.as_of else Date.today()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else None
    data_root = Path(args.data_root).expanduser() if args.data_root else None
    state_path = Path(args.state_file).expanduser() if args.state_file else None
    try:
        run_guides(
            leagues=leagues,
            as_of=as_of,
            out_dir=out_dir,
            data_root=data_root,
            if_due=args.if_due,
            force=args.force,
            interval_days=args.interval_days,
            max_age_days=args.max_age_days,
            include_stale=args.include_stale,
            send_email=args.email,
            to_override=args.to,
            state_path=state_path,
        )
    except email_mod.EmailConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
