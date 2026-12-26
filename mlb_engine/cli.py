"""Command-line entrypoint: `mlb-engine run` and `mlb-engine audit`."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from pathlib import Path

from engine_common.podcasts.picks import load_ledger as load_podcast_ledger
from mlb_engine.audit import closetest, histograms, reaction, tape, watchlist
from mlb_engine.audit import funnel as funnel_report
from mlb_engine.audit.analysis import (
    dog_vs_favorite,
    price_bucket_findings,
    price_buckets,
    prop_insights,
)
from mlb_engine.audit.clv import (
    attach_clv,
    close_due,
    closing_quotes,
    clv_rows,
    judged_line,
    load_closing,
    merge_closing,
    overround_by_market,
    save_closing,
    summarize,
)
from mlb_engine.audit.grade import LOSS, WIN, grade
from mlb_engine.audit.ledger import (
    LedgerEntry,
    daily_engine_metrics,
    daily_rollup,
    engine_metrics,
    engine_rows,
    entries_from_graded,
    gate_metrics,
    load_ledger,
    one_side_per_prop,
    overall_metrics,
    prop_metrics,
    runline_metrics,
    update_ledger,
)
from mlb_engine.audit.lineups import (
    captures_from_slate,
    load_lineups,
    merge_lineups,
    save_lineups,
)
from mlb_engine.audit.outside import entries_from_picks, head_to_head
from mlb_engine.audit.probation import (
    WATCHING,
    candidate_probation,
    market_probation,
    screen_probation,
)
from mlb_engine.audit.scorecard import append_scorecard, build_scorecard
from mlb_engine.calibration import (
    FEATURE_BASIS,
    FEATURE_BASIS_SINCE,
    Calibrator,
    IsotonicMap,
    StoredMaps,
    read_stored,
)
from mlb_engine.config import Config, default_ros_prior_path, load_config
from mlb_engine.data import ros_prior, vsin_bets
from mlb_engine.data.batx import annotate as annotate_batx
from mlb_engine.data.batx import load_rows as load_batx_rows
from mlb_engine.data.collapse import capture_slate
from mlb_engine.data.evanalytics import annotate as annotate_eva
from mlb_engine.data.evanalytics import load_board
from mlb_engine.data.fangraphs import FanGraphsClient
from mlb_engine.data.mlb_statsapi import MLBStatsClient
from mlb_engine.data.oddsapi import DEFAULT_PROP_MARKETS, OddsAPIClient
from mlb_engine.data.opta import (
    OptaClient,
    annotate,
    load_rows,
    merge_rows,
    save_rows,
)
from mlb_engine.data.propicks import annotate as annotate_propicks
from mlb_engine.data.propicks import fetch as fetch_propicks
from mlb_engine.data.propicks import load_picks as load_propicks
from mlb_engine.data.propicks import merge_picks as merge_propicks
from mlb_engine.data.propicks import save_picks as save_propicks
from mlb_engine.data.results import GameResult, fetch_result
from mlb_engine.data.rotowire import RotowireClient
from mlb_engine.data.statcast import StatcastRepository
from mlb_engine.data.teamrankings import (
    TeamRankingsClient,
    load_picks,
    load_ratings,
    merge_picks,
    merge_ratings,
    save_picks,
    save_ratings,
)
from mlb_engine.data.teamrankings import annotate as annotate_tr
from mlb_engine.data.vsin import VSINClient
from mlb_engine.features.team_form import build_team_forms, compute_luck_gaps, save_team_forms
from mlb_engine.filters.weather import WeatherProvider
from mlb_engine.market.tiers import Tier
from mlb_engine.output.audit_insight import generate_audit_insight
from mlb_engine.output.card import build_cards, render_html, render_markdown, render_pdf
from mlb_engine.output.daily_preview import generate_daily_preview
from mlb_engine.output.email import EmailNotConfigured, attachment_budget, send_card_email
from mlb_engine.output.excel import write_ledger_parts, write_ledger_workbook, write_workbook
from mlb_engine.output.regression_article import build_article_pdf
from mlb_engine.output.regression_radar import generate_radar_pdf
from mlb_engine.output.regression_radar import render_html as render_radar_html
from mlb_engine.output.regression_radar import render_markdown as render_radar_markdown
from mlb_engine.output.report import (
    PdfNotAvailable,
    build_report_data,
    daily_entries,
    render_html_report,
    render_markdown_report,
    weekly_entries,
)
from mlb_engine.output.report import render_pdf as render_report_pdf
from mlb_engine.pipeline import Pipeline, PipelineDeps, calibration_source, load_calibrator
from mlb_engine.preview import GamePreview, load_previews, save_previews
from mlb_engine.recommendations import Recommendation, load_json, save_json
from mlb_engine.schemas import Slate
from mlb_engine.state import (
    PREGAME_SUFFIX,
    STATE_BRANCH,
    auto_pull,
    auto_push,
    merged_card,
    pull_state,
    push_state,
    write_card,
)


def _parse_date(s: str | None, default: Date) -> Date:
    return Date.fromisoformat(s) if s else default


def _write_quotes_template(recs, path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matchup", "market", "selection", "book", "american", "handle_pct", "bets_pct"])
        for r in recs:
            key = (r.matchup, r.market, r.selection)
            if key in seen:
                continue
            seen.add(key)
            w.writerow([r.matchup, r.market, r.selection, "draftkings", "", "", ""])


def _watchlist(cfg: Config, slate_date: Date) -> watchlist.Watchlist | None:
    """The card's "What we're watching" block; a failure drops the block, never the card."""
    from mlb_engine.output.daily_worksheet import WEIGHTS_VERSION

    # Every season since the bands were registered, so a 2028 card still reads 2027's rows.
    first = int(watchlist.REGISTERED[:4])
    try:
        get = MLBStatsClient()._get
        schedule = [
            g
            for season in range(first, slate_date.year + 1)
            for g in watchlist.fetch_schedule(get, season, cfg.audit_dir)
        ]
    except Exception as exc:  # noqa: BLE001 - the schedule bands just read nothing
        logging.getLogger(__name__).warning("watchlist: no schedule (%s)", exc)
        schedule = []
    try:
        return watchlist.build(cfg.audit_dir, schedule, WEIGHTS_VERSION)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("watchlist not built (%s); card goes without it", exc)
        return None


def _generate_card(
    recs: list[Recommendation],
    slate_date: Date,
    cfg: Config,
    *,
    email: bool,
    to: str | None,
    workbook: Path | None = None,
) -> tuple[Path, Path]:
    """Write the card's Markdown + HTML + PDF and optionally email it.

    When ``email`` is set the message carries the written card as a PDF plus,
    when available, the master Excel bet sheet (``workbook``).
    """
    cards = build_cards(recs)
    screen = funnel_report.build(recs, cfg.ev)
    watching = _watchlist(cfg, slate_date)
    md = render_markdown(cards, slate_date, funnel=screen, thr=cfg.ev, watching=watching)
    vsin_games, vsin_rest = _vsin_sections(cfg, slate_date, [c.matchup for c in cards])
    html_body = render_html(
        cards, slate_date, funnel=screen, thr=cfg.ev, vsin=vsin_rest, vsin_games=vsin_games,
        watching=watching,
    )
    md_path = cfg.output_dir / f"card_{slate_date.isoformat()}.md"
    html_path = cfg.output_dir / f"card_{slate_date.isoformat()}.html"
    pdf_path = cfg.output_dir / f"card_{slate_date.isoformat()}.pdf"
    md_path.write_text(md)
    html_path.write_text(html_body)
    try:
        rendered = render_pdf(html_body)
        pdf_path.write_bytes(rendered)
        pdf_bytes: bytes | None = rendered
    except Exception as exc:  # noqa: BLE001 - PDF is best-effort; fall back to markdown
        pdf_bytes = None
        print(f"Card PDF not rendered ({exc}); attaching markdown instead")
    print(f"Card: {len(cards)} games -> {md_path}")

    if email:
        subject = f"PayoffPitch Card — {slate_date.isoformat()} ({len(cards)} games)"
        if pdf_bytes is not None:
            attachments = [(pdf_path.name, pdf_bytes)]
        else:
            attachments = [(md_path.name, md.encode())]
        if workbook is not None and workbook.exists():
            attachments.append((workbook.name, workbook.read_bytes()))
        try:
            recipient = send_card_email(
                cfg,
                subject=subject,
                html_body=html_body,
                text_body=(
                    "Your PayoffPitch daily slate card (PDF) and the master Excel "
                    "bet sheet are attached; the card is also in the HTML body.\n"
                ),
                to=to,
                attachments=attachments,
            )
            print(f"Emailed card to {recipient}")
        except EmailNotConfigured as exc:
            print(f"Email not sent: {exc}")
    return md_path, html_path


def _odds_client(cfg: Config, *, cache_ttl: int | None = None) -> OddsAPIClient:
    """Odds API client on the configured credit budget.

    ``cache_ttl`` overrides the configured TTL. The closing snapshot passes 0:
    serving it a cached board from the pre-slate run would silently report zero
    closing line value on every bet.
    """
    props = cfg.odds_props if cfg.odds_props is not None else DEFAULT_PROP_MARKETS
    return OddsAPIClient(
        cfg.creds.odds_api_key,
        prop_markets=props,
        include_f5=cfg.odds_f5,
        cache_dir=cfg.odds_cache_dir,
        cache_ttl=cfg.odds_cache_ttl if cache_ttl is None else cache_ttl,
        min_credits=cfg.odds_min_credits,
    )


def _generate_report(
    entries: list[LedgerEntry],
    cfg: Config,
    *,
    period_label: str,
    subtitle: str,
    slug: str,
    email: bool,
    to: str | None,
    history: list[LedgerEntry] | None = None,
) -> tuple[Path, Path, Path | None]:
    """Build the audit report (md + html + pdf) and optionally email it."""
    data = build_report_data(entries, period_label=period_label, subtitle=subtitle, history=history)
    md = render_markdown_report(data)
    html_body = render_html_report(data)
    md_path = cfg.output_dir / f"audit_report_{slug}.md"
    html_path = cfg.output_dir / f"audit_report_{slug}.html"
    md_path.write_text(md)
    html_path.write_text(html_body)

    pdf_path: Path | None = cfg.output_dir / f"audit_report_{slug}.pdf"
    pdf_bytes: bytes | None = None
    try:
        pdf_bytes = render_report_pdf(html_body)
        assert pdf_path is not None
        pdf_path.write_bytes(pdf_bytes)
    except PdfNotAvailable as exc:
        print(f"PDF not written: {exc}")
        pdf_path = None

    print(f"Audit report -> {md_path}" + (f" (+ {pdf_path})" if pdf_path else ""))

    if email:
        subject = f"PayoffPitch Audit — {period_label} ({subtitle})"
        attachments: list[tuple[str, bytes]] = [(md_path.name, md.encode())]
        if pdf_bytes is not None and pdf_path is not None:
            attachments.insert(0, (pdf_path.name, pdf_bytes))
        try:
            recipient = send_card_email(
                cfg,
                subject=subject,
                html_body=html_body,
                text_body="Your PayoffPitch audit report is attached; HTML in the body.\n",
                to=to,
                attachments=attachments,
            )
            print(f"Emailed audit report to {recipient}")
        except EmailNotConfigured as exc:
            print(f"Email not sent: {exc}")
    return md_path, html_path, pdf_path


def _annotate_opta(cfg: Config, recs: list, slate_date: Date) -> None:
    """Put the outside model's read on the card, before the workbook is written.

    Prefers the capture already on disk and only goes to VSIN when the slate has
    none, so a morning that already ran ``mlb-engine opta`` costs nothing. The
    whole thing is best-effort: an annotation is worth strictly less than the
    card, and must never be able to stop it being produced.
    """
    try:
        rows = load_rows(_opta_path(cfg, slate_date.isoformat()))
        if not rows:
            client = OptaClient()
            day = next(
                (d for d, iso in client.slate_dates().items() if iso == slate_date.isoformat()),
                None,
            )
            if day is None:
                return
            rows = client.fetch(day=day, date=slate_date.isoformat())
        matched = annotate(recs, rows)
    except Exception:  # noqa: BLE001 - a benchmark must not break the slate
        logging.warning("Opta benchmark unavailable; card written without it", exc_info=True)
        return
    if matched:
        print(f"Opta benchmark: {matched} of {len(recs)} selections carry an outside projection")


def _propicks_path(cfg: Config, slate_date: str) -> Path:
    return cfg.audit_dir / f"propicks_{slate_date}.json"


def _annotate_propicks(cfg: Config, recs: list, slate_date: Date) -> None:
    """Put VSiN's VOLT/JOLT pick beside ours on every bet they both have.

    Same contract as the Opta benchmark: the capture on disk is preferred, the
    fetch is a fallback, and a failure loses the column rather than the card.
    """
    try:
        iso = slate_date.isoformat()
        picks = [p for p in load_propicks(_propicks_path(cfg, iso)) if p.date in ("", iso)]
        if not picks:
            picks = [p for p in fetch_propicks() if p.date in ("", iso)]
        matched = annotate_propicks(recs, picks)
    except Exception:  # noqa: BLE001 - a benchmark must not break the slate
        logging.warning("VSiN pro picks unavailable; card written without them", exc_info=True)
        return
    if matched:
        agree = sum(1 for r in recs if r.vsin_agrees is True)
        print(f"VSiN VOLT/JOLT: {matched} shared bets, {agree} on our side")


def cmd_propicks(args: argparse.Namespace) -> int:
    """Capture today's VOLT and JOLT cards. Same-day only, so it runs daily.

    VSiN republishes the pages as the board moves and keeps no archive, so a day
    not captured is a day the benchmark does not exist for. Captures merge, which
    keeps a pick that has since been replaced.
    """
    cfg = load_config()
    cfg.ensure_dirs()
    picks = fetch_propicks(league=args.league)
    if not picks:
        print("VSiN published no VOLT/JOLT cards for this league.")
        return 1
    slate_date = _parse_date(args.date, Date.today()).isoformat()
    # The pages carry their own date and only ever hold today's board, so a
    # --date the cards disagree with would file tonight's picks under another
    # day and stamp the wrong slate with them.
    stamped = {p.date for p in picks if p.date}
    if stamped and stamped != {slate_date}:
        print(
            f"VSiN is publishing {', '.join(sorted(stamped))}, not {slate_date}; nothing captured."
        )
        return 1
    _state_pull(cfg)
    path = _propicks_path(cfg, slate_date)
    merged = merge_propicks(load_propicks(path), picks)
    save_propicks(path, merged)
    print(f"Captured {len(picks)} VSiN picks for {slate_date}; {len(merged)} total -> {path}")
    for pick in merged:
        print(f"  {pick.model:5s} {pick.subject} -- {pick.raw_market}: {pick.summary}")
    unmapped = sorted({p.raw_market for p in merged if not p.market})
    if unmapped:
        print(f"  markets not mapped to an engine bet: {', '.join(unmapped)}")
    _state_push(cfg, f"propicks {slate_date}: {len(merged)} VSiN model picks")
    return 0


def _annotate_batx(cfg: Config, recs: list, slate_date: Date) -> None:
    """Put THE BAT X's number beside ours, where a slate has been priced.

    Reads only what is already on disk -- the export is a manual download, so
    there is nothing to fetch -- and, like the Opta benchmark, is worth less
    than the card and must never be able to stop it being written.
    """
    path = cfg.batx_dir / f"{slate_date.isoformat()}.csv"
    try:
        rows = load_batx_rows(path)
        if not rows:
            # Silence here reads as "BAT X had nothing to say", when in fact the
            # export is a manual download nobody made. Say which it is.
            print(f"BAT X benchmark: no priced export at {path}; column left blank")
            return
        matched = annotate_batx(recs, rows)
    except Exception:  # noqa: BLE001 - a benchmark must not break the slate
        logging.warning("BAT X benchmark unavailable; card written without it", exc_info=True)
        return
    print(f"BAT X benchmark: {matched} of {len(recs)} selections carry an outside projection")


def _annotate_evanalytics(cfg: Config, recs: list, slate_date: Date) -> None:
    """Put THE BAT X's projection, as EV Analytics publishes it, beside our props.

    A saved page rather than a fetch: signed out their board returns placeholder
    text in place of every number. Best-effort, like every other benchmark.
    """
    try:
        props = load_board(cfg.evanalytics_dir, date=slate_date.isoformat())
        if not props:
            print(
                "EV Analytics: no saved board for "
                f"{slate_date.isoformat()} in {cfg.evanalytics_dir}; column left blank"
            )
            return
        matched = annotate_eva(recs, props)
    except Exception:  # noqa: BLE001 - a benchmark must not break the slate
        logging.warning("EV Analytics board unavailable", exc_info=True)
        return
    agree = sum(1 for r in recs if r.ev_agrees is True)
    print(f"EV Analytics: {len(props)} props read, {matched} joined, {agree} on our side")


def _capture_teamrankings(cfg: Config, recs: list, slate_date: Date) -> None:
    """Store tonight's TeamRankings picks and put them beside ours on the card.

    Runs as part of the slate because their grid keeps no archive: a pick not
    captured before the games is not recoverable afterwards, and a benchmark with
    holes in it cannot be compared over a season. Best-effort, like Opta.

    Signed out their grid publishes a slate only once it has been played, so a
    run without the subscriber login captures nothing rather than filing
    yesterday's board against tonight's bets.
    """
    try:
        iso = slate_date.isoformat()
        path = _tr_path(cfg, iso)
        picks = [p for p in load_picks(path) if p.date == iso]
        fetched = TeamRankingsClient(cfg.creds).fetch(date=iso)
        if fetched:
            picks = merge_picks(picks, fetched)
            save_picks(path, picks)
        # Their team ratings, captured whether or not tonight's picks arrived:
        # the luck and consistency numbers are as-of-today with no archive, and
        # nothing reads them at pricing time.
        _capture_tr_ratings(cfg)
        if not picks:
            if not cfg.creds.has_teamrankings():
                print(
                    "TeamRankings: no picks for "
                    f"{iso} (their free grid only publishes a slate after it is played; "
                    "set TEAMRANKINGS_EMAIL/TEAMRANKINGS_PASSWORD for tonight's)."
                )
            return
        matched = annotate_tr(recs, picks)
    except Exception:  # noqa: BLE001 - a benchmark must not break the slate
        logging.warning("TeamRankings benchmark unavailable", exc_info=True)
        return
    agree = sum(1 for r in recs if r.tr_agrees is True)
    print(
        f"TeamRankings benchmark: {len(picks)} picks captured for {iso}, "
        f"{matched} shared bets, {agree} on our side"
    )


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    deps = PipelineDeps(
        stats=MLBStatsClient(),
        statcast=StatcastRepository(cfg.cache_dir),
        weather=WeatherProvider(cache_dir=cfg.weather_cache_dir, cache_ttl=cfg.weather_cache_ttl),
        vsin=VSINClient(cfg.creds),
        oddsapi=_odds_client(cfg),
        rotowire=RotowireClient(cfg.creds),
        fangraphs=FanGraphsClient(cfg.creds),
    )
    if args.sims:
        import os

        os.environ["MLBE_MC_SIMS"] = str(args.sims)
        cfg = load_config()

    slate_date = _parse_date(args.date, Date.today())
    # Before the pipeline reads it: the file is derived rather than synced, so a
    # machine seeing this slate for the first time has none, and a missing one
    # is the league mean wearing the projection's name.
    ros_prior.refresh_if_stale(
        cfg.ros_prior_path,
        slate_date,
        deps.stats,
        projections=cfg.projections_dir,
        source=cfg.projection_source,
    )
    pipe = Pipeline(cfg, deps)
    vsin_csv = Path(args.vsin_csv) if args.vsin_csv else None
    fg_dir = cfg.fangraphs_dir
    has_drop_ins = fg_dir.is_dir() and any(
        f.suffix.lower() in (".csv", ".xlsx", ".xls") for f in fg_dir.iterdir()
    )
    if args.fangraphs_csv:
        fangraphs_csv: Path | None = Path(args.fangraphs_csv)
    elif has_drop_ins:
        fangraphs_csv = fg_dir
    else:
        fangraphs_csv = None
    late = args.within_hours is not None
    pred_path = cfg.audit_dir / f"predictions_{slate_date.isoformat()}.json"
    recs = pipe.run(
        slate_date,
        vsin_csv=vsin_csv,
        fangraphs_csv=fangraphs_csv,
        within_hours=args.within_hours,
    )
    if late:
        recs = _merge_late_pass(recs, pred_path)
    if pipe.slate is not None:
        _record_lineups(cfg, pipe.slate, slate_date)
    _annotate_opta(cfg, recs, slate_date)
    _annotate_propicks(cfg, recs, slate_date)
    _annotate_batx(cfg, recs, slate_date)
    _capture_teamrankings(cfg, recs, slate_date)
    _annotate_evanalytics(cfg, recs, slate_date)

    xlsx = args.out or str(cfg.output_dir / f"mlb_recommendations_{slate_date.isoformat()}.xlsx")
    write_workbook(recs, Path(xlsx), slate_date)
    save_json(recs, pred_path)
    previews = pipe.previews
    # A late pass saw only the games near first pitch, so its previews and quote
    # template would replace the whole slate's with a fragment of it. The
    # fragment is kept under its own name -- it is exactly the block the pass
    # priced, which is what the block's slate article reads -- and folded into
    # the slate's previews the way the rows are folded into the card.
    all_previews_path = cfg.audit_dir / f"previews_{slate_date.isoformat()}.json"
    if late:
        save_previews(previews, late_previews_path(cfg, slate_date))
        save_previews(_merge_late_previews(previews, all_previews_path), all_previews_path)
    else:
        save_previews(previews, all_previews_path)
    # Publish the card as soon as it is on disk. The workbook, PDFs and email
    # below can each fail, and a card the audit will grade locally but the
    # branch never saw is exactly the gap that hides a slate from every other
    # machine.
    _write_histograms(cfg, pipe, recs, slate_date)
    _state_push(cfg, f"run {slate_date.isoformat()}: {len(recs)} markets priced")

    # Emit a blank VSIN quotes template so odds/handle can be filled and re-run.
    if not vsin_csv and not late:
        _write_quotes_template(recs, cfg.output_dir / f"vsin_template_{slate_date.isoformat()}.csv")

    strong = sum(1 for r in recs if r.tier == Tier.STRONG)
    mod = sum(1 for r in recs if r.tier == Tier.MODERATE)
    print(f"Priced {len(recs)} markets: {strong} strong buys, {mod} moderate buys")
    # A zero-buy slate is only readable with the funnel next to it: it says
    # whether the board was unquoted, unprofitable, or refused.
    for line in funnel_report.summary_lines(funnel_report.build(recs, cfg.ev), cfg.ev):
        print(line)
    print(f"Excel: {xlsx}")

    if getattr(args, "card", False) or getattr(args, "email", False):
        # Write the card (md/html/pdf) for the record, but do NOT email it here:
        # the slate preview below owns email delivery so a single message carries
        # the Morningstar article + audio + Excel bet sheet (mirrors the audit).
        _generate_card(recs, slate_date, cfg, email=False, to=args.to, workbook=Path(xlsx))
        attachments: list[tuple[str, bytes]] = []
        if Path(xlsx).exists():
            attachments.append((Path(xlsx).name, Path(xlsx).read_bytes()))
        article = _build_regression_article(pipe, slate_date, cfg)
        if article is not None and args.email:
            attachments.append((f"PayoffPitch_Regression_{slate_date.isoformat()}.pdf", article))
        if args.email:
            radar_pdf = _build_radar_pdf(pipe, slate_date, cfg)
            if radar_pdf is not None:
                attachments.append((f"regression_radar_{slate_date.isoformat()}.pdf", radar_pdf))
        generate_daily_preview(
            previews,
            slate_date,
            cfg,
            email=args.email,
            to=args.to,
            recs=recs,
            extra_attachments=attachments or None,
        )
    # Anything the delivery steps added since the card was published.
    _state_push(cfg, f"run {slate_date.isoformat()}: {len(recs)} markets priced, delivered")
    return 0


def _write_histograms(
    cfg: Config, pipe: Pipeline, recs: list[Recommendation], slate_date: Date
) -> None:
    """Persist the games this run simulated, after the card and predictions are on disk.

    Called only once ``write_workbook`` and ``save_json`` have both returned, so a
    failed card never leaves histograms behind for it. Best-effort: a failure
    here is logged and the run goes on.
    """
    if pipe.slate is None:
        return
    try:
        n = histograms.save_histograms(
            cfg.audit_dir, slate_date, pipe.histograms, recs, pipe.slate.games, pipe.event_ids
        )
        if n:
            print(f"Histograms: {n} games -> {histograms.hist_path(cfg.audit_dir, slate_date)}")
    except Exception as exc:  # noqa: BLE001 - a receipt must not cost the run
        logging.getLogger(__name__).warning("histograms for %s not written (%s)", slate_date, exc)


def _grade_shadow(
    cfg: Config, audit_date: Date, results: dict, recs: list[Recommendation]
) -> None:
    """Grade the shadow ledgers and print their block. Best-effort; never stops the audit."""
    from mlb_engine.audit.shadow import SHADOW_LEDGER
    from mlb_engine.audit.shadow_grade import grade_shadow, morning_block

    if not (cfg.audit_dir / SHADOW_LEDGER).exists():
        return
    try:
        grade_shadow(cfg.audit_dir, audit_date, results, recs)
        print("\n" + "\n".join(morning_block(cfg.audit_dir)))
    except Exception as exc:  # noqa: BLE001 - a measurement must not cost the audit
        logging.getLogger(__name__).warning("shadow grading skipped (%s)", exc)


def cmd_shadow(args: argparse.Namespace) -> int:
    """Measurement only: reads the tape, histograms and predictions already on disk."""
    from mlb_engine.audit.shadow import run_shadow

    cfg = load_config()
    slate_date = _parse_date(args.date, Date.today())
    n_shadow, n_cross = run_shadow(cfg.audit_dir, slate_date)
    print(f"Shadow {slate_date}: {n_shadow} rows, {n_cross} cross-book rows (no bets, no card)")
    return 0


def late_previews_path(cfg: Config, slate_date: Date) -> Path:
    """Where a late pass leaves the previews of the games it priced."""
    return cfg.audit_dir / f"previews_{slate_date.isoformat()}_late.json"


def _merge_late_pass(recs: list[Recommendation], path: Path) -> list[Recommendation]:
    """Fold a late pass's re-priced games into the card the morning run wrote.

    The pass prices only the games inside the clock window, so without this the
    day's other games would vanish from the file the audit grades and the ledger
    would lose the rows it needs to measure the refusals. A re-priced game is
    replaced wholesale -- its prices, tiers and reasons all belong to the later
    board -- and every other game is carried forward exactly as priced.
    """
    if not path.exists():
        return recs
    try:
        prior = load_json(path)
    except Exception:  # noqa: BLE001 - a stale card must not cost the late pass
        logging.warning("Late pass: %s unreadable, keeping only re-priced games", path)
        return recs
    repriced = {r.game_pk for r in recs}
    kept = [r for r in prior if r.game_pk not in repriced]
    print(
        f"Late pass: re-priced {len(repriced)} games ({len(recs)} rows), "
        f"carried {len(kept)} earlier rows forward"
    )
    return [*kept, *recs]


def _merge_late_previews(previews: list[GamePreview], path: Path) -> list[GamePreview]:
    """The previews' half of `_merge_late_pass`: this pass's games replace their
    earlier previews, every other game's preview is carried forward."""
    if not path.exists():
        return previews
    try:
        prior = load_previews(path)
    except Exception:  # noqa: BLE001 - a stale file must not cost the late pass
        logging.warning("Late pass: %s unreadable, keeping only re-priced previews", path)
        return previews
    repriced = {p.game_pk for p in previews}
    return [*(p for p in prior if p.game_pk not in repriced), *previews]


def _build_regression_article(pipe: Pipeline, slate_date: Date, cfg: Config) -> bytes | None:
    """Write the prose regression report for the slate; return its PDF bytes.

    Reads the previews and predictions the run has just saved, so the article
    ranks the same arms and bats the card was priced from, off the same Statcast
    frame the pricing used. ``None`` when the slate has nothing rankable or the
    render fails -- a missing article must not cost the email its bet sheet.
    """
    if pipe.statcast is None:
        return None
    iso = slate_date.isoformat()
    try:
        previews = json.loads((cfg.audit_dir / f"previews_{iso}.json").read_text())
        preds = json.loads((cfg.audit_dir / f"predictions_{iso}.json").read_text())
        built = build_article_pdf(slate_date, previews, preds, pipe.statcast)
    except Exception:
        logging.warning("Regression article unavailable", exc_info=True)
        return None
    if built is None:
        print("Regression article: no starter or hitter cleared the sample floor")
        return None
    pdf, html = built
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"PayoffPitch_Regression_{iso}"
    (cfg.output_dir / f"{stem}.pdf").write_bytes(pdf)
    (cfg.output_dir / f"{stem}.html").write_text(html)
    print(f"Regression article: {cfg.output_dir / f'{stem}.pdf'}")
    return pdf


def _build_radar_pdf(pipe: Pipeline, slate_date: Date, cfg: Config) -> bytes | None:
    """Build the Regression Radar PDF for the slate and persist md/html/pdf.

    Returns the PDF bytes for the preview email, or ``None`` when the slate
    isn't available or the radar can't be rendered.
    """
    slate = pipe.slate
    if slate is None:
        return None
    pitcher_names: set[str] = set()
    batter_names: set[str] = set()
    for game in slate.games:
        for side in (game.home, game.away):
            if side.probable_pitcher:
                pitcher_names.add(side.probable_pitcher.name)
            for slot in side.lineup:
                batter_names.add(slot.player.name)
    radar_pdf, radar = generate_radar_pdf(
        pitcher_names, batter_names, slate_date, year=slate_date.year
    )
    if radar_pdf is None:
        return None
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"regression_radar_{slate_date.isoformat()}"
    (cfg.output_dir / f"{stem}.pdf").write_bytes(radar_pdf)
    (cfg.output_dir / f"{stem}.md").write_text(render_radar_markdown(radar, slate_date))
    (cfg.output_dir / f"{stem}.html").write_text(render_radar_html(radar, slate_date))
    return radar_pdf


def cmd_card(args: argparse.Namespace) -> int:
    cfg = load_config()
    slate_date = _parse_date(args.date, Date.today())
    pred_path = cfg.audit_dir / f"predictions_{slate_date.isoformat()}.json"
    if not pred_path.exists():
        print(f"No predictions found for {slate_date} at {pred_path}; run `mlb-engine run` first")
        return 1
    recs = load_json(pred_path)
    workbook = cfg.output_dir / f"mlb_recommendations_{slate_date.isoformat()}.xlsx"
    _generate_card(recs, slate_date, cfg, email=args.email, to=args.to, workbook=workbook)
    return 0


def cmd_team_form(args: argparse.Namespace) -> int:
    """Build the season team-form (luck-gap) baseline cache -- run once daily."""
    cfg = load_config()
    as_of = _parse_date(args.date, Date.today())
    statcast = StatcastRepository(cfg.cache_dir)
    df = statcast.load_trailing(as_of, args.days, refresh=args.refresh)
    run_diffs = MLBStatsClient().team_run_differentials(as_of.year)
    forms = build_team_forms(df, run_diffs)
    save_team_forms(forms, cfg.team_form_path)
    gaps = compute_luck_gaps(forms)
    print(f"Built team-form baseline for {len(forms)} teams -> {cfg.team_form_path}")
    for team, gap in sorted(gaps.items(), key=lambda kv: kv[1], reverse=True):
        f = forms[team]
        rd = f"{f.actual_rd_g:+.2f}" if f.actual_rd_g is not None else "  n/a"
        print(f"  {team:4s} luck_gap {gap:+.2f}  actual_rd/g {rd}  xrd_proxy {f.xrd_proxy:+.3f}")
    return 0


def _closing_path(cfg: Config, slate_date: Date) -> Path:
    return cfg.audit_dir / f"closing_{slate_date.isoformat()}.json"


def _lineups_path(cfg: Config, slate_date: Date) -> Path:
    return cfg.audit_dir / f"lineups_{slate_date.isoformat()}.json"


def _record_lineups(cfg: Config, slate: Slate, slate_date: Date) -> int:
    """Write down every posted lineup the first time this slate is seen with it.

    Free: the slate is already fetched. Returns how many lineups were new.
    """
    path = _lineups_path(cfg, slate_date)
    already = load_lineups(path)
    fresh = captures_from_slate(slate)
    if not fresh:
        return 0
    merged = merge_lineups(already, fresh)
    new = len(merged) - len(already)
    save_lineups(path, merged)
    print(f"Lineups: {len(fresh)} posted, {new} first seen now -> {path}")
    return new


def _state_pull(cfg: Config, slate_date: Date | None = None) -> None:
    """Recover state written by an earlier run, possibly on another machine."""
    if not cfg.state_sync:
        return
    dates = (slate_date.isoformat(),) if slate_date is not None else None
    report = auto_pull(cfg.data_dir, branch=cfg.state_branch, dates=dates)
    if report is not None:
        print(f"State: {report.describe()}")


def _state_push(cfg: Config, message: str) -> None:
    if not cfg.state_sync:
        return
    report = auto_push(cfg.data_dir, message, branch=cfg.state_branch)
    if report is not None:
        print(f"State: {report.describe()}")


def cmd_close(args: argparse.Namespace) -> int:
    """Snapshot the closing market so the next audit can score closing line value.

    ``--within 45`` is the per-game close the Mac runs every 15 minutes: only
    games starting inside the window that have no close stamped in it are
    fetched, so each game is captured once, 30-45 minutes before first pitch.
    CLV is scored only on such closes (``audit.clv.timely_close``).

    Run this as late as possible before a game starts: the closing price is the
    sharpest forecast available, and beating it is the only fast evidence that a
    pick was good. Cheap by design -- one bulk request for the game markets, and
    props only if the credit budget allows.

    Safe to run more than once a day, and worth doing: a game that has started
    has left the pre-match board, so an evening capture alone never sees the
    afternoon slate's close. Repeat captures merge, keeping the last price seen
    for each selection.
    """
    cfg = load_config()
    cfg.ensure_dirs()
    slate_date = _parse_date(args.date, Date.today())
    client = _odds_client(cfg, cache_ttl=0)
    if not client.available():
        print("No Odds API key configured; cannot capture the close")
        return 1
    # An earlier capture of this slate may live on another machine entirely.
    _state_pull(cfg, slate_date)
    slate = MLBStatsClient().get_slate(slate_date)
    _record_lineups(cfg, slate, slate_date)
    path = _closing_path(cfg, slate_date)
    within = getattr(args, "within", None)
    if within is not None:
        # First pitches come from StatsAPI (free): no Odds API call unless a
        # game is inside the window without a close stamped in it.
        games = [(g.matchup(), g.game_datetime_utc or "") for g in slate.games]
        due = set(close_due(games, load_closing(path), datetime.now(timezone.utc), within))
        if not due:
            print(f"No game starts within {within:g} min without a close; nothing fetched")
            return 0
        slate = Slate(
            slate_date=slate.slate_date,
            games=[g for g in slate.games if (g.matchup(), g.game_datetime_utc or "") in due],
        )
        print(f"Closing {len(due)} game(s): {', '.join(sorted(m for m, _ in due))}")
    first_pitch = {g.matchup(): g.game_datetime_utc or "" for g in slate.games}
    captured_at = datetime.now(timezone.utc).isoformat()
    quotes = client.fetch(slate, include_props=not args.game_only, pregame_only=True)
    if not quotes:
        print(
            f"No closing prices returned for {slate_date}: every game has started, "
            "or the board is empty. Nothing captured -- an in-play price is not a close."
        )
        return 1
    try:
        tape.append_tape(
            cfg.audit_dir, slate_date, client.last_captures, tape.CLOSE,
            game_pks=tape.match_game_pks(client.last_captures, slate.games),
        )
    except OSError as exc:
        logging.getLogger(__name__).warning("quote tape for %s unavailable (%s); close unaffected", slate_date, exc)
    already = load_closing(path)
    fresh = closing_quotes(quotes, captured_at=captured_at, first_pitch=first_pitch)
    closing = merge_closing(already, fresh)
    save_closing(path, closing)
    markets = len({q.market for q in closing})
    kept = len(closing) - len(fresh)
    detail = f", {kept} carried over from an earlier capture" if kept > 0 else ""
    print(
        f"Captured {len(fresh)} closing prices; {len(closing)} total across "
        f"{markets} markets{detail} -> {path}"
    )
    _state_push(cfg, f"close {slate_date.isoformat()}: {len(closing)} prices")
    return 0


def cmd_lineups(args: argparse.Namespace) -> int:
    """Record the slate's posted lineups, stamped with when they were first seen.

    The box score keeps who batted, not when it was known; a study of lineup
    intent (a clinched team resting regulars, an eliminated team auditioning
    call-ups) needs the nine as posted before first pitch. Free -- one StatsAPI
    call -- and safe to repeat: a lineup already on file keeps its first stamp,
    and a changed one is appended as a revision.
    """
    cfg = load_config()
    cfg.ensure_dirs()
    slate_date = _parse_date(args.date, Date.today())
    _state_pull(cfg, slate_date)
    slate = MLBStatsClient().get_slate(slate_date)
    posted = sum(1 for g in slate.games for t in (g.away, g.home) if t.lineup_confirmed())
    if not posted:
        print(f"No lineups posted yet for {slate_date}; nothing recorded.")
        return 0
    new = _record_lineups(cfg, slate, slate_date)
    if new:
        total = len(load_lineups(_lineups_path(cfg, slate_date)))
        _state_push(cfg, f"lineups {slate_date.isoformat()}: {total} posted")
    return 0


def _reaction_path(cfg: Config, slate_date: Date) -> Path:
    return cfg.audit_dir / f"price_reaction_{slate_date.isoformat()}.csv"


def cmd_react(args: argparse.Namespace) -> int:
    """Watch the slate and snapshot a game's props on a clock from its lineup posting.

    Every ``--poll`` minutes the slate is re-read (free). A game whose lineup
    is on file for the first time starts a clock: its props are captured now
    and at each later mark in ``reaction.MARKS``. A game not yet posted is
    captured once per ``--baseline`` minutes so a before-price exists. At most
    ``--max-games`` games are followed, earliest first pitch first, so the day's
    cost is bounded: roughly ``(baselines + marks) x prop markets`` credits per
    game. Stops after ``--hours`` or once every followed game has started.
    """
    cfg = load_config()
    cfg.ensure_dirs()
    slate_date = _parse_date(args.date, Date.today())
    client = _odds_client(cfg, cache_ttl=0)
    if not client.available():
        print("No Odds API key configured; cannot watch prices")
        return 1
    stats = MLBStatsClient()
    path = _reaction_path(cfg, slate_date)
    lineups_path = _lineups_path(cfg, slate_date)
    started_at = _now_utc()
    followed: list[int] = []
    last_baseline: dict[int, datetime] = {}
    clocks: dict[tuple[int, str], tuple[str, set[int]]] = {}  # (game, side) -> (posted, marks done)
    while (_now_utc() - started_at) < timedelta(hours=args.hours):
        slate = stats.get_slate(slate_date)
        _record_lineups(cfg, slate, slate_date)
        on_file = load_lineups(lineups_path)
        now = _now_utc()
        live = [
            g for g in sorted(slate.games, key=lambda g: g.game_datetime_utc or "")
            if g.game_datetime_utc and _parse_iso(g.game_datetime_utc) > now
        ]
        for g in live:
            if g.game_pk not in followed and len(followed) < args.max_games:
                followed.append(g.game_pk)
        active = [g for g in live if g.game_pk in followed]
        if not active:
            print("Every followed game has started; done.")
            break
        rows: list[reaction.ReactionRow] = []
        for g in active:
            due: list[tuple[str, str, int]] = []  # side, posted, mark
            for side in ("away", "home"):
                cap = on_file.get(f"{g.game_pk}:{side}")
                if cap is None:
                    continue
                key = (g.game_pk, side)
                posted, done = clocks.setdefault(key, (cap.captured_at, set()))
                since = (now - _parse_iso(posted)).total_seconds() / 60
                for mark in reaction.MARKS:
                    if mark in done or since < mark - reaction.MARK_SLACK:
                        continue
                    if since <= mark + reaction.MARK_SLACK:
                        due.append((side, posted, mark))
                    else:
                        done.add(mark)  # missed; a late capture is not that mark
            posted_sides = {s for s in ("away", "home") if f"{g.game_pk}:{s}" in on_file}
            baseline_due = (
                len(posted_sides) < 2
                and (now - last_baseline.get(g.game_pk, started_at - timedelta(days=1)))
                >= timedelta(minutes=args.baseline)
            )
            if not due and not baseline_due:
                continue
            quotes = client.fetch_game_props(slate, g)
            if quotes is None:
                continue
            matchup = f"{g.away.abbrev} @ {g.home.abbrev}"
            if baseline_due:
                last_baseline[g.game_pk] = now
                rows += reaction.rows_from_quotes(
                    quotes, slate_date=slate_date.isoformat(), game_pk=g.game_pk,
                    event=reaction.BASELINE, now=now,
                )
            for side, posted, mark in due:
                clocks[(g.game_pk, side)][1].add(mark)
                rows += reaction.rows_from_quotes(
                    quotes, slate_date=slate_date.isoformat(), game_pk=g.game_pk,
                    event=reaction.LINEUP, side=side, event_at=posted, now=now,
                )
            print(
                f"{_iso_minute(now)} {matchup}: {len(quotes)} lines"
                + (" baseline" if baseline_due else "")
                + "".join(f" {s}+{m}m" for s, _, m in due)
            )
        reaction.append_rows(path, rows)
        time.sleep(args.poll * 60)
    if path.exists():
        _state_push(cfg, f"price reaction {slate_date.isoformat()}")
    return 0


def cmd_react_report(args: argparse.Namespace) -> int:
    """Summarise the price-reaction captures on file (one date or all of them)."""
    cfg = load_config()
    rows: list[reaction.ReactionRow] = []
    if args.date:
        rows = reaction.load_rows(_reaction_path(cfg, _parse_date(args.date, Date.today())))
    else:
        for p in sorted(cfg.audit_dir.glob("price_reaction_*.csv")):
            rows += reaction.load_rows(p)
    stats = reaction.summarize(rows, threshold_pts=args.threshold)
    print(reaction.render_summary(stats, threshold_pts=args.threshold))
    return 0


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _iso_minute(dt: datetime) -> str:
    return dt.strftime("%H:%MZ")


def _opta_path(cfg: Config, slate_date: str) -> Path:
    return cfg.audit_dir / f"opta_{slate_date}.json"


def _tr_path(cfg: Config, slate_date: str) -> Path:
    return cfg.audit_dir / f"teamrankings_{slate_date}.json"


def _tr_ratings_path(cfg: Config, slate_date: str) -> Path:
    return cfg.audit_dir / f"tr_ratings_{slate_date}.json"


def _capture_tr_ratings(cfg: Config) -> int:
    """Store their team ratings as they stand today. Returns clubs read.

    Their luck and consistency ratings are the two things on that site the
    engine does not already model or already have inside the market price it
    anchors to, and both are as-of-today with no archive. Captured so the
    question of whether they explain any of our error is answerable later with
    a measurement rather than an opinion -- nothing reads them at pricing time.

    Always stamped with today, never with the slate being captured. The tables
    have no date parameter, so a rating read today describes today whatever
    slate the caller is working on -- filing it under an older date would
    overwrite that day's genuine capture with a reading taken after its games.

    Best-effort in the strong sense: the caller gets 0 rather than an exception
    however this fails, because the ratings are a research sample and the picks
    they are captured alongside are the benchmark that must not be lost.
    """
    today = Date.today().isoformat()
    try:
        ratings = TeamRankingsClient(cfg.creds).fetch_ratings(today)
        if not ratings:
            return 0
        path = _tr_ratings_path(cfg, today)
        save_ratings(path, merge_ratings(load_ratings(path), ratings))
    except Exception:  # noqa: BLE001 - a research sample must not break a capture
        logging.warning("TeamRankings ratings unavailable", exc_info=True)
        return 0
    return len(ratings)


def cmd_teamrankings(args: argparse.Namespace) -> int:
    """Capture TeamRankings' picks for a slate, as an outside benchmark.

    Free and uncredited, but only ever the current grid: there is no date
    parameter and no archive, so a slate not captured before it is replaced is
    gone. The audit grades whatever was captured against the box score, so this
    only has to run once, before the games.
    """
    cfg = load_config()
    cfg.ensure_dirs()
    _state_pull(cfg)
    # Before anything can go wrong with the grid. The ratings are a separate set
    # of pages with no date on them, so whether tonight's slate has been posted
    # yet says nothing about whether today's ratings are readable -- and a day
    # of them missed is a day that cannot be recovered.
    clubs = _capture_tr_ratings(cfg)
    print(f"Captured TeamRankings luck/consistency ratings for {clubs} clubs")
    picks = TeamRankingsClient(cfg.creds).fetch()
    if not picks:
        print("TeamRankings' picks grid returned nothing; captured no benchmark.")
        return 1
    wanted = args.date or max(p.date for p in picks)
    slate = [p for p in picks if p.date == wanted]
    if not slate:
        published = ", ".join(sorted({p.date for p in picks}))
        print(f"TeamRankings is showing {published}; {wanted} is not on the grid.")
        return 1
    path = _tr_path(cfg, wanted)
    merged = merge_picks(load_picks(path), slate)
    save_picks(path, merged)
    games = len({p.matchup for p in merged})
    print(f"Captured {len(slate)} TeamRankings picks over {games} games for {wanted} -> {path}")
    if args.date is None and wanted < Date.today().isoformat():
        # The free grid publishes a slate only once it has been played, so the
        # newest date on the page being older than today is what a rejected
        # login looks like from here: picks captured, benchmark useless.
        print(
            f"Note: {wanted} is not today. Signed out, the grid only publishes slates "
            "already played -- check TEAMRANKINGS_EMAIL/TEAMRANKINGS_PASSWORD."
        )
    _state_push(cfg, f"teamrankings {wanted}: {len(merged)} picks, {games} games")
    return 0


def cmd_opta(args: argparse.Namespace) -> int:
    """Capture VSIN's Opta projections for a slate, as an outside benchmark.

    Free and uncredited, but only ever three days wide: ``day`` clamps at
    yesterday, so a slate not captured within a day of being played is gone.
    Run it twice -- once before the games for the projections and prices, once
    after for the graded outcomes, which the second capture merges in.
    """
    cfg = load_config()
    cfg.ensure_dirs()
    client = OptaClient()
    dates = client.slate_dates()
    if not dates:
        print("VSIN's projection page returned nothing; captured no benchmark.")
        return 1
    day = args.day
    if args.date:
        offsets = [d for d, iso in dates.items() if iso == args.date]
        if not offsets:
            available = ", ".join(sorted(dates.values()))
            print(f"VSIN only publishes {available}; {args.date} is out of reach.")
            return 1
        day = offsets[0]
    slate_date = dates.get(day, "")
    rows = client.fetch(day=day, date=slate_date)
    if not rows:
        print(f"No Opta projections published for {slate_date or day}.")
        return 1
    _state_pull(cfg)
    path = _opta_path(cfg, slate_date)
    merged = merge_rows(load_rows(path), rows)
    save_rows(path, merged)
    graded = sum(1 for r in merged if r.result is not None)
    print(
        f"Captured {len(rows)} Opta projections for {slate_date}; "
        f"{len(merged)} total, {graded} graded -> {path}"
    )
    _state_push(cfg, f"opta {slate_date}: {len(merged)} projections, {graded} graded")
    return 0


def _outside_entries(
    cfg: Config,
    audit_date: Date,
    recs: list[Recommendation],
    results: dict[int, GameResult],
) -> list[LedgerEntry]:
    """Grade the captured outside picks for a slate, best-effort.

    A benchmark must be gradeable on games we did not price -- most of the value
    of a second model is what it says where we said nothing -- so a matchup our
    own recommendations do not cover is looked up on the schedule and its box
    score fetched. The whole thing is wrapped: a benchmark is worth less than
    the audit and must never be able to stop it.
    """
    picks = load_picks(_tr_path(cfg, audit_date.isoformat()))
    if not picks:
        return []
    game_pks = {r.matchup: r.game_pk for r in recs}
    graded = dict(results)
    missing = {p.matchup for p in picks} - set(game_pks)
    if missing:
        try:
            slate = MLBStatsClient().get_slate(audit_date)
            for game in slate.games:
                if game.matchup() in missing:
                    game_pks[game.matchup()] = game.game_pk
                    graded[game.game_pk] = fetch_result(game.game_pk, cache_dir=cfg.cache_dir)
        except Exception:  # noqa: BLE001 - the benchmark never blocks the audit
            logging.warning("could not extend the slate for outside picks", exc_info=True)
    return entries_from_picks(picks, graded, game_pks, audit_date)


def _vsin_sections(
    cfg: Config, slate_date: Date, on_card: list[str]
) -> tuple[dict[str, str], str]:
    """VSiN's written best bets for the card; a view, so a failure only loses the section."""
    try:
        picks = vsin_bets.capture(cfg.audit_dir, slate_date)
        slate = MLBStatsClient().get_slate(slate_date)
        ledger = load_podcast_ledger(cfg.audit_dir / vsin_bets.LEDGER)
        return vsin_bets.html_sections(slate_date, picks, slate, ledger, on_card)
    except Exception as exc:  # noqa: BLE001 - never lose the card over an article
        logging.warning("VSiN best bets unavailable: %s", exc)
        return {}, ""


def _grade_vsin(cfg: Config, day: Date, results: dict[int, GameResult]) -> None:
    """Grade the day's VSiN best bets into their own ledger; never into ours."""
    picks = vsin_bets.load(vsin_bets.picks_path(cfg.audit_dir, day))
    if not picks:
        return

    def result_of(pk: int) -> GameResult | None:
        if pk not in results:
            try:
                results[pk] = fetch_result(pk, cache_dir=cfg.cache_dir)
            except Exception as exc:  # noqa: BLE001
                logging.warning("could not fetch result for %s: %s", pk, exc)
                return None
        return results[pk]

    try:
        rows = vsin_bets.grade(day, picks, MLBStatsClient().get_slate(day), result_of)
    except Exception as exc:  # noqa: BLE001 - the benchmark never stops the audit
        logging.warning("VSiN best bets not graded: %s", exc)
        return
    ledger = vsin_bets.update(cfg.audit_dir, day, rows)
    print(f"\n{day}: graded {sum(1 for r in rows if r['result'])}/{len(rows)} VSiN best bets")
    print(vsin_bets.render_text(ledger), end="")


def cmd_promotion(args: argparse.Namespace) -> int:
    """Print the close test and the graduation bar from the ledger. Display only."""
    cfg = load_config()
    path = Path(args.ledger) if args.ledger else cfg.audit_dir / "ledger.csv"
    entries = [
        e for e in load_ledger(path)
        if (not args.since or e.date >= args.since) and (not args.until or e.date <= args.until)
    ]
    if not entries:
        print(f"No ledger rows in {path} for that window")
        return 1
    print(f"Close test, {path} ({min(e.date for e in entries)} .. {max(e.date for e in entries)}):")
    print("  (result - close) = b * (model - close); |b| <= 1 SE keeps a market graded-only")
    print("\n".join(closetest.close_test_lines(closetest.close_fits(entries))))
    print("Graduation (volume, margin, both halves, EV at a clean close):")
    print("\n".join(closetest.graduation_lines(closetest.graduation(entries))))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg.ensure_dirs()
    audit_date = _parse_date(args.date, Date.today() - timedelta(days=1))
    _state_pull(cfg, audit_date)
    pred_path = cfg.audit_dir / f"predictions_{audit_date.isoformat()}.json"
    # A pregame copy is what the card actually sent, at the prices it was sent
    # at. Anything regenerated after the games finished grades different picks
    # against quotes that no longer exist, so it loses to the real thing.
    pregame = cfg.audit_dir / f"predictions_{audit_date.isoformat()}{PREGAME_SUFFIX}"
    if pregame.exists():
        if pred_path.exists():
            card_rows = merged_card(pred_path, pregame)
            if card_rows is None:
                print(
                    f"Grading the pregame predictions from {pregame.name}, not the local re-price"
                )
            else:
                write_card(card_rows, pregame)
                print(
                    f"Grading {pregame.name} with the games {pred_path.name} priced later, pregame"
                )
        pred_path = pregame
    if not pred_path.exists():
        print(f"No predictions found for {audit_date} at {pred_path}")
        return 1

    recs = load_json(pred_path)
    game_pks = {r.game_pk for r in recs}
    results = {}
    for pk in game_pks:
        try:
            results[pk] = fetch_result(pk, cache_dir=cfg.cache_dir)
        except Exception as exc:  # noqa: BLE001
            logging.warning("could not fetch result for %s: %s", pk, exc)

    # Observe-only: log per-pitcher, per-inning run attribution (inherited-runner
    # credit) so pitcher collapse/volatility can be measured. No effect on grading.
    final_pks = [pk for pk, res in results.items() if res is not None and res.final]
    try:
        collapse_lines = capture_slate(
            final_pks, audit_date.isoformat(), cfg.cache_dir, cfg.audit_dir
        )
        if collapse_lines:
            print(
                f"Captured {len(collapse_lines)} pitcher-inning rows -> {cfg.audit_dir / 'collapse_ledger.csv'}"
            )
    except Exception as exc:  # noqa: BLE001 -- capture must never break the audit
        logging.warning("collapse capture failed: %s", exc)

    graded = []
    for r in recs:
        res = results.get(r.game_pk)
        if res is None or not res.final:
            continue
        g = grade(r, res)
        if g is not None:
            graded.append((r, g))

    rows = build_scorecard(graded, audit_date)
    append_scorecard(rows, cfg.audit_dir / "scorecard.csv")

    entries = entries_from_graded(graded, audit_date, results)
    closing = load_closing(_closing_path(cfg, audit_date))
    day_tape = tape.load_tape(tape.tape_path(cfg.audit_dir, audit_date))
    n_clv = attach_clv(entries, closing, day_tape)
    print(judged_line(entries))
    if day_tape:
        size = tape.tape_path(cfg.audit_dir, audit_date).stat().st_size
        print(f"Tape: {len(day_tape)} rows, {size / 1024:.0f} KB gzipped")
        for market, holds in sorted(overround_by_market(day_tape).items()):
            hs = sorted(holds)
            print(
                f"  overround {market}: n={len(hs)} min={hs[0]:.3f} "
                f"median={hs[len(hs) // 2]:.3f} max={hs[-1]:.3f} (logged, band unset)"
            )
    # The outside model's picks are graded off the same box scores and written
    # beside ours, on their own rows, in the same `update_ledger` call: a second
    # write for the same date would be treated as a re-audit and drop them.
    outside = _outside_entries(cfg, audit_date, recs, results)
    all_entries = update_ledger(cfg.audit_dir / "ledger.csv", entries + outside, audit_date)
    # The ledger keeps both sides of every prop so the fade stays graded, and
    # the outside model's picks beside ours; a measurement of the engine takes
    # one row per wager of ours (see `one_side_per_prop`, `engine_rows`).
    # Counting a benchmark inside our own PPV, ROI or CLV would corrupt the
    # numbers it exists to check. The workbook below still writes every row.
    measured = one_side_per_prop(engine_rows(all_entries))
    # CLV especially: the two sides of a prop are devigged complements, so their
    # CLV is an exact negation and counting both drives every market's mean to
    # zero and "beat the close" to 50% arithmetically.
    clv_summary = summarize(clv_rows(measured))
    print("Graduation (display only; a market is bought only once it meets the bar):")
    print("\n".join(closetest.graduation_lines(closetest.graduation(all_entries))))
    engine = engine_metrics(measured)
    overall = [engine, *overall_metrics(measured)]
    daily_engine = daily_engine_metrics(measured)
    props = prop_metrics(measured)
    runlines = runline_metrics(measured)
    gates = gate_metrics(measured)
    insights = prop_insights(measured)
    ledger_xlsx = cfg.output_dir / "ledger.xlsx"
    daily = daily_rollup(measured)
    write_ledger_workbook(
        all_entries,
        overall,
        daily,
        ledger_xlsx,
        daily_engine=daily_engine,
        prop_rows=props,
        insights=insights,
        runline_rows=runlines,
        clv_rows=clv_summary,
    )

    if outside:
        _print_head_to_head(entries, outside)
    _grade_vsin(cfg, audit_date, results)
    _grade_shadow(cfg, audit_date, results, recs)

    print(f"Graded {len(graded)} markets for {audit_date}")
    for row in rows:
        print(
            f"  {row.tier:<12} n={row.n:<4} PPV={row.ppv:.3f} "
            f"sens={row.sensitivity:.3f} spec={row.specificity:.3f} "
            f"NPV={row.npv:.3f} ROI={row.roi:+.3f}"
        )
    print(f"\nLedger: {len(all_entries)} graded bets across all dates -> {ledger_xlsx}")
    print(
        f"  WHOLE ENGINE   n={engine.n:<5} PPV={engine.ppv:.3f} NPV={engine.npv:.3f} "
        f"sens={engine.sensitivity:.3f} spec={engine.specificity:.3f} "
        f"(model-favored side wins {engine.ppv * 100:.1f}%)"
    )
    for m in overall:
        print(
            f"  OVERALL {m.tier:<14} n={m.n:<5} win%={m.win_pct * 100:5.1f} "
            f"PPV={m.ppv:.3f} sens={m.sensitivity:.3f} spec={m.specificity:.3f} "
            f"NPV={m.npv:.3f} ROI={m.roi * 100:+.1f}% units={m.units:+.1f}"
        )

    if closing:
        print(f"\nClosing line value ({n_clv} of {len(entries)} rows had a captured close):")
        for c in clv_summary:
            print(
                f"  {c.label:<14} n={c.n:<5} CLV={c.mean_clv * 100:+.2f} pts "
                f"beat close={c.beat_close_pct * 100:5.1f}% "
                f"CLV EV={c.mean_clv_ev:+.4f}/unit"
            )
    else:
        print(
            "\nNo closing snapshot for this slate: run `mlb-engine close` just before "
            "first pitch to score closing line value (~3 credits)."
        )

    price_rows = [*dog_vs_favorite(measured), *price_buckets(measured)]
    if price_rows:
        print("\nReal-priced buys by price length (Need = win rate the price demands):")
        for pb in price_rows:
            print(
                f"  {pb.label:<34} n={pb.n:<4} win%={pb.win_rate * 100:5.1f} "
                f"need={pb.breakeven * 100:5.1f} gap={pb.shortfall * 100:+5.1f}pts "
                f"ROI={pb.roi * 100:+6.1f}% units={pb.units:+.2f}"
            )
        for finding in price_bucket_findings(measured):
            print(f"  - {finding}")

    if props:
        print("\nProps PPV/NPV:")
        for m in props:
            print(
                f"  {m.tier:<14} n={m.n:<5} PPV={m.ppv:.3f} NPV={m.npv:.3f} "
                f"sens={m.sensitivity:.3f} spec={m.specificity:.3f}"
            )
    if runlines:
        print("\nRun lines PPV/NPV (VETO rows = what each gate removed):")
        for m in runlines:
            print(
                f"  {m.tier:<18} n={m.n:<5} win%={m.win_pct * 100:5.1f} "
                f"PPV={m.ppv:.3f} NPV={m.npv:.3f}"
            )

    if gates:
        print("\nScreens: how the picks each one rejected actually finished")
        print("  (win% below Need = the screen deleted losers and is earning its keep)")
        for m in gates:
            print(
                f"  {m.tier:<24} n={m.n:<6} win%={m.win_pct * 100:5.1f} "
                f"need={m.required_win_pct * 100:5.1f} "
                f"gap={(m.win_pct - m.required_win_pct) * 100:+5.1f}pts "
                f"ROI={m.roi * 100:+6.1f}% units={m.units:+9.2f}"
            )

    probation = [
        *market_probation(measured),
        *screen_probation(measured),
        *candidate_probation(measured),
    ]
    if probation:
        print(
            "\nProbation: markets on their own buys, screens on what they refused, "
            "candidates on what they would refuse"
        )
        print("  (acts only on volume + size + both halves agreeing; see audit/probation.py)")
        for p in probation:
            flag = "  " if p.status == WATCHING else "->"
            print(
                f"  {flag} {p.status:<9} {p.name:<22} n={p.n:<5} "
                f"ROI={p.roi * 100:+6.1f}% se={p.se * 100:4.1f} "
                f"halves {p.first_half * 100:+6.1f}% / {p.second_half * 100:+6.1f}%"
            )
        for p in probation:
            if p.actionable:
                print(f"  - {p.finding}")

    if insights:
        print(f"\nProp insights ({len(insights)}):")
        for ins in insights:
            print(f"  [{ins.kind}] {ins.finding}")

    if getattr(args, "report", False) or getattr(args, "email", False):
        day_entries = daily_entries(all_entries, audit_date)
        # The classic md/HTML/PDF audit report is still written to disk for
        # reference, but email delivery is owned by the insight report below so
        # a single email carries the Excel ledger + article + audio.
        _generate_report(
            day_entries,
            cfg,
            period_label="Daily",
            subtitle=f"slate graded {audit_date.isoformat()}",
            slug=audit_date.isoformat(),
            email=False,
            to=getattr(args, "to", None),
            history=all_entries,
        )
        try:
            parts = (
                write_ledger_parts(
                    all_entries,
                    overall,
                    daily,
                    ledger_xlsx,
                    max_bytes=attachment_budget(),
                    daily_engine=daily_engine,
                    prop_rows=props,
                    insights=insights,
                    runline_rows=runlines,
                    clv_rows=clv_summary,
                )
                if getattr(args, "email", False) and ledger_xlsx.exists()
                else []
            )
            extra = [(p.name, p.read_bytes()) for p in parts] or None
            generate_audit_insight(
                graded,
                audit_date,
                cfg,
                email=getattr(args, "email", False),
                to=getattr(args, "to", None),
                extra_attachments=extra,
                history=all_entries,
            )
        except Exception as exc:  # noqa: BLE001
            logging.warning("audit insight report failed: %s", exc)
    _state_push(cfg, f"audit {audit_date.isoformat()}: {len(graded)} graded")
    return 0


def _print_head_to_head(ours: list, theirs: list) -> None:
    """Our game-market calls beside the outside model's, for the slate."""
    rows = head_to_head(ours, theirs)
    if not rows:
        return
    both = [r for r in rows if r.ours and r.theirs]
    agreed = [r for r in both if r.agree]
    print(f"\nTeamRankings head-to-head ({len(both)} markets both of us bet):")
    for r in rows:
        ours_txt = f"{r.ours} [{r.our_result}]" if r.ours else "(pass)"
        theirs_txt = f"{r.theirs} {r.their_tier} [{r.their_result}]" if r.theirs else "(lay off)"
        mark = "=" if r.ours and r.theirs and r.agree else " "
        print(f"  {mark} {r.matchup:<12} {r.market:<11} us {ours_txt:<28} them {theirs_txt}")
    if both:
        print(f"  agreed on {len(agreed)} of {len(both)}")


def cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config()
    _state_pull(cfg)
    ledger_path = cfg.audit_dir / "ledger.csv"
    if not ledger_path.exists():
        print(f"No ledger found at {ledger_path}; run `mlb-engine audit` first")
        return 1
    # The report grades the engine, so the benchmark's rows are not part of it.
    all_entries = engine_rows(load_ledger(ledger_path))
    end = _parse_date(args.date, Date.today() - timedelta(days=1))

    if args.period == "weekly":
        entries = weekly_entries(all_entries, end)
        start = end - timedelta(days=6)
        period_label = "Weekly"
        subtitle = f"{start.isoformat()} to {end.isoformat()}"
        slug = f"week_{end.isoformat()}"
    else:
        entries = daily_entries(all_entries, end)
        period_label = "Daily"
        subtitle = f"slate graded {end.isoformat()}"
        slug = end.isoformat()

    if not entries:
        print(f"No graded bets in the ledger for the {args.period} window ending {end}")
        return 1

    _generate_report(
        entries,
        cfg,
        period_label=period_label,
        subtitle=subtitle,
        slug=slug,
        email=args.email,
        to=args.to,
    )
    return 0


def cmd_ros_prior(args: argparse.Namespace) -> int:
    """Rebuild the hitter projection the batter prior shrinks toward.

    Any projection CSV in the projections folder is read first -- a subscriber's
    rest-of-season export beats anything buildable here -- and a Marcel off the
    free official season lines covers the hitters it omits: three seasons
    weighted 5/4/3, regressed 1200 PA to the league, aged. ``run`` rebuilds it by
    itself once a new export appears or the file is a week old, so this is for
    forcing one out of turn or writing it somewhere other than the usual path.
    """
    cfg = load_config()
    season = args.season or Date.today().year
    out = Path(args.out) if args.out else Path(cfg.ros_prior_path or default_ros_prior_path())
    export = ros_prior.newest_export(cfg.projections_dir, cfg.projection_source)
    try:
        ros = ros_prior.build(
            MLBStatsClient(),
            season,
            out,
            projections=cfg.projections_dir,
            source=cfg.projection_source,
        )
    except RuntimeError as exc:
        print(f"{exc}; leaving the existing file alone.")
        return 1
    source = f" ({export.name} over the Marcel)" if export is not None else ""
    print(f"{len(ros)} hitters{source} -> {out}")
    return 0


# Brier a stale market's map may cost before it is retired. Set at half the
# smallest gain the surviving markets showed, so a market is dropped on measured
# harm rather than on an interval too wide to say anything.
_HARM_TOLERANCE = 0.005
_GAIN_DRAWS = 2000


def _gain_interval(
    pairs: list[tuple[float, int, str]], m: IsotonicMap, draws: int = _GAIN_DRAWS
) -> tuple[float, float]:
    """Bootstrap interval for the map's Brier gain, resampling whole games."""
    games: dict[str, list[tuple[float, int]]] = {}
    for prob, won, game in pairs:
        games.setdefault(game, []).append((prob, won))
    keys = list(games)
    rng = random.Random(11)
    gains: list[float] = []
    for _ in range(draws):
        sample = [row for k in rng.choices(keys, k=len(keys)) for row in games[k]]
        raw = sum((p - w) ** 2 for p, w in sample) / len(sample)
        mapped = sum((m.apply(p) - w) ** 2 for p, w in sample) / len(sample)
        gains.append(raw - mapped)
    gains.sort()
    return gains[int(0.025 * draws)], gains[int(0.975 * draws)]


def _revalidate_map(path: Path, graded: list[LedgerEntry], since: str, min_rows: int) -> int:
    """Keep the markets of a stale map that still measure as an improvement.

    A basis bump retires every market at once, on the argument that changed
    features make the old map correct a bias that has moved. That is right for
    the markets the change touched and wrong for the rest, and which is which is
    measurable: score the map against the raw probability it would replace, on
    graded rows priced *after* it was fitted, and keep the markets it does not
    demonstrably harm. Survivors are re-stamped onto the current basis;
    everything else stays retired until a refit.

    The test is deliberately asymmetric. Retiring a market is not a neutral
    default -- it prices that market off a probability measured to be worse on
    average -- so a positive point estimate with a wide interval is kept, while
    a market is dropped once the interval shows real harm. Whole games are
    resampled rather than rows: a slate's props share a lineup, a park and a
    starter, so rows are nowhere near independent and resampling them would
    shrink every interval by roughly the square root of the props per game.
    """
    if not path.exists():
        print(f"No calibration map at {path}")
        return 1
    data = json.loads(path.read_text())
    rows = [e for e in graded if e.date >= since and e.raw_prob is not None]
    if not rows:
        print(f"No graded rows priced on or after {since} in the ledger")
        return 1

    by_market: dict[str, list[tuple[float, int, str]]] = {}
    for e in rows:
        if e.raw_prob is None:
            continue
        by_market.setdefault(e.market, []).append(
            (e.raw_prob, 1 if e.result == WIN else 0, f"{e.date} {e.matchup}")
        )

    print(f"{len(rows)} graded row(s) priced on or after {since}")
    print(f"{'market':<14}{'n':>7}{'raw':>10}{'mapped':>10}{'gain':>9}{'95% CI':>22}  keep")
    keep: dict[str, IsotonicMap] = {}
    for market, entry in sorted(data.get("markets", {}).items()):
        pairs = by_market.get(market, [])
        m = IsotonicMap([float(v) for v in entry["x"]], [float(v) for v in entry["y"]])
        if len(pairs) < min_rows:
            print(f"{market:<14}{len(pairs):>7}{'-':>10}{'-':>10}{'-':>9}{'-':>22}  no (thin)")
            continue
        b_raw = sum((p - w) ** 2 for p, w, _ in pairs) / len(pairs)
        b_map = sum((m.apply(p) - w) ** 2 for p, w, _ in pairs) / len(pairs)
        gain = b_raw - b_map
        lo, hi = _gain_interval(pairs, m)
        take = gain > 0 and lo > -_HARM_TOLERANCE
        if take:
            keep[market] = m
        print(
            f"{market:<14}{len(pairs):>7}{b_raw:>10.4f}{b_map:>10.4f}"
            f"{gain:>+9.4f}   {lo:>+8.4f}..{hi:<+8.4f} {'yes' if take else 'no'}"
        )

    if not keep:
        print("\nNo market still improves on its raw probability; the map stays retired")
        return 1
    # Re-stamping is the only edit. A market that failed here, or was too thin to
    # measure, keeps its curve at the basis it was fitted on: that stamp *is* how
    # the file says "retired", so deleting the curve instead would drop the market
    # onto the pooled curve -- a correction nothing measured for it -- and would
    # put it beyond the reach of the next revalidation. The pooled curve itself is
    # not this command's to throw away either: a refit measured it when it adopted
    # the markets that price off it.
    stored = read_stored(path)
    maps = stored.maps | keep
    bases = {mk: b for mk, b in stored.bases.items() if mk not in keep}
    cal = Calibrator(maps=maps, default=stored.current_default())
    cal.to_json(path, bases=bases, rows=stored.rows)
    print(f"\nRe-stamped {len(keep)} market(s) onto {FEATURE_BASIS}: {', '.join(sorted(keep))}")
    retired = sorted(mk for mk, b in bases.items() if b != FEATURE_BASIS)
    print(
        f"Wrote {path}; {len(retired)} market(s) stay retired"
        + (f" ({', '.join(retired)})" if retired else "")
    )
    return 0


def _paired_se(diffs: list[float]) -> float:
    """Standard error of the mean of ``diffs`` (0.0 below two observations)."""
    n = len(diffs)
    if n < 2:
        return 0.0
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return math.sqrt(var / n)


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Refit the isotonic calibration map from the audit ledger.

    Trains on every graded row (pushes dropped) and holds out the most recent
    ``--holdout`` slates to check, market by market, whether the refit map
    actually beats the packaged 2024 fit out of sample. Only the markets that
    win are adopted; the rest keep the packaged map. Winning means beating the
    incumbent by more than one standard error of the paired per-row difference in
    squared error, scored on one row per prop -- a smaller Brier on a holdout of
    complements is not evidence.

    Rows priced before ``FEATURE_BASIS_SINCE`` are dropped: a map learns what
    this engine's probabilities mean, so rows produced by a materially different
    feature basis would teach it to undo a correction rather than measure one.
    """
    cfg = load_config()
    ledger_path = cfg.audit_dir / "ledger.csv"
    graded = [
        e
        for e in engine_rows(load_ledger(ledger_path))
        if e.result in (WIN, LOSS) and e.raw_prob is not None
    ]
    if args.revalidate:
        return _revalidate_map(cfg.calibration_file, graded, args.revalidate, args.min_holdout)
    since = FEATURE_BASIS_SINCE.isoformat()
    entries = [e for e in graded if e.date >= since]
    if not entries and graded:
        print(
            f"{len(graded)} graded row(s) in {ledger_path}, none on or after "
            f"{FEATURE_BASIS_SINCE}: they were priced on a previous feature basis "
            f"({FEATURE_BASIS} is current). Grade a few slates from this engine first."
        )
        return 1
    if not entries:
        print(
            f"No graded rows with a raw probability in {ledger_path}; "
            "re-run `mlb-engine audit` to backfill the raw_prob column"
        )
        return 1

    dates = sorted({e.date for e in entries})
    if len(dates) <= args.holdout:
        print(f"Need more than {args.holdout} graded slates to validate; have {len(dates)}")
        return 1
    split = dates[-args.holdout]

    def rows_of(subset: list[LedgerEntry]) -> list[tuple[str, float, int]]:
        return [
            (e.market, e.raw_prob, 1 if e.result == WIN else 0)
            for e in subset
            if e.raw_prob is not None
        ]

    rows = rows_of(entries)
    train = rows_of([e for e in entries if e.date < split])
    # The fit sees both sides of every prop, which is the whole probability range
    # and no double-counting: isotonic reads (p, won) pairs, not wagers. The
    # holdout is scored on one row per prop, because the two rows of a prop are
    # complements -- carrying both cannot add evidence about whether the refit is
    # better, it only makes the standard error below look smaller by root two.
    test = rows_of(one_side_per_prop([e for e in entries if e.date >= split]))

    packaged = load_calibrator()
    source = calibration_source(cfg.calibration_file)
    refit = Calibrator.fit(train)

    by_market: dict[str, list[tuple[str, float, int]]] = {}
    for row in test:
        by_market.setdefault(row[0], []).append(row)

    # Adopt the refit map per market rather than wholesale. Local history is
    # thin, and on the eight-slate ledger it beat the packaged 2024 fit exactly
    # where that fit was stale or absent (batter_tb had no map at all) while
    # losing on the low-volume game-level markets.
    #
    # "Better" is a paired test, not a comparison of two averages: the same row
    # is scored by both maps, so the quantity with a standard error is the mean
    # per-row difference in squared error. Adopting on any negative delta adopted
    # -0.0001 on 1,106 rows, which is a coin flip dressed as a refit; a market
    # now has to beat the incumbent by more than one standard error of its own
    # difference to replace it.
    print(f"Holdout: {split}..{dates[-1]} ({len(test)} props), trained on {len(train)} rows")
    print(f"{'market':<14}{'n':>7}{'packaged':>11}{'refit':>10}{'delta':>9}{'se':>9}  adopt")
    adopt: list[str] = []
    for market in sorted(by_market):
        subset = by_market[market]
        diffs = [
            (refit.apply(m, p) - w) ** 2 - (packaged.apply(m, p) - w) ** 2 for m, p, w in subset
        ]
        n = len(subset)
        b_old = sum((packaged.apply(m, p) - w) ** 2 for m, p, w in subset) / n
        delta = sum(diffs) / n
        se = _paired_se(diffs)
        take = n >= args.min_holdout and delta < -se
        if take:
            adopt.append(market)
        print(
            f"{market:<14}{n:>7}{b_old:>11.4f}{b_old + delta:>10.4f}"
            f"{delta:>+9.4f}{se:>9.4f}  {'yes' if take else 'no'}"
        )

    if not adopt and not args.force:
        print("\nNo market beat its incumbent by more than one standard error; nothing written")
        return 1

    final = Calibrator.fit(rows)
    # Carry the curves this refit is not replacing, at the basis they were fitted
    # on. Merging ``packaged.maps`` instead carries nothing once a basis bump has
    # retired them -- ``load_calibrator`` has already dropped them -- so the
    # refit would delete the very curves ``--revalidate`` exists to re-measure,
    # and the live file wins over the packaged one, putting them out of reach.
    stored = read_stored(source) if source else StoredMaps({}, {}, final.default)
    maps = dict(stored.maps)
    bases = {mk: b for mk, b in stored.bases.items() if mk not in adopt}
    for market in adopt:
        # A market the fit left on the pooled curve was measured on that curve,
        # so ship it: keeping its old own-map would price it off a curve the
        # holdout never scored.
        if market in final.maps:
            maps[market] = final.maps[market]
        else:
            maps.pop(market, None)
    merged = Calibrator(maps=maps, default=final.default)
    merged.to_json(cfg.calibration_file, bases=bases, rows=len(rows))
    print(f"\nAdopted refit maps for {len(adopt)}: {', '.join(adopt) or 'none'}")
    pooled = sorted(m for m in adopt if m not in final.maps)
    if pooled:
        print(f"On the pooled curve (too thin for their own): {', '.join(pooled)}")
    if bases:
        stale_carried = sorted(m for m, b in bases.items() if b != FEATURE_BASIS)
        print(
            f"Carried {len(bases)} market(s) unchanged"
            + (
                f"; {len(stale_carried)} stay retired until `calibrate --revalidate` "
                f"measures them ({', '.join(stale_carried)})"
                if stale_carried
                else ""
            )
        )
    print(f"Wrote {cfg.calibration_file}")
    return 0


def cmd_promotion_audit(args: argparse.Namespace) -> int:
    """Evaluate MLB graded buys against the shared engine_common.promotion bar."""
    from mlb_engine.audit import promotion as mlb_promotion

    cfg = load_config()
    ledger_path = Path(args.ledger) if args.ledger else cfg.audit_dir / "ledger.csv"
    report = mlb_promotion.evaluate_ledger(ledger_path, max_buy_odds=args.max_buy_odds)
    print(mlb_promotion.render_text(report))
    return 0


def cmd_clv_backtest(args: argparse.Namespace) -> int:
    """Replay the graded-only sharp-dislocation (+CLV) scanner against ledger.csv."""
    from mlb_engine import clv_picks

    cfg = load_config()
    ledger_path = Path(args.ledger) if args.ledger else cfg.audit_dir / "ledger.csv"
    report = clv_picks.backtest_ledger(
        ledger_path,
        min_fair_ev=args.min_fair_ev,
        max_buy_odds=args.max_buy_odds,
        max_juice=args.max_juice,
        require_posted_lineup=args.posted_only,
    )
    print(clv_picks.render_backtest_text(report))
    return 0


def cmd_state(args: argparse.Namespace) -> int:
    """Sync the audit's memory with the state branch.

    Scheduled runs are separate machines: the capture that snapshots the close,
    the morning card that records what was actually recommended and the audit
    that grades it all start with an empty data directory. Pull before a run
    and push after, or CLV has nothing to compare against and the ledger
    resets to a single slate every night.
    """
    cfg = load_config()
    cfg.ensure_dirs()
    if args.direction == "pull":
        dates = (args.date,) if args.date else None
        report = pull_state(cfg.data_dir, branch=args.branch, dates=dates)
    else:
        message = args.message or f"engine state {Date.today().isoformat()}"
        report = push_state(cfg.data_dir, message, branch=args.branch)
    print(report.describe())
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="mlb-engine", description="MLB prediction engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run daily predictions -> Excel")
    r.add_argument("--date", help="slate date YYYY-MM-DD (default: today)")
    r.add_argument("--vsin-csv", help="path to VSIN odds/handle CSV")
    r.add_argument(
        "--fangraphs-csv",
        help="FanGraphs custom-report CSV/XLSX (or a folder of them) for "
        "SIERA/Stuff+/wRC+/xSLG tails; defaults to ~/.mlb_engine/fangraphs/ if present",
    )
    r.add_argument("--sims", type=int, help="Monte Carlo sims per game")
    r.add_argument(
        "--within-hours",
        type=float,
        help="late pass: price only the games starting inside this many hours and "
        "fold them into today's card (leaves the other games' morning prices alone)",
    )
    r.add_argument("--out", help="output .xlsx path")
    r.add_argument("--card", action="store_true", help="also write the daily card (md + html)")
    r.add_argument("--email", action="store_true", help="email the daily card after the run")
    r.add_argument("--to", help="email recipient (default: MLBE_EMAIL_TO)")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("card", help="build the daily card from a prior run's predictions")
    c.add_argument("--date", help="slate date YYYY-MM-DD (default: today)")
    c.add_argument("--email", action="store_true", help="email the card")
    c.add_argument("--to", help="email recipient (default: MLBE_EMAIL_TO)")
    c.set_defaults(func=cmd_card)

    cl = sub.add_parser(
        "close", help="snapshot closing prices for tonight's slate (for CLV scoring)"
    )
    cl.add_argument("--date", help="slate date YYYY-MM-DD (default: today)")
    cl.add_argument(
        "--game-only",
        action="store_true",
        help="skip per-event F5/prop markets: 3 credits for the whole slate",
    )
    cl.add_argument(
        "--within",
        type=float,
        metavar="MIN",
        help="fetch only the games starting within MIN minutes with no close yet "
        "(the per-game close; CLV is scored only on closes taken inside 45 min)",
    )
    cl.set_defaults(func=cmd_close)

    sh = sub.add_parser(
        "shadow",
        help="pin the raw sim to the taped market and write the shadow ledgers (no network, no bets)",
    )
    sh.add_argument("--date", help="slate date YYYY-MM-DD (default: today)")
    sh.set_defaults(func=cmd_shadow)

    lu = sub.add_parser(
        "lineups", help="record today's posted lineups with the time they were first seen"
    )
    lu.add_argument("--date", help="slate date YYYY-MM-DD (default: today)")
    lu.set_defaults(func=cmd_lineups)

    rx = sub.add_parser(
        "react",
        help="watch today's slate and snapshot a game's props on a clock from its lineup posting",
    )
    rx.add_argument("--date", help="slate date YYYY-MM-DD (default: today)")
    rx.add_argument("--hours", type=float, default=4.0, help="how long to watch (default 4)")
    rx.add_argument("--poll", type=float, default=3.0, help="minutes between slate polls (default 3)")
    rx.add_argument(
        "--baseline", type=float, default=60.0,
        help="minutes between before-posting snapshots of a game (default 60)",
    )
    rx.add_argument("--max-games", type=int, default=6, help="games followed per day (default 6)")
    rx.set_defaults(func=cmd_react)

    rr = sub.add_parser("react-report", help="summarise price moves after lineup postings")
    rr.add_argument("--date", help="one slate date YYYY-MM-DD (default: every file on disk)")
    rr.add_argument(
        "--threshold", type=float, default=1.0,
        help="probability points a line must move to count as moved (default 1.0)",
    )
    rr.set_defaults(func=cmd_react_report)

    op = sub.add_parser("opta", help="capture VSIN's Opta prop projections as an outside benchmark")
    op.add_argument(
        "--day",
        type=int,
        default=0,
        help="VSIN slate offset: -1 yesterday, 0 today, 1 tomorrow (default: 0)",
    )
    op.add_argument(
        "--date",
        help="slate date YYYY-MM-DD; must be one of the three VSIN publishes",
    )
    op.set_defaults(func=cmd_opta)

    pp = sub.add_parser(
        "propicks",
        help="capture VSiN's VOLT/JOLT model picks to show beside our own",
    )
    pp.add_argument("--date", help="slate date YYYY-MM-DD (default: today)")
    pp.add_argument("--league", default="MLB", help="league to keep (default: MLB)")
    pp.set_defaults(func=cmd_propicks)

    tr = sub.add_parser(
        "teamrankings",
        help="capture TeamRankings' game-market picks and star ratings as a benchmark",
    )
    tr.add_argument(
        "--date",
        help="slate date YYYY-MM-DD; defaults to the latest slate on their grid",
    )
    tr.set_defaults(func=cmd_teamrankings)

    a = sub.add_parser("audit", help="grade a prior slate and update scorecard")
    a.add_argument("--date", help="slate date to audit YYYY-MM-DD (default: yesterday)")
    a.add_argument(
        "--report", action="store_true", help="also write the daily audit report (md/html/pdf)"
    )
    a.add_argument(
        "--email", action="store_true", help="email the daily audit report after grading"
    )
    a.add_argument("--to", help="email recipient (default: MLBE_EMAIL_TO)")
    a.set_defaults(func=cmd_audit)

    pr = sub.add_parser(
        "promotion",
        help="close test + graduation bar per market from the ledger (display only, no network)",
    )
    pr.add_argument("--ledger", help="ledger CSV (default: the audit ledger)")
    pr.add_argument("--since", help="first slate date YYYY-MM-DD")
    pr.add_argument("--until", help="last slate date YYYY-MM-DD")
    pr.set_defaults(func=cmd_promotion)

    rp = sub.add_parser("report", help="render a daily/weekly audit report from the ledger")
    rp.add_argument("--period", choices=("daily", "weekly"), default="daily", help="report window")
    rp.add_argument("--date", help="end date YYYY-MM-DD (default: yesterday)")
    rp.add_argument("--email", action="store_true", help="email the report")
    rp.add_argument("--to", help="email recipient (default: MLBE_EMAIL_TO)")
    rp.set_defaults(func=cmd_report)

    tf = sub.add_parser("team-form", help="build the season team-form (luck-gap) baseline cache")
    tf.add_argument("--date", help="as-of date YYYY-MM-DD (default: today)")
    tf.add_argument("--days", type=int, default=180, help="season look-back window (days)")
    tf.add_argument("--refresh", action="store_true", help="re-download Statcast for the window")
    tf.set_defaults(func=cmd_team_form)

    rpr = sub.add_parser(
        "ros-prior", help="rebuild the hitter projection the batter prior shrinks toward"
    )
    rpr.add_argument("--season", type=int, help="season being projected (default: this year)")
    rpr.add_argument("--out", help=f"output path (default: {default_ros_prior_path()})")
    rpr.set_defaults(func=cmd_ros_prior)

    cal = sub.add_parser("calibrate", help="refit the calibration map from the audit ledger")
    cal.add_argument("--holdout", type=int, default=2, help="slates held out for validation")
    cal.add_argument(
        "--min-holdout", type=int, default=200, help="holdout rows a market needs to be adopted"
    )
    cal.add_argument("--force", action="store_true", help="write even if no market improves")
    cal.add_argument(
        "--revalidate",
        metavar="DATE",
        help="instead of refitting: re-stamp the markets of the existing map that still "
        "beat the uncalibrated probability on graded rows priced on or after DATE",
    )
    cal.set_defaults(func=cmd_calibrate)

    st = sub.add_parser(
        "state",
        help="sync the audit's memory (predictions, closes, ledger) with the engine-state branch",
    )
    st.add_argument("direction", choices=("pull", "push"))
    st.add_argument(
        "--branch", default=STATE_BRANCH, help=f"state branch (default: {STATE_BRANCH})"
    )
    st.add_argument(
        "--date",
        help="on a pull, restore the pregame predictions for this slate date "
        "(default: the most recent couple on the branch)",
    )
    st.add_argument("--message", help="commit message for a push")
    st.set_defaults(func=cmd_state)

    pa = sub.add_parser(
        "promotion-audit",
        help="grade MLB markets against the shared engine_common.promotion bar (0 API credits)",
    )
    pa.add_argument("--ledger", help="path to ledger.csv (default: ~/.mlb_engine/ledger.csv)")
    pa.add_argument(
        "--max-buy-odds",
        type=float,
        default=150.0,
        help="max American odds for posted-lineup capped slice (default: +150)",
    )
    pa.set_defaults(func=cmd_promotion_audit)

    cb = sub.add_parser(
        "clv-backtest",
        help="offline replay of DK/BetMGM sharp-dislocation (+CLV) rules on ledger.csv (0 API credits)",
    )
    cb.add_argument("--ledger", help="path to ledger.csv (default: ~/.mlb_engine/ledger.csv)")
    cb.add_argument(
        "--min-fair-ev",
        type=float,
        default=0.01,
        help="minimum no-vig sharp EV (default: 0.01 = +1.0%%)",
    )
    cb.add_argument(
        "--max-buy-odds",
        type=float,
        default=150.0,
        help="max American odds ceiling (default: +150)",
    )
    cb.add_argument(
        "--max-juice",
        type=float,
        default=-135.0,
        help="max American juice floor (default: -135)",
    )
    cb.add_argument(
        "--posted-only",
        action="store_true",
        help="restrict replay to rows with posted official lineups",
    )
    cb.set_defaults(func=cmd_clv_backtest)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
