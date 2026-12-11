"""Console entry point for the college-football engine.

Commands mirror the MLB engine:

    cfb-engine run       price today's slate -> Excel + article/PDF + MP3 (+email)
    cfb-engine card      rebuild the article/PDF/MP3 from saved predictions
    cfb-engine close     snapshot the closing market for closing-line value
    cfb-engine opener    capture the coming week's boards near the open (graded only)
    cfb-engine audit     grade a past slate, update the ledger, email the recap
    cfb-engine report    rebuild the ledger workbook from history (no grading)
    cfb-engine calibrate refit the probability calibration from the ledger
    cfb-engine backtest  A/B the score engines (normal vs markov) on a season
    cfb-engine scorecard print the rolling PPV/NPV-by-market scorecard
    cfb-engine probation grade markets, live screens and candidate screens
    cfb-engine weekly    write (and email) the weekly audit: the week + the ledger
    cfb-engine shop      totals at the card's number vs the best number vs Kalshi
    cfb-engine novig     the card's sides valued at the close at the book vs at Novig
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from cfb_engine.audit import altlines, closefill, early, novig, shop, snapshot, watchlist
from cfb_engine.audit.availability import read_log, summarize
from cfb_engine.audit.clv import (
    ClosingQuote,
    ClvSummary,
    bet_clv_summary,
    close_due,
    closing_quotes,
    clv_gap,
    compute_clv,
    drop_in_play,
    load_closing,
    merge_closing,
    save_closing,
    timely_close,
    timely_clv,
    timely_only,
)
from cfb_engine.audit.grade import ResultIndex, build_result_index, grade, result_for
from cfb_engine.audit.ledger import (
    LedgerEntry,
    OverallMetrics,
    daily_rollup,
    engine_metrics,
    entries_from_graded,
    load_ledger,
    market_metrics,
    overall_metrics,
    price_bucket_metrics,
    update_ledger,
)
from cfb_engine.audit.priced import (
    PricedStat,
    contradictions,
    engine_priced_stat,
    priced_findings,
    priced_stats,
)
from cfb_engine.audit.probation import (
    CANDIDATE_SCREENS,
    Probation,
    candidate_probation,
    probation_rows,
    rule_probation,
)
from cfb_engine.audit.scorecard import append_scorecard, build_scorecard
from cfb_engine.audit.weekly import weekly_audit
from cfb_engine.config import Config, load_config
from cfb_engine.data.cfbd import CFBDClient
from cfb_engine.data.oddsapi import OddsAPIClient
from cfb_engine.data.teamnames import norm
from cfb_engine.market import atscontext, lowtotal, unitranks, yppmatch
from cfb_engine.market.tiers import Tier
from cfb_engine.output.audit_report import generate_audit_report
from cfb_engine.output.card import generate_daily_card
from cfb_engine.output.excel import write_ledger_workbook, write_workbook
from cfb_engine.output.podcast import PodcastView, podcast_view
from cfb_engine.output.weekly_report import generate_weekly_report
from cfb_engine.pipeline import Pipeline
from cfb_engine.recommendations import Recommendation, load_json, save_json
from cfb_engine.state import auto_pull, auto_push
from engine_common.podcasts import state as podcast_state
from engine_common.podcasts.episodes import store_dir
from engine_common.podcasts.shows import CFB
from engine_runtime import faststart

_EASTERN = ZoneInfo("America/New_York")
_AUDIT_CATCH_UP_DAYS = 14


def _today() -> Date:
    return datetime.now(_EASTERN).date()


def _day(args: argparse.Namespace) -> Date:
    if args.date:
        return Date.fromisoformat(args.date)
    return _today()


def _audit_day(args: argparse.Namespace) -> Date:
    """The slate an audit grades: yesterday's, since the audit runs after midnight.

    The scheduled audit fires at 03:00 with no ``--date``; today's slate has
    no predictions yet, so defaulting to today grades nothing, every night.
    """
    if args.date:
        return Date.fromisoformat(args.date)
    return _today() - timedelta(days=1)


def _season(cfg: Config, day: Date) -> int:
    if cfg.season:
        return cfg.season
    return day.year - 1 if day.month <= 2 else day.year


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def _state_pull(cfg: Config, day: Date | None = None) -> None:
    """Recover state written by an earlier run, possibly on another machine."""
    if not cfg.state_sync:
        return
    dates = (day.isoformat(),) if day is not None else None
    report = auto_pull(cfg.data_dir, branch=cfg.state_branch, dates=dates)
    if report is not None:
        print(f"State: {report.describe()}")
    podcast_state.auto_pull(store_dir(), branch=cfg.state_branch)


def _state_push(cfg: Config, message: str) -> None:
    if not cfg.state_sync:
        return
    report = auto_push(cfg.data_dir, message, branch=cfg.state_branch)
    if report is not None:
        print(f"State: {report.describe()}")
    podcast_state.auto_push(store_dir(), message, branch=cfg.state_branch)


def _podcast_view(cfg: Config, recs: list[Recommendation], day: Date) -> PodcastView | None:
    """The slate's podcast picks for the PDF; a failure here never stops the card."""
    try:
        return podcast_view(store_dir(), cfg.podcast_ledger_file, recs, day)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("podcast picks left off the card: %s", exc)
        return None


def _line_agrees_record(cfg: Config) -> Probation | None:
    """The graded-only totals rule's record so far, for the card."""
    entries = load_ledger(cfg.ledger_file) if cfg.ledger_file.exists() else []
    if not entries:
        return None
    (verdict,) = rule_probation(entries)
    return verdict


def _watchlist(cfg: Config, through: Date | None = None) -> watchlist.Watchlist | None:
    """Every graded-only rule's record so far (to ``through`` when given), for the top of the slate."""
    entries = load_ledger(cfg.ledger_file) if cfg.ledger_file.exists() else []
    if through is not None:
        entries = [e for e in entries if e.date <= through.isoformat()]
    return watchlist.build(entries, altlines.alts(cfg.alt_ledger_file)) if entries else None


def _low_total_record(cfg: Config) -> Probation | None:
    """The low-total Under candidate screen's record so far, for the card."""
    entries = load_ledger(cfg.ledger_file) if cfg.ledger_file.exists() else []
    if not entries:
        return None
    screen = tuple(c for c in CANDIDATE_SCREENS if c.name == lowtotal.RULE_NAME)
    (verdict,) = candidate_probation(entries, screen)
    return verdict


def _tier(rec: Recommendation) -> str:
    return str(getattr(rec.tier, "value", rec.tier))


def _capture_alt_lines(cfg: Config, day: Date, recs: list[Recommendation]) -> None:
    """Alternate numbers for each game with a spread buy or graded-only total."""
    if os.getenv("CFBE_ALT_LINES", "1") == "0":
        return
    matchups = {r.matchup for r in recs if altlines.tracked(r.market, _tier(r), r.pass_gate)}
    if not matchups:
        return
    odds = OddsAPIClient(
        cfg.creds.odds_api_key, regions=cfg.odds_regions, cache_dir=cfg.odds_cache_dir, cache_ttl=0
    )
    n = altlines.append(odds.fetch_alt_lines(day, matchups), cfg.altlines_file(day))
    print(f"Alternate lines: {n} quotes for {len(matchups)} game(s) -> {cfg.altlines_file(day)}")


def _grade_alt_lines(
    cfg: Config, day: Date, graded: list[tuple[Recommendation, str]], index: ResultIndex
) -> int:
    quotes = altlines.load(cfg.altlines_file(day))
    if not quotes:
        return 0
    out: list[altlines.AltRow] = []
    for rec, _ in graded:
        tier = _tier(rec)
        if rec.line is None or not altlines.tracked(rec.market, tier, rec.pass_gate):
            continue
        final = result_for(rec, index)
        side = rec.side if rec.market == "game_total" else rec.team_side
        if final is None or not side:
            continue
        home_pts, away_pts = final.home_points, final.away_points
        if rec.home_abbrev and norm(final.away).startswith(norm(rec.home_abbrev)):
            home_pts, away_pts = away_pts, home_pts
        out += altlines.grade(
            date=day.isoformat(),
            matchup=rec.matchup,
            market=rec.market,
            selection=rec.selection,
            main_line=rec.line,
            tier=tier,
            side=side,
            home_pts=home_pts,
            away_pts=away_pts,
            rows=quotes,
            kickoff_utc=rec.kickoff_utc or "",
            p_main=rec.bet_prob if rec.bet_prob is not None else rec.model_prob,
            mean=rec.exp_total if rec.market == "game_total" else rec.exp_margin,
            sd=rec.exp_total_sd if rec.market == "game_total" else rec.exp_margin_sd,
            thr=cfg.ev.for_market(rec.market),
            main_edge=rec.edge,
        )
    n = altlines.save_day(cfg.alt_ledger_file, day.isoformat(), out)
    print(f"Graded {n} alternate lines (tracked only) -> {cfg.alt_ledger_file}")
    return n


def cmd_alt_report(cfg: Config, args: argparse.Namespace) -> int:
    rows = altlines.report(cfg.alt_ledger_file)
    if not rows:
        print("No graded alternate lines yet.")
        return 0
    print(f"{'group':34s} {'n':>5s} {'W-L':>9s} {'units':>8s} {'ROI':>7s}")
    for label, n, w, lo, units, roi in rows:
        print(f"{label:34s} {n:5d} {f'{w}-{lo}':>9s} {units:+8.2f} {roi:+7.1%}")
    return 0


def cmd_alt_regrade(cfg: Config, args: argparse.Namespace) -> int:
    """Regrade every slate with saved alternate quotes, so older rows get engine prices."""
    days = sorted(
        Date.fromisoformat(p.stem.removeprefix("altlines_"))
        for p in cfg.audit_dir.glob("altlines_*.jsonl")
    )
    for day in days:
        if not cfg.predictions_file(day).exists():
            print(f"{day}: no saved predictions, skipped")
            continue
        index = _result_index(cfg, day)
        _grade_alt_lines(cfg, day, _grade_slate(cfg, day, index), index)
    return 0


def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    day = _day(args)
    # The first-seen board may already be on the branch from another machine's
    # earlier capture; drift is measured from it, so it has to be here first.
    _state_pull(cfg, day)
    pipe = Pipeline(cfg)
    recs = pipe.run(day)
    if not recs:
        print(f"No NCAAF recommendations for {day}.")
        return 0

    save_json(recs, cfg.predictions_file(day))
    _capture_alt_lines(cfg, day, recs)
    _state_push(cfg, f"cfb run {day.isoformat()}: {len(recs)} markets priced")
    xlsx = write_workbook(recs, cfg.output_dir / f"PayoffPitch_CFB_{day.isoformat()}.xlsx", day)
    print(f"Wrote {len(recs)} recommendations -> {xlsx}")

    extra = [(xlsx.name, xlsx.read_bytes())]
    generate_daily_card(
        recs,
        day,
        cfg,
        email=not args.no_email,
        to=args.to,
        extra_attachments=extra,
        line_agrees_record=_line_agrees_record(cfg),
        low_total_record=_low_total_record(cfg),
        watching=_watchlist(cfg),
        podcast=_podcast_view(cfg, recs, day),
        units=_card_units(cfg, day),
    )
    return 0


def cmd_card(cfg: Config, args: argparse.Namespace) -> int:
    day = _day(args)
    path = cfg.predictions_file(day)
    if not path.exists():
        _state_pull(cfg, day)
    if not path.exists():
        print(f"No saved predictions for {day} ({path}); run `cfb-engine run` first.")
        return 1
    recs = load_json(path)
    xlsx = cfg.output_dir / f"PayoffPitch_CFB_{day.isoformat()}.xlsx"
    extra = [(xlsx.name, xlsx.read_bytes())] if xlsx.exists() else None
    generate_daily_card(
        recs,
        day,
        cfg,
        email=not args.no_email,
        to=args.to,
        extra_attachments=extra,
        line_agrees_record=_line_agrees_record(cfg),
        low_total_record=_low_total_record(cfg),
        watching=_watchlist(cfg),
        podcast=_podcast_view(cfg, recs, day),
        units=_card_units(cfg, day),
    )
    return 0


def cmd_close(cfg: Config, args: argparse.Namespace) -> int:
    day = _day(args)
    within = getattr(args, "within", None)
    if within is not None:
        # Kickoffs come from the slate's saved predictions: free, no Odds API call.
        # A card priced on another machine is pulled from the state branch first.
        if not cfg.predictions_file(day).exists():
            _state_pull(cfg, day)
        recs = load_json(cfg.predictions_file(day)) if cfg.predictions_file(day).exists() else []
        kicks = {r.matchup: r.kickoff_utc or "" for r in recs}
        sides: dict[str, set[str]] = {}
        for r in recs:
            sides.setdefault(r.matchup, set()).add(snapshot.key(r.matchup, r.market, r.selection))
        now = datetime.now(timezone.utc)
        due = close_due(kicks, load_closing(cfg.closing_file(day)), now, within, sides)
        if not due:
            print(f"No game kicks off within {within:g} min without a close; nothing fetched")
            return 0
        print(f"Closing {len(due)} game(s): {', '.join(due)}")
    odds = OddsAPIClient(
        cfg.creds.odds_api_key, regions=cfg.odds_regions, cache_dir=cfg.odds_cache_dir, cache_ttl=0
    )
    slate, board = odds.fetch_board(day)
    if not slate.games:
        print(f"No NCAAF games to snapshot for {day}.")
        return 0
    _state_pull(cfg, day)
    fresh = closing_quotes(slate, board)
    quotes = merge_closing(load_closing(cfg.closing_file(day)), fresh)
    save_closing(quotes, cfg.closing_file(day))
    shop.append(shop.capture_rows(slate, board, shop.CLOSE), cfg.books_file(day))
    # Also seed the first-seen board, in case a capture beats the day's run to
    # the market: it is written once and never overwritten, so whichever command
    # sees the board first sets the baseline and the other is a no-op.
    board_path = cfg.board_file(day)
    baseline = snapshot.merge_first_wins(snapshot.load(board_path), fresh)
    snapshot.save(baseline, board_path)
    kept = len(quotes) - len(fresh)
    detail = f", {kept} carried over from an earlier capture" if kept > 0 else ""
    print(
        f"Captured {len(fresh)} closing quotes; {len(quotes)} total{detail} "
        f"-> {cfg.closing_file(day)}"
    )
    _state_push(cfg, f"cfb close {day.isoformat()}: {len(quotes)} prices")
    return 0


def cmd_early(cfg: Config, args: argparse.Namespace) -> int:
    """Price the coming Saturday days ahead, as a record graded beside Saturday's card.

    Write-once: the point is the number as it stood that morning, so a second run
    for the same slate keeps the first. Nothing is emailed and the day's card,
    board and drift gate are untouched.
    """
    today = _today()
    day = Date.fromisoformat(args.date) if args.date else early.next_saturday(today)
    if day <= today:
        print(f"{day} is not ahead of today ({today}); an early card is priced before its slate.")
        return 1
    _state_pull(cfg, day)
    path = cfg.early_file(day)
    if path.exists():
        print(f"Early card for {day} already saved ({path}); keeping it.")
        return 0
    odds = OddsAPIClient(
        cfg.creds.odds_api_key, regions=cfg.odds_regions, cache_dir=cfg.odds_cache_dir, cache_ttl=0
    )
    recs = Pipeline(cfg, odds=odds).run(day, early=True)
    if not recs:
        print(f"No NCAAF markets posted yet for {day}.")
        return 0
    save_json(recs, path)
    buys = sum(r.tier in (Tier.STRONG, Tier.MODERATE) for r in recs)
    print(f"Early card for {day}: {len(recs)} markets priced, {buys} buys -> {path}")
    _state_push(cfg, f"cfb early {day.isoformat()}: {len(recs)} markets priced")
    return 0


def _cards(paths: dict[str, Path]) -> dict[str, list[Recommendation]]:
    return {day: load_json(path) for day, path in paths.items() if path.exists()}


def _early_bars(cfg: Config) -> list[early.CloseBar]:
    """Tuesday's pre-registered spread bar beside the same rule on Saturday's card."""
    rows = load_ledger(cfg.early_ledger_file)
    days = sorted({e.date for e in rows})
    if not days:
        return []
    tuesday = _cards({d: cfg.early_file(Date.fromisoformat(d)) for d in days})
    saturday = _cards({d: cfg.predictions_file(Date.fromisoformat(d)) for d in tuesday})
    return early.bars(tuesday, rows, saturday, load_ledger(cfg.ledger_file))


def _cents(v: float | None) -> str:
    return f"{v:+.1%}" if v is not None else ""


def cmd_early_report(cfg: Config, args: argparse.Namespace) -> int:
    _state_pull(cfg)
    rows = early.compare(load_ledger(cfg.early_ledger_file), load_ledger(cfg.ledger_file))
    if not rows[0].n:
        print("No graded early cards yet.")
        return 0
    print(
        f"{'group':40s} {'n':>4s} {'W-L-P':>9s} {'units':>8s} {'ROI':>7s} {'CLV pts':>8s} "
        f"{'EV at close':>11s} {'pts vs Sat':>10s}"
    )
    for r in rows:
        clv = f"{r.clv_pts:+.2f}" if r.clv_pts is not None else ""
        gained = f"{r.pts_gained:+.2f}" if r.pts_gained is not None else ""
        wlp = f"{r.wins}-{r.losses}-{r.pushes}"
        print(
            f"{r.label:40s} {r.n:4d} {wlp:>9s} {r.units:+8.2f} {r.roi:+7.1%} {clv:>8s} "
            f"{_cents(r.close_ev):>11s} {gained:>10s}"
        )
    print(f"\nPre-registered bar: positive EV at the close over {early.BAR_GAMES} games")
    for b in _early_bars(cfg):
        se = f"± {b.se:.1%}" if b.se is not None else ""
        print(f"{b.label:55s} {b.n:4d} {_cents(b.close_ev):>7s} {se:>8s}  {b.verdict}")
    return 0


def cmd_opener(cfg: Config, args: argparse.Namespace) -> int:
    """Seed each coming slate's opener board, the earliest quote per side winning.

    The day's first board is captured hours before the card, so on most slates
    the pre-bet movement it measures is zero. One request a day for the coming
    week moves that baseline back toward the open, without touching the board
    the live drift gate reads.
    """
    first = _day(args)
    odds = OddsAPIClient(
        cfg.creds.odds_api_key, regions=cfg.odds_regions, cache_dir=cfg.odds_cache_dir, cache_ttl=0
    )
    boards = odds.fetch_boards(first, cfg.opener_days)
    if not boards:
        print(f"No NCAAF boards posted in the {cfg.opener_days} days from {first}.")
        return 0
    _state_pull(cfg)
    for day, (slate, board) in sorted(boards.items()):
        path = cfg.opener_file(day)
        existing = snapshot.load(path)
        merged = snapshot.merge_first_wins(existing, snapshot.board_quotes(slate, board))
        snapshot.save(merged, path)
        shop.append(shop.capture_rows(slate, board, shop.OPENER), cfg.books_file(day))
        print(
            f"{day}: {len(slate.games)} games, {len(merged) - len(existing)} new opener "
            f"quotes ({len(merged)} total) -> {path}"
        )
    _state_push(cfg, f"cfb opener {first.isoformat()}: {len(boards)} slates")
    return 0


def _result_index(cfg: Config, day: Date) -> ResultIndex:
    cfbd = CFBDClient(cfg.creds.cfbd_api_key)
    return build_result_index(cfbd.fetch_results(_season(cfg, day), day))


def _grade_slate(
    cfg: Config, day: Date, index: ResultIndex | None = None
) -> list[tuple[Recommendation, str]]:
    recs = load_json(cfg.predictions_file(day))
    index = index if index is not None else _result_index(cfg, day)
    graded: list[tuple[Recommendation, str]] = []
    for rec in recs:
        res = result_for(rec, index)
        if res is None:
            continue
        outcome = grade(rec, res)
        if outcome is not None:
            graded.append((rec, outcome))
    return graded


def _missed_slates(cfg: Config, before: Date) -> list[Date]:
    """Recent slates with saved predictions that never reached the ledger."""
    graded = {e.date for e in load_ledger(cfg.ledger_file)}
    earliest = before - timedelta(days=_AUDIT_CATCH_UP_DAYS)
    out: list[Date] = []
    for path in cfg.audit_dir.glob("predictions_*.json"):
        try:
            day = Date.fromisoformat(path.stem.removeprefix("predictions_"))
        except ValueError:
            continue
        if earliest <= day < before and day.isoformat() not in graded:
            out.append(day)
    return sorted(out)


def _unit_ranks(cfg: Config, day: Date) -> unitranks.UnitRanks:
    """Unit ranks on the games played before ``day``'s slate (empty if CFBD has none)."""
    cfbd = CFBDClient(cfg.creds.cfbd_api_key)
    season = _season(cfg, day)
    end = unitranks.prior_week(cfbd.fetch_schedule(season), day)
    return unitranks.rank_teams(cfbd.fetch_unit_stats(season, end))


def _card_units(cfg: Config, day: Date) -> unitranks.UnitRanks:
    """The ledger's unit ranks for ``day``, for the slate's italics; empty if CFBD fails."""
    try:
        return _unit_ranks(cfg, day)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("unit ranks left off the card: %s", exc)
        return {}


def _ypp_book(cfg: Config, day: Date) -> yppmatch.TeamYPP:
    """Team YPP on the games played before ``day``'s slate (empty if CFBD has none)."""
    cfbd = CFBDClient(cfg.creds.cfbd_api_key)
    season = _season(cfg, day)
    end = unitranks.prior_week(cfbd.fetch_schedule(season), day)
    return yppmatch.team_ypp(cfbd.fetch_team_stats(season, end))


def _stamp_ypp(entries: list[LedgerEntry], book: yppmatch.TeamYPP) -> int:
    n = 0
    for e in entries:
        stamped = yppmatch.stamp(e.market, e.matchup, book)
        if stamped is not None:
            e.ypp_tags = stamped
            n += 1
    return n


def _stamp_units(entries: list[LedgerEntry], ranks: unitranks.UnitRanks) -> int:
    n = 0
    for e in entries:
        stamped = unitranks.stamp(e.market, e.selection, e.matchup, ranks)
        if stamped is not None:
            e.unit_ranks, e.opp_unit_ranks = stamped
            n += 1
    return n


def _stamp_shop(
    cfg: Config,
    day: Date,
    entries: list[LedgerEntry],
    graded: list[tuple[Recommendation, str]],
    index: ResultIndex,
) -> int:
    rows = shop.load(cfg.books_file(day))
    if not rows:
        return 0
    n = 0
    for e, (rec, _) in zip(entries, graded, strict=True):
        final = result_for(rec, index)
        total = final.home_points + final.away_points if final is not None else None
        n += shop.stamp(e, rec.side, total, rows, cfg.shop_books, cfg.model.total_sd)
    return n


def _stamp_novig(
    cfg: Config,
    day: Date,
    entries: list[LedgerEntry],
    graded: list[tuple[Recommendation, str]],
    index: ResultIndex,
    closing: dict[str, ClosingQuote],
) -> int:
    quotes = snapshot.load(cfg.novig_file(day))
    if not quotes:
        return 0
    return sum(
        novig.stamp(
            e,
            rec,
            quotes,
            closing,
            result_for(rec, index),
            margin_sd=cfg.model.margin_sd,
            total_sd=cfg.model.total_sd,
        )
        for e, (rec, _) in zip(entries, graded, strict=True)
    )


def _stamp_clv(
    cfg: Config,
    entries: list[LedgerEntry],
    graded: list[tuple[Recommendation, str]],
    closing: dict[str, ClosingQuote],
) -> None:
    if not closing:
        return
    # entries_from_graded emits one entry per graded rec, in order, so the
    # rec's side (cover/over/under) travels with its ledger row.
    for e, (rec, _) in zip(entries, graded, strict=True):
        res = compute_clv(
            e.matchup,
            e.market,
            e.selection,
            e.odds,
            e.fair_prob,
            closing,
            bet_line=e.line,
            side=rec.side,
            margin_sd=cfg.model.margin_sd,
            total_sd=cfg.model.total_sd,
        )
        e.close_odds, e.close_prob, e.clv, e.clv_ev = res.as_tuple()
        e.clv_pts = res.clv_pts


def _audit_early(
    cfg: Config, day: Date, index: ResultIndex, closing: dict[str, ClosingQuote]
) -> int:
    """Grade the slate's Tuesday card, if it has one, into the early ledger."""
    path = cfg.early_file(day)
    if not path.exists():
        return 0
    graded = []
    for rec in load_json(path):
        res = result_for(rec, index)
        outcome = grade(rec, res) if res is not None else None
        if outcome is not None:
            graded.append((rec, outcome))
    entries = entries_from_graded(graded, day)
    _stamp_clv(cfg, entries, graded, closing)
    update_ledger(cfg.early_ledger_file, entries, day)
    print(f"Graded {len(entries)} early-card markets -> {cfg.early_ledger_file}")
    return len(entries)


def _audit_slate(cfg: Config, day: Date) -> tuple[list[LedgerEntry], int] | None:
    """Grade one slate into the ledger; the merged ledger and rows graded, or None."""
    index = _result_index(cfg, day)
    graded = _grade_slate(cfg, day, index)
    _grade_podcasts(cfg, day, index)
    if not graded:
        print(f"No graded markets for {day} yet (results may not be final).")
        return None

    entries = entries_from_graded(graded, day)
    for e, (rec, _) in zip(entries, graded, strict=True):
        final = result_for(rec, index)
        e.conf_tier = atscontext.result_tier(final) if final is not None else None
    closing, in_play = drop_in_play(
        load_closing(cfg.closing_file(day)), snapshot.load(cfg.board_file(day))
    )
    if in_play:
        print(
            f"Close ignored for {len(in_play)} game(s) quoted in play: {', '.join(sorted(in_play))}"
        )
    closing, stale = timely_only(closing)
    if stale:
        print(f"Close ignored for {stale} side(s) not captured within 45 min of kickoff")
    _stamp_clv(cfg, entries, graded, closing)
    _stamp_units(entries, _unit_ranks(cfg, day))
    _stamp_ypp(entries, _ypp_book(cfg, day))
    _stamp_shop(cfg, day, entries, graded, index)
    _stamp_novig(cfg, day, entries, graded, index, closing)
    _grade_alt_lines(cfg, day, graded, index)
    merged = update_ledger(cfg.ledger_file, entries, day)
    print(f"Graded {len(entries)} markets; ledger now {len(merged)} rows.")
    _audit_early(cfg, day, index, closing)

    scorecard = build_scorecard(graded, day)
    append_scorecard(scorecard, cfg.scorecard_file)
    buy = next((r for r in scorecard if r.market == "All" and r.tier == "Buy (S+M)"), None)
    if buy is not None and buy.n:
        print(
            f"Buy PPV {buy.ppv:.1%} vs break-even {buy.breakeven:.1%} "
            f"(edge {buy.edge_vs_be:+.1%}); ROI {buy.roi:+.1%} on {buy.n} bets."
        )

    return merged, len(entries)


def cmd_audit(cfg: Config, args: argparse.Namespace) -> int:
    day = _audit_day(args)
    if args.date:
        _state_pull(cfg, day)
        days = [day]
    else:
        _state_pull(cfg)
        days = [*_missed_slates(cfg, day), day]
    if not any(cfg.predictions_file(d).exists() for d in days):
        print(f"No saved predictions for {day}; nothing to grade.")
        return 1

    done: list[tuple[Date, int]] = []
    merged: list[LedgerEntry] = []
    for d in days:
        if not cfg.predictions_file(d).exists():
            print(f"No saved predictions for {d}; nothing to grade.")
            continue
        if d != day:
            print(f"Catching up {d}: predictions saved but never graded.")
        result = _audit_slate(cfg, d)
        if result is not None:
            merged, n = result
            done.append((d, n))
    if not done:
        return 0

    last, n_last = done[-1]
    _emit_ledger(cfg, merged, last, n_graded=n_last, email=not args.no_email, to=args.to)
    graded = ", ".join(f"{d.isoformat()}: {n} graded" for d, n in done)
    _state_push(cfg, f"cfb audit {graded}")
    return 0


def _grade_podcasts(cfg: Config, day: Date, index: ResultIndex) -> int:
    """Grade the podcast picks on ``day``'s games into their own ledger.

    Kept apart from the engine's ledger and fail-soft: a problem here is printed
    and the engine's audit carries on untouched.
    """
    from cfb_engine.audit.clv import drop_in_play, load_closing
    from cfb_engine.podcast.extract import load_extractions
    from cfb_engine.podcast.picks import grade_row, slate_picks
    from cfb_engine.podcast.picks import update_ledger as update_podcast_ledger
    from engine_common.podcasts.extract import PICKS_DIR

    try:
        store = store_dir()
        if not (store / PICKS_DIR).exists():
            return 0
        recs = load_json(cfg.predictions_file(day))
        slate = slate_picks(load_extractions(store), recs, day)
        if not slate.placed:
            return 0
        board = snapshot.load(cfg.board_file(day))
        closing, _ = drop_in_play(load_closing(cfg.closing_file(day)), board)
        closing, _ = timely_only(closing)
        rows = [grade_row(pl, index, board, closing) for pl in slate.placed]
        graded = [r for r in rows if r["result"]]
        update_podcast_ledger(cfg.podcast_ledger_file, rows, day)
        print(
            f"Podcast picks {day}: {len(graded)} graded of {len(rows)} on the card "
            f"-> {cfg.podcast_ledger_file}"
        )
        return len(graded)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("podcast grading skipped for %s: %s", day, exc)
        return 0


def cmd_podcast(cfg: Config, args: argparse.Namespace) -> int:
    """Read the shows' new episodes, then grade CFB's podcast picks on past slates.

    The read is the shared one (:func:`engine_common.podcasts.run.read_feeds`):
    every show in the registry, each episode transcribed and extracted once for
    every league it covers, so the NFL card finds its picks already read.
    ``--shows`` narrows it. Never prices anything: ``--card`` rebuilds the PDF
    from the saved card, with no email, so a pick that lands after the 09:00 run
    still reaches the PDF.
    """
    from engine_common.podcasts.run import read_feeds
    from engine_common.podcasts.shows import BY_KEY, SHOWS

    _state_pull(cfg)
    now = datetime.now(timezone.utc)
    since = (
        datetime.combine(Date.fromisoformat(args.since), datetime.min.time(), timezone.utc)
        if args.since
        else now - timedelta(days=9)
    )
    shows = [BY_KEY[k] for k in args.shows.split(",")] if args.shows else list(SHOWS)
    rep = read_feeds(
        store_dir(),
        since,
        now,
        shows=shows,
        transcribe_missing=not args.no_transcribe,
        legacy=[cfg.data_dir],
    )
    n_picks = rep.by_league.get(CFB, 0)

    today = _today()
    for path in sorted(cfg.audit_dir.glob("predictions_*.json")):
        day = Date.fromisoformat(path.stem.removeprefix("predictions_"))
        if since.date() <= day < today:
            _grade_podcasts(cfg, day, _result_index(cfg, day))

    if args.card:
        day = _day(args)
        if cfg.predictions_file(day).exists():
            recs = load_json(cfg.predictions_file(day))
            generate_daily_card(
                recs,
                day,
                cfg,
                email=False,
                to=None,
                line_agrees_record=_line_agrees_record(cfg),
                low_total_record=_low_total_record(cfg),
                watching=_watchlist(cfg),
                podcast=_podcast_view(cfg, recs, day),
                units=_card_units(cfg, day),
            )
    _state_push(cfg, f"cfb podcast {now.date().isoformat()}: {n_picks} picks")
    return 0


def cmd_report(cfg: Config, args: argparse.Namespace) -> int:
    _state_pull(cfg)
    entries = load_ledger(cfg.ledger_file)
    if not entries:
        print("Ledger is empty; run `cfb-engine audit` first.")
        return 1
    day = _day(args)
    _emit_ledger(cfg, entries, day, n_graded=0, email=not args.no_email, to=args.to)
    return 0


def cmd_weekly(cfg: Config, args: argparse.Namespace) -> int:
    """Article of the seven slates ending ``--date`` (default yesterday) and the ledger."""
    _state_pull(cfg)
    entries = load_ledger(cfg.ledger_file)
    if not entries:
        print("Ledger is empty; run `cfb-engine audit` first.")
        return 1
    end = _audit_day(args)
    report = weekly_audit(_timely_clv(cfg, entries), end)
    out = generate_weekly_report(
        report,
        cfg,
        email=not args.no_email,
        to=args.to,
        fast=_fast_start(cfg, entries, end),
        early_bars=_early_bars(cfg),
        novig_rows=novig.compare(_timely_clv(cfg, entries)),
        watching=_watchlist(cfg, end),
    )
    for line in report.week.findings + report.ledger.findings:
        print(f"- {line}")
    print(f"Wrote weekly audit -> {out['pdf'] or out['html']}")
    return 0


def _fast_start(cfg: Config, entries: list[LedgerEntry], end: Date) -> list[faststart.Read]:
    """The fast-start study over every slate through ``end`` (empty without a CFBD key)."""
    from cfb_engine.audit import faststart as cfb_fast
    from cfb_engine.data.cfbd import CFBDClient

    days = sorted({e.date for e in entries if Date.fromisoformat(e.date) <= end})
    closings = {d: load_closing(cfg.closing_file(Date.fromisoformat(d))) for d in days}
    cfbd = CFBDClient(cfg.creds.cfbd_api_key)
    seasons = sorted({_season(cfg, Date.fromisoformat(d)) for d in days})
    try:
        games = [g for s in seasons for g in cfbd.fetch_line_scores(s)]
    except Exception as exc:  # noqa: BLE001 - a study table must not stop the audit
        logging.getLogger(__name__).warning("fast-start study skipped: %s", exc)
        return []
    return cfb_fast.reads(closings, games)


def cmd_calibrate(cfg: Config, args: argparse.Namespace) -> int:
    from cfb_engine.audit.grade import PUSH
    from cfb_engine.calibration import Calibrator

    entries = load_ledger(cfg.ledger_file)
    rows: list[tuple[str, float, int]] = []
    for e in entries:
        if e.result == PUSH:
            continue
        prob = e.raw_prob if e.raw_prob is not None else e.model_prob
        rows.append((e.market, prob, 1 if e.result == "win" else 0))
    if not rows:
        print("No graded, non-push bets in the ledger to calibrate from.")
        return 1
    calib = Calibrator.fit(rows)
    calib.to_json(cfg.calibration_file)
    print(f"Fit calibration from {len(rows)} graded bets -> {cfg.calibration_file}")
    return 0


def cmd_backtest(cfg: Config, args: argparse.Namespace) -> int:
    from cfb_engine.backtest import run_backtest

    season = args.season or _season(cfg, _day(args))
    scores = run_backtest(cfg, season)
    if not scores:
        print(f"No completed games / ratings for {season} to backtest.")
        return 1
    print(f"Engine A/B on {season} ({scores[0].n} games), same ratings-implied means:")
    print(f"{'engine':>8}  {'Brier':>7}  {'logloss':>8}  {'margin RMSE':>12}  {'total RMSE':>11}")
    for s in scores:
        print(
            f"{s.engine:>8}  {s.brier:>7.4f}  {s.logloss:>8.4f}  "
            f"{s.margin_rmse:>12.2f}  {s.total_rmse:>11.2f}"
        )
    print(
        "note: means are shared, so RMSE is identical by design; the engines differ\n"
        "only in distribution shape, which shows up in Brier/logloss (moneyline)."
    )
    return 0


def cmd_latency(cfg: Config, args: argparse.Namespace) -> int:
    """Print the availability log's lead time and the movement left after it."""
    sightings = read_log(cfg.availability_file)
    if not sightings:
        print(
            "No absences logged yet; `cfb-engine run` appends to "
            f"{cfg.availability_file} whenever the feed lists someone out."
        )
        return 1
    print(summarize(sightings))
    print()
    print(f"{'game':<34}{'player':<24}{'pos':<5}{'lead h':>8}{'move':>8}{'obs':>5}")
    for s in sightings:
        lead = f"{s.lead_s / 3600.0:+.1f}" if s.lead_s is not None else "-"
        move = f"{s.move_after:+.2f}" if s.move_after is not None else "-"
        print(
            f"{s.game[:33]:<34}{s.player[:23]:<24}{s.position[:4]:<5}"
            f"{lead:>8}{move:>8}{s.observations:>5}"
        )
    return 0


def cmd_scorecard(cfg: Config, args: argparse.Namespace) -> int:
    _state_pull(cfg)
    if not cfg.scorecard_file.exists():
        print("No scorecard yet; run `cfb-engine audit` on graded slates first.")
        return 1
    print(cfg.scorecard_file.read_text().rstrip())
    return 0


def cmd_probation(cfg: Config, args: argparse.Namespace) -> int:
    """Read the verdicts without grading a slate or sending anything."""
    _state_pull(cfg)
    entries = load_ledger(cfg.ledger_file)
    if not entries:
        print("Ledger is empty; run `cfb-engine audit` on graded slates first.")
        return 1
    entries = _timely_clv(cfg, entries)
    money = [
        engine_priced_stat(entries),
        *priced_stats(entries, lambda k: _MARKET_LABEL.get(k, k)),
    ]
    _print_money(money, market_metrics(entries))
    _print_probation(probation_rows(entries, args.since))
    return 0


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_MARKET_LABEL = {
    "game_ml": "Moneyline",
    "game_ats": "Spread (ATS)",
    "game_total": "Totals",
}


def _print_money(money: list[PricedStat], markets: list[OverallMetrics]) -> None:
    """The money record beside the PPV record, and the contradictions between them."""
    printable = [s for s in money if s.n]
    if not printable:
        return
    print("\nWhat the prices did (Needs = win rate the price demands):")
    for s in printable:
        print(
            f"  {s.label:<14} n={s.n:<4} win%={s.win_rate * 100:5.1f} "
            f"needs={s.breakeven * 100:5.1f} gap={s.shortfall * 100:+5.1f}pts "
            f"ROI={s.roi * 100:+6.1f}% units={s.units:+.2f}"
        )
    for finding in priced_findings(money):
        print(f"  - {finding}")
    # PPV lift per market, keyed the way the money table is, so the two tables
    # can be compared row for row.
    label_to_key = {v: k for k, v in _MARKET_LABEL.items()}
    lift = {
        label_to_key[m.tier]: m.win_pct - m.required_win_pct
        for m in markets
        if m.tier in label_to_key and m.n
    }
    for s, gap in contradictions(money, lift):
        print(
            f"  - {s.label}: picked well and still lost "
            f"({gap * 100:+.1f}pts of win-rate lift, {s.roi * 100:+.1f}% ROI) "
            "-- the side is right and the price already knows"
        )


_GRADED_ONLY_KINDS = ("candidate", "upgrade", "rule")


def _print_probation(verdicts: list[Probation]) -> None:
    if not verdicts:
        return
    print(
        "\nProbation: markets on their own buys, screens on what they refused, "
        "candidates on what they would refuse or upgrade"
    )
    print("  (acts only on volume + size + both halves agreeing; see audit/probation.py)")
    for p in verdicts:
        flag = "->" if p.actionable else "  "
        print(
            f"  {flag} {p.status:<9} {p.name:<28} n={p.n:<5} "
            f"ROI={p.roi * 100:+6.1f}% se={p.se * 100:4.1f} "
            f"halves {p.first_half * 100:+6.1f}% / {p.second_half * 100:+6.1f}%"
        )
    for p in verdicts:
        if p.actionable:
            print(f"  - {p.finding}")


_BUY_TIERS = {Tier.STRONG.value, Tier.MODERATE.value}


def _favors_fair(e: LedgerEntry) -> bool:
    return e.fair_prob is not None and e.model_prob > e.fair_prob


def _side_of(market: str, selection: str) -> str | None:
    if market != "game_total":
        return None
    head = selection.split(" ", 1)[0].lower()
    return head if head in ("over", "under") else None


def _restamp_clv(cfg: Config, entries: list[LedgerEntry], closing: dict[str, ClosingQuote]) -> None:
    for e in entries:
        res = compute_clv(
            e.matchup,
            e.market,
            e.selection,
            e.odds,
            e.fair_prob,
            closing,
            bet_line=e.line,
            side=_side_of(e.market, e.selection),
            margin_sd=cfg.model.margin_sd,
            total_sd=cfg.model.total_sd,
        )
        e.close_odds, e.close_prob, e.clv, e.clv_ev = res.as_tuple()
        e.clv_pts = res.clv_pts
        novig.revalue(
            e,
            closing,
            _side_of(e.market, e.selection),
            margin_sd=cfg.model.margin_sd,
            total_sd=cfg.model.total_sd,
        )


def cmd_repair_closes(cfg: Config, args: argparse.Namespace) -> int:
    """Purge in-play quotes from every saved close and re-stamp the ledger's CLV.

    Closes captured before ``close`` learned to skip games in play hold live
    prices for whichever games were on the field at capture time. Nothing
    recorded when each quote was taken, so the quote is judged against the
    first-seen board (:func:`cfb_engine.audit.clv.in_play_games`); a rejected
    game's CLV goes blank rather than wrong. Ledger rows are re-stamped from the
    cleaned files, results and prices untouched.
    """
    _state_pull(cfg)
    entries = load_ledger(cfg.ledger_file)
    dates = sorted({e.date for e in entries})
    dropped_total = 0
    for iso in dates:
        day = Date.fromisoformat(iso)
        closing = load_closing(cfg.closing_file(day))
        if not closing:
            continue
        kept, bad = drop_in_play(closing, snapshot.load(cfg.board_file(day)))
        if bad:
            save_closing(kept, cfg.closing_file(day))
            dropped_total += len(bad)
            print(f"{iso}: dropped in-play close for {len(bad)} game(s): {', '.join(sorted(bad))}")
        day_rows = [e for e in entries if e.date == iso]
        _restamp_clv(cfg, day_rows, timely_only(kept)[0])
        update_ledger(cfg.ledger_file, day_rows, day)
    merged = load_ledger(cfg.ledger_file)
    stamped = sum(1 for e in merged if e.clv is not None)
    print(
        f"Ledger {len(merged)} rows; {stamped} carry a pregame close, {dropped_total} game closes purged."
    )
    if dropped_total:
        _state_push(cfg, f"cfb repair-closes: {dropped_total} in-play closes purged")
    return 0


def cmd_close_backfill(cfg: Config, args: argparse.Namespace) -> int:
    """Buy the per-game close for graded buys that have none, from Odds API history.

    One historical snapshot ``--lead`` minutes before each kickoff window; only sides
    without a timely close are written, then the ledger's CLV is re-stamped. Without
    ``--buy`` it prints the plan and its credit cost and spends nothing.
    """
    _state_pull(cfg)
    entries = load_ledger(cfg.ledger_file)
    need = closefill.missing(
        entries, lambda iso: load_closing(cfg.closing_file(Date.fromisoformat(iso)))
    )
    if args.date:
        need = {d: m for d, m in need.items() if d == args.date}
    if not need:
        print("Every graded buy already has a timely close; nothing to buy")
        return 0
    odds = OddsAPIClient(
        cfg.creds.odds_api_key,
        regions=cfg.odds_regions,
        cache_dir=cfg.odds_cache_dir,
        cache_ttl=10**9,
    )
    if args.buy and not odds.available():
        print("No Odds API key (ODDS_API_KEY); nothing bought")
        return 1
    plan: dict[str, dict[str, list[str]]] = {}
    unknown: dict[str, set[str]] = {}
    for iso, matchups in sorted(need.items()):
        day = Date.fromisoformat(iso)
        path = cfg.predictions_file(day)
        recs = load_json(path) if path.exists() else []
        kicks = {r.matchup: r.kickoff_utc for r in recs if r.matchup in matchups and r.kickoff_utc}
        lost = matchups - set(kicks)
        if lost and args.buy:
            found = odds.historical_kickoffs(day)
            kicks |= {m: found[m] for m in lost if found.get(m)}
            lost = matchups - set(kicks)
        if lost:
            unknown[iso] = lost
        plan[iso] = closefill.windows(kicks, args.lead)
    snaps = sum(len(w) for w in plan.values())
    guess = 0 if args.buy else sum(len(m) for m in unknown.values())
    lookups = 0 if args.buy else len(unknown)
    games = sum(len(m) for m in need.values())
    print(
        f"{games} game(s) on {len(need)} slate(s) lack a timely close: {snaps} snapshot(s)"
        + (f" + up to {guess} for {guess} game(s) with no stored kickoff" if guess else "")
        + f", about {closefill.cost(snaps + guess, cfg.odds_regions, lookups)} credits"
    )
    if not args.buy:
        for iso, lost in sorted(unknown.items()):
            print(f"  {iso}: kickoff looked up at buy time for {', '.join(sorted(lost))}")
        print("Plan only; rerun with --buy to spend the credits")
        return 0
    filled_total = 0
    for iso, wins in plan.items():
        day = Date.fromisoformat(iso)
        closing = load_closing(cfg.closing_file(day))
        before = sum(1 for q in closing.values() if timely_close(q))
        for at, group in wins.items():
            stamp, slate, board = odds.fetch_historical_board(day, at)
            seen = _parse_utc(stamp)
            if seen is None:
                print(f"{iso} {at}: no snapshot returned")
                continue
            fresh = closing_quotes(slate, board, now=seen)
            want = set(group)
            closing = closefill.fill(
                closing, {k: q for k, q in fresh.items() if k.split("|", 1)[0] in want}
            )
        added = sum(1 for q in closing.values() if timely_close(q)) - before
        filled_total += added
        save_closing(closing, cfg.closing_file(day))
        day_rows = [e for e in entries if e.date == iso]
        _restamp_clv(cfg, day_rows, timely_only(closing)[0])
        update_ledger(cfg.ledger_file, day_rows, day)
        missed = need[iso] - {k.split("|", 1)[0] for k, q in closing.items() if timely_close(q)}
        tail = f"; still no close for {', '.join(sorted(missed))}" if missed else ""
        print(f"{iso}: {added} timely close side(s) added{tail}")
    stamped = sum(1 for e in load_ledger(cfg.ledger_file) if e.clv is not None)
    print(f"Added {filled_total} close side(s); {stamped} ledger rows now carry a timely close")
    if odds.credits_remaining is not None:
        print(f"Odds API credits remaining: {odds.credits_remaining:,}")
    if filled_total:
        _state_push(cfg, f"cfb close-backfill: {filled_total} historical closes")
    return 0


def _parse_utc(stamp: str) -> datetime | None:
    try:
        t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def cmd_shop(cfg: Config, args: argparse.Namespace) -> int:
    """Totals graded at the card's number vs the best allowed number vs Kalshi."""
    _state_pull(cfg)
    entries = load_ledger(cfg.ledger_file)
    books = ", ".join(cfg.shop_books) if cfg.shop_books else "every book"
    for graded_only, title in ((True, "Graded-only totals"), (False, "All priced totals")):
        print(f"{title} (best number among {books}):")
        for r in shop.records(entries, graded_only=graded_only):
            print(
                f"  {r.label:<28} n={r.n:<4} {r.wins}-{r.losses}-{r.pushes}  "
                f"{r.units:+.2f}u  ROI {r.roi:+.1%}"
            )
    return 0


def cmd_novig(cfg: Config, args: argparse.Namespace) -> int:
    """The card's sides valued at the close at the card's book and at Novig."""
    _state_pull(cfg)
    rows = novig.compare(_timely_clv(cfg, load_ledger(cfg.ledger_file)))
    print(
        f"{'group':20s} {'with Novig':>12s} {'EV@close book':>13s} {'Novig':>7s} "
        f"{'gain':>16s} {'ROI book':>8s} {'Novig':>7s}  verdict"
    )
    for r in rows:
        gain = "" if r.gain is None else f"{r.gain:+.2%} ± {r.gain_se or 0:.2%}"
        print(
            f"{r.label:20s} {f'{r.n} of {r.of}':>12s} {_cents(r.book_ev):>13s} "
            f"{_cents(r.novig_ev):>7s} {gain:>16s} {_cents(r.book_roi):>8s} "
            f"{_cents(r.novig_roi):>7s}  {r.verdict}"
        )
    return 0


def _stamp_context(cfg: Config, day: Date, entries: list[LedgerEntry]) -> int:
    """Conference tier and AP top-25 on graded rows from before those columns existed.

    Taken from the slate's saved predictions and its CFBD finals, the same sources the
    audit stamps them from, so a backfilled row reads as if it had been graded today.
    """
    path = cfg.predictions_file(day)
    if not path.exists():
        return 0
    recs = {(r.matchup, r.market, r.selection): r for r in load_json(path)}
    index = _result_index(cfg, day) if any(e.conf_tier is None for e in entries) else None
    n = 0
    for e in entries:
        rec = recs.get((e.matchup, e.market, e.selection))
        if rec is None:
            continue
        stamped = False
        if e.top25 is None and (top := atscontext.top25_game(rec.brief)) is not None:
            e.top25, stamped = top, True
        final = result_for(rec, index) if e.conf_tier is None and index is not None else None
        if final is not None and (tier := atscontext.result_tier(final)) is not None:
            e.conf_tier, stamped = tier, True
        n += stamped
    return n


def cmd_stamp_units(cfg: Config, args: argparse.Namespace) -> int:
    """Stamp point-in-time context on graded rows lacking it.

    Unit ranks (ATS/ML), YPP tags (totals), conference tier and AP top-25.
    """
    _state_pull(cfg)
    entries = load_ledger(cfg.ledger_file)
    # A blank CSV cell loads as "", not None, so "never stamped" is both sides blank.
    units_todo = {
        e.date
        for e in entries
        if e.market in unitranks.MARKETS and not e.unit_ranks and not e.opp_unit_ranks
    }
    ypp_todo = {e.date for e in entries if e.market == "game_total" and e.ypp_tags is None}
    context_todo = {e.date for e in entries if e.conf_tier is None or e.top25 is None}
    todo = units_todo | ypp_todo | context_todo
    total = 0
    for iso in sorted(todo):
        day = Date.fromisoformat(iso)
        day_rows = [e for e in entries if e.date == iso]
        n = _stamp_units(day_rows, _unit_ranks(cfg, day)) if iso in units_todo else 0
        n += _stamp_ypp(day_rows, _ypp_book(cfg, day)) if iso in ypp_todo else 0
        n += _stamp_context(cfg, day, day_rows) if iso in context_todo else 0
        if n:
            update_ledger(cfg.ledger_file, day_rows, day)
            total += n
        print(f"{iso}: stamped {n} row(s).")
    print(f"Stamped {total} ledger row(s) across {len(todo)} slate(s).")
    if total:
        _state_push(cfg, f"cfb stamp-units: {total} rows")
    return 0


def _timely_clv(cfg: Config, entries: list[LedgerEntry]) -> list[LedgerEntry]:
    """Copies of the rows for the reports, CLV kept only on closes within 45 min of kickoff."""
    return timely_clv(entries, lambda iso: load_closing(cfg.closing_file(Date.fromisoformat(iso))))


def _emit_ledger(
    cfg: Config,
    entries: list[LedgerEntry],
    day: Date,
    *,
    n_graded: int,
    email: bool,
    to: str | None,
) -> None:
    entries = _timely_clv(cfg, entries)
    overall = [engine_metrics(entries), *overall_metrics(entries)]
    daily = daily_rollup(entries)
    markets = market_metrics(entries)
    clv_rows = bet_clv_summary(
        [(e.category, e.tier in _BUY_TIERS, _favors_fair(e), e.clv, e.clv_ev) for e in entries]
    )
    gap = clv_gap(
        [(e.tier in _BUY_TIERS, e.model_prob, e.fair_prob, e.clv, e.clv_ev) for e in entries]
    )
    price_rows = price_bucket_metrics(entries)
    money = [
        engine_priced_stat(entries),
        *priced_stats(entries, lambda k: _MARKET_LABEL.get(k, k)),
    ]
    if cfg.held_books:
        held = [e for e in entries if e.book in cfg.held_books]
        label = f"Buys at books you hold ({', '.join(cfg.held_books)})"
        money.append(engine_priced_stat(held, label))
        clv_rows += [
            ClvSummary(label, c.n, c.mean_clv, c.beat_close_pct, c.mean_clv_ev)
            for c in bet_clv_summary(
                [(e.category, e.tier in _BUY_TIERS, _favors_fair(e), e.clv, e.clv_ev) for e in held]
            )
            if c.label == "Buys · ALL"
        ]
    verdicts = probation_rows(entries)
    slate_buy = None
    if n_graded:
        today = [e for e in entries if e.date == day.isoformat()]
        slate_buy = next((m for m in overall_metrics(today) if m.tier == "Buy (S+M)"), None)
    xlsx = write_ledger_workbook(
        entries,
        overall,
        daily,
        cfg.audit_dir / f"PayoffPitch_CFB_Ledger_{day.isoformat()}.xlsx",
        market_rows=markets,
        clv_rows=clv_rows,
        price_rows=price_rows,
        money_rows=money,
        probation_rows=verdicts,
    )
    print(f"Wrote ledger workbook -> {xlsx}")
    _print_money(money, markets)
    _print_probation(verdicts)
    extra = [(xlsx.name, xlsx.read_bytes())]
    generate_audit_report(
        day,
        overall,
        clv_rows,
        n_graded,
        cfg,
        email=email,
        to=to,
        extra_attachments=extra,
        price_rows=price_rows,
        money_rows=money,
        probation=[p.finding for p in verdicts if p.actionable],
        slate_buy=slate_buy,
        tracked=[p for p in verdicts if p.kind in _GRADED_ONLY_KINDS],
        gap=gap,
    )


# --------------------------------------------------------------------------- #
# argparse
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cfb-engine", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser, *, email: bool = False) -> None:
        sp.add_argument(
            "--date",
            help="slate date YYYY-MM-DD (default: today, US/Eastern; audit: yesterday)",
        )
        if email:
            sp.add_argument("--no-email", action="store_true", help="write files but do not email")
            sp.add_argument("--to", help="override the email recipient")

    add_common(sub.add_parser("run", help="price today's slate"), email=True)
    add_common(
        sub.add_parser("card", help="rebuild article/PDF/MP3 from saved predictions"), email=True
    )
    cl = sub.add_parser("close", help="snapshot the closing market")
    add_common(cl)
    cl.add_argument(
        "--within",
        type=float,
        default=None,
        metavar="MIN",
        help="fetch only if a game kicks off within MIN minutes with no close yet",
    )
    add_common(sub.add_parser("opener", help="capture the coming week's boards near the open"))
    add_common(
        sub.add_parser(
            "early", help="price the coming Saturday days ahead (record only; default next Sat)"
        )
    )
    sub.add_parser("early-report", help="Tuesday cards vs Saturday cards on the same slates")
    add_common(sub.add_parser("audit", help="grade a slate and update the ledger"), email=True)
    sub.add_parser("alt-report", help="record of the tracked alternate spreads and totals")
    sub.add_parser(
        "alt-regrade", help="regrade saved alternate lines with engine prices (no credits)"
    )
    sub.add_parser("repair-closes", help="purge in-play quotes from saved closes and re-stamp CLV")
    bf = sub.add_parser(
        "close-backfill", help="buy the historical close for graded buys that have none"
    )
    bf.add_argument("--date", help="only this slate date YYYY-MM-DD (default: every slate)")
    bf.add_argument(
        "--buy", action="store_true", help="spend the credits (default: print the plan)"
    )
    bf.add_argument(
        "--lead",
        type=float,
        default=closefill.LEAD_MIN,
        metavar="MIN",
        help="minutes before kickoff to read the snapshot (default: 10; must be under 45)",
    )
    sub.add_parser(
        "stamp-units",
        help="stamp pre-slate unit ranks (ATS/ML), YPP tags (totals), conference tier and AP "
        "top-25 on graded ledger rows lacking them",
    )
    sub.add_parser(
        "shop", help="totals graded at the card's number vs the best allowed number vs Kalshi"
    )
    sub.add_parser("novig", help="the card's sides valued at the close at the book vs at Novig")
    add_common(sub.add_parser("report", help="rebuild the ledger workbook/report"), email=True)
    add_common(
        sub.add_parser("weekly", help="weekly audit article: the week + the ledger to date"),
        email=True,
    )
    add_common(sub.add_parser("calibrate", help="refit probability calibration"))
    bt = sub.add_parser("backtest", help="A/B the score engines (normal vs markov)")
    bt.add_argument("--season", type=int, help="season year (default: inferred)")
    bt.add_argument("--date", help="slate date used to infer the season")
    add_common(sub.add_parser("scorecard", help="print the PPV/NPV-by-market scorecard"))
    pb = sub.add_parser("probation", help="grade markets, screens and candidate screens")
    pb.add_argument(
        "--since",
        help="ISO date to start the window at (default: all history); pass the date "
        "a screen was last changed so its old regime cannot vouch for the new one",
    )
    sub.add_parser("latency", help="how early the injury feed reaches us, vs the line")
    pc = sub.add_parser("podcast", help="read the shows' CFB picks and grade past slates")
    add_common(pc)
    pc.add_argument("--since", help="ISO date to read episodes from (default: 9 days ago)")
    pc.add_argument("--shows", help="comma-separated show keys (default: all)")
    pc.add_argument("--no-transcribe", action="store_true", help="only use saved transcripts")
    pc.add_argument("--card", action="store_true", help="rebuild --date's PDF, no email")
    return p


_DISPATCH = {
    "run": cmd_run,
    "card": cmd_card,
    "close": cmd_close,
    "alt-report": cmd_alt_report,
    "alt-regrade": cmd_alt_regrade,
    "opener": cmd_opener,
    "early": cmd_early,
    "early-report": cmd_early_report,
    "audit": cmd_audit,
    "repair-closes": cmd_repair_closes,
    "close-backfill": cmd_close_backfill,
    "stamp-units": cmd_stamp_units,
    "shop": cmd_shop,
    "novig": cmd_novig,
    "report": cmd_report,
    "weekly": cmd_weekly,
    "calibrate": cmd_calibrate,
    "backtest": cmd_backtest,
    "scorecard": cmd_scorecard,
    "probation": cmd_probation,
    "latency": cmd_latency,
    "podcast": cmd_podcast,
}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not hasattr(args, "no_email"):
        args.no_email = False
    if not hasattr(args, "to"):
        args.to = None
    cfg = load_config()
    return _DISPATCH[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
