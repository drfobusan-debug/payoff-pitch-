"""``cbb-engine``: commands — capture | watch | price | audit | screens | picks | singles | picks-audit | results | torvik | budget | gaps.

``capture`` is one tick of the §5 cadence: it decides from the slate's tips which
of board / featured / close passes are due, pulls only those, and writes each as
its own Parquet shard through the runtime. Pricing, the card and the audit come
with later phases; nothing here writes a ledger row.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cbb_engine import (
    altlines,
    audit,
    audit_report,
    bands,
    bandwatch,
    cadence,
    card,
    checklist,
    dailypicks,
    dailypicks_audit,
    email,
    history,
    pace,
    parlay_picks,
    pick_audit,
    pilot,
    podcast,
    state,
    study,
    teamgroups,
    teamscreen,
)
from cbb_engine.config import SPORT, SPORT_KEY, data_dir, dry_run, load_config, runtime_root
from cbb_engine.data import capture, espn, injuries, player_impact, torvik, vsin_splits, watch
from cbb_engine.markets import EVENT_MARKETS, FEATURED
from cbb_engine.models import distribution as dist
from cbb_engine.models import margin as mg
from cbb_engine.output import movement, pdf, teamstats
from engine_common import novig
from engine_common.bands import BandRead
from engine_common.podcasts import state as podcast_state
from engine_common.podcasts.episodes import store_dir
from engine_common.podcasts.run import read_feeds, run_within
from engine_common.podcasts.shows import CBB, SHOWS
from engine_runtime import faststart, ledger, quotes, runner, views
from engine_runtime.odds_client import OddsClient

log = logging.getLogger(__name__)


def _parse_date(raw: str | None, now: datetime | None = None) -> Date:
    """The slate day, on the same US clock ``capture.slate_date_of`` files games under.

    The UTC date rolls over at 7 pm Eastern, so a default taken from it made every
    evening tick look for tomorrow's slate: tonight's 7-11 pm tips, most of a
    slate, never reached a close pass.
    """
    if raw:
        return Date.fromisoformat(raw)
    return (now or datetime.now(timezone.utc)).astimezone(capture.ET).date()


def _client(cache_ttl: int | None = None) -> OddsClient | None:
    cfg = load_config()
    client = OddsClient(
        SPORT,
        SPORT_KEY,
        cfg.creds.odds_api_key,
        regions=cfg.regions,
        cache_dir=data_dir() / "cache" / "oddsapi",
        cache_ttl=cfg.cache_ttl if cache_ttl is None else cache_ttl,
        runtime_root=runtime_root(),
    )
    if not client.available():
        print("no Odds API key (THE_ODDS_API_KEY / ODDS_API_KEY)", file=sys.stderr)
        return None
    return client


def _last_pass(manifest: list[dict[str, object]], kind: str) -> datetime | None:
    stamps = [
        cadence.parse_utc(str(m["captured_at"])) for m in manifest if m.get("pass_kind") == kind
    ]
    held = [s for s in stamps if s is not None]
    return max(held) if held else None


def _last_tick(manifest: list[dict[str, object]]) -> datetime | None:
    stamps = [cadence.parse_utc(str(m.get("captured_at", ""))) for m in manifest]
    held = [s for s in stamps if s is not None]
    return max(held) if held else None


def _closes_taken(manifest: list[dict[str, object]]) -> set[str]:
    out: set[str] = set()
    for m in manifest:
        if m.get("pass_kind") != "close":
            continue
        ids = m.get("event_ids")
        out.update(str(e) for e in ids) if isinstance(ids, list) else out.add(str(m.get("event_id", "")))
    return out


def cmd_capture(args: argparse.Namespace) -> int:
    cfg = load_config()
    day = _parse_date(args.date)
    root = runtime_root()
    client = _client()
    if client is None:
        return 2
    state.auto_pull(trees=("quotes", "splits"))
    now = datetime.now(timezone.utc)
    at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    events = client.events(commenceTimeFrom=now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    slate = [
        e
        for e in events
        if capture.slate_date_of(str(e.get("commence_time", ""))) == day.isoformat()
    ]
    tips = {
        eid: t
        for eid, raw in capture.tips_of(slate).items()
        if (t := cadence.parse_utc(raw)) is not None
    }
    if not tips:
        print(f"{day}: no posted games")
        return 0
    manifest = quotes.read_manifest(root, SPORT, day.isoformat())
    written: list[str] = []

    def shard(kind: str, rows: list[quotes.Quote], pass_id: str, **extra: object) -> None:
        p = quotes.write_shard(
            root, SPORT, day.isoformat(), rows, pass_id=pass_id, pass_kind=kind, extra=extra
        )
        if p is not None:
            written.append(p.name)

    interval = cadence.slate_board_interval(tips.values(), now, cfg.cadence)
    if args.force or cadence.due(_last_pass(manifest, "board"), interval, now):
        ps = runner.start(SPORT, day.isoformat(), "board", root, started_at=at)

        def board(p: runner.Pass) -> None:
            evs = client.board(FEATURED, pass_id=p.pass_id)
            p.spend(client.spent - p.credits)
            shard(
                "board",
                capture.rows_from_events(
                    evs, captured_at=p.started_at, pass_id=p.pass_id, pass_kind="board"
                ),
                p.pass_id,
                teams=capture.teams(evs),
                interval_min=interval,
            )
            _capture_novig(client, p.pass_id, p.started_at)
            p.spend(client.spent - p.credits)
            sp = vsin_splits.write_capture(
                root, day.isoformat(), p.pass_id,
                vsin_splits.fetch(day, captured_at=p.started_at, pass_id=p.pass_id),
            )
            if sp is not None:
                written.append(sp.name)
            if cfg.event_markets_on:
                for eid in sorted(tips)[: cfg.max_events]:
                    ev = client.event(eid, EVENT_MARKETS, pass_id=p.pass_id)
                    if ev is not None:
                        shard(
                            "board",
                            capture.rows_from_events(
                                [ev],
                                captured_at=p.started_at,
                                pass_id=f"{p.pass_id}_{eid[:8]}",
                                pass_kind="board",
                            ),
                            f"{p.pass_id}_{eid[:8]}",
                            event_id=eid,
                        )

        ps.run("board", board)

    pulled = watch.pull_forward(data_dir(), day)
    if cadence.featured_due(tips.values(), now, cfg.cadence) and (
        args.force
        or pulled
        or cadence.due(_last_pass(manifest, "featured"), cfg.cadence.featured, now)
    ):
        ps = runner.start(SPORT, day.isoformat(), "featured", root, started_at=at)

        def featured(p: runner.Pass) -> None:
            evs = client.board(FEATURED, pass_id=p.pass_id)
            p.spend(client.spent - p.credits)
            shard(
                "featured",
                capture.rows_from_events(
                    evs, captured_at=p.started_at, pass_id=p.pass_id, pass_kind="featured"
                ),
                p.pass_id,
                teams=capture.teams(evs),
                pulled_forward=pulled,
            )

        ps.run("featured", featured)

    taken = _closes_taken(manifest)
    closing = {e for e in cadence.close_due(tips, now, cfg.cadence) if args.force or e not in taken}
    catchup = set(cadence.catchup_close_due(tips, taken, _last_tick(manifest), now, cfg.cadence)) - closing
    closing |= catchup
    if closing:
        ps = runner.start(SPORT, day.isoformat(), "close", root, started_at=at)

        def close(p: runner.Pass) -> None:
            evs = [e for e in client.board(FEATURED, pass_id=p.pass_id) if str(e.get("id", "")) in closing]
            p.spend(client.spent - p.credits)
            rows = capture.rows_from_events(evs, captured_at=p.started_at, pass_id=p.pass_id, pass_kind="close")
            shard(
                "close", rows, p.pass_id,
                event_ids=sorted({q.event_id for q in rows}), teams=capture.teams(evs),
                catchup_ids=sorted(catchup),
            )

        ps.run("close", close)

    if written:
        state.auto_push(f"cbb capture {day} {len(written)} shard(s)", trees=("quotes", "splits"))
    print(
        f"{day}: {len(tips)} game(s); wrote {written}; spent {client.spent}; remaining {client.credits_remaining}"
    )
    return 0


def _capture_novig(client: OddsClient, pass_id: str, taken: str) -> None:
    """Novig's board beside the card (graded only; never priced). CBBE_NOVIG=0 turns it off."""
    if os.getenv("CBBE_NOVIG", "1") == "0":
        return
    try:
        evs = client.board(FEATURED, pass_id=f"{pass_id}_novig", bookmakers=novig.BOOK)
        rows = capture.rows_from_events(evs, captured_at=taken, pass_id=pass_id, pass_kind="novig")
        novig.append(
            data_dir() / "novig.jsonl",
            (
                novig.record(
                    novig.key(q.event_id, q.market, q.side),
                    q.line,
                    q.american,
                    q.opposite_american,
                    taken,
                    q.tip_utc,
                )
                for q in rows
                if q.book == novig.BOOK
            ),
        )
    except Exception as exc:  # noqa: BLE001 - bookkeeping must not cost the capture
        log.warning("Novig capture skipped (%s)", exc)


def _pass_time(pass_id: str) -> str:
    """The UTC stamp a pass id carries ("featured_20261101T163017Z" -> ISO); "" if none."""
    m = re.search(r"(\d{8})T(\d{6})Z", pass_id)
    if m is None:
        return ""
    d, t = m.groups()
    return f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}Z"


def cmd_novig(args: argparse.Namespace) -> int:
    """The ledger's rows valued at the close at the book vs at Novig, same side and line."""
    root = runtime_root()
    index = novig.load(data_dir() / "novig.jsonl")
    days = sorted(p.name for p in (root / "ledger" / SPORT).glob("*") if p.is_dir())
    rows = [r for d in days for r in ledger.record(root, SPORT, d).values()]
    pairs = []
    for r in bands.main_rows(rows):
        book_ev = bands.close_implied(r)
        if book_ev is None or r.american is None or r.pnl is None:
            continue
        q = novig.as_of(index, novig.key(r.event_id, r.market, r.side), r.line, _pass_time(r.pass_id))
        at = (
            None
            if q is None
            else novig.close_ev_at_novig(r.american, book_ev, float(str(q["american"])))
        )
        pairs.append(novig.Pair(r.market, f"{r.slate_date}|{r.event_id}", r.is_buy, book_ev, at))
    print(novig.render(novig.compare(pairs)))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    day = _parse_date(args.date)
    root = data_dir()
    at = quotes.now_utc()
    games = espn.ESPNClient().scoreboard(day, archive=root)
    html = None if args.no_rotowire else watch.fetch_rotowire()
    inj_payload = None if args.no_rotowire else injuries.fetch()
    _, players = player_impact.load_as_of(root, day)
    manifest_teams = [t for pair in _manifest_teams(runtime_root(), day).values() for t in pair]
    hits = watch.tick(
        root,
        day,
        games,
        html,
        at=at,
        injury_payload=inj_payload,
        players=players,
        slate_teams=manifest_teams,
    )
    for h in hits:
        print("HIT", json.dumps(h))
    print(f"{day}: {len(games)} game(s) on ESPN, {len(hits)} hit(s); no credits spent")
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    day = _parse_date(args.date)
    games = espn.ESPNClient().scoreboard(day, archive=data_dir())
    for g in games:
        f = g.final
        score = f"{f[0]}-{f[1]} halves {g.away_halves}/{g.home_halves}" if f else g.state
        print(f"{g.away} @ {g.home}{' (N)' if g.neutral else ''}: {score}")
    return 0


def cmd_torvik(args: argparse.Namespace) -> int:
    day = _parse_date(args.date)
    client = torvik.TorvikClient()
    for name in args.files:
        p = client.archive(data_dir(), name, day)
        print(f"{name}: {'wrote ' + str(p) if p else 'FAILED'}")
    return 0


def cmd_price(args: argparse.Namespace) -> int:
    """Write the card pass (bet of record) from the latest board/featured shard."""
    day = _parse_date(args.date)
    root = runtime_root()
    state.auto_pull(trees=("quotes", "ledger"))
    ps = runner.start(SPORT, day.isoformat(), "featured", root)
    hits_path = data_dir() / "watch" / day.isoformat() / "hits.jsonl"
    pending = set()
    if hits_path.exists():
        for line in hits_path.read_text().splitlines():
            h = json.loads(line)
            if "espn_id" in h:
                pending.add(str(h["espn_id"]))
    cfg = load_config()
    priced = card.price(
        root,
        day.isoformat(),
        pass_id=ps.pass_id,
        pass_kind="featured",
        code_sha=ps.code_sha,
        env_lock_hash=ps.env_lock_hash,
        pending_events=pending,
        width=dist.load_width(),
        margin=mg.load(),
        max_live_buys=cfg.exposure.max_live_buys,
        max_per_book=cfg.exposure.max_per_book,
    )
    if priced is None:
        print(f"{day}: no board shard to price")
        return 1
    if dry_run():
        args.dry_run = True
        print("CBBE_DRY_RUN=1: no ledger rows, no email")
    if not args.dry_run:
        ledger.write_once(root, SPORT, day.isoformat(), ps.pass_id, priced.rows)
    text = card.render(priced.rows)
    out = data_dir() / "cards" / f"{day.isoformat()}_{ps.pass_id}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    paths = {"card": out}
    card_pdf = _card_pdf(root, day, ps.pass_id, priced.rows, out.with_suffix(".pdf"))
    if card_pdf is not None:
        paths["card_pdf"] = card_pdf
    if not args.dry_run and cfg.alt_lines_on:
        try:
            client = _client(cache_ttl=0)
            if client is not None:
                n = altlines.capture_for(client, root, day.isoformat(), ps.pass_id, priced.rows, max_events=cfg.max_events)
                print(f"alternate lines: {n} quote(s) for {len(altlines.tracked(priced.rows))} bought game(s)")
        except Exception:
            log.warning("CBB alternate lines failed; the card goes out without them", exc_info=True)
    if not args.dry_run:
        state.auto_push(f"cbb card {day} {ps.pass_id}", trees=("ledger", "cards", "quotes"))
    if args.email and not args.dry_run:
        print(
            f"emailed {email.send(cfg, subject=f'CBB card {day} ({ps.pass_id})', text=text, paths=paths, to=args.to)}"
        )
    return 0


def _manifest_teams(root: Path, day: Date) -> dict[str, tuple[str, str]]:
    teams: dict[str, tuple[str, str]] = {}
    for m in quotes.read_manifest(root, SPORT, day.isoformat()):
        tm = m.get("teams")
        if isinstance(tm, dict):
            teams.update({str(k): (str(v[0]), str(v[1])) for k, v in tm.items()})
    return teams


def _season_ctx(
    root: Path, season: list[ledger.Row], day: Date
) -> tuple[dict[str, bands.GameCtx], dict[Date, list[espn.Game]]]:
    """Pre-tip context per event over the season's slates, and the archived ESPN boards it read.

    An event sits on every slate that captured it, so each one is read as of its own tip day:
    Torvik logs stop the day before it tips, never on a later slate that already holds its result."""
    logs = bands.parse_logs(teamstats.read_logs(torvik.as_of(data_dir(), "game_logs", day).path))
    res = torvik.as_of(data_dir(), "team_results", day).path
    confs = {r.get("team", ""): r.get("conf", "") for r in torvik.read_csv(res)} if res else {}
    slates = sorted({Date.fromisoformat(r.slate_date) for r in season})
    tips: dict[str, Date] = {}
    tip_utc: dict[str, str] = {}
    for r in season:
        t = bands.tip_day(r.tip_utc)
        if t:
            tips.setdefault(r.event_id, t)
            tip_utc.setdefault(r.event_id, r.tip_utc)
    teams: dict[str, tuple[str, str]] = {}
    opener: dict[str, dict[tuple[str, str], float]] = {}
    by_day: dict[Date, dict[str, tuple[str, str]]] = {}
    for d in slates:
        for eid, o in bands.openers(quotes.read_day(root, SPORT, d.isoformat())).items():
            opener.setdefault(eid, o)
        for eid, tm in _manifest_teams(root, d).items():
            if eid not in teams:
                teams[eid] = tm
                by_day.setdefault(tips.get(eid, d), {})[eid] = tm
    boards: dict[Date, list[espn.Game]] = {}
    if by_day:
        d = min(by_day) - timedelta(days=bands.REST_LOOKBACK)
        while d <= max(*by_day, day):
            boards[d] = history.latest_scoreboard(data_dir(), d.isoformat())
            d += timedelta(days=1)
    killshots = espn.read_killshots(data_dir())
    ctx: dict[str, bands.GameCtx] = {}
    for d, group in sorted(by_day.items()):
        res_d = torvik.as_of(data_dir(), "team_results", d).path
        table = torvik.read_csv(res_d) if res_d else []
        public = vsin_splits.public(vsin_splits.read_day(root, d.isoformat()), group, tip_utc)
        _, day_inj = injuries.latest(data_dir(), d)
        _, day_players = player_impact.load_as_of(data_dir(), d)
        ctx.update(
            bands.context(
                group,
                d,
                boards,
                logs,
                confs,
                opener,
                bands.tempo_thirds(table),
                bands.torvik_ranks(table),
                public,
                bands.adj_tempo(table),
                killshots,
                injuries=day_inj,
                players=day_players,
            )
        )
    return ctx, boards


def _season_bands(root: Path, season: list[ledger.Row], day: Date) -> list[BandRead] | None:
    """Graded-only bands over the season's ledger; context from archived ESPN boards, Torvik and first captures."""
    try:
        ctx, _ = _season_ctx(root, season, day)
        return bands.read_bands(season, ctx)
    except Exception:
        log.warning("CBB bands failed; the audit goes out without them", exc_info=True)
        return None


def _season_bands_and_picks(
    root: Path,
    season: list[ledger.Row],
    day: Date,
    screen_graded: Sequence[teamscreen.Graded] | None = None,
) -> tuple[list[BandRead] | None, list[pick_audit.PickAuditRead] | None]:
    """Compute graded-only bands and band/screen/pos-CLV pick & 2-pick parlay reads from one context."""
    try:
        ctx, _ = _season_ctx(root, season, day)
        reads = bands.read_bands(season, ctx)
    except Exception:
        log.warning("CBB bands failed; the audit goes out without them", exc_info=True)
        return None, None
    try:
        picks = pick_audit.evaluate(season, ctx, screen_graded=screen_graded or ())
    except Exception:
        log.warning("CBB pick/parlay audit failed; the audit goes out without it", exc_info=True)
        picks = None
    return reads, picks


def _called_by_day(
    root: Path, season: list[ledger.Row], boards: Mapping[Date, Sequence[espn.Game]]
) -> dict[Date, dict[str, teamgroups.Called]]:
    """Per slate day, every event with a timely close and a matched ESPN final."""
    out: dict[Date, dict[str, teamgroups.Called]] = {}
    for d in sorted(b for b in boards if season and b.isoformat() >= min(r.slate_date for r in season)):
        teams: dict[str, tuple[str, str]] = {}
        for back in range(audit.LOOKBACK_DAYS, -1, -1):
            teams.update(_manifest_teams(root, d - timedelta(days=back)))
        out[d] = teamgroups.called(quotes.read_day(root, SPORT, d.isoformat()), teams, boards[d])
    return out


def _team_groups(
    root: Path, season: list[ledger.Row], day: Date
) -> tuple[list[teamgroups.GroupRead] | None, list[faststart.Read] | None, list[pace.Week] | None]:
    """Closing-line accuracy by tempo and conference pairing, the first-half fast-start study and the
    weekly league pace table, one row per finished game with a timely close."""
    try:
        ctx, boards = _season_ctx(root, season, day)
        by_day = _called_by_day(root, season, boards)
    except Exception:
        log.warning("CBB team groups failed; the audit goes out without them", exc_info=True)
        return None, None, None
    groups: list[teamgroups.GroupRead] | None
    try:
        groups = teamgroups.read(season, ctx, {e: c for cs in by_day.values() for e, c in cs.items()})
    except Exception:
        log.warning("CBB team groups failed; the audit goes out without them", exc_info=True)
        groups = None
    obs = [
        faststart.Obs(c.event_id, d.isoformat(), c.total, c.h1_points, c.points)
        for d, cs in by_day.items()
        for c in cs.values()
        if c.total is not None and c.h1_points is not None
    ]
    half = faststart.read("half", obs)
    return groups, [half] if half else [], _pace_weeks(day, by_day)


def _pace_weeks(day: Date, by_day: Mapping[Date, Mapping[str, teamgroups.Called]]) -> list[pace.Week] | None:
    try:
        logs = bands.parse_logs(teamstats.read_logs(torvik.as_of(data_dir(), "game_logs", day).path))
        seen: dict[str, tuple[Date, float, float]] = {}
        for d, cs in sorted(by_day.items()):
            for e, c in cs.items():
                if c.total is not None and e not in seen:
                    seen[e] = (d, c.total, float(c.points))
        return pace.weekly(logs, seen.values())
    except Exception:
        log.warning("CBB pace table failed; the audit goes out without it", exc_info=True)
        return None


def _slate(root: Path, day: Date) -> tuple[list[ledger.Row], dict[str, tuple[str, str]]]:
    return list(ledger.record(root, SPORT, day.isoformat()).values()), _manifest_teams(root, day)


def _earlier_games(root: Path, day: Date) -> list[podcast.Game[podcast.Rows]]:
    """The games within the podcast horizon before ``day``: the priced ones, plus every
    archived ESPN game, so a pick on a game the card never priced is not carried on
    to the team's next game."""
    out: list[podcast.Game[podcast.Rows]] = []
    for k in range(podcast.HORIZON.days, 0, -1):
        d = day - timedelta(days=k)
        rows, teams = _slate(root, d)
        out += podcast.to_games(rows, teams, d)
        out += podcast.espn_games(history.latest_scoreboard(data_dir(), d.isoformat()), d)
    return out


def _podcast_view(root: Path, day: Date, rows: list[ledger.Row]) -> podcast.PodcastView | None:
    """The slate's podcast bets for the PDF; a failure here never stops the card."""
    try:
        podcast_state.auto_pull(store_dir())
        games = podcast.to_games(rows, _manifest_teams(root, day), day)
        return podcast.view(store_dir(), games, day, earlier=_earlier_games(root, day))
    except Exception as exc:  # noqa: BLE001 - podcasts are display only
        print(f"  podcast bets left off the card ({exc})")
        return None


def cmd_podcast(args: argparse.Namespace) -> int:
    """Read the shows' new CBB episodes and grade their picks on ESPN finals. Prices nothing."""
    root = runtime_root()
    sync = not args.no_sync
    if sync:
        podcast_state.auto_pull(store_dir())
        # The manifests (in quotes) name each event's teams; without them no pick places.
        state.auto_pull(trees=("quotes", "ledger"))
    if not args.no_read:
        now = datetime.now(timezone.utc)
        feed_args = (store_dir(), now - timedelta(days=args.days), now)
        feed_kwargs = dict(
            league=CBB,
            shows=[s for s in SHOWS if CBB in s.leagues],
            transcribe_missing=not args.no_transcribe,
        )
        if args.max_seconds:
            rep = run_within(args.max_seconds, read_feeds, *feed_args, **feed_kwargs)
        else:
            rep = read_feeds(*feed_args, **feed_kwargs)
        if rep is None:
            print(f"  feed read stopped after {args.max_seconds:g}s; grading the picks already read")
        else:
            print(f"  {rep.by_league.get(CBB, 0)} CBB picks read")
    today = datetime.now(timezone.utc).date()
    n = 0
    for k in range(args.days, 0, -1):
        d = today - timedelta(days=k)
        try:
            rows, teams = _slate(root, d)
            finals = history.latest_scoreboard(data_dir(), d.isoformat())
            n += len(podcast.grade_day(store_dir(), d, rows, teams, finals, earlier=_earlier_games(root, d)))
        except Exception as exc:  # noqa: BLE001 - podcasts are display only
            print(f"  {d}: podcast picks not graded ({exc})")
    print(f"  {n} CBB podcast picks graded over the last {args.days} day(s)")
    if sync:
        podcast_state.auto_push(store_dir(), f"cbb podcasts: through {today - timedelta(days=1)}")
    return 0


def _card_pdf(root: Path, day: Date, pass_id: str, rows: list[ledger.Row], out: Path) -> Path | None:
    """Display-only PDF beside the text card; any failure leaves the text card as the card."""
    try:
        logs = torvik.as_of(data_dir(), "game_logs", day).path
        adj = torvik.as_of(data_dir(), "team_results", day).path
        table = torvik.read_csv(adj) if adj else []
        stats = teamstats.season(teamstats.read_logs(logs), day, table)
        payload = injuries.fetch()
        if payload is not None:
            injuries.archive(data_dir(), day, payload, at=quotes.now_utc())
        src, listed = injuries.latest(data_dir(), day)
        _, players = player_impact.load_as_of(data_dir(), day)
        qs = quotes.read_day(root, SPORT, day.isoformat())
        body = pdf.build_html(
            day,
            rows,
            _manifest_teams(root, day),
            stats,
            title=f"pass {pass_id} ·",
            injuries=listed,
            injuries_source=f"(RotoWire {src.stem[-6:-2]} UTC) " if src else "(RotoWire: none fetched) ",
            moves=movement.moves(qs, until=quotes.now_utc()),
            podcast=_podcast_view(root, day, rows),
            tips={q.event_id: q.tip_utc for q in sorted(qs, key=lambda q: q.captured_at)},
            torvik_teams=[r["team"] for r in table if r.get("team")],
            players=players,
        )
        out.write_bytes(pdf.render_pdf(body))
    except Exception:
        log.warning("CBB card PDF failed; sending the text card only", exc_info=True)
        return None
    return out


def cmd_audit(args: argparse.Namespace) -> int:
    """Grade yesterday's bet-of-record rows against close shards + ESPN finals; print the views."""
    day = _parse_date(args.date)
    root = runtime_root()
    state.auto_pull(trees=("quotes", "ledger"))
    boards: dict[Date, list[espn.Game]] = {}
    failed: set[Date] = set()  # a failed fetch is not an empty day: nothing voids on it

    def board(d: Date) -> list[espn.Game]:
        if args.offline:
            failed.add(d)
            return []
        if d not in boards:
            payload = espn.ESPNClient().scoreboard_raw(d)
            if payload is None:
                failed.add(d)
                boards[d] = []
            else:
                espn.archive_raw(data_dir(), d, payload)
                boards[d] = espn.parse_scoreboard(payload)
        return boards[d]

    games = board(day)
    # Re-sweep earlier tip days still ungraded too; a late tip's final can sit on ESPN's next date.
    tip_days = [*audit.pending_days(root, day.isoformat()), day.isoformat()]
    # Games were priced on earlier cards too; their manifests name the teams.
    teams: dict[str, tuple[str, str]] = {}
    first = Date.fromisoformat(tip_days[0]) - timedelta(days=audit.LOOKBACK_DAYS)
    for back in range((day - first).days, -1, -1):
        teams.update(_manifest_teams(root, day - timedelta(days=back)))
    ps = runner.start(SPORT, day.isoformat(), "board", root)
    width, margin = dist.load_width(), mg.load()
    written: list[ledger.Row] = []
    for tip_day in tip_days:
        d = Date.fromisoformat(tip_day)
        pool = [g for k in (-1, 0, 1) for g in board(d + timedelta(days=k))]
        written += audit.grade(
            root,
            tip_day,
            pool,
            teams,
            pass_id=ps.pass_id if d == day else f"{ps.pass_id}_re{d:%Y%m%d}",
            width=width,
            margin=margin,
            void_unmatched=(day - d).days >= audit.VOID_AFTER_DAYS
            and not any(d + timedelta(days=k) in failed for k in (-1, 0, 1)),
        )
    voided = sorted({(capture.slate_date_of(r.tip_utc), r.event_id) for r in written if r.outcome == "void"})
    for tip_day, eid in voided:
        print(f"voided {tip_day} {' vs '.join(teams.get(eid, (eid, '')))}: postponed, canceled or no ESPN final")
    if written:
        state.auto_push(f"cbb grade {day}", trees=("ledger",))
    alt_path = data_dir() / "audit" / "alt_ledger.csv"
    if games:
        try:
            n_alt = altlines.save_day(alt_path, day.isoformat(), altlines.grade(root, day.isoformat(), games, teams))
            print(f"graded {n_alt} alternate line(s) (tracked only) -> {alt_path}")
        except Exception:
            log.warning("CBB alternate-line grading failed", exc_info=True)
    rows = list(ledger.record(root, SPORT, day.isoformat()).values())
    rungs = [
        "v0_shape",
        "foul_redistribution",
        "half_correlation",
        "blend_shift",
        "availability_residual",
    ]
    shards = quotes.read_day(root, SPORT, day.isoformat())
    rep = audit.report(rows, rungs, shards)
    # The stake bar is season-to-date: eight live buys a day never reach 100 in one slate.
    by_day = {
        d: list(ledger.record(root, SPORT, d).values())
        for d in sorted(p.name for p in (root / "ledger" / SPORT).glob("*") if p.is_dir())
        if d <= day.isoformat()
    }
    season = [r for rs in by_day.values() for r in rs]
    if not args.offline:
        try:
            espn_root = data_dir() / "espn"
            season_year = torvik.season_of(day)
            archived = {
                Date.fromisoformat(p.name): history.latest_scoreboard(data_dir(), p.name)
                for p in sorted(espn_root.glob("????-??-??"))
                if p.is_dir()
                and p.name <= day.isoformat()
                and torvik.season_of(Date.fromisoformat(p.name)) == season_year
            }
            archived.update(boards)
            espn.sync_killshots(data_dir(), archived)
        except Exception:
            log.warning("CBB kill-shot sync failed; audit continues with cached killshots", exc_info=True)
    screen_graded = _screen_graded(root, day)
    screens = teamscreen.season_reads(screen_graded) if screen_graded is not None else None
    reads, pick_reads = _season_bands_and_picks(root, season, day, screen_graded)
    groups, fast, pace_weeks = _team_groups(root, season, day)
    rep["v_promotion"] = views.v_promotion(season)
    rep["v_bands"] = bands.render(reads).splitlines() if reads is not None else ["bands unavailable (see log)"]
    if args.time_travel:
        stamps = [("quote", q.captured_at) for q in shards] + [("row", r.tip_utc) for r in rows]
        rep["time_travel_violations"] = study.time_travel(day.isoformat(), stamps)
    checks = checklist.render(checklist.run(load_config(), root, day.isoformat()))
    torn: list[str] = []
    report = audit_report.build(
        by_day,
        day,
        bands=reads,
        screens=screens,
        picks=pick_reads,
        groups=groups,
        fast=fast,
        pace_weeks=pace_weeks,
        checklist_lines=checks.splitlines(),
        alts=altlines.alts(alt_path, day.isoformat()),
        listed=audit.listed_games(root, day.isoformat(), torn),
        torn=torn,
    )
    text = audit_report.render_text(report)
    out_dir = data_dir() / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{day.isoformat()}.json").write_text(audit.render(rep))
    page = audit_report.render_html(report)
    html_out = out_dir / f"cbb_audit_{day.isoformat()}.html"
    html_out.write_text(page, encoding="utf-8")
    paths = {"audit_html": html_out}
    try:
        pdf_out = out_dir / f"CBB_Audit_{day.isoformat()}.pdf"
        pdf_out.write_bytes(pdf.render_pdf(page))
        paths = {"audit_pdf": pdf_out}
    except Exception:
        log.warning("CBB audit PDF failed; attaching the HTML report instead", exc_info=True)
    print(text)
    print(f"graded {len(written)} row(s); report in {out_dir}")
    if args.email:
        print(
            f"emailed {email.send(load_config(), subject=report.subject, text=text, paths=paths, to=args.to)}"
        )
    return 0


def _screen_games(
    root: Path, rows: Sequence[ledger.Row], teams: Mapping[str, tuple[str, str]], names: Sequence[str]
) -> list[teamscreen.GameResult]:
    """Every graded game matched to its ESPN final, with Torvik names and its main rows."""
    by_event: dict[str, dict[tuple[str, str], ledger.Row]] = {}
    for r in bands.main_rows(rows):
        by_event.setdefault(r.event_id, {})[(r.market, r.side)] = r
    boards: dict[Date, list[espn.Game]] = {}
    tv: dict[str, str | None] = {}

    def name(n: str) -> str | None:
        if n not in tv:
            tv[n] = teamstats.match_team(n, names)
        return tv[n]

    out: list[teamscreen.GameResult] = []
    for eid, rs in by_event.items():
        if eid not in teams:
            continue
        tip_utc = next(iter(rs.values())).tip_utc
        tip, when = bands.tip_day(tip_utc), teamscreen.evening(tip_utc)
        if tip is None or when is None:
            continue
        if tip not in boards:
            boards[tip] = history.latest_scoreboard(data_dir(), tip.isoformat())
        home, away = teams[eid]
        hit = history.match_oriented(home, away, boards[tip])
        fin = hit[0].final if hit else None
        h, a = name(home), name(away)
        if hit is None or fin is None or h is None or a is None:
            continue
        away_pts, home_pts = fin
        if hit[1]:
            away_pts, home_pts = home_pts, away_pts
        out.append(teamscreen.GameResult(eid, when[0], when[1], h, a, home_pts, away_pts, rs))
    return out


def _band_watches(
    root: Path, season: list[ledger.Row], today: list[ledger.Row], teams: Mapping[str, tuple[str, str]], day: Date
) -> list[bandwatch.Watch] | None:
    """Tonight's card sides in each band, with the band's season read; None if the bands can't be read."""
    try:
        ctx, _ = _season_ctx(root, season + today, day)
        return bandwatch.tonight(day.isoformat(), today, teams, ctx, bands.read_bands(season, ctx))
    except Exception:
        log.warning("CBB band watch failed; the team screens go out without it", exc_info=True)
        return None


def _screen_season(
    root: Path, day: Date, *, through: bool
) -> tuple[list[ledger.Row], dict[str, tuple[str, str]], Callable[[str], dict[str, int]]]:
    """The season's ledger rows before ``day`` (through it with ``through``), every card's teams, and
    Torvik ranks as of any day."""
    season = torvik.season_of(day)
    days = sorted(
        p.name
        for p in (root / "ledger" / SPORT).glob("*")
        if p.is_dir()
        and (p.name <= day.isoformat() if through else p.name < day.isoformat())
        and torvik.season_of(Date.fromisoformat(p.name)) == season
    )
    rows = [r for d in days for r in ledger.record(root, SPORT, d).values()]
    teams: dict[str, tuple[str, str]] = {}
    for d in sorted({*days, day.isoformat()}):
        for eid, tm in _manifest_teams(root, Date.fromisoformat(d)).items():
            teams.setdefault(eid, tm)
    ranks: dict[str, dict[str, int]] = {}

    def rank_on(d: str) -> dict[str, int]:
        if d not in ranks:
            path = torvik.as_of(data_dir(), "team_results", Date.fromisoformat(d)).path
            table = torvik.read_csv(path) if path else []
            ranks[d] = {t["team"]: int(t["rank"]) for t in table if t.get("team") and str(t.get("rank", "")).isdigit()}
        return ranks[d]

    return rows, teams, rank_on


def _screen_graded(root: Path, day: Date) -> list[teamscreen.Graded] | None:
    """Forward graded team-screen picks through ``day``."""
    try:
        rows, teams, rank_on = _screen_season(root, day, through=True)
        names = sorted(rank_on(day.isoformat()))
        if not names:
            return None
        games = [g for g in _screen_games(root, rows, teams, names) if g.day <= day.isoformat()]
        return teamscreen.forward(games, rank_on)
    except Exception:
        log.warning("CBB team-screen record failed; the audit goes out without it", exc_info=True)
        return None


def _screen_reads(root: Path, day: Date) -> list[BandRead] | None:
    """Each team screen's forward record through ``day`` against the no-vig baseline, then all pooled."""
    graded = _screen_graded(root, day)
    return teamscreen.season_reads(graded) if graded is not None else None


def cmd_picks(args: argparse.Namespace) -> int:
    """Research 2-pick parlays from positive-ROI bands (CLV-aware, loss-minimising).

    Graded only — prices nothing. Emails once per day after the card; on slates with more
    than 50 games emits separate day and night parlays.
    """
    day = _parse_date(args.date)
    root = runtime_root()
    if not args.no_sync:
        state.auto_pull(trees=("quotes", "ledger"))
    out_dir = data_dir() / "picks"
    out_dir.mkdir(parents=True, exist_ok=True)
    sent = out_dir / f"{day.isoformat()}.sent"
    if args.email and sent.exists() and not args.force:
        print(f"{day}: research parlays already emailed")
        return 0
    today = list(ledger.record(root, SPORT, day.isoformat()).values())
    if not today and not args.force:
        print(f"{day}: no card yet; research parlays wait for it")
        return 0
    rows, teams, _rank_on = _screen_season(root, day, through=False)
    watches = _band_watches(root, rows, today, teams, day)
    if watches is None:
        print(f"{day}: band watch unavailable; research parlays skipped")
        return 1
    day_q = quotes.read_day(root, SPORT, day.isoformat())
    openers = bands.openers(day_q)
    # Earlier slate days may hold the first capture for games that reappear.
    for back in range(1, 4):
        d = day - timedelta(days=back)
        for eid, o in bands.openers(quotes.read_day(root, SPORT, d.isoformat())).items():
            openers.setdefault(eid, o)
    _, listed_inj = injuries.latest(data_dir(), day)
    _, prior_inj = injuries.latest(data_dir(), day - timedelta(days=1))
    _, players = player_impact.load_as_of(data_dir(), day)
    rep = dailypicks.build(
        day.isoformat(),
        watches,
        openers=openers,
        day_quotes=day_q,
        injuries=listed_inj,
        prior_injuries=prior_inj,
        players=players,
    )
    path = dailypicks.save(rep, data_dir())
    text = dailypicks.render_text(rep)
    (out_dir / f"{day.isoformat()}.txt").write_text(text)
    print(text)
    print(f"wrote {path}")
    paths: dict[str, Path] = {}
    screens_pdf = data_dir() / "screens" / f"CBB_Team_Screens_{day.isoformat()}.pdf"
    if screens_pdf.exists():
        paths["screens_pdf"] = screens_pdf
    singles_dir = data_dir() / "singles"
    singles_dir.mkdir(parents=True, exist_ok=True)
    singles_pdf = singles_dir / f"CBB_Singles_{day.isoformat()}.pdf"
    if not singles_pdf.exists() or args.force:
        try:
            singles_rep = dailypicks.build_singles(
                day.isoformat(),
                watches,
                openers=openers,
                day_quotes=day_q,
                injuries=listed_inj,
                prior_injuries=prior_inj,
                players=players,
            )
            dailypicks.save_singles(singles_rep, data_dir())
            (singles_dir / f"{day.isoformat()}.txt").write_text(
                dailypicks.render_singles_text(singles_rep)
            )
            singles_pdf.write_bytes(pdf.render_pdf(dailypicks.render_singles_html(singles_rep)))
        except Exception:
            log.warning("CBB singles PDF failed; sending research parlays without it", exc_info=True)
    if singles_pdf.exists():
        paths["singles_pdf"] = singles_pdf
    if args.email and not dry_run():
        print(f"emailed {email.send(load_config(), subject=rep.subject, text=text, paths=paths, to=args.to)}")
        sent.write_text(datetime.now(timezone.utc).isoformat())
    return 0


def cmd_singles(args: argparse.Namespace) -> int:
    """Research single picks from positive-ROI called bands with positive pre-tip CLV.

    Graded only — prices nothing. Emails once per day after the card with a tipoff-ordered PDF.
    """
    day = _parse_date(args.date)
    root = runtime_root()
    if not args.no_sync:
        state.auto_pull(trees=("quotes", "ledger"))
    out_dir = data_dir() / "singles"
    out_dir.mkdir(parents=True, exist_ok=True)
    sent = out_dir / f"{day.isoformat()}.sent"
    if args.email and sent.exists() and not args.force:
        print(f"{day}: research singles already emailed")
        return 0
    today = list(ledger.record(root, SPORT, day.isoformat()).values())
    if not today and not args.force:
        print(f"{day}: no card yet; research singles wait for it")
        return 0
    rows, teams, _rank_on = _screen_season(root, day, through=False)
    watches = _band_watches(root, rows, today, teams, day)
    if watches is None:
        print(f"{day}: band watch unavailable; research singles skipped")
        return 1
    day_q = quotes.read_day(root, SPORT, day.isoformat())
    openers = bands.openers(day_q)
    for back in range(1, 4):
        d = day - timedelta(days=back)
        for eid, o in bands.openers(quotes.read_day(root, SPORT, d.isoformat())).items():
            openers.setdefault(eid, o)
    _, listed_inj = injuries.latest(data_dir(), day)
    _, prior_inj = injuries.latest(data_dir(), day - timedelta(days=1))
    _, players = player_impact.load_as_of(data_dir(), day)
    rep = dailypicks.build_singles(
        day.isoformat(),
        watches,
        openers=openers,
        day_quotes=day_q,
        injuries=listed_inj,
        prior_injuries=prior_inj,
        players=players,
    )
    path = dailypicks.save_singles(rep, data_dir())
    text = dailypicks.render_singles_text(rep)
    (out_dir / f"{day.isoformat()}.txt").write_text(text)
    page = dailypicks.render_singles_html(rep)
    paths: dict[str, Path] = {}
    try:
        pdf_out = out_dir / f"CBB_Singles_{day.isoformat()}.pdf"
        pdf_out.write_bytes(pdf.render_pdf(page))
        paths["pdf"] = pdf_out
    except Exception:
        log.warning("CBB singles PDF failed; sending the text only", exc_info=True)
    print(text)
    print(f"wrote {path}")
    if args.email and not dry_run():
        print(f"emailed {email.send(load_config(), subject=rep.subject, text=text, paths=paths, to=args.to)}")
        sent.write_text(datetime.now(timezone.utc).isoformat())
    return 0


def cmd_picks_audit(args: argparse.Namespace) -> int:
    """Grade yesterday's research parlays and the season-to-date book; email the audit."""
    day = _parse_date(args.date)
    root = runtime_root()
    if not args.no_sync:
        state.auto_pull(trees=("quotes", "ledger"))
    report = dailypicks_audit.build(data_dir(), root, day.isoformat())
    text = dailypicks_audit.render_text(report)
    out_dir = data_dir() / "picks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"audit_{day.isoformat()}.txt").write_text(text)
    print(text)
    if args.email and not dry_run():
        print(
            f"emailed {email.send(load_config(), subject=report.subject, text=text, paths={}, to=args.to)}"
        )
    return 0
def cmd_screens(args: argparse.Namespace) -> int:
    """The team screens (spread / moneyline / total, best and worst, SOS-adjusted): the day's
    monitored games and each screen's record since it started. Graded only; prices nothing."""
    day = _parse_date(args.date)
    root = runtime_root()
    if not args.no_sync:
        state.auto_pull(trees=("quotes", "ledger"))
    out_dir = data_dir() / "screens"
    out_dir.mkdir(parents=True, exist_ok=True)
    sent = out_dir / f"{day.isoformat()}.sent"
    if args.email and sent.exists() and not args.force:
        print(f"{day}: team screens already emailed")
        return 0
    today = list(ledger.record(root, SPORT, day.isoformat()).values())
    if not today and not args.force:
        print(f"{day}: no card yet; team screens wait for it")
        return 0
    rows, teams, rank_on = _screen_season(root, day, through=False)
    rank = rank_on(day.isoformat())
    names = sorted(rank)
    if not names:
        print(f"{day}: no Torvik team results archived; team screens skipped")
        return 1
    games = _screen_games(root, rows, teams, names)
    reads = {m: teamscreen.read(games, m, rank, day.isoformat()) for m in teamscreen.MARKETS}
    flags = {s: teamscreen.flagged(reads[s.market], s, args.z) for s in teamscreen.SCREENS}
    tv_teams: dict[str, tuple[str, str]] = {}
    for eid, (h, a) in teams.items():
        th, ta = teamstats.match_team(h, names), teamstats.match_team(a, names)
        if th and ta:
            tv_teams[eid] = (th, ta)
    rep = teamscreen.Report(
        day.isoformat(),
        args.z,
        reads,
        flags,
        teamscreen.picks(day.isoformat(), today, tv_teams, flags),
        teamscreen.forward(games, rank_on, z_bar=args.z),
        playing=teamscreen.playing(day.isoformat(), today, tv_teams),
    )
    watches = _band_watches(root, rows, today, teams, day)
    combo_path = torvik.as_of(data_dir(), "game_logs", day).path
    combo_logs = bands.parse_logs(teamstats.read_logs(combo_path)) if combo_path else []
    combo_ranking = bands.def_combo(combo_logs, day) if combo_logs else []
    proc_reads: list[tuple[teamscreen.ProcessBand, bands.BandRead, bands.BandRead]] = []
    proc_picks: dict[str, list[teamscreen.ProcessPick]] = {}
    if combo_logs:
        proc_cache: dict[str, dict[str, float]] = {}

        def process_on(d_str: str) -> dict[str, float]:
            if d_str not in proc_cache:
                proc_cache[d_str] = {
                    dc.team: dc.score_sd for dc in bands.def_combo(combo_logs, Date.fromisoformat(d_str))
                }
            return proc_cache[d_str]

        proc_reads = teamscreen.process_band_reads(games, rank_on, process_on, z_bar=args.z)
        proc_picks = teamscreen.process_band_picks(
            day.isoformat(),
            today,
            tv_teams,
            flags.get(teamscreen.SCREENS[0], {}),
            {dc.team: dc.score_sd for dc in combo_ranking},
        )
    text = teamscreen.render_text(rep)
    if proc_reads:
        text += "\n\n" + teamscreen.render_process_bands_text(proc_reads, proc_picks)
    if watches is not None:
        text += "\n\n" + bandwatch.render_text(watches)
    if combo_ranking:
        text += "\n\n" + bandwatch.render_def_combo_text(combo_ranking, rep.playing)
    (out_dir / f"{day.isoformat()}.txt").write_text(text)
    extra_html = (
        (teamscreen.render_process_bands_html(proc_reads, proc_picks) if proc_reads else "")
        + (bandwatch.render_html(watches) if watches is not None else "")
        + bandwatch.render_def_combo_html(combo_ranking, rep.playing)
    )
    page = teamscreen.render_html(rep, extra_html)
    paths: dict[str, Path] = {}
    try:
        pdf_out = out_dir / f"CBB_Team_Screens_{day.isoformat()}.pdf"
        pdf_out.write_bytes(pdf.render_pdf(page))
        paths["pdf"] = pdf_out
    except Exception:
        log.warning("CBB team-screen PDF failed; sending the text only", exc_info=True)
    print(text)
    if args.email and not dry_run():
        print(f"emailed {email.send(load_config(), subject=rep.subject, text=text, paths=paths, to=args.to)}")
        sent.write_text(datetime.now(timezone.utc).isoformat())
    return 0


def _card_quotes(root: Path, day: Date, today: Sequence[ledger.Row]) -> list[quotes.Quote]:
    """Quotes from the shards referenced by today's card rows (falls back to the full day)."""
    import pyarrow.parquet as pq

    qdir = quotes.day_dir(root, SPORT, day.isoformat())
    shards = sorted({r.quote_shard for r in today if r.quote_shard})
    files = [qdir / f"{s}.parquet" for s in shards if (qdir / f"{s}.parquet").exists()]
    if not files:
        return quotes.read_day(root, SPORT, day.isoformat())
    return [quotes.Quote(**rec) for f in files for rec in pq.read_table(f).to_pylist()]


def cmd_parlays(args: argparse.Namespace) -> int:
    """Daily positive-ROI band picks with pre-tip +CLV and 2-pick parlays (graded only; prices nothing)."""
    day = _parse_date(args.date)
    root = runtime_root()
    if not args.no_sync:
        state.auto_pull(trees=("quotes", "ledger"))
    out_dir = data_dir() / "parlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    sent = out_dir / f"{day.isoformat()}.sent"
    if args.email and sent.exists() and not args.force:
        print(f"{day}: parlay picks already emailed")
        return 0
    today = list(ledger.record(root, SPORT, day.isoformat()).values())
    if not today and not args.force:
        print(f"{day}: no card yet; parlay picks wait for it")
        return 0
    season, teams, _ = _screen_season(root, day, through=False)
    watches = _band_watches(root, season, today, teams, day)
    if watches is None:
        print(f"{day}: band watch unavailable; parlay picks skipped")
        return 1
    total_games = len({r.event_id for r in today if r.event_id})
    day_quotes = _card_quotes(root, day, today)
    rep = parlay_picks.build_report(
        day.isoformat(),
        total_games,
        watches,
        day_quotes,
        min_ats_edge=args.min_ats_edge,
        min_total_edge=args.min_total_edge,
    )
    text = parlay_picks.render_text(rep)
    (out_dir / f"{day.isoformat()}.txt").write_text(text)
    parlay_picks.save_snapshot(rep, out_dir / f"{day.isoformat()}.json")
    page = parlay_picks.render_html(rep)
    paths: dict[str, Path] = {}
    try:
        pdf_out = out_dir / f"CBB_Parlays_{day.isoformat()}.pdf"
        pdf_out.write_bytes(pdf.render_pdf(page))
        paths["pdf"] = pdf_out
    except Exception:
        log.warning("CBB parlay PDF failed; sending the text only", exc_info=True)
    print(text)
    if args.email and not dry_run():
        print(f"emailed {email.send(load_config(), subject=rep.subject, text=text, paths=paths, to=args.to)}")
        sent.write_text(datetime.now(timezone.utc).isoformat())
    return 0


def cmd_parlays_audit(args: argparse.Namespace) -> int:
    """Grade saved daily +CLV band picks and 2-pick parlays against ESPN finals and closing sharp lines."""
    day = _parse_date(args.date) if args.date else _parse_date(None) - timedelta(days=1)
    root, ddir = runtime_root(), data_dir()
    if not args.no_sync:
        state.auto_pull(trees=("quotes", "ledger"))
    out_dir = ddir / "parlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    sent = out_dir / f"audit_{day.isoformat()}.sent"
    if args.email and sent.exists() and not args.force:
        print(f"{day}: parlay audit already emailed")
        return 0

    snap_paths = sorted(
        p for p in out_dir.glob("????-??-??.json") if p.stem <= day.isoformat()
    )
    if not snap_paths and not args.force:
        print(f"{day}: no saved parlay snapshots yet; parlay audit skipped")
        return 0

    boards: dict[str, list[espn.Game]] = {}
    closes: dict[str, dict[tuple[str, str, str], parlay_picks.SharpSnapshot]] = {}
    esp = None if args.offline else espn.ESPNClient()

    def _final(snap_day: str, home: str, away: str) -> tuple[int, int] | None:
        if snap_day not in boards:
            games = history.latest_scoreboard(ddir, snap_day)
            if not games and esp is not None:
                try:
                    games = esp.scoreboard(Date.fromisoformat(snap_day), archive=ddir)
                except Exception:
                    log.warning("ESPN scoreboard failed for %s", snap_day, exc_info=True)
                    games = []
            boards[snap_day] = list(games)
        return history.match_final(home, away, boards[snap_day])

    def _close(snap_day: str, event_id: str, market: str, side: str) -> float | None:
        if snap_day not in closes:
            day_q = quotes.read_day(root, SPORT, snap_day)
            closes[snap_day], _ = parlay_picks.latest_sharp_snapshots(day_q)
        snap = closes[snap_day].get((event_id, market, side))
        return snap.sharp_line if snap is not None else None

    rep = parlay_picks.grade_snapshots(day.isoformat(), snap_paths, _final, _close)
    text = parlay_picks.render_audit_text(rep)
    (out_dir / f"audit_{day.isoformat()}.txt").write_text(text)
    page = parlay_picks.render_audit_html(rep)
    paths: dict[str, Path] = {}
    try:
        pdf_out = out_dir / f"CBB_Parlay_Audit_{day.isoformat()}.pdf"
        pdf_out.write_bytes(pdf.render_pdf(page))
        paths["pdf"] = pdf_out
    except Exception:
        log.warning("CBB parlay audit PDF failed; sending the text only", exc_info=True)
    print(text)
    if args.email and not dry_run():
        print(f"emailed {email.send(load_config(), subject=rep.subject, text=text, paths=paths, to=args.to)}")
        sent.write_text(datetime.now(timezone.utc).isoformat())
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    cfg = load_config()
    out = cadence.daily_budget(
        args.games,
        cfg.cadence,
        event_cost=len(EVENT_MARKETS) if cfg.event_markets_on else 0,
        regions=len(cfg.regions.split(",")),
        novig_cost=cadence.novig_cost(),
    )
    if cfg.alt_lines_on:
        out["alt_lines"] = altlines.daily_cost(args.games, cfg.max_events, len(cfg.regions.split(",")))
        out["total"] += out["alt_lines"]
    print(json.dumps({"games": args.games, "regions": cfg.regions, **out}, indent=2))
    return 0


def cmd_gaps(args: argparse.Namespace) -> int:
    day = _parse_date(args.date)
    man = quotes.read_manifest(runtime_root(), SPORT, day.isoformat())
    tips: dict[str, str] = {}
    for m in man:
        extra = m.get("extra")
        if isinstance(extra, dict) and "tips" in extra and isinstance(extra["tips"], dict):
            tips.update({str(k): str(v) for k, v in extra["tips"].items()})
    print(json.dumps(quotes.expected_passes(tips, man), indent=2))
    print(f"bad shards: {quotes.verify(runtime_root(), SPORT, day.isoformat())}")
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    """Tape-only studies: `funnel` (gate survival by market x bucket) and `featured` (cut 10)."""
    day = _parse_date(args.date)
    root = runtime_root()
    rows = list(ledger.record(root, SPORT, day.isoformat()).values())
    if args.which == "funnel":
        print(json.dumps(study.funnel(rows), indent=2))
    else:
        print(
            json.dumps(
                study.featured_value(rows, quotes.read_day(root, SPORT, day.isoformat())), indent=2
            )
        )
    return 0


def cmd_checklist(args: argparse.Namespace) -> int:
    day = _parse_date(args.date)
    items = checklist.run(
        load_config(), runtime_root(), day.isoformat(), daily_credits=args.daily_credits
    )
    print(checklist.render(items))
    return 0 if all(i.ok for i in items) else 1


def cmd_history(args: argparse.Namespace) -> int:
    """§4.e buy: plan (free, ESPN) → print cost → pull only with --yes; `export` is offline."""
    root, ddir = runtime_root(), data_dir()
    start, end = Date.fromisoformat(args.start), Date.fromisoformat(args.end)
    days = history.days_between(start, end)
    if args.action == "pilot":
        return cmd_pilot(args, root, days)
    if args.action == "export":
        rows: list[dict[str, object]] = []
        for d in days:
            rows += history.export_day(root, ddir, d)
        n = history.write_csv(rows, Path(args.out))
        graded = sum(1 for r in rows if r["final_total"] != "")
        print(f"{n} games with a close, {graded} with an ESPN final -> {args.out}")
        return 0
    esp = espn.ESPNClient()
    tips_by_day: dict[str, list[str]] = {}
    for d in days:
        games = history.latest_scoreboard(ddir, d)
        if not games:
            games = esp.scoreboard(Date.fromisoformat(d), archive=ddir)
        tips = history.tips_from_games(games, d)
        if tips:
            tips_by_day[d] = tips
    cfg = load_config()
    dense = tuple(args.dense or ())
    pl = history.plan(tips_by_day, dense_days=dense, regions=len(cfg.regions.split(",")))
    print(json.dumps({k: v for k, v in pl.items() if k != "days"}, indent=2))
    print(f"days with games: {len(tips_by_day)}; dense slates: {list(dense)}")
    if args.action == "plan" or not args.yes:
        if args.action == "pull":
            print("nothing bought: re-run with --yes to spend the credits above", file=sys.stderr)
        return 0
    client = _client(cache_ttl=0)
    if client is None:
        return 1
    totals = {"snapshots": 0, "skipped": 0, "rows": 0, "events": 0}
    for d, tips in sorted(tips_by_day.items()):
        c = history.pull_day(client, root, d, tips, dense=d in dense)
        for k in totals:
            totals[k] += c[k]
        print(f"{d}: {c} remaining={client.credits_remaining}")
    print(json.dumps({**totals, "spent": client.spent}, indent=2))
    return 0


def cmd_pilot(args: argparse.Namespace, root: Path, days: list[str]) -> int:
    """§4.e pilot over the dense slates already on disk; --write fills the TODO-PILOT slots."""
    rows: list[dict[str, object]] = []
    deltas: list[float] = []
    width = dist.load_width()
    if width is None:
        print("width.json not fitted; run scripts.cbb.fit_width first")
        return 2
    sd = width.sd_by_bucket["all"]
    for d in days:
        shards = quotes.read_day(root, SPORT, d)
        if not any(
            q.pass_kind == "featured" and q.pass_id.startswith(history.HIST_PREFIX) for q in shards
        ):
            continue
        rows += pilot.clv_rows(shards, sd)
        deltas += pilot.featured_deltas(shards, sd)
    scores: list[float] = []
    if args.closes:
        with open(args.closes, newline="") as fh:
            scores = pilot.log_scores(csv.DictReader(fh), sd, start=args.start)
    rep = pilot.summarize(
        rows, deltas, scores, cluster_inflation=card.prereg_scalar("cluster_inflation", 1.4)
    )
    print(json.dumps(rep, indent=2))
    if args.write:
        prereg = rep["prereg"]
        assert isinstance(prereg, dict)
        done = pilot.write_prereg(
            card.PREREG,
            prereg,
            note=f"{Date.today().isoformat()}, {len(rows)} quotes on {len(rep['days'])} dense slates",
        )  # type: ignore[arg-type]
        print(f"wrote {done} to {card.PREREG}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cbb-engine", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser(
        "capture", help="one cadence tick: board / featured / close passes that are due"
    )
    cap.add_argument("--date")
    cap.add_argument("--force", action="store_true", help="ignore the clocks (dry runs)")
    cap.set_defaults(func=cmd_capture)
    wa = sub.add_parser("watch", help="ESPN + RotoWire look; no credits")
    wa.add_argument("--date")
    wa.add_argument("--no-rotowire", action="store_true")
    wa.set_defaults(func=cmd_watch)
    re_ = sub.add_parser("results", help="ESPN finals with half scores")
    re_.add_argument("--date")
    re_.set_defaults(func=cmd_results)
    tv = sub.add_parser("torvik", help="archive today's Torvik files")
    tv.add_argument("--date")
    tv.add_argument("files", nargs="*", default=list(torvik.FILES))
    tv.set_defaults(func=cmd_torvik)
    pr = sub.add_parser(
        "price", help="price the slate from the latest shard and write the card pass"
    )
    pr.add_argument("--date")
    pr.add_argument(
        "--dry-run", action="store_true", help="print the card, write no ledger rows, send nothing"
    )
    pr.add_argument("--email", action="store_true")
    pr.add_argument("--to")
    pr.set_defaults(func=cmd_price)
    po = sub.add_parser("podcast", help="read the shows' CBB picks and grade them (prices nothing)")
    po.add_argument("--days", type=int, default=3)
    po.add_argument("--no-read", action="store_true", help="only grade what was already read")
    po.add_argument("--no-transcribe", action="store_true")
    po.add_argument("--no-sync", action="store_true")
    po.add_argument(
        "--max-seconds", type=float, help="stop the feed read (downloads, Whisper) after this long"
    )
    po.set_defaults(func=cmd_podcast)
    nv = sub.add_parser("novig", help="the ledger valued at the close at the book vs at Novig")
    nv.set_defaults(func=cmd_novig)
    au = sub.add_parser(
        "audit", help="grade bet-of-record rows (close shards + ESPN finals), print the views"
    )
    au.add_argument("--date")
    au.add_argument("--offline", action="store_true", help="no ESPN call; CLV only")
    au.add_argument(
        "--time-travel",
        action="store_true",
        help="§4.y: flag any input stamped after the slate day",
    )
    au.add_argument("--email", action="store_true")
    au.add_argument("--to")
    au.set_defaults(func=cmd_audit)
    ts = sub.add_parser(
        "screens", help="team screens (ATS / ML / total, best and worst, SOS-adjusted): today's monitored games"
    )
    ts.add_argument("--date")
    ts.add_argument("--z", type=float, default=teamscreen.Z_BAR, help="standard errors a team needs to be flagged")
    ts.add_argument("--email", action="store_true", help="email once per day, after the day's card")
    ts.add_argument("--to")
    ts.add_argument("--force", action="store_true", help="run without a card and email again")
    ts.add_argument("--no-sync", action="store_true")
    ts.set_defaults(func=cmd_screens)
    # Scheduled daily research path (this PR): open→card CLV + positive-ROI bands.
    pk = sub.add_parser(
        "picks",
        help="research 2-pick parlays from positive-ROI bands (CLV-aware); emails once after the card",
    )
    pk.add_argument("--date")
    pk.add_argument("--email", action="store_true", help="email once per day, after the day's card")
    pk.add_argument("--to")
    pk.add_argument("--force", action="store_true", help="run without a card and email again")
    pk.add_argument("--no-sync", action="store_true")
    pk.set_defaults(func=cmd_picks)
    sg = sub.add_parser(
        "singles",
        help="research single picks from positive-ROI bands with positive pre-tip CLV; emails once after the card",
    )
    sg.add_argument("--date")
    sg.add_argument("--email", action="store_true", help="email once per day, after the day's card")
    sg.add_argument("--to")
    sg.add_argument("--force", action="store_true", help="run without a card and email again")
    sg.add_argument("--no-sync", action="store_true")
    sg.set_defaults(func=cmd_singles)
    pa = sub.add_parser(
        "picks-audit",
        help="grade research parlays (day + season) after the ledger audit; email the book",
    )
    pa.add_argument("--date")
    pa.add_argument("--email", action="store_true")
    pa.add_argument("--to")
    pa.add_argument("--no-sync", action="store_true")
    pa.set_defaults(func=cmd_picks_audit)
    # Alternate sharp-consensus path from #719 (manual; not on the card/audit schedule).
    py = sub.add_parser(
        "parlays",
        help="positive-ROI band picks with pre-tip +CLV vs sharp consensus (graded only; manual)",
    )
    py.add_argument("--date")
    py.add_argument(
        "--min-ats-edge",
        type=float,
        default=parlay_picks.MIN_ATS_LINE_EDGE,
        help="minimum pre-tip ATS line edge in points vs sharp consensus (default 1.0)",
    )
    py.add_argument(
        "--min-total-edge",
        type=float,
        default=parlay_picks.MIN_TOTAL_LINE_EDGE,
        help="minimum pre-tip total line edge in points vs sharp consensus (default 0.5)",
    )
    py.add_argument("--email", action="store_true", help="email once per day, after the day's card")
    py.add_argument("--to")
    py.add_argument("--force", action="store_true", help="run without a card and email again")
    py.add_argument("--no-sync", action="store_true")
    py.set_defaults(func=cmd_parlays)
    pau = sub.add_parser(
        "parlays-audit",
        help="daily & season-to-date audit of sharp-consensus +CLV band picks (graded only; manual)",
    )
    pau.add_argument("--date", help="slate date to audit (default: yesterday ET)")
    pau.add_argument("--offline", action="store_true", help="use archived ESPN scoreboards only")
    pau.add_argument("--email", action="store_true", help="email once per day")
    pau.add_argument("--to")
    pau.add_argument("--force", action="store_true", help="run even with no snapshots and email again")
    pau.add_argument("--no-sync", action="store_true")
    pau.set_defaults(func=cmd_parlays_audit)
    st = sub.add_parser("study", help="gate funnel / featured-pass value (cut 10) from the tape")
    st.add_argument("which", choices=["funnel", "featured"])
    st.add_argument("--date")
    st.set_defaults(func=cmd_study)
    ck = sub.add_parser("checklist", help="Phase 0b go/no-go items, pass/fail; exit 1 on any fail")
    ck.add_argument("--date")
    ck.add_argument("--daily-credits", type=int, help="credit limit the budget must fit under")
    ck.set_defaults(func=cmd_checklist)
    bu = sub.add_parser("budget", help="credits one slate day costs under the cadence table")
    bu.add_argument("--games", type=int, default=60)
    bu.set_defaults(func=cmd_budget)
    hi = sub.add_parser(
        "history",
        help="§4.e: buy 2024-25 closes from the historical endpoint; export fit_width CSV",
    )
    hi.add_argument("action", choices=["plan", "pull", "export", "pilot"])
    hi.add_argument("--start", default="2024-11-04")
    hi.add_argument("--end", default="2025-04-07")
    hi.add_argument(
        "--dense", nargs="*", help="slate dates that also get the 10-min featured grid from T-3h"
    )
    hi.add_argument("--yes", action="store_true", help="actually spend credits (pull)")
    hi.add_argument("--out", default="closes_2024_25.csv")
    hi.add_argument("--closes", help="pilot: fit_width CSV for the week-5 log-score sample")
    hi.add_argument(
        "--write", action="store_true", help="pilot: fill TODO-PILOT slots in preregistered.yaml"
    )
    hi.set_defaults(func=cmd_history)
    ga = sub.add_parser("gaps", help="capture gaps per pass_kind + shard integrity")
    ga.add_argument("--date")
    ga.set_defaults(func=cmd_gaps)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
