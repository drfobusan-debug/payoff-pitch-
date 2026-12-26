"""Research-only NBA daily +CLV scanner, band+CLV monitor, and graded audit.

Graded only — prices nothing, sets no gate, places no bet. Identifies pre-tip
NBA spots where execution books (DraftKings / BetMGM) beat sharp/market
consensus or ride clean open-to-now steam without paying worse than sharp:

* Game ATS: ``>= +1.0 pt`` vs sharp consensus (Circa / LowVig / BetOnline).
* Game Totals: ``>= +1.0 pt`` vs sharp or ``>= +1.0 pt`` open->now steam still
  priced ``>=`` sharp.
* PRA Unders (``pl_pra``): ``>= +1.0 pt`` line edge vs consensus (with
  non-negative no-vig edge when measurable) OR ``>= +3.0%`` no-vig probability
  edge at the same or better line.
* Adverse open->now steam (``steam < 0``) is blocked across all triggers.
* Watched player prop Unders (default from ``nba_engine.audit.props.WATCH``:
  Cade Cunningham REB, Tristan da Silva 3PM, Caleb Wilson PRA; overridable via
  ``NBAE_PROP_WATCH``): surfaced whenever priced at/better than consensus.
* Positive-ROI NBA band tags (``PRA Under``, probation ``dog_2p_not_3p_ats``,
  and probation ``rested_visitor_under``) are recorded on each pick and tracked
  in a dedicated ``Band + +CLV`` split in the daily graded audit.
"""

from __future__ import annotations

import html
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

from nba_engine.audit import ledger, props, schedule_bands, settle
from nba_engine.data import boxes, capture, darko
from nba_engine.data.boxes import norm_name
from nba_engine.data.capture import QuoteRow
from nba_engine.data.oddsapi import parse_utc
from nba_engine.models.schedule import season_of
from nba_engine.schemas import GameResult, PlayerLine

SHARP_BOOKS: tuple[str, ...] = ("circasports", "lowvig", "betonlineag")
FALLBACK_BOOKS: tuple[str, ...] = ("fanduel", "williamhill_us", "betrivers")
PROP_EXTRA_BOOKS: tuple[str, ...] = ("bovada", "fanatics")
EXEC_BOOKS: tuple[str, ...] = ("draftkings", "betmgm")
GAME_MARKETS: tuple[str, ...] = ("game_ats", "game_total")
PROP_MARKETS: tuple[str, ...] = props.PROPS
ELIGIBLE_MARKETS: tuple[str, ...] = GAME_MARKETS + PROP_MARKETS

MIN_ATS_EDGE = 1.0  # pts better than sharp consensus (78% close +CLV in 2026-27)
MIN_TOTAL_EDGE = 1.0  # pts better than sharp consensus (0.5 pt doesn't clear ~5% vig)
MIN_TOTAL_STEAM = 1.0  # open->now steam toward side, still priced >= sharp
MIN_PRA_LINE_EDGE = 1.0  # pts higher Under line than consensus
MIN_PRA_PROB_EDGE = 3.0  # % no-vig fair Under edge at same/better line (44-30, +14.7% in 2026-27)
MIN_PRA_Z_N = 10  # minimum graded main-line PRA Under games to enter z-score screen
MIN_PRA_Z_SCORE = 1.65  # one-sided p < 0.05 vs no-vig fair
MAX_PRA_PICKS = 5
MAX_JUICE = -125.0
MAX_QUOTE_SKEW_SEC = 1800.0  # ignore exec quotes >30m out of sync with sharp quotes
CLOSE_WINDOW_SEC = 3600.0  # only count pre-tip quotes within 60m of tip as closes

BAND_PRA_UNDER = "PRA Under (called: beats fair, not price)"
BAND_DOG_2P_3P = "Dog better 2P%, worse 3P% ATS (probation +12.8%)"
BAND_RESTED_VISITOR_UNDER = "Rested visitor Under (probation +59.2%)"


def _payout(american: float) -> float:
    return american / 100.0 if american > 0 else 100.0 / (-american)


def _implied(american: float) -> float:
    return 100.0 / (american + 100.0) if american > 0 else (-american) / (-american + 100.0)


def _two_way_fair(american: float, opposite: float | None) -> float | None:
    if opposite is None or american == 0 or opposite == 0:
        return None
    p1, p2 = _implied(american), _implied(opposite)
    tot = p1 + p2
    if tot <= 0:
        return None
    return p1 / tot


def _line_edge(market: str, side: str, exec_line: float, ref_line: float) -> float:
    """Points better ``exec_line`` is than ``ref_line`` for ``(market, side)``."""
    if market != "game_ats" and side == "over":
        return ref_line - exec_line
    return exec_line - ref_line


def _steam_pts(market: str, side: str, open_line: float, cur_line: float) -> float:
    """Open->now movement in points toward ``(market, side)``."""
    if market != "game_ats" and side == "over":
        return cur_line - open_line
    return open_line - cur_line


def _stat_for(player: PlayerLine, market: str) -> int | None:
    if market == "pl_pra":
        return player.pra
    if market == "pl_reb":
        return player.rebounds
    if market == "pl_3pm":
        return player.threes
    if market == "pl_pts":
        return player.points
    if market == "pl_ast":
        return player.assists
    return None


@dataclass(frozen=True)
class ClvPick:
    slate_date: str
    event_id: str
    matchup: str
    market: str
    side: str
    label: str
    book: str
    line: float
    american: float
    sharp_line: float
    sharp_books: tuple[str, ...]
    used_fallback: bool
    edge_pts: float
    open_line: float | None
    steam_pts: float | None
    trigger: str  # sharp_edge | steam | prob_edge | watchlist
    score: float
    blurb: str
    entity: str = ""
    prob_edge_pct: float | None = None
    bands: tuple[str, ...] = ()
    darko_verdict: str = ""  # confirm | layoff | neutral | "" (unevaluated)
    darko_note: str = ""

    @property
    def is_prop(self) -> bool:
        return self.market in PROP_MARKETS


@dataclass(frozen=True)
class PraZLeader:
    name: str
    n: int
    wins: int
    losses: int
    z_score: float
    units: float
    roi: float


@dataclass(frozen=True)
class DarkoSlateFlag:
    matchup: str
    badge: str
    summary: str


@dataclass(frozen=True)
class ScanReport:
    slate_date: str
    games: int
    picks: tuple[ClvPick, ...]
    notes: tuple[str, ...]
    pra_z_leaders: tuple[PraZLeader, ...] = ()
    darko_flags: tuple[DarkoSlateFlag, ...] = ()

    @property
    def subject(self) -> str:
        if not self.picks:
            return f"NBA research +CLV scan {self.slate_date}: no qualifying spots"
        top = " · ".join(f"{p.label}" for p in self.picks[:3])
        return f"NBA research +CLV scan {self.slate_date}: {len(self.picks)} spot(s) — {top}"


@dataclass(frozen=True)
class GradedPick:
    pick: ClvPick
    outcome: str  # win | loss | push | void | ungraded
    pnl: float | None
    close_sharp_line: float | None
    realised_clv_pts: float | None
    final_score: str


@dataclass(frozen=True)
class AuditSummary:
    label: str
    n: int
    wins: int
    losses: int
    pushes: int
    units: float
    roi: float
    clv_n: int
    clv_beat: int
    avg_clv_pts: float


@dataclass(frozen=True)
class AuditReport:
    as_of: str
    yesterday: str
    yesterday_picks: tuple[GradedPick, ...]
    yesterday_summary: AuditSummary
    season_summary: AuditSummary
    band_clv_summary: AuditSummary
    ats_summary: AuditSummary
    total_summary: AuditSummary
    pra_summary: AuditSummary
    pra_z_summary: AuditSummary
    watchlist_summary: AuditSummary
    darko_clean_summary: AuditSummary
    darko_layoff_summary: AuditSummary

    @property
    def subject(self) -> str:
        y = self.yesterday_summary
        s = self.season_summary
        return (
            f"NBA research +CLV audit {self.as_of}: "
            f"day {y.wins}-{y.losses} ({y.units:+.2f}u); "
            f"season {s.wins}-{s.losses} ({s.units:+.2f}u, {100 * s.roi:+.1f}%)"
        )


QuoteKey = tuple[str, str, str, str]  # (event_id, market, side, entity)
BookQuoteKey = tuple[str, str, str, str, str]  # (event_id, market, side, entity, book)


def _consensus_by_key(
    quotes: Mapping[BookQuoteKey, QuoteRow],
) -> dict[QuoteKey, tuple[float, tuple[str, ...], bool]]:
    """Median reference line per ``(event_id, market, side, entity)``."""
    by_key: dict[QuoteKey, dict[str, float]] = defaultdict(dict)
    for (eid, mkt, side, ent, bk), q in quotes.items():
        if q.line is None:
            continue
        by_key[(eid, mkt, side, ent)][bk] = q.line
    out: dict[QuoteKey, tuple[float, tuple[str, ...], bool]] = {}
    for k, bm in by_key.items():
        mkt = k[1]
        sh_bks = tuple(b for b in SHARP_BOOKS if b in bm)
        if len(sh_bks) >= 2:
            out[k] = (statistics.median(bm[b] for b in sh_bks), sh_bks, False)
            continue
        fb_pool = FALLBACK_BOOKS + (PROP_EXTRA_BOOKS if mkt in PROP_MARKETS else ())
        fb_bks = tuple(b for b in fb_pool if b in bm)
        if len(sh_bks) == 1:
            use = sh_bks + fb_bks
            out[k] = (statistics.median(bm[b] for b in use), use, bool(fb_bks))
            continue
        if len(fb_bks) >= 2:
            out[k] = (statistics.median(bm[b] for b in fb_bks), fb_bks, True)
    return out


def _fair_prob_at_line(
    quotes: Mapping[BookQuoteKey, QuoteRow],
    key: QuoteKey,
    line: float,
    ref_books: tuple[str, ...],
) -> float | None:
    """Median no-vig fair probability across reference books quoting ``line``."""
    eid, mkt, side, ent = key
    fairs: list[float] = []
    for bk in ref_books:
        q = quotes.get((eid, mkt, side, ent, bk))
        if q is None or q.line is None or not math.isclose(q.line, line, abs_tol=1e-6):
            continue
        f = _two_way_fair(q.american, q.opposite_american)
        if f is not None:
            fairs.append(f)
    return statistics.median(fairs) if fairs else None


def _first_and_last(
    rows: Iterable[QuoteRow],
    *,
    tips_by_event: Mapping[str, str] | None = None,
) -> tuple[dict[BookQuoteKey, QuoteRow], dict[BookQuoteKey, QuoteRow], dict[str, str]]:
    """Earliest and latest pre-tip quote per ``(event_id, market, side, entity, book)``."""
    first: dict[BookQuoteKey, QuoteRow] = {}
    last: dict[BookQuoteKey, QuoteRow] = {}
    matchups: dict[str, str] = {}
    for q in sorted(rows, key=lambda r: r.captured_at):
        if q.market not in ELIGIBLE_MARKETS or q.line is None:
            continue
        if tips_by_event:
            tip = tips_by_event.get(q.event_id, "")
            if tip and q.captured_at >= tip:
                continue
        matchups[q.event_id] = q.matchup
        key: BookQuoteKey = (q.event_id, q.market, q.side, q.entity or "", q.book)
        if key not in first:
            first[key] = q
        last[key] = q
    return first, last, matchups


def _quotes_in_sync(a_ts: str, b_ts: str) -> bool:
    ta, tb = parse_utc(a_ts), parse_utc(b_ts)
    if ta is None or tb is None:
        return True
    return abs((ta - tb).total_seconds()) <= MAX_QUOTE_SKEW_SEC


def pra_under_z_leaders(
    root: Path,
    before_day: Date,
    *,
    min_n: int = MIN_PRA_Z_N,
    min_z: float = MIN_PRA_Z_SCORE,
) -> tuple[PraZLeader, ...]:
    """Rank players by season-to-date PRA Under z-score vs no-vig fair strictly before ``before_day``."""
    ldir = root / "ledger"
    if not ldir.exists():
        return ()
    target_season = season_of(before_day)
    days: list[Date] = []
    for p in ldir.iterdir():
        if not p.is_dir():
            continue
        try:
            d = Date.fromisoformat(p.name)
        except ValueError:
            continue
        if d < before_day and season_of(d) == target_season:
            days.append(d)
    if not days:
        return ()
    rows = ledger.graded_rows(root, sorted(days))
    by_player: dict[str, list[ledger.LedgerRow]] = defaultdict(list)
    for m in props.main_lines(rows):
        if m.key[2] != "pl_pra" or m.under is None:
            continue
        r = m.under
        if not r.graded or r.pnl is None or r.pnl == 0 or r.fair is None:
            continue
        by_player[m.key[3]].append(r)

    out: list[PraZLeader] = []
    for name, rs in by_player.items():
        n = len(rs)
        if n < min_n:
            continue
        wins = sum(1 for r in rs if (r.pnl or 0.0) > 0.0)
        losses = n - wins
        exp_wins = sum(r.fair or 0.5 for r in rs)
        var = sum((r.fair or 0.5) * (1.0 - (r.fair or 0.5)) for r in rs)
        if var <= 0:
            continue
        z = (wins - exp_wins) / math.sqrt(var)
        if z < min_z:
            continue
        units = sum(r.pnl or 0.0 for r in rs)
        out.append(
            PraZLeader(
                name=name,
                n=n,
                wins=wins,
                losses=losses,
                z_score=round(z, 2),
                units=round(units, 2),
                roi=units / n,
            )
        )
    out.sort(key=lambda e: (-e.z_score, -e.n, e.name))
    return tuple(out)


def build_schedule(root: Path, day: Date, matchups: Iterable[str] = ()) -> schedule_bands.Schedule:
    """Build season-to-date schedule + shooting counts from archived ESPN results up to ``day``."""
    sched = schedule_bands.Schedule()
    cur = min(day - schedule_bands.LOOKBACK, Date(season_of(day), 10, 1))
    while cur <= day:
        for g in boxes.read_results(root, cur) or []:
            if g.season_type in (0, 2):
                sched.add(g.game_date, g.away, g.home)
            if g.is_final and g.season_type != 1:
                sched.add_box(g)
        cur += timedelta(days=1)
    for m in matchups:
        away, _, home = m.partition(" @ ")
        if away and home:
            sched.add(day, away, home)
    return sched


def _game_bands(
    sched: schedule_bands.Schedule | None,
    day: Date,
    away: str,
    home: str,
    mkt: str,
    team_or_side: str,
    line: float,
) -> tuple[str, ...]:
    if sched is None or not away or not home:
        return ()
    out: list[str] = []
    if mkt == "game_ats" and line > 0 and team_or_side in (away, home):
        opp = home if team_or_side == away else away
        me, them = sched.shooting(team_or_side, day), sched.shooting(opp, day)
        if me is not None and them is not None and me[0] > them[0] and me[1] < them[1]:
            out.append(BAND_DOG_2P_3P)
    elif mkt == "game_total" and team_or_side == "under":
        if sched.rest(away, day) == 2 and sched.nth_home_in(home, day, 4) >= 3:
            out.append(BAND_RESTED_VISITOR_UNDER)
    return tuple(out)


def _blurb(
    *,
    market: str,
    book: str,
    line_str: str,
    american: float,
    sharp_line: float,
    sharp_books: tuple[str, ...],
    edge_pts: float,
    prob_edge_pct: float | None,
    open_line: float | None,
    steam_pts: float | None,
    trigger: str,
    bands: tuple[str, ...],
) -> str:
    bks = "/".join(sharp_books)
    steam_part = ""
    if open_line is not None and steam_pts is not None and abs(steam_pts) >= 0.5:
        direction = "toward" if steam_pts > 0 else "against"
        steam_part = f" Open→now moved {abs(steam_pts):g} pt {direction} (open {open_line:g})."
    band_part = f" Band: {'; '.join(bands)}." if bands else ""
    prob_part = (
        f" ({prob_edge_pct:+.1f}% no-vig edge)" if prob_edge_pct is not None and prob_edge_pct >= 0.5 else ""
    )
    if market == "game_ats":
        return (
            f"{book.title()} offers {line_str} ({american:+.0f}), {edge_pts:+.1f} pt better than "
            f"sharp {sharp_line:+g} ({bks}).{steam_part}{band_part}"
        )
    if market == "game_total":
        if trigger == "steam":
            return (
                f"{book.title()} still has {line_str} ({american:+.0f}) at sharp {sharp_line:g} "
                f"({bks}) after {steam_pts:+.1f} pt steam.{steam_part}{band_part}"
            )
        return (
            f"{book.title()} offers {line_str} ({american:+.0f}), {edge_pts:+.1f} pt better than "
            f"sharp {sharp_line:g} ({bks}).{steam_part}{band_part}"
        )
    # Player prop Under
    prefix = "Watchlist" if trigger == "watchlist" else "PRA Under +CLV"
    return (
        f"{prefix}: {book.title()} {line_str} ({american:+.0f}) vs consensus {sharp_line:g} "
        f"({bks}), line edge {edge_pts:+.1f} pt{prob_part}.{steam_part}{band_part}"
    )


def scan_day(
    day: str,
    rows: Sequence[QuoteRow],
    *,
    tips_by_event: Mapping[str, str] | None = None,
    now_utc: str | None = None,
    schedule: schedule_bands.Schedule | None = None,
    watched: Sequence[tuple[str, str]] | None = None,
    pra_z_leaders: Sequence[PraZLeader] = (),
    darko_players: Sequence[darko.DarkoPlayer] = (),
    active_injuries: Sequence[darko.ActiveInjury] = (),
) -> ScanReport:
    """Scan one slate's archived pre-tip quotes for observable NBA +CLV spots."""
    now_dt = parse_utc(now_utc) if now_utc else None
    active_rows = rows
    if tips_by_event and now_dt is not None:
        started = {
            eid
            for eid, tip in tips_by_event.items()
            if (tip_dt := parse_utc(tip)) is not None and tip_dt <= now_dt
        }
        if started:
            active_rows = [r for r in rows if r.event_id not in started]

    first, last, matchups = _first_and_last(active_rows, tips_by_event=tips_by_event)
    open_cons = _consensus_by_key(first)
    cur_cons = _consensus_by_key(last)
    day_dt = Date.fromisoformat(day)

    watch_pairs = tuple(watched) if watched is not None else props.watchlist()
    watch_norm = {(norm_name(name), mkt) for name, mkt in watch_pairs}
    pra_z_map = {norm_name(e.name): e for e in pra_z_leaders}
    watch_notes: list[str] = []
    delta_cache: dict[tuple[str, str], darko.GameInjuryDelta] = {}
    gauge_by_event: dict[str, darko.DarkoGameGauge] = {}
    darko_flags: list[DarkoSlateFlag] = []
    if darko_players:
        for eid, matchup in sorted(matchups.items(), key=lambda kv: kv[1]):
            away, _, home = matchup.partition(" @ ")
            if not (away and home):
                continue
            sp_move: float | None = None
            h_open = open_cons.get((eid, "game_ats", home, ""))
            h_cur = cur_cons.get((eid, "game_ats", home, ""))
            if h_open is not None and h_cur is not None:
                sp_move = round(h_cur[0] - h_open[0], 2)
            else:
                a_open = open_cons.get((eid, "game_ats", away, ""))
                a_cur = cur_cons.get((eid, "game_ats", away, ""))
                if a_open is not None and a_cur is not None:
                    sp_move = round(-(a_cur[0] - a_open[0]), 2)
            gauge = darko.assess_game_filter(
                away, home, darko_players, active_injuries, spread_move=sp_move
            )
            gauge_by_event[eid] = gauge
            delta_cache[(away, home)] = gauge.delta
            if gauge.flagged:
                darko_flags.append(
                    DarkoSlateFlag(
                        matchup=matchup,
                        badge=gauge.badge_text(),
                        summary=gauge.summary_line(),
                    )
                )

    game_candidates: dict[tuple[str, str], ClvPick] = {}
    pra_candidates: list[ClvPick] = []
    pra_z_candidates: dict[tuple[str, str], ClvPick] = {}
    watch_candidates: dict[tuple[str, str, str], ClvPick] = {}

    for key, (sh_line, sh_bks, used_fb) in cur_cons.items():
        eid, mkt, side, ent = key
        is_prop = mkt in PROP_MARKETS
        if is_prop and side != "under":
            continue
        is_watched = is_prop and (norm_name(ent), mkt) in watch_norm
        if is_prop and mkt != "pl_pra" and not is_watched:
            continue

        open_info = open_cons.get(key)
        open_line = open_info[0] if open_info is not None else None
        matchup = matchups.get(eid, eid)
        away, _, home = matchup.partition(" @ ")
        sharp_ts = max(last[(eid, mkt, side, ent, b)].captured_at for b in sh_bks)

        qualified_exec: list[tuple[str, float, float, float, float | None, float | None, str, tuple[str, ...]]] = []
        any_exec: tuple[str, float, float, float, float | None] | None = None
        for eb in EXEC_BOOKS:
            q = last.get((eid, mkt, side, ent, eb))
            if q is None or q.line is None or q.american < MAX_JUICE:
                continue
            if not _quotes_in_sync(q.captured_at, sharp_ts):
                continue
            edge = _line_edge(mkt, side, q.line, sh_line)
            p_edge: float | None = None
            if is_prop:
                fair = _fair_prob_at_line(last, key, q.line, sh_bks)
                if fair is not None:
                    p_edge = round(100.0 * (fair - _implied(q.american)), 2)
            steam = _steam_pts(mkt, side, open_line, sh_line) if open_line is not None else None
            if any_exec is None or (edge, q.american) > (any_exec[3], any_exec[2]):
                any_exec = (eb, q.line, q.american, edge, p_edge)
            if edge < 0.0:
                continue
            if steam is not None and steam < 0.0:
                continue
            if is_prop and p_edge is not None and p_edge < 0.0:
                continue
            trig = ""
            bnds: tuple[str, ...] = ()
            if mkt == "game_ats":
                if edge >= MIN_ATS_EDGE:
                    trig = "sharp_edge"
                    team = side if side in (away, home) else (away if side == "away" else home)
                    bnds = _game_bands(schedule, day_dt, away, home, mkt, team, q.line)
            elif mkt == "game_total":
                if edge >= MIN_TOTAL_EDGE:
                    trig = "sharp_edge"
                elif steam is not None and steam >= MIN_TOTAL_STEAM:
                    trig = "steam"
                if trig:
                    bnds = _game_bands(schedule, day_dt, away, home, mkt, side, q.line)
            elif is_watched:
                if (
                    edge >= 0.5
                    or (p_edge is not None and p_edge >= 0.0)
                    or (steam is not None and steam >= 0.5 and (p_edge is None or p_edge >= 0.0))
                ):
                    trig = "watchlist"
                    bnds = (BAND_PRA_UNDER,) if mkt == "pl_pra" else ()
            else:
                z_entry = pra_z_map.get(norm_name(ent)) if mkt == "pl_pra" else None
                if z_entry is not None and (
                    edge >= 0.5
                    or (p_edge is not None and p_edge >= 0.0)
                    or (steam is not None and steam >= 0.5 and (p_edge is None or p_edge >= 0.0))
                ):
                    trig = "pra_z_clv"
                    bnds = (
                        BAND_PRA_UNDER,
                        f"PRA Z-screen (z={z_entry.z_score:+.2f}, {z_entry.wins}-{z_entry.losses})",
                    )
                elif edge >= MIN_PRA_LINE_EDGE:
                    trig = "sharp_edge"
                    bnds = (BAND_PRA_UNDER,)
                elif p_edge is not None and p_edge >= MIN_PRA_PROB_EDGE:
                    trig = "prob_edge"
                    bnds = (BAND_PRA_UNDER,)
            if trig:
                qualified_exec.append((eb, q.line, q.american, edge, p_edge, steam, trig, bnds))

        if not qualified_exec:
            if is_watched:
                if any_exec is None:
                    watch_notes.append(
                        f"Watchlist: {ent} {props.LABEL.get(mkt, mkt)} Under not priced <= {MAX_JUICE:.0f} on DK/BetMGM."
                    )
                elif any_exec[3] < 0.0:
                    watch_notes.append(
                        f"Watchlist skipped: {ent} {props.LABEL.get(mkt, mkt)} Under {any_exec[1]:g} "
                        f"({any_exec[0]} {any_exec[2]:+.0f}) is {any_exec[3]:+.1f} pt worse than consensus {sh_line:g}."
                    )
                else:
                    p_txt = f", prob edge {any_exec[4]:+.1f}%" if any_exec[4] is not None else ""
                    watch_notes.append(
                        f"Watchlist flat/neg EV: {ent} {props.LABEL.get(mkt, mkt)} Under {any_exec[1]:g} "
                        f"({any_exec[0]} {any_exec[2]:+.0f}) vs {sh_line:g}{p_txt} — skipped."
                    )
            continue

        eb, eln, eam, edge, p_edge, steam, trigger, bands = max(
            qualified_exec,
            key=lambda x: (x[3], x[4] if x[4] is not None else -99.0, x[2]),
        )

        if mkt == "game_ats":
            team = side if side in (away, home) else (away if side == "away" else home)
            label = f"{team} {eln:+g}"
            line_str = f"{eln:+g}"
        elif mkt == "game_total":
            label = f"{matchup} {side.title()} {eln:g}"
            line_str = f"{side.title()} {eln:g}"
        else:
            stat_lbl = props.LABEL.get(mkt, mkt)
            label = f"{ent} {stat_lbl} Under {eln:g}"
            line_str = f"{stat_lbl} Under {eln:g}"

        mkt_bonus = 2.5 if mkt == "game_ats" else (1.0 if mkt == "game_total" else 1.5)
        band_bonus = 1.0 if bands else 0.0
        watch_bonus = 1.5 if trigger == "watchlist" else 0.0
        prob_bonus = max(0.0, (p_edge or 0.0) * 0.4)
        steam_bonus = max(0.0, steam or 0.0) * 0.5
        vig_penalty = max(0.0, (-110.0 - eam) / 20.0)
        score = edge * 3.0 + mkt_bonus + band_bonus + watch_bonus + prob_bonus + steam_bonus - vig_penalty

        dk_verdict = ""
        dk_note = ""
        if darko_players:
            if not is_prop and away and home:
                dkey = (away, home)
                if dkey not in delta_cache:
                    delta_cache[dkey] = darko.game_injury_delta(
                        away, home, darko_players, active_injuries
                    )
                side_arg = (
                    (side if side in (away, home) else (away if side == "away" else home))
                    if mkt == "game_ats"
                    else side
                )
                dk_verdict, dk_note = darko.evaluate_game_pick(
                    mkt, side_arg, away, home, delta_cache[dkey], gauge=gauge_by_event.get(eid)
                )
            elif is_prop and ent:
                dk_verdict, dk_note = darko.evaluate_prop_under(
                    ent, away, home, darko_players, active_injuries
                )

        blurb = _blurb(
            market=mkt,
            book=eb,
            line_str=line_str,
            american=eam,
            sharp_line=sh_line,
            sharp_books=sh_bks,
            edge_pts=edge,
            prob_edge_pct=p_edge,
            open_line=open_line,
            steam_pts=steam,
            trigger=trigger,
            bands=bands,
        )
        if dk_note:
            blurb = f"{blurb} {dk_note}"

        pick = ClvPick(
            slate_date=day,
            event_id=eid,
            matchup=matchup,
            market=mkt,
            side=side,
            label=label,
            book=eb,
            line=eln,
            american=eam,
            sharp_line=sh_line,
            sharp_books=sh_bks,
            used_fallback=used_fb,
            edge_pts=round(edge, 2),
            open_line=open_line,
            steam_pts=round(steam, 2) if steam is not None else None,
            trigger=trigger,
            score=round(score, 2),
            blurb=blurb,
            entity=ent,
            prob_edge_pct=p_edge,
            bands=bands,
            darko_verdict=dk_verdict,
            darko_note=dk_note,
        )
        if not is_prop:
            prev = game_candidates.get((eid, mkt))
            if prev is None or pick.score > prev.score:
                game_candidates[(eid, mkt)] = pick
        elif trigger == "watchlist":
            wkey = (eid, mkt, norm_name(ent))
            prev = watch_candidates.get(wkey)
            if prev is None or pick.score > prev.score:
                watch_candidates[wkey] = pick
        elif trigger == "pra_z_clv":
            zkey = (eid, norm_name(ent))
            prev = pra_z_candidates.get(zkey)
            if prev is None or pick.score > prev.score:
                pra_z_candidates[zkey] = pick
        else:
            pra_candidates.append(pick)

    top_pra = sorted(pra_candidates, key=lambda p: (-p.score, p.label))[:MAX_PRA_PICKS]
    all_picks = (
        list(game_candidates.values())
        + list(watch_candidates.values())
        + list(pra_z_candidates.values())
        + top_pra
    )
    picks = tuple(sorted(all_picks, key=lambda p: (-p.score, p.matchup, p.market, p.label)))

    notes = [
        "Research only — graded only, no live bet placed. Changes no price, gate, or buy.",
        f"Game lines: ATS >= +{MIN_ATS_EDGE:g} pt vs sharp; Totals >= +{MIN_TOTAL_EDGE:g} pt vs sharp "
        f"or >= +{MIN_TOTAL_STEAM:g} pt steam priced >= sharp (no adverse steam). Max juice {MAX_JUICE:.0f}.",
        f"Props: PRA Under >= +{MIN_PRA_LINE_EDGE:g} pt (non-negative no-vig edge) or "
        f">= +{MIN_PRA_PROB_EDGE:g}% no-vig edge (top {MAX_PRA_PICKS}); PRA Z-screen "
        f"(n>={MIN_PRA_Z_N}, z>={MIN_PRA_Z_SCORE:+.2f}) & Watchlist Unders tracked when "
        f"non-negative EV and no adverse steam.",
        "Always check late NBA injury/lineup reports before tipoff.",
    ]
    notes.extend(sorted(set(watch_notes)))
    return ScanReport(
        slate_date=day,
        games=len(matchups),
        picks=picks,
        notes=tuple(notes),
        pra_z_leaders=tuple(pra_z_leaders),
        darko_flags=tuple(darko_flags),
    )


def picks_dir(root: Path) -> Path:
    d = root / "clv_picks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_report(report: ScanReport, root: Path) -> Path:
    path = picks_dir(root) / f"{report.slate_date}.json"
    path.write_text(json.dumps(asdict(report), indent=2))
    return path


def load_report(path: Path) -> ScanReport:
    raw = json.loads(path.read_text())
    picks = tuple(
        ClvPick(
            slate_date=p["slate_date"],
            event_id=p["event_id"],
            matchup=p["matchup"],
            market=p["market"],
            side=p["side"],
            label=p["label"],
            book=p["book"],
            line=float(p["line"]),
            american=float(p["american"]),
            sharp_line=float(p["sharp_line"]),
            sharp_books=tuple(p["sharp_books"]),
            used_fallback=bool(p["used_fallback"]),
            edge_pts=float(p["edge_pts"]),
            open_line=float(p["open_line"]) if p.get("open_line") is not None else None,
            steam_pts=float(p["steam_pts"]) if p.get("steam_pts") is not None else None,
            trigger=p["trigger"],
            score=float(p["score"]),
            blurb=p["blurb"],
            entity=str(p.get("entity", "")),
            prob_edge_pct=(
                float(p["prob_edge_pct"]) if p.get("prob_edge_pct") is not None else None
            ),
            bands=tuple(p.get("bands", ())),
            darko_verdict=str(p.get("darko_verdict", "")),
            darko_note=str(p.get("darko_note", "")),
        )
        for p in raw.get("picks", [])
    )
    z_leaders = tuple(
        PraZLeader(
            name=e["name"],
            n=int(e["n"]),
            wins=int(e["wins"]),
            losses=int(e["losses"]),
            z_score=float(e["z_score"]),
            units=float(e["units"]),
            roi=float(e["roi"]),
        )
        for e in raw.get("pra_z_leaders", [])
    )
    dk_flags = tuple(
        DarkoSlateFlag(
            matchup=str(f["matchup"]),
            badge=str(f["badge"]),
            summary=str(f["summary"]),
        )
        for f in raw.get("darko_flags", [])
    )
    return ScanReport(
        slate_date=raw["slate_date"],
        games=int(raw.get("games", 0)),
        picks=picks,
        notes=tuple(raw.get("notes", [])),
        pra_z_leaders=z_leaders,
        darko_flags=dk_flags,
    )


def _section_tag(p: ClvPick) -> str:
    if p.trigger == "watchlist":
        return "WATCHLIST"
    if p.trigger == "pra_z_clv":
        return "PRA_Z+CLV"
    if p.market == "pl_pra":
        return "PRA_UNDER"
    return p.market.upper()


def render_scan_text(report: ScanReport) -> str:
    lines = [
        f"NBA research +CLV scan — {report.slate_date} ({report.games} games on board)",
        "",
    ]
    for n in report.notes:
        lines.append(f"  * {n}")
    lines.append("")
    if report.darko_flags:
        lines.append("== DARKO Do-Not-Bet Slate Filter (Fake Value / Overreaction / Uncertainty) ==")
        for f in report.darko_flags:
            lines.append(f"  {f.matchup} [{f.badge}]: {f.summary}")
        lines.append("")
    if not report.picks:
        lines.append("No NBA game lines or props cleared the pre-tip +CLV bar today.")
        return "\n".join(lines) + "\n"
    for i, p in enumerate(report.picks, 1):
        steam_bit = f" | steam {p.steam_pts:+.1f}pt" if p.steam_pts is not None else ""
        prob_bit = f" | prob {p.prob_edge_pct:+.1f}%" if p.prob_edge_pct is not None else ""
        band_bit = f" | BAND: {', '.join(p.bands)}" if p.bands else ""
        dk_bit = (
            f" | [DARKO: {p.darko_verdict.upper()}]"
            if p.darko_verdict in ("confirm", "layoff")
            else ""
        )
        sh_str = f"{p.sharp_line:+g}" if p.market == "game_ats" else f"{p.sharp_line:g}"
        lines.append(
            f"{i}. [{_section_tag(p)}] {p.label} ({p.book} {p.american:+.0f}) "
            f"| ref {sh_str} | edge {p.edge_pts:+.1f}pt{prob_bit}{steam_bit}{band_bit}{dk_bit}"
        )
        lines.append(f"   {p.blurb}")
    if report.pra_z_leaders:
        lines.append("")
        lines.append(
            f"== PRA Under Z-Score Monitor (n>={MIN_PRA_Z_N}, z>={MIN_PRA_Z_SCORE:+.2f} vs no-vig; "
            "pair with +CLV — multiple-testing caveat applies) =="
        )
        for e in report.pra_z_leaders[:15]:
            lines.append(
                f"  {e.name:24s} {e.wins:2d}-{e.losses:2d} (n={e.n:2d}) "
                f"| z={e.z_score:+5.2f} | {e.units:+6.2f}u ({100 * e.roi:+5.1f}% ROI)"
            )
    return "\n".join(lines) + "\n"


def _scan_table_html(title: str, picks: Sequence[ClvPick]) -> str:
    if not picks:
        return ""
    rows_html = []
    for p in picks:
        steam = f"{p.steam_pts:+.1f} pt" if p.steam_pts is not None else "—"
        prob = f"{p.prob_edge_pct:+.1f}%" if p.prob_edge_pct is not None else "—"
        sh_str = f"{p.sharp_line:+g}" if p.market == "game_ats" else f"{p.sharp_line:g}"
        band_html = (
            f"<br><span style='color:#0b5394;font-size:11px'>Band: {html.escape('; '.join(p.bands))}</span>"
            if p.bands
            else ""
        )
        dk_badge = ""
        if p.darko_verdict == "confirm":
            dk_badge = " <span style='background:#e6f4ea;color:#137333;padding:1px 4px;border-radius:3px;font-size:10.5px;font-weight:600'>CONFIRM</span>"
        elif p.darko_verdict == "layoff":
            dk_badge = " <span style='background:#fce8e6;color:#c5221f;padding:1px 4px;border-radius:3px;font-size:10.5px;font-weight:600'>LAY OFF</span>"
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(p.matchup)}</td>"
            f"<td><b>{html.escape(p.label)}</b> ({html.escape(p.book)} {p.american:+.0f}){dk_badge}{band_html}</td>"
            f"<td>{sh_str}</td>"
            f"<td><b>{p.edge_pts:+.1f} pt</b></td>"
            f"<td>{prob}</td>"
            f"<td>{steam}</td>"
            f"<td>{html.escape(p.blurb)}</td>"
            "</tr>"
        )
    return (
        f"<h3 style='margin-top:16px;margin-bottom:6px'>{html.escape(title)}</h3>"
        "<table border='1' cellpadding='5' cellspacing='0' "
        "style='border-collapse:collapse;font-size:11.5px;width:100%'>"
        "<tr style='background:#f0f3f7'><th>Game</th><th>Execution &amp; Band</th><th>Ref</th>"
        "<th>Line Edge</th><th>No-Vig Edge</th><th>Steam</th><th>Read</th></tr>"
        + "".join(rows_html)
        + "</table>"
    )


def _z_table_html(leaders: Sequence[PraZLeader]) -> str:
    if not leaders:
        return ""
    rows = [
        "<tr>"
        f"<td><b>{html.escape(e.name)}</b></td>"
        f"<td>{e.wins}-{e.losses} (n={e.n})</td>"
        f"<td><b>{e.z_score:+.2f}</b></td>"
        f"<td>{e.units:+.2f}u</td>"
        f"<td>{100 * e.roi:+.1f}%</td>"
        "</tr>"
        for e in leaders[:15]
    ]
    return (
        "<h3 style='margin-top:16px;margin-bottom:4px'>"
        f"PRA Under Z-Score Monitor (n&ge;{MIN_PRA_Z_N}, z&ge;{MIN_PRA_Z_SCORE:+.2f} vs no-vig fair)</h3>"
        "<p style='margin:0 0 6px 0;font-size:11px;color:#52606d'>"
        "Paper-monitored player screen paired with +CLV. Multiple-testing caveat: across ~180 players, "
        "~9 exceed z&ge;+1.65 by chance alone — audit live rather than betting blindly.</p>"
        "<table border='1' cellpadding='4' cellspacing='0' "
        "style='border-collapse:collapse;font-size:11.5px;width:75%'>"
        "<tr style='background:#f0f3f7'><th>Player</th><th>PRA Under W-L</th>"
        "<th>Z-Score</th><th>Units</th><th>ROI</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _darko_flags_table_html(flags: Sequence[DarkoSlateFlag]) -> str:
    if not flags:
        return ""
    rows = [
        f"<tr><td><b>{html.escape(f.matchup)}</b></td>"
        f"<td style='color:#9c2c2c;font-weight:700'>{html.escape(f.badge)}</td>"
        f"<td>{html.escape(f.summary)}</td></tr>"
        for f in flags
    ]
    return (
        "<h3 style='margin:14px 0 6px 0;font-size:14px'>"
        "DARKO Do-Not-Bet Slate Filter (Fake Value / Overreaction / Uncertainty)</h3>"
        "<table border='1' cellpadding='5' cellspacing='0' "
        "style='border-collapse:collapse;font-size:12px;width:100%'>"
        "<tr style='background:#f9ecec'><th>Matchup</th><th>Flag</th><th>Why</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def render_scan_html(report: ScanReport) -> str:
    clean = [p for p in report.picks if p.darko_verdict != "layoff"]
    layoffs = [p for p in report.picks if p.darko_verdict == "layoff"]
    game_picks = [p for p in clean if not p.is_prop]
    watch_picks = [p for p in clean if p.trigger == "watchlist"]
    pra_z_picks = [p for p in clean if p.trigger == "pra_z_clv"]
    pra_picks = [
        p for p in clean if p.is_prop and p.trigger not in ("watchlist", "pra_z_clv")
    ]
    sections = (
        _darko_flags_table_html(report.darko_flags)
        + _scan_table_html("Game Spreads & Totals (+CLV)", game_picks)
        + _scan_table_html("Tracked Watchlist Player Props (Under)", watch_picks)
        + _scan_table_html("PRA Under Z-Screen + +CLV (Monitored)", pra_z_picks)
        + _scan_table_html("PRA Unders (+CLV)", pra_picks)
        + _scan_table_html("Laid Off / Caution — DARKO Injury Flag (Avoid)", layoffs)
    )
    if not sections:
        sections = "<p>No NBA game lines or props cleared the pre-tip +CLV bar today.</p>"
    sections += _z_table_html(report.pra_z_leaders)
    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in report.notes)
    return (
        "<html><head><meta charset='utf-8'><style>"
        "@page { size: letter landscape; margin: 0.45in; }"
        "body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; color: #1b2430; }"
        "h2 { margin: 0 0 8px 0; font-size: 18px; }"
        "ul { margin: 0 0 12px 18px; padding: 0; font-size: 11.5px; color: #3c4858; }"
        "th, td { border: 1px solid #cfd8e3; text-align: left; vertical-align: top; }"
        "</style></head><body>"
        f"<h2>NBA Research +CLV &amp; Bands Scan — {html.escape(report.slate_date)} ({report.games} games)</h2>"
        f"<ul>{notes_html}</ul>"
        f"{sections}"
        "</body></html>"
    )


def render_scan_pdf(report: ScanReport) -> bytes:
    """Render the daily NBA +CLV scan as a PDF via WeasyPrint."""
    import weasyprint

    return bytes(weasyprint.HTML(string=render_scan_html(report)).write_pdf())


def _grade_pick(
    pick: ClvPick,
    finals: Mapping[str, GameResult],
    close_cons: Mapping[QuoteKey, tuple[float, tuple[str, ...], bool]],
) -> GradedPick:
    g = finals.get(pick.matchup)
    if g is None or not g.is_final:
        return GradedPick(pick, "ungraded", None, None, None, "pending")
    close_info = close_cons.get((pick.event_id, pick.market, pick.side, pick.entity))
    close_line = close_info[0] if close_info is not None else None
    real_clv = (
        round(_line_edge(pick.market, pick.side, pick.line, close_line), 2)
        if close_line is not None
        else None
    )

    if pick.is_prop:
        pl = settle.find_player(pick.entity, g.players)
        if pl is None:
            return GradedPick(pick, "ungraded", None, close_line, real_clv, "no box line")
        if pl.dnp or pl.minutes == 0:
            return GradedPick(pick, "void", None, close_line, real_clv, "DNP (void)")
        stat = _stat_for(pl, pick.market)
        if stat is None:
            return GradedPick(pick, "ungraded", None, close_line, real_clv, "n/a")
        score_str = f"{stat} {props.LABEL.get(pick.market, pick.market)}"
        margin = (pick.line - stat) if pick.side == "under" else (stat - pick.line)
    else:
        ascr, hscr = g.final_away, g.final_home
        score_str = f"{g.away} {ascr} @ {g.home} {hscr}"
        if pick.market == "game_ats":
            is_away = pick.side == "away" or pick.side == g.away
            margin = (ascr - hscr if is_away else hscr - ascr) + pick.line
        else:
            tot = ascr + hscr
            margin = (tot - pick.line) if pick.side == "over" else (pick.line - tot)

    if math.isclose(margin, 0.0, abs_tol=1e-9):
        return GradedPick(pick, "push", 0.0, close_line, real_clv, score_str)
    if margin > 0:
        return GradedPick(pick, "win", _payout(pick.american), close_line, real_clv, score_str)
    return GradedPick(pick, "loss", -1.0, close_line, real_clv, score_str)


def _summarize(label: str, graded: Sequence[GradedPick]) -> AuditSummary:
    decided = [g for g in graded if g.outcome in ("win", "loss", "push") and g.pnl is not None]
    wins = sum(1 for g in decided if g.outcome == "win")
    losses = sum(1 for g in decided if g.outcome == "loss")
    pushes = sum(1 for g in decided if g.outcome == "push")
    units = sum(g.pnl for g in decided if g.pnl is not None)
    n = len(decided)
    roi = (units / n) if n else 0.0
    clvs = [g.realised_clv_pts for g in graded if g.realised_clv_pts is not None]
    clv_beat = sum(1 for c in clvs if c > 0.0)
    avg_clv = (sum(clvs) / len(clvs)) if clvs else 0.0
    return AuditSummary(
        label=label,
        n=n,
        wins=wins,
        losses=losses,
        pushes=pushes,
        units=round(units, 2),
        roi=roi,
        clv_n=len(clvs),
        clv_beat=clv_beat,
        avg_clv_pts=round(avg_clv, 2),
    )


def audit_picks(root: Path, as_of: Date) -> AuditReport:
    """Grade all saved NBA +CLV pick snapshots up to ``as_of`` against finals and closing lines."""
    pdir = picks_dir(root)
    yesterday = Date.fromordinal(as_of.toordinal() - 1).isoformat()
    all_graded: list[GradedPick] = []
    yest_graded: list[GradedPick] = []

    for path in sorted(pdir.glob("*.json")):
        try:
            d = Date.fromisoformat(path.stem)
        except ValueError:
            continue
        if d > as_of:
            continue
        rep = load_report(path)
        if not rep.picks:
            continue
        res_list = boxes.read_results(root, d) or []
        finals = {f"{g.away} @ {g.home}": g for g in res_list if g.is_final}
        day_quotes = capture.read_day(root, d)
        tips: dict[str, str] = {}
        for r in ledger.passes(root, d):
            if r.tip_utc and (r.event_id not in tips or r.tip_utc < tips[r.event_id]):
                tips[r.event_id] = r.tip_utc
        _, last_q, _ = _first_and_last(day_quotes, tips_by_event=tips)
        timely_q: dict[BookQuoteKey, QuoteRow] = {}
        for k, q in last_q.items():
            tip = tips.get(q.event_id, "")
            if tip:
                q_dt, t_dt = parse_utc(q.captured_at), parse_utc(tip)
                if q_dt is not None and t_dt is not None:
                    gap = (t_dt - q_dt).total_seconds()
                    if not (0 < gap <= CLOSE_WINDOW_SEC):
                        continue
            timely_q[k] = q
        close_cons = _consensus_by_key(timely_q)
        for pick in rep.picks:
            gp = _grade_pick(pick, finals, close_cons)
            all_graded.append(gp)
            if rep.slate_date == yesterday:
                yest_graded.append(gp)

    return AuditReport(
        as_of=as_of.isoformat(),
        yesterday=yesterday,
        yesterday_picks=tuple(yest_graded),
        yesterday_summary=_summarize(f"Yesterday ({yesterday})", yest_graded),
        season_summary=_summarize("Season to date", all_graded),
        band_clv_summary=_summarize("Band + +CLV combined", [g for g in all_graded if g.pick.bands]),
        ats_summary=_summarize("Game ATS", [g for g in all_graded if g.pick.market == "game_ats"]),
        total_summary=_summarize(
            "Game Totals", [g for g in all_graded if g.pick.market == "game_total"]
        ),
        pra_summary=_summarize(
            "PRA Under (+CLV)",
            [
                g
                for g in all_graded
                if g.pick.market == "pl_pra" and g.pick.trigger not in ("watchlist", "pra_z_clv")
            ],
        ),
        pra_z_summary=_summarize(
            "PRA Z-screen + +CLV", [g for g in all_graded if g.pick.trigger == "pra_z_clv"]
        ),
        watchlist_summary=_summarize(
            "Watchlist Props", [g for g in all_graded if g.pick.trigger == "watchlist"]
        ),
        darko_clean_summary=_summarize(
            "DARKO Clean / Confirmed",
            [g for g in all_graded if g.pick.darko_verdict in ("confirm", "neutral")],
        ),
        darko_layoff_summary=_summarize(
            "DARKO Laid Off (Avoid)",
            [g for g in all_graded if g.pick.darko_verdict == "layoff"],
        ),
    )


def _fmt_summary(s: AuditSummary) -> str:
    clv_pct = (100.0 * s.clv_beat / s.clv_n) if s.clv_n else 0.0
    return (
        f"{s.label:22s}: {s.wins}-{s.losses}-{s.pushes}  "
        f"{s.units:+6.2f}u ({100 * s.roi:+5.1f}% ROI) | "
        f"closed +CLV {s.clv_beat}/{s.clv_n} ({clv_pct:4.0f}%, avg {s.avg_clv_pts:+.2f}pt)"
    )


def render_audit_text(report: AuditReport) -> str:
    lines = [
        f"NBA research +CLV & Bands audit — through {report.as_of}",
        "Graded only (paper research): flat 1u at recorded DK/BetMGM card price.",
        "",
        _fmt_summary(report.yesterday_summary),
        _fmt_summary(report.season_summary),
        _fmt_summary(report.band_clv_summary),
        _fmt_summary(report.ats_summary),
        _fmt_summary(report.total_summary),
        _fmt_summary(report.pra_summary),
        _fmt_summary(report.pra_z_summary),
        _fmt_summary(report.watchlist_summary),
        _fmt_summary(report.darko_clean_summary),
        _fmt_summary(report.darko_layoff_summary),
        "",
        f"== Yesterday's picks ({report.yesterday}) ==",
    ]
    if not report.yesterday_picks:
        lines.append("  (none)")
    else:
        for g in report.yesterday_picks:
            pnl = f"{g.pnl:+.2f}u" if g.pnl is not None else "n/a"
            clv = f"{g.realised_clv_pts:+.1f}pt" if g.realised_clv_pts is not None else "n/a"
            band_bit = f" | band={'; '.join(g.pick.bands)}" if g.pick.bands else ""
            lines.append(
                f"  [{g.outcome.upper():8s}] {g.pick.label} ({g.pick.book} {g.pick.american:+.0f}) "
                f"| {g.final_score} | {pnl} | close CLV {clv}{band_bit}"
            )
    return "\n".join(lines) + "\n"


def render_audit_html(report: AuditReport) -> str:
    def _srow(s: AuditSummary) -> str:
        clv_pct = f"{100.0 * s.clv_beat / s.clv_n:.0f}%" if s.clv_n else "—"
        return (
            "<tr>"
            f"<td><b>{html.escape(s.label)}</b></td>"
            f"<td>{s.wins}-{s.losses}-{s.pushes}</td>"
            f"<td>{s.units:+.2f}u</td>"
            f"<td>{100 * s.roi:+.1f}%</td>"
            f"<td>{s.clv_beat}/{s.clv_n} ({clv_pct}, avg {s.avg_clv_pts:+.2f}pt)</td>"
            "</tr>"
        )

    sum_table = (
        "<table border='1' cellpadding='5' cellspacing='0' "
        "style='border-collapse:collapse;font-size:12px;width:100%'>"
        "<tr style='background:#f0f3f7'><th>Slice</th><th>W-L-P</th><th>Units</th><th>ROI</th>"
        "<th>Realised Closing +CLV</th></tr>"
        + "".join(
            _srow(s)
            for s in (
                report.yesterday_summary,
                report.season_summary,
                report.band_clv_summary,
                report.ats_summary,
                report.total_summary,
                report.pra_summary,
                report.pra_z_summary,
                report.watchlist_summary,
                report.darko_clean_summary,
                report.darko_layoff_summary,
            )
        )
        + "</table>"
    )
    prows = []
    for g in report.yesterday_picks:
        pnl = f"{g.pnl:+.2f}u" if g.pnl is not None else "—"
        clv = f"{g.realised_clv_pts:+.1f} pt" if g.realised_clv_pts is not None else "—"
        btxt = "; ".join(g.pick.bands) if g.pick.bands else "—"
        prows.append(
            "<tr>"
            f"<td><b>{html.escape(g.outcome.upper())}</b></td>"
            f"<td>{html.escape(g.pick.matchup)}</td>"
            f"<td>{html.escape(g.pick.label)} ({html.escape(g.pick.book)} {g.pick.american:+.0f})</td>"
            f"<td>{html.escape(btxt)}</td>"
            f"<td>{html.escape(g.final_score)}</td>"
            f"<td>{pnl}</td>"
            f"<td>{clv}</td>"
            "</tr>"
        )
    y_table = (
        "<table border='1' cellpadding='5' cellspacing='0' "
        "style='border-collapse:collapse;font-size:11.5px;width:100%'>"
        "<tr style='background:#f0f3f7'><th>Result</th><th>Game</th><th>Pick</th><th>Band</th>"
        "<th>Final</th><th>PnL</th><th>Close CLV</th></tr>"
        + "".join(prows)
        + "</table>"
        if prows
        else "<p>No saved picks for yesterday.</p>"
    )
    return (
        "<html><head><meta charset='utf-8'><style>"
        "@page { size: letter landscape; margin: 0.45in; }"
        "body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; color: #1b2430; }"
        "h2 { margin: 0 0 6px 0; font-size: 18px; }"
        "th, td { border: 1px solid #cfd8e3; text-align: left; vertical-align: top; }"
        "</style></head><body>"
        f"<h2>NBA Research +CLV &amp; Bands Audit — {html.escape(report.as_of)}</h2>"
        "<p style='font-size:12px;color:#3c4858'>Graded only (paper research): flat 1u at recorded DK/BetMGM card price.</p>"
        f"{sum_table}"
        f"<h3>Yesterday's Picks ({html.escape(report.yesterday)})</h3>"
        f"{y_table}"
        "</body></html>"
    )


def render_audit_pdf(report: AuditReport) -> bytes:
    """Render the daily NBA +CLV audit as a PDF via WeasyPrint."""
    import weasyprint

    return bytes(weasyprint.HTML(string=render_audit_html(report)).write_pdf())
