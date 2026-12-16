"""Research-only NBA daily +CLV scanner and graded audit.

Graded only — prices nothing, sets no gate, places no bet. Identifies pre-tip
NBA spread and total spots where execution books (DraftKings / BetMGM) beat
sharp consensus (Circa / LowVig / BetOnline) or ride clean open-to-now steam
without paying worse than sharp, then grades saved daily snapshots against
ESPN finals and actual closing sharp lines.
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
from pathlib import Path

from nba_engine.audit import ledger
from nba_engine.data import boxes, capture
from nba_engine.data.capture import QuoteRow
from nba_engine.data.oddsapi import parse_utc
from nba_engine.schemas import GameResult

SHARP_BOOKS: tuple[str, ...] = ("circasports", "lowvig", "betonlineag")
FALLBACK_BOOKS: tuple[str, ...] = ("fanduel", "williamhill_us", "betrivers")
EXEC_BOOKS: tuple[str, ...] = ("draftkings", "betmgm")
ELIGIBLE_MARKETS: tuple[str, ...] = ("game_ats", "game_total")

MIN_ATS_EDGE = 1.0  # pts better than sharp consensus (78% close +CLV in 2026-27)
MIN_TOTAL_EDGE = 0.5  # pts better than sharp consensus
MIN_TOTAL_STEAM = 1.0  # open->now steam toward side, still priced >= sharp
MAX_JUICE = -125.0
MAX_QUOTE_SKEW_SEC = 1800.0  # ignore exec quotes >30m out of sync with sharp quotes
CLOSE_WINDOW_SEC = 3600.0  # only count pre-tip quotes within 60m of tip as closes


def _payout(american: float) -> float:
    return american / 100.0 if american > 0 else 100.0 / (-american)


def _line_edge(market: str, side: str, exec_line: float, ref_line: float) -> float:
    """Points better ``exec_line`` is than ``ref_line`` for ``(market, side)``."""
    if market == "game_total" and side == "over":
        return ref_line - exec_line
    return exec_line - ref_line


def _steam_pts(market: str, side: str, open_line: float, cur_line: float) -> float:
    """Open->now movement in points toward ``(market, side)``."""
    if market == "game_total" and side == "over":
        return cur_line - open_line
    return open_line - cur_line


def _fmt_line(market: str, side: str, line: float) -> str:
    if market == "game_ats":
        return f"{line:+g}"
    return f"{side.title()} {line:g}"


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
    trigger: str
    score: float
    blurb: str


@dataclass(frozen=True)
class ScanReport:
    slate_date: str
    games: int
    picks: tuple[ClvPick, ...]
    notes: tuple[str, ...]

    @property
    def subject(self) -> str:
        if not self.picks:
            return f"NBA research +CLV scan {self.slate_date}: no qualifying spots"
        top = " · ".join(f"{p.label} ({p.edge_pts:+.1f}pt)" for p in self.picks[:3])
        return f"NBA research +CLV scan {self.slate_date}: {len(self.picks)} spot(s) — {top}"


@dataclass(frozen=True)
class GradedPick:
    pick: ClvPick
    outcome: str  # win | loss | push | ungraded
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
    ats_summary: AuditSummary
    total_summary: AuditSummary

    @property
    def subject(self) -> str:
        y = self.yesterday_summary
        s = self.season_summary
        return (
            f"NBA research +CLV audit {self.as_of}: "
            f"day {y.wins}-{y.losses} ({y.units:+.2f}u); "
            f"season {s.wins}-{s.losses} ({s.units:+.2f}u, {100 * s.roi:+.1f}%)"
        )


def _consensus_by_key(
    quotes: Mapping[tuple[str, str, str, str], QuoteRow],
) -> dict[tuple[str, str, str], tuple[float, tuple[str, ...], bool]]:
    """Median sharp line per ``(event_id, market, side)`` from a ``(eid, mkt, side, book)`` map."""
    by_key: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for (eid, mkt, side, bk), q in quotes.items():
        if q.line is None:
            continue
        by_key[(eid, mkt, side)][bk] = q.line
    out: dict[tuple[str, str, str], tuple[float, tuple[str, ...], bool]] = {}
    for k, bm in by_key.items():
        sh_bks = tuple(b for b in SHARP_BOOKS if b in bm)
        if len(sh_bks) >= 2:
            out[k] = (statistics.median(bm[b] for b in sh_bks), sh_bks, False)
            continue
        if len(sh_bks) == 1:
            fb_bks = tuple(b for b in FALLBACK_BOOKS if b in bm)
            use = sh_bks + fb_bks
            out[k] = (statistics.median(bm[b] for b in use), use, bool(fb_bks))
            continue
        fb_bks = tuple(b for b in FALLBACK_BOOKS if b in bm)
        if len(fb_bks) >= 2:
            out[k] = (statistics.median(bm[b] for b in fb_bks), fb_bks, True)
    return out


def _first_and_last(
    rows: Iterable[QuoteRow],
    *,
    tips_by_event: Mapping[str, str] | None = None,
) -> tuple[
    dict[tuple[str, str, str, str], QuoteRow],
    dict[tuple[str, str, str, str], QuoteRow],
    dict[str, str],
]:
    """Earliest and latest pre-tip quote per ``(event_id, market, side, book)`` plus matchup map."""
    first: dict[tuple[str, str, str, str], QuoteRow] = {}
    last: dict[tuple[str, str, str, str], QuoteRow] = {}
    matchups: dict[str, str] = {}
    for q in sorted(rows, key=lambda r: r.captured_at):
        if q.market not in ELIGIBLE_MARKETS or q.line is None:
            continue
        if tips_by_event:
            tip = tips_by_event.get(q.event_id, "")
            if tip and q.captured_at >= tip:
                continue
        matchups[q.event_id] = q.matchup
        key = (q.event_id, q.market, q.side, q.book)
        if key not in first:
            first[key] = q
        last[key] = q
    return first, last, matchups


def _quotes_in_sync(a_ts: str, b_ts: str) -> bool:
    ta, tb = parse_utc(a_ts), parse_utc(b_ts)
    if ta is None or tb is None:
        return True
    return abs((ta - tb).total_seconds()) <= MAX_QUOTE_SKEW_SEC


def _blurb(
    *,
    market: str,
    book: str,
    line_str: str,
    american: float,
    sharp_line: float,
    sharp_books: tuple[str, ...],
    edge_pts: float,
    open_line: float | None,
    steam_pts: float | None,
    trigger: str,
) -> str:
    bks = "/".join(sharp_books)
    steam_part = ""
    if open_line is not None and steam_pts is not None and abs(steam_pts) >= 0.5:
        direction = "toward" if steam_pts > 0 else "against"
        steam_part = f" Open→now moved {abs(steam_pts):g} pt {direction} this side (open {open_line:g})."
    if market == "game_ats":
        return (
            f"{book.title()} offers {line_str} ({american:+.0f}), {edge_pts:+.1f} pt better than "
            f"sharp consensus {sharp_line:+g} ({bks}).{steam_part} "
            f"NBA ATS >= +1.0 pt vs sharp closed +CLV 78% of the time in 2026-27."
        )
    if trigger == "steam":
        return (
            f"{book.title()} still has {line_str} ({american:+.0f}) at sharp consensus {sharp_line:g} "
            f"({bks}) after {steam_pts:+.1f} pt open→now steam.{steam_part} "
            f"Verify late injury/pace news before tip."
        )
    return (
        f"{book.title()} offers {line_str} ({american:+.0f}), {edge_pts:+.1f} pt better than "
        f"sharp consensus {sharp_line:g} ({bks}).{steam_part} "
        f"Verify late injury/pace news before tip."
    )


def scan_day(
    day: str,
    rows: Sequence[QuoteRow],
    *,
    tips_by_event: Mapping[str, str] | None = None,
    now_utc: str | None = None,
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

    candidates: dict[tuple[str, str], ClvPick] = {}
    for (eid, mkt, side), (sh_line, sh_bks, used_fb) in cur_cons.items():
        open_info = open_cons.get((eid, mkt, side))
        open_line = open_info[0] if open_info is not None else None
        matchup = matchups.get(eid, eid)
        away, _, home = matchup.partition(" @ ")
        sharp_ts = max(last[(eid, mkt, side, b)].captured_at for b in sh_bks)

        best_exec: tuple[str, float, float, float] | None = None
        for eb in EXEC_BOOKS:
            q = last.get((eid, mkt, side, eb))
            if q is None or q.line is None or q.american < MAX_JUICE:
                continue
            if not _quotes_in_sync(q.captured_at, sharp_ts):
                continue
            edge = _line_edge(mkt, side, q.line, sh_line)
            if best_exec is None or (edge, q.american) > (best_exec[3], best_exec[2]):
                best_exec = (eb, q.line, q.american, edge)

        if best_exec is None:
            continue
        eb, eln, eam, edge = best_exec
        if edge < 0.0:
            continue
        steam = _steam_pts(mkt, side, open_line, eln) if open_line is not None else None

        trigger = ""
        if mkt == "game_ats":
            if edge >= MIN_ATS_EDGE:
                trigger = "sharp_edge"
            else:
                continue
        else:
            if edge >= MIN_TOTAL_EDGE:
                trigger = "sharp_edge"
            elif steam is not None and steam >= MIN_TOTAL_STEAM and edge >= 0.0:
                trigger = "steam"
            else:
                continue

        if mkt == "game_ats":
            if side in (away, home):
                team = side
            else:
                team = away if side == "away" else home
            label = f"{team} {eln:+g}"
            line_str = f"{eln:+g}"
        else:
            label = f"{matchup} {side.title()} {eln:g}"
            line_str = f"{side.title()} {eln:g}"

        # Rank ATS >= +1 pt ahead of +0.5 pt Totals; reward larger sharp edge + favorable steam.
        mkt_bonus = 2.0 if mkt == "game_ats" else 0.5
        steam_bonus = max(0.0, steam or 0.0) * 0.5
        vig_penalty = max(0.0, (-110.0 - eam) / 20.0)
        score = edge * 3.0 + mkt_bonus + steam_bonus - vig_penalty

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
            blurb=_blurb(
                market=mkt,
                book=eb,
                line_str=line_str,
                american=eam,
                sharp_line=sh_line,
                sharp_books=sh_bks,
                edge_pts=edge,
                open_line=open_line,
                steam_pts=steam,
                trigger=trigger,
            ),
        )
        prev = candidates.get((eid, mkt))
        if prev is None or pick.score > prev.score:
            candidates[(eid, mkt)] = pick

    picks = tuple(sorted(candidates.values(), key=lambda p: (-p.score, p.matchup, p.market)))
    notes = (
        "Research only — graded only, no live bet placed. Changes no price, gate, or buy.",
        f"ATS requires DK/BetMGM >= +{MIN_ATS_EDGE:g} pt vs sharp ({'/'.join(SHARP_BOOKS)}); "
        f"Totals require >= +{MIN_TOTAL_EDGE:g} pt vs sharp or >= +{MIN_TOTAL_STEAM:g} pt "
        f"open->now steam still priced >= sharp; max juice {MAX_JUICE:.0f}.",
        "Always check late NBA injury/lineup reports before tipoff.",
    )
    return ScanReport(slate_date=day, games=len(matchups), picks=picks, notes=notes)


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
        )
        for p in raw.get("picks", [])
    )
    return ScanReport(
        slate_date=raw["slate_date"],
        games=int(raw.get("games", 0)),
        picks=picks,
        notes=tuple(raw.get("notes", [])),
    )


def render_scan_text(report: ScanReport) -> str:
    lines = [
        f"NBA research +CLV scan — {report.slate_date} ({report.games} games on board)",
        "",
    ]
    for n in report.notes:
        lines.append(f"  * {n}")
    lines.append("")
    if not report.picks:
        lines.append("No NBA spreads or totals cleared the pre-tip +CLV bar today.")
        return "\n".join(lines) + "\n"
    for i, p in enumerate(report.picks, 1):
        steam_bit = f" | steam {p.steam_pts:+.1f}pt" if p.steam_pts is not None else ""
        sh_str = f"{p.sharp_line:+g}" if p.market == "game_ats" else f"{p.sharp_line:g}"
        lines.append(
            f"{i}. [{p.market.upper()}] {p.label} ({p.book} {p.american:+.0f}) "
            f"| sharp {sh_str} | edge {p.edge_pts:+.1f}pt{steam_bit}"
        )
        lines.append(f"   {p.blurb}")
    return "\n".join(lines) + "\n"


def render_scan_html(report: ScanReport) -> str:
    rows_html = []
    for p in report.picks:
        steam = f"{p.steam_pts:+.1f} pt" if p.steam_pts is not None else "—"
        sh_str = f"{p.sharp_line:+g}" if p.market == "game_ats" else f"{p.sharp_line:g}"
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(p.matchup)}</td>"
            f"<td>{html.escape(p.market)}</td>"
            f"<td><b>{html.escape(p.label)}</b> ({html.escape(p.book)} {p.american:+.0f})</td>"
            f"<td>{sh_str}</td>"
            f"<td><b>{p.edge_pts:+.1f} pt</b></td>"
            f"<td>{steam}</td>"
            f"<td>{html.escape(p.blurb)}</td>"
            "</tr>"
        )
    table = (
        "<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;font-size:13px'>"
        "<tr><th>Game</th><th>Market</th><th>Execution</th><th>Sharp</th>"
        "<th>Edge</th><th>Steam</th><th>Read</th></tr>"
        + "".join(rows_html)
        + "</table>"
        if rows_html
        else "<p>No NBA spreads or totals cleared the pre-tip +CLV bar today.</p>"
    )
    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in report.notes)
    return (
        "<html><body style='font-family:sans-serif'>"
        f"<h2>NBA Research +CLV Scan — {html.escape(report.slate_date)} ({report.games} games)</h2>"
        f"<ul>{notes_html}</ul>"
        f"{table}"
        "</body></html>"
    )


def _grade_pick(
    pick: ClvPick,
    finals: Mapping[str, GameResult],
    close_cons: Mapping[tuple[str, str, str], tuple[float, tuple[str, ...], bool]],
) -> GradedPick:
    g = finals.get(pick.matchup)
    if g is None or not g.is_final:
        return GradedPick(pick, "ungraded", None, None, None, "pending")
    close_info = close_cons.get((pick.event_id, pick.market, pick.side))
    close_line = close_info[0] if close_info is not None else None
    real_clv = (
        round(_line_edge(pick.market, pick.side, pick.line, close_line), 2)
        if close_line is not None
        else None
    )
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
    """Grade all saved NBA +CLV pick snapshots up to ``as_of`` against finals and closing sharp lines."""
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
        timely_q: dict[tuple[str, str, str, str], QuoteRow] = {}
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
        ats_summary=_summarize("ATS", [g for g in all_graded if g.pick.market == "game_ats"]),
        total_summary=_summarize("Totals", [g for g in all_graded if g.pick.market == "game_total"]),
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
        f"NBA research +CLV audit — through {report.as_of}",
        "Graded only (paper research): flat 1u at recorded DK/BetMGM card price.",
        "",
        _fmt_summary(report.yesterday_summary),
        _fmt_summary(report.season_summary),
        _fmt_summary(report.ats_summary),
        _fmt_summary(report.total_summary),
        "",
        f"== Yesterday's picks ({report.yesterday}) ==",
    ]
    if not report.yesterday_picks:
        lines.append("  No qualifying +CLV picks were recorded yesterday.")
    else:
        for g in report.yesterday_picks:
            pnl_s = f"{g.pnl:+.2f}u" if g.pnl is not None else "n/a"
            clv_s = f"{g.realised_clv_pts:+.1f}pt" if g.realised_clv_pts is not None else "n/a"
            lines.append(
                f"  [{g.outcome.upper():8s}] {g.pick.label} ({g.pick.book} {g.pick.american:+.0f}) "
                f"| {g.final_score} | {pnl_s} | close CLV {clv_s}"
            )
    return "\n".join(lines) + "\n"


def render_audit_html(report: AuditReport) -> str:
    summary_rows = "".join(
        f"<tr><td><b>{html.escape(s.label)}</b></td>"
        f"<td>{s.wins}-{s.losses}-{s.pushes}</td>"
        f"<td>{s.units:+.2f}u</td>"
        f"<td>{100 * s.roi:+.1f}%</td>"
        f"<td>{s.clv_beat}/{s.clv_n} ({(100.0 * s.clv_beat / s.clv_n) if s.clv_n else 0.0:.0f}%, avg {s.avg_clv_pts:+.2f}pt)</td></tr>"
        for s in (
            report.yesterday_summary,
            report.season_summary,
            report.ats_summary,
            report.total_summary,
        )
    )
    pick_rows = "".join(
        f"<tr><td><b>{html.escape(g.outcome.upper())}</b></td>"
        f"<td>{html.escape(g.pick.label)} ({html.escape(g.pick.book)} {g.pick.american:+.0f})</td>"
        f"<td>{html.escape(g.final_score)}</td>"
        f"<td>{f'{g.pnl:+.2f}u' if g.pnl is not None else 'n/a'}</td>"
        f"<td>{f'{g.realised_clv_pts:+.1f}pt' if g.realised_clv_pts is not None else 'n/a'}</td></tr>"
        for g in report.yesterday_picks
    )
    picks_tbl = (
        "<h3>Yesterday's Picks</h3>"
        "<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;font-size:13px'>"
        "<tr><th>Result</th><th>Pick</th><th>Final</th><th>PnL</th><th>Close CLV</th></tr>"
        + pick_rows
        + "</table>"
        if pick_rows
        else "<p>No qualifying +CLV picks were recorded yesterday.</p>"
    )
    return (
        "<html><body style='font-family:sans-serif'>"
        f"<h2>NBA Research +CLV Audit — through {html.escape(report.as_of)}</h2>"
        "<p><i>Graded only (paper research): flat 1u at recorded DK/BetMGM card price.</i></p>"
        "<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;font-size:13px'>"
        "<tr><th>Cut</th><th>W-L-P</th><th>Units</th><th>ROI</th><th>Realised +CLV</th></tr>"
        f"{summary_rows}</table>"
        f"{picks_tbl}"
        "</body></html>"
    )
