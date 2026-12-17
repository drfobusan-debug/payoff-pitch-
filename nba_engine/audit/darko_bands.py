"""Graded-only DARKO star-out total watch and season audit (paper research only).

Splits DARKO offense vs. defense (``O-DPM`` vs. ``D-DPM``) on pre-tip injury
transitions and checks whether DraftKings or BetMGM sits stale (``>= 0.5`` pts
better than consensus) at alert/card time:

* Offensive star Out (``est_total_drop = (O-DPM - D-DPM) * x_minutes / 48 >= 1.0``)
  -> **Under**.
* Defensive anchor Out (``D-DPM >= 1.0``, ``D-DPM > O-DPM``, ``x_minutes >= 22``)
  -> **Over**.

Nothing in this module prices, gates, tiers, or buys a bet.
"""

from __future__ import annotations

import csv
import gzip
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date as Date
from datetime import datetime
from pathlib import Path

from engine_common.bands import CALL_SE, MIN_N, BandRead
from engine_common.promotion import close_roi
from nba_engine.audit.ledger import LedgerRow
from nba_engine.data import darko
from nba_engine.data.darko import DarkoPlayer
from nba_engine.data.oddsapi import parse_utc
from nba_engine.output.context import GameContext

MIN_TOTAL_DROP = 1.0
DEF_ANCHOR_MIN_DDPM = 1.0
DEF_ANCHOR_MIN_XMIN = 22.0
STALE_GAP_PTS = 0.5
EXEC_BOOKS = ("draftkings", "betmgm")
ALERT_WINDOW_POST_S = 1800
DARKO_LOOKBACK_DAYS = 14

_ALERT_RE = re.compile(r"^([A-Z]{2,4})\s+(.+?):\s+(.*?)\s*->\s*(.*?)$")
_OUT_STATUSES = {"out"}
_GTD_STATUSES = {"doubtful", "questionable", "day-to-day", "gtd"}


@dataclass(frozen=True)
class SteamBuybackPlay:
    """Graded-only steamed total alt-line buy-back (>= open or +1 possession past open)."""

    event_id: str
    matchup: str
    tip_utc: str
    side: str  # "under" | "over"
    open_line: float
    curr_line: float
    move_pts: float
    at_open_book: str | None
    at_open_line: float | None
    at_open_american: float | None
    plus1p_book: str | None
    plus1p_line: float | None
    plus1p_american: float | None


def _open_csv(fp: Path):
    if fp.suffix == ".gz":
        return gzip.open(fp, "rt", newline="", encoding="utf-8")
    return fp.open("r", newline="", encoding="utf-8")


@dataclass(frozen=True)
class PosClvPlay:
    """One live +CLV / stale-book play on today's NBA slate (ML, ATS, or Total)."""

    event_id: str
    matchup: str
    market: str  # "ML" | "ATS" | "Total"
    selection: str
    book: str
    line: float | None
    american: float
    detail: str
    kind: str  # "stale_line" | "stale_ev" | "steam"


@dataclass(frozen=True)
class TeamDarkoMetrics:
    """Minutes-weighted team DARKO rotation summary (point-in-time <= slate day)."""

    team: str
    net_dpm: float
    o_dpm: float
    d_dpm: float
    x_pace: float
    top_player: str
    top_dpm: float


@dataclass(frozen=True)
class DarkoPick:
    """One game flagged on today's slate by the DARKO star-out total watch."""

    event_id: str
    matchup: str
    tip_utc: str
    team: str
    player: str
    status: str
    o_dpm: float
    d_dpm: float
    x_min: float
    est_total_drop: float
    side: str  # "under" | "over"
    consensus_total: float | None
    exec_book: str
    exec_line: float | None
    exec_american: float | None
    stale_gap: float | None
    tag: str  # "ACTIVE (stale)" | "WATCH (Out)" | "MONITOR (GTD)"


def est_total_drop(p: DarkoPlayer) -> float:
    """Expected game-total drop (points) when ``p`` sits: ``(O-DPM - D-DPM) * x_minutes / 48``."""
    return (p.o_dpm - p.d_dpm) * (p.x_minutes / 48.0)


def classify_player(p: DarkoPlayer) -> str | None:
    """Return ``"under"`` for an offensive star, ``"over"`` for a defensive anchor, else ``None``."""
    if est_total_drop(p) >= MIN_TOTAL_DROP:
        return "under"
    if (
        p.d_dpm >= DEF_ANCHOR_MIN_DDPM
        and p.d_dpm > p.o_dpm
        and p.x_minutes >= DEF_ANCHOR_MIN_XMIN
    ):
        return "over"
    return None


def _implied(american: float) -> float:
    return 100.0 / (american + 100.0) if american > 0 else (-american) / (-american + 100.0)


def _grade_total(total_pts: float, side: str, line: float, american: float) -> float | None:
    """Flat 1u PnL on a game total; returns ``None`` on a push."""
    diff = (line - total_pts) if side == "under" else (total_pts - line)
    if diff == 0:
        return None
    if diff > 0:
        return american / 100.0 if american > 0 else 100.0 / abs(american)
    return -1.0


@dataclass
class _TotSnap:
    ts: datetime
    lines: dict[str, float]  # book -> total line (from under rows)
    under_odds: dict[str, tuple[float, float]]  # book -> (line, american)
    over_odds: dict[str, tuple[float, float]]  # book -> (line, american)
    pairs: dict[tuple[str, float], tuple[float, float]]  # (book, line) -> (under_am, over_am)


def _read_day_total_snaps(
    data_dir: Path,
    day_str: str,
    tips: Mapping[str, datetime],
    wanted_events: set[str] | None = None,
) -> dict[str, list[_TotSnap]]:
    """Read strictly pre-tip ``game_total`` snapshots for ``day_str`` from ``prices/<day>/*.csv``."""
    pdir = data_dir / "prices" / day_str
    if not pdir.is_dir():
        return {}
    by_ev: dict[str, list[_TotSnap]] = defaultdict(list)
    for pf in sorted(pdir.glob("*.csv")):
        ev_snaps: dict[str, _TotSnap] = {}
        try:
            with pf.open(encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    mkt = r.get("market", "")
                    if mkt not in ("game_total", "alt_total"):
                        continue
                    eid = r.get("event_id", "")
                    if wanted_events is not None and eid not in wanted_events:
                        continue
                    ts = parse_utc(r.get("captured_at", ""))
                    if ts is None:
                        continue
                    tip = tips.get(eid)
                    if tip is not None and ts >= tip:
                        continue
                    try:
                        line = float(r["line"])
                        am = float(r["american"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    snap = ev_snaps.get(eid)
                    if snap is None:
                        snap = _TotSnap(ts=ts, lines={}, under_odds={}, over_odds={}, pairs={})
                        ev_snaps[eid] = snap
                    book = r.get("book", "")
                    side = r.get("side", "")
                    if side == "under":
                        if mkt == "game_total":
                            snap.lines[book] = line
                            snap.under_odds[book] = (line, am)
                        opp = r.get("opposite_american")
                        if opp:
                            try:
                                k = (book, line)
                                if mkt == "game_total" or k not in snap.pairs:
                                    snap.pairs[k] = (am, float(opp))
                            except ValueError:
                                pass
                    elif side == "over" and mkt == "game_total":
                        snap.over_odds[book] = (line, am)
        except OSError:
            continue
        for eid, snap in ev_snaps.items():
            if snap.lines:
                by_ev[eid].append(snap)
    for snaps in by_ev.values():
        snaps.sort(key=lambda s: s.ts)
    return by_ev


def _best_exec(snap: _TotSnap, side: str) -> tuple[str, float, float] | None:
    odds_map = snap.under_odds if side == "under" else snap.over_odds
    cands = [(bk, *odds_map[bk]) for bk in EXEC_BOOKS if bk in odds_map]
    if not cands:
        return None
    if side == "under":
        return max(cands, key=lambda x: (x[1], x[2]))
    return min(cands, key=lambda x: (x[1], -x[2]))


def _close_fair(snap: _TotSnap, side: str, line: float) -> float | None:
    probs: list[float] = []
    for (_, p_line), (u_am, o_am) in snap.pairs.items():
        if abs(p_line - line) >= 1e-6:
            continue
        pu, po = _implied(u_am), _implied(o_am)
        tot = pu + po
        if tot > 0:
            probs.append((pu / tot) if side == "under" else (po / tot))
    return statistics.median(probs) if probs else None


def _profit(american: float) -> float:
    am = float(american)
    return (100.0 / -am) if am < 0 else (am / 100.0)


def _novig_pair(am_a: float, am_b: float) -> tuple[float, float] | None:
    pa, pb = _implied(am_a), _implied(am_b)
    tot = pa + pb
    if tot <= 0:
        return None
    return pa / tot, pb / tot


def team_darko_metrics(
    data_dir: Path,
    day: Date,
    *,
    players: Sequence[DarkoPlayer] | None = None,
) -> dict[str, TeamDarkoMetrics]:
    """Compute minutes-weighted team DARKO metrics (O-DPM, D-DPM, Net DPM, Pace) <= ``day``."""
    dk_players = (
        list(players)
        if players is not None
        else darko.latest_snapshot_before(
            data_dir, day, max_lookback=DARKO_LOOKBACK_DAYS, inclusive=True
        )
    )
    if not dk_players:
        return {}
    by_team: dict[str, list[DarkoPlayer]] = defaultdict(list)
    for p in dk_players:
        if p.team and p.x_minutes > 0:
            by_team[p.team].append(p)
    out: dict[str, TeamDarkoMetrics] = {}
    for team, roster in by_team.items():
        rot = sorted(roster, key=lambda p: -p.x_minutes)[:9]
        rot = [p for p in rot if p.x_minutes >= 8.0] or rot
        tot_min = sum(p.x_minutes for p in rot)
        if tot_min <= 0:
            continue
        # Scale minutes-weighted per-player rating to 5 on-court players (team pts/100 poss).
        o_team = 5.0 * sum(p.o_dpm * p.x_minutes for p in rot) / tot_min
        d_team = 5.0 * sum(p.d_dpm * p.x_minutes for p in rot) / tot_min
        net_team = o_team + d_team
        pace_team = sum(p.x_pace * p.x_minutes for p in rot) / tot_min
        top = max(rot, key=lambda p: p.dpm)
        out[team] = TeamDarkoMetrics(
            team=team,
            net_dpm=round(net_team, 2),
            o_dpm=round(o_team, 2),
            d_dpm=round(d_team, 2),
            x_pace=round(pace_team, 1),
            top_player=top.player,
            top_dpm=round(top.dpm, 2),
        )
    return out


def daily_pos_clv(
    data_dir: Path,
    day: Date,
    rows: Sequence[LedgerRow],
    *,
    line_gap_min: float = STALE_GAP_PTS,
    steam_pts_min: float = 1.0,
    steam_prob_min: float = 0.015,
) -> list[PosClvPlay]:
    """Identify live +CLV / stale-book plays (ML, ATS, Total) on today's NBA slate.

    Compares DraftKings and BetMGM against median market consensus on the latest
    pre-tip board snapshot (and open-to-latest steam). Falls back to ``rows`` if
    no archived ``board_*.csv`` exists on disk.
    """
    by_ev_rows: dict[str, list[LedgerRow]] = defaultdict(list)
    tips: dict[str, datetime] = {}
    matchup_by_ev: dict[str, str] = {}
    for r in rows:
        by_ev_rows[r.event_id].append(r)
        matchup_by_ev[r.event_id] = r.matchup
        if r.event_id not in tips and r.tip_utc:
            t = parse_utc(r.tip_utc)
            if t is not None:
                tips[r.event_id] = t
    if not by_ev_rows:
        return []

    day_dir = data_dir / "prices" / day.isoformat()
    board_files = sorted(day_dir.glob("board_*.csv*")) if day_dir.exists() else []

    # Collect latest pre-tip quotes per event from archived board snapshots.
    last_snap: dict[str, dict[str, list[dict[str, str]]]] = {}
    for fp in board_files:
        per_ev: dict[str, list[dict[str, str]]] = defaultdict(list)
        try:
            with _open_csv(fp) as fh:
                for row in csv.DictReader(fh):
                    eid = row.get("event_id", "")
                    if eid not in by_ev_rows:
                        continue
                    mkt = row.get("market", "")
                    if mkt not in ("game_ml", "game_ats", "game_total"):
                        continue
                    cap_ts = parse_utc(row.get("captured_at", ""))
                    tip = tips.get(eid)
                    if cap_ts is not None and tip is not None and cap_ts >= tip:
                        continue
                    per_ev[eid].append(row)
        except OSError:
            continue
        for eid, ev_q in per_ev.items():
            by_m: dict[str, list[dict[str, str]]] = defaultdict(list)
            for q in ev_q:
                by_m[q["market"]].append(q)
            last_snap[eid] = by_m

    plays: list[PosClvPlay] = []

    def _book_label(book: str) -> str:
        return {"draftkings": "DraftKings", "betmgm": "BetMGM"}.get(book, book)

    def _median_novig(
        q_list: list[dict[str, str]],
        side_a: str,
        side_b: str,
        *,
        line: float | None = None,
        opposite_sign: bool = False,
        allowed_books: set[str] | None = None,
    ) -> tuple[float, float] | None:
        by_book: dict[str, dict[str, float]] = defaultdict(dict)
        for q in q_list:
            bk = q["book"]
            if allowed_books is not None and bk not in allowed_books:
                continue
            sd = q["side"]
            if sd not in (side_a, side_b):
                continue
            if line is not None:
                try:
                    ql = float(q["line"])
                except (ValueError, TypeError):
                    continue
                expected = (-line if (opposite_sign and sd == side_b) else line)
                if ql != expected:
                    continue
            try:
                am = float(q["american"])
            except (ValueError, TypeError):
                continue
            by_book[bk][sd] = am
        probs_a: list[float] = []
        for sides in by_book.values():
            if side_a in sides and side_b in sides:
                nv = _novig_pair(sides[side_a], sides[side_b])
                if nv is not None:
                    probs_a.append(nv[0])
        if len(probs_a) < 2:
            return None
        pa = statistics.median(probs_a)
        return pa, 1.0 - pa

    for eid, ev_rows in by_ev_rows.items():
        matchup = matchup_by_ev[eid]
        away, _, home = matchup.partition(" @ ")
        cur = last_snap.get(eid)

        if cur is not None:
            # --- 1. TOTAL ---
            tot_q = cur.get("game_total", [])
            if tot_q:
                book_tot_lines: dict[str, float] = {}
                exec_tot: dict[tuple[str, str], tuple[float, float]] = {}
                for q in tot_q:
                    try:
                        ln, am = float(q["line"]), float(q["american"])
                    except (ValueError, TypeError):
                        continue
                    book_tot_lines[q["book"]] = ln
                    if q["book"] in EXEC_BOOKS:
                        exec_tot[(q["book"], q["side"].lower())] = (ln, am)
                if book_tot_lines:
                    cons_tot = statistics.median(book_tot_lines.values())
                    u_cands = [(bk, ln, am) for (bk, sd), (ln, am) in exec_tot.items() if sd == "under"]
                    o_cands = [(bk, ln, am) for (bk, sd), (ln, am) in exec_tot.items() if sd == "over"]
                    u_gap = (max(c[1] for c in u_cands) - cons_tot) if u_cands else -99.0
                    o_gap = (cons_tot - min(c[1] for c in o_cands)) if o_cands else -99.0
                    straddle_tot = (
                        u_gap >= line_gap_min
                        and o_gap >= line_gap_min
                        and max(u_gap, o_gap) < 1.0
                    )
                    for side, cands in (("under", u_cands), ("over", o_cands)):
                        if not cands:
                            continue
                        if side == "under":
                            best_bk, best_ln, best_am = max(cands, key=lambda x: (x[1], x[2]))
                            gap = best_ln - cons_tot
                        else:
                            best_bk, best_ln, best_am = min(cands, key=lambda x: (x[1], -x[2]))
                            gap = cons_tot - best_ln
                        best_ev_cand: tuple[float, str, float, float] | None = None
                        for bk, ln, am in cands:
                            nv = _median_novig(tot_q, "over", "under", line=ln)
                            fair_p = (nv[1] if side == "under" else nv[0]) if nv is not None else None
                            if fair_p is None:
                                continue
                            ev = fair_p * _profit(am) - (1.0 - fair_p)
                            if ev > 0.0 and (best_ev_cand is None or ev > best_ev_cand[0]):
                                best_ev_cand = (ev, bk, ln, am)
                        if gap >= line_gap_min and not straddle_tot:
                            plays.append(
                                PosClvPlay(
                                    event_id=eid,
                                    matchup=matchup,
                                    market="Total",
                                    selection=f"{side.title()} {best_ln:g}",
                                    book=_book_label(best_bk),
                                    line=best_ln,
                                    american=best_am,
                                    detail=f"+{gap:.1f} pt vs {cons_tot:g} consensus",
                                    kind="stale_line",
                                )
                            )
                        elif best_ev_cand is not None:
                            ev, ev_bk, ev_ln, ev_am = best_ev_cand
                            plays.append(
                                PosClvPlay(
                                    event_id=eid,
                                    matchup=matchup,
                                    market="Total",
                                    selection=f"{side.title()} {ev_ln:g}",
                                    book=_book_label(ev_bk),
                                    line=ev_ln,
                                    american=ev_am,
                                    detail=f"stale +{ev * 100:.1f}% EV vs consensus",
                                    kind="stale_ev",
                                )
                            )

            # --- 2. ATS (SPREAD) ---
            ats_q = cur.get("game_ats", [])
            if ats_q and away and home:
                home_lines: dict[str, float] = {}
                exec_ats: dict[tuple[str, str], tuple[float, float]] = {}
                for q in ats_q:
                    try:
                        ln, am = float(q["line"]), float(q["american"])
                    except (ValueError, TypeError):
                        continue
                    if q["side"] == home:
                        home_lines[q["book"]] = ln
                    if q["book"] in EXEC_BOOKS:
                        exec_ats[(q["book"], q["side"])] = (ln, am)
                if home_lines:
                    cons_home = statistics.median(home_lines.values())
                    h_cands = [(bk, ln, am) for (bk, sd), (ln, am) in exec_ats.items() if sd == home]
                    a_cands = [(bk, ln, am) for (bk, sd), (ln, am) in exec_ats.items() if sd == away]
                    h_gap = (max(c[1] for c in h_cands) - cons_home) if h_cands else -99.0
                    a_gap = (max(c[1] for c in a_cands) - (-cons_home)) if a_cands else -99.0
                    straddle_ats = (
                        h_gap >= line_gap_min
                        and a_gap >= line_gap_min
                        and max(h_gap, a_gap) < 1.0
                    )
                    for team, cons_line, cands in (
                        (home, cons_home, h_cands),
                        (away, -cons_home, a_cands),
                    ):
                        if not cands:
                            continue
                        best_bk, best_ln, best_am = max(cands, key=lambda x: (x[1], x[2]))
                        gap = best_ln - cons_line
                        opp_team = away if team == home else home
                        best_ev_cand: tuple[float, str, float, float] | None = None
                        for bk, ln, am in cands:
                            nv = _median_novig(
                                ats_q, team, opp_team, line=ln, opposite_sign=True
                            )
                            if nv is None:
                                continue
                            ev = nv[0] * _profit(am) - (1.0 - nv[0])
                            if ev > 0.0 and (best_ev_cand is None or ev > best_ev_cand[0]):
                                best_ev_cand = (ev, bk, ln, am)
                        if gap >= line_gap_min and not straddle_ats:
                            plays.append(
                                PosClvPlay(
                                    event_id=eid,
                                    matchup=matchup,
                                    market="ATS",
                                    selection=f"{team} {best_ln:+g}",
                                    book=_book_label(best_bk),
                                    line=best_ln,
                                    american=best_am,
                                    detail=f"+{gap:.1f} pt vs {cons_line:+g} consensus",
                                    kind="stale_line",
                                )
                            )
                        elif best_ev_cand is not None:
                            ev, ev_bk, ev_ln, ev_am = best_ev_cand
                            plays.append(
                                PosClvPlay(
                                    event_id=eid,
                                    matchup=matchup,
                                    market="ATS",
                                    selection=f"{team} {ev_ln:+g}",
                                    book=_book_label(ev_bk),
                                    line=ev_ln,
                                    american=ev_am,
                                    detail=f"stale +{ev * 100:.1f}% EV vs consensus",
                                    kind="stale_ev",
                                )
                            )

            # --- 3. MONEYLINE ---
            ml_q = cur.get("game_ml", [])
            if ml_q and away and home:
                nv_now = _median_novig(ml_q, home, away)
                if nv_now is not None:
                    for team, fair_p in ((home, nv_now[0]), (away, nv_now[1])):
                        cands = [
                            (q["book"], float(q["american"]))
                            for q in ml_q
                            if q["book"] in EXEC_BOOKS and q["side"] == team
                        ]
                        if not cands:
                            continue
                        best_bk, best_am = max(cands, key=lambda x: x[1])
                        ev = fair_p * _profit(best_am) - (1.0 - fair_p)
                        if ev > 0.0:
                            plays.append(
                                PosClvPlay(
                                    event_id=eid,
                                    matchup=matchup,
                                    market="ML",
                                    selection=f"{team} ML",
                                    book=_book_label(best_bk),
                                    line=None,
                                    american=best_am,
                                    detail=f"stale +{ev * 100:.1f}% EV vs consensus",
                                    kind="stale_ev",
                                )
                            )
        else:
            # Fallback when no board_*.csv exists on disk: evaluate LedgerRow fair vs american.
            for r in ev_rows:
                if r.market not in ("game_ml", "game_ats", "game_total"):
                    continue
                if r.book not in EXEC_BOOKS or r.fair is None:
                    continue
                ev = r.fair * _profit(r.american) - (1.0 - r.fair)
                if ev > 0.0:
                    mkt_label = {"game_ml": "ML", "game_ats": "ATS", "game_total": "Total"}[r.market]
                    sel = (
                        f"{r.side.title()} {r.line:g}"
                        if r.market == "game_total" and r.line is not None
                        else (f"{r.side} {r.line:+g}" if r.line is not None else f"{r.side} ML")
                    )
                    plays.append(
                        PosClvPlay(
                            event_id=eid,
                            matchup=matchup,
                            market=mkt_label,
                            selection=sel,
                            book=_book_label(r.book),
                            line=r.line,
                            american=r.american,
                            detail=f"stale +{ev * 100:.1f}% EV vs consensus",
                            kind="stale_ev",
                        )
                    )

    rank = {"stale_line": 0, "stale_ev": 1, "steam": 2}
    plays.sort(key=lambda p: (rank.get(p.kind, 9), p.matchup, p.market))
    return plays


def _has_snapshots(data_dir: Path) -> bool:
    d = darko.darko_dir(data_dir)
    return d.is_dir() and any(d.glob("*.csv.gz"))


def daily_picks(
    data_dir: Path,
    day: Date,
    rows: Sequence[LedgerRow],
    context_map: Mapping[str, GameContext],
    *,
    players: Sequence[DarkoPlayer] | None = None,
) -> list[DarkoPick]:
    """Identify today's DARKO star-out total watch games and check for stale DK/BetMGM totals."""
    dk_players = (
        list(players)
        if players is not None
        else darko.latest_snapshot_before(data_dir, day, max_lookback=DARKO_LOOKBACK_DAYS, inclusive=True)
    )
    if not dk_players:
        return []
    by_team, by_name = darko.index_players(dk_players)

    by_ev_rows: dict[str, list[LedgerRow]] = defaultdict(list)
    tips: dict[str, datetime] = {}
    for r in rows:
        by_ev_rows[r.event_id].append(r)
        if r.event_id not in tips and r.tip_utc:
            t = parse_utc(r.tip_utc)
            if t is not None:
                tips[r.event_id] = t

    snaps_by_ev = _read_day_total_snaps(data_dir, day.isoformat(), tips, set(by_ev_rows))
    picks: list[DarkoPick] = []

    for eid, ev_rows in by_ev_rows.items():
        ctx = context_map.get(eid)
        if ctx is None or not ctx.injuries:
            continue
        first = ev_rows[0]
        latest_snap = snaps_by_ev.get(eid, [None])[-1]
        cons_tot = (
            statistics.median(latest_snap.lines.values())
            if latest_snap is not None and latest_snap.lines
            else None
        )
        if cons_tot is None:
            tot_rows = [
                r
                for r in ev_rows
                if r.market == "game_total" and r.side == "under" and r.line is not None
            ]
            if tot_rows:
                main_u = min(tot_rows, key=lambda r: abs((r.fair or 0.5) - 0.5))
                cons_tot = main_u.line

        seen_players: set[str] = set()
        for inj in ctx.injuries:
            st_low = inj.status.strip().lower()
            if st_low not in _OUT_STATUSES and st_low not in _GTD_STATUSES:
                continue
            key = darko.normalize_injury_name(inj.player)
            if key in seen_players:
                continue
            player = darko.lookup_player(inj.player, inj.team, by_team, by_name)
            if player is None:
                continue
            side = classify_player(player)
            if side is None:
                continue
            seen_players.add(key)

            exec_book, exec_line, exec_am = "", None, None
            if latest_snap is not None:
                best = _best_exec(latest_snap, side)
                if best is not None:
                    exec_book, exec_line, exec_am = best
            elif cons_tot is not None:
                side_rows = [
                    r
                    for r in ev_rows
                    if r.market == "game_total"
                    and r.side == side
                    and r.book in EXEC_BOOKS
                    and r.line is not None
                    and r.american is not None
                ]
                if side_rows:
                    best_r = (
                        max(side_rows, key=lambda r: (r.line or 0.0, r.american or -9999.0))
                        if side == "under"
                        else min(side_rows, key=lambda r: (r.line or 999.0, -(r.american or -9999.0)))
                    )
                    exec_book, exec_line, exec_am = best_r.book, best_r.line, best_r.american

            stale_gap: float | None = None
            if cons_tot is not None and exec_line is not None:
                stale_gap = (exec_line - cons_tot) if side == "under" else (cons_tot - exec_line)

            is_out = st_low in _OUT_STATUSES
            if is_out and stale_gap is not None and stale_gap >= STALE_GAP_PTS:
                tag = "ACTIVE (stale)"
            elif is_out:
                tag = "WATCH (Out)"
            else:
                tag = "MONITOR (GTD)"

            picks.append(
                DarkoPick(
                    event_id=eid,
                    matchup=first.matchup,
                    tip_utc=first.tip_utc,
                    team=inj.team,
                    player=inj.player,
                    status=inj.status,
                    o_dpm=player.o_dpm,
                    d_dpm=player.d_dpm,
                    x_min=player.x_minutes,
                    est_total_drop=est_total_drop(player),
                    side=side,
                    consensus_total=cons_tot,
                    exec_book=exec_book,
                    exec_line=exec_line,
                    exec_american=exec_am,
                    stale_gap=stale_gap,
                    tag=tag,
                )
            )

    order = {"ACTIVE (stale)": 0, "WATCH (Out)": 1, "MONITOR (GTD)": 2}
    picks.sort(key=lambda p: (order.get(p.tag, 9), -abs(p.est_total_drop), p.tip_utc, p.matchup))
    return picks


def read_bands(data_dir: Path, graded_rows: Iterable[LedgerRow]) -> list[BandRead]:
    """Replay archived pre-tip ``-> Out`` alerts with point-in-time DARKO into graded-only ``BandRead``s."""
    if not _has_snapshots(data_dir):
        return []

    tips_by_day: dict[str, dict[str, datetime]] = defaultdict(dict)
    scores: dict[tuple[str, str], float] = {}
    for r in graded_rows:
        if r.tip_utc and r.event_id not in tips_by_day[r.slate_date]:
            t = parse_utc(r.tip_utc)
            if t is not None:
                tips_by_day[r.slate_date][r.event_id] = t
        if (
            (r.slate_date, r.event_id) not in scores
            and r.away_score is not None
            and r.home_score is not None
        ):
            scores[(r.slate_date, r.event_id)] = float(r.away_score + r.home_score)

    bands = {
        "off_stale": BandRead(
            f"darko_off_star_under_stale: est drop >= {MIN_TOTAL_DROP:g}p Out + stale DK/MGM (>= {STALE_GAP_PTS:g}p) -> Under"
        ),
        "off_all": BandRead(
            f"darko_off_star_under_all: est drop >= {MIN_TOTAL_DROP:g}p Out (all) -> Under"
        ),
        "def_stale": BandRead(
            f"darko_def_anchor_over_stale: D-DPM >= {DEF_ANCHOR_MIN_DDPM:g} Out + stale DK/MGM (>= {STALE_GAP_PTS:g}p) -> Over"
        ),
        "def_all": BandRead(
            f"darko_def_anchor_over_all: D-DPM >= {DEF_ANCHOR_MIN_DDPM:g} Out (all) -> Over"
        ),
    }

    darko_cache: dict[
        Date, tuple[dict[tuple[str, str], DarkoPlayer], dict[str, DarkoPlayer]]
    ] = {}
    for day_str in sorted(tips_by_day):
        adir = data_dir / "alerts" / day_str
        if not adir.is_dir():
            continue
        day = Date.fromisoformat(day_str)
        cached = darko_cache.get(day)
        if cached is None:
            ps = darko.latest_snapshot_before(
                data_dir, day, max_lookback=DARKO_LOOKBACK_DAYS, inclusive=True
            )
            cached = darko.index_players(ps) if ps else ({}, {})
            darko_cache[day] = cached
        by_team, by_name = cached
        if not by_team and not by_name:
            continue

        tips = tips_by_day[day_str]
        day_alerts: list[tuple[datetime, str, DarkoPlayer, str]] = []
        seen: set[tuple[str, str]] = set()
        for af in sorted(adir.glob("*.csv")):
            try:
                with af.open(encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("kind") not in ("injury", "injury_official"):
                            continue
                        m = _ALERT_RE.match(row.get("detail", ""))
                        if not m:
                            continue
                        team, player_name, bef, aft = m.groups()
                        if aft.strip().lower() != "out" or bef.strip().lower() == "out":
                            continue
                        eid = row.get("event_id", "")
                        ts = parse_utc(row.get("detected_at", ""))
                        tip = tips.get(eid)
                        if ts is None or tip is None or ts >= tip:
                            continue
                        pkey = darko.normalize_injury_name(player_name)
                        if (eid, pkey) in seen:
                            continue
                        player = darko.lookup_player(player_name, team, by_team, by_name)
                        if player is None:
                            continue
                        side = classify_player(player)
                        if side is None:
                            continue
                        seen.add((eid, pkey))
                        day_alerts.append((ts, eid, player, side))
            except OSError:
                continue

        if not day_alerts:
            continue

        wanted = {eid for _, eid, _, _ in day_alerts}
        snaps_by_ev = _read_day_total_snaps(data_dir, day_str, tips, wanted)

        best_alert: dict[tuple[str, str], tuple[datetime, DarkoPlayer]] = {}
        for ts, eid, player, side in day_alerts:
            k = (eid, side)
            prev = best_alert.get(k)
            if prev is None or abs(est_total_drop(player)) > abs(est_total_drop(prev[1])):
                best_alert[k] = (ts, player)

        for (eid, side), (ts, _player) in sorted(best_alert.items()):
            tot_pts = scores.get((day_str, eid))
            snaps = snaps_by_ev.get(eid)
            if tot_pts is None or not snaps:
                continue
            t0_snap = next(
                (
                    s
                    for s in snaps
                    if 0 < (s.ts - ts).total_seconds() <= ALERT_WINDOW_POST_S
                ),
                None,
            )
            if t0_snap is None:
                continue
            best = _best_exec(t0_snap, side)
            if best is None:
                continue
            _, exec_line, exec_am = best
            cons_t0 = statistics.median(t0_snap.lines.values())
            stale_gap = (exec_line - cons_t0) if side == "under" else (cons_t0 - exec_line)
            pnl = _grade_total(tot_pts, side, exec_line, exec_am)
            if pnl is None:
                continue
            close_snap = snaps[-1]
            c_fair = (
                _close_fair(close_snap, side, exec_line) if close_snap.ts > t0_snap.ts else None
            )
            c_roi = close_roi(c_fair, exec_am) if c_fair is not None else None

            targets = ["off_all"] if side == "under" else ["def_all"]
            if stale_gap >= STALE_GAP_PTS:
                targets.append("off_stale" if side == "under" else "def_stale")
            for tk in targets:
                b = bands[tk]
                b.pnls.append(pnl)
                b.games.append(pnl)
                if c_roi is not None:
                    b.close_rois.append(c_roi)

    return [bands["off_stale"], bands["off_all"], bands["def_stale"], bands["def_all"]]


def _pick_buyback_alts(
    alt_cands: list[tuple[str, float, float]],
    side: str,
    open_line: float,
) -> tuple[tuple[str, float, float] | None, tuple[str, float, float] | None]:
    """Return (at_open, plus_1_poss) best DK/BetMGM alt quotes for a steamed total.

    For a steamed Under (e.g. open 227 -> 224), only recommends ``line >= open_line``
    (at_open in ``[open, open + 1.0]``, plus_1_poss in ``[open + 2.0, open + 3.5]``).
    For a steamed Over (e.g. open 220 -> 223), only recommends ``line <= open_line``
    (at_open in ``[open - 1.0, open]``, plus_1_poss in ``[open - 3.5, open - 2.0]``).
    """
    if side == "under":
        ge_open = [x for x in alt_cands if open_line <= x[1] <= open_line + 1.0]
        plus_1p = [x for x in alt_cands if (open_line + 2.0) <= x[1] <= (open_line + 3.5)]
        target_1p = open_line + 3.0
    else:
        ge_open = [x for x in alt_cands if (open_line - 1.0) <= x[1] <= open_line]
        plus_1p = [x for x in alt_cands if (open_line - 3.5) <= x[1] <= (open_line - 2.0)]
        target_1p = open_line - 3.0
    at_open = max(ge_open, key=lambda x: (-abs(x[1] - open_line), x[2])) if ge_open else None
    p1 = max(plus_1p, key=lambda x: (-abs(x[1] - target_1p), x[2])) if plus_1p else None
    return at_open, p1


def daily_steam_buybacks(
    data_dir: Path,
    day: Date,
    rows: Sequence[LedgerRow],
    *,
    min_steam_pts: float = 1.5,
) -> list[SteamBuybackPlay]:
    """Identify steamed totals (>= ``min_steam_pts`` on common books) and the best
    DK/BetMGM alt-total buy-back quotes at ``>= open`` (or ``<= open`` for Over)
    and ``+1 possession`` past the original opening number.
    """
    tips: dict[str, datetime] = {}
    tip_str: dict[str, str] = {}
    matchup_by_ev: dict[str, str] = {}
    for r in rows:
        matchup_by_ev[r.event_id] = r.matchup
        if r.event_id not in tips and r.tip_utc:
            tip_str[r.event_id] = r.tip_utc
            t = parse_utc(r.tip_utc)
            if t is not None:
                tips[r.event_id] = t
    if not matchup_by_ev:
        return []

    day_dir = data_dir / "prices" / day.isoformat()
    if not day_dir.exists():
        return []
    bfiles = sorted(day_dir.glob("board_*.csv*"))
    if len(bfiles) < 2:
        return []

    first_tot: dict[str, dict[str, float]] = {}
    last_tot: dict[str, dict[str, float]] = {}
    for fp in bfiles:
        ev_main: dict[str, dict[str, float]] = defaultdict(dict)
        try:
            with _open_csv(fp) as fh:
                for row in csv.DictReader(fh):
                    if row.get("market") != "game_total":
                        continue
                    eid = row.get("event_id", "")
                    if eid not in matchup_by_ev:
                        continue
                    cap = parse_utc(row.get("captured_at", ""))
                    tip = tips.get(eid)
                    if cap is not None and tip is not None and cap >= tip:
                        continue
                    try:
                        ln = float(row["line"])
                    except (ValueError, TypeError):
                        continue
                    ev_main[eid][row["book"]] = ln
        except OSError:
            continue
        for eid, bm in ev_main.items():
            if eid not in first_tot:
                first_tot[eid] = bm
            last_tot[eid] = bm

    last_alt: dict[tuple[str, str], list[tuple[str, float, float]]] = {}
    for fp in sorted(day_dir.glob("*.csv*")):
        if fp.name.startswith("board_"):
            continue
        ev_alt: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
        try:
            with _open_csv(fp) as fh:
                for row in csv.DictReader(fh):
                    if row.get("market") != "alt_total" or row.get("book") not in EXEC_BOOKS:
                        continue
                    eid = row.get("event_id", "")
                    if eid not in matchup_by_ev:
                        continue
                    cap = parse_utc(row.get("captured_at", ""))
                    tip = tips.get(eid)
                    if cap is not None and tip is not None and cap >= tip:
                        continue
                    try:
                        ln, am = float(row["line"]), float(row["american"])
                    except (ValueError, TypeError):
                        continue
                    ev_alt[(eid, row["side"].lower())].append((row["book"], ln, am))
        except OSError:
            continue
        for k, cands in ev_alt.items():
            last_alt[k] = cands

    def _book_label(book: str) -> str:
        return {"draftkings": "DraftKings", "betmgm": "BetMGM"}.get(book, book)

    out: list[SteamBuybackPlay] = []
    for eid, cur_bm in last_tot.items():
        opn_bm = first_tot.get(eid, {})
        common = set(cur_bm) & set(opn_bm)
        if len(common) < 2:
            continue
        opn = statistics.median(opn_bm[b] for b in common)
        cur = statistics.median(cur_bm[b] for b in common)
        mv = cur - opn
        if abs(mv) < min_steam_pts:
            continue
        side = "under" if mv <= -min_steam_pts else "over"
        at_open, p1 = _pick_buyback_alts(last_alt.get((eid, side), []), side, opn)
        if at_open is None and p1 is None:
            continue
        out.append(
            SteamBuybackPlay(
                event_id=eid,
                matchup=matchup_by_ev[eid],
                tip_utc=tip_str.get(eid, ""),
                side=side,
                open_line=opn,
                curr_line=cur,
                move_pts=round(mv, 2),
                at_open_book=_book_label(at_open[0]) if at_open else None,
                at_open_line=at_open[1] if at_open else None,
                at_open_american=at_open[2] if at_open else None,
                plus1p_book=_book_label(p1[0]) if p1 else None,
                plus1p_line=p1[1] if p1 else None,
                plus1p_american=p1[2] if p1 else None,
            )
        )
    out.sort(key=lambda p: (-abs(p.move_pts), p.matchup))
    return out


def read_steam_buyback_bands(
    data_dir: Path,
    graded: Sequence[LedgerRow],
    *,
    min_steam_pts: float = 1.5,
) -> list[BandRead]:
    """Season-to-date graded audit comparing steamed totals: chased main line vs.
    buying back ``>= open`` vs. buying ``+1 possession`` past open on DK/BetMGM alt totals.
    """
    scores: dict[tuple[str, str], int] = {}
    tips: dict[tuple[str, str], datetime] = {}
    by_day: dict[str, set[str]] = defaultdict(set)
    for r in graded:
        if r.away_score is None or r.home_score is None or r.outcome == "void":
            continue
        k = (r.slate_date, r.event_id)
        scores[k] = int(r.away_score) + int(r.home_score)
        by_day[r.slate_date].add(r.event_id)
        if k not in tips and r.tip_utc:
            t = parse_utc(r.tip_utc)
            if t is not None:
                tips[k] = t

    bands = {
        "main": BandRead(name=f"Steam Total (>={min_steam_pts:g}p): Chased Main Line"),
        "at_open": BandRead(name=f"Steam Total (>={min_steam_pts:g}p): Buy Back >= Open (Alt)"),
        "plus1p": BandRead(name=f"Steam Total (>={min_steam_pts:g}p): Buy +1 Poss Past Open (Alt)"),
    }

    for dstr in sorted(by_day):
        pdir = data_dir / "prices" / dstr
        if not pdir.exists():
            continue
        bfiles = sorted(pdir.glob("board_*.csv*"))
        if len(bfiles) < 2:
            continue
        eids = by_day[dstr]
        first_tot: dict[str, dict[str, float]] = {}
        last_tot: dict[str, dict[str, float]] = {}
        last_exec_main: dict[tuple[str, str], list[tuple[str, float, float]]] = {}
        for fp in bfiles:
            ev_main: dict[str, dict[str, float]] = defaultdict(dict)
            ev_exec: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
            try:
                with _open_csv(fp) as fh:
                    for row in csv.DictReader(fh):
                        if row.get("market") != "game_total":
                            continue
                        eid = row.get("event_id", "")
                        if eid not in eids:
                            continue
                        cap = parse_utc(row.get("captured_at", ""))
                        tip = tips.get((dstr, eid))
                        if cap is not None and tip is not None and cap >= tip:
                            continue
                        try:
                            ln, am = float(row["line"]), float(row["american"])
                        except (ValueError, TypeError):
                            continue
                        ev_main[eid][row["book"]] = ln
                        if row["book"] in EXEC_BOOKS:
                            ev_exec[(eid, row["side"].lower())].append((row["book"], ln, am))
            except OSError:
                continue
            for eid, bm in ev_main.items():
                if eid not in first_tot:
                    first_tot[eid] = bm
                last_tot[eid] = bm
            for ek, cands in ev_exec.items():
                last_exec_main[ek] = cands

        last_alt: dict[tuple[str, str], list[tuple[str, float, float]]] = {}
        for fp in sorted(pdir.glob("*.csv*")):
            if fp.name.startswith("board_"):
                continue
            ev_alt: dict[tuple[str, str], list[tuple[str, float, float]]] = defaultdict(list)
            try:
                with _open_csv(fp) as fh:
                    for row in csv.DictReader(fh):
                        if row.get("market") != "alt_total" or row.get("book") not in EXEC_BOOKS:
                            continue
                        eid = row.get("event_id", "")
                        if eid not in eids:
                            continue
                        cap = parse_utc(row.get("captured_at", ""))
                        tip = tips.get((dstr, eid))
                        if cap is not None and tip is not None and cap >= tip:
                            continue
                        try:
                            ln, am = float(row["line"]), float(row["american"])
                        except (ValueError, TypeError):
                            continue
                        ev_alt[(eid, row["side"].lower())].append((row["book"], ln, am))
            except OSError:
                continue
            for ek, cands in ev_alt.items():
                last_alt[ek] = cands

        for eid in sorted(last_tot):
            cur_bm = last_tot[eid]
            opn_bm = first_tot.get(eid, {})
            common = set(cur_bm) & set(opn_bm)
            if len(common) < 2:
                continue
            opn = statistics.median(opn_bm[b] for b in common)
            cur = statistics.median(cur_bm[b] for b in common)
            mv = cur - opn
            if abs(mv) < min_steam_pts:
                continue
            side = "under" if mv <= -min_steam_pts else "over"
            tot_pts = scores[(dstr, eid)]

            mc = last_exec_main.get((eid, side), [])
            if mc:
                _, m_ln, m_am = (
                    max(mc, key=lambda x: (x[1], x[2]))
                    if side == "under"
                    else min(mc, key=lambda x: (x[1], -x[2]))
                )
                pnl = _grade_total(tot_pts, side, m_ln, m_am)
                if pnl is not None:
                    bands["main"].pnls.append(pnl)
                    bands["main"].games.append(pnl)

            at_open, p1 = _pick_buyback_alts(last_alt.get((eid, side), []), side, opn)
            if at_open is not None:
                pnl = _grade_total(tot_pts, side, at_open[1], at_open[2])
                if pnl is not None:
                    bands["at_open"].pnls.append(pnl)
                    bands["at_open"].games.append(pnl)
            if p1 is not None:
                pnl = _grade_total(tot_pts, side, p1[1], p1[2])
                if pnl is not None:
                    bands["plus1p"].pnls.append(pnl)
                    bands["plus1p"].games.append(pnl)

    return [bands["main"], bands["at_open"], bands["plus1p"]]


def lines(reads: list[BandRead]) -> list[str]:
    if not reads:
        return []
    out = [
        f"[DARKO star-out total bands: graded only, flat 1u at alert-time DK/BetMGM price; call at {MIN_N}+ games, {CALL_SE:g} SE]"
    ]
    for b in reads:
        se = f"{b.se:.1f}" if b.n > 1 else "n/a"
        out.append(
            f"  {b.name}\n    n {b.n:4d}  {b.record:>7}  units {b.units:+.1f}  ROI {100 * b.roi:+.1f}%"
            f"  se {se}  halves {b.halves[0]:+.1f} / {b.halves[1]:+.1f}  {b.price_read}  -> {b.verdict}"
        )
    return out


__all__ = [
    "DEF_ANCHOR_MIN_DDPM",
    "DEF_ANCHOR_MIN_XMIN",
    "MIN_TOTAL_DROP",
    "STALE_GAP_PTS",
    "DarkoPick",
    "classify_player",
    "daily_picks",
    "est_total_drop",
    "lines",
    "read_bands",
]
