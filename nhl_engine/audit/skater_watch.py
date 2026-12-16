"""Graded-only NHL Star-Out (RAPM / MoneyPuck) & Daily +CLV Watch.

Display and research-audit module only — nothing here alters pricing, gates,
tiers, or buys.

Guardrails built in:
1. **Zero-lookahead skater impact**: strictly uses prior-season MoneyPuck
   ``seasonSummary/<season-1>/regular/skaters.csv`` (never current-season
   ``seasonSummary``), with optional 5v5 RAPM overrides from
   ``nhl_engine.features.lineup`` (verified ``dfn < 0`` = suppresses xGA).
   PP (5v4) and PK (4v5) are heavily EB-shrunk relative to 5v5.
2. **Skater-only + fresh-scratch guard**: excludes goalies (``role`` starting
   with ``G``) so B2B goalie rotations never fire skater alerts; distinguishes
   fresh scratches (including all ``nhl_api_roster`` diffs) from continuing IR
   (players already out on the team's prior logged slate), and stamps the
   game's goalie confirmation status on each watch row.
3. **NHL-native staleness**: defines stale DK/BetMGM as
   ``stale_prob_gap >= 0.02`` (+2.0% no-vig prob better than sharp consensus at
   the same line) OR ``line_gap >= 0.5`` goals, and computes ``close_roi`` using
   ``(book, line)``-deduplicated closing pairs across ``game_total`` and
   ``game_total_alt``.
4. **Game-level net aggregation**: sums ``est_total_delta`` across both teams
   to produce one net direction (``Under`` / ``Over`` / cancel) per game.
5. **Frozen thresholds & OOS split**: splits season audit cleanly into prior
   replay (``<= 2026-12-16``) vs. strict forward OOS (``>= 2026-12-17``) across
   four cohorts (``off_star_under`` all/stale, ``def_anchor_over`` all/stale)
   plus the ``+CLV >= +2%`` benchmark.
"""

from __future__ import annotations

import math
import re
import statistics
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import pandas as pd

from engine_common.bands import CALL_SE, MIN_N
from nhl_engine.audit import ledger as ledger_mod
from nhl_engine.audit.ledger import LedgerRow
from nhl_engine.data.availability import Availability, current_out, read_log
from nhl_engine.data.capture import QuoteRow, read_day
from nhl_engine.data.moneypuck import MoneyPuckClient, mp_code
from nhl_engine.market.board import EXEC_BOOKS
from nhl_engine.market.pricing import is_prop
from nhl_engine.pipeline import GameCard, SlateCard

# Frozen thresholds (do not tune post-hoc on n=39).
OFF_STAR_DELTA = -0.10  # est_total_delta <= -0.10g -> pushes total Under
SHUTDOWN_D_DELTA = 0.08  # est_total_delta >= +0.08g -> pushes total Over
GAME_DELTA_MIN = 0.10  # net |est_total_delta| >= 0.10g qualifies a game
# NHL-native stale-book thresholds.
STALE_PROB_GAP = 0.02  # +2.0% no-vig prob better than consensus at same line
STALE_LINE_GAP = 0.5  # or >= 0.5 goals better line
# Approximate probability sensitivity per 1.0 goal on NHL totals (~16% per goal).
PROB_PER_GOAL = 0.16
# Tightened OVERREACTING floor (4-tag playbook): >= 2.0x expected AND >= 0.25g excess.
OVERREACT_RATIO = 2.0
OVERREACT_EXCESS_G = 0.25
# Minimum morning-to-current consensus probability move for a +CLV steam flag.
STEAM_MOVE_MIN = 0.015
# Minimum prior-season GP and heavy PP/PK EB shrink (minutes).
MIN_SKATER_GP = 20
SHRINK_5V5_MIN = 400.0
SHRINK_PP_MIN = 180.0
SHRINK_PK_MIN = 300.0
# Strict forward OOS boundary (dates <= boundary are prior replay).
OOS_START_DATE = "2026-12-17"

REACTION_LABELS: dict[str, str] = {
    "undervalued_stale": "UNDERVALUED (Stale)",
    "undervalued_settled": "UNDERVALUED (Settled · Pass)",
    "inline": "INLINE (Pass)",
    "overreacting": "OVERREACTING (Do Not Chase)",
    "uncertainty": "UNCERTAINTY (Monitor)",
}


def _norm_name(name: str) -> str:
    raw = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()


def american_to_prob(american: float) -> float:
    am = float(american)
    return (-am / (-am + 100.0)) if am < 0 else (100.0 / (am + 100.0))


def _profit(american: float) -> float:
    am = float(american)
    return (100.0 / -am) if am < 0 else (am / 100.0)


def _is_goalie_rec(rec: Availability) -> bool:
    return rec.role.upper().startswith("G")


def _goalies_confirmed(status: str) -> bool:
    parts = [p.strip().lower() for p in (status or "").split("/") if p.strip()]
    return bool(parts) and all(p == "confirmed" for p in parts)


def _all_current_out(records: Sequence[Availability]) -> list[Availability]:
    teams = sorted({r.team for r in records})
    out: list[Availability] = []
    for t in teams:
        out.extend(current_out(records, t).values())
    return out


@dataclass(frozen=True)
class SkaterImpact:
    player_id: int
    name: str
    team: str
    position: str
    gp: int
    toi_pg: float  # all-situation minutes per game
    off_impact: float  # goals/game offense above replacement (positive = strong scorer)
    def_impact: float  # goals/game defense above replacement (positive = suppresses xGA)
    est_total_delta: float  # expected total shift (goals) when Out = def_impact - off_impact
    role_tag: str  # "off_star" | "shutdown_d" | "depth"
    source: str  # "MoneyPuck" | "RAPM+MP"


@dataclass(frozen=True)
class StarOutGame:
    matchup: str
    missing: tuple[str, ...]
    est_total_delta: float  # negative = Under lean, positive = Over lean
    open_total: float | None
    curr_total: float | None
    actual_total_move: float | None  # goals (positive = market moved Over, negative = Under)
    reaction: str  # "undervalued" | "inline" | "overreacting"
    lean: str  # "Under" | "Over"
    best_quote: str
    stale_prob_gap: float | None  # consensus - implied_prob (positive = DK/MGM cheaper than fair)
    is_stale: bool
    fresh_count: int
    goalie_note: str
    source: str


@dataclass(frozen=True)
class PosClvGame:
    matchup: str
    market: str
    selection: str
    book: str
    american: float
    line: float | None
    open_prob: float | None
    curr_prob: float
    move_prob: float | None  # curr_prob - open_prob
    stale_ev: float  # curr_prob * profit - (1 - curr_prob)
    kind: str  # "stale+steam" | "stale_book" | "steam"


@dataclass(frozen=True)
class WatchAuditRow:
    name: str
    split: str  # "replay" | "oos" | "all"
    n: int
    wins: int
    losses: int
    units: float
    roi: float
    avg_clv: float | None
    close_roi: float | None
    halves: tuple[float, float]
    z: float
    verdict: str

    @property
    def record(self) -> str:
        return f"{self.wins}-{self.losses}"


@dataclass(frozen=True)
class B2BFavGame:
    matchup: str
    home_team: str
    away_team: str
    home_ml_consensus: float
    ml_quote: str
    ml_pos_clv: bool
    ml_move_prob: float | None
    under_quote: str
    under_pos_clv: bool
    under_stale: bool
    under_move_prob: float | None
    goalie_note: str


@dataclass(frozen=True)
class SkaterWatchReport:
    star_out_games: list[StarOutGame]
    pos_clv_games: list[PosClvGame]
    audit_rows: list[WatchAuditRow]
    impact_source: str
    b2b_fav_games: list[B2BFavGame] = field(default_factory=list)


def build_skater_impacts(
    df: pd.DataFrame,
    *,
    rapm_5v5: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[dict[int, SkaterImpact], dict[str, SkaterImpact]]:
    """Build Offense vs. Defense skater impacts from prior-season MoneyPuck skaters.

    ``rapm_5v5`` optionally maps ``player_id -> (off_xgf60_delta, def_xga60_delta)``
    matching ``nhl_engine.features.lineup.fit_rapm`` where ``def_xga60_delta < 0``
    means the skater suppresses opponent xGA/60 (strong defense).
    """
    if df is None or df.empty or "situation" not in df.columns:
        return {}, {}

    s_all = df[df["situation"] == "all"].copy()
    if s_all.empty:
        return {}, {}
    s_5v5 = df[df["situation"] == "5on5"].set_index("playerId")
    s_pp = df[df["situation"] == "5on4"].set_index("playerId")
    s_pk = df[df["situation"] == "4on5"].set_index("playerId")

    def _rate60(frame: pd.DataFrame, col: str) -> float:
        if frame.empty or col not in frame.columns or "icetime" not in frame.columns:
            return 0.0
        toi_h = float(frame["icetime"].sum()) / 3600.0
        return float(frame[col].sum()) / toi_h if toi_h > 0 else 0.0

    lg_5v5_xgf = _rate60(s_5v5, "OnIce_F_xGoals")
    lg_5v5_xga = _rate60(s_5v5, "OnIce_A_xGoals")
    lg_pp_xgf = _rate60(s_pp, "OnIce_F_xGoals")
    lg_pk_xga = _rate60(s_pk, "OnIce_A_xGoals")
    lg_ixg = _rate60(s_all, "I_F_xGoals")

    by_id: dict[int, SkaterImpact] = {}
    by_name: dict[str, SkaterImpact] = {}

    for row in s_all.itertuples(index=False):
        pid = int(getattr(row, "playerId", 0) or 0)
        gp = int(getattr(row, "games_played", 0) or 0)
        pos = str(getattr(row, "position", "") or "").upper()
        if pid <= 0 or gp < MIN_SKATER_GP or pos == "G":
            continue
        name = str(getattr(row, "name", "") or "").strip()
        team = mp_code(str(getattr(row, "team", "") or ""))
        toi_all_min = float(getattr(row, "icetime", 0.0) or 0.0) / 60.0
        toi_pg = toi_all_min / max(gp, 1)
        if toi_pg < 8.0:
            continue

        off_5v5_60 = 0.0
        def_5v5_60 = 0.0
        toi_5v5_pg = 0.0
        if pid in s_5v5.index:
            r5 = s_5v5.loc[pid]
            if isinstance(r5, pd.DataFrame):
                r5 = r5.iloc[0]
            t5_min = float(r5.get("icetime", 0.0) or 0.0) / 60.0
            toi_5v5_pg = t5_min / max(gp, 1)
            if t5_min > 0:
                w5 = t5_min / (t5_min + SHRINK_5V5_MIN)
                xgf60 = float(r5.get("OnIce_F_xGoals", 0.0) or 0.0) / (t5_min / 60.0)
                xga60 = float(r5.get("OnIce_A_xGoals", 0.0) or 0.0) / (t5_min / 60.0)
                off_5v5_60 = w5 * (xgf60 - lg_5v5_xgf)
                def_5v5_60 = w5 * (lg_5v5_xga - xga60)

        source = "MoneyPuck"
        if rapm_5v5 and pid in rapm_5v5:
            # lineup.py convention: off > 0 = boosts xGF/60, dfn < 0 = suppresses xGA/60
            r_off, r_def = rapm_5v5[pid]
            off_5v5_60 = float(r_off)
            def_5v5_60 = -float(r_def)
            source = "RAPM+MP"

        ixg_all = float(getattr(row, "I_F_xGoals", 0.0) or 0.0)
        ixg60 = ixg_all / (toi_all_min / 60.0) if toi_all_min > 0 else 0.0
        ixg_above = (toi_all_min / (toi_all_min + SHRINK_5V5_MIN)) * (ixg60 - lg_ixg)

        pp_contrib = 0.0
        if pid in s_pp.index:
            rpp = s_pp.loc[pid]
            if isinstance(rpp, pd.DataFrame):
                rpp = rpp.iloc[0]
            tpp_min = float(rpp.get("icetime", 0.0) or 0.0) / 60.0
            if tpp_min > 0:
                wpp = tpp_min / (tpp_min + SHRINK_PP_MIN)
                pp60 = float(rpp.get("OnIce_F_xGoals", 0.0) or 0.0) / (tpp_min / 60.0)
                pp_contrib = wpp * (pp60 - lg_pp_xgf) * (tpp_min / max(gp, 1) / 60.0)

        pk_contrib = 0.0
        if pid in s_pk.index:
            rpk = s_pk.loc[pid]
            if isinstance(rpk, pd.DataFrame):
                rpk = rpk.iloc[0]
            tpk_min = float(rpk.get("icetime", 0.0) or 0.0) / 60.0
            if tpk_min > 0:
                wpk = tpk_min / (tpk_min + SHRINK_PK_MIN)
                pk60 = float(rpk.get("OnIce_A_xGoals", 0.0) or 0.0) / (tpk_min / 60.0)
                pk_contrib = wpk * (lg_pk_xga - pk60) * (tpk_min / max(gp, 1) / 60.0)

        off_impact = (
            off_5v5_60 * (toi_5v5_pg / 60.0)
            + 0.45 * ixg_above * (toi_pg / 60.0)
            + pp_contrib
        )
        def_impact = def_5v5_60 * (toi_5v5_pg / 60.0) + pk_contrib
        # When OUT: lose off_impact (fewer goals) and lose def_impact (more goals allowed).
        est_total_delta = def_impact - off_impact

        if est_total_delta <= OFF_STAR_DELTA and (off_impact >= 0.10 or toi_pg >= 17.5):
            role = "off_star"
        elif pos == "D" and est_total_delta >= SHUTDOWN_D_DELTA and def_impact >= 0.06:
            role = "shutdown_d"
        else:
            role = "depth"

        imp = SkaterImpact(
            player_id=pid,
            name=name,
            team=team,
            position=pos,
            gp=gp,
            toi_pg=round(toi_pg, 1),
            off_impact=round(off_impact, 3),
            def_impact=round(def_impact, 3),
            est_total_delta=round(est_total_delta, 3),
            role_tag=role,
            source=source,
        )
        by_id[pid] = imp
        norm = _norm_name(name)
        if norm and (norm not in by_name or imp.toi_pg > by_name[norm].toi_pg):
            by_name[norm] = imp

    return by_id, by_name


def load_skater_impacts(
    mp: MoneyPuckClient,
    season: int,
    *,
    rapm_5v5: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[dict[int, SkaterImpact], dict[str, SkaterImpact]]:
    """Strictly zero-lookahead prior-season MoneyPuck skater impacts (never current season)."""
    df = mp.season_skaters(season - 1)
    return build_skater_impacts(df, rapm_5v5=rapm_5v5)


def match_skater(
    rec: Availability,
    by_id: Mapping[int, SkaterImpact],
    by_name: Mapping[str, SkaterImpact],
) -> SkaterImpact | None:
    if _is_goalie_rec(rec):
        return None
    if rec.player_id and rec.player_id in by_id:
        return by_id[rec.player_id]
    return by_name.get(_norm_name(rec.name))


def classify_reaction(
    est_total_delta: float,
    actual_move: float | None,
    *,
    is_stale: bool = False,
    is_uncertain: bool = False,
) -> str:
    """Classify market total move vs. RAPM/MoneyPuck expected shift (4-tag playbook).

    - ``uncertainty``: unconfirmed goalie or GTD/questionable star -> Monitor Only.
    - ``undervalued_stale``: market moved < 50% of expected AND DK/BetMGM is stale.
    - ``undervalued_settled``: market moved < 50% of expected, but sharp/soft settled (Pass).
    - ``inline``: market moved 50%..200% of expected shift -> Hard Pass (FAKE_VALUE).
    - ``overreacting``: market moved >= 2.0x expected AND >= 0.25g beyond expected
      -> Pass / Do Not Chase.
    """
    if is_uncertain:
        return "uncertainty"
    if actual_move is None or abs(est_total_delta) < 1e-6:
        return "undervalued_stale" if is_stale else "undervalued_settled"
    ratio = actual_move / est_total_delta
    if ratio < 0.50:
        return "undervalued_stale" if is_stale else "undervalued_settled"
    if ratio >= OVERREACT_RATIO and abs(actual_move - est_total_delta) >= OVERREACT_EXCESS_G:
        return "overreacting"
    return "inline"


def _prior_out_by_team(data_dir: Path, slate: Date) -> dict[str, set[str]]:
    """Most recent prior logged out-names per team strictly before ``slate`` (layoff guard)."""
    avail_dir = data_dir / "availability"
    if not avail_dir.exists():
        return {}
    cutoff = slate.isoformat()
    latest: dict[str, set[str]] = {}
    for af in sorted(avail_dir.glob("*.jsonl")):
        if af.stem >= cutoff:
            continue
        try:
            d = Date.fromisoformat(af.stem)
        except ValueError:
            continue
        by_t: dict[str, set[str]] = defaultdict(set)
        for rec in _all_current_out(read_log(data_dir, d)):
            if not _is_goalie_rec(rec):
                by_t[rec.team].add(_norm_name(rec.name))
        for team, names in by_t.items():
            latest[team] = names
    return latest


def _consensus_from_quotes(
    quotes: Sequence[QuoteRow],
) -> dict[tuple[str, str, float | None, str], list[tuple[str, float]]]:
    """Group no-vig consensus probability by ``(matchup, market, line, side)`` per timestamp."""
    pairs: dict[
        tuple[str, str, float | None, str, str], dict[tuple[str, float | None], float]
    ] = defaultdict(dict)
    for q in quotes:
        if q.market not in ("game_ml", "game_pl", "game_total", "game_total_alt"):
            continue
        m = q.matchup.replace(" ", "")
        # Puck lines have opposite signed lines (-1.5 vs +1.5); pair them by |line|.
        pair_ln = abs(q.line) if (q.market == "game_pl" and q.line is not None) else q.line
        pairs[(m, q.market, pair_ln, q.captured_at, q.book)][(q.side, q.line)] = q.american

    by_ts: dict[tuple[str, str, float | None, str, str], list[float]] = defaultdict(list)
    for (m, mkt, _pair_ln, cap, _book), sides in pairs.items():
        if len(sides) != 2:
            continue
        items = list(sides.items())
        tot = american_to_prob(items[0][1]) + american_to_prob(items[1][1])
        if tot <= 0:
            continue
        for (side, signed_ln), am in items:
            by_ts[(m, mkt, signed_ln, side, cap)].append(american_to_prob(am) / tot)

    series: dict[tuple[str, str, float | None, str], list[tuple[str, float]]] = defaultdict(list)
    for (m, mkt, ln, side, cap), vals in by_ts.items():
        if len(vals) >= 2:
            series[(m, mkt, ln, side)].append((cap, statistics.median(vals)))
    for lst in series.values():
        lst.sort(key=lambda x: x[0])
    return series


def _open_main_total(
    series: Mapping[tuple[str, str, float | None, str], list[tuple[str, float]]],
    matchup: str,
) -> tuple[float | None, float | None]:
    target = matchup.replace(" ", "")
    candidates: list[tuple[str, float, float]] = []
    for (m, mkt, ln, side), lst in series.items():
        if m == target and mkt == "game_total" and side.lower() == "over" and ln is not None and lst:
            candidates.append((lst[0][0], ln, lst[0][1]))
    if not candidates:
        return None, None
    earliest_ts = min(c[0] for c in candidates)
    at_open = [c for c in candidates if c[0] == earliest_ts]
    _, line, prob = min(at_open, key=lambda c: abs(c[2] - 0.5))
    return line, prob


def _line_advantage(row_line: float | None, consensus_line: float, side: str) -> float:
    if row_line is None:
        return -99.0
    return (consensus_line - row_line) if side == "over" else (row_line - consensus_line)


def _live_total_lines_by_book(
    quotes: Sequence[QuoteRow],
) -> dict[tuple[str, str], set[float]]:
    """Latest snapshot's active ``game_total`` lines per ``(matchup_key, book)``."""
    latest_ts: dict[tuple[str, str], str] = {}
    lines_at: dict[tuple[str, str, str], set[float]] = defaultdict(set)
    for q in quotes:
        if q.market != "game_total" or q.line is None:
            continue
        key = (q.matchup.replace(" ", ""), q.book)
        if key not in latest_ts or q.captured_at > latest_ts[key]:
            latest_ts[key] = q.captured_at
        lines_at[(key[0], key[1], q.captured_at)].add(q.line)
    return {k: lines_at[(k[0], k[1], ts)] for k, ts in latest_ts.items()}


def _best_exec_totals(
    rows: Sequence[LedgerRow],
    consensus_line: float,
    *,
    live_lines: Mapping[tuple[str, str], set[float]] | None = None,
    allowed_markets: tuple[str, ...] = ("game_total",),
) -> dict[str, LedgerRow]:
    """Best live DK/BetMGM total quote per side, excluding withdrawn book lines."""
    # Step 1: filter to allowed markets, exec books, and (when quotes exist) live snapshot lines.
    per_book_side: dict[tuple[str, str], list[LedgerRow]] = defaultdict(list)
    for r in rows:
        if r.market not in allowed_markets or r.book not in EXEC_BOOKS or r.line is None:
            continue
        if live_lines is not None and r.market == "game_total":
            mk = (r.matchup.replace(" ", ""), r.book)
            active = live_lines.get(mk)
            if active and r.line not in active:
                continue
        per_book_side[(r.book, r.side.lower())].append(r)

    # Step 2: per (book, side), keep only the book's current main line (latest priced_at,
    # closest to 50% consensus) so an earlier withdrawn line never outranks the live line.
    active_rows: list[LedgerRow] = []
    for (_book, _side), brs in per_book_side.items():
        latest_priced = max((r.priced_at or "") for r in brs)
        latest_brs = [r for r in brs if (r.priced_at or "") == latest_priced]
        # Prefer game_total over alt, then closest to 50% consensus (the book's live main line).
        live_row = min(
            latest_brs,
            key=lambda r: (0 if r.market == "game_total" else 1, abs(r.consensus - 0.5)),
        )
        active_rows.append(live_row)

    # Step 3: across active exec books, rank by half-goal line advantage vs consensus then odds.
    best: dict[str, tuple[float, float, LedgerRow]] = {}
    for r in active_rows:
        s = r.side.lower()
        adv = _line_advantage(r.line, consensus_line, s)
        if adv < -1e-9:
            continue
        score = (adv, r.american)
        if s not in best or score > (best[s][0], best[s][1]):
            best[s] = (adv, r.american, r)
    return {s: v[2] for s, v in best.items()}


def _curr_main_total(
    game: GameCard,
    *,
    live_lines: Mapping[tuple[str, str], set[float]] | None = None,
) -> tuple[float | None, float | None, dict[str, LedgerRow]]:
    """Current card main total ``(line, over_prob, {side: best_exec_row})``."""
    overs = [
        r
        for r in game.rows
        if r.market == "game_total" and r.side.lower() == "over" and r.line is not None
    ]
    if not overs:
        return None, None, {}
    main_line = min(overs, key=lambda r: abs(r.consensus - 0.5)).line
    assert main_line is not None
    same_line = [r for r in game.rows if r.market == "game_total" and r.line == main_line]
    over_prob = next((r.consensus for r in same_line if r.side.lower() == "over"), None)
    best = _best_exec_totals(game.rows, main_line, live_lines=live_lines)
    return main_line, over_prob, best


def _is_stale_total(row: LedgerRow, consensus_line: float | None, side: str) -> tuple[bool, float]:
    """NHL-native staleness: >= +2.0% no-vig prob gap at same line OR >= 0.5g line gap."""
    prob_gap = row.consensus - american_to_prob(row.american)
    line_gap = 0.0
    if consensus_line is not None and row.line is not None:
        line_gap = (consensus_line - row.line) if side == "over" else (row.line - consensus_line)
    return (prob_gap >= STALE_PROB_GAP or line_gap >= STALE_LINE_GAP), prob_gap


def pick_tonight_star_outs(
    card: SlateCard,
    avail: Sequence[Availability],
    quotes: Sequence[QuoteRow],
    by_id: Mapping[int, SkaterImpact],
    by_name: Mapping[str, SkaterImpact],
    *,
    prior_out: Mapping[str, set[str]] | None = None,
) -> list[StarOutGame]:
    """Identify tonight's qualifying star-out games (game-level net) and tag market reaction."""
    out_recs = [r for r in _all_current_out(avail) if not _is_goalie_rec(r)]
    if not out_recs:
        return []
    by_team: dict[str, list[Availability]] = defaultdict(list)
    for rec in out_recs:
        by_team[rec.team].append(rec)

    latest_by_player: dict[tuple[str, int | str], Availability] = {}
    for rec in avail:
        if _is_goalie_rec(rec):
            continue
        pkey: int | str = rec.player_id if rec.player_id else _norm_name(rec.name)
        k = (rec.team, pkey)
        prev = latest_by_player.get(k)
        if prev is None or (rec.seen_at or "") >= (prev.seen_at or ""):
            latest_by_player[k] = rec

    gtd_star_teams: set[str] = set()
    for rec in latest_by_player.values():
        if rec.status.lower() in ("questionable", "gtd", "doubtful"):
            imp = match_skater(rec, by_id, by_name)
            if imp is not None and imp.role_tag != "depth":
                gtd_star_teams.add(rec.team)

    series = _consensus_from_quotes(quotes)
    live_lines = _live_total_lines_by_book(quotes) if quotes else None
    flagged: list[StarOutGame] = []

    for game in card.games:
        missing_notes: list[str] = []
        net_delta = 0.0
        has_star = False
        fresh_count = 0
        sources: set[str] = set()
        for team in (game.away, game.home):
            prev_names = prior_out.get(team, set()) if prior_out else set()
            for rec in by_team.get(team, ()):
                imp = match_skater(rec, by_id, by_name)
                if imp is None or imp.role_tag == "depth":
                    continue
                is_fresh = rec.source == "nhl_api_roster" or (_norm_name(rec.name) not in prev_names)
                has_star = True
                if is_fresh:
                    fresh_count += 1
                    net_delta += imp.est_total_delta
                sources.add(imp.source)
                tag = "Off-Star" if imp.role_tag == "off_star" else "ShutD"
                if rec.source == "nhl_api_roster":
                    freshness = "pre-drop"
                elif is_fresh:
                    freshness = "fresh"
                else:
                    freshness = "cont. IR"
                missing_notes.append(
                    f"{team} {imp.name} ({tag}, {imp.est_total_delta:+.2f}g, {freshness})"
                )
        # Only qualify games with a net fresh-scratch impact >= GAME_DELTA_MIN.
        if not has_star or fresh_count == 0 or abs(net_delta) < GAME_DELTA_MIN:
            continue

        open_line, open_over = _open_main_total(series, game.matchup)
        curr_line, curr_over, best_exec = _curr_main_total(game, live_lines=live_lines)

        actual_move: float | None = None
        if open_line is not None and curr_line is not None:
            line_move = curr_line - open_line
            prob_move = 0.0
            if open_over is not None and curr_over is not None:
                prob_move = (curr_over - open_over) / PROB_PER_GOAL
            actual_move = round(line_move + prob_move, 2)

        lean = "Under" if net_delta < 0 else "Over"
        side_key = lean.lower()
        row = best_exec.get(side_key)
        if row is not None:
            best_quote = f"{lean} {row.line:g} {row.american:+.0f} ({row.book})"
            is_stale, prob_gap = _is_stale_total(row, curr_line, side_key)
            stale_gap: float | None = round(prob_gap, 4)
        else:
            best_quote = f"{lean} {curr_line:g}" if curr_line is not None else lean
            is_stale = False
            stale_gap = None

        is_uncertain = (
            game.away_in.starter.status != "confirmed"
            or game.home_in.starter.status != "confirmed"
            or game.away in gtd_star_teams
            or game.home in gtd_star_teams
        )
        reaction = classify_reaction(
            net_delta, actual_move, is_stale=is_stale, is_uncertain=is_uncertain
        )

        g_note = (
            f"{game.away_in.starter.name} ({game.away_in.starter.status}) vs "
            f"{game.home_in.starter.name} ({game.home_in.starter.status})"
        )
        flagged.append(
            StarOutGame(
                matchup=game.matchup,
                missing=tuple(missing_notes),
                est_total_delta=round(net_delta, 2),
                open_total=open_line,
                curr_total=curr_line,
                actual_total_move=actual_move,
                reaction=reaction,
                lean=lean,
                best_quote=best_quote,
                stale_prob_gap=stale_gap,
                is_stale=is_stale,
                fresh_count=fresh_count,
                goalie_note=g_note,
                source="RAPM+MP" if "RAPM+MP" in sources else "MoneyPuck",
            )
        )

    flagged.sort(key=lambda g: -abs(g.est_total_delta))
    return flagged


def _sel_label(r: LedgerRow) -> str:
    if r.market == "game_total":
        return f"{r.side.capitalize()} {r.line:g}" if r.line is not None else r.side.capitalize()
    if r.market == "game_pl" and r.line is not None:
        return f"{r.side} {r.line:+g}"
    return f"{r.side} ML"


def pick_tonight_pos_clv(
    card: SlateCard,
    quotes: Sequence[QuoteRow],
    *,
    steam_min: float = STEAM_MOVE_MIN,
) -> list[PosClvGame]:
    """Identify tonight's daily +CLV / stale-book games on main markets (DK/BetMGM)."""
    series = _consensus_from_quotes(quotes)
    best_exec: dict[tuple[str, str, float | None, str], LedgerRow] = {}
    for g in card.games:
        overs = [
            r
            for r in g.rows
            if r.market == "game_total" and r.side.lower() == "over" and r.line is not None
        ]
        main_tot = min(overs, key=lambda r: abs(r.consensus - 0.5)).line if overs else None
        for r in g.rows:
            if is_prop(r.market) or r.book not in EXEC_BOOKS:
                continue
            if r.market not in ("game_ml", "game_pl", "game_total"):
                continue
            if r.market == "game_pl" and (r.line is None or abs(r.line) != 1.5):
                continue
            if r.market == "game_total" and r.line != main_tot:
                continue
            k = (r.matchup, r.market, r.line, r.side)
            if k not in best_exec or r.american > best_exec[k].american:
                best_exec[k] = r

    out: list[PosClvGame] = []
    for (matchup, mkt, ln, side), r in best_exec.items():
        stale_ev = r.consensus * _profit(r.american) - (1.0 - r.consensus)
        lst = series.get((matchup.replace(" ", ""), mkt, ln, side))
        open_prob = lst[0][1] if lst else None
        move_prob = (r.consensus - open_prob) if open_prob is not None else None
        is_stale = stale_ev > 0.0
        is_steam = move_prob is not None and move_prob >= steam_min
        if not (is_stale or is_steam):
            continue
        kind = "stale+steam" if (is_stale and is_steam) else ("stale_book" if is_stale else "steam")
        out.append(
            PosClvGame(
                matchup=matchup,
                market=mkt,
                selection=_sel_label(r),
                book=r.book,
                american=r.american,
                line=ln,
                open_prob=round(open_prob, 4) if open_prob is not None else None,
                curr_prob=round(r.consensus, 4),
                move_prob=round(move_prob, 4) if move_prob is not None else None,
                stale_ev=round(stale_ev, 4),
                kind=kind,
            )
        )

    rank = {"stale+steam": 0, "stale_book": 1, "steam": 2}
    out.sort(key=lambda x: (rank[x.kind], -(x.stale_ev if x.stale_ev > 0 else (x.move_prob or 0.0))))
    return out


def _teams_played_on(
    data_dir: Path,
    target_date: Date,
    graded: Sequence[LedgerRow],
) -> set[str]:
    """Union of teams that played on ``target_date`` across graded/initial ledgers & quotes.

    Excludes matchups explicitly marked ``void`` (postponed/cancelled) in the graded ledger.
    """
    iso = target_date.isoformat()
    teams: set[str] = set()
    voided: set[tuple[str, str]] = set()
    graded_day = [r for r in graded if r.slate_date == iso]
    graded_path = data_dir / "ledger" / f"graded_{iso}.json"
    if not graded_day and graded_path.exists():
        graded_day = ledger_mod.load_rows(graded_path)
    for r in graded_day:
        if r.outcome == "void":
            voided.add((r.away, r.home))
        elif r.outcome in ("win", "loss", "push"):
            teams.add(r.away)
            teams.add(r.home)
    init_path = data_dir / "ledger" / f"initial_{iso}.json"
    if init_path.exists():
        for r in ledger_mod.load_rows(init_path):
            if (r.away, r.home) not in voided:
                teams.add(r.away)
                teams.add(r.home)
    for q in read_day(data_dir, target_date):
        parts = [x.strip() for x in q.matchup.split("@")]
        if len(parts) == 2 and (parts[0], parts[1]) not in voided:
            teams.add(parts[0])
            teams.add(parts[1])
    return teams


def pick_tonight_b2b_favs(
    card: SlateCard,
    quotes: Sequence[QuoteRow],
    played_yesterday: set[str],
    *,
    steam_min: float = STEAM_MOVE_MIN,
) -> list[B2BFavGame]:
    """Identify tonight's Rested Home Favorites vs. Away B2B (Home ML + Total Under watch)."""
    if not played_yesterday:
        return []
    series = _consensus_from_quotes(quotes)
    live_lines = _live_total_lines_by_book(quotes) if quotes else None
    flagged: list[B2BFavGame] = []

    for game in card.games:
        if game.away not in played_yesterday or game.home in played_yesterday:
            continue
        ml_rows = [
            r
            for r in game.rows
            if r.market == "game_ml" and r.side == game.home and r.book in EXEC_BOOKS
        ]
        if not ml_rows:
            continue
        best_ml = max(ml_rows, key=lambda r: r.american)
        if best_ml.consensus <= 0.50:
            continue

        m_key = game.matchup.replace(" ", "")
        ml_hist = series.get((m_key, "game_ml", None, game.home), [])
        ml_open = ml_hist[0][1] if ml_hist else None
        ml_move = (best_ml.consensus - ml_open) if ml_open is not None else None
        ml_stale_ev = best_ml.consensus * _profit(best_ml.american) - (1.0 - best_ml.consensus)
        ml_pos_clv = (ml_stale_ev > 0.0) or (ml_move is not None and ml_move >= steam_min)
        ml_quote = f"{game.home} ML {best_ml.american:+.0f} ({best_ml.book})"

        curr_line, _curr_over, best_exec = _curr_main_total(game, live_lines=live_lines)
        u_row = best_exec.get("under")
        under_move: float | None = None
        under_stale = False
        under_pos_clv = False
        if u_row is not None:
            under_quote = f"Under {u_row.line:g} {u_row.american:+.0f} ({u_row.book})"
            under_stale, _ = _is_stale_total(u_row, curr_line, "under")
            u_hist = series.get((m_key, "game_total", u_row.line, "under"), [])
            u_open = u_hist[0][1] if u_hist else None
            under_move = (u_row.consensus - u_open) if u_open is not None else None
            u_stale_ev = u_row.consensus * _profit(u_row.american) - (1.0 - u_row.consensus)
            under_pos_clv = (
                under_stale
                or u_stale_ev > 0.0
                or (under_move is not None and under_move >= steam_min)
            )
        else:
            under_quote = f"Under {curr_line:g}" if curr_line is not None else "Under"

        g_note = (
            f"{game.away_in.starter.name} ({game.away_in.starter.status}) vs "
            f"{game.home_in.starter.name} ({game.home_in.starter.status})"
        )
        flagged.append(
            B2BFavGame(
                matchup=game.matchup,
                home_team=game.home,
                away_team=game.away,
                home_ml_consensus=round(best_ml.consensus, 4),
                ml_quote=ml_quote,
                ml_pos_clv=ml_pos_clv,
                ml_move_prob=round(ml_move, 4) if ml_move is not None else None,
                under_quote=under_quote,
                under_pos_clv=under_pos_clv,
                under_stale=under_stale,
                under_move_prob=round(under_move, 4) if under_move is not None else None,
                goalie_note=g_note,
            )
        )

    flagged.sort(key=lambda g: (not (g.under_pos_clv or g.ml_pos_clv), -g.home_ml_consensus))
    return flagged


def _close_ev_for(row: LedgerRow) -> float | None:
    if row.close_consensus is None:
        return None
    return row.close_consensus * _profit(row.american) - (1.0 - row.close_consensus)


def _summarize_audit(
    name: str,
    split: str,
    items: Sequence[tuple[str, str, float, float | None, float | None]],
) -> WatchAuditRow:
    """Aggregate ``(slate, outcome, pnl, clv, close_ev)`` into a graded ``WatchAuditRow``."""
    settled = [x for x in items if x[1] in ("win", "loss")]
    n = len(settled)
    if n == 0:
        return WatchAuditRow(
            name, split, 0, 0, 0, 0.0, 0.0, None, None, (0.0, 0.0), 0.0, "no graded rows"
        )
    wins = sum(1 for x in settled if x[1] == "win")
    losses = n - wins
    units = sum(x[2] for x in settled)
    roi = units / n
    mean = units / n
    var = sum((x[2] - mean) ** 2 for x in settled) / max(n - 1, 1)
    se = math.sqrt(var / n) if var > 0 else 0.0
    z = mean / se if se > 0 else 0.0
    ordered = sorted(settled, key=lambda x: x[0])
    mid = n // 2
    h1 = sum(x[2] for x in ordered[:mid])
    h2 = sum(x[2] for x in ordered[mid:])
    clvs = [x[3] for x in settled if x[3] is not None]
    avg_clv = (sum(clvs) / len(clvs)) if clvs else None
    cevs = [x[4] for x in settled if x[4] is not None]
    close_roi = (sum(cevs) / len(cevs)) if cevs else None
    if n < MIN_N:
        verdict = f"probation ({n}/{MIN_N})"
    elif z >= CALL_SE and h1 > 0 and h2 > 0:
        verdict = "wins"
    elif z <= -CALL_SE and h1 < 0 and h2 < 0:
        verdict = "loses"
    else:
        verdict = "noise"
    return WatchAuditRow(
        name=name,
        split=split,
        n=n,
        wins=wins,
        losses=losses,
        units=round(units, 2),
        roi=round(roi, 4),
        avg_clv=round(avg_clv, 4) if avg_clv is not None else None,
        close_roi=round(close_roi, 4) if close_roi is not None else None,
        halves=(round(h1, 2), round(h2, 2)),
        z=round(z, 2),
        verdict=verdict,
    )


def audit_season(
    data_dir: Path,
    graded: Iterable[LedgerRow],
    by_id: Mapping[int, SkaterImpact],
    by_name: Mapping[str, SkaterImpact],
    *,
    before_slate: Date | None = None,
) -> list[WatchAuditRow]:
    """Season-to-date graded audit with game-level net aggregation & replay/OOS split."""
    cutoff = before_slate.isoformat() if before_slate is not None else "9999-99-99"
    tot_by_game: dict[tuple[str, str], list[LedgerRow]] = defaultdict(list)
    home_ml_by_game: dict[tuple[str, str], LedgerRow] = {}
    team_dates: dict[str, set[str]] = defaultdict(set)
    clv_items: list[tuple[str, str, float, float | None, float | None]] = []
    seen_clv: set[tuple[str, str, str, str]] = set()

    for r in graded:
        if r.slate_date >= cutoff:
            continue
        if r.outcome in ("win", "loss", "push"):
            team_dates[r.away].add(r.slate_date)
            team_dates[r.home].add(r.slate_date)
        if r.outcome not in ("win", "loss", "push"):
            continue
        if r.book not in EXEC_BOOKS or is_prop(r.market):
            continue
        if r.market in ("game_total", "game_total_alt"):
            tot_by_game[(r.slate_date, r.matchup)].append(r)
        if r.market == "game_ml" and r.side == r.home:
            gk = (r.slate_date, r.matchup)
            if gk not in home_ml_by_game or r.american > home_ml_by_game[gk].american:
                home_ml_by_game[gk] = r
        if (
            r.outcome in ("win", "loss")
            and r.market in ("game_ml", "game_total")
            and r.clv is not None
            and r.clv >= 0.02
        ):
            k = (r.slate_date, r.matchup, r.market, r.side)
            if k not in seen_clv:
                seen_clv.add(k)
                clv_items.append(
                    (r.slate_date, r.outcome, float(r.pnl or 0.0), r.clv, _close_ev_for(r))
                )

    # Deduplicate (book, line) preferring game_total over game_total_alt; pick main line.
    # Filter withdrawn total lines as of each game's priced_at (matching live card selection).
    quotes_by_night: dict[str, list[QuoteRow]] = {}
    main_tot: dict[tuple[str, str, str], tuple[LedgerRow, float]] = {}
    for (night, matchup), rs in tot_by_game.items():
        if night not in quotes_by_night:
            try:
                quotes_by_night[night] = read_day(data_dir, Date.fromisoformat(night))
            except ValueError:
                quotes_by_night[night] = []
        day_q = quotes_by_night[night]
        priced_at = max((r.priced_at or "" for r in rs), default="")
        q_asof = [q for q in day_q if not priced_at or q.captured_at <= priced_at] if day_q else []
        live_lines = _live_total_lines_by_book(q_asof) if q_asof else None
        dedup: dict[tuple[str, float, str], LedgerRow] = {}
        for r in rs:
            if r.line is None:
                continue
            dk = (r.book, r.line, r.side.lower())
            if dk not in dedup or (r.market == "game_total" and dedup[dk].market != "game_total"):
                dedup[dk] = r
        main_rows = [r for r in dedup.values() if r.market == "game_total"] or list(dedup.values())
        if live_lines is not None:
            active_rows = [
                r
                for r in main_rows
                if (
                    (r.matchup.replace(" ", ""), r.book) not in live_lines
                    or r.line in live_lines[(r.matchup.replace(" ", ""), r.book)]
                )
            ]
            if active_rows:
                main_rows = active_rows
        overs = [r for r in main_rows if r.side.lower() == "over" and r.line is not None]
        if not overs:
            continue
        line = min(overs, key=lambda r: abs(r.consensus - 0.5)).line
        assert line is not None
        best = _best_exec_totals(
            main_rows,
            line,
            live_lines=live_lines,
            allowed_markets=("game_total", "game_total_alt"),
        )
        for side_key, row in best.items():
            main_tot[(night, matchup, side_key)] = (row, line)

    avail_dir = data_dir / "availability"
    avail_files = sorted(avail_dir.glob("*.jsonl")) if avail_dir.exists() else []
    prev_out: dict[str, set[str]] = defaultdict(set)
    seen_team: set[str] = set()

    cohorts: dict[str, list[tuple[str, str, float, float | None, float | None]]] = {
        "off_under_all": [],
        "off_under_stale": [],
        "def_over_all": [],
        "def_over_stale": [],
        "rx_undervalued_stale": [],
        "rx_undervalued_settled": [],
        "rx_inline": [],
        "rx_overreacting": [],
        "rx_uncertainty": [],
        "star_pos_clv": [],
        "star_nonpos_clv": [],
        "b2b_ml_all": [],
        "b2b_ml_pos_clv": [],
        "b2b_under_all": [],
        "b2b_under_pos_clv": [],
    }

    # Audit Rested Home Favorite vs. Away B2B (Home ML + Total Under, All vs +CLV).
    graded_seq = list(graded) if not isinstance(graded, Sequence) else graded
    played_cache: dict[str, set[str]] = {}
    for (night, matchup), ml_row in sorted(home_ml_by_game.items()):
        if ml_row.consensus <= 0.50:
            continue
        try:
            prev_date = Date.fromisoformat(night) - timedelta(days=1)
        except ValueError:
            continue
        prev_iso = prev_date.isoformat()
        if prev_iso not in played_cache:
            played_prev = set(_teams_played_on(data_dir, prev_date, graded_seq))
            for team, dates in team_dates.items():
                if prev_iso in dates:
                    played_prev.add(team)
            played_cache[prev_iso] = played_prev
        played_prev = played_cache[prev_iso]
        away_b2b = ml_row.away in played_prev
        home_b2b = ml_row.home in played_prev
        if not away_b2b or home_b2b:
            continue
        if ml_row.outcome in ("win", "loss"):
            ml_item = (
                night,
                ml_row.outcome,
                float(ml_row.pnl or 0.0),
                ml_row.clv,
                _close_ev_for(ml_row),
            )
            cohorts["b2b_ml_all"].append(ml_item)
            if ml_row.clv is not None and ml_row.clv > 0:
                cohorts["b2b_ml_pos_clv"].append(ml_item)
        u_entry = main_tot.get((night, matchup, "under"))
        if u_entry is not None and u_entry[0].outcome in ("win", "loss"):
            u_row = u_entry[0]
            u_item = (
                night,
                u_row.outcome,
                float(u_row.pnl or 0.0),
                u_row.clv,
                _close_ev_for(u_row),
            )
            cohorts["b2b_under_all"].append(u_item)
            if u_row.clv is not None and u_row.clv > 0:
                cohorts["b2b_under_pos_clv"].append(u_item)

    for af in avail_files:
        night = af.stem
        if night >= cutoff:
            continue
        try:
            slate_d = Date.fromisoformat(night)
        except ValueError:
            continue
        recs = [r for r in _all_current_out(read_log(data_dir, slate_d)) if not _is_goalie_rec(r)]
        by_team: dict[str, list[Availability]] = defaultdict(list)
        for rec in recs:
            by_team[rec.team].append(rec)

        fresh_events_by_team: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for team, team_recs in by_team.items():
            names_today = {_norm_name(r.name) for r in team_recs}
            for rec in team_recs:
                is_predrop = rec.source == "nhl_api_roster"
                if not is_predrop and team not in seen_team:
                    continue
                nm = _norm_name(rec.name)
                if not is_predrop and nm in prev_out[team]:
                    continue
                imp = match_skater(rec, by_id, by_name)
                if imp is None or imp.role_tag == "depth":
                    continue
                fresh_events_by_team[team].append((rec.seen_at or "", imp.est_total_delta))
            seen_team.add(team)
            prev_out[team] = names_today

        # Game-level net aggregation across both teams (cancels conflicting signals).
        # Only count scratches known at or before the graded row's priced_at (no lookahead).
        night_matchups = {m for (n, m, _) in main_tot if n == night}
        night_series: dict[tuple[str, str, float | None, str], list[tuple[str, float]]] | None = None
        for matchup in night_matchups:
            parts = [p.strip() for p in matchup.split("@")]
            if len(parts) != 2:
                continue
            events = fresh_events_by_team.get(parts[0], []) + fresh_events_by_team.get(parts[1], [])
            if not events:
                continue
            sample_entry = main_tot.get((night, matchup, "under")) or main_tot.get(
                (night, matchup, "over")
            )
            if sample_entry is None:
                continue
            priced_at = sample_entry[0].priced_at or ""
            net_delta = sum(
                delta
                for seen_at, delta in events
                if not seen_at or not priced_at or seen_at <= priced_at
            )
            if abs(net_delta) < GAME_DELTA_MIN:
                continue
            side = "under" if net_delta < 0 else "over"
            entry = main_tot.get((night, matchup, side))
            if entry is None:
                continue
            row, cons_line = entry
            if row.outcome not in ("win", "loss"):
                continue
            is_stale, _ = _is_stale_total(row, cons_line, side)
            if night_series is None:
                day_quotes = read_day(data_dir, slate_d)
                night_series = _consensus_from_quotes(day_quotes) if day_quotes else {}
            open_line, open_over = _open_main_total(night_series, matchup)
            over_entry = main_tot.get((night, matchup, "over"))
            curr_over = over_entry[0].consensus if over_entry is not None else None
            actual_move: float | None = None
            if open_line is not None:
                line_move = cons_line - open_line
                prob_move = (
                    (curr_over - open_over) / PROB_PER_GOAL
                    if (open_over is not None and curr_over is not None)
                    else 0.0
                )
                actual_move = round(line_move + prob_move, 2)
            rx = classify_reaction(
                net_delta,
                actual_move,
                is_stale=is_stale,
                is_uncertain=(not _goalies_confirmed(row.goalie_status)),
            )
            item = (night, row.outcome, float(row.pnl or 0.0), row.clv, _close_ev_for(row))
            if side == "under":
                cohorts["off_under_all"].append(item)
                if is_stale:
                    cohorts["off_under_stale"].append(item)
            else:
                cohorts["def_over_all"].append(item)
                if is_stale:
                    cohorts["def_over_stale"].append(item)
            cohorts[f"rx_{rx}"].append(item)
            if row.clv is not None:
                if row.clv > 0:
                    cohorts["star_pos_clv"].append(item)
                else:
                    cohorts["star_nonpos_clv"].append(item)

    def _split_rows(
        label: str, items: list[tuple[str, str, float, float | None, float | None]]
    ) -> list[WatchAuditRow]:
        replay = [x for x in items if x[0] < OOS_START_DATE]
        oos = [x for x in items if x[0] >= OOS_START_DATE]
        out_rows = [_summarize_audit(label, "replay", replay)]
        if oos:
            out_rows.append(_summarize_audit(label, "oos", oos))
        return out_rows

    rows: list[WatchAuditRow] = []
    rows.extend(_split_rows("off_star_under_all", cohorts["off_under_all"]))
    rows.extend(_split_rows("off_star_under_stale", cohorts["off_under_stale"]))
    rows.extend(_split_rows("def_anchor_over_all", cohorts["def_over_all"]))
    rows.extend(_split_rows("def_anchor_over_stale", cohorts["def_over_stale"]))
    rows.extend(_split_rows("Rx: UNDERVALUED (Stale)", cohorts["rx_undervalued_stale"]))
    rows.extend(_split_rows("Rx: UNDERVALUED (Settled)", cohorts["rx_undervalued_settled"]))
    rows.extend(_split_rows("Rx: INLINE", cohorts["rx_inline"]))
    rows.extend(_split_rows("Rx: OVERREACTING", cohorts["rx_overreacting"]))
    rows.extend(_split_rows("Rx: UNCERTAINTY", cohorts["rx_uncertainty"]))
    rows.extend(_split_rows("Star-Out w/ +CLV (>0)", cohorts["star_pos_clv"]))
    rows.extend(_split_rows("Star-Out w/ <=0 CLV", cohorts["star_nonpos_clv"]))
    rows.extend(_split_rows("B2B Rested Fav Under — All", cohorts["b2b_under_all"]))
    rows.extend(_split_rows("B2B Rested Fav Under — +CLV", cohorts["b2b_under_pos_clv"]))
    rows.extend(_split_rows("B2B Rested Fav ML — All", cohorts["b2b_ml_all"]))
    rows.extend(_split_rows("B2B Rested Fav ML — +CLV", cohorts["b2b_ml_pos_clv"]))
    rows.append(_summarize_audit("Card +CLV >= +2% (ML+Tot)", "all", clv_items))
    return rows


def has_star_scratch(
    scratches: Sequence[Availability],
    by_id: Mapping[int, SkaterImpact],
    by_name: Mapping[str, SkaterImpact],
) -> bool:
    """True when at least one newly logged pre-drop scratch is a classified star or shutdown D."""
    for rec in scratches:
        imp = match_skater(rec, by_id, by_name)
        if imp is not None and imp.role_tag in ("off_star", "shutdown_d"):
            return True
    return False


def build_watch(
    card: SlateCard,
    *,
    data_dir: Path,
    mp: MoneyPuckClient,
    season: int,
    graded: Iterable[LedgerRow],
    quotes: Sequence[QuoteRow] | None = None,
    rapm_5v5: Mapping[int, tuple[float, float]] | None = None,
) -> SkaterWatchReport:
    """Build the complete graded-only NHL Star-Out & +CLV watch report for ``card``."""
    by_id, by_name = load_skater_impacts(mp, season, rapm_5v5=rapm_5v5)
    graded_list = list(graded)
    day_quotes = list(quotes) if quotes is not None else read_day(data_dir, card.slate_date)
    avail = read_log(data_dir, card.slate_date)
    prior_out = _prior_out_by_team(data_dir, card.slate_date)
    star_games = pick_tonight_star_outs(
        card, avail, day_quotes, by_id, by_name, prior_out=prior_out
    )
    clv_games = pick_tonight_pos_clv(card, day_quotes)
    played_yest = _teams_played_on(data_dir, card.slate_date - timedelta(days=1), graded_list)
    b2b_games = pick_tonight_b2b_favs(card, day_quotes, played_yest)
    audit_rows = audit_season(
        data_dir, graded_list, by_id, by_name, before_slate=card.slate_date
    )
    impact_src = "RAPM+MoneyPuck" if rapm_5v5 else "MoneyPuck (prior-season 5v5+PP/PK xG)"
    return SkaterWatchReport(
        star_out_games=star_games,
        pos_clv_games=clv_games,
        audit_rows=audit_rows,
        impact_source=impact_src,
        b2b_fav_games=b2b_games,
    )


__all__ = [
    "B2BFavGame",
    "GAME_DELTA_MIN",
    "OFF_STAR_DELTA",
    "OOS_START_DATE",
    "PosClvGame",
    "SHUTDOWN_D_DELTA",
    "STALE_LINE_GAP",
    "STALE_PROB_GAP",
    "STEAM_MOVE_MIN",
    "SkaterImpact",
    "SkaterWatchReport",
    "StarOutGame",
    "WatchAuditRow",
    "audit_season",
    "build_skater_impacts",
    "build_watch",
    "classify_reaction",
    "has_star_scratch",
    "load_skater_impacts",
    "match_skater",
    "pick_tonight_b2b_favs",
    "pick_tonight_pos_clv",
    "pick_tonight_star_outs",
]
