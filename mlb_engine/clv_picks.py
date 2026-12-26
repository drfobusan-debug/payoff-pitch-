"""MLB research-only sharp-dislocation / +CLV scanner & offline ledger backtester.

Graded only — prices nothing, sets no live gate, places no bet. Incorporates
lessons from the 2026 MLB ledger (-334.0u on raw sim buys vs +18.73u / +7.77%
ROI / +2.09% close-implied ROI on DK/BetMGM sharp-consensus dislocations) and
the tightened cross-sport +CLV rules from NBA/CBB/NHL:

* Execution books only: ``draftkings`` and ``betmgm``.
* Two-sided quotes only (one-way quotes lost -14.4% in 2026).
* Price guardrails: ``MAX_JUICE <= odds <= MAX_BUY_ODDS`` (``-135`` to ``+150``;
  longshots ``>+150`` lost -14.4% / -123.3u in 2026).
* Sharp no-vig EV floor: ``fair_prob * decimal(odds) - 1 >= MIN_FAIR_EV``
  (default ``+1.0%``).
* Adverse open->now steam blocked: when sharp consensus moved against the side
  since open (``steam_prob < 0``), reject the stale-book quote.
* Lineup provenance tagged on every pick (``posted`` vs ``projected``/``unknown``).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from engine_common import promotion
from engine_common.promotion import Promotion
from mlb_engine.audit.clv import CLEAN

EXEC_BOOKS: frozenset[str] = frozenset({"draftkings", "betmgm"})
CORE_MARKETS: frozenset[str] = frozenset(
    {"game_ml", "f5_ml", "game_total", "f5_total", "game_rl", "f5_rl"}
)
PITCHER_PROPS: frozenset[str] = frozenset(
    {"pitcher_k", "pitcher_outs", "pitcher_bb", "pitcher_h", "pitcher_er"}
)

MIN_FAIR_EV = 0.01  # +1.0% EV vs two-way devigged sharp consensus
MAX_BUY_ODDS = 150.0  # reject >+150 longshots (-14.4% ROI in 2026)
MAX_JUICE = -135.0  # cap heavy juice on execution books

# Ledger-backed posted-lineup + THE BAT X screen:
# - lineup_status == "posted" is required for "clean"; blank/"unknown" is
#   classified as "unknown" (never silently "clean"); "projected" is "laid_off".
# - THE BAT X EV check (< -2.0%) applies to prop markets only (game/F5 rows
#   never receive batx_prob).
# - ``batter_over_elite_arm`` refusal gate lays off the pick.
LAYOFF_CLEAN = "clean"
LAYOFF_AVOID = "laid_off"
LAYOFF_UNKNOWN = "unknown"
MIN_BATX_EV = -0.02
EXCLUDED_MARKETS: frozenset[str] = frozenset({"batter_hr"})


@dataclass(frozen=True)
class CandidateQuote:
    """Single pre-first-pitch execution quote paired with sharp consensus."""

    date: str
    matchup: str
    market: str
    selection: str
    line: str
    book: str
    odds: float
    fair_prob: float | None
    two_sided: bool = True
    open_fair_prob: float | None = None
    lineup_status: str = "unknown"
    quarantined: bool = False
    batx_prob: float | None = None
    pass_gate: str = ""


@dataclass(frozen=True)
class ClvPick:
    date: str
    matchup: str
    market: str
    selection: str
    line: str
    book: str
    odds: float
    fair_prob: float
    fair_ev: float
    steam_prob: float | None
    lineup_status: str
    layoff_status: str = LAYOFF_CLEAN
    layoff_reasons: tuple[str, ...] = ()
    layoff_note: str = ""


@dataclass(frozen=True)
class BacktestReport:
    overall: Promotion
    by_book: tuple[Promotion, ...]
    by_market: tuple[Promotion, ...]
    by_lineup: tuple[Promotion, ...]
    by_layoff: tuple[Promotion, ...]
    min_fair_ev: float
    max_buy_odds: float
    max_juice: float


def evaluate_layoff(
    *,
    odds: float,
    market: str = "",
    lineup_status: str = "",
    batx_prob: float | None = None,
    pass_gate: str = "",
) -> tuple[str, tuple[str, ...]]:
    """Classify a card/ledger quote as ``clean``, ``laid_off``, or ``unknown``.

    Only checks inputs actually persisted on the ledger:
    - ``lineup_status`` (``posted`` required for ``clean``; ``projected`` ->
      ``laid_off``; blank/``unknown`` -> ``unknown``)
    - ``batx_prob`` on prop markets only (``batter_*`` / ``pitcher_*``)
    - ``pass_gate == "batter_over_elite_arm"``
    """
    avoid_reasons: list[str] = []
    unknown_reasons: list[str] = []

    ls = (lineup_status or "").strip().lower()
    if ls == "projected":
        avoid_reasons.append("lineup projected")
    elif ls != "posted":
        unknown_reasons.append(f"lineup {ls or 'unknown'}")

    if pass_gate == "batter_over_elite_arm":
        avoid_reasons.append("elite arm refusal")

    is_prop = market.startswith(("batter_", "pitcher_"))
    if is_prop and batx_prob is not None and 0.0 < batx_prob < 1.0 and odds != 0.0:
        batx_ev = batx_prob * promotion.decimal(odds) - 1.0
        if batx_ev < MIN_BATX_EV:
            avoid_reasons.append(f"THE BAT X EV {batx_ev:+.1%}")

    if avoid_reasons:
        return LAYOFF_AVOID, tuple(avoid_reasons + unknown_reasons)
    if unknown_reasons:
        return LAYOFF_UNKNOWN, tuple(unknown_reasons)
    return LAYOFF_CLEAN, ()


def _fnum(raw: object) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        return float(str(raw))
    except (TypeError, ValueError):
        return None


def scan_quotes(
    quotes: Iterable[CandidateQuote],
    *,
    min_fair_ev: float = MIN_FAIR_EV,
    max_buy_odds: float = MAX_BUY_ODDS,
    max_juice: float = MAX_JUICE,
    exec_books: frozenset[str] = EXEC_BOOKS,
    require_posted_lineup: bool = False,
    require_clean_layoff: bool = False,
) -> tuple[ClvPick, ...]:
    """Filter pre-first-pitch quotes to clean DK/BetMGM sharp-dislocation picks."""
    best_by_key: dict[tuple[str, str, str, str, str], ClvPick] = {}
    for q in quotes:
        bk = q.book.strip().lower()
        if bk not in exec_books:
            continue
        if q.quarantined or not q.two_sided or q.market in EXCLUDED_MARKETS:
            continue
        if q.fair_prob is None or not (0.0 < q.fair_prob < 1.0):
            continue
        if q.odds == 0.0 or q.odds > max_buy_odds or q.odds < max_juice:
            continue
        ls = (q.lineup_status or "").strip().lower() or "unknown"
        if require_posted_lineup and ls != "posted":
            continue
        steam_prob: float | None = None
        if q.open_fair_prob is not None:
            steam_prob = q.fair_prob - q.open_fair_prob
            if steam_prob < 0.0:
                continue
        fair_ev = q.fair_prob * promotion.decimal(q.odds) - 1.0
        if fair_ev < min_fair_ev:
            continue
        layoff_status, layoff_reasons = evaluate_layoff(
            odds=q.odds,
            market=q.market,
            lineup_status=ls,
            batx_prob=q.batx_prob,
            pass_gate=q.pass_gate,
        )
        if require_clean_layoff and layoff_status != LAYOFF_CLEAN:
            continue
        layoff_note = "; ".join(layoff_reasons)
        pick = ClvPick(
            date=q.date,
            matchup=q.matchup,
            market=q.market,
            selection=q.selection,
            line=q.line,
            book=bk,
            odds=q.odds,
            fair_prob=round(q.fair_prob, 5),
            fair_ev=round(fair_ev, 5),
            steam_prob=round(steam_prob, 5) if steam_prob is not None else None,
            lineup_status=ls,
            layoff_status=layoff_status,
            layoff_reasons=layoff_reasons,
            layoff_note=layoff_note,
        )
        key = (q.date, q.matchup, q.market, q.selection, q.line)
        prev = best_by_key.get(key)
        if prev is None or pick.fair_ev > prev.fair_ev:
            best_by_key[key] = pick

    return tuple(
        sorted(best_by_key.values(), key=lambda p: (-p.fair_ev, p.date, p.matchup, p.market))
    )


def backtest_rows(
    rows: Iterable[Mapping[str, str]],
    *,
    min_fair_ev: float = MIN_FAIR_EV,
    max_buy_odds: float = MAX_BUY_ODDS,
    max_juice: float = MAX_JUICE,
    exec_books: frozenset[str] = EXEC_BOOKS,
    require_posted_lineup: bool = False,
) -> BacktestReport:
    """Replay the sharp-dislocation scanner rules on graded ``mlb/ledger.csv`` rows."""
    all_p: list[float] = []
    all_c: list[float] = []
    by_book: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    by_mkt: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    by_ls: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    by_layoff: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))

    for row in rows:
        res = (row.get("result") or "").strip().lower()
        if res not in ("win", "loss"):
            continue
        bk = (row.get("book") or "").strip().lower()
        if bk not in exec_books:
            continue
        quar = (row.get("clv_quarantine") or "").strip().lower()
        if quar != CLEAN:
            continue
        mkt = (row.get("market") or "unknown").strip()
        if mkt in EXCLUDED_MARKETS:
            continue
        fp = _fnum(row.get("fair_prob"))
        od = _fnum(row.get("odds"))
        if fp is None or od is None or od == 0.0:
            continue
        if _fnum(row.get("under_odds")) is None:
            continue
        if od > max_buy_odds or od < max_juice:
            continue
        ls = (row.get("lineup_status") or "").strip().lower() or "unknown"
        if require_posted_lineup and ls != "posted":
            continue
        fair_ev = fp * promotion.decimal(od) - 1.0
        if fair_ev < min_fair_ev:
            continue
        y = 1.0 if res == "win" else 0.0
        dec = promotion.decimal(od)
        pnl = (dec - 1.0) if y == 1.0 else -1.0
        cp = _fnum(row.get("close_prob"))
        croi = promotion.close_roi(cp, od) if cp is not None else None
        layoff_status, _ = evaluate_layoff(
            odds=od,
            market=mkt,
            lineup_status=ls,
            batx_prob=_fnum(row.get("batx_prob")),
            pass_gate=(row.get("pass_gate") or "").strip(),
        )

        all_p.append(pnl)
        if croi is not None:
            all_c.append(croi)
        for bucket in (by_book[bk], by_mkt[mkt], by_ls[ls], by_layoff[layoff_status]):
            bucket[0].append(pnl)
            if croi is not None:
                bucket[1].append(croi)

    def _summarize(mapping: dict[str, tuple[list[float], list[float]]]) -> tuple[Promotion, ...]:
        return tuple(
            sorted(
                (promotion.read(k, ps, cs, None, None) for k, (ps, cs) in mapping.items()),
                key=lambda p: (-p.n, p.market),
            )
        )

    return BacktestReport(
        overall=promotion.read("all_dk_betmgm", all_p, all_c, None, None),
        by_book=_summarize(by_book),
        by_market=_summarize(by_mkt),
        by_lineup=_summarize(by_ls),
        by_layoff=_summarize(by_layoff),
        min_fair_ev=min_fair_ev,
        max_buy_odds=max_buy_odds,
        max_juice=max_juice,
    )


def backtest_ledger(
    path: Path,
    *,
    min_fair_ev: float = MIN_FAIR_EV,
    max_buy_odds: float = MAX_BUY_ODDS,
    max_juice: float = MAX_JUICE,
    exec_books: frozenset[str] = EXEC_BOOKS,
    require_posted_lineup: bool = False,
) -> BacktestReport:
    if not path.exists():
        return backtest_rows(
            (),
            min_fair_ev=min_fair_ev,
            max_buy_odds=max_buy_odds,
            max_juice=max_juice,
            exec_books=exec_books,
            require_posted_lineup=require_posted_lineup,
        )
    with path.open(newline="", encoding="utf-8") as f:
        return backtest_rows(
            csv.DictReader(f),
            min_fair_ev=min_fair_ev,
            max_buy_odds=max_buy_odds,
            max_juice=max_juice,
            exec_books=exec_books,
            require_posted_lineup=require_posted_lineup,
        )


def save_picks(picks: Sequence[ClvPick], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(p) for p in picks], indent=2), encoding="utf-8")
    return path


def load_picks(path: Path) -> tuple[ClvPick, ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[ClvPick] = []
    for item in raw:
        data = dict(item)
        if "layoff_reasons" in data and isinstance(data["layoff_reasons"], list):
            data["layoff_reasons"] = tuple(data["layoff_reasons"])
        out.append(ClvPick(**data))
    return tuple(out)


def _fmt_promo(p: Promotion) -> str:
    c_str = (
        f"{100 * p.close_roi:+5.2f}% (LB {100 * p.close_roi_lo:+5.2f}%, n={p.close_n})"
        if p.close_n > 1
        else "n/a"
    )
    units = p.roi * p.n
    return (
        f"  {p.market:18s} n={p.n:4d} {units:+7.2f}u ROI={100 * p.roi:+6.2f}% "
        f"halves=({100 * p.halves[0]:+5.1f}/{100 * p.halves[1]:+5.1f}) closeROI={c_str}"
    )


def render_backtest_text(report: BacktestReport) -> str:
    lines = [
        f"MLB Sharp-Dislocation (+CLV) Offline Backtest "
        f"(DK/BetMGM, fairEV>={100 * report.min_fair_ev:.1f}%, "
        f"odds {report.max_juice:+.0f}..{report.max_buy_odds:+.0f})",
        _fmt_promo(report.overall),
        "",
        "By posted-lineup + BAT X screen:",
        *(_fmt_promo(p) for p in report.by_layoff),
        "",
        "By book:",
        *(_fmt_promo(p) for p in report.by_book),
        "",
        "By lineup status:",
        *(_fmt_promo(p) for p in report.by_lineup),
        "",
        "By market:",
        *(_fmt_promo(p) for p in report.by_market),
    ]
    return "\n".join(lines)
