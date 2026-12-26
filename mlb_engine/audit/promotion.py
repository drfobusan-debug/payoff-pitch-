"""Shared ``engine_common.promotion`` audit for MLB graded buys.

Evaluates every MLB market in ``ledger.csv`` against the cross-engine stake bar
(``n >= 100``, ROI >= 0 in both halves, close-implied ROI 95% lower bound > 0,
and model Brier <= market Brier). Graded only — never alters live pricing,
gates, or staking.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from engine_common import promotion
from engine_common.promotion import BAR_TEXT, Promotion
from mlb_engine.audit.clv import CLEAN
from mlb_engine.market import gradedonly


def _fnum(raw: object) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        return float(str(raw))
    except (TypeError, ValueError):
        return None


def _brier(probs: list[float], outcomes: list[float]) -> float | None:
    if not probs:
        return None
    return sum((p - y) ** 2 for p, y in zip(probs, outcomes, strict=True)) / len(probs)


@dataclass(frozen=True)
class MarketPromotionReport:
    overall: Promotion
    posted_capped: Promotion
    markets: tuple[Promotion, ...]


def _group_key(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    """Match ``enforce_one_buy_per_group``: one wager per game market or player prop."""
    date = (row.get("date") or "").strip()
    matchup = (row.get("matchup") or "").strip()
    mkt = (row.get("market") or "unknown").strip()
    if mkt.startswith(("batter_", "pitcher_")):
        sel = (row.get("selection") or "").strip()
        for sep in (" Over ", " Under ", " o", " u"):
            if sep in sel:
                sel = sel.split(sep, 1)[0].strip()
                break
        return (date, matchup, mkt, sel.lower())
    return (date, matchup, mkt, "")


def _edge_rank(row: Mapping[str, str]) -> float:
    mp = _fnum(row.get("model_prob"))
    fp = _fnum(row.get("fair_prob"))
    if mp is not None and fp is not None:
        return mp - fp
    ev = _fnum(row.get("ev"))
    return ev if ev is not None else float("-inf")


def evaluate_rows(
    rows: Iterable[Mapping[str, str]],
    *,
    max_buy_odds: float = 150.0,
) -> MarketPromotionReport:
    """Compute ``engine_common.promotion`` verdicts across graded MLB buy rows."""
    buckets: dict[str, tuple[list[float], list[float], list[float], list[float], list[float]]] = (
        defaultdict(lambda: ([], [], [], [], []))
    )
    all_b: tuple[list[float], list[float], list[float], list[float], list[float]] = (
        [],
        [],
        [],
        [],
        [],
    )
    posted_b: tuple[list[float], list[float], list[float], list[float], list[float]] = (
        [],
        [],
        [],
        [],
        [],
    )

    # On graded-only slates, ``enforce_one_buy_per_group`` skips Pass rows, so
    # multiple lines/sides in one group can carry ``graded_only_<market>``.
    # Collapse each group to its single highest-edge candidate first.
    selected_indexed: list[tuple[int, Mapping[str, str]]] = []
    best_graded_only: dict[tuple[str, str, str, str], tuple[int, float, Mapping[str, str]]] = {}
    for idx, row in enumerate(rows):
        res = (row.get("result") or "").strip().lower()
        if res not in ("win", "loss"):
            continue
        tier = (row.get("tier") or "").strip().lower()
        if "buy" in tier:
            selected_indexed.append((idx, row))
        elif gradedonly.is_gate(row.get("pass_gate")):
            gk = _group_key(row)
            rank = _edge_rank(row)
            prev = best_graded_only.get(gk)
            if prev is None or rank > prev[1]:
                best_graded_only[gk] = (idx, rank, row)
    for idx, _, row in best_graded_only.values():
        selected_indexed.append((idx, row))
    selected_indexed.sort(key=lambda x: x[0])

    for _, row in selected_indexed:
        res = (row.get("result") or "").strip().lower()
        y = 1.0 if res == "win" else 0.0
        pnl = _fnum(row.get("pnl"))
        if pnl is None:
            continue
        od = _fnum(row.get("odds"))
        cp = _fnum(row.get("close_prob"))
        mp = _fnum(row.get("model_prob"))
        fp = _fnum(row.get("fair_prob"))
        clean_close = (row.get("clv_quarantine") or "").strip().lower() == CLEAN
        croi = (
            promotion.close_roi(cp, od)
            if clean_close and cp is not None and od is not None and od != 0.0
            else None
        )
        mkt = (row.get("market") or "unknown").strip()

        for target in (all_b, buckets[mkt]):
            target[0].append(pnl)
            if croi is not None:
                target[1].append(croi)
            if mp is not None and fp is not None:
                target[2].append(mp)
                target[3].append(fp)
                target[4].append(y)

        if (
            (row.get("lineup_status") or "").strip().lower() == "posted"
            and od is not None
            and od <= max_buy_odds
        ):
            posted_b[0].append(pnl)
            if croi is not None:
                posted_b[1].append(croi)
            if mp is not None and fp is not None:
                posted_b[2].append(mp)
                posted_b[3].append(fp)
                posted_b[4].append(y)

    def _to_promo(
        name: str, b: tuple[list[float], list[float], list[float], list[float], list[float]]
    ) -> Promotion:
        return promotion.read(name, b[0], b[1], _brier(b[2], b[4]), _brier(b[3], b[4]))

    market_promos = tuple(
        sorted(
            (_to_promo(m, b) for m, b in buckets.items()),
            key=lambda p: (-p.n, p.market),
        )
    )
    return MarketPromotionReport(
        overall=_to_promo("all_buys", all_b),
        posted_capped=_to_promo(f"posted_odds<={max_buy_odds:+.0f}", posted_b),
        markets=market_promos,
    )


def evaluate_ledger(path: Path, *, max_buy_odds: float = 150.0) -> MarketPromotionReport:
    if not path.exists():
        return evaluate_rows((), max_buy_odds=max_buy_odds)
    with path.open(newline="", encoding="utf-8") as f:
        return evaluate_rows(csv.DictReader(f), max_buy_odds=max_buy_odds)


def _fmt_row(p: Promotion) -> str:
    c_str = (
        f"{100 * p.close_roi:+5.2f}% (LB {100 * p.close_roi_lo:+5.2f}%, n={p.close_n})"
        if p.close_n > 1
        else "n/a"
    )
    b_str = (
        f"{p.brier_model:.4f}/{p.brier_market:.4f}"
        if p.brier_model is not None and p.brier_market is not None
        else "n/a"
    )
    why = f" [{p.why_not}]" if p.why_not else ""
    return (
        f"  {p.market:22s} n={p.n:5d} ROI={100 * p.roi:+6.2f}% "
        f"halves=({100 * p.halves[0]:+5.1f}/{100 * p.halves[1]:+5.1f}) "
        f"closeROI={c_str:27s} Brier={b_str:13s} -> {p.status}{why}"
    )


def render_text(report: MarketPromotionReport) -> str:
    lines = [
        f"MLB Promotion Audit (bar: {BAR_TEXT})",
        _fmt_row(report.overall),
        _fmt_row(report.posted_capped),
        "",
        "Per-market graded buys:",
    ]
    for m in report.markets:
        lines.append(_fmt_row(m))
    return "\n".join(lines)
