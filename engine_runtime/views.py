"""The audit views over the ledger grain. The views are the analysis; a PDF renders them.

Each function returns rows as dicts so a report, a test and a notebook read the
same numbers. Interval reporting is the caller's (slate-day clustered
bootstrap in the sport's scorecard); these views only aggregate.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from statistics import mean

from engine_runtime.ledger import Row


def v_clv(rows: Iterable[Row]) -> dict[str, object]:
    """Live bet-of-record rows: consensus and execution CLV, fill-verified and all."""
    live = [r for r in rows if r.status == "live" and r.bet_of_record and r.is_buy]
    filled = [r for r in live if r.placed == "Y"]

    def cents(xs: list[Row], attr: str) -> float | None:
        vals = [getattr(x, attr) for x in xs if getattr(x, attr) is not None]
        return round(mean(vals), 4) if vals else None

    return {
        "n": len(live),
        "n_filled": len(filled),
        "n_unknown": sum(1 for r in live if r.placed == "unknown"),
        "clv_consensus": cents(live, "clv_consensus"),
        "clv_exec": cents(live, "clv_exec"),
        "clv_consensus_filled": cents(filled, "clv_consensus"),
        "clv_exec_filled": cents(filled, "clv_exec"),
    }


GRADED = ("win", "loss", "push")  # a "void" (postponed, canceled) settles nothing


def v_shape(rows: Iterable[Row]) -> list[dict[str, object]]:
    """Predicted vs realised push mass by number on live totals."""
    by_line: dict[float, list[Row]] = defaultdict(list)
    for r in rows:
        if r.status == "live" and r.market.endswith("total") and r.line is not None and r.outcome in GRADED:
            by_line[r.line].append(r)
    out: list[dict[str, object]] = []
    for line, xs in sorted(by_line.items()):
        pred = [x.push_mass for x in xs if x.push_mass is not None]
        out.append(
            {
                "line": line,
                "n": len(xs),
                "pred_push": round(mean(pred), 4) if pred else None,
                "real_push": round(sum(1 for x in xs if x.outcome == "push") / len(xs), 4),
            }
        )
    return out


def v_rung(rows: Iterable[Row], rungs: list[str]) -> list[dict[str, object]]:
    """Mean incremental edge each named rung added over the rung beneath (live + shadow)."""
    out = []
    for rung in rungs:
        vals = [r.edge_by_rung[rung] for r in rows if rung in r.edge_by_rung]
        out.append(
            {"rung": rung, "n": len(vals), "mean_increment": round(mean(vals), 5) if vals else None}
        )
    return out


def v_gate(rows: Iterable[Row]) -> list[dict[str, object]]:
    """Refused-row CLV by gate x market x status, the counterfactual the gate is graded on."""
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in rows:
        for g in r.gates:
            groups[(g, r.market, r.status)].append(r)
    out = []
    for (gate, market, status), xs in sorted(groups.items()):
        vals = [x.clv_consensus for x in xs if x.clv_consensus is not None]
        out.append(
            {
                "gate": gate,
                "market": market,
                "status": status,
                "n": len(xs),
                "clv_consensus": round(mean(vals), 4) if vals else None,
            }
        )
    return out


def v_prior(rows: Iterable[Row]) -> list[dict[str, object]]:
    """Mean stored log-score per futures-prior variant on the rows that carry them."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for name, score in r.prior_variants.items():
            acc[name].append(score)
    return [
        {"variant": k, "n": len(v), "mean_score": round(mean(v), 5)} for k, v in sorted(acc.items())
    ]


__all__ = ["v_clv", "v_closecheck", "v_gate", "v_prior", "v_promotion", "v_rung", "v_shape"]


def v_promotion(rows: Iterable[Row]) -> list[dict[str, object]]:
    """Each live buy market against the shared paper -> Lean (probation) bar."""
    from engine_common import promotion

    by_market: dict[str, list[Row]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.slate_date):
        if r.status == "live" and r.bet_of_record and r.is_buy and r.outcome in GRADED:
            by_market[r.market].append(r)
    out = []
    for market, rs in sorted(by_market.items()):
        decided = [
            r
            for r in rs
            if r.outcome in ("win", "loss") and r.p_model is not None and r.p_fair is not None
        ]
        bm: float | None = None
        bk: float | None = None
        if decided:
            pairs = [(r, 1.0 if r.outcome == "win" else 0.0) for r in decided]
            bm = sum((float(r.p_model or 0.0) - w) ** 2 for r, w in pairs) / len(pairs)
            bk = sum((float(r.p_fair or 0.0) - w) ** 2 for r, w in pairs) / len(pairs)
        p = promotion.read(
            market,
            [r.pnl or 0.0 for r in rs],
            [
                promotion.close_roi(r.close_consensus, r.american)
                for r in rs
                if r.close_status == "pre_tip"
                and r.close_consensus is not None
                and r.american is not None
            ],
            bm,
            bk,
        )
        out.append(
            {
                "market": market,
                "n": p.n,
                "roi": round(p.roi, 4),
                "close_n": p.close_n,
                "close_roi": round(p.close_roi, 4) if p.close_n else None,
                "close_roi_lo": round(p.close_roi_lo, 4) if p.close_n > 1 else None,
                "status": p.status,
                "stake": p.stake,
                "why_not": p.why_not,
            }
        )
    return out


def v_closecheck(rows: Iterable[Row]) -> list[dict[str, object]]:
    """The devigged close against results by price range, over live graded buys."""
    from engine_common import closecheck

    graded = [
        closecheck.Graded(
            float(r.close_consensus or 0.0),
            float(r.american or 0.0),
            r.outcome == "win",
            r.pnl or 0.0,
        )
        for r in rows
        if r.status == "live"
        and r.bet_of_record
        and r.is_buy
        and r.outcome in ("win", "loss")
        and r.close_status == "pre_tip"
        and r.close_consensus is not None
        and r.american is not None
    ]
    return [
        {
            "label": b.label,
            "n": b.n,
            "close_prob": b.close_prob,
            "hit": b.hit,
            "gap": b.gap,
            "gap_se": b.gap_se,
            "close_roi": b.close_roi,
            "roi": b.roi,
            "verdict": b.verdict,
            "cells": closecheck.row(b),
        }
        for b in closecheck.read(graded)
    ]
