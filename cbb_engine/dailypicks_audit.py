"""Grade research parlays from ``dailypicks`` — daily slate and season-to-date.

Uses the graded ledger (after ``cbb-engine audit``) so each leg gets the same
outcome / PnL / CLV the card rows carry. A 2-pick hits only when both legs win;
a push or void on either leg voids the parlay. Research only: never a live buy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

from cbb_engine import dailypicks, teamscreen
from engine_common.promotion import close_roi
from engine_runtime import ledger

SPORT = "cbb"


@dataclass(frozen=True)
class GradedLeg:
    leg: dailypicks.Leg
    outcome: str  # win | loss | push | void | pending
    pnl: float | None
    clv_consensus: float | None
    close_ev: float | None = None


@dataclass(frozen=True)
class GradedParlay:
    day: str
    name: str
    legs: tuple[GradedLeg, ...]
    outcome: str  # win | loss | void | pending
    pnl: float | None  # flat 1u on the parlay when settled win/loss


@dataclass
class AuditReport:
    day: str
    daily: list[GradedParlay] = field(default_factory=list)
    season: list[GradedParlay] = field(default_factory=list)
    daily3: list[GradedParlay] = field(default_factory=list)
    season3: list[GradedParlay] = field(default_factory=list)

    @property
    def subject(self) -> str:
        d_w, d_l, _ = _wl(self.daily)
        s_w, s_l, s_u = _wl(self.season)
        base = (
            f"CBB research-parlay audit {self.day}: "
            f"day {d_w}-{d_l}; season {s_w}-{s_l} ({s_u:+.1f}u)"
        )
        if self.season3:
            s3_w, s3_l, s3_u = _wl(self.season3)
            base += f" | 3-pick {s3_w}-{s3_l} ({s3_u:+.1f}u)"
        return base


def _wl(parlays: Sequence[GradedParlay]) -> tuple[int, int, float]:
    wins = sum(1 for p in parlays if p.outcome == "win")
    losses = sum(1 for p in parlays if p.outcome == "loss")
    units = sum(p.pnl or 0.0 for p in parlays if p.outcome in ("win", "loss"))
    return wins, losses, units


def _singles_wl(parlays: Sequence[GradedParlay]) -> tuple[int, int, int, float]:
    """Tally every individual parlay leg as a flat-1u single (wins, losses, pushes, units)."""
    wins = losses = pushes = 0
    units = 0.0
    for p in parlays:
        for g in p.legs:
            if g.outcome == "win":
                wins += 1
                units += g.pnl or 0.0
            elif g.outcome == "loss":
                losses += 1
                units += g.pnl if g.pnl is not None else -1.0
            elif g.outcome == "push":
                pushes += 1
    return wins, losses, pushes, units


def _row_for(
    rows: Mapping[tuple[str, str, str], ledger.Row], leg: dailypicks.Leg
) -> ledger.Row | None:
    return rows.get((leg.event_id, leg.market, leg.side))


def _index(rows: Sequence[ledger.Row]) -> dict[tuple[str, str, str], ledger.Row]:
    """Prefer graded bet-of-record / live rows; fall back to any matching side."""
    out: dict[tuple[str, str, str], ledger.Row] = {}
    for r in rows:
        key = (r.event_id, r.market, r.side)
        prev = out.get(key)
        if prev is None:
            out[key] = r
            continue
        # Prefer a settled row, then bet-of-record.
        if not prev.outcome and r.outcome:
            out[key] = r
        elif prev.outcome == r.outcome and r.bet_of_record and not prev.bet_of_record:
            out[key] = r
    return out


def grade_leg(leg: dailypicks.Leg, rows: Mapping[tuple[str, str, str], ledger.Row]) -> GradedLeg:
    r = _row_for(rows, leg)
    if r is None or not r.outcome:
        return GradedLeg(leg, "pending", None, None, None)
    close_ev = (
        close_roi(r.close_consensus, float(r.american))
        if r.close_status == "pre_tip" and r.close_consensus is not None and r.american is not None
        else None
    )
    return GradedLeg(leg, r.outcome, r.pnl, r.clv_consensus, close_ev)


def grade_parlay(
    day: str,
    name: str,
    legs: tuple[dailypicks.Leg, ...],
    rows: Mapping[tuple[str, str, str], ledger.Row],
) -> GradedParlay:
    graded = tuple(grade_leg(leg, rows) for leg in legs)
    outs = {g.outcome for g in graded}
    if "pending" in outs:
        return GradedParlay(day, name, graded, "pending", None)
    if outs & {"void", "push"}:
        # A push/void on any leg voids the research parlay (no stake resolved).
        return GradedParlay(day, name, graded, "void", 0.0)
    if all(g.outcome == "win" for g in graded):
        # Flat 1u on the parlay: product of decimal odds − 1, else +1 if prices missing.
        pnl = _parlay_pnl(*(g.leg for g in graded))
        return GradedParlay(day, name, graded, "win", pnl)
    return GradedParlay(day, name, graded, "loss", -1.0)


def _parlay_pnl(*legs: dailypicks.Leg) -> float:
    def dec(american: float | None) -> float:
        if american is None:
            return 1.91  # ~−110
        return 1 + (american / 100 if american > 0 else 100 / -american)

    prod = 1.0
    for leg in legs:
        prod *= dec(leg.american)
    return round(prod - 1.0, 3)


def grade_day(root: Path, day: str, ledger_rows: Sequence[ledger.Row]) -> list[GradedParlay]:
    rep = dailypicks.load(root, day)
    if rep is None:
        return []
    idx = _index(ledger_rows)
    return [grade_parlay(day, p.name, p.legs, idx) for p in rep.parlays]


def grade_day_3pick(root: Path, day: str, ledger_rows: Sequence[ledger.Row]) -> list[GradedParlay]:
    rep = dailypicks.load(root, day)
    if rep is None or not rep.parlays3:
        return []
    idx = _index(ledger_rows)
    return [grade_parlay(day, p.name, p.legs, idx) for p in rep.parlays3]


def season_days(root: Path, through: str) -> list[str]:
    picks = dailypicks.picks_dir(root)
    if not picks.exists():
        return []
    return sorted(p.stem for p in picks.glob("????-??-??.json") if p.stem <= through)


def build(
    data_root: Path,
    runtime_root: Path,
    day: str,
    *,
    lookback_days: int = 0,
) -> AuditReport:
    """Grade ``day``'s parlays and every earlier persisted picks file through ``day``.

    ``lookback_days`` unused beyond documenting that callers may re-grade a window;
    season is every picks JSON on disk through ``day``.
    """
    del lookback_days  # season = all picks files; kept for CLI symmetry with audit
    daily_rows = list(ledger.record(runtime_root, SPORT, day).values())
    daily = grade_day(data_root, day, daily_rows)
    daily3 = grade_day_3pick(data_root, day, daily_rows)
    season: list[GradedParlay] = []
    season3: list[GradedParlay] = []
    for d in season_days(data_root, day):
        rows = list(ledger.record(runtime_root, SPORT, d).values())
        # Legs tip on evening attribution; also scan neighbouring ledger days.
        if not rows:
            for k in (-1, 1):
                try:
                    nb = (Date.fromisoformat(d) + timedelta(days=k)).isoformat()
                except ValueError:
                    continue
                rows.extend(ledger.record(runtime_root, SPORT, nb).values())
        season.extend(grade_day(data_root, d, rows))
        season3.extend(grade_day_3pick(data_root, d, rows))
    return AuditReport(day, daily, season, daily3, season3)


def render_text(rep: AuditReport) -> str:
    lines = [
        f"CBB research-parlay audit — {rep.day}",
        "  Research only. Flat 1u per 2-pick (and per leg as singles); push/void on either leg voids the parlay.",
        "",
        "== Yesterday / audit day ==",
    ]
    lines.extend(_block(rep.daily) or ["  no picks file for this day"])
    d_w, d_l, d_u = _wl(rep.daily)
    ds_w, ds_l, ds_p, ds_u = _singles_wl(rep.daily)
    lines.append(f"  day parlays: {d_w}-{d_l} ({d_u:+.1f}u)")
    if ds_w + ds_l + ds_p:
        rec = f"{ds_w}-{ds_l}-{ds_p}" if ds_p else f"{ds_w}-{ds_l}"
        lines.append(f"  day singles (legs): {rec} ({ds_u:+.2f}u)")
    if rep.daily3:
        lines.append("")
        lines.append("  3-pick parlays:")
        lines.extend(_block(rep.daily3))
        d3_w, d3_l, d3_u = _wl(rep.daily3)
        lines.append(f"  day 3-pick parlays: {d3_w}-{d3_l} ({d3_u:+.1f}u)")
    lines.append("")
    lines.append("== Season to date ==")
    s_w, s_l, s_u = _wl(rep.season)
    settled = [p for p in rep.season if p.outcome in ("win", "loss")]
    pending = sum(1 for p in rep.season if p.outcome == "pending")
    voided = sum(1 for p in rep.season if p.outcome == "void")
    lines.append(f"  parlays settled {s_w}-{s_l} ({s_u:+.1f}u); pending {pending}; void {voided}")
    if settled:
        roi = s_u / len(settled)
        lines.append(f"  parlay ROI {100 * roi:+.1f}% on {len(settled)} settled parlay(s)")
    if rep.season3:
        s3_w, s3_l, s3_u = _wl(rep.season3)
        settled3 = [p for p in rep.season3 if p.outcome in ("win", "loss")]
        pending3 = sum(1 for p in rep.season3 if p.outcome == "pending")
        voided3 = sum(1 for p in rep.season3 if p.outcome == "void")
        roi3 = f", ROI {100 * (s3_u / len(settled3)):+.1f}%" if settled3 else ""
        lines.append(
            f"  3-pick parlays settled {s3_w}-{s3_l} ({s3_u:+.1f}u{roi3}); "
            f"pending {pending3}; void {voided3}"
        )
    ss_w, ss_l, ss_p, ss_u = _singles_wl(rep.season)
    ss_dec = ss_w + ss_l
    if ss_dec + ss_p:
        rec = f"{ss_w}-{ss_l}-{ss_p}" if ss_p else f"{ss_w}-{ss_l}"
        roi_str = f", ROI {100 * (ss_u / ss_dec):+.1f}%" if ss_dec else ""
        lines.append(f"  singles (legs): {rec} ({ss_u:+.2f}u{roi_str} on {ss_dec} decided leg(s))")
    close_evs = [
        g.close_ev
        for p in rep.season
        for g in p.legs
        if g.outcome in ("win", "loss", "push") and g.close_ev is not None
    ]
    if close_evs:
        mean_ev = sum(close_evs) / len(close_evs)
        beat = sum(1 for c in close_evs if c > 0.0)
        lines.append(
            f"  leg close EV (vs vig): mean {100 * mean_ev:+.1f}%; "
            f"beat close vig {beat}/{len(close_evs)} ({100 * beat / len(close_evs):.0f}%)"
        )
    lines.append("")
    lines.append("  Recent parlays:")
    for p in rep.season[-10:]:
        lines.append(
            f"    {p.day} {p.name}: {p.outcome}"
            + (f" {p.pnl:+.2f}u" if p.pnl is not None and p.outcome in ("win", "loss") else "")
            + " — "
            + " / ".join(f"{g.leg.label} ({g.outcome})" for g in p.legs)
        )
    return "\n".join(lines)


def _block(parlays: Sequence[GradedParlay]) -> list[str]:
    lines: list[str] = []
    for p in parlays:
        lines.append(f"  -- {p.name}: {p.outcome}"
                     + (f" {p.pnl:+.2f}u" if p.pnl is not None and p.outcome in ("win", "loss") else ""))
        for g in p.legs:
            tip = teamscreen._tip_et(g.leg.tip_utc)  # noqa: SLF001
            cev = f"{100 * g.close_ev:+.1f}%" if g.close_ev is not None else "n/a"
            lines.append(
                f"     {tip} {g.leg.away} @ {g.leg.home}: {g.leg.label} → {g.outcome}"
                f" (close EV {cev}; band {g.leg.band})"
            )
    return lines


__all__ = [
    "AuditReport",
    "GradedLeg",
    "GradedParlay",
    "build",
    "grade_day",
    "grade_leg",
    "grade_parlay",
    "render_text",
    "season_days",
]
