"""Graded-only audit of band/screen-backed and positive close-EV single picks and 2-pick parlays.

Nothing here touches pricing, gates, or live buys. It evaluates single picks
and same-day 2-pick parlays across three slices of graded main-line rows:

1. ``band/screen + close EV > 0`` (the primary rule): a row backed by at least
   one walk-forward positive-ROI band (``>= MIN_PRIOR`` prior games, positive
   prior ROI and excess, 0 negative prior bands) OR at least one walk-forward
   positive-ROI team screen (``>= MIN_PRIOR`` prior games, positive prior ROI
   and excess), AND positive close-implied EV at a timely pre-tip close
   (``close_consensus * decimal(american) - 1 > 0``, i.e. actually beating the
   closing vig).
2. ``band/screen (walk-forward, pre-tip)``: the same walk-forward band/screen
   rule without requiring positive close-implied EV.
3. ``close EV > 0 (beats close vig)``: every graded main-line row with a timely
   pre-tip close and positive close-implied EV (benchmark).

At most one pick per game is kept in each slice so two legs of a 2-pick parlay
are always from distinct games. On slates with more than ``BIG_SLATE_GAMES``
(50) games, 2-pick parlays pair day games (``< 18:00 ET``) with day games and
night games (``>= 18:00 ET``) with night games; on smaller slates they pair
across the full day. Parlays settle with standard sportsbook rules (win + push
reduces to a 1-leg bet at the winning leg's price).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from cbb_engine import bands, teamscreen
from cbb_engine.audit import pnl as row_pnl
from engine_common.bands import BandRead
from engine_common.promotion import close_roi
from engine_runtime import ledger

MIN_PRIOR = 30
BIG_SLATE_GAMES = 50
GENERIC_TOTAL_BANDS = frozenset({"every Over", "every Under"})

HEAD: tuple[str, ...] = (
    "bucket",
    "n",
    "W-L",
    "units",
    "ROI",
    "no-edge units",
    "excess vs no-vig",
    "close EV",
    "halves",
    "verdict",
)

NOTE = (
    "Graded only, flat 1u per single, 2-pick, or 3-pick parlay (max 1 pick per game; parlays pair distinct games "
    f"on the same slate day — split day (<18:00 ET) vs night (>=18:00 ET) when a slate has >{BIG_SLATE_GAMES} "
    "games; a push drops that leg and reduces the parlay). "
    "Band/screen rule is walk-forward (strictly prior days < tip day, >= "
    f"{MIN_PRIOR} prior games, positive prior ROI & excess, 0 negative prior bands). "
    "Close EV > 0 uses the timely pre-tip close (close_consensus * decimal(american) - 1 > 0, i.e. beats the closing vig). "
    "No-edge units = vig baseline under independent no-vig prices."
)


@dataclass(frozen=True)
class PickAuditRead:
    """One graded single-pick, 2-pick-parlay, or 3-pick-parlay audit slice."""

    label: str
    kind: str  # "single" | "parlay2" | "parlay3"
    read: BandRead
    clv_n: int
    clv_mean: float
    beat_close: float


def _decimal(american: float) -> float:
    return 1.0 + (american / 100.0 if american > 0 else 100.0 / -american)


def _close_ev(r: ledger.Row) -> float | None:
    """Close-implied EV per unit of the price taken at a timely pre-tip close (> 0 beats the closing vig)."""
    if r.close_status != "pre_tip" or r.close_consensus is None or r.american is None:
        return None
    return close_roi(r.close_consensus, float(r.american))


def _has_pos_close_ev(r: ledger.Row) -> bool:
    ev = _close_ev(r)
    return ev is not None and ev > 0.0


def _is_night(r: ledger.Row) -> bool:
    when = teamscreen.evening(r.tip_utc)
    return bool(when and when[1])


def _parlay_pnl(*legs: ledger.Row) -> float:
    """Standard N-leg sportsbook settlement for flat 1u (pushes reduce the parlay)."""
    if any(r.outcome == "loss" for r in legs):
        return -1.0
    active = [r for r in legs if r.outcome != "push"]
    if not active:
        return 0.0
    if len(active) == 1:
        return row_pnl(active[0], "win") or 0.0
    if any(r.american is None for r in active):
        return 0.0
    dec = 1.0
    for r in active:
        dec *= _decimal(float(r.american))  # type: ignore[arg-type]
    return dec - 1.0


def _parlay_expected(*legs: ledger.Row) -> float:
    """Market-expected 1u P&L for an N-leg parlay under independent no-vig probabilities."""
    active = [r for r in legs if r.outcome != "push"]
    if not active:
        return 0.0
    if len(active) == 1:
        return bands.market_expected(active[0])
    if any(r.p_fair is None or r.american is None for r in active):
        return 0.0
    p_win = 1.0
    dec = 1.0
    for r in active:
        p_win *= float(r.p_fair)  # type: ignore[arg-type]
        dec *= _decimal(float(r.american))  # type: ignore[arg-type]
    return p_win * (dec - 1.0) - (1.0 - p_win)


def _parlay_close_roi(*legs: ledger.Row) -> float | None:
    """Close-implied ROI for an N-leg parlay when all active legs have timely pre-tip closes."""
    active = [r for r in legs if r.outcome != "push"]
    if not active:
        return None
    if len(active) == 1:
        return bands.close_implied(active[0])
    if any(
        r.close_status != "pre_tip" or r.close_consensus is None or r.american is None
        for r in active
    ):
        return None
    p_close = 1.0
    dec = 1.0
    for r in active:
        p_close *= float(r.close_consensus)  # type: ignore[arg-type]
        dec *= _decimal(float(r.american))  # type: ignore[arg-type]
    return p_close * dec - 1.0


def _singles_read(label: str, picks: Sequence[ledger.Row]) -> PickAuditRead:
    pnls = [r.pnl or 0.0 for r in picks]
    exp = [bands.market_expected(r) for r in picks]
    closes = [c for c in (bands.close_implied(r) for r in picks) if c is not None]
    clvs = [r.clv_consensus for r in picks if r.close_status == "pre_tip" and r.clv_consensus is not None]
    read = BandRead(label, pnls, list(pnls), exp, list(exp), closes)
    return PickAuditRead(
        label=label,
        kind="single",
        read=read,
        clv_n=len(clvs),
        clv_mean=sum(clvs) / len(clvs) if clvs else 0.0,
        beat_close=sum(c > 0 for c in clvs) / len(clvs) if clvs else 0.0,
    )


def _pair_bucket(picks: Sequence[ledger.Row], *, size: int = 2) -> list[tuple[ledger.Row, ...]]:
    """Group distinct-game picks non-overlapping into ``size``-leg parlays within one bucket."""
    groups: list[tuple[ledger.Row, ...]] = []
    used: set[str] = set()
    buf: list[ledger.Row] = []
    for r in picks:
        if r.event_id in used:
            continue
        used.add(r.event_id)
        buf.append(r)
        if len(buf) == size:
            groups.append(tuple(buf))
            buf = []
    return groups


def _pair_day(
    picks: Sequence[ledger.Row], day_games: int, *, size: int = 2
) -> list[tuple[ledger.Row, ...]]:
    """Group picks on one slate day; split day vs night when the slate exceeds ``BIG_SLATE_GAMES``."""
    if day_games <= BIG_SLATE_GAMES:
        return _pair_bucket(picks, size=size)
    day_picks = [r for r in picks if not _is_night(r)]
    night_picks = [r for r in picks if _is_night(r)]
    return _pair_bucket(day_picks, size=size) + _pair_bucket(night_picks, size=size)


def _parlays_read(
    label: str,
    picks_by_day: Mapping[str, Sequence[ledger.Row]],
    slate_games: Mapping[str, int],
    *,
    size: int = 2,
) -> PickAuditRead:
    pnls: list[float] = []
    exp: list[float] = []
    closes: list[float] = []
    clvs: list[float] = []
    for day in sorted(picks_by_day):
        for legs in _pair_day(picks_by_day[day], slate_games.get(day, 0), size=size):
            pnls.append(_parlay_pnl(*legs))
            exp.append(_parlay_expected(*legs))
            cr = _parlay_close_roi(*legs)
            if cr is not None:
                closes.append(cr)
            if all(r.close_status == "pre_tip" and r.clv_consensus is not None for r in legs):
                clvs.append(sum(float(r.clv_consensus) for r in legs) / len(legs))  # type: ignore[arg-type]
    read = BandRead(label, pnls, list(pnls), exp, list(exp), closes)
    return PickAuditRead(
        label=label,
        kind=f"parlay{size}",
        read=read,
        clv_n=len(clvs),
        clv_mean=sum(clvs) / len(clvs) if clvs else 0.0,
        beat_close=sum(c > 0 for c in clvs) / len(clvs) if clvs else 0.0,
    )


def _walk_forward_screen_hits(
    screen_graded: Sequence[teamscreen.Graded],
    *,
    min_prior: int = MIN_PRIOR,
) -> dict[tuple[str, str, str], list[float]]:
    """Map ``(event_id, market, side)`` to positive prior screen ROIs (walk-forward, strictly < day)."""
    by_day: dict[str, list[teamscreen.Graded]] = defaultdict(list)
    for g in screen_graded:
        if g.side:
            by_day[g.day].append(g)

    stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    hits: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for day in sorted(by_day):
        pos_roi = {
            name: units / n
            for name, (n, units, exp) in stats.items()
            if n >= min_prior and units > 0.0 and (units - exp) > 0.0
        }
        for g in by_day[day]:
            roi = pos_roi.get(g.screen.name)
            if roi is not None:
                hits[(g.event_id, g.screen.market, g.side)].append(roi)
        for g in by_day[day]:
            s = stats[g.screen.name]
            s[0] += 1.0
            s[1] += g.pnl
            s[2] += g.expected
    return hits


def _walk_forward_signal_picks(
    main: Sequence[ledger.Row],
    ctx: Mapping[str, bands.GameCtx],
    screen_hits: Mapping[tuple[str, str, str], Sequence[float]],
    *,
    min_prior: int = MIN_PRIOR,
    require_pos_close_ev: bool = False,
) -> dict[str, list[ledger.Row]]:
    """Per slate day, select at most one pick per game backed by a positive-ROI band or screen."""
    by_day: dict[str, list[ledger.Row]] = defaultdict(list)
    for r in main:
        if r.american is not None:
            by_day[r.slate_date].append(r)

    stats: dict[str, list[float]] = {name: [0.0, 0.0, 0.0] for name, _ in bands.BANDS}
    selected: dict[str, list[ledger.Row]] = {}

    for day in sorted(by_day):
        pos_roi: dict[str, float] = {}
        neg_bands: set[str] = set()
        for name, (n, units, exp) in stats.items():
            if n < min_prior:
                continue
            roi = units / n
            if roi > 0.0 and (units - exp) > 0.0:
                pos_roi[name] = roi
            elif roi < 0.0 and name not in GENERIC_TOTAL_BANDS:
                neg_bands.add(name)

        day_rows = by_day[day]
        best_by_game: dict[str, tuple[tuple[float, int, float, str, str], ledger.Row]] = {}
        row_band_hits: list[tuple[ledger.Row, list[str]]] = []
        for r in day_rows:
            c = ctx.get(r.event_id)
            b_hits = [name for name, hit in bands.BANDS if c is not None and hit(r, c)]
            row_band_hits.append((r, b_hits))
            if require_pos_close_ev and not _has_pos_close_ev(r):
                continue
            pos_rois = [pos_roi[name] for name in b_hits if name in pos_roi]
            has_neg_band = any(name in neg_bands for name in b_hits)
            s_rois = list(screen_hits.get((r.event_id, r.market, r.side), ()))
            band_ok = bool(pos_rois) and not has_neg_band
            screen_ok = bool(s_rois)
            if not (band_ok or screen_ok):
                continue
            all_rois = (pos_rois if band_ok else []) + s_rois
            score = (max(all_rois), len(all_rois), _close_ev(r) or 0.0, r.market, r.side)
            prev = best_by_game.get(r.event_id)
            if prev is None or score > prev[0]:
                best_by_game[r.event_id] = (score, r)

        if best_by_game:
            ordered = sorted(
                best_by_game.values(),
                key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1].tip_utc, item[1].event_id),
            )
            selected[day] = [r for _, r in ordered]

        for r, b_hits in row_band_hits:
            p = r.pnl or 0.0
            e = bands.market_expected(r)
            for name in b_hits:
                s = stats[name]
                s[0] += 1.0
                s[1] += p
                s[2] += e

    return selected


def _pos_close_ev_picks(main: Sequence[ledger.Row]) -> dict[str, list[ledger.Row]]:
    """Per slate day, keep at most one positive close-EV pick per game (highest close-implied EV)."""
    by_day_game: dict[str, dict[str, tuple[float, ledger.Row]]] = defaultdict(dict)
    for r in main:
        ev = _close_ev(r)
        if ev is None or ev <= 0.0:
            continue
        prev = by_day_game[r.slate_date].get(r.event_id)
        if prev is None or (ev, r.p_fair or 0.0, r.market, r.side) > (
            prev[0],
            prev[1].p_fair or 0.0,
            prev[1].market,
            prev[1].side,
        ):
            by_day_game[r.slate_date][r.event_id] = (ev, r)
    return {
        day: [
            r
            for _, r in sorted(
                games.values(),
                key=lambda item: (-item[0], item[1].tip_utc, item[1].event_id),
            )
        ]
        for day, games in sorted(by_day_game.items())
    }


def evaluate(
    rows: Iterable[ledger.Row],
    ctx: Mapping[str, bands.GameCtx],
    *,
    screen_graded: Sequence[teamscreen.Graded] = (),
    min_prior: int = MIN_PRIOR,
) -> list[PickAuditRead]:
    """Audit band/screen + positive-CLV picks as both single picks and 2-pick parlays."""
    all_rows = list(rows)
    main = bands.main_rows(all_rows)
    favs = bands.ats_favourites(main)
    spreads = bands.card_home_spreads(all_rows)
    enriched = {
        eid: replace(c, ats_fav=favs.get(eid), home_spread=spreads.get(eid))
        for eid, c in ctx.items()
    }
    slate_events: dict[str, set[str]] = defaultdict(set)
    for r in main:
        slate_events[r.slate_date].add(r.event_id)
    slate_games = {day: len(eids) for day, eids in slate_events.items()}

    screen_hits = _walk_forward_screen_hits(screen_graded, min_prior=min_prior)
    both_by_day = _walk_forward_signal_picks(
        main, enriched, screen_hits, min_prior=min_prior, require_pos_close_ev=True
    )
    signal_by_day = _walk_forward_signal_picks(
        main, enriched, screen_hits, min_prior=min_prior, require_pos_close_ev=False
    )
    close_ev_by_day = _pos_close_ev_picks(main)

    both_singles = [r for d in sorted(both_by_day) for r in both_by_day[d]]
    signal_singles = [r for d in sorted(signal_by_day) for r in signal_by_day[d]]
    close_ev_singles = [r for d in sorted(close_ev_by_day) for r in close_ev_by_day[d]]

    return [
        _singles_read("band/screen + close EV > 0: singles", both_singles),
        _parlays_read("band/screen + close EV > 0: 2-pick parlays", both_by_day, slate_games, size=2),
        _parlays_read("band/screen + close EV > 0: 3-pick parlays", both_by_day, slate_games, size=3),
        _singles_read("band/screen (walk-forward): singles", signal_singles),
        _parlays_read("band/screen (walk-forward): 2-pick parlays", signal_by_day, slate_games, size=2),
        _parlays_read("band/screen (walk-forward): 3-pick parlays", signal_by_day, slate_games, size=3),
        _singles_read("close EV > 0 (beats close vig): singles", close_ev_singles),
        _parlays_read("close EV > 0 (beats close vig): 2-pick parlays", close_ev_by_day, slate_games, size=2),
        _parlays_read("close EV > 0 (beats close vig): 3-pick parlays", close_ev_by_day, slate_games, size=3),
    ]


def table(reads: Sequence[PickAuditRead]) -> list[tuple[str, ...]]:
    """Format pick/parlay audit reads as rows matching ``HEAD``."""
    out: list[tuple[str, ...]] = []
    for item in reads:
        b = item.read
        if not b.n:
            continue
        out.append(
            (
                item.label,
                str(b.n),
                b.record,
                f"{b.units:+.1f}",
                f"{b.roi:+.1%}",
                f"{b.market_units:+.1f}",
                f"{b.excess:+.1f} ± {b.se:.1f}" if b.n > 1 else "-",
                f"{b.close_roi:+.1%} (n={b.close_n})" if b.close_n else "-",
                f"{b.halves[0]:+.1f} / {b.halves[1]:+.1f}",
                b.verdict,
            )
        )
    return out


__all__ = [
    "BIG_SLATE_GAMES",
    "HEAD",
    "MIN_PRIOR",
    "NOTE",
    "PickAuditRead",
    "evaluate",
    "table",
]
