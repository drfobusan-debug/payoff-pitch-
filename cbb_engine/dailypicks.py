"""Daily research 2-pick parlays from positive-ROI bands (graded only; prices nothing).

Selection (in order):
1. Only sides that sit in a band with positive season ROI at card prices.
2. Prefer markets where CLV has paid (totals first; ATS only with a real open→card
   move of ``>= +1`` pt in the bettor's favor, matching the season CLV bar).
3. Skip moneylines, refusal-candidate bands, and mirrors of losing bands.
4. Rank by band ROI, interim CLV points, and price/fair edge while penalising
   longshot juice — minimise expected loss, not maximise ticket count.

When the slate has more than ``BIG_SLATE`` unique games, emit separate day and
night parlays; otherwise one slate parlay. Persisted under ``~/.cbb_engine/picks``
so the nightly picks-audit can grade them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cbb_engine import bandwatch, teamscreen
from cbb_engine.bands import MOVE_PTS
from engine_common.odds import american_to_prob
from engine_runtime import ledger

BIG_SLATE = 50
# Prefer totals: CLV→ROI has been durable; ATS needs a real move.
TOTAL_MARKET = "game_total"
ATS_MARKET = "game_ats"
SKIP_MARKETS = frozenset({"game_ml"})
MIN_BAND_N = 30  # thin bands are noise even when ROI > 0
LONGSHOT = 0.30  # no-vig chance; below this the ML/ATS price is loss-heavy


@dataclass(frozen=True)
class Leg:
    event_id: str
    tip_utc: str
    night: bool
    home: str
    away: str
    market: str
    side: str
    line: float | None
    american: float | None
    book: str
    band: str
    band_roi: float
    band_record: str
    band_verdict: str
    interim_clv_pts: float | None
    p_fair: float | None
    score: float
    label: str


@dataclass(frozen=True)
class Parlay:
    name: str  # "slate" | "day" | "night"
    legs: tuple[Leg, Leg]

    @property
    def subject_bit(self) -> str:
        return " · ".join(leg.label for leg in self.legs)


@dataclass
class Report:
    day: str
    games: int
    candidates: int
    parlays: list[Parlay] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def subject(self) -> str:
        if not self.parlays:
            return f"CBB research parlays {self.day}: no ticket"
        bits = " | ".join(f"{p.name}: {p.subject_bit}" for p in self.parlays)
        return f"CBB research parlays {self.day}: {bits}"


def interim_clv_pts(row: ledger.Row, opener: Mapping[tuple[str, str], float] | None) -> float | None:
    """Points the number moved in this side's favor since the day's first consensus line.

    Positive = better number now than open (open→card +CLV for a bet placed now).
    Totals Over: open − now. Totals Under / ATS: now − open on that side's posted line,
    with ATS fav/dog sharing the usual sign convention on the row.
    """
    if opener is None or row.line is None:
        return None
    first = opener.get((row.market, row.side))
    if first is None:
        return None
    if row.market == TOTAL_MARKET and row.side == "over":
        return first - row.line
    return row.line - first


def _fair_edge(row: ledger.Row) -> float:
    """Model/fair probability less the implied price; 0 when either is missing."""
    if row.american is None or row.p_fair is None:
        return 0.0
    try:
        return float(row.p_fair) - american_to_prob(float(row.american))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _loss_penalty(row: ledger.Row) -> float:
    """Higher = worse. Longshots and heavy juice get penalised so the ticket minimises loss."""
    pen = 0.0
    if row.p_fair is not None and row.p_fair < LONGSHOT:
        pen += 2.0 * (LONGSHOT - row.p_fair)
    if row.american is not None and row.american <= -200:
        pen += 0.5
    if row.american is not None and row.american >= 300:
        pen += 0.75
    return pen


def score_leg(
    w: bandwatch.Watch,
    *,
    opener: Mapping[tuple[str, str], float] | None,
) -> Leg | None:
    """One positive-ROI band side → scored leg, or None if it fails the CLV/loss filters."""
    r, b = w.row, w.read
    if r.market in SKIP_MARKETS:
        return None
    if b.roi <= 0 or b.n < MIN_BAND_N:
        return None
    if "loses" in b.verdict or b.verdict.startswith("mirror of"):
        return None
    clv = interim_clv_pts(r, opener)
    if r.market == ATS_MARKET:
        # Spreads: only keep a real (>= +1 pt) open→card improvement for the side.
        if clv is None or clv < MOVE_PTS:
            return None
    elif r.market == TOTAL_MARKET:
        # Totals: allow flat / small adverse moves; skip chasing a full point of steam.
        if clv is not None and clv <= -MOVE_PTS:
            return None
    else:
        return None
    edge = _fair_edge(r)
    # Rank: band ROI (primary) + interim CLV + fair edge − loss penalties.
    score = (
        100.0 * b.roi
        + 3.0 * (clv or 0.0)
        + 40.0 * edge
        - 10.0 * _loss_penalty(r)
    )
    return Leg(
        event_id=r.event_id,
        tip_utc=r.tip_utc,
        night=w.night,
        home=w.home,
        away=w.away,
        market=r.market,
        side=r.side,
        line=r.line,
        american=r.american,
        book=r.book,
        band=w.band,
        band_roi=b.roi,
        band_record=b.record,
        band_verdict=b.verdict,
        interim_clv_pts=clv,
        p_fair=r.p_fair,
        score=score,
        label=_label(w),
    )


def _label(w: bandwatch.Watch) -> str:
    return bandwatch._side(w)  # noqa: SLF001 — same display as the band-watch email


def _dedupe(legs: Sequence[Leg]) -> list[Leg]:
    """Keep the highest-scoring band attribution per (event, market, side)."""
    best: dict[tuple[str, str, str], Leg] = {}
    for leg in sorted(legs, key=lambda x: -x.score):
        best.setdefault((leg.event_id, leg.market, leg.side), leg)
    return sorted(best.values(), key=lambda x: -x.score)


def _pair(legs: Sequence[Leg], name: str) -> Parlay | None:
    """Best 2-leg parlay from ``legs`` on distinct games."""
    if len(legs) < 2:
        return None
    first = legs[0]
    for second in legs[1:]:
        if second.event_id != first.event_id:
            return Parlay(name, (first, second))
    return None


def slate_games(watches: Sequence[bandwatch.Watch]) -> int:
    return len({w.row.event_id for w in watches})


def build(
    day: str,
    watches: Sequence[bandwatch.Watch],
    *,
    openers: Mapping[str, Mapping[tuple[str, str], float]] | None = None,
    big_slate: int = BIG_SLATE,
) -> Report:
    """Build the day's research parlays from positive-ROI band watches."""
    up, _down = bandwatch.split(list(watches))
    notes = [
        "Research only — not a live buy. Positive-ROI bands, CLV-aware, loss-minimising.",
        f"Totals preferred; ATS needs open→card move >= {MOVE_PTS:g} pt in the side's favor.",
        "Moneylines and refusal-candidate / mirror bands are skipped.",
    ]
    scored: list[Leg] = []
    for w in up:
        opener = (openers or {}).get(w.row.event_id)
        leg = score_leg(w, opener=opener)
        if leg is not None:
            scored.append(leg)
    legs = _dedupe(scored)
    games = slate_games(watches)
    parlays: list[Parlay] = []
    if games > big_slate:
        day_legs = [x for x in legs if not x.night]
        night_legs = [x for x in legs if x.night]
        for name, pool in (("day", day_legs), ("night", night_legs)):
            p = _pair(pool, name)
            if p:
                parlays.append(p)
            else:
                notes.append(f"{name}: fewer than 2 qualifying legs")
    else:
        p = _pair(legs, "slate")
        if p:
            parlays.append(p)
        else:
            notes.append("slate: fewer than 2 qualifying legs")
    return Report(day, games, len(legs), parlays, notes)


def picks_dir(root: Path) -> Path:
    return root / "picks"


def save(rep: Report, root: Path) -> Path:
    """Write the day's parlays as JSON for the picks-audit."""
    out = picks_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{rep.day}.json"
    payload = {
        "day": rep.day,
        "games": rep.games,
        "candidates": rep.candidates,
        "notes": rep.notes,
        "parlays": [
            {
                "name": p.name,
                "legs": [asdict(leg) for leg in p.legs],
            }
            for p in rep.parlays
        ],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load(root: Path, day: str) -> Report | None:
    path = picks_dir(root) / f"{day}.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    parlays = []
    for p in raw.get("parlays", []):
        legs = tuple(Leg(**leg) for leg in p["legs"])
        if len(legs) == 2:
            parlays.append(Parlay(p["name"], legs))  # type: ignore[arg-type]
    return Report(
        raw["day"],
        int(raw.get("games", 0)),
        int(raw.get("candidates", 0)),
        parlays,
        list(raw.get("notes", [])),
    )


def render_text(rep: Report) -> str:
    lines = [
        f"CBB research parlays — {rep.day}",
        f"  slate games: {rep.games}  qualifying legs: {rep.candidates}",
        "",
    ]
    for note in rep.notes:
        lines.append(f"  note: {note}")
    if not rep.parlays:
        lines.append("  no parlay")
        return "\n".join(lines)
    for p in rep.parlays:
        lines.append("")
        lines.append(f"== {p.name} 2-pick ==")
        for i, leg in enumerate(p.legs, 1):
            clv = f"{leg.interim_clv_pts:+.1f}pt" if leg.interim_clv_pts is not None else "n/a"
            price = f"{leg.american:+.0f}" if leg.american is not None else "-"
            fair = teamscreen.fair_label(leg.p_fair)
            lines.append(
                f"  {i}. {teamscreen._tip_et(leg.tip_utc):>8}{' *' if leg.night else '  '} "  # noqa: SLF001
                f"{leg.away} @ {leg.home}: {leg.label}"
            )
            lines.append(
                f"     {leg.market} {leg.side} @ {price} {leg.book}; fair {fair}; "
                f"open→card CLV {clv}; score {leg.score:.1f}"
            )
            lines.append(
                f"     band: {leg.band} ({leg.band_record}, {100 * leg.band_roi:+.1f}% ROI, {leg.band_verdict})"
            )
    lines.append("")
    lines.append("  Graded only / research. Attach the day's screens+bands PDF when present.")
    return "\n".join(lines)


__all__ = [
    "BIG_SLATE",
    "Leg",
    "Parlay",
    "Report",
    "build",
    "interim_clv_pts",
    "load",
    "picks_dir",
    "render_text",
    "save",
    "score_leg",
    "slate_games",
]
