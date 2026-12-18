"""The recommendation record produced by the pipeline and consumed by outputs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date as Date
from pathlib import Path

from cfb_engine.market import gradedonly, lineagree, lowtotal, strongest
from cfb_engine.market.odds import american_to_decimal, prob_to_american
from cfb_engine.market.tiers import Tier
from cfb_engine.output.brief import GameBrief


@dataclass
class Recommendation:
    game_date: Date
    game_id: str
    matchup: str
    market: str  # "game_ml" | "game_ats" | "game_total"
    selection: str
    model_prob: float
    raw_prob: float | None = None  # pre-calibration model probability (audit trail)
    line: float | None = None  # spread point (ATS) or total line
    book: str | None = None
    market_american: float | None = None
    # American price of the *other* side of this two-way market at the same book
    # (the under for a total, the opposing team for ML/ATS). Persisted so the
    # audit can grade/devig the fade side without re-pricing.
    opposite_american: float | None = None
    ev: float | None = None
    edge: float | None = None
    # Devigged market consensus probability and the probability the EV screen
    # actually bet on (they differ only when CFBE_MARKET_ANCHOR pulls the model
    # toward the market). bet_prob is the baseline for closing line value.
    fair_prob: float | None = None
    bet_prob: float | None = None
    tier: Tier = Tier.PASS
    reasons: list[str] = field(default_factory=list)
    # No-vig probability points the market has moved *toward* this side since the
    # first board the engine saw for the slate (negative: it walked away). The
    # pre-kickoff half of closing-line value; see ``cfb_engine.market.drift``.
    drift: float | None = None
    # The number and price on this side in that first board, so the card can
    # print where the line opened next to where it sits now.
    open_line: float | None = None
    open_american: float | None = None
    # The same movement measured from the opener capture (``cfb-engine opener``),
    # days before the card. Graded as a candidate only; no screen reads it.
    open_drift: float | None = None
    # The screen that demoted this row to Pass, if one did. Attribution is what
    # lets the audit grade a screen on the bets it refused rather than only on
    # the ones it let through.
    pass_gate: str | None = None
    # Handle% minus tickets% on this side in VSiN's public splits: the share of
    # the money the side took less the share of the bets. Recorded on every side
    # that has one, whatever the market, so the signal can be graded on college
    # football; only the moneyline acts on it (``cfb_engine.market.mlsharp``).
    sharp_div: float | None = None
    # --- structured grading metadata (used by the nightly audit) ---
    team_side: str | None = None  # "home" | "away"
    side: str | None = None  # "win" | "cover" | "over" | "under"
    # --- game context (same for every rec in a game; for the card/preview) ---
    home_abbrev: str | None = None
    away_abbrev: str | None = None
    kickoff_utc: str | None = None  # ISO8601; orders the card early-to-late
    # Expected point differential (home perspective) = mean simulated margin,
    # and the total the sim expects, with their spreads.
    exp_margin: float | None = None
    exp_margin_sd: float | None = None
    exp_total: float | None = None
    exp_total_sd: float | None = None
    # Reader's context for the card (records, ranks, leaders, venue, weather,
    # storyline); the same object on every rec of a game. Never priced.
    brief: GameBrief | None = None
    # The calibrated probability at the graded-only "strongest buy" shadow price,
    # and whether this buy still clears the gates there (``market.strongest``).
    shadow_prob: float | None = None
    strongest: bool = False
    # The shadow price alone would buy it (a pass at the engine's price is a
    # near-market watch row: graded, never staked).
    shadow_buy: bool = False
    # Novig's quote on this side from the card's own pull (``audit.novig``): shown
    # beside the book so a buy can be placed there; never read by pricing.
    novig_line: float | None = None
    novig_american: float | None = None

    @property
    def model_american(self) -> float:
        return prob_to_american(self.model_prob)

    @property
    def line_agrees(self) -> bool:
        """Picked by the graded-only totals rule in :mod:`cfb_engine.market.lineagree`."""
        return lineagree.line_agrees(
            self.market, self.model_prob, self.fair_prob, self.open_drift, self.drift
        )

    @property
    def low_total_under(self) -> bool:
        """A buy the candidate screen in :mod:`cfb_engine.market.lowtotal` would refuse."""
        would_buy = self.tier != Tier.PASS or gradedonly.is_gate(self.pass_gate)
        return would_buy and lowtotal.refuses(self.market, self.selection, self.line)

    @property
    def pre_bet_move(self) -> float | None:
        """No-vig points the market moved toward this side since the opener."""
        return lineagree.movement(self.open_drift, self.drift)

    @property
    def pos_clv_play(self) -> bool:
        """Display-only flag: market already moved toward this side or book beats devigged consensus."""
        moved = self.pre_bet_move
        if moved is not None and moved > 0.0:
            return True
        if self.fair_prob is not None and self.market_american is not None:
            return self.fair_prob * american_to_decimal(self.market_american) - 1.0 > 0.0
        return False

    @property
    def kelly(self) -> float | None:
        """Growth-optimal stake fraction at the price on the card.

        The one conviction number that is neither price-blind like ``edge`` nor
        price-flattered like ``ev``; see :mod:`cfb_engine.market.ordering`.
        """
        if self.market_american is None or self.ev is None:
            return None
        payout = american_to_decimal(self.market_american) - 1.0
        return self.ev / payout if payout > 0 else None

    @property
    def display_category(self) -> str:
        m = self.market
        if m == "game_ml":
            return "Moneyline"
        if m == "game_ats":
            return "Spread (ATS)"
        if m == "game_total":
            return "Totals"
        return m

    def _line_agrees_cell(self) -> str:
        if not self.line_agrees or self.pre_bet_move is None:
            return ""
        return f"YES (+{self.pre_bet_move * 100:.1f} pp)"

    @property
    def shadow_watch(self) -> bool:
        """A pass the near-market shadow price would buy (``market.strongest``)."""
        return self.shadow_buy and self.tier == Tier.PASS

    @property
    def novig_at_least_as_good(self) -> bool:
        """Novig's number is no worse than the book's and its price pays at least as much."""
        if self.novig_american is None or self.market_american is None:
            return False
        if american_to_decimal(self.novig_american) < american_to_decimal(self.market_american):
            return False
        if self.line is None or self.novig_line is None:
            return self.line is None and self.novig_line is None
        if self.side == "over":
            return self.novig_line <= self.line
        return self.novig_line >= self.line

    def novig_quote(self) -> str:
        """``-108`` on a moneyline, ``+3.5 -108`` on a spread; blank without a quote."""
        if self.novig_american is None:
            return ""
        price = f"{self.novig_american:+.0f}"
        if self.novig_line is None:
            return price
        number = f"{self.novig_line:+g}" if self.market == "game_ats" else f"{self.novig_line:g}"
        return f"{number} {price}"

    def _novig_cell(self) -> str:
        quote = self.novig_quote()
        buy = self.tier != Tier.PASS
        return f"{quote} (bet here)" if quote and buy and self.novig_at_least_as_good else quote

    def _strongest_cell(self) -> str:
        if self.strongest:
            return strongest.CELL
        return strongest.WATCH_CELL if self.shadow_watch else ""

    def as_row(self) -> dict[str, object]:
        return {
            "Date": self.game_date.isoformat(),
            "Matchup": self.matchup,
            "Market": self.display_category,
            "Selection": self.selection,
            "Line": self.line if self.line is not None else "",
            "Model %": round(self.model_prob * 100, 1),
            "Market %": round(self.fair_prob * 100, 1) if self.fair_prob is not None else "",
            "Fair Odds": round(self.model_american),
            "Book": self.book or "",
            "Book Odds": round(self.market_american) if self.market_american is not None else "",
            "Novig": self._novig_cell(),
            "EV": round(self.ev, 3) if self.ev is not None else "",
            "Edge": round(self.edge, 3) if self.edge is not None else "",
            "Kelly": round(self.kelly, 3) if self.kelly is not None else "",
            "Handle-Tickets": self.sharp_div if self.sharp_div is not None else "",
            "Tier": self.tier.value,
            strongest.LABEL: self._strongest_cell(),
            lineagree.LABEL: self._line_agrees_cell(),
            lowtotal.LABEL: "WOULD SKIP" if self.low_total_under else "",
            "Notes": "; ".join(self.reasons),
        }


def save_json(recs: list[Recommendation], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for r in recs:
        d = asdict(r)
        d["game_date"] = r.game_date.isoformat()
        d["tier"] = r.tier.value
        d["brief"] = None if r.brief is None else r.brief.to_dict()
        payload.append(d)
    path.write_text(json.dumps(payload, indent=2))


def load_json(path: Path) -> list[Recommendation]:
    raw = json.loads(path.read_text())
    out: list[Recommendation] = []
    for d in raw:
        d = dict(d)
        d["game_date"] = Date.fromisoformat(d["game_date"])
        d["tier"] = Tier(d["tier"])
        brief = d.get("brief")
        d["brief"] = GameBrief.from_dict(brief) if isinstance(brief, dict) else None
        out.append(Recommendation(**d))
    return out
