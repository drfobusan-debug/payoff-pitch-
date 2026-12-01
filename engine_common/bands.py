"""One graded-only band's read: flat 1u on every bet in a slice of the board.

Shared by every engine's audit. Rows on one game move together, so the SE and
the halves are taken over per-game sums. Units are judged against what the
market itself expects of the same bets at the card's price (``expected``: the
no-vig consensus applied to the payout, so a band of heavy favourites expects
to lose the vig); a band earns a call only at >= ``MIN_N`` games: "wins" needs
the excess above ``CALL_SE`` standard errors with both halves of the ledger
(date order) positive; "loses" is the mirror. Many bands are read at once, so
about one in twenty sits past 2 SE by chance.

Beating the market's expectation is not the same as beating the price: a band
whose excess clears the bar while its realised ROI is negative, or whose
close-implied ROI (devigged close × price taken − 1, the stake bar's metric)
has a lower bound at or below zero, is read as "beats the fair, not the price"
and is no rule candidate. ``close_rois`` carries that per bet, for the bets
with a timely close.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

MIN_N = (
    150  # 30 bands run at once: at 100 games one 2-SE draw a month is expected; 150 asks for more
)
CALL_SE = 2.0
# Chance a band with no edge is called either way at CALL_SE (normal tails, before the halves check).
FALSE_CALL = math.erfc(CALL_SE / math.sqrt(2))


@dataclass
class BandRead:
    name: str
    pnls: list[float] = field(default_factory=list)  # one per bet, date order
    games: list[float] = field(default_factory=list)  # P&L summed per game, date order
    expected: list[float] = field(default_factory=list)  # market-expected P&L per bet, if priced
    expected_games: list[float] = field(
        default_factory=list
    )  # the same summed per game, aligned to ``games``
    close_rois: list[float] = field(
        default_factory=list
    )  # close-implied ROI per bet with a timely close (promotion.close_roi)
    mirror_of: str = ""  # an earlier band holding the other side of the same games: not a separate test

    @property
    def _by_game(self) -> list[float]:
        return self.games or self.pnls

    @property
    def _excess_by_game(self) -> list[float]:
        """Per-game P&L less what the market expected of it; raw P&L when the band carries no prices."""
        g = self._by_game
        e = self.expected_games if self.games else self.expected
        if len(e) != len(g):
            return g
        return [a - b for a, b in zip(g, e, strict=True)]

    @property
    def n(self) -> int:
        return len(self.pnls)

    @property
    def units(self) -> float:
        return sum(self.pnls)

    @property
    def roi(self) -> float:
        return self.units / self.n if self.n else 0.0

    @property
    def se(self) -> float:
        """SE of the excess over the market, over per-game sums."""
        g = self._excess_by_game
        n = len(g)
        if n < 2:
            return float("nan")
        m = sum(g) / n
        return math.sqrt(sum((p - m) ** 2 for p in g) / (n - 1) * n)

    @property
    def market_units(self) -> float:
        """What the market expects these bets to make at the card's price."""
        return sum(self.expected)

    @property
    def excess(self) -> float:
        return self.units - self.market_units

    @property
    def halves(self) -> tuple[float, float]:
        """Excess over the market in each half of the ledger (date order)."""
        g = self._excess_by_game
        h = len(g) // 2
        return sum(g[:h]), sum(g[h:])

    @property
    def close_n(self) -> int:
        return len(self.close_rois)

    @property
    def close_roi(self) -> float:
        """Mean close-implied ROI of the band's bets at the price taken."""
        return sum(self.close_rois) / self.close_n if self.close_n else 0.0

    @property
    def close_roi_lo(self) -> float:
        """Lower 95% bound of the close-implied ROI (per bet, as the stake bar reads it)."""
        n = self.close_n
        if n < 2:
            return float("-inf")
        m = self.close_roi
        se = math.sqrt(sum((c - m) ** 2 for c in self.close_rois) / (n - 1) / n)
        return m - 1.96 * se

    @property
    def beats_price(self) -> bool | None:
        """Realised ROI >= 0 and close-implied ROI lower bound > 0; None without closes."""
        if not self.close_rois:
            return None
        return self.roi >= 0 and self.close_roi_lo > 0

    @property
    def price_read(self) -> str:
        if not self.close_rois:
            return "no close read"
        lo = f"{self.close_roi_lo:+.1%}" if self.close_n >= 2 else "n/a"
        return f"close-EV {self.close_roi:+.1%} (lo {lo}, n={self.close_n})"

    @property
    def record(self) -> str:
        return f"{sum(p > 0 for p in self.pnls)}-{sum(p < 0 for p in self.pnls)}"

    @property
    def verdict(self) -> str:
        if self.mirror_of:
            return f"mirror of {self.mirror_of}"
        games = len(self._by_game)
        if games < MIN_N:
            return f"probation ({games}/{MIN_N} games)"
        if self.excess > CALL_SE * self.se and min(self.halves) > 0:
            if self.beats_price is False:
                return "beats the fair, not the price"
            return "wins: clears the bar"
        if -self.excess > CALL_SE * self.se and max(self.halves) < 0:
            return "loses: refusal candidate"
        return "no edge"


def expected_false_calls(reads: list[BandRead] | tuple[BandRead, ...]) -> tuple[int, float, int]:
    """(bands read at ``MIN_N``+ games, mirrors counted once; calls expected by chance alone; calls made)."""
    tested = [b for b in reads if not b.mirror_of and len(b._by_game) >= MIN_N]
    called = sum(b.verdict not in ("no edge",) for b in tested)
    return len(tested), len(tested) * FALSE_CALL, called


__all__ = ["CALL_SE", "FALSE_CALL", "MIN_N", "BandRead", "expected_false_calls"]
