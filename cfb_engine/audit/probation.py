"""Probation: grade every market and every screen, and say when to act.

This exists because of a mistake the MLB engine made repeatedly and this one has
not yet had the chance to. Screens and reopenings there were decided on 30-60
graded buys -- a price floor fitted on 34 minus-money bets, a market reopened on
50 buys running +25.7% -- and on the first slate after shipping, the floor
refused thirteen bets that went 10-3 while the reopened market lost 34.2% of
stake. A 50-bet cell is not evidence, and the way to stop trusting one is not to
resolve to be more careful; it is to delegate the decision to a rule that cannot
be talked round.

Two symmetric questions, asked of the ledger rather than of anybody's judgement:

* **a market on probation** -- since it was last changed, are its buys losing?
* **a screen on probation** -- are the picks it refuses winning?

A screen that keeps deleting winners is as expensive as a market that keeps
losing, and neither shows up in a scorecard that only counts the bets we made.
That matters more here than in baseball, because this engine ships with screens
switched off *on measured null results* (``CFBE_VSIN_HFA``, ``CFBE_STABILITY``,
``CFBE_INJURY_QB_PTS``) and with the drift gate measuring rather than vetoing --
those are decisions to keep re-testing, not settled facts.

The bar for acting is deliberately not a p-value. Three conditions, all required:

1. **Volume.** ``min_n`` graded bets, default 100. Below that the verdict is
   ``WATCHING`` and nothing happens, however bad the number looks. A Saturday
   contributes roughly 20-50 buys, so this is a few weeks rather than a season --
   which is the whole reason the bar can be this low: at ~800 games a year,
   waiting for ROI significance means waiting years.
2. **Size.** The mean per-unit return must be worse than zero by more than one
   standard error. One, not the 1.96 of a 5% test: this is a stop-loss under
   asymmetric cost, where continuing to bet a losing market is not the safe
   option, so demanding proof beyond reasonable doubt has its own price.
3. **Consistency across time.** Both halves of the window must agree. This is
   the condition that does the real work, and it is here because it is what
   caught every false finding the MLB engine produced -- a run line that went
   +34.5% in July and -11.9% in August, arrows fitted to a window's edge. A
   pooled average over a window whose halves disagree is an artefact of where the
   window was cut.

The same three tests also grade a screen that does not exist yet
(:func:`candidate_probation`): a proposed price band or drift floor is judged on
the buys it *would* have refused, before it is allowed to refuse one for real.
A floor is normally proposed with a pooled ROI over the cell it was found in,
which is exactly the number the consistency test exists to distrust.

Nothing here changes a bet by itself. It emits findings, and a market it
condemns is shut by an explicit config change with the verdict quoted as the
reason -- so the decision stays reviewable and reversible.

One limit worth knowing when reading an early report: screen verdicts need the
``pass_gate`` attribution, and the audit grades the *saved* card, so refusals
only accumulate from the first slate whose predictions carry the column. Until
then the screen table is nearly empty -- which is a gap in the data, not a clean
bill of health for the screens.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean, stdev

from cfb_engine.audit.grade import PUSH
from cfb_engine.audit.ledger import LedgerEntry
from cfb_engine.market import (
    atscontext,
    atsline,
    gradedonly,
    lineagree,
    lowtotal,
    unitranks,
    yppmatch,
)
from cfb_engine.market.odds import american_to_decimal
from cfb_engine.market.tiers import Tier

# One Saturday contributes roughly 20-50 buys, so 100 is a few weeks rather than
# a season: long enough that a single bad slate cannot carry it, short enough to
# act inside the same month.
DEFAULT_MIN_N = 100
# Screen refusals accumulate faster than buys (a screen sees everything the EV
# floor let through), but they are counterfactual -- graded at a price we never
# actually took -- so they get the same bar rather than a lower one.
DEFAULT_MIN_REFUSED = 100
# Size bar: the excess over the market must clear this many of its own standard
# errors. One SE let a 30-rule table print a false "finding" every few weeks.
CALL_SE = 2.0

# Unlike the MLB engine, this one has no retired feature basis to start the
# window at: there is no graded CFB history at all yet, so the default window is
# everything and the first verdicts will be WATCHING for weeks. When a screen is
# changed on the strength of a verdict, pass the date of that change as ``since``
# so the old regime's record cannot vouch for the new one.
ALL_HISTORY = ""

WATCHING = "WATCHING"  # not enough graded bets to judge
CLEAR = "CLEAR"  # judged, and not condemned
SHUT = "SHUT"  # market losing on all three tests
LIFT = "LIFT"  # screen refusing winners on all three tests
SHIP = "SHIP"  # proposed screen refusing losers on all three tests
PROMOTE = "PROMOTE"  # proposed upgrade or rule whose picks win on all three tests

_BUY = frozenset({Tier.STRONG.value, Tier.MODERATE.value})

# Attributions that are not screens anyone can lift: the absence of a market is
# not a decision, and a tier downgrade is an adjustment rather than a refusal.
_NOT_SCREENS = frozenset({"", "unpriced", "tier_downgrade"})


def _min_n() -> int:
    return int(os.environ.get("CFBE_PROBATION_MIN_N", DEFAULT_MIN_N))


def _min_refused() -> int:
    return int(os.environ.get("CFBE_PROBATION_MIN_REFUSED", DEFAULT_MIN_REFUSED))


@dataclass
class Probation:
    """One market's or one screen's verdict."""

    name: str
    kind: str  # "market" | "screen" | "candidate" | "upgrade" | "rule"
    n: int
    roi: float  # mean per-unit return
    se: float  # standard error of the mean excess over the market
    first_half: float  # ROI over the older half of the window
    second_half: float  # ROI over the newer half
    status: str
    finding: str
    # Mean per-unit return less what the market expected at the price taken:
    # the number the verdict is read on, so a -300 band cannot "lose" on vig.
    excess: float = 0.0

    @property
    def actionable(self) -> bool:
        return self.status in (SHUT, LIFT, SHIP, PROMOTE)


def _would_buy(e: LedgerEntry) -> bool:
    """A buy, or one a graded-only market refused only for being graded only."""
    return e.tier in _BUY or gradedonly.is_gate(e.pass_gate)


def _decided(entries: list[LedgerEntry]) -> list[LedgerEntry]:
    """Graded rows carrying a real price, pushes excluded.

    Pushes matter more in football than in baseball -- a spread or total lands on
    the number often enough that counting them as zero-return bets would dilute
    every ROI here toward nothing.
    """
    return [e for e in entries if e.result != PUSH and e.odds is not None]


def market_expected(e: LedgerEntry) -> float:
    """What a flat 1u at the price taken returns on average if the no-vig price is right.

    ``fair_prob x (dec - 1) - (1 - fair_prob)``: the hold the book charged, as a
    negative number. Zero when the row carries no fair price, so an unpriced
    band falls back to the raw-return baseline.
    """
    if e.fair_prob is None or e.odds is None:
        return 0.0
    return e.fair_prob * (american_to_decimal(e.odds) - 1.0) - (1.0 - e.fair_prob)


def _excess(entries: list[LedgerEntry]) -> list[float]:
    return [e.pnl - market_expected(e) for e in entries]


def _mean_se(values: list[float]) -> tuple[float, float]:
    """Mean and its standard error over the individual bets.

    The unit of variance is the individual bet, not the day: a market's ROI is an
    average of one-unit stakes, so its uncertainty is the spread of those returns
    over the root of their count. Reporting ROI without this is how a 50-bet cell
    comes to look like a finding.
    """
    if not values:
        return 0.0, 0.0
    mean = fmean(values)
    if len(values) < 2:
        return mean, 0.0
    return mean, stdev(values) / (len(values) ** 0.5)


def _halves(entries: list[LedgerEntry]) -> tuple[list[LedgerEntry], list[LedgerEntry]]:
    """Split chronologically into an older and a newer half.

    Split on row order after sorting by date, not on the calendar midpoint:
    slates differ enormously in size in college football (a 60-game Saturday
    against a three-game Thursday), and a calendar split can put 80% of the bets
    on one side and then call the other side unstable.
    """
    ordered = sorted(entries, key=lambda e: e.date)
    mid = len(ordered) // 2
    return ordered[:mid], ordered[mid:]


def _mean(entries: list[LedgerEntry]) -> float:
    return fmean([e.pnl for e in entries]) if entries else 0.0


def _mean_excess(entries: list[LedgerEntry]) -> float:
    return fmean(_excess(entries)) if entries else 0.0


def _judge(
    name: str,
    kind: str,
    entries: list[LedgerEntry],
    min_n: int,
    *,
    losing_is_bad: bool,
) -> Probation:
    """Apply the three tests. ``losing_is_bad`` flips them for screens.

    For a market we act when its buys lose. For a screen we act when the picks it
    refused *won* -- the same arithmetic with the sign reversed, because a
    screen's refusals are graded as the bets we would have made.
    """
    n = len(entries)
    roi = _mean(entries)
    excess, se = _mean_se(_excess(entries))
    older, newer = _halves(entries)
    h1, h2 = _mean(older), _mean(newer)
    x1, x2 = _mean_excess(older), _mean_excess(newer)
    sign = -1.0 if losing_is_bad else 1.0
    label = {
        "market": "buys",
        "screen": "refusals",
        "upgrade": "buys it would upgrade",
        "rule": "games it would bet",
    }.get(kind, "buys it would refuse")

    if n < min_n:
        return Probation(
            name,
            kind,
            n,
            roi,
            se,
            h1,
            h2,
            WATCHING,
            f"{name}: {n} graded {label} ({roi * 100:+.1f}%) -- under the {min_n} "
            "needed to judge; no action",
            excess,
        )
    # Condition 2: worse (or better, for a screen) than the market by over CALL_SE SEs.
    beyond_se = sign * excess > CALL_SE * se if se > 0 else sign * excess > 0
    # Condition 3: both halves agree, on the same excess.
    consistent = sign * x1 > 0 and sign * x2 > 0
    if beyond_se and consistent:
        status = {
            "market": SHUT,
            "screen": LIFT,
            "candidate": SHIP,
            "upgrade": PROMOTE,
            "rule": PROMOTE,
        }[kind]
        verb = {
            "market": f"losing {abs(roi) * 100:.1f}% of stake",
            "screen": f"refusing winners at {roi * 100:+.1f}%",
            "candidate": f"losing {abs(roi) * 100:.1f}% of stake",
            "upgrade": f"winning {roi * 100:+.1f}% of stake",
            "rule": f"winning {roi * 100:+.1f}% of stake",
        }[kind]
        act = {
            "market": f"shut {name} until the refit",
            "screen": f"lift {name}; it is deleting money",
            "candidate": f"ship {name}",
            "upgrade": f"promote {name}",
            "rule": f"promote {name}",
        }[kind]
        return Probation(
            name,
            kind,
            n,
            roi,
            se,
            h1,
            h2,
            status,
            f"{name}: {n} {label} {verb}, {excess * 100:+.1f}% vs the market (se {se * 100:.1f}), "
            f"{h1 * 100:+.1f}% then {h2 * 100:+.1f}% across the halves -> {act}",
            excess,
        )
    why = (
        "the halves disagree"
        if not consistent
        else f"inside {CALL_SE:.0f} standard errors of the market"
    )
    return Probation(
        name,
        kind,
        n,
        roi,
        se,
        h1,
        h2,
        CLEAR,
        f"{name}: {n} {label} at {roi * 100:+.1f}%, {excess * 100:+.1f}% vs the market "
        f"(se {se * 100:.1f}), {h1 * 100:+.1f}% then {h2 * 100:+.1f}% -- {why}; no action",
        excess,
    )


def market_probation(
    entries: list[LedgerEntry],
    since: str | None = None,
    min_n: int | None = None,
) -> list[Probation]:
    """Verdict per market, over its buys only."""
    bar = _min_n() if min_n is None else min_n
    floor = ALL_HISTORY if since is None else since
    rows = [e for e in _decided(entries) if e.tier in _BUY and e.date >= floor]
    by_market: dict[str, list[LedgerEntry]] = {}
    for e in rows:
        by_market.setdefault(e.market, []).append(e)
    out = [_judge(m, "market", es, bar, losing_is_bad=True) for m, es in sorted(by_market.items())]
    return sorted(out, key=lambda p: (p.status != SHUT, p.roi))


def screen_probation(
    entries: list[LedgerEntry],
    since: str | None = None,
    min_n: int | None = None,
) -> list[Probation]:
    """Verdict per screen, over the priced picks it refused."""
    bar = _min_refused() if min_n is None else min_n
    floor = ALL_HISTORY if since is None else since
    rows = [
        e for e in _decided(entries) if (e.pass_gate or "") not in _NOT_SCREENS and e.date >= floor
    ]
    by_gate: dict[str, list[LedgerEntry]] = {}
    for e in rows:
        by_gate.setdefault(e.pass_gate or "", []).append(e)
    out = [_judge(g, "screen", es, bar, losing_is_bad=False) for g, es in sorted(by_gate.items())]
    return sorted(out, key=lambda p: (p.status != LIFT, -p.roi))


@dataclass(frozen=True)
class CandidateScreen:
    """A screen that does not exist yet, expressed as "would this row be refused?".

    ``refuses`` is evaluated against graded buys, so a candidate is graded on the
    money it would have saved rather than on the cell it was spotted in.
    """

    name: str
    refuses: Callable[[LedgerEntry], bool]
    rationale: str


def _drift_worse_than(floor: float) -> Callable[[LedgerEntry], bool]:
    """Refuse a buy the market moved *against* by more than ``floor``.

    ``drift`` is signed toward the side bet, so an adverse move is negative.
    """

    def refuses(e: LedgerEntry) -> bool:
        return e.drift is not None and e.drift <= -abs(floor)

    return refuses


def _open_drift_worse_than(floor: float) -> Callable[[LedgerEntry], bool]:
    """:func:`_drift_worse_than`, measured from the opener capture instead."""

    def refuses(e: LedgerEntry) -> bool:
        return e.open_drift is not None and e.open_drift <= -abs(floor)

    return refuses


def _run_up_over(ceiling: float) -> Callable[[LedgerEntry], bool]:
    """Refuse a buy the market had already run up toward before we took it.

    The mirror of the adverse test, and the less intuitive one: a number moving
    our way before we bet looks like confirmation, but it means the edge we are
    pricing has already been paid out to whoever moved it, and in the MLB ledger
    that group of bets underperformed.
    """

    def refuses(e: LedgerEntry) -> bool:
        return e.drift is not None and e.drift >= abs(ceiling)

    return refuses


def _shorter_than(ceiling: float) -> Callable[[LedgerEntry], bool]:
    """Refuse buys priced shorter than ``ceiling`` (a negative American number).

    The other half of the price band in :mod:`cfb_engine.market.priceband`. A
    short favourite has to be right about a near-certainty to earn anything, so
    most of the stake sits on the one outcome the price says will not happen.
    """

    def refuses(e: LedgerEntry) -> bool:
        return e.odds is not None and e.odds < ceiling

    return refuses


def _divergence_under(floor: float) -> Callable[[LedgerEntry], bool]:
    """Refuse moneyline buys whose handle-minus-tickets split is under ``floor``.

    The live gate in :mod:`cfb_engine.market.mlsharp` only asks the money to keep
    pace with the tickets (divergence >= 0). MLB's winning moneyline buys averaged
    +19.7 points of divergence against -2.6 for losers, which argues for a real
    floor rather than a tie-break -- but that is MLB's number, so the stricter bar
    accrues here and ships only if the CFB ledger says so.
    """

    def refuses(e: LedgerEntry) -> bool:
        return e.market == "game_ml" and e.sharp_div is not None and e.sharp_div < floor

    return refuses


def _low_total_under(e: LedgerEntry) -> bool:
    return lowtotal.refuses(e.market, e.selection, e.line)


def _g5_only_spread(e: LedgerEntry) -> bool:
    return atscontext.g5_only(e.market, e.conf_tier)


def _top25_spread(e: LedgerEntry) -> bool:
    return atscontext.ranked_game(e.market, e.top25)


def _mid_dog_spread(e: LedgerEntry) -> bool:
    return atsline.mid_dog(e.market, e.line)


def _mid_favourite_spread(e: LedgerEntry) -> bool:
    return atsline.mid_favourite(e.market, e.line)


def _road_dog_spread(e: LedgerEntry) -> bool:
    return atsline.road_dog(e.market, e.line, e.matchup, e.selection)


def _home_dog_spread(e: LedgerEntry) -> bool:
    return atsline.home_dog(e.market, e.line, e.matchup, e.selection)


def _weak_game_spread(e: LedgerEntry) -> bool:
    return unitranks.weak_game(e.market, e.date, e.unit_ranks, e.opp_unit_ranks)


def _elite_defense_ml(e: LedgerEntry) -> bool:
    return e.date >= unitranks.ELITE_DEF_FROM and unitranks.elite_defense(
        e.market, e.unit_ranks, e.opp_unit_ranks
    )


def _elite_defense_price_end_ml(e: LedgerEntry) -> bool:
    return e.date >= unitranks.ELITE_DEF_FROM and unitranks.elite_defense_price_end(
        e.market, e.odds, e.unit_ranks, e.opp_unit_ranks
    )


def _ev_under(floor: float) -> Callable[[LedgerEntry], bool]:
    def refuses(e: LedgerEntry) -> bool:
        return e.ev is not None and e.ev < floor

    return refuses


def _is_moderate(e: LedgerEntry) -> bool:
    return e.tier == Tier.MODERATE.value


def _big_dog_spread(e: LedgerEntry) -> bool:
    return atsline.big_dog(e.market, e.line)


# The candidates asked of every audit, rather than settled once in a chat
# message. Each is a screen someone has a good story for; the point of keeping
# them here is that the three tests, not the story, decide whether it ships.
CANDIDATE_SCREENS: tuple[CandidateScreen, ...] = (
    # The drift gate's veto half. It ships measuring only, because there was no
    # graded CFB row to set a threshold from when it was built -- this is how
    # that threshold gets set, out of the ledger instead of out of MLB's numbers.
    CandidateScreen(
        "drift_refuse_adverse_2pct",
        _drift_worse_than(0.02),
        "the number moved against us before we bet it",
    ),
    # The same veto from the opener capture: the move the day's first board
    # cannot see, because the card is priced hours after it.
    CandidateScreen(
        "open_drift_refuse_adverse_2pct",
        _open_drift_worse_than(0.02),
        "the number moved against us between the opener and the bet",
    ),
    CandidateScreen(
        "drift_refuse_run_up_2pct",
        _run_up_over(0.02),
        "the edge was already paid out to whoever moved the line",
    ),
    # The +200 moneyline ceiling is no longer a candidate: it is live in
    # ``priceband.MARKET_DEFAULTS``, so it refuses rather than accrues, and
    # ``screen_probation`` grades it under ``price_too_long``. Kept here as a
    # candidate it would read ``n=0`` forever, which is not the same as CLEAR.
    # The price band's short end, graded before it is allowed to refuse anything.
    CandidateScreen(
        "price_refuse_shorter_than_-250",
        _shorter_than(-250.0),
        "a short favourite risks most of the stake on the outcome the price denies",
    ),
    # The live sharp-money gate refuses at 0; this asks whether the bar belongs
    # higher. Grading it needs slates whose saved card carries ``sharp_div``.
    CandidateScreen(
        "ml_refuse_divergence_under_+5",
        _divergence_under(5.0),
        "the money is on this side, but no harder than the ticket count is",
    ),
    CandidateScreen(
        lowtotal.RULE_NAME,
        _low_total_under,
        "an Under on a low total fights the Over lean low totals carry",
    ),
    CandidateScreen(
        atscontext.G5_ONLY_RULE,
        _g5_only_spread,
        "the ratings rest on thinner schedules when neither side is Power 4",
    ),
    CandidateScreen(
        atsline.MID_DOG_RULE,
        _mid_dog_spread,
        "a dog getting 7.5 to 14 points lost money on the 2026 ledger",
    ),
    CandidateScreen(
        atsline.MID_FAV_RULE,
        _mid_favourite_spread,
        "a favourite laying 3.5 to 7 points lost money on the 2026 ledger",
    ),
    CandidateScreen(
        unitranks.WEAK_GAME_RULE,
        _weak_game_spread,
        "both teams' unit ranks average 72 or worse",
    ),
    CandidateScreen(
        unitranks.ELITE_DEF_RULE,
        _elite_defense_ml,
        "a moneyline on a top-25 defense, run defense or pass defense the opponent lacks",
    ),
    CandidateScreen(
        unitranks.ELITE_DEF_PRICE_RULE,
        _elite_defense_price_end_ml,
        "the same moneyline at +110 or longer, or -300 or shorter (italic on the slate)",
    ),
    # Whether the buy bar belongs higher: the ledger's EV bands and tiers both
    # put the profit above it, but neither split has been judged on its own.
    CandidateScreen(
        "buy_refuse_ev_under_5pct",
        _ev_under(0.05),
        "a buy whose model edge is under 5% (the bar raised to 5%)",
    ),
    CandidateScreen(
        "buy_refuse_moderate",
        _is_moderate,
        "a Moderate buy (Strong buys only)",
    ),
)


@dataclass(frozen=True)
class CandidateUpgrade:
    """A proposed promotion to Strong, expressed as "would this buy be upgraded?".

    The mirror of :class:`CandidateScreen`: graded on the buys it picks out, and
    promoted only if those buys *win* on the same three tests. Tiers do not change
    stakes here, so the claim being tested is that these buys are profitable in
    their own right, not merely better than the rest.
    """

    name: str
    promotes: Callable[[LedgerEntry], bool]
    rationale: str


def _drift_at_least(floor: float, *, opener: bool) -> Callable[[LedgerEntry], bool]:
    """Pick out a buy the market had already moved toward by ``floor`` or more."""

    def promotes(e: LedgerEntry) -> bool:
        d = e.open_drift if opener else e.drift
        return d is not None and d >= abs(floor)

    return promotes


# Line movement agreeing with the buy, known before the bet. On the 2026 ledger
# the model's sides the line had already come to won 56.2% against a 48.9% price
# (n=105, four Saturdays), but the markets disagreed with each other, so it
# accrues here rather than in the tier.
CANDIDATE_UPGRADES: tuple[CandidateUpgrade, ...] = (
    CandidateUpgrade(
        "drift_upgrade_agrees_2pct",
        _drift_at_least(0.02, opener=False),
        "the line had come to our side since the day's first board",
    ),
    CandidateUpgrade(
        "open_drift_upgrade_agrees_2pct",
        _drift_at_least(0.02, opener=True),
        "the line had come to our side since the opener",
    ),
    CandidateUpgrade(
        atscontext.TOP25_RULE,
        _top25_spread,
        "the spread is on a game with an AP Top 25 team in it",
    ),
    CandidateUpgrade(
        atsline.BIG_DOG_RULE,
        _big_dog_spread,
        "a dog getting 14.5 points or more, where the unbet dogs lose",
    ),
    CandidateUpgrade(
        atsline.ROAD_DOG_RULE,
        _road_dog_spread,
        "a spread dog that is the listed road team",
    ),
    CandidateUpgrade(
        atsline.HOME_DOG_RULE,
        _home_dog_spread,
        "a spread dog that is the listed home team",
    ),
)


def upgrade_probation(
    entries: list[LedgerEntry],
    upgrades: tuple[CandidateUpgrade, ...] = CANDIDATE_UPGRADES,
    since: str | None = None,
    min_n: int | None = None,
) -> list[Probation]:
    """Verdict per proposed upgrade, over the graded buys it would promote.

    A graded-only market's would-be buys count, so its candidates keep grading.
    """
    bar = _min_n() if min_n is None else min_n
    floor = ALL_HISTORY if since is None else since
    rows = [e for e in _decided(entries) if _would_buy(e) and e.date >= floor]
    out: list[Probation] = []
    for u in upgrades:
        verdict = _judge(
            u.name, "upgrade", [e for e in rows if u.promotes(e)], bar, losing_is_bad=False
        )
        if verdict.status == PROMOTE:
            verdict.finding = f"{verdict.finding} ({u.rationale})"
        out.append(verdict)
    return sorted(out, key=lambda p: (p.status != PROMOTE, -p.roi))


@dataclass(frozen=True)
class CandidateRule:
    """A proposed bet of its own, graded on every priced row it picks, buy or not.

    Unlike an upgrade it does not ride on the engine's buy tiers, so its sample
    grows with the board rather than with the buys.
    """

    name: str
    picks: Callable[[LedgerEntry], bool]
    rationale: str


def _totals_line_agrees(e: LedgerEntry) -> bool:
    return lineagree.line_agrees(e.market, e.model_prob, e.fair_prob, e.open_drift, e.drift)


def _ypp_tag(tag: str) -> Callable[[LedgerEntry], bool]:
    def picks(e: LedgerEntry) -> bool:
        return yppmatch.picks(tag, e.market, e.selection, e.ypp_tags)

    return picks


def _ypp_over(e: LedgerEntry) -> bool:
    return e.date >= yppmatch.OVER_FROM and yppmatch.picks(
        yppmatch.MATCHUP_TOP, e.market, e.selection, e.ypp_tags, side="Over"
    )


def _unit_top25(unit: str, market: str) -> Callable[[LedgerEntry], bool]:
    def picks(e: LedgerEntry) -> bool:
        return unitranks.picks(unit, market, e.market, e.unit_ranks, e.opp_unit_ranks)

    return picks


CANDIDATE_RULES: tuple[CandidateRule, ...] = (
    CandidateRule(
        lineagree.RULE_NAME,
        _totals_line_agrees,
        "the total had moved toward the model's side before the bet",
    ),
)

# Top-25 units, ranked on games before the slate (``cfb_engine.market.unitranks``).
UNIT_RULES: tuple[CandidateRule, ...] = tuple(
    CandidateRule(
        unitranks.rule_name(unit, market),
        _unit_top25(unit, market),
        f"the side has a top-{unitranks.TOP_N} {unitranks.LABELS[unit]} and the opponent does not",
    )
    for unit in unitranks.UNITS
    for market in unitranks.MARKETS
)


# Totals Unders in high-YPP games, tagged on stats before the slate
# (``cfb_engine.market.yppmatch``).
YPP_RULES: tuple[CandidateRule, ...] = (
    *(
        CandidateRule(yppmatch.RULE_NAMES[tag], _ypp_tag(tag), yppmatch.RATIONALES[tag])
        for tag in yppmatch.TAGS
    ),
    CandidateRule(yppmatch.OVER_RULE, _ypp_over, yppmatch.OVER_RATIONALE),
)


def rule_probation(
    entries: list[LedgerEntry],
    rules: tuple[CandidateRule, ...] = CANDIDATE_RULES,
    since: str | None = None,
    min_n: int | None = None,
) -> list[Probation]:
    """Verdict per proposed rule, over every graded row it picks."""
    bar = _min_n() if min_n is None else min_n
    floor = ALL_HISTORY if since is None else since
    rows = [e for e in _decided(entries) if e.date >= floor]
    out: list[Probation] = []
    for r in rules:
        verdict = _judge(r.name, "rule", [e for e in rows if r.picks(e)], bar, losing_is_bad=False)
        if verdict.status == PROMOTE:
            verdict.finding = f"{verdict.finding} ({r.rationale})"
        out.append(verdict)
    return sorted(out, key=lambda p: (p.status != PROMOTE, -p.roi))


def candidate_probation(
    entries: list[LedgerEntry],
    candidates: tuple[CandidateScreen, ...] = CANDIDATE_SCREENS,
    since: str | None = None,
    min_n: int | None = None,
) -> list[Probation]:
    """Verdict per proposed screen, over the graded buys it would have refused.

    A graded-only market's would-be buys count, so its candidates keep grading.

    Same three tests as a live market, because a candidate is the same claim: the
    rows in here lose. ``SHIP`` means they lose by more than a standard error in
    both halves of the window; anything else means the floor is a fit to where
    the window was cut, and the answer is to keep grading rather than to ship it
    and find out.
    """
    bar = _min_n() if min_n is None else min_n
    floor = ALL_HISTORY if since is None else since
    rows = [e for e in _decided(entries) if _would_buy(e) and e.date >= floor]
    out: list[Probation] = []
    for c in candidates:
        verdict = _judge(
            c.name, "candidate", [e for e in rows if c.refuses(e)], bar, losing_is_bad=True
        )
        if verdict.status == SHIP:
            # Carry the story into the finding, so a shipped screen arrives with
            # the reason it was proposed beside the number that justified it.
            verdict.finding = f"{verdict.finding} ({c.rationale})"
        out.append(verdict)
    return sorted(out, key=lambda p: (p.status != SHIP, p.roi))


def probation_rows(entries: list[LedgerEntry], since: str | None = None) -> list[Probation]:
    """Every verdict, markets first, then live screens, then candidates and rules."""
    return [
        *market_probation(entries, since),
        *screen_probation(entries, since),
        *candidate_probation(entries, since=since),
        *upgrade_probation(entries, since=since),
        *rule_probation(entries, since=since),
        *rule_probation(entries, UNIT_RULES, since=since),
        *rule_probation(entries, YPP_RULES, since=since),
    ]


def probation_findings(entries: list[LedgerEntry], since: str | None = None) -> list[str]:
    """Actionable verdicts only.

    Deliberately silent when nothing has crossed the bar. A monitor that prints a
    paragraph every morning is a monitor nobody reads, and the whole point of it
    is to be believed on the day it does speak.
    """
    return [p.finding for p in probation_rows(entries, since) if p.actionable]
