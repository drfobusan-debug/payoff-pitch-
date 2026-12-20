"""One row per selection, kept forever, and what the rows are allowed to prove.

Three decisions carried over from the MLB ledger, each of which was learned the
expensive way:

**Rejections are rows.** A screen that only leaves fingerprints on the bets it
approves cannot be graded. Every veto is persisted in ``screens`` on a
``Tier.PASS`` row, so "did ``model_disagrees`` remove winners?" is a query.

**PPV and NPV are scored against the unconditional base rate, not against zero.**
A 52% win rate is not a skill on a market whose base rate is 50%. Every metrics
row therefore carries ``base_rate`` and the lift over it, and ``required_win_pct``
-- the mean 1/decimal of the bets counted -- because a win rate quoted without the
bar it had to clear reads as a success while losing money.

**One position per line.** The same line at two books is one bet; pooling both
double-counts it in ROI and in every confusion matrix. The market layer collapses
to the best price before anything reaches here.

CLV is stored in probability points against the closing number, on the side
actually taken, and it is the primary measurement for this engine rather than a
footnote: with the mean pinned to the market by phase 3, what is being tested is
whether the *execution* is any good, and beating the close is the only clean read
on that available before hundreds of graded bets exist.

Which makes the *close* a number worth being pedantic about. A price seen days
before kickoff is not a closing price, so the stamp is provisional until the game
starts: :func:`apply_close` may be called repeatedly and each call replaces the
previous number, while :func:`close_is_final` reports when kickoff has passed and
the row must never be touched again. The MLB engine measured CLV against
whichever price it happened to see first for months, which flattered every bet the
market later moved toward and hid the ones it moved away from.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import date as Date
from datetime import datetime, timezone
from pathlib import Path

from nfl_engine.market.ev import MONEYLINE, SPREAD, TOTAL, PricedBet, ev
from nfl_engine.market.fair import DEFAULT_METHOD, devig
from nfl_engine.market.odds import american_to_decimal, american_to_prob
from nfl_engine.market.screens import Tier, tier_of

WIN, LOSS, PUSH, VOID = "win", "loss", "push", "void"
OVER, UNDER = "over", "under"
ENGINE = "engine"
# Every row records whether money was at risk. Nothing in this repository writes
# LIVE: the dry run has no staking path at all, and the column exists so that the
# day one is added, a paper record cannot be quoted as a real one by accident.
PAPER, LIVE = "paper", "live"

log = logging.getLogger(__name__)

# Control characters a feed can carry into a team or player name. CSV refuses to
# write them and Excel refuses to hold them, so a single stray byte in a name is
# otherwise enough to stop the engine persisting a row it has already priced.
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def scrub_text(value: str) -> str:
    return CONTROL_CHARS.sub("", value)


def scrub(value: object) -> object:
    """Drop control characters from text, leave everything else alone."""
    return scrub_text(value) if isinstance(value, str) else value


@dataclass
class LedgerEntry:
    season: int
    week: int
    date: str
    matchup: str
    market: str  # moneyline | spread | total
    side: str  # team abbrev, or over/under
    line: float | None
    book: str
    odds: float | None  # american, at the price actually taken
    opposite_odds: float | None  # the other side at the same book, for the fade
    tier: str
    model_prob: float  # the simulator's conditional probability
    fair_prob: float | None  # de-vigged consensus on the same line
    ev_model: float | None
    ev_fair: float | None  # the execution edge this row was bought for
    paired_books: int
    # Which vetoes fired, semicolon-joined. Empty on a bought row.
    screens: str = ""
    result: str = ""  # win | loss | push | void
    pnl: float = 0.0  # net units on a 1u stake
    home_score: int | None = None
    away_score: int | None = None
    # Closing line value on the side taken: the closing price, its no-vig
    # probability, the probability points the market moved our way, and the EV of
    # our price under the closing probability.
    close_odds: float | None = None
    close_prob: float | None = None
    clv: float | None = None
    clv_ev: float | None = None
    # When the stamped closing price was seen. A close is only a close if it was
    # taken near kickoff, so the stamp carries its own timestamp and can be
    # audited -- and replaced, until the game starts.
    close_captured_at: str = ""
    # Whose call this row is. An outside benchmark writes its own name so it can
    # sit in the same ledger, graded identically, and be excluded from every
    # measurement of us.
    source: str = ENGINE
    # paper | live. See PAPER above.
    mode: str = PAPER
    # When the price on this row was seen. Distinct from ``date`` (kickoff): an
    # execution edge is a claim about a price that existed at a moment, and
    # without the moment the claim cannot be checked against the archive.
    captured_at: str = ""
    # Kickoff, as the board states it. Needed rather than ``date`` alone because a
    # Sunday holds a 13:00 and a 20:20 game: without the hour, re-stamping the
    # close for the night game would overwrite the afternoon game's real close
    # with an in-progress number, or freeze it hours early.
    kickoff_utc: str = ""
    # The week's opening number on this side: the main line and its price on the
    # earliest archived board, the no-vig probability of that price, and ``drift``
    # -- the probability points the market moved *toward* this side between the
    # open and the price taken (handicap converted at the distribution's centre,
    # plus the price move). Positive means the side got dearer before we bought:
    # the run-up whoever moved the line already got paid for.
    open_odds: float | None = None
    open_line: float | None = None
    open_prob: float | None = None
    open_captured_at: str = ""
    drift: float | None = None


LEDGER_FIELDS = [f.name for f in fields(LedgerEntry)]


def entry_from_bet(
    bet: PricedBet,
    *,
    season: int,
    week: int,
    date: str,
    captured_at: str = "",
    kickoff_utc: str = "",
    mode: str = PAPER,
) -> LedgerEntry:
    return LedgerEntry(
        season=season,
        week=week,
        date=date,
        matchup=bet.matchup,
        market=bet.market,
        side=bet.side,
        line=bet.line,
        book=bet.book,
        odds=bet.american,
        opposite_odds=bet.opposite_american,
        tier=tier_of(bet).value,
        model_prob=round(bet.model_prob, 6),
        fair_prob=None if bet.fair_prob is None else round(bet.fair_prob, 6),
        ev_model=round(bet.ev_model, 6),
        ev_fair=None if bet.ev_fair is None else round(bet.ev_fair, 6),
        paired_books=0 if bet.fair is None else bet.fair.paired_books,
        screens=";".join(bet.screens),
        mode=mode,
        captured_at=captured_at,
        kickoff_utc=kickoff_utc,
    )


# -- grading --------------------------------------------------------------
def grade(entry: LedgerEntry, home_score: int, away_score: int, *, home: str) -> LedgerEntry:
    """Settle one row against a final score, on the side that was actually bet."""
    margin = home_score - away_score
    total = home_score + away_score
    if entry.market == MONEYLINE:
        own = float(margin if entry.side == home else -margin)
        result = WIN if own > 0 else PUSH if own == 0 else LOSS
    elif entry.market == SPREAD:
        if entry.line is None:
            result = VOID
        else:
            own = float(margin if entry.side == home else -margin) + entry.line
            result = WIN if own > 0 else PUSH if own == 0 else LOSS
    elif entry.market == TOTAL:
        if entry.line is None:
            result = VOID
        elif total == entry.line:
            result = PUSH
        else:
            over_hit = total > entry.line
            result = WIN if over_hit == (entry.side == OVER) else LOSS
    else:
        result = VOID
    entry.result = result
    entry.home_score = home_score
    entry.away_score = away_score
    # A row with no price was staked at nothing. Only an outside forecast reaches
    # here without one -- FPI publishes a probability and no number -- and paying
    # its wins at an assumed -110 would credit it with an ROI off a price it never
    # quoted, and off our shopping.
    entry.pnl = pnl_units(result, entry.odds) if entry.odds is not None else 0.0
    return entry


def pnl_units(result: str, odds: float | None) -> float:
    if result == WIN:
        decimal = american_to_decimal(odds) if odds is not None else 1.91
        return round(decimal - 1.0, 4)
    if result == LOSS:
        return -1.0
    return 0.0


# -- closing line value ---------------------------------------------------
def apply_close(
    entry: LedgerEntry,
    close_american: float,
    close_opposite: float | None,
    *,
    method: str = DEFAULT_METHOD,
    captured_at: str = "",
) -> LedgerEntry:
    """Score the row against the closing number on the same side.

    Overwrites whatever was stamped before, by design: every call before kickoff
    is a better estimate of the close than the one it replaces. Callers must
    consult :func:`close_is_final` first -- once the game has started the stamped
    number is the close and a later price is an in-play quote.

    Without the closing price's *opposite* side there is no hold to remove, so
    the raw implied probability is used and flagged by leaving ``close_prob``
    equal to it: an unpaired close overstates the closing probability by roughly
    half the hold, which would flatter CLV by about 1.2pp on a typical NFL
    two-way market. Better to record the number that exists than to invent one.
    """
    entry.close_odds = close_american
    entry.close_captured_at = captured_at
    implied = american_to_prob(close_american)
    if close_opposite is None:
        close_prob = implied
    else:
        close_prob = devig([implied, american_to_prob(close_opposite)], method)[0]
    entry.close_prob = round(close_prob, 6)
    entry.clv = round(close_prob - taken_prob(entry, method=method), 6)
    if entry.odds is not None:
        entry.clv_ev = round(ev(close_prob, american_to_decimal(entry.odds)), 6)
    return entry


def prob_per_point(sd: float) -> float:
    """No-vig probability points per point of line at the distribution's centre."""
    if sd <= 0:
        return 0.0
    return 1.0 / (sd * math.sqrt(2.0 * math.pi))


def line_move_toward(market: str, side: str, from_line: float, to_line: float) -> float:
    """Points the line moved toward ``side`` going ``from_line`` -> ``to_line``.

    Spread lines are the side's own handicap (``-7.5`` for a favourite), so a
    favourite going -6.5 -> -7.5 moved one point toward it, and a dog going +7.5 ->
    +6.5 likewise. A total moving up moved toward the over.
    """
    if market == SPREAD:
        return round(from_line - to_line, 2)
    if market == TOTAL:
        return round((to_line - from_line) if side == OVER else (from_line - to_line), 2)
    return 0.0


def apply_open(
    entry: LedgerEntry,
    open_american: float,
    open_opposite: float | None,
    open_line: float | None,
    *,
    now: tuple[float, float | None, float | None] | None = None,
    captured_at: str = "",
    method: str = DEFAULT_METHOD,
    margin_sd: float = 13.2,
    total_sd: float = 13.4,
) -> LedgerEntry:
    """Stamp the opening number and how far the market ran toward us before the bet.

    Set once, at pricing, from the earliest board archived for the week. ``now`` is
    the current ``(american, opposite, line)`` on the same rung of the ladder the
    open was read from -- the main line, so that buying an alternate rung is not
    mistaken for the market moving; it defaults to the row's own price. When the
    opening board *is* the one being priced the stamp is honest and empty of
    information: ``drift`` reads 0.0 and ``open_captured_at`` equals
    ``captured_at``, which is how an audit tells "the market did not move" from
    "nobody looked earlier".
    """
    entry.open_odds = open_american
    entry.open_line = open_line
    entry.open_captured_at = captured_at
    implied = american_to_prob(open_american)
    if open_opposite is None:
        open_prob = implied
    else:
        open_prob = devig([implied, american_to_prob(open_opposite)], method)[0]
    entry.open_prob = round(open_prob, 6)
    if now is None:
        now_prob, now_line = taken_prob(entry, method=method), entry.line
    else:
        now_american, now_opposite, now_line = now
        now_implied = american_to_prob(now_american)
        if now_opposite is None:
            now_prob = now_implied
        else:
            now_prob = devig([now_implied, american_to_prob(now_opposite)], method)[0]
    drift = now_prob - open_prob
    if now_line is not None and open_line is not None and entry.market in (SPREAD, TOTAL):
        sd = margin_sd if entry.market == SPREAD else total_sd
        moved = line_move_toward(entry.market, entry.side, open_line, now_line)
        drift += moved * prob_per_point(sd)
    entry.drift = round(drift, 6)
    return entry


def kickoff_moment(entry: LedgerEntry) -> datetime | None:
    """Kickoff as an aware UTC moment, or ``None`` when the row does not carry it."""
    if not entry.kickoff_utc:
        return None
    try:
        moment = datetime.fromisoformat(entry.kickoff_utc.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def close_is_final(entry: LedgerEntry, *, now: datetime | None = None) -> bool:
    """Is this row's closing stamp settled, and therefore untouchable?

    True once the game has started. Rows priced before a board carried a kickoff
    time fall back to the calendar date, which freezes them at midnight UTC after
    the game rather than at the whistle -- late enough to be safe on the archive
    and never early, since freezing early is what silently records a Wednesday
    price as the close.
    """
    moment = now or datetime.now(tz=timezone.utc)
    kickoff = kickoff_moment(entry)
    if kickoff is not None:
        return moment >= kickoff
    if not entry.date:
        return False
    return moment.date() > Date.fromisoformat(entry.date)


def taken_prob(entry: LedgerEntry, *, method: str = DEFAULT_METHOD) -> float:
    """No-vig probability of the price we actually struck, on our side.

    Deliberately *not* the consensus ``fair_prob``: CLV asks whether the number we
    took beat the number the market settled on, so both ends must be the same kind
    of quantity. Comparing our consensus estimate to the close would measure the
    consensus drifting, and would call a bet good when the whole board moved with
    it and we got the worst of it.
    """
    if entry.odds is None:
        return 0.0
    implied = american_to_prob(entry.odds)
    if entry.opposite_odds is None:
        return implied
    return devig([implied, american_to_prob(entry.opposite_odds)], method)[0]


# -- persistence ----------------------------------------------------------
def save_ledger(path: Path, entries: list[LedgerEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS)
        writer.writeheader()
        for entry in entries:
            writer.writerow({key: scrub(value) for key, value in asdict(entry).items()})


def load_ledger(path: Path) -> list[LedgerEntry]:
    if not path.exists():
        return []
    out: list[LedgerEntry] = []
    # Read whole and scrub, rather than streaming the file: one NUL byte anywhere
    # in the ledger makes ``csv`` refuse the entire read, and a season of graded
    # rows is not something to lose to a corrupt character.
    text = CONTROL_CHARS.sub("", path.read_text(encoding="utf-8", errors="replace"))
    skipped = 0
    for row in csv.DictReader(io.StringIO(text, newline="")):
        try:
            out.append(
                LedgerEntry(
                    season=int(row.get("season") or 0),
                    week=int(row.get("week") or 0),
                    date=row.get("date", ""),
                    matchup=row.get("matchup", ""),
                    market=row.get("market", ""),
                    side=row.get("side", ""),
                    line=_float(row.get("line")),
                    book=row.get("book", ""),
                    odds=_float(row.get("odds")),
                    opposite_odds=_float(row.get("opposite_odds")),
                    tier=row.get("tier", Tier.PASS.value),
                    model_prob=_float(row.get("model_prob")) or 0.0,
                    fair_prob=_float(row.get("fair_prob")),
                    ev_model=_float(row.get("ev_model")),
                    ev_fair=_float(row.get("ev_fair")),
                    paired_books=int(row.get("paired_books") or 0),
                    screens=row.get("screens", ""),
                    result=row.get("result", ""),
                    pnl=_float(row.get("pnl")) or 0.0,
                    home_score=_int(row.get("home_score")),
                    away_score=_int(row.get("away_score")),
                    close_odds=_float(row.get("close_odds")),
                    close_prob=_float(row.get("close_prob")),
                    clv=_float(row.get("clv")),
                    clv_ev=_float(row.get("clv_ev")),
                    close_captured_at=row.get("close_captured_at", ""),
                    source=row.get("source", ENGINE),
                    mode=row.get("mode") or PAPER,
                    captured_at=row.get("captured_at", ""),
                    kickoff_utc=row.get("kickoff_utc", ""),
                    open_odds=_float(row.get("open_odds")),
                    open_line=_float(row.get("open_line")),
                    open_prob=_float(row.get("open_prob")),
                    open_captured_at=row.get("open_captured_at", ""),
                    drift=_float(row.get("drift")),
                )
            )
        except ValueError:
            # A row whose season or week is not a number is unreadable, not fatal:
            # skip it and keep the rest of the record.
            skipped += 1
    if skipped:
        log.warning("skipped %d unreadable ledger row(s) in %s", skipped, path)
    return out


def update_ledger(path: Path, new_entries: list[LedgerEntry]) -> list[LedgerEntry]:
    """Replace every row for the weeks being written, then append.

    Keyed on season/week rather than appended blindly so that re-grading a week
    corrects it instead of counting it twice -- double-counted rows are the
    quietest way to make a record look longer than it is.
    """
    touched = {(entry.season, entry.week) for entry in new_entries}
    kept = [e for e in load_ledger(path) if (e.season, e.week) not in touched]
    merged = kept + new_entries
    save_ledger(path, merged)
    return merged


def position_key(entry: LedgerEntry) -> tuple[str, ...]:
    """What makes two rows the same position, for repeated captures.

    The book and the rung are part of the identity: -3 and -3.5 are different
    bets, and the same rung at two books is two prices. The price itself is not,
    which is the whole point -- a re-run at a moved number must not silently
    become a second position.

    Keyed on the scrubbed name, because that is the form the row is stored in: a
    feed that puts a control character in a team name would otherwise make the
    on-disk key differ from the in-memory one and append the same position again
    on every capture.
    """
    line = "" if entry.line is None else f"{entry.line:g}"
    return (
        str(entry.season),
        str(entry.week),
        scrub_text(entry.matchup),
        scrub_text(entry.market),
        scrub_text(entry.side),
        line,
        scrub_text(entry.book),
        scrub_text(entry.source),
    )


def merge_ledger(
    path: Path, new_entries: list[LedgerEntry], *, over_pass: bool = False
) -> list[LedgerEntry]:
    """Add positions that are new; leave every existing row exactly as it stands.

    This is what makes a repeated capture safe, and it encodes a betting decision
    rather than a storage one: **the price of record is the first one seen.** A dry
    run that re-priced Sunday's board every hour and kept the latest number would
    quietly grant itself the best price of the week in hindsight and destroy the
    CLV measurement, which is the only honest read available before hundreds of
    graded bets exist. Grading and closing rewrite rows through
    :func:`update_ledger`; pricing only ever appends.

    ``over_pass`` is for the pre-kickoff pass: a Pass row is a refusal, not a
    position, so a later buy at the same book and rung is added beside it (the
    Pass row stays). A held buy still blocks: its first price stays the price.
    """
    existing = load_ledger(path)
    seen = {
        position_key(entry)
        for entry in existing
        if not over_pass or entry.tier in (Tier.STRONG.value, Tier.MODERATE.value)
    }
    fresh = [entry for entry in new_entries if position_key(entry) not in seen]
    if fresh:
        save_ledger(path, existing + fresh)
    return fresh


def _float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _int(value: str | None) -> int | None:
    out = _float(value)
    return None if out is None else int(out)


# -- metrics --------------------------------------------------------------
@dataclass
class Metrics:
    label: str
    n: int
    wins: int
    losses: int
    pushes: int
    win_pct: float
    required_win_pct: float
    ppv: float
    npv: float
    sensitivity: float
    specificity: float
    base_rate: float
    ppv_lift: float
    npv_lift: float
    roi: float
    units: float
    mean_clv: float
    clv_beat_pct: float


def _safe(numerator: float, denominator: float) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def metrics(
    entries: list[LedgerEntry], is_positive: Callable[[LedgerEntry], bool], label: str
) -> Metrics:
    """Confusion matrix plus ROI and CLV for one definition of "we picked it".

    ``base_rate`` is the win rate of *every* graded row in scope, so PPV lift
    answers the only question that matters about a screen: does selecting on it
    beat not selecting at all?
    """
    tp = fp = fn = tn = pushes = 0
    stake = units = breakeven = 0.0
    clvs: list[float] = []
    graded = [e for e in entries if e.result in (WIN, LOSS, PUSH)]
    live = [e for e in graded if e.result != PUSH]
    for entry in graded:
        positive = is_positive(entry)
        if entry.result == PUSH:
            if positive:
                pushes += 1
            continue
        won = entry.result == WIN
        if positive and won:
            tp += 1
        elif positive and not won:
            fp += 1
        elif not positive and won:
            fn += 1
        else:
            tn += 1
        if positive:
            stake += 1.0
            units += entry.pnl
            decimal = american_to_decimal(entry.odds) if entry.odds is not None else 1.91
            breakeven += 1.0 / decimal
            if entry.clv is not None:
                clvs.append(entry.clv)
    base = _safe(sum(1 for e in live if e.result == WIN), len(live))
    ppv = _safe(tp, tp + fp)
    npv = _safe(tn, tn + fn)
    return Metrics(
        label=label,
        n=tp + fp,
        wins=tp,
        losses=fp,
        pushes=pushes,
        win_pct=ppv,
        required_win_pct=_safe(breakeven, stake),
        ppv=ppv,
        npv=npv,
        sensitivity=_safe(tp, tp + fn),
        specificity=_safe(tn, tn + fp),
        base_rate=base,
        ppv_lift=round(ppv - base, 4),
        npv_lift=round(npv - (1.0 - base), 4),
        roi=_safe(units, stake),
        units=round(units, 3),
        mean_clv=round(sum(clvs) / len(clvs), 5) if clvs else 0.0,
        clv_beat_pct=_safe(sum(1 for c in clvs if c > 0), len(clvs)),
    )


def tier_metrics(entries: list[LedgerEntry]) -> list[Metrics]:
    engine = [e for e in entries if e.source == ENGINE]
    buys = {Tier.STRONG.value, Tier.MODERATE.value}
    return [
        metrics(engine, lambda e: e.tier == Tier.STRONG.value, Tier.STRONG.value),
        metrics(engine, lambda e: e.tier == Tier.MODERATE.value, Tier.MODERATE.value),
        metrics(engine, lambda e: e.tier in buys, "Buy (S+M)"),
        metrics(engine, lambda e: e.tier == Tier.PASS.value, Tier.PASS.value),
    ]


def screen_metrics(entries: list[LedgerEntry]) -> list[Metrics]:
    """One row per veto, over the bets it rejected.

    A screen earns its place by its rejections *losing*: NPV above the fade base
    rate means it removed losers. A screen whose rejections won is costing money
    and is visible here rather than in a year's hindsight.
    """
    engine = [e for e in entries if e.source == ENGINE]
    names = sorted({name for e in engine for name in e.screens.split(";") if name})

    def rejected_by(name: str) -> Callable[[LedgerEntry], bool]:
        return lambda entry: name in entry.screens.split(";")

    return [metrics(engine, rejected_by(name), f"screen:{name}") for name in names]


def market_metrics(entries: list[LedgerEntry]) -> list[Metrics]:
    engine = [e for e in entries if e.source == ENGINE]
    buys = {Tier.STRONG.value, Tier.MODERATE.value}
    out = []
    for market in (MONEYLINE, SPREAD, TOTAL):
        rows = [e for e in engine if e.market == market]
        if rows:
            out.append(metrics(rows, lambda e: e.tier in buys, f"market:{market}"))
    return out
