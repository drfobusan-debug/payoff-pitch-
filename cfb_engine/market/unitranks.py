"""Top-25 units, as graded-only ATS and moneyline monitors.

Through 2026-10-13, sides with a top-25 SP+ defense or offense covered about
59% of spreads, but on *current* SP+, which already counts those games. These
ranks are CFBD's garbage-time-free PPA through the week before the slate, so a
game is never graded against a rank it helped set. Each unit and market accrues
as a candidate rule: the side has a top-25 unit and the opponent does not. Nothing
here prices, tiers or refuses a bet.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import date as Date

from cfb_engine.data.cfbd import GameMeta
from cfb_engine.data.teamnames import label_matches, school_key

TOP_N = 25

# Promoted from probation (2026-12-31 audit: n=245, +8.0% ROI +/- 6.1 SE,
# +3.3% older half / +12.6% newer half). Reversible via CFBE_RUSH_OFF_TOP25_ATS=0.
RUSH_OFF_ATS_RULE = "rush_off_top25_ats"
PROMOTED_UNIT_RULES: frozenset[str] = frozenset({RUSH_OFF_ATS_RULE})

# Spread buys in games between two weak teams, as a candidate skip screen. On the
# 2026 spread buys through 10-31 (n=157 with every rank stamped), the third of games
# whose 12 unit ranks averaged 72 or worse went 23-30 (-15.6%) and lost in both
# halves, while SP+ ranks only half agreed. The cut was chosen after seeing those
# rows, so the screen is graded only on slates after them.
WEAK_GAME_RULE = "ats_refuse_weak_game"
WEAK_GAME_AVG = 72.0
WEAK_GAME_FROM = "2026-11-01"

# unit -> (path into a /stats/season/advanced row, higher-is-better)
_UNIT_PATHS: dict[str, tuple[tuple[str, ...], bool]] = {
    "off": (("offense", "ppa"), True),
    "def": (("defense", "ppa"), False),
    "pass_off": (("offense", "passingPlays", "ppa"), True),
    "rush_off": (("offense", "rushingPlays", "ppa"), True),
    "pass_def": (("defense", "passingPlays", "ppa"), False),
    "rush_def": (("defense", "rushingPlays", "ppa"), False),
}
UNITS: tuple[str, ...] = tuple(_UNIT_PATHS)
LABELS: dict[str, str] = {
    "off": "offense",
    "def": "defense",
    "pass_off": "passing offense",
    "rush_off": "rushing offense",
    "pass_def": "pass defense",
    "rush_def": "run defense",
}
MARKETS: dict[str, str] = {"game_ats": "ats", "game_ml": "ml"}
STAMP_MARKETS: tuple[str, ...] = (*MARKETS, "game_total")

UnitRanks = dict[str, dict[str, int]]


def _value(row: Mapping[str, object], path: tuple[str, ...]) -> float | None:
    node: object = row
    for key in path:
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    return float(node) if isinstance(node, (int, float)) and not isinstance(node, bool) else None


def rank_teams(rows: list[dict[str, object]]) -> UnitRanks:
    """Team -> unit -> national rank (1 = best); ties share the better rank."""
    values: dict[str, dict[str, float]] = {}
    for row in rows:
        team = row.get("team")
        if not isinstance(team, str) or not team:
            continue
        vals = {u: v for u, (p, _) in _UNIT_PATHS.items() if (v := _value(row, p)) is not None}
        if vals:
            values[team] = vals
    out: UnitRanks = {team: {} for team in values}
    for unit, (_, higher_better) in _UNIT_PATHS.items():
        pool = [v[unit] for v in values.values() if unit in v]
        for team, vals in values.items():
            if unit in vals:
                mine = vals[unit]
                better = sum(1 for v in pool if (v > mine if higher_better else v < mine))
                out[team][unit] = 1 + better
    return out


def prior_week(schedule: list[GameMeta], day: Date) -> int:
    """The last regular-season week finished before ``day``'s slate (0 = none)."""
    target = day.isoformat()
    weeks = [
        m.week
        for m in schedule
        if m.week is not None and m.season_type == "regular" and m.start_date[:10] >= target
    ]
    if weeks:
        return max(min(weeks) - 1, 0)
    played = [m.week for m in schedule if m.week is not None and m.season_type == "regular"]
    return max(played, default=0)


def encode(ranks: Mapping[str, int]) -> str:
    return " ".join(f"{u}:{ranks[u]}" for u in UNITS if u in ranks)


def decode(text: str | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in (text or "").split():
        unit, _, rank = part.partition(":")
        if unit in _UNIT_PATHS and rank.isdigit():
            out[unit] = int(rank)
    return out


def side_team(market: str, selection: str) -> str | None:
    """The team a spread (``Navy -1.5``) or moneyline (``Navy ML``) row backs."""
    name, _, last = selection.strip().rpartition(" ")
    if not name:
        return None
    if market == "game_ml":
        return name if last == "ML" else None
    if market == "game_ats":
        try:
            float(last)
        except ValueError:
            return None
        return name
    return None


def _matchup_teams(matchup: str) -> tuple[str, str] | None:
    for sep in (" @ ", " vs "):
        if sep in matchup:
            a, b = (s.strip() for s in matchup.split(sep, 1))
            if a and b:
                return a, b
    return None


def opponent(matchup: str, team: str) -> str | None:
    teams = _matchup_teams(matchup)
    if teams is None:
        return None
    a, b = teams
    if a == team:
        return b
    if b == team:
        return a
    return None


def lookup(label: str, ranks: UnitRanks) -> dict[str, int]:
    key = school_key(label)
    for team, units in ranks.items():
        if school_key(team) == key:
            return units
    matches = [
        (len(school_key(team)), units)
        for team, units in ranks.items()
        if label_matches(label, team)
    ]
    if not matches:
        return {}
    best_len = max(length for length, _ in matches)
    best = [units for length, units in matches if length == best_len]
    return best[0] if len(best) == 1 else {}


def stamp(market: str, selection: str, matchup: str, ranks: UnitRanks) -> tuple[str, str] | None:
    """Encoded ranks for the two sides; None off ATS/ML/totals or with no ranks.

    On ATS and ML rows the first string is the backed team and the second is its
    opponent. On totals rows the pair is away and home from ``matchup``. An
    unranked school (e.g. FCS) stamps empty, which reads as unranked.
    """
    if not ranks or market not in STAMP_MARKETS:
        return None
    if market == "game_total":
        teams = _matchup_teams(matchup)
        if teams is None:
            return None
        away, home = teams
        return encode(lookup(away, ranks)), encode(lookup(home, ranks))
    team = side_team(market, selection)
    if team is None:
        return None
    opp = opponent(matchup, team)
    return encode(lookup(team, ranks)), encode(lookup(opp, ranks)) if opp else ""


def rule_name(unit: str, market: str) -> str:
    return f"{unit}_top25_{MARKETS[market]}"


def picks(unit: str, market: str, row_market: str, mine: str | None, opp: str | None) -> bool:
    """A ``market`` row whose side ranks top-25 in ``unit`` against an opponent outside it."""
    if row_market != market or mine is None:
        return False
    return decode(mine).get(unit, TOP_N + 1) <= TOP_N < decode(opp).get(unit, TOP_N + 1)


def rush_off_ats_enabled() -> bool:
    """Whether the promoted ``rush_off_top25_ats`` ATS rule is live."""
    raw = os.getenv("CFBE_RUSH_OFF_TOP25_ATS")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def rush_off_ats_teams(team: str, opp: str, ranks: UnitRanks) -> bool:
    """True when ``team`` ranks top-25 in rush_off against ``opp`` outside it."""
    if not ranks or not team:
        return False
    mine = encode(lookup(team, ranks))
    other = encode(lookup(opp, ranks)) if opp else ""
    return picks("rush_off", "game_ats", "game_ats", mine, other)


def rush_off_ats(market: str, selection: str, matchup: str, ranks: UnitRanks) -> bool:
    """True when ``selection`` is a spread side top-25 in rush_off vs an opponent outside it."""
    if market != "game_ats" or not ranks:
        return False
    stamped = stamp(market, selection, matchup, ranks)
    if stamped is None:
        return False
    return picks("rush_off", "game_ats", market, *stamped)


def weak_game(market: str, day: str, mine: str | None, opp: str | None) -> bool:
    """A spread row from ``WEAK_GAME_FROM`` on whose two sides' unit ranks average 72+.

    Both sides need every unit ranked; an FCS opponent or a partial stamp is not judged.
    """
    if market != "game_ats" or day < WEAK_GAME_FROM:
        return False
    ranks = [*decode(mine).values(), *decode(opp).values()]
    if len(ranks) != 2 * len(UNITS):
        return False
    return sum(ranks) / len(ranks) >= WEAK_GAME_AVG


# Moneylines on a team with a top-25 defense, run defense or pass defense whose
# opponent is outside it. On the 2026 ledger through 11-11 every side in that group
# lost 13.7% (n=315, both halves negative) while its spreads sat near break-even,
# so the market prices these favourites too short. The loss was largest at the two
# price ends -- +110 or longer, and -300 or shorter (n=214, -16.7%) -- and the
# engine's own buys there went 9-9 (-12.6% +/- 24.0, n=18). Both cuts were chosen
# after seeing those rows, so each screen is graded only on slates after them.
ELITE_DEF_UNITS: tuple[str, ...] = ("def", "rush_def", "pass_def")
ELITE_DEF_RULE = "ml_refuse_top25_defense"
ELITE_DEF_PRICE_RULE = "ml_refuse_top25_defense_price_ends"
ELITE_DEF_FROM = "2026-11-12"
ELITE_DEF_DOG = 110.0  # this price or longer
ELITE_DEF_CHALK = -300.0  # this price or shorter


def elite_defense(market: str, mine: str | None, opp: str | None) -> bool:
    """A moneyline on a side top-25 in any defensive unit its opponent is outside."""
    return market == "game_ml" and any(
        picks(unit, "game_ml", market, mine, opp) for unit in ELITE_DEF_UNITS
    )


def price_end(odds: float | None) -> bool:
    """An American price at +110 or longer, or at -300 or shorter."""
    return odds is not None and (odds >= ELITE_DEF_DOG or odds <= ELITE_DEF_CHALK)


def elite_defense_price_end(
    market: str, odds: float | None, mine: str | None, opp: str | None
) -> bool:
    return elite_defense(market, mine, opp) and price_end(odds)


# Totals Unders in games where both teams rank outside the top 75 in passing
# offense. On the 2026 ledger through 12-24 (n=141), those Unders went 85-56
# (+16.3% ROI +/- 8.0 SE, positive in both halves: +21.6% / +11.1%). Cut after
# scanning passing/rushing splits, so graded strictly out-of-sample from 12-25.
BOTH_POOR_PASS_RULE = "totals_both_poor_pass_under"
BOTH_POOR_PASS_CUT = 75
BOTH_POOR_PASS_FROM = "2026-12-25"
BOTH_POOR_PASS_RATIONALE = "both teams rank worse than 75th in passing offense (Under)"


def both_poor_pass_under(
    market: str,
    day: str,
    selection: str,
    mine: str | None,
    opp: str | None,
) -> bool:
    """An Under from ``BOTH_POOR_PASS_FROM`` where both teams rank >75 in pass_off.

    Both sides need a pre-slate pass_off rank; an FCS school or unstamped row is
    not judged.
    """
    if market != "game_total" or day < BOTH_POOR_PASS_FROM:
        return False
    if not selection.strip().startswith("Under"):
        return False
    a = decode(mine).get("pass_off")
    b = decode(opp).get("pass_off")
    return a is not None and b is not None and a > BOTH_POOR_PASS_CUT and b > BOTH_POOR_PASS_CUT
