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
from html import escape
from pathlib import Path

from cbb_engine import bandwatch, parlay_picks, teamscreen
from cbb_engine.bands import MOVE_PTS
from cbb_engine.data import player_impact
from cbb_engine.data.injuries import Injury
from cbb_engine.data.player_impact import PlayerImpact
from cbb_engine.output import teamstats
from engine_common.odds import american_to_prob
from engine_runtime import ledger
from engine_runtime import quotes as rt_quotes

BIG_SLATE = 50
# Prefer totals: CLV→ROI has been durable; ATS needs a real move.
TOTAL_MARKET = "game_total"
ATS_MARKET = "game_ats"
SKIP_MARKETS = frozenset({"game_ml"})
MIN_BAND_N = 30  # thin bands are noise even when ROI > 0
MIN_BAND_ROI = 0.05  # skip broad +1–2% catch-all underdog bands; keep high-ROI called bands
CALLED_POS_VERDICTS = frozenset({"wins: clears the bar", "beats the fair, not the price"})
LONGSHOT = 0.30  # no-vig chance; below this the ML/ATS price is loss-heavy

# Torvik BPM/PRPG (or EvanMiya BPR) injury/scratch filter thresholds.
INJURY_ADVERSE_REJECT_PTS = 1.0  # reject when BPM injury impact hurts our backed side by >= 1.0 pt
INJURY_UNCERTAIN_REJECT_PTS = 2.0  # reject when GTD/Questionable/Doubtful BPM mass >= 2.0 pts
INJURY_OVERREACT_REJECT_PTS = 2.0  # reject when open->card move outran BPM impact by >= 2.0 pts
INJURY_REACTION_BAND_PTS = 0.75  # |expected - actual| < 0.75 => in line; >= +0.75 undervalued; <= -0.75 overreacting
_SEASON_LONG_STATUSES = ("out for season", "redshirt")


@dataclass(frozen=True)
class InjuryCheck:
    passed: bool
    reaction: str  # "clean" | "undervalued" | "in line" | "overreacting" | "rejected"
    expected_pts: float
    uncertain_pts: float
    note: str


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
    sharp_edge_pts: float | None = None
    injury_reaction: str = "clean"
    injury_expected_pts: float | None = None
    injury_note: str = ""


@dataclass(frozen=True)
class Parlay:
    name: str  # "slate" | "day" | "night" (or "<bucket> #N")
    legs: tuple[Leg, ...]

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
    parlays3: list[Parlay] = field(default_factory=list)

    @property
    def subject(self) -> str:
        if not self.parlays and not self.parlays3:
            return f"CBB research parlays {self.day}: no ticket"
        if len(self.parlays) > 2 or self.parlays3:
            parts: list[str] = []
            if self.parlays:
                parts.append(f"{len(self.parlays)} 2-pick")
            if self.parlays3:
                parts.append(f"{len(self.parlays3)} 3-pick")
            first = self.parlays[0] if self.parlays else self.parlays3[0]
            return f"CBB research parlays {self.day}: {' + '.join(parts)} ({first.subject_bit})"
        bits = " | ".join(f"{p.name}: {p.subject_bit}" for p in self.parlays)
        return f"CBB research parlays {self.day}: {bits}"


@dataclass
class SinglesReport:
    day: str
    games: int
    legs: list[Leg] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def subject(self) -> str:
        if not self.legs:
            return f"CBB research singles (+CLV) {self.day}: no picks"
        n = len(self.legs)
        return f"CBB research singles (+CLV) {self.day}: {n} pick{'s' if n != 1 else ''}"


def interim_clv_pts(row: ledger.Row, opener: Mapping[tuple[str, str], float] | None) -> float | None:
    """Points the market steamed toward this side since the day's first consensus line.

    Positive = market moved in this side's direction (steam with the side):
    - ATS: open − now (e.g. +5.5 → +4.5 is +1.0; −1.5 → +1.5 is −3.0 against the side).
    - Totals Over: now − open (e.g. 150 → 152 is +2.0 toward Over).
    - Totals Under: open − now (e.g. 152 → 150 is +2.0 toward Under).
    """
    if opener is None or row.line is None:
        return None
    first = opener.get((row.market, row.side))
    if first is None:
        return None
    if row.market == TOTAL_MARKET and row.side == "over":
        return row.line - first
    return first - row.line


def _sharp_edge_pts(row: ledger.Row, sharp_line: float | None) -> float | None:
    """Points the posted card line beats live sharp consensus (Circa/LowVig/BetOnline)."""
    if sharp_line is None or row.line is None:
        return None
    if row.market == TOTAL_MARKET and row.side == "over":
        return sharp_line - row.line
    return row.line - sharp_line


def _is_called_quality_band(verdict: str, roi: float, n: int, refusal_bands: frozenset[str]) -> bool:
    if n < MIN_BAND_N or roi < MIN_BAND_ROI:
        return False
    if "loses" in verdict:
        return False
    if verdict in CALLED_POS_VERDICTS:
        return True
    if verdict.startswith("mirror of "):
        target = verdict[len("mirror of ") :]
        return target in refusal_bands
    return False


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


def assess_injuries(
    w: bandwatch.Watch,
    *,
    actual_move: float | None,
    injuries: Sequence[Injury] = (),
    prior_injuries: Sequence[Injury] = (),
    players: Sequence[PlayerImpact] = (),
    player_index: tuple[
        Mapping[tuple[str, str], PlayerImpact],
        Mapping[str, PlayerImpact],
        Sequence[str],
    ]
    | None = None,
) -> InjuryCheck:
    """Evaluate game injuries/scratches via Torvik BPM/PRPG (or EvanMiya BPR) and classify market reaction."""
    if not injuries:
        return InjuryCheck(True, "clean", 0.0, 0.0, "")
    if player_index is not None:
        by_team, unique, team_names = player_index
    elif players:
        by_team, unique, team_names = player_impact.index_players(players)
    else:
        by_team, unique, team_names = {}, {}, ()
    home_key = teamstats.match_team(w.home, team_names) if team_names else None
    away_key = teamstats.match_team(w.away, team_names) if team_names else None
    prior_prob: dict[tuple[str, str], float] = {}
    for pinj in prior_injuries:
        pkey = player_impact.norm_player(pinj.player)
        if not pkey:
            continue
        p_side = teamstats.match_team(pinj.team, team_names) if team_names else None
        if p_side is None:
            p_side = teamstats.match_team(pinj.team, [w.home, w.away]) or pinj.team
        prior_prob[(p_side, pkey)] = min(prior_prob.get((p_side, pkey), 1.0), player_impact.play_prob(pinj.status))
    r = w.row
    expected_pts = 0.0
    uncertain_pts = 0.0
    rated_count = 0
    fresh_rated_count = 0
    details: list[str] = []
    for inj in injuries:
        status_low = (inj.status or "").strip().lower()
        if any(tag in status_low for tag in _SEASON_LONG_STATUSES):
            continue
        p = player_impact.play_prob(inj.status)
        if p >= 0.85:
            continue
        matched_side: str | None = None
        side_key: str = ""
        side_label: str = ""
        if team_names:
            inj_team = teamstats.match_team(inj.team, team_names)
            if inj_team is not None and inj_team == home_key:
                matched_side, side_key, side_label = "home", home_key, w.home
            elif inj_team is not None and inj_team == away_key:
                matched_side, side_key, side_label = "away", away_key, w.away
        if matched_side is None:
            direct = teamstats.match_team(inj.team, [w.home, w.away])
            if direct == w.home:
                matched_side, side_key, side_label = "home", home_key or w.home, w.home
            elif direct == w.away:
                matched_side, side_key, side_label = "away", away_key or w.away, w.away
        if matched_side is None:
            continue
        pkey = player_impact.norm_player(inj.player)
        prior_p = prior_prob.get((side_key, pkey), prior_prob.get((side_label, pkey), 1.0))
        delta_miss = max(0.0, prior_p - p)
        is_uncertain = 0.05 <= p <= 0.85
        if delta_miss <= 0.0 and not is_uncertain:
            continue
        pl = player_impact.lookup_player(inj.player, side_key, by_team, unique, team_names)
        if pl is None:
            if p <= 0.15 and delta_miss > 0.0:
                details.append(f"{side_label}: {inj.player} ({inj.status}, unmatched)")
            continue
        sp = player_impact.player_spread_impact(pl, delta_miss)
        tot = player_impact.player_total_impact(pl, delta_miss)
        unk_sp = player_impact.player_spread_impact(pl, 1.0 - p) if is_uncertain else 0.0
        unk_tot = abs(player_impact.player_total_impact(pl, 1.0 - p)) if is_uncertain else 0.0
        material = (
            abs(sp) >= player_impact.NOISE_SPREAD_PTS
            or abs(tot) >= player_impact.NOISE_SPREAD_PTS
            or unk_sp >= player_impact.NOISE_SPREAD_PTS
            or unk_tot >= player_impact.NOISE_SPREAD_PTS
            or (delta_miss > 0.0 and pl.min_share >= player_impact.NOISE_MIN_SHARE)
        )
        if not material:
            continue
        rated_count += 1
        if delta_miss > 0.0:
            fresh_rated_count += 1
        metric = "BPR" if pl.source == "evanmiya" else "BPM"
        if r.market == ATS_MARKET:
            on_backed = r.side == matched_side
            expected_pts += -sp if on_backed else sp
            if is_uncertain:
                uncertain_pts += unk_sp
            imp_str = f"est -{sp:.1f}pt"
        elif r.market == TOTAL_MARKET:
            side_shift = tot if r.side == "over" else -tot
            expected_pts += side_shift
            if is_uncertain:
                uncertain_pts += unk_tot
            imp_str = f"tot {tot:+.1f}pt"
        else:
            imp_str = f"est -{sp:.1f}pt"
        details.append(
            f"{side_label}: {inj.player} ({inj.status}, {metric} {pl.net_100:+.1f}, "
            f"{100 * pl.min_share:.0f}% min, {imp_str})"
        )
    if not details:
        return InjuryCheck(True, "clean", 0.0, 0.0, "")
    joined = "; ".join(details)
    expected_pts = round(expected_pts, 2)
    uncertain_pts = round(uncertain_pts, 2)
    if rated_count == 0:
        return InjuryCheck(True, "unrated", 0.0, 0.0, f"{joined} | unrated (no BPM match)")
    if uncertain_pts >= INJURY_UNCERTAIN_REJECT_PTS:
        return InjuryCheck(False, "rejected", expected_pts, uncertain_pts, f"high GTD/Q uncertainty ({uncertain_pts:.1f}pt): {joined}")
    if fresh_rated_count == 0:
        return InjuryCheck(True, "in line", 0.0, uncertain_pts, f"{joined} | unchanged GTD/Q (no new BPM drop)")
    if expected_pts <= -INJURY_ADVERSE_REJECT_PTS:
        return InjuryCheck(False, "rejected", expected_pts, uncertain_pts, f"adverse BPM hit ({expected_pts:+.1f}pt): {joined}")
    if actual_move is not None and (actual_move - expected_pts) >= INJURY_OVERREACT_REJECT_PTS:
        return InjuryCheck(
            False,
            "rejected",
            expected_pts,
            uncertain_pts,
            f"severe overreaction (mkt {actual_move:+.1f}pt vs exp {expected_pts:+.1f}pt): {joined}",
        )
    if actual_move is not None:
        gap = expected_pts - actual_move
        if gap >= INJURY_REACTION_BAND_PTS:
            reaction = "undervalued"
        elif gap <= -INJURY_REACTION_BAND_PTS:
            reaction = "overreacting"
        else:
            reaction = "in line"
        mkt_bit = f"mkt {actual_move:+.1f}pt vs exp {expected_pts:+.1f}pt -> {reaction}"
    else:
        reaction = "undervalued" if expected_pts >= INJURY_REACTION_BAND_PTS else "in line"
        mkt_bit = f"exp {expected_pts:+.1f}pt (no open move) -> {reaction}"
    return InjuryCheck(True, reaction, expected_pts, uncertain_pts, f"{joined} | {mkt_bit}")


def score_leg(
    w: bandwatch.Watch,
    *,
    opener: Mapping[tuple[str, str], float] | None,
    sharp_line: float | None = None,
    refusal_bands: frozenset[str] = frozenset(),
    injuries: Sequence[Injury] = (),
    prior_injuries: Sequence[Injury] = (),
    players: Sequence[PlayerImpact] = (),
    player_index: tuple[
        Mapping[tuple[str, str], PlayerImpact],
        Mapping[str, PlayerImpact],
        Sequence[str],
    ]
    | None = None,
    require_pos_clv: bool = False,
) -> Leg | None:
    """One high-ROI called band side → scored leg, or None if it fails the CLV/quality/BPM filters."""
    r, b = w.row, w.read
    if r.market in SKIP_MARKETS:
        return None
    if not _is_called_quality_band(b.verdict, b.roi, b.n, refusal_bands):
        return None
    clv = interim_clv_pts(r, opener)
    sharp_edge = _sharp_edge_pts(r, sharp_line)
    # Never pay worse than live sharp consensus (blocks chasing steam past sharp).
    if sharp_edge is not None and sharp_edge < 0:
        return None
    if r.market == ATS_MARKET:
        # Spreads: need >= +1 pt steam toward the side OR >= +1 pt live edge vs sharp consensus.
        has_steam = clv is not None and clv >= MOVE_PTS
        has_sharp = sharp_edge is not None and sharp_edge >= MOVE_PTS
        if not (has_steam or has_sharp):
            return None
    elif r.market == TOTAL_MARKET:
        # Totals: allow flat/favorable steam or live sharp edge >= +0.5 pt; skip heavy adverse steam.
        has_sharp = sharp_edge is not None and sharp_edge >= 0.5
        if clv is not None and clv <= -MOVE_PTS and not has_sharp:
            return None
        if require_pos_clv and not ((clv is not None and clv > 0) or has_sharp):
            return None
    else:
        return None
    inj_chk = assess_injuries(
        w,
        actual_move=clv,
        injuries=injuries,
        prior_injuries=prior_injuries,
        players=players,
        player_index=player_index,
    )
    if not inj_chk.passed:
        return None
    edge = _fair_edge(r)
    # Rank: band ROI (primary) + Totals preference + sharp edge + steam + fair edge + BPM reaction − loss penalties.
    market_bonus = 4.0 if r.market == TOTAL_MARKET else 0.0
    reaction_adj = (
        1.5 if inj_chk.reaction == "undervalued"
        else (-1.5 if inj_chk.reaction == "overreacting" else 0.0)
    )
    score = (
        100.0 * b.roi
        + market_bonus
        + 4.0 * (sharp_edge or 0.0)
        + 3.0 * (clv or 0.0)
        + 40.0 * edge
        + reaction_adj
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
        sharp_edge_pts=sharp_edge,
        injury_reaction=inj_chk.reaction,
        injury_expected_pts=inj_chk.expected_pts if inj_chk.reaction != "clean" else None,
        injury_note=inj_chk.note,
    )


def _label(w: bandwatch.Watch) -> str:
    return bandwatch._side(w)  # noqa: SLF001 — same display as the band-watch email


def _dedupe(legs: Sequence[Leg]) -> list[Leg]:
    """Keep the highest-scoring band attribution per (event, market, side)."""
    best: dict[tuple[str, str, str], Leg] = {}
    for leg in sorted(legs, key=lambda x: -x.score):
        best.setdefault((leg.event_id, leg.market, leg.side), leg)
    return sorted(best.values(), key=lambda x: -x.score)


def _dedupe_games(legs: Sequence[Leg]) -> list[Leg]:
    """Keep the highest-scoring pick per game, ordered by tipoff time."""
    best: dict[str, Leg] = {}
    for leg in sorted(legs, key=lambda x: -x.score):
        best.setdefault(leg.event_id, leg)
    return sorted(best.values(), key=lambda x: (x.tip_utc, x.away, x.home))


def _pick_partner_idx(chosen: Sequence[Leg], pool: Sequence[Leg]) -> int | None:
    """Return index of the best next leg in ``pool`` (distinct band+market, then distinct band, then any)."""
    used_bands = {x.band for x in chosen}
    used_markets = {x.market for x in chosen}
    for pred in (
        lambda x: x.band not in used_bands and x.market not in used_markets,
        lambda x: x.band not in used_bands,
        lambda _x: True,
    ):
        for idx, cand in enumerate(pool):
            if pred(cand):
                return idx
    return None


def _pair_all(legs: Sequence[Leg], name: str, *, size: int = 2) -> list[Parlay]:
    """Build all non-overlapping ``size``-leg parlays from ``legs`` on distinct games.

    Keeps at most one (highest-scoring) leg per game, then greedily groups from
    highest score down, preferring distinct bands and markets.
    """
    best_by_game: dict[str, Leg] = {}
    for leg in legs:
        best_by_game.setdefault(leg.event_id, leg)
    pool = list(best_by_game.values())
    tickets: list[tuple[Leg, ...]] = []
    while len(pool) >= size:
        chosen = [pool.pop(0)]
        while len(chosen) < size:
            chosen_idx = _pick_partner_idx(chosen, pool)
            if chosen_idx is None:
                break
            chosen.append(pool.pop(chosen_idx))
        if len(chosen) == size:
            tickets.append(tuple(chosen))
    if len(tickets) == 1:
        return [Parlay(name, tickets[0])]
    return [Parlay(f"{name} #{i}", legs_t) for i, legs_t in enumerate(tickets, 1)]


def slate_games(watches: Sequence[bandwatch.Watch]) -> int:
    return len({w.row.event_id for w in watches})


def build(
    day: str,
    watches: Sequence[bandwatch.Watch],
    *,
    openers: Mapping[str, Mapping[tuple[str, str], float]] | None = None,
    day_quotes: Sequence[rt_quotes.Quote] | None = None,
    injuries: Sequence[Injury] = (),
    prior_injuries: Sequence[Injury] = (),
    players: Sequence[PlayerImpact] = (),
    big_slate: int = BIG_SLATE,
) -> Report:
    """Build the day's research parlays from high-ROI called band watches."""
    up, _down = bandwatch.split(list(watches))
    refusal_bands = frozenset(w.band for w in watches if "loses" in w.read.verdict)
    refused_sides = {
        (w.row.event_id, w.row.market, w.row.side)
        for w in watches
        if "loses" in w.read.verdict
    }
    sharp_snaps = parlay_picks.latest_sharp_snapshots(day_quotes)[0] if day_quotes else {}
    player_index = player_impact.index_players(players) if players else None
    notes = [
        "Research only — not a live buy. High-ROI called bands (>= +5% ROI), CLV-aware, loss-minimising.",
        f"Totals preferred; ATS needs >= {MOVE_PTS:g} pt steam toward the side or >= {MOVE_PTS:g} pt edge vs sharp.",
        "No buying worse than sharp consensus; moneylines, catch-all bands, and refusal sides are skipped.",
        "Torvik BPM/PRPG injury filter active: skips adverse/uncertain/overcooked scratches and tags remaining injuries (undervalued / in line / overreacting).",
    ]
    scored: list[Leg] = []
    for w in up:
        if (w.row.event_id, w.row.market, w.row.side) in refused_sides:
            continue
        opener = (openers or {}).get(w.row.event_id)
        snap = sharp_snaps.get((w.row.event_id, w.row.market, w.row.side))
        leg = score_leg(
            w,
            opener=opener,
            sharp_line=snap.sharp_line if snap is not None else None,
            refusal_bands=refusal_bands,
            injuries=injuries,
            prior_injuries=prior_injuries,
            players=players,
            player_index=player_index,
        )
        if leg is not None:
            scored.append(leg)
    legs = _dedupe(scored)
    games = slate_games(watches)
    parlays: list[Parlay] = []
    parlays3: list[Parlay] = []
    if games > big_slate:
        day_legs = [x for x in legs if not x.night]
        night_legs = [x for x in legs if x.night]
        for name, pool in (("day", day_legs), ("night", night_legs)):
            built = _pair_all(pool, name, size=2)
            if built:
                parlays.extend(built)
            else:
                notes.append(f"{name}: fewer than 2 qualifying legs")
            parlays3.extend(_pair_all(pool, name, size=3))
    else:
        built = _pair_all(legs, "slate", size=2)
        if built:
            parlays.extend(built)
        else:
            notes.append("slate: fewer than 2 qualifying legs")
        parlays3.extend(_pair_all(legs, "slate", size=3))
    return Report(day, games, len(legs), parlays, notes, parlays3)


def build_singles(
    day: str,
    watches: Sequence[bandwatch.Watch],
    *,
    openers: Mapping[str, Mapping[tuple[str, str], float]] | None = None,
    day_quotes: Sequence[rt_quotes.Quote] | None = None,
    injuries: Sequence[Injury] = (),
    prior_injuries: Sequence[Injury] = (),
    players: Sequence[PlayerImpact] = (),
) -> SinglesReport:
    """Build the day's research single picks in positive-ROI called bands with positive pre-tip CLV."""
    up, _down = bandwatch.split(list(watches))
    refusal_bands = frozenset(w.band for w in watches if "loses" in w.read.verdict)
    refused_sides = {
        (w.row.event_id, w.row.market, w.row.side)
        for w in watches
        if "loses" in w.read.verdict
    }
    sharp_snaps = parlay_picks.latest_sharp_snapshots(day_quotes)[0] if day_quotes else {}
    player_index = player_impact.index_players(players) if players else None
    notes = [
        "Research only — not a live buy. Single picks in positive-ROI called bands (>= +5% ROI) with positive pre-tip CLV.",
        f"ATS needs >= {MOVE_PTS:g} pt open→card steam or >= {MOVE_PTS:g} pt edge vs sharp; Totals need > 0 pt steam or >= 0.5 pt edge vs sharp.",
        "Max 1 pick per game, ordered by tipoff time; never buys worse than sharp consensus; moneylines and refusal sides skipped.",
        "Torvik BPM/PRPG injury filter active: skips adverse/uncertain/overcooked scratches and tags remaining injuries.",
    ]
    scored: list[Leg] = []
    for w in up:
        if (w.row.event_id, w.row.market, w.row.side) in refused_sides:
            continue
        opener = (openers or {}).get(w.row.event_id)
        snap = sharp_snaps.get((w.row.event_id, w.row.market, w.row.side))
        leg = score_leg(
            w,
            opener=opener,
            sharp_line=snap.sharp_line if snap is not None else None,
            refusal_bands=refusal_bands,
            injuries=injuries,
            prior_injuries=prior_injuries,
            players=players,
            player_index=player_index,
            require_pos_clv=True,
        )
        if leg is not None:
            scored.append(leg)
    legs = _dedupe_games(scored)
    return SinglesReport(day, slate_games(watches), legs, notes)


def picks_dir(root: Path) -> Path:
    return root / "picks"


def singles_dir(root: Path) -> Path:
    return root / "singles"


def save_singles(rep: SinglesReport, root: Path) -> Path:
    """Write the day's +CLV single picks as JSON."""
    out = singles_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{rep.day}.json"
    payload = {
        "day": rep.day,
        "games": rep.games,
        "notes": rep.notes,
        "legs": [asdict(leg) for leg in rep.legs],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_singles(root: Path, day: str) -> SinglesReport | None:
    path = singles_dir(root) / f"{day}.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    legs = [Leg(**leg) for leg in raw.get("legs", [])]
    return SinglesReport(
        raw["day"],
        int(raw.get("games", 0)),
        legs,
        list(raw.get("notes", [])),
    )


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
        "parlays3": [
            {
                "name": p.name,
                "legs": [asdict(leg) for leg in p.legs],
            }
            for p in rep.parlays3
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
            parlays.append(Parlay(p["name"], legs))
    parlays3 = []
    for p in raw.get("parlays3", []):
        legs = tuple(Leg(**leg) for leg in p["legs"])
        if len(legs) == 3:
            parlays3.append(Parlay(p["name"], legs))
    return Report(
        raw["day"],
        int(raw.get("games", 0)),
        int(raw.get("candidates", 0)),
        parlays,
        list(raw.get("notes", [])),
        parlays3,
    )


def _render_parlay_block(lines: list[str], parlays: Sequence[Parlay], size: int) -> None:
    for p in parlays:
        lines.append("")
        lines.append(f"== {p.name} {size}-pick ==")
        for i, leg in enumerate(p.legs, 1):
            clv = f"{leg.interim_clv_pts:+.1f}pt" if leg.interim_clv_pts is not None else "n/a"
            sharp_bit = (
                f"; vs sharp {leg.sharp_edge_pts:+.1f}pt"
                if leg.sharp_edge_pts is not None
                else ""
            )
            price = f"{leg.american:+.0f}" if leg.american is not None else "-"
            fair = teamscreen.fair_label(leg.p_fair)
            lines.append(
                f"  {i}. {teamscreen._tip_et(leg.tip_utc):>8}{' *' if leg.night else '  '} "  # noqa: SLF001
                f"{leg.away} @ {leg.home}: {leg.label}"
            )
            lines.append(
                f"     {leg.market} {leg.side} @ {price} {leg.book}; fair {fair}; "
                f"open→card steam {clv}{sharp_bit}; score {leg.score:.1f}"
            )
            lines.append(
                f"     band: {leg.band} ({leg.band_record}, {100 * leg.band_roi:+.1f}% ROI, {leg.band_verdict})"
            )
            if leg.injury_note and leg.injury_reaction != "clean":
                lines.append(f"     torvik bpm [{leg.injury_reaction}]: {leg.injury_note}")
            else:
                lines.append("     torvik bpm: clean (no material injury/scratch)")


def render_text(rep: Report) -> str:
    lines = [
        f"CBB research parlays — {rep.day}",
        f"  slate games: {rep.games}  qualifying legs: {rep.candidates}  "
        f"2-pick parlays: {len(rep.parlays)}  3-pick parlays: {len(rep.parlays3)}",
        "",
    ]
    for note in rep.notes:
        lines.append(f"  note: {note}")
    if not rep.parlays and not rep.parlays3:
        lines.append("  no parlay")
        return "\n".join(lines)
    _render_parlay_block(lines, rep.parlays, 2)
    if rep.parlays3:
        lines.append("")
        lines.append("--- 3-pick parlays (research monitoring) ---")
        _render_parlay_block(lines, rep.parlays3, 3)
    lines.append("")
    lines.append("  Graded only / research. Attach the day's screens+bands PDF when present.")
    return "\n".join(lines)


def render_singles_text(rep: SinglesReport) -> str:
    lines = [
        f"CBB research singles (+CLV) — {rep.day}",
        f"  slate games: {rep.games}  qualifying singles: {len(rep.legs)}",
        "",
    ]
    for note in rep.notes:
        lines.append(f"  note: {note}")
    if not rep.legs:
        lines.append("")
        lines.append("  no qualifying +CLV single picks today")
        return "\n".join(lines)
    lines.append("")
    lines.append("== Qualifying +CLV singles (tipoff order) ==")
    for i, leg in enumerate(rep.legs, 1):
        clv = f"{leg.interim_clv_pts:+.1f}pt" if leg.interim_clv_pts is not None else "n/a"
        sharp_bit = (
            f"; vs sharp {leg.sharp_edge_pts:+.1f}pt"
            if leg.sharp_edge_pts is not None
            else ""
        )
        price = f"{leg.american:+.0f}" if leg.american is not None else "-"
        fair = teamscreen.fair_label(leg.p_fair)
        lines.append(
            f"  {i}. {teamscreen._tip_et(leg.tip_utc):>8}{' *' if leg.night else '  '} "  # noqa: SLF001
            f"{leg.away} @ {leg.home}: {leg.label}"
        )
        lines.append(
            f"     {leg.market} {leg.side} @ {price} {leg.book}; fair {fair}; "
            f"open→card steam {clv}{sharp_bit}; score {leg.score:.1f}"
        )
        lines.append(
            f"     band: {leg.band} ({leg.band_record}, {100 * leg.band_roi:+.1f}% ROI, {leg.band_verdict})"
        )
        if leg.injury_note and leg.injury_reaction != "clean":
            lines.append(f"     torvik bpm [{leg.injury_reaction}]: {leg.injury_note}")
        else:
            lines.append("     torvik bpm: clean (no material injury/scratch)")
    lines.append("")
    lines.append("  Graded only / research — not a live buy.")
    return "\n".join(lines)


def render_singles_html(rep: SinglesReport) -> str:
    parts = [
        "<html><head><meta charset='utf-8'><style>"
        "body{font-family:sans-serif;font-size:9.5pt;color:#222}"
        "table{border-collapse:collapse;width:100%;margin-top:8px}"
        "td,th{border:1px solid #bbb;padding:4px 6px;text-align:left;vertical-align:top}"
        "th{background:#eee}h1{font-size:14pt;margin:0 0 6px}"
        ".meta{color:#444;margin:4px 0 8px}.note{font-size:8.5pt;color:#555;margin:2px 0}"
        "</style></head><body>",
        f"<h1>CBB research singles (+CLV) — {escape(rep.day)}</h1>",
        f"<p class='meta'>Slate games: <b>{rep.games}</b> | Qualifying singles: <b>{len(rep.legs)}</b></p>",
    ]
    for note in rep.notes:
        parts.append(f"<p class='note'>{escape(note)}</p>")
    if not rep.legs:
        parts.append("<p>No qualifying +CLV single picks today.</p>")
    else:
        parts.append(
            "<table><tr>"
            "<th>Tip (ET)</th><th>Game</th><th>Pick</th><th>Price / Fair</th>"
            "<th>Pre-tip CLV</th><th>Positive-ROI band</th><th>Injuries (BPM)</th>"
            "</tr>"
        )
        for leg in rep.legs:
            tip = teamscreen._tip_et(leg.tip_utc)  # noqa: SLF001
            if leg.night:
                tip += " *"
            price = f"{leg.american:+.0f}" if leg.american is not None else "-"
            fair = teamscreen.fair_label(leg.p_fair)
            clv_bits = []
            if leg.interim_clv_pts is not None:
                clv_bits.append(f"steam {leg.interim_clv_pts:+.1f}pt")
            if leg.sharp_edge_pts is not None:
                clv_bits.append(f"vs sharp {leg.sharp_edge_pts:+.1f}pt")
            clv_str = "; ".join(clv_bits) or "n/a"
            band_str = f"{leg.band} ({leg.band_record}, {100 * leg.band_roi:+.1f}% ROI)"
            inj_str = (
                f"[{leg.injury_reaction}] {leg.injury_note}"
                if leg.injury_note and leg.injury_reaction != "clean"
                else "clean"
            )
            parts.append(
                f"<tr><td>{escape(tip)}</td>"
                f"<td>{escape(leg.away)} @ {escape(leg.home)}</td>"
                f"<td><b>{escape(leg.label)}</b></td>"
                f"<td>{escape(price)} {escape(leg.book)}<br>fair {escape(fair)}</td>"
                f"<td>{escape(clv_str)}</td>"
                f"<td>{escape(band_str)}</td>"
                f"<td>{escape(inj_str)}</td></tr>"
            )
        parts.append("</table>")
    parts.append("</body></html>")
    return "".join(parts)


__all__ = [
    "BIG_SLATE",
    "InjuryCheck",
    "Leg",
    "Parlay",
    "Report",
    "SinglesReport",
    "assess_injuries",
    "build",
    "build_singles",
    "interim_clv_pts",
    "load",
    "load_singles",
    "picks_dir",
    "render_singles_html",
    "render_singles_text",
    "render_text",
    "save",
    "save_singles",
    "score_leg",
    "singles_dir",
    "slate_games",
]
