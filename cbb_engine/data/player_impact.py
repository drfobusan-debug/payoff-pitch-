"""Unified CBB player-impact archive & injury-sizing engine (EvanMiya BPR + BartTorvik BPM/PRPG!).

Strictly point-in-time (zero lookahead):
- Prefers EvanMiya BPR CSV snapshots under ``<data>/evanmiya/<season>/<YYYY-MM-DD>.csv`` when
  present on or before the slate date (within ``max_stale_days``).
- Falls back automatically to free BartTorvik ``player_stats`` snapshots archived under
  ``<data>/torvik/<season>/player_stats/<YYYY-MM-DD>.csv``.

Research / display / watch-routing only: changes no live pricing, gates, or buys.
"""

from __future__ import annotations

import csv
import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path

from cbb_engine.data import torvik
from cbb_engine.data.injuries import Injury
from cbb_engine.output import teamstats

log = logging.getLogger(__name__)

DEFAULT_GAME_POSS = 68.5  # D-I average possessions per team-game
NET_REP = -2.0  # D-I bench replacement BPR / BPM per 100 possessions
OFF_REP = -1.0
DEF_REP = -1.0

NOISE_SPREAD_PTS = 0.5
NOISE_MIN_SHARE = 0.30
MAJOR_SPREAD_PTS = 1.5
MAJOR_MIN_SHARE = 0.65
STALE_BOOK_LAG_PTS = 0.75
EXEC_BOOKS: tuple[str, ...] = ("draftkings", "betmgm")

# CBB availability priors by RotoWire status string (lowercase substring match)
_STATUS_PROBS: tuple[tuple[str, float], ...] = (
    ("out for season", 0.001),
    ("redshirt", 0.001),
    ("suspended", 0.005),
    ("out", 0.005),
    ("doubtful", 0.15),
    ("game time decision", 0.60),
    ("gtd", 0.60),
    ("questionable", 0.60),
    ("day-to-day", 0.60),
    ("probable", 0.90),
    ("cleared", 1.00),
    ("available", 1.00),
    ("active", 1.00),
)

_SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


@dataclass(frozen=True)
class PlayerImpact:
    player: str
    norm_name: str
    team: str
    conf: str
    position: str
    off_100: float  # OBPR (EvanMiya) or OBPM (Torvik) per 100 possessions
    def_100: float  # DBPR (EvanMiya) or DBPM (Torvik) per 100 possessions
    net_100: float  # BPR (EvanMiya) or BPM (Torvik) per 100 possessions
    min_share: float  # 0.0..1.0 share of team possessions/minutes
    prpg: float  # Torvik PRPG! (0.0 if absent)
    mpg: float
    gp: int
    source: str  # "evanmiya" | "torvik"


@dataclass(frozen=True)
class InjuryTransition:
    team: str
    player: str
    before: str
    after: str
    delta_p: float  # P(after) - P(before); negative = player more likely to miss
    spread_pts: float  # expected team-point swing (<0 = team gets weaker)
    total_pts: float  # expected game-total swing (>0 leans Over, <0 leans Under)
    min_share: float
    tier: str  # "noise" | "material" | "major"
    source: str  # "evanmiya" | "torvik" | "unmatched"
    net_100: float | None = None
    off_100: float | None = None
    def_100: float | None = None


@dataclass(frozen=True)
class StaleBookRead:
    expected_home_spread: float
    actual_home_move: float | None
    unpriced_gap: float | None
    stale_book: str
    lag_pts: float | None


def norm_player(raw: str) -> str:
    """Canonical ASCII lowercase player name (handles ``'Last, First'`` and suffixes)."""
    s = (raw or "").strip()
    if "," in s:
        last, _, first = s.partition(",")
        s = f"{first.strip()} {last.strip()}"
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = _NON_ALNUM_RE.sub(" ", s)
    s = _SUFFIX_RE.sub("", s)
    return " ".join(s.split())


def play_prob(status: str) -> float:
    s = (status or "").strip().lower()
    if not s:
        return 1.0
    for needle, prob in _STATUS_PROBS:
        if needle in s:
            return prob
    return 1.0


def _flt(raw: object, default: float = 0.0) -> float:
    try:
        v = float(str(raw).strip())
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def _int(raw: object, default: int = 0) -> int:
    try:
        return int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return default


def evanmiya_as_of(root: Path, day: Date) -> torvik.AsOf:
    folder = root / "evanmiya" / str(torvik.season_of(day))
    if not folder.exists():
        return torvik.AsOf(None, None, None)
    held = sorted(p for p in folder.glob("*.csv") if p.stem <= day.isoformat())
    if not held:
        return torvik.AsOf(None, None, None)
    captured = Date.fromisoformat(held[-1].stem)
    return torvik.AsOf(held[-1], captured, (day - captured).days)


def read_evanmiya_csv(path: Path) -> list[PlayerImpact]:
    """Parse an EvanMiya BPR CSV export (header-driven, flexible column naming)."""
    if not path.exists():
        return []
    out: list[PlayerImpact] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            low = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            name = low.get("player") or low.get("name") or ""
            team = low.get("team") or low.get("school") or ""
            if not name or not team:
                continue
            obpr = _flt(low.get("obpr") or low.get("o_bpr") or low.get("off_bpr"))
            dbpr = _flt(low.get("dbpr") or low.get("d_bpr") or low.get("def_bpr"))
            bpr_raw = low.get("bpr") or low.get("net_bpr")
            bpr = _flt(bpr_raw, default=obpr + dbpr) if bpr_raw else (obpr + dbpr)
            poss_pct = _flt(
                low.get("poss_pct")
                or low.get("poss%")
                or low.get("min_pct")
                or low.get("min%")
            )
            min_share = poss_pct / 100.0 if poss_pct > 1.0 else max(0.0, poss_pct)
            out.append(
                PlayerImpact(
                    player=name,
                    norm_name=norm_player(name),
                    team=team,
                    conf=low.get("conf") or low.get("conference") or "",
                    position=low.get("pos") or low.get("position") or "",
                    off_100=obpr,
                    def_100=dbpr,
                    net_100=bpr,
                    min_share=min(1.0, max(0.0, min_share)),
                    prpg=_flt(low.get("prpg") or low.get("porpag")),
                    mpg=_flt(low.get("mpg") or low.get("min")),
                    gp=_int(low.get("gp") or low.get("g")),
                    source="evanmiya",
                )
            )
    return out


def read_torvik_players(path: Path) -> list[PlayerImpact]:
    """Parse BartTorvik ``getadvstats.php?year={season}&csv=1`` (headerless 78-col CSV)."""
    if not path.exists():
        return []
    out: list[PlayerImpact] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for cols in csv.reader(fh):
            if len(cols) < 57:
                continue
            name = cols[0].strip()
            team = cols[1].strip()
            if not name or not team or name.lower() == "player_name":
                continue
            min_pct = _flt(cols[4])
            min_share = min(1.0, max(0.0, min_pct / 100.0))
            obpm = _flt(cols[55])
            dbpm = _flt(cols[56])
            bpm = _flt(cols[53], default=obpm + dbpm)
            out.append(
                PlayerImpact(
                    player=name,
                    norm_name=norm_player(name),
                    team=team,
                    conf=cols[2].strip(),
                    position=cols[64].strip() if len(cols) > 64 else "",
                    off_100=obpm,
                    def_100=dbpm,
                    net_100=bpm,
                    min_share=min_share,
                    prpg=_flt(cols[28]),
                    mpg=_flt(cols[54]),
                    gp=_int(cols[3]),
                    source="torvik",
                )
            )
    return out


def load_as_of(
    root: Path,
    day: Date,
    *,
    max_stale_days: int = 7,
) -> tuple[str, list[PlayerImpact]]:
    """Load strictly point-in-time player impact ratings (``<= day``), preferring EvanMiya BPR."""
    em = evanmiya_as_of(root, day)
    if em.usable(max_stale_days) and em.path is not None:
        players = read_evanmiya_csv(em.path)
        if players:
            return "evanmiya", players
    tv = torvik.as_of(root, "player_stats", day)
    if tv.usable(max_stale_days) and tv.path is not None:
        players = read_torvik_players(tv.path)
        if players:
            return "torvik", players
    return "", []


def index_players(
    players: Sequence[PlayerImpact],
) -> tuple[dict[tuple[str, str], PlayerImpact], dict[str, PlayerImpact], tuple[str, ...]]:
    """Build ``(team, norm_name)`` and unique ``norm_name`` lookup tables plus canonical team names."""
    by_team: dict[tuple[str, str], PlayerImpact] = {}
    counts: dict[str, int] = {}
    single: dict[str, PlayerImpact] = {}
    teams: set[str] = set()
    for p in players:
        by_team[(p.team, p.norm_name)] = p
        counts[p.norm_name] = counts.get(p.norm_name, 0) + 1
        single[p.norm_name] = p
        teams.add(p.team)
    unique = {k: v for k, v in single.items() if counts.get(k) == 1}
    return by_team, unique, tuple(sorted(teams))


def lookup_player(
    player_name: str,
    team_raw: str,
    by_team: Mapping[tuple[str, str], PlayerImpact],
    unique: Mapping[str, PlayerImpact],
    team_names: Sequence[str] = (),
) -> PlayerImpact | None:
    key = norm_player(player_name)
    if not key:
        return None
    if (team_raw, key) in by_team:
        return by_team[(team_raw, key)]
    if team_names:
        matched_team = teamstats.match_team(team_raw, team_names)
        if matched_team is not None and (matched_team, key) in by_team:
            return by_team[(matched_team, key)]
    return unique.get(key)


def player_spread_impact(
    pl: PlayerImpact,
    miss_prob: float,
    *,
    game_poss: float = DEFAULT_GAME_POSS,
) -> float:
    """Expected team point loss (positive = team gets weaker) if player misses with ``miss_prob``."""
    if miss_prob <= 0.0 or pl.min_share <= 0.0:
        return 0.0
    above_rep = max(0.0, pl.net_100 - NET_REP)
    return miss_prob * above_rep * pl.min_share * (game_poss / 100.0)


def player_total_impact(
    pl: PlayerImpact,
    miss_prob: float,
    *,
    game_poss: float = DEFAULT_GAME_POSS,
) -> float:
    """Expected game-total shift if player misses: losing high DBPR/DBPM raises total; high OBPR/OBPM lowers it."""
    if miss_prob <= 0.0 or pl.min_share <= 0.0:
        return 0.0
    off_loss = max(0.0, pl.off_100 - OFF_REP)
    def_loss = max(0.0, pl.def_100 - DEF_REP)
    return miss_prob * (def_loss - off_loss) * pl.min_share * (game_poss / 100.0)


def classify_transition(
    *,
    team: str,
    player: str,
    before: str,
    after: str,
    pl: PlayerImpact | None,
    game_poss: float = DEFAULT_GAME_POSS,
) -> InjuryTransition:
    dp = play_prob(after) - play_prob(before)
    if pl is None:
        # Unmatched player: keep conservative ("material" when moving to/from Out) so we never drop a real starter silently
        moving_out = play_prob(after) <= 0.15 or play_prob(before) <= 0.15
        tier = "material" if (abs(dp) >= 0.30 and moving_out) else "noise"
        return InjuryTransition(
            team=team,
            player=player,
            before=before,
            after=after,
            delta_p=round(dp, 3),
            spread_pts=0.0,
            total_pts=0.0,
            min_share=0.0,
            tier=tier,
            source="unmatched",
        )
    # dp < 0 => more likely to miss => team weakens (spread_pts < 0)
    full_spread = player_spread_impact(pl, 1.0, game_poss=game_poss)
    full_total = player_total_impact(pl, 1.0, game_poss=game_poss)
    spread_pts = round(dp * full_spread, 2)
    total_pts = round(-dp * full_total, 2)
    abs_sp = abs(spread_pts)
    moving_out = play_prob(after) <= 0.15 or play_prob(before) <= 0.15
    if abs_sp >= MAJOR_SPREAD_PTS or (pl.min_share >= MAJOR_MIN_SHARE and moving_out and abs(dp) >= 0.30):
        tier = "major"
    elif abs_sp < NOISE_SPREAD_PTS and pl.min_share < NOISE_MIN_SHARE:
        tier = "noise"
    else:
        tier = "material"
    return InjuryTransition(
        team=team,
        player=player,
        before=before,
        after=after,
        delta_p=round(dp, 3),
        spread_pts=spread_pts,
        total_pts=total_pts,
        min_share=round(pl.min_share, 3),
        tier=tier,
        source=pl.source,
        net_100=round(pl.net_100, 2),
        off_100=round(pl.off_100, 2),
        def_100=round(pl.def_100, 2),
    )


def diff_injuries(
    prev: Sequence[Injury],
    cur: Sequence[Injury],
    players: Sequence[PlayerImpact] = (),
    *,
    poss_by_team: Mapping[str, float] | None = None,
) -> list[InjuryTransition]:
    """Diff two RotoWire injury lists and size every status transition."""
    by_team, unique, team_names = index_players(players) if players else ({}, {}, ())
    prev_map: dict[tuple[str, str], Injury] = {
        (i.team.strip(), norm_player(i.player)): i for i in prev
    }
    cur_map: dict[tuple[str, str], Injury] = {
        (i.team.strip(), norm_player(i.player)): i for i in cur
    }
    transitions: list[InjuryTransition] = []
    for k in sorted(set(prev_map) | set(cur_map)):
        p_inj = prev_map.get(k)
        c_inj = cur_map.get(k)
        before = p_inj.status if p_inj is not None else "Active"
        after = c_inj.status if c_inj is not None else "Cleared"
        if before.strip().lower() == after.strip().lower():
            continue
        ref = c_inj or p_inj
        assert ref is not None
        pl = lookup_player(ref.player, ref.team, by_team, unique, team_names) if players else None
        gposs = DEFAULT_GAME_POSS
        if poss_by_team:
            matched_tm = pl.team if pl is not None else teamstats.match_team(ref.team, list(poss_by_team))
            if matched_tm and matched_tm in poss_by_team:
                gposs = poss_by_team[matched_tm]
        transitions.append(
            classify_transition(
                team=pl.team if pl is not None else ref.team,
                player=ref.player,
                before=before,
                after=after,
                pl=pl,
                game_poss=gposs,
            )
        )
    return transitions


def unknown_bpr_mass(
    team: str,
    listed: Sequence[tuple[str | None, Injury]],
    by_team: Mapping[tuple[str, str], PlayerImpact],
    unique: Mapping[str, PlayerImpact],
    team_names: Sequence[str] = (),
    *,
    game_poss: float = DEFAULT_GAME_POSS,
) -> float:
    """Sum of |spread_pts| for uncertain (GTD/Questionable/Doubtful) players on ``team`` (H3)."""
    total = 0.0
    for matched_team, inj in listed:
        if matched_team != team:
            continue
        p = play_prob(inj.status)
        if not (0.05 <= p <= 0.85):
            continue
        pl = lookup_player(inj.player, team, by_team, unique, team_names)
        if pl is None:
            continue
        total += player_spread_impact(pl, 1.0 - p, game_poss=game_poss)
    return round(total, 2)


def stale_book_lag(
    *,
    expected_home_spread: float,
    prev_home_spread: float | None,
    cur_home_spread: float | None,
    exec_quotes: Mapping[str, tuple[float, float]],  # book -> (side_line, american) for wanted side
    want_home: bool,
) -> StaleBookRead:
    """Measure unpriced gap and DK/BetMGM lag vs current sharp/consensus spread."""
    actual = (
        round(cur_home_spread - prev_home_spread, 2)
        if (cur_home_spread is not None and prev_home_spread is not None)
        else None
    )
    unpriced = round(expected_home_spread - actual, 2) if actual is not None else None
    stale_book = ""
    lag_pts: float | None = None
    if cur_home_spread is not None and abs(expected_home_spread) >= NOISE_SPREAD_PTS:
        cons_side = cur_home_spread if want_home else -cur_home_spread
        elig = [
            (bk, ln, am)
            for bk, (ln, am) in exec_quotes.items()
            if bk in EXEC_BOOKS and am >= -125.0
        ]
        if elig:
            best_bk, best_ln, _ = max(elig, key=lambda x: (x[1], x[2]))
            lag = round(best_ln - cons_side, 2)
            lag_pts = lag
            if lag >= STALE_BOOK_LAG_PTS:
                stale_book = best_bk
    return StaleBookRead(
        expected_home_spread=round(expected_home_spread, 2),
        actual_home_move=actual,
        unpriced_gap=unpriced,
        stale_book=stale_book,
        lag_pts=lag_pts,
    )


DEF_ANCHOR_MIN_DEF_100 = 3.5
DEF_ANCHOR_MIN_SHARE = 0.45
TOP_HEAVY_BPR_SHARE = 0.40


@dataclass(frozen=True)
class TeamInjuryProfile:
    star_out_pts: float
    unknown_bpr_mass: float
    def_anchor_out: bool
    top_heavy_star_risk: bool


def team_injury_profile(
    team: str,
    listed: Sequence[tuple[str | None, Injury]],
    players: Sequence[PlayerImpact],
    by_team: Mapping[tuple[str, str], PlayerImpact],
    unique: Mapping[str, PlayerImpact],
    team_names: Sequence[str] = (),
    *,
    game_poss: float = DEFAULT_GAME_POSS,
) -> TeamInjuryProfile:
    """Compute graded-only injury research flags for ``team`` (Phase 3 bands + H3)."""
    star_out = 0.0
    unk_mass = 0.0
    def_anchor = False
    pos_mass = sum(
        max(0.0, p.net_100) * p.min_share for p in players if p.team == team and p.net_100 > 0.0
    )
    top_heavy_risk = False
    for matched_team, inj in listed:
        if matched_team != team:
            continue
        p = play_prob(inj.status)
        if p >= 0.85:
            continue
        pl = lookup_player(inj.player, team, by_team, unique, team_names)
        if pl is None:
            continue
        miss = 1.0 - p
        pts = player_spread_impact(pl, miss, game_poss=game_poss)
        if p <= 0.15:
            star_out += pts
            if pl.def_100 >= DEF_ANCHOR_MIN_DEF_100 and pl.min_share >= DEF_ANCHOR_MIN_SHARE:
                def_anchor = True
        else:
            unk_mass += pts
        if pos_mass > 0.0 and pl.net_100 > 0.0:
            share = (pl.net_100 * pl.min_share) / pos_mass
            if share >= TOP_HEAVY_BPR_SHARE:
                top_heavy_risk = True
    return TeamInjuryProfile(
        star_out_pts=round(star_out, 2),
        unknown_bpr_mass=round(unk_mass, 2),
        def_anchor_out=def_anchor,
        top_heavy_star_risk=top_heavy_risk,
    )


def format_injury_badge(
    inj: Injury,
    pl: PlayerImpact | None,
    *,
    game_poss: float = DEFAULT_GAME_POSS,
) -> str:
    """Display-only impact badge for ``cbb_engine/output/pdf.py`` ``_injuries()``."""
    if pl is None:
        return ""
    metric = "BPR" if pl.source == "evanmiya" else "BPM"
    miss = 1.0 - play_prob(inj.status)
    est = player_spread_impact(pl, max(miss, 0.0), game_poss=game_poss)
    tot = player_total_impact(pl, max(miss, 0.0), game_poss=game_poss)
    tot_bit = f" | tot {tot:+.1f}" if abs(tot) >= 0.4 else ""
    return f" [{metric} {pl.net_100:+.1f} | {100 * pl.min_share:.0f}% min | est -{est:.1f} pts{tot_bit}]"


__all__ = [
    "DEFAULT_GAME_POSS",
    "DEF_ANCHOR_MIN_DEF_100",
    "DEF_ANCHOR_MIN_SHARE",
    "EXEC_BOOKS",
    "InjuryTransition",
    "MAJOR_SPREAD_PTS",
    "NOISE_MIN_SHARE",
    "NOISE_SPREAD_PTS",
    "PlayerImpact",
    "STALE_BOOK_LAG_PTS",
    "StaleBookRead",
    "TOP_HEAVY_BPR_SHARE",
    "TeamInjuryProfile",
    "classify_transition",
    "diff_injuries",
    "evanmiya_as_of",
    "format_injury_badge",
    "index_players",
    "load_as_of",
    "lookup_player",
    "norm_player",
    "play_prob",
    "player_spread_impact",
    "player_total_impact",
    "read_evanmiya_csv",
    "read_torvik_players",
    "stale_book_lag",
    "team_injury_profile",
    "unknown_bpr_mass",
]
