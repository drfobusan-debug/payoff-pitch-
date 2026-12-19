"""Graded-only CBB bands: flat 1u on every priced main-line row in a slice of the board.

Same bar as NHL and NBA (``engine_common.bands``): a band is called only at 150
games, 2 SE past what the market expects at the card's price, with both halves
agreeing. Nothing here touches pricing, gates or tiers. A row's context is what
was known before tip: the AP rank on the day's ESPN scoreboard, Torvik's rank and
adjusted-tempo third from the ``team_results`` table archived on or before the
slate (and the game's expected possessions from both teams' adjusted tempos), whether each team's last logged game (dated before the slate) was a loss,
days since its previous game, the first line captured that day, and each team's
season-to-date 2P% and 3P% gaps (made less allowed) once it has ``SHOOT_MIN_GAMES`` logged, and
its 3-point luck once it has ``LUCK_MIN_GAMES``, and from the same window whether its own threes run hot
(top ``HOT_SHARE`` of teams by points per game made above the league 3P%) and its 3PA-rate third.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date as Date
from datetime import timedelta
from statistics import mean, median, stdev

from cbb_engine import history
from cbb_engine.audit import pnl
from cbb_engine.data import capture, espn, player_impact, torvik
from cbb_engine.data.injuries import Injury
from cbb_engine.data.player_impact import PlayerImpact
from cbb_engine.data.vsin_splits import Public
from cbb_engine.output import teamstats
from engine_common.bands import MIN_N, BandRead, expected_false_calls
from engine_common.promotion import close_roi
from engine_runtime import ledger, quotes

MAIN = ("game_ats", "game_total", "game_ml")
POWER = frozenset({"ACC", "B10", "B12", "SEC", "BE"})
WEAK_RANK = 200
MID_RANK = 100
SLOW_SHARE = 1 / 3
SLOW_GAME_POSS = 68.4  # slowest third of this season's favourites by expected possessions, to 12/06
HOOK_SEVEN = (7.0, 7.5)  # points a home favourite lays
BIG_SPREAD = 15.0
MID_MAJOR_BIG = 9.0
PVM_SPREAD = (10.0, 29.5)  # points a Power favourite lays a mid-major
LONG_SHOT = 0.25
HEAVY_FAV = 0.85
MIRROR_SHARE = 0.9  # two bands of one market sharing this much of their games are one test seen from both sides
MOVE_PTS = 1.0
REST_LOOKBACK = 10
SHOOT_MIN_GAMES = 10
LUCK_MIN_GAMES = 5
LUCK_GAP = 4.0  # points per game of 3-point luck between the two teams
HOT_SHARE = 0.2  # top fifth of teams by own 3-point luck
VOLUME_SHARE = 1 / 3  # 3PA rate (3PA / FGA) thirds
DEF_COMBO_MIN_GAMES = 5
DEF_COMBO_FLOOR = 0.5  # minimum SD above median required on BOTH DRB% and 3P-rate D
DEF_COMBO_Z = 2.0  # combined DRB% + 3P-rate D score watch threshold (graded only)
POOR_DRB_FAV_SD = -0.5  # SOS-adjusted DRB% SD ceiling for fading a favourite (graded only)
KS_MIN_GAMES = 5
POOR_KS_FAV_SD = -0.67  # bottom ~25% pre-game Kill Shots/game SD ceiling for fading a favourite (graded only)
TIGHT_SPREAD = (1.0, 4.5)  # narrow spread range for late-game FT% closing band (graded only)
FT_PCT_GAP = 0.05  # minimum pre-tip FT% edge (5 percentage points)


@dataclass(frozen=True)
class Team:
    ap: int | None = None
    net_rank: int | None = None  # Torvik's rank as archived on or before the day
    conf_bottom_third: bool | None = None  # bottom third of its conference by Torvik rank as of the day
    slow: bool | None = None  # slowest third by Torvik adjusted tempo as of the day
    off_loss: bool | None = None  # last logged game before the day was a loss
    power: bool | None = None
    rest: int | None = None  # days since the previous game
    pace: str | None = None  # "slow" / "mid" / "fast": season-to-date tempo third
    adjt: float | None = None  # Torvik adjusted tempo as of the day
    two: float | None = None  # 2P% made less 2P% allowed, season to date (None under SHOOT_MIN_GAMES)
    three: float | None = None  # 3P% made less 3P% allowed, same window
    luck3: float | None = None  # points per game of margin from 3P% made and allowed vs league 3P%, season to date
    hot3: bool | None = None  # own 3P% made above league 3P% puts it in the top HOT_SHARE of teams, same window
    vol3: str | None = None  # "low" / "mid" / "high": 3PA-rate third, same window
    def_combo: float | None = None  # combined DRB% + 3P-rate D score (drb_sd + three_d_sd, None under DEF_COMBO_MIN_GAMES)
    def_combo_watch: bool | None = None  # both drb_sd and three_d_sd >= DEF_COMBO_FLOOR and score >= DEF_COMBO_Z
    drb_sd: float | None = None  # SOS-adjusted DRB% SD from D-I median (None under DEF_COMBO_MIN_GAMES)
    ftr: float | None = None  # offensive FT rate (FTA / FGA), season to date before tip
    ft_pct: float | None = None  # free-throw shooting % (FTM / FTA), season to date before tip
    drb_pct: float | None = None  # defensive rebound rate (DRB / (DRB + opp ORB)), season to date before tip
    off_3pa: float | None = None  # offensive 3PA rate (3PA / FGA), season to date before tip
    def_3pa: float | None = None  # opponent 3PA rate allowed (opp 3PA / opp FGA), lower is better
    ks_for_sd: float | None = None  # pre-game Kill Shots/game SD from D-I mean (None under KS_MIN_GAMES)
    star_out_pts: float | None = None  # expected spread pts missing from Out/Doubtful players (BPR/BPM)
    unknown_bpr_mass: float | None = None  # expected spread pts of GTD/Questionable uncertainty (H3)
    def_anchor_out: bool | None = None  # elite defensive anchor (high DBPR/DBPM big) ruled Out
    top_heavy_star_risk: bool | None = None  # >= 40% of positive BPR/BPM in one GTD/Out player


@dataclass(frozen=True)
class GameCtx:
    home: Team = Team()
    away: Team = Team()
    neutral: bool = False
    conference: bool = False
    opener: Mapping[tuple[str, str], float] = field(default_factory=dict)  # (market, side) -> first line
    public: Mapping[tuple[str, str], Public] = field(default_factory=dict)  # (market, side) -> VSiN shares before tip
    ats_fav: str | None = None  # the game's spread favourite across both sides' main rows (set by read_bands)
    home_spread: float | None = None  # median home line on the card's spread rows, graded or not (set by read_bands)
    poss: float | None = None  # expected possessions: home adjusted tempo x away / the table's mean, as of the day


Pred = Callable[[ledger.Row, GameCtx], bool]


def _me(r: ledger.Row, c: GameCtx) -> Team:
    return c.home if r.side == "home" else c.away


def _them(r: ledger.Row, c: GameCtx) -> Team:
    return c.away if r.side == "home" else c.home


def _fav(r: ledger.Row, c: GameCtx) -> bool:
    if r.market == "game_ats":
        if c.ats_fav is not None:
            return r.side == c.ats_fav
        return r.line is not None and r.line < 0
    return (r.p_fair or 0.0) > 0.5


def _ats(r: ledger.Row) -> bool:
    return r.market == "game_ats"


def _moved(r: ledger.Row, c: GameCtx) -> bool:
    first = c.opener.get((r.market, r.side))
    if first is None or r.line is None:
        return False
    toward = r.line - first if r.side == "over" else first - r.line
    return toward >= MOVE_PTS


def _rlm(r: ledger.Row, c: GameCtx) -> bool:
    """The number moved a point or more toward this side while the tickets leaned the other way.

    Both halves are required: a move with no split on record is steam, not a reverse move,
    and a ticket minority with no move is just the quiet side."""
    pub = c.public.get((r.market, r.side))
    return pub is not None and pub.majority is False and _moved(r, c)


def _b2b(t: Team) -> bool:
    return t.rest == 1


def _weak(c: GameCtx) -> bool:
    return all(t.net_rank is not None and t.net_rank > WEAK_RANK for t in (c.home, c.away))


def _conf_bottom_third(c: GameCtx) -> bool:
    return c.conference and bool(c.home.conf_bottom_third) and bool(c.away.conf_bottom_third)


def _both_top(c: GameCtx, ceiling: int) -> bool:
    return all(t.net_rank is not None and t.net_rank <= ceiling for t in (c.home, c.away))


def _ftr_drb_def3pa_edge(r: ledger.Row, c: GameCtx) -> bool:
    me, them = _me(r, c), _them(r, c)
    if (
        me.ftr is None or them.ftr is None
        or me.drb_pct is None or them.drb_pct is None
        or me.def_3pa is None or them.def_3pa is None
    ):
        return False
    return me.ftr > them.ftr and me.drb_pct > them.drb_pct and me.def_3pa < them.def_3pa


def _ftr_drb_off3pa_edge(r: ledger.Row, c: GameCtx) -> bool:
    me, them = _me(r, c), _them(r, c)
    if (
        me.ftr is None or them.ftr is None
        or me.drb_pct is None or them.drb_pct is None
        or me.off_3pa is None or them.off_3pa is None
    ):
        return False
    return me.ftr > them.ftr and me.drb_pct > them.drb_pct and me.off_3pa > them.off_3pa


def _tight_ft_edge(r: ledger.Row, c: GameCtx) -> bool:
    if not _ats(r) or not _both_top(c, 100) or r.line is None:
        return False
    if not (TIGHT_SPREAD[0] <= abs(r.line) <= TIGHT_SPREAD[1]):
        return False
    me, them = _me(r, c), _them(r, c)
    return me.ft_pct is not None and them.ft_pct is not None and (me.ft_pct - them.ft_pct) >= FT_PCT_GAP


def _mid_tier(c: GameCtx) -> bool:
    return all(t.net_rank is not None and MID_RANK < t.net_rank <= WEAK_RANK for t in (c.home, c.away))


def _slow_game(c: GameCtx) -> bool:
    return c.poss is not None and c.poss < SLOW_GAME_POSS


def _hook_seven(r: ledger.Row) -> bool:
    return r.line is not None and HOOK_SEVEN[0] <= abs(r.line) <= HOOK_SEVEN[1]


def _both_off_loss(c: GameCtx) -> bool:
    return bool(c.home.off_loss and c.away.off_loss)


def _inside_not_outside(r: ledger.Row, c: GameCtx) -> bool:
    """This side's 2P% gap beats the opponent's while its 3P% gap trails: a better inside team that has shot worse from three."""
    me, them = _me(r, c), _them(r, c)
    if None in (me.two, me.three, them.two, them.three):
        return False
    return me.two > them.two and me.three < them.three  # type: ignore[operator]


def _colder_from_three(r: ledger.Row, c: GameCtx) -> bool:
    """This side's 3-point luck trails the opponent's by ``LUCK_GAP`` or more points per game."""
    me, them = _me(r, c).luck3, _them(r, c).luck3
    return me is not None and them is not None and them - me >= LUCK_GAP


def _hot(t: Team, vol: str) -> bool:
    return bool(t.hot3) and t.vol3 == vol


def _fade_hot_low_volume(r: ledger.Row, c: GameCtx) -> bool:
    """The opponent runs hot from three on few attempts (the likeliest luck); this side doesn't."""
    return _hot(_them(r, c), "low") and not _hot(_me(r, c), "low")


def _hot_high_volume(r: ledger.Row, c: GameCtx) -> bool:
    return _hot(_me(r, c), "high") and not _hot(_them(r, c), "high")


def _fade_poor_drb_fav(r: ledger.Row, c: GameCtx) -> bool:
    """Underdog ATS against a favourite whose SOS-adjusted DRB% is at or below ``POOR_DRB_FAV_SD``."""
    if not _ats(r) or _fav(r, c):
        return False
    if c.ats_fav is None and (r.line is None or r.line <= 0):
        return False
    opp_drb = _them(r, c).drb_sd
    return opp_drb is not None and opp_drb <= POOR_DRB_FAV_SD


def _fade_poor_ks_fav(r: ledger.Row, c: GameCtx) -> bool:
    """Underdog ATS against a favourite whose pre-game Kill Shots/game is at or below ``POOR_KS_FAV_SD``."""
    if not _ats(r) or _fav(r, c):
        return False
    if c.ats_fav is None and (r.line is None or r.line <= 0):
        return False
    opp_ks = _them(r, c).ks_for_sd
    return opp_ks is not None and opp_ks <= POOR_KS_FAV_SD


def _neutral_dog(r: ledger.Row, c: GameCtx, pts: float) -> bool:
    """The underdog's spread row on a neutral court, getting ``pts`` or more."""
    return _ats(r) and c.neutral and not _fav(r, c) and r.line is not None and r.line >= pts


def _both_mid_major(c: GameCtx) -> bool:
    return c.home.power is False and c.away.power is False


def _power_fav_of_mid_major(c: GameCtx) -> bool:
    """A Power team lays a mid-major ``PVM_SPREAD`` points on the card's spread."""
    if c.home_spread is None or c.home.power is None or c.away.power is None or c.home.power == c.away.power:
        return False
    lay = -c.home_spread if c.home.power else c.home_spread
    return PVM_SPREAD[0] <= lay < PVM_SPREAD[1] + 0.5


def _side(market: str, side: str, fav: bool | None = None) -> Pred:
    return lambda r, c: r.market == market and r.side == side and (fav is None or _fav(r, c) == fav)


BANDS: tuple[tuple[str, Pred], ...] = (
    ("home favourite ATS", _side("game_ats", "home", True)),
    ("home underdog ATS", _side("game_ats", "home", False)),
    ("away favourite ATS", _side("game_ats", "away", True)),
    ("away underdog ATS", _side("game_ats", "away", False)),
    ("home favourite ML", _side("game_ml", "home", True)),
    ("home underdog ML", _side("game_ml", "home", False)),
    ("away favourite ML", _side("game_ml", "away", True)),
    ("away underdog ML", _side("game_ml", "away", False)),
    ("ML long shot (no-vig < 25%)", lambda r, c: r.market == "game_ml" and (r.p_fair or 1.0) < LONG_SHOT),
    ("ML heavy favourite (no-vig >= 85%)", lambda r, c: r.market == "game_ml" and (r.p_fair or 0.0) >= HEAVY_FAV),
    ("AP-ranked road favourite ATS", lambda r, c: _ats(r) and r.side == "away" and not c.neutral and _me(r, c).ap is not None and _fav(r, c)),
    ("AP-ranked road underdog ATS", lambda r, c: _ats(r) and r.side == "away" and not c.neutral and _me(r, c).ap is not None and not _fav(r, c)),
    ("neutral site favourite ATS", lambda r, c: _ats(r) and c.neutral and _fav(r, c)),
    ("neutral site underdog ATS", lambda r, c: _ats(r) and c.neutral and not _fav(r, c)),
    ("line moved >= 1 toward the side ATS", lambda r, c: _ats(r) and _moved(r, c)),
    ("line moved >= 1 toward the side total", lambda r, c: r.market == "game_total" and _moved(r, c)),
    ("reverse line move (>= 1 against the ticket majority) ATS", lambda r, c: _ats(r) and _rlm(r, c)),
    ("reverse line move (>= 1 against the ticket majority) favourite ATS", lambda r, c: _ats(r) and _rlm(r, c) and _fav(r, c)),
    ("reverse line move (>= 1 against the ticket majority) underdog ATS", lambda r, c: _ats(r) and _rlm(r, c) and not _fav(r, c)),
    ("reverse line move (>= 1 against the ticket majority) total", lambda r, c: r.market == "game_total" and _rlm(r, c)),
    ("team on a back-to-back ATS", lambda r, c: _ats(r) and _b2b(_me(r, c)) and not _b2b(_them(r, c))),
    ("rested (2+ days) vs a back-to-back ATS", lambda r, c: _ats(r) and (_me(r, c).rest or 0) >= 2 and _b2b(_them(r, c))),
    ("a team on a back-to-back: Under", lambda r, c: r.market == "game_total" and r.side == "under" and (_b2b(c.home) or _b2b(c.away))),
    ("weak game (both Torvik rank > 200) favourite ATS", lambda r, c: _ats(r) and _weak(c) and _fav(r, c)),
    ("weak game (both Torvik rank > 200) underdog ATS", lambda r, c: _ats(r) and _weak(c) and not _fav(r, c)),
    ("mid tier (both Torvik rank 101-200) favourite ATS", lambda r, c: _ats(r) and _mid_tier(c) and _fav(r, c)),
    ("mid tier (both Torvik rank 101-200) underdog ATS", lambda r, c: _ats(r) and _mid_tier(c) and not _fav(r, c)),
    ("slow game (< 68.4 expected possessions) away favourite ATS",
        lambda r, c: _ats(r) and r.side == "away" and _slow_game(c) and _fav(r, c)),
    ("slow game (< 68.4 expected possessions) home underdog ATS",
        lambda r, c: _ats(r) and r.side == "home" and _slow_game(c) and not _fav(r, c)),
    ("home favourite of 7-7.5 ATS", lambda r, c: _ats(r) and r.side == "home" and _hook_seven(r) and _fav(r, c)),
    ("away underdog of 7-7.5 ATS", lambda r, c: _ats(r) and r.side == "away" and _hook_seven(r) and not _fav(r, c)),
    ("bounce back: side off a loss ATS", lambda r, c: _ats(r) and bool(_me(r, c).off_loss) and not _them(r, c).off_loss),
    ("bounce back: both off a loss, favourite ATS", lambda r, c: _ats(r) and _both_off_loss(c) and _fav(r, c)),
    ("bounce back: both off a loss, underdog ATS", lambda r, c: _ats(r) and _both_off_loss(c) and not _fav(r, c)),
    ("mid-major vs power conference: mid-major ATS", lambda r, c: _ats(r) and _me(r, c).power is False and _them(r, c).power is True),
    ("conference game underdog ATS", lambda r, c: _ats(r) and c.conference and not _fav(r, c)),
    ("conference bottom-33% (both Torvik bottom third of conf) underdog ATS", lambda r, c: _ats(r) and _conf_bottom_third(c) and not _fav(r, c)),
    ("non-conference underdog ATS", lambda r, c: _ats(r) and not c.conference and not _fav(r, c)),
    ("conference game Under", lambda r, c: r.market == "game_total" and r.side == "under" and c.conference),
    ("conference game Over", lambda r, c: r.market == "game_total" and r.side == "over" and c.conference),
    ("non-conference Under", lambda r, c: r.market == "game_total" and r.side == "under" and not c.conference),
    ("every Over", _side("game_total", "over")),
    ("every Under", _side("game_total", "under")),
    ("both teams slow tempo: Under", lambda r, c: r.market == "game_total" and r.side == "under" and bool(c.home.slow and c.away.slow)),
    ("big spread (>= 15) favourite ATS", lambda r, c: _ats(r) and r.line is not None and r.line <= -BIG_SPREAD),
    ("big spread (>= 15) underdog ATS", lambda r, c: _ats(r) and r.line is not None and r.line >= BIG_SPREAD),
    ("neutral court: underdog of 15+ ATS", lambda r, c: _neutral_dog(r, c, BIG_SPREAD)),
    ("neutral court, both mid-major: underdog of 9+ ATS", lambda r, c: _neutral_dog(r, c, MID_MAJOR_BIG) and _both_mid_major(c)),
    ("Power vs mid-major, Power fav 10-29.5: Under",
        lambda r, c: r.market == "game_total" and r.side == "under" and _power_fav_of_mid_major(c)),
    ("exploratory: underdog better 2P%, worse 3P% (10+ games) ATS", lambda r, c: _ats(r) and not _fav(r, c) and _inside_not_outside(r, c)),
    ("colder 3-pt luck side (gap 4+ pts/game) ATS", lambda r, c: _ats(r) and _colder_from_three(r, c)),
    ("fade a hot 3-pt team on a low 3PA rate ATS", lambda r, c: _ats(r) and _fade_hot_low_volume(r, c)),
    ("hot 3-pt team on a high 3PA rate ATS", lambda r, c: _ats(r) and _hot_high_volume(r, c)),
    ("hot 3-pt team on a high 3PA rate: Over",
        lambda r, c: r.market == "game_total" and r.side == "over" and (_hot(c.home, "high") or _hot(c.away, "high"))),
    ("strong DRB% + 3P-rate D combo (both >= 0.5 SD, comb >= 2.0) ATS",
        lambda r, c: _ats(r) and bool(_me(r, c).def_combo_watch)),
    ("fade poor SOS-DRB% favourite (<= -0.5 SD) ATS", _fade_poor_drb_fav),
    ("fade poor kill-shot favourite (KS_for <= -0.67 SD) ATS", _fade_poor_ks_fav),
    (
        "mid-major ATS vs unpriced star Out (>= 1.5 pts)",
        lambda r, c: _ats(r)
        and _both_mid_major(c)
        and (_them(r, c).star_out_pts or 0.0) >= player_impact.MAJOR_SPREAD_PTS
        and (
            c.opener.get((r.market, r.side)) is None
            or r.line is None
            or abs(r.line - c.opener[(r.market, r.side)])
            < 0.5 * (_them(r, c).star_out_pts or 0.0)
        ),
    ),
    (
        "elite defensive anchor Out: Over",
        lambda r, c: r.market == "game_total"
        and r.side == "over"
        and bool(c.home.def_anchor_out or c.away.def_anchor_out),
    ),
    (
        "fade top-heavy favourite (>= 40% BPR in GTD/Out star) ATS",
        lambda r, c: _ats(r) and not _fav(r, c) and bool(_them(r, c).top_heavy_star_risk),
    ),
    (
        "conference Top-100 vs Top-100: edge in FTR + DRB% + Def 3PA ATS",
        lambda r, c: _ats(r) and c.conference and _both_top(c, 100) and _ftr_drb_def3pa_edge(r, c),
    ),
    (
        "Top-50 vs Top-50: edge in FTR + DRB% + Def 3PA ATS",
        lambda r, c: _ats(r) and _both_top(c, 50) and _ftr_drb_def3pa_edge(r, c),
    ),
    (
        "conference Top-100 vs Top-100: edge in FTR + DRB% + Off 3PA ATS",
        lambda r, c: _ats(r) and c.conference and _both_top(c, 100) and _ftr_drb_off3pa_edge(r, c),
    ),
    (
        "Top-50 vs Top-50: edge in FTR + DRB% + Off 3PA ATS",
        lambda r, c: _ats(r) and _both_top(c, 50) and _ftr_drb_off3pa_edge(r, c),
    ),
    ("Top-100 vs Top-100 (spread 1-4.5): FT% edge >= 5% ATS", _tight_ft_edge),
)


# Bands whose rule or range was picked from this season's games, read again on slates from the
# day it was fixed, so the record the pick never saw shows beside the season's.
CLEAN_STARTS: Mapping[str, str] = {
    "Power vs mid-major, Power fav 10-29.5: Under": "2026-11-21",
    "weak game (both Torvik rank > 200) underdog ATS": "2026-11-30",
    "mid tier (both Torvik rank 101-200) favourite ATS": "2026-12-07",
    "slow game (< 68.4 expected possessions) away favourite ATS": "2026-12-07",
    "home favourite of 7-7.5 ATS": "2026-12-07",
    "fade a hot 3-pt team on a low 3PA rate ATS": "2026-12-04",
    "hot 3-pt team on a high 3PA rate ATS": "2026-12-04",
    "hot 3-pt team on a high 3PA rate: Over": "2026-12-04",
    "strong DRB% + 3P-rate D combo (both >= 0.5 SD, comb >= 2.0) ATS": "2026-12-10",
    "fade poor SOS-DRB% favourite (<= -0.5 SD) ATS": "2026-12-10",
    "fade poor kill-shot favourite (KS_for <= -0.67 SD) ATS": "2026-12-11",
    "mid-major ATS vs unpriced star Out (>= 1.5 pts)": "2026-12-16",
    "elite defensive anchor Out: Over": "2026-12-16",
    "fade top-heavy favourite (>= 40% BPR in GTD/Out star) ATS": "2026-12-16",
    "conference game Over": "2026-12-19",
    "conference bottom-33% (both Torvik bottom third of conf) underdog ATS": "2026-12-19",
    "conference Top-100 vs Top-100: edge in FTR + DRB% + Def 3PA ATS": "2026-12-19",
    "Top-50 vs Top-50: edge in FTR + DRB% + Def 3PA ATS": "2026-12-19",
    "conference Top-100 vs Top-100: edge in FTR + DRB% + Off 3PA ATS": "2026-12-19",
    "Top-50 vs Top-50: edge in FTR + DRB% + Off 3PA ATS": "2026-12-19",
    "Top-100 vs Top-100 (spread 1-4.5): FT% edge >= 5% ATS": "2026-12-19",
}


def clean_start_name(name: str, start: str) -> str:
    return f"{name}, from {start} (clean start)"


def one_slate_per_game(rows: Iterable[ledger.Row]) -> list[ledger.Row]:
    """Keep each (game, market, side) from one slate only, so a game captured on several daily slates counts once.

    The slate of its own US tip day wins; failing that the latest slate before it, else the earliest.
    """
    by_bet: dict[tuple[str, str, str], list[ledger.Row]] = defaultdict(list)
    for r in rows:
        by_bet[(r.event_id, r.market, r.side)].append(r)
    out: list[ledger.Row] = []
    for rs in by_bet.values():
        slates = sorted({r.slate_date for r in rs})
        tip = tip_day(max(rs, key=lambda r: r.slate_date).tip_utc)
        day = tip.isoformat() if tip else ""
        before = [d for d in slates if d <= day]
        keep = before[-1] if before else slates[0]
        out += [r for r in rs if r.slate_date == keep]
    return out


def main_rows(rows: Iterable[ledger.Row]) -> list[ledger.Row]:
    """One graded row per (game, market, side) from the game's own slate: the most-quoted line, median price."""
    groups: dict[tuple[str, str, str, str], list[ledger.Row]] = defaultdict(list)
    graded = [
        r for r in rows
        if r.bet_of_record and r.market in MAIN and r.outcome in ("win", "loss", "push") and r.pnl is not None and r.p_fair
    ]
    for r in one_slate_per_game(graded):
        groups[(r.slate_date, r.event_id, r.market, r.side)].append(r)
    out: list[ledger.Row] = []
    for rs in groups.values():
        by_line: dict[float | None, list[ledger.Row]] = defaultdict(list)
        for r in rs:
            by_line[r.line].append(r)
        pick = max(by_line.values(), key=len)
        pick.sort(key=lambda r: pnl(r, "win") or 0.0)
        out.append(pick[len(pick) // 2])
    return sorted(out, key=lambda r: (r.slate_date, r.tip_utc, r.event_id, r.market, r.side))


def market_expected(r: ledger.Row) -> float:
    """Flat 1u at the row's price settled at the no-vig consensus; a push expects nothing."""
    if r.outcome == "push" or r.p_fair is None:
        return 0.0
    return r.p_fair * (pnl(r, "win") or 0.0) - (1.0 - r.p_fair)


def ats_favourites(main: Iterable[ledger.Row]) -> dict[str, str]:
    """Each game's spread favourite from its two main rows, so a game has one favourite and one underdog.

    Two execution books can disagree on who is favoured (DraftKings Albany -1.5, BetMGM Dartmouth -1.5),
    and each side's best line is then +1.5. The lower line is the favourite; at equal lines the side
    with the higher no-vig cover chance is. A game with one side recorded, or a dead tie, is left out."""
    by_game: dict[str, dict[str, ledger.Row]] = defaultdict(dict)
    for r in main:
        if r.market == "game_ats" and r.line is not None and r.side in ("home", "away"):
            by_game[r.event_id][r.side] = r
    out: dict[str, str] = {}
    for eid, sides in by_game.items():
        if len(sides) < 2:
            continue
        h, a = sides["home"], sides["away"]
        key_h, key_a = (h.line, -(h.p_fair or 0.0)), (a.line, -(a.p_fair or 0.0))
        if key_h != key_a:
            out[eid] = "home" if key_h < key_a else "away"
    return out


def card_home_spreads(rows: Iterable[ledger.Row]) -> dict[str, float]:
    """Each game's median home line across its card spread rows on its own slate, graded or not.

    Big spreads are often research rows the grader leaves ungraded, so ``main_rows`` has no spread for them."""
    ats = [r for r in rows if r.bet_of_record and r.market == "game_ats" and r.side == "home" and r.line is not None]
    lines: dict[str, list[float]] = defaultdict(list)
    for r in one_slate_per_game(ats):
        lines[r.event_id].append(r.line)  # type: ignore[arg-type]
    return {eid: sorted(v)[len(v) // 2] for eid, v in lines.items()}


Sides = Mapping[tuple[str, str, str], tuple[str, float | None]]


def read_bands(rows: Iterable[ledger.Row], ctx: Mapping[str, GameCtx]) -> list[BandRead]:
    rows = list(rows)
    main = [r for r in main_rows(rows) if r.event_id in ctx]
    favs = ats_favourites(main)
    spreads = card_home_spreads(rows)
    ctx = {eid: replace(c, ats_fav=favs.get(eid), home_spread=spreads.get(eid)) for eid, c in ctx.items()}
    out: list[BandRead] = []
    seen: list[tuple[BandRead, Sides]] = []
    for name, hit in BANDS:
        rs = [r for r in main if hit(r, ctx[r.event_id])]
        read = _read(name, rs)
        out.append(read)
        seen.append((read, {(r.slate_date, r.event_id, r.market): (r.side, None if r.line is None else abs(r.line)) for r in rs}))
        if name in CLEAN_STARTS:
            start = CLEAN_STARTS[name]
            out.append(_read(clean_start_name(name, start), [r for r in rs if r.slate_date >= start]))
    _mark_shadows(seen)
    return out


def _mark_shadows(bands: list[tuple[BandRead, Sides]]) -> None:
    """Largest first, each band is a test of its own unless it shadows one already kept, which stays kept:
    every marked band points at a kept band at least as large, and no two kept bands shadow each other."""
    kept: list[tuple[BandRead, Sides]] = []
    for read, sides in sorted(bands, key=lambda b: -len(b[1])):
        read.mirror_of = next((f"{kind} {k.name}" for k, k_sides in kept if (kind := _shadow(k_sides, sides))), "")
        if not read.mirror_of:
            kept.append((read, sides))


def _shadow(a: Sides, b: Sides) -> str:
    """``b`` is no separate test when ``MIRROR_SHARE`` of the larger band's games are the same bets ("same bets
    as") or the other side at the same number ("mirror of": the excess negated). Over 140.5 against Under 141
    can both win, so a different line is no mirror."""
    if not (a and b):
        return ""
    bar = MIRROR_SHARE * max(len(a), len(b))
    if sum(a.get(k) == v for k, v in b.items()) >= bar:
        return "same bets as"
    if sum(k in a and a[k][0] != side and a[k][1] == line for k, (side, line) in b.items()) >= bar:
        return "mirror of"
    return ""


def false_call_line(reads: Sequence[BandRead]) -> str:
    """How many calls chance alone would make across the independent bands (clean starts and mirrors left out)."""
    tested, chance, called = expected_false_calls([b for b in reads if "(clean start)" not in b.name])
    return (
        f"{tested} independent band(s) at {MIN_N}+ games: chance alone would call up to ~{chance:.1f} of them; "
        f"{called} called"
    )


def _read(name: str, rs: Sequence[ledger.Row]) -> BandRead:
    game: dict[tuple[str, str], float] = {}
    exp: dict[tuple[str, str], float] = {}
    for r in rs:
        k = (r.slate_date, r.event_id)
        game[k] = game.get(k, 0.0) + (r.pnl or 0.0)
        exp[k] = exp.get(k, 0.0) + market_expected(r)
    closes = [c for c in (close_implied(r) for r in rs) if c is not None]
    return BandRead(name, [r.pnl or 0.0 for r in rs], list(game.values()), [market_expected(r) for r in rs], list(exp.values()), closes)


def close_implied(r: ledger.Row) -> float | None:
    """Close-implied ROI of the row's price at a pre-tip close; None for pushes or no close."""
    if r.outcome == "push" or r.close_consensus is None or r.close_status != "pre_tip":
        return None
    if r.american is None:
        return None
    return close_roi(r.close_consensus, r.american)


def render(reads: Sequence[BandRead]) -> str:
    lines = ["Bands (graded only; flat 1u per main-line row; excess = units less what the no-vig market expects)"]
    for b in reads:
        h1, h2 = b.halves
        lines.append(
            f"  {b.name:<48} n={b.n:<5} {b.record:<9} {b.units:+7.1f}u roi {100 * b.roi:+6.1f}%"
            f"  excess {b.excess:+6.1f} ± {b.se:4.1f}  halves {h1:+5.1f}/{h2:+5.1f}  {b.price_read}  {b.verdict}"
        )
    lines.append(f"  {false_call_line(reads)}")
    return "\n".join(lines)


@dataclass(frozen=True)
class LogGame:
    day: Date
    team: str
    poss: float
    pts: float
    opp_pts: float
    two: tuple[float, float] = (0.0, 0.0)  # 2PM, 2PA
    three: tuple[float, float] = (0.0, 0.0)  # 3PM, 3PA
    opp_two: tuple[float, float] = (0.0, 0.0)
    opp_three: tuple[float, float] = (0.0, 0.0)
    drb: float = 0.0
    opp_orb: float = 0.0
    opp: str = ""
    orb: float = 0.0
    opp_drb: float = 0.0
    fta: float = 0.0
    ftm: float = 0.0


def parse_logs(logs: Iterable[list[str]]) -> list[LogGame]:
    """Torvik ``getgamestats`` rows reduced to what the bands read."""
    out: list[LogGame] = []
    for row in logs:
        if len(row) < 30:
            continue
        day = teamstats._date(row[0])
        parsed = teamstats._box(row[29], row[2])
        if day is None or parsed is None:
            continue
        own, opp, poss = parsed
        out.append(
            LogGame(
                day, row[2], poss, own["pts"], opp["pts"],
                *(_shots(own) + _shots(opp)), own["drb"], opp["orb"],
                row[4], own["orb"], opp["drb"], own["fta"], own["ftm"],
            )
        )
    return out


def ft_rates(logs: Sequence[LogGame], before: Date) -> dict[str, float]:
    """Per Torvik team with ``DEF_COMBO_MIN_GAMES`` logged before ``before``: pooled FT% (FTM / FTA)."""
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for g in logs:
        if g.day < before:
            a = acc[g.team]
            a[0] += 1.0
            a[1] += g.ftm
            a[2] += g.fta
    return {t: ftm / fta for t, (n, ftm, fta) in acc.items() if n >= DEF_COMBO_MIN_GAMES and fta > 0}


def three_way_rates(logs: Sequence[LogGame], before: Date) -> dict[str, tuple[float, float, float, float]]:
    """Per Torvik team with ``DEF_COMBO_MIN_GAMES`` logged before ``before``: (FTR, DRB%, Off 3PA, Def 3PA)."""
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0] * 8)
    for g in logs:
        if g.day < before:
            a = acc[g.team]
            a[0] += 1.0
            a[1] += g.fta
            a[2] += g.two[1] + g.three[1]
            a[3] += g.drb
            a[4] += g.opp_orb
            a[5] += g.three[1]
            a[6] += g.opp_three[1]
            a[7] += g.opp_two[1] + g.opp_three[1]
    out: dict[str, tuple[float, float, float, float]] = {}
    for t, (n, fta, fga, drb, opp_orb, tpa, opp_tpa, opp_fga) in acc.items():
        if n >= DEF_COMBO_MIN_GAMES and fga > 0 and (drb + opp_orb) > 0 and opp_fga > 0:
            out[t] = (fta / fga, drb / (drb + opp_orb), tpa / fga, opp_tpa / opp_fga)
    return out


def _shots(box: Mapping[str, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    return (box["fgm"] - box["tpm"], box["fga"] - box["tpa"]), (box["tpm"], box["tpa"])


def shooting(logs: Sequence[LogGame], before: Date) -> dict[str, tuple[float, float]]:
    """Per Torvik team with ``SHOOT_MIN_GAMES`` logged before ``before``: (2P% gap, 3P% gap), each made less allowed,
    pooled over shots."""
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0] * 9)
    for g in logs:
        if g.day < before:
            a = acc[g.team]
            a[0] += 1
            for i, v in enumerate((*g.two, *g.three, *g.opp_two, *g.opp_three), 1):
                a[i] += v
    out: dict[str, tuple[float, float]] = {}
    for t, (n, m2, a2, m3, a3, om2, oa2, om3, oa3) in acc.items():
        if n >= SHOOT_MIN_GAMES and a2 and a3 and oa2 and oa3:
            out[t] = (m2 / a2 - om2 / oa2, m3 / a3 - om3 / oa3)
    return out


def three_luck(logs: Sequence[LogGame], before: Date) -> dict[str, float]:
    """Per Torvik team with ``LUCK_MIN_GAMES`` logged before ``before``: points per game its margin gained from
    3P% made above, and 3P% allowed below, the league's pooled 3P% over the same games. Teams' 3P% barely
    carries forward (about 15% of a November gap lasts), so this is mostly luck."""
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0] * 5)
    for g in logs:
        if g.day < before:
            a = acc[g.team]
            a[0] += 1
            for i, v in enumerate((*g.three, *g.opp_three), 1):
                a[i] += v
    made, tried = sum(a[1] for a in acc.values()), sum(a[2] for a in acc.values())
    if not tried:
        return {}
    lg = made / tried
    return {
        t: 3 * ((m3 - lg * a3) - (om3 - lg * oa3)) / n
        for t, (n, m3, a3, om3, oa3) in acc.items()
        if n >= LUCK_MIN_GAMES and a3 and oa3
    }


def three_heat(logs: Sequence[LogGame], before: Date) -> dict[str, tuple[bool, str]]:
    """Per Torvik team with ``LUCK_MIN_GAMES`` logged before ``before``: (hot, volume). Hot is the top ``HOT_SHARE``
    by points per game its own threes made above the league's pooled 3P%; volume is its 3PA-rate (3PA / FGA) third."""
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0] * 4)
    for g in logs:
        if g.day < before:
            a = acc[g.team]
            a[0] += 1
            a[1] += g.three[0]
            a[2] += g.three[1]
            a[3] += g.two[1] + g.three[1]
    teams = {t: a for t, a in acc.items() if a[0] >= LUCK_MIN_GAMES and a[2] and a[3]}
    made, tried = sum(a[1] for a in teams.values()), sum(a[2] for a in teams.values())
    if not tried:
        return {}
    lg = made / tried
    heat = {t: 3 * (m3 - lg * a3) / n for t, (n, m3, a3, _) in teams.items()}
    rate = {t: a3 / fga for t, (_, _, a3, fga) in teams.items()}
    n = len(teams)
    hot = set(sorted(heat, key=lambda t: -heat[t])[: round(n * HOT_SHARE)])
    third = {t: "low" if i < n * VOLUME_SHARE else "high" if i >= n * (1 - VOLUME_SHARE) else "mid"
             for i, t in enumerate(sorted(rate, key=lambda t: rate[t]))}
    return {t: (t in hot, third[t]) for t in teams}


@dataclass(frozen=True)
class DefCombo:
    """Pre-tip SOS-adjusted defensive rebounding + 3-point volume suppression profile for one Torvik team."""

    team: str
    games: int
    drb_rate: float      # SOS-adjusted DRB% (raw DRB% + opp-baseline ORB% adjustment)
    opp_3pa_rate: float  # SOS-adjusted opp 3PA% (raw opp 3PA% - opp-baseline 3PA% adjustment; lower is better D)
    drb_sd: float        # SD away from D-I median (+ = better DRB%)
    three_d_sd: float    # SD away from D-I median (+ = stronger 3P-rate suppression)
    score: float         # combined score = drb_sd + three_d_sd
    score_sd: float      # combined score's own SD away from D-I median

    @property
    def watched(self) -> bool:
        return self.drb_sd >= DEF_COMBO_FLOOR and self.three_d_sd >= DEF_COMBO_FLOOR and self.score >= DEF_COMBO_Z


def def_combo(logs: Sequence[LogGame], before: Date) -> list[DefCombo]:
    """Daily ranking of every Torvik team with ``DEF_COMBO_MIN_GAMES`` logged before ``before``
    by SOS-adjusted DRB% and opponent 3PA-rate defense (best to worst).

    Each game's opponent is compared to the D-I pre-game baseline using that opponent's own
    season-to-date offensive rebounding rate and 3PA rate (falling back to the league mean for
    opponents with fewer than 3 logged games), so holding glass-crashing or 3-heavy opponents
    down counts more than doing it against weak schedules."""
    prior = [g for g in logs if g.day < before]
    if not prior:
        return []
    # Opponent offensive baselines strictly before `before` (leave-one-out per matchup)
    off_acc: dict[str, list[float]] = defaultdict(lambda: [0.0] * 5)
    opp_logged: set[tuple[str, str, Date]] = set()
    for g in prior:
        opp_logged.add((g.team, g.opp, g.day))
        a = off_acc[g.team]
        a[0] += 1
        a[1] += g.orb
        a[2] += g.orb + g.opp_drb
        a[3] += g.three[1]
        a[4] += g.two[1] + g.three[1]
    tot_orb = sum(a[1] for a in off_acc.values())
    tot_och = sum(a[2] for a in off_acc.values())
    tot_tpa = sum(a[3] for a in off_acc.values())
    tot_fga = sum(a[4] for a in off_acc.values())
    lg_orb = tot_orb / tot_och if tot_och > 0 else 0.0
    lg_3pa = tot_tpa / tot_fga if tot_fga > 0 else 0.0

    # Accumulate team defensive totals + opportunity-weighted leave-one-out opponent baselines
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0] * 7)
    for g in prior:
        a = acc[g.team]
        chances = g.drb + g.opp_orb
        opp_fga = g.opp_two[1] + g.opp_three[1]
        oa = off_acc.get(g.opp)
        if oa is not None:
            same = (g.opp, g.team, g.day) in opp_logged
            on = oa[0] - (1 if same else 0)
            o_orb = oa[1] - (g.opp_orb if same else 0.0)
            o_och = oa[2] - (chances if same else 0.0)
            o_tpa = oa[3] - (g.opp_three[1] if same else 0.0)
            o_fga = oa[4] - (opp_fga if same else 0.0)
            exp_orb = o_orb / o_och if on >= 3 and o_och > 0 else lg_orb
            exp_3pa = o_tpa / o_fga if on >= 3 and o_fga > 0 else lg_3pa
        else:
            exp_orb, exp_3pa = lg_orb, lg_3pa
        a[0] += 1
        a[1] += g.drb
        a[2] += chances
        a[3] += chances * exp_orb
        a[4] += g.opp_three[1]
        a[5] += opp_fga
        a[6] += opp_fga * exp_3pa

    raw: dict[str, tuple[int, float, float]] = {}
    for t, (n, drb, ch, exp_orb, opp_tpa, opp_fga, exp_3pa) in acc.items():
        if n >= DEF_COMBO_MIN_GAMES and ch > 0 and opp_fga > 0:
            adj_drb = (drb / ch) + ((exp_orb / ch) - lg_orb)
            adj_3pa = (opp_tpa / opp_fga) - ((exp_3pa / opp_fga) - lg_3pa)
            raw[t] = (int(n), adj_drb, adj_3pa)
    if len(raw) < 2:
        return []
    drbs = [v[1] for v in raw.values()]
    tpas = [v[2] for v in raw.values()]
    med_drb, sd_drb = median(drbs), stdev(drbs)
    med_tpa, sd_tpa = median(tpas), stdev(tpas)
    scored: list[tuple[str, int, float, float, float, float, float]] = []
    for t, (n, drb_r, tpa_r) in raw.items():
        drb_z = (drb_r - med_drb) / sd_drb if sd_drb > 0 else 0.0
        tpa_z = (med_tpa - tpa_r) / sd_tpa if sd_tpa > 0 else 0.0
        scored.append((t, n, drb_r, tpa_r, drb_z, tpa_z, drb_z + tpa_z))
    scores = [s[6] for s in scored]
    med_s, sd_s = median(scores), stdev(scores)
    out = [
        DefCombo(t, n, drb_r, tpa_r, drb_z, tpa_z, sc, (sc - med_s) / sd_s if sd_s > 0 else 0.0)
        for t, n, drb_r, tpa_r, drb_z, tpa_z, sc in scored
    ]
    out.sort(key=lambda d: (-d.score, d.team))
    return out


def kill_shot_sd(
    games: Sequence[espn.KillShotGame],
    before: Date,
    d1_teams: Sequence[str] | None = None,
) -> dict[str, float]:
    """Per ESPN team with ``KS_MIN_GAMES`` finished games in ``before``'s CBB season before ``before``:
    pre-game Kill Shots/game expressed as standard deviations from the D-I mean.

    When ``d1_teams`` (Torvik's D-I team list) is given, non-D-I opponents are excluded from the
    baseline (and if a non-D-I satellite campus collides with a D-I name, only the team with more
    games is kept)."""
    season = torvik.season_of(before)
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g in games:
        if g.day < before and torvik.season_of(g.day) == season and g.ks_home is not None and g.ks_away is not None:
            h, a = acc[g.home], acc[g.away]
            h[0] += 1
            h[1] += g.ks_home
            a[0] += 1
            a[1] += g.ks_away
    qual = {t: (n, ks) for t, (n, ks) in acc.items() if n >= KS_MIN_GAMES}
    if d1_teams:
        best: dict[str, tuple[int, str]] = {}
        for t, (n, _) in qual.items():
            tv = teamstats.match_team(t, d1_teams)
            if tv is None:
                continue
            prev = best.get(tv)
            if prev is None or (n, t) > prev:
                best[tv] = (n, t)
        keep = {t for _, t in best.values()}
        qual = {t: v for t, v in qual.items() if t in keep}
    rates = {t: ks / n for t, (n, ks) in qual.items()}
    if len(rates) < 2:
        return {}
    mu, sd = mean(rates.values()), stdev(rates.values())
    return {t: (r - mu) / sd if sd > 0 else 0.0 for t, r in rates.items()}


def last_results(logs: Sequence[LogGame], before: Date) -> dict[str, bool]:
    """Per Torvik team, whether its last logged game dated before ``before`` was a loss."""
    last: dict[str, LogGame] = {}
    for g in logs:
        if g.day < before and (g.team not in last or g.day > last[g.team].day):
            last[g.team] = g
    return {t: g.pts < g.opp_pts for t, g in last.items()}


def adj_tempo(results: Iterable[Mapping[str, str]]) -> dict[str, float]:
    """Torvik adjusted tempo (``adjt``, team_results) per team; unreadable rows left out."""
    pace: dict[str, float] = {}
    for r in results:
        try:
            pace[r.get("team", "")] = float(r.get("adjt", ""))
        except ValueError:
            continue
    return pace


def tempo_thirds(results: Iterable[Mapping[str, str]]) -> dict[str, str]:
    """Torvik adjusted tempo (``adjt``, team_results) cut into thirds: "slow" / "mid" / "fast"."""
    pace = adj_tempo(results)
    ranked = sorted(pace, key=lambda t: pace[t])
    n = len(ranked)
    return {
        t: "slow" if i < n * SLOW_SHARE else "fast" if i >= n * (1 - SLOW_SHARE) else "mid"
        for i, t in enumerate(ranked)
    }


def torvik_ranks(results: Iterable[Mapping[str, str]]) -> dict[str, int]:
    """Torvik's own rank per team from an archived ``team_results`` table (pre-season until games land)."""
    out: dict[str, int] = {}
    for r in results:
        try:
            out[r.get("team", "")] = int(r.get("rank", ""))
        except ValueError:
            continue
    return out


def conf_bottom_thirds(ranks: Mapping[str, int], confs: Mapping[str, str]) -> dict[str, bool]:
    """Whether each ranked team sits in the bottom third of its conference by Torvik rank."""
    by_conf: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for tm, rk in ranks.items():
        cf = confs.get(tm)
        if cf:
            by_conf[cf].append((rk, tm))
    out: dict[str, bool] = {}
    for members in by_conf.values():
        if len(members) < 3:
            continue
        members.sort()
        n_cf = len(members)
        for pos, (_, tm) in enumerate(members, 1):
            out[tm] = pos * 3 > 2 * n_cf
    return out


def rest_days(team: str, day: Date, boards: Mapping[Date, Sequence[espn.Game]]) -> int | None:
    """Days since ``team``'s (ESPN name) previous game; None when no board in the lookback has one."""
    for back in range(1, REST_LOOKBACK + 1):
        games = boards.get(day - timedelta(days=back))
        if games and any(team in (g.home, g.away) for g in games):
            return back
    return None


def openers(shards: Iterable[quotes.Quote]) -> dict[str, dict[tuple[str, str], float]]:
    """Each event's first captured consensus line per (market, side), from the earliest pass quoting it."""
    by_pass: dict[str, list[quotes.Quote]] = defaultdict(list)
    for q in shards:
        if q.market in ("game_ats", "game_total"):
            by_pass[q.pass_id].append(q)
    out: dict[str, dict[tuple[str, str], float]] = {}
    for qs in sorted(by_pass.values(), key=lambda v: min(q.captured_at for q in v)):
        for eid in sorted({q.event_id for q in qs} - set(out)):
            out[eid] = main_lines([q for q in qs if q.event_id == eid])
    return out


def main_lines(qs: Sequence[quotes.Quote]) -> dict[tuple[str, str], float]:
    """Median posted line per (market, side) across books."""
    lines: dict[tuple[str, str], list[float]] = defaultdict(list)
    for q in qs:
        if q.line is not None:
            lines[(q.market, q.side)].append(q.line)
    return {k: sorted(v)[len(v) // 2] for k, v in lines.items()}


def tip_day(tip_utc: str) -> Date | None:
    """The US calendar day a game tips on, so pre-tip stats can stop the day before it."""
    day = capture.slate_date_of(tip_utc)
    return Date.fromisoformat(day) if day else None


def context(
    teams: Mapping[str, tuple[str, str]],
    day: Date,
    boards: Mapping[Date, Sequence[espn.Game]],
    logs: Sequence[LogGame],
    confs: Mapping[str, str],
    opener: Mapping[str, Mapping[tuple[str, str], float]] | None = None,
    tempo: Mapping[str, str] | None = None,
    ranks: Mapping[str, int] | None = None,
    public: Mapping[str, Mapping[tuple[str, str], Public]] | None = None,
    adjt: Mapping[str, float] | None = None,
    killshots: Sequence[espn.KillShotGame] = (),
    injuries: Sequence[Injury] = (),
    players: Sequence[PlayerImpact] = (),
) -> dict[str, GameCtx]:
    """Pre-tip context per event from the day's ESPN board (AP rank, venue, conference flag),
    earlier boards (rest), Torvik logs before ``day`` (last game a loss), conference membership,
    ``tempo`` (each Torvik team's adjusted-tempo third as of ``day``) and ``ranks`` (Torvik's rank
    archived on or before ``day``), ``adjt`` (each Torvik team's adjusted tempo, same table) and ``public`` (each event's VSiN ticket/handle shares from the
    last capture before its tip). A season-to-date rank from one or two logged games is not a
    rank, so nothing here is computed from the logs' margins."""
    last = last_results(logs, day)
    shoot = shooting(logs, day)
    luck = three_luck(logs, day)
    heat = three_heat(logs, day)
    combo_rows = def_combo(logs, day)
    rates = three_way_rates(logs, day)
    ft_of = ft_rates(logs, day)
    combo = {d.team: d.score for d in combo_rows}
    combo_watch = {d.team: d.watched for d in combo_rows}
    drb_sd_of = {d.team: d.drb_sd for d in combo_rows}
    ks_sd_of = kill_shot_sd(killshots, day, sorted(confs) if confs else None) if killshots else {}
    ks_names = sorted(ks_sd_of)
    thirds = tempo or {}
    tv_rank = ranks or {}
    conf_bot3 = conf_bottom_thirds(tv_rank, confs)
    pace_of = adjt or {}
    mean_pace = sum(pace_of.values()) / len(pace_of) if pace_of else None
    tv = sorted(set(last) | set(confs) | set(thirds) | set(tv_rank) | set(pace_of))
    by_team, unique_pl, pl_teams = player_impact.index_players(players) if players else ({}, {}, ())
    listed_inj = (
        [(teamstats.match_team(i.team, pl_teams or tv), i) for i in injuries]
        if (injuries and players)
        else []
    )
    games = boards.get(day, ())
    out: dict[str, GameCtx] = {}

    def team(name: str, espn_name: str | None, ap: int | None) -> Team:
        t = teamstats.match_team(name, tv)
        pace = thirds.get(t) if t else None
        conf = confs.get(t) if t else None
        rest = rest_days(espn_name, day, boards) if espn_name else None
        two, three = shoot.get(t, (None, None)) if t else (None, None)
        hot3, vol3 = heat.get(t, (None, None)) if t else (None, None)
        ftr, drb_pct, off_3pa, def_3pa = rates.get(t, (None, None, None, None)) if t else (None, None, None, None)
        ks_sd = ks_sd_of.get(espn_name) if espn_name else None
        if ks_sd is None and ks_names:
            kt = teamstats.match_team(name, ks_names)
            ks_sd = ks_sd_of.get(kt) if kt else None
        prof = (
            player_impact.team_injury_profile(t, listed_inj, players, by_team, unique_pl, pl_teams)
            if (t and listed_inj)
            else None
        )
        return Team(adjt=pace_of.get(t) if t else None, ap=ap, net_rank=tv_rank.get(t) if t else None,
                    conf_bottom_third=conf_bot3.get(t) if t else None, slow=(pace == "slow") if pace else None,
                    off_loss=last.get(t) if t else None, power=(conf in POWER) if conf else None, rest=rest, pace=pace,
                    two=two, three=three, luck3=luck.get(t) if t else None, hot3=hot3, vol3=vol3,
                    def_combo=combo.get(t) if t else None, def_combo_watch=combo_watch.get(t) if t else None,
                    drb_sd=drb_sd_of.get(t) if t else None, ftr=ftr, ft_pct=ft_of.get(t) if t else None,
                    drb_pct=drb_pct, off_3pa=off_3pa, def_3pa=def_3pa,
                    ks_for_sd=ks_sd,
                    star_out_pts=prof.star_out_pts if prof else None,
                    unknown_bpr_mass=prof.unknown_bpr_mass if prof else None,
                    def_anchor_out=prof.def_anchor_out if prof else None,
                    top_heavy_star_risk=prof.top_heavy_star_risk if prof else None)

    for eid, (home, away) in teams.items():
        hit = history.match_oriented(home, away, games)
        g, swapped = hit if hit else (None, False)
        h_name, a_name = (g.away, g.home) if g and swapped else (g.home, g.away) if g else (None, None)
        h_rank, a_rank = (g.away_rank, g.home_rank) if g and swapped else (g.home_rank, g.away_rank) if g else (None, None)
        h_team, a_team = team(home, h_name, h_rank), team(away, a_name, a_rank)
        out[eid] = GameCtx(
            home=h_team,
            away=a_team,
            neutral=bool(g and g.neutral),
            conference=bool(g and g.conference_game),
            opener=dict((opener or {}).get(eid, {})),
            public=dict((public or {}).get(eid, {})),
            poss=h_team.adjt * a_team.adjt / mean_pace if mean_pace and h_team.adjt and a_team.adjt else None,
        )
    return out


__all__ = [
    "BANDS", "DEF_COMBO_FLOOR", "DEF_COMBO_MIN_GAMES", "DEF_COMBO_Z", "KS_MIN_GAMES", "POOR_DRB_FAV_SD", "POOR_KS_FAV_SD",
    "DefCombo", "GameCtx", "adj_tempo", "LogGame", "Team", "conf_bottom_thirds", "context", "def_combo", "kill_shot_sd",
    "main_lines", "main_rows", "market_expected", "one_slate_per_game",
    "ats_favourites", "ft_rates", "last_results", "openers", "parse_logs", "read_bands", "render", "rest_days", "shooting", "tempo_thirds", "three_heat", "three_way_rates", "tip_day",
    "torvik_ranks",
]
