"""Point-in-time DARKO DPM archive and injury-adjusted lineup delta engine.

Fetches the public daily DARKO player projection feed (``darko.app/__data.json``)
with optional ``?asof=YYYY-MM-DD`` point-in-time queries and archives an immutable
gzipped CSV snapshot per slate day under ``<data_dir>/darko/<YYYY-MM-DD>.csv.gz``.

Research-only / display & layoff utility:
* Quantifies expected spread and total swings from official NBA + ESPN injury
  status transitions using DARKO ``dpm``, ``o_dpm``, ``d_dpm``, ``x_minutes``
  and ``x_pace``.
* Detects stale execution books (DraftKings / BetMGM lagging consensus in the
  direction of an injury swing).
* Evaluates daily ``+CLV`` game and prop-Under candidates for ``confirm`` vs
  ``layoff`` flags (e.g. missing star on the picked ATS side, or a high-usage
  teammate Out creating a usage/minutes vacuum against a player prop Under).
"""

from __future__ import annotations

import csv
import gzip
import logging
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import requests

from mlb_engine.data import http
from nba_engine.data import espn_injuries, injuries, teamnames
from nba_engine.data.boxes import norm_name
from nba_engine.data.capture import QuoteRow

log = logging.getLogger(__name__)

URL = "https://darko.app/__data.json"
EXEC_BOOKS: tuple[str, ...] = ("draftkings", "betmgm")

# Availability base rates (master_plan.md §5b)
P_PLAY: dict[str, float] = {
    "": 1.00,
    "available": 1.00,
    "active": 1.00,
    "probable": 0.92,
    "questionable": 0.74,
    "day-to-day": 0.74,
    "doubtful": 0.14,
    "out": 0.003,
}

# Standard NBA bench replacement baseline (per 100 possessions)
DPM_REP = -1.5
ODPM_REP = -0.75
DDPM_REP = -0.75

# Empirical thresholds from Step 1 archived 2026-27 injury-alert validation
STALE_BOOK_LAG_PTS = 0.75
GAME_SWING_LAYOFF_PTS = 1.5
GAME_SWING_CONFIRM_PTS = 1.5
UNCERTAIN_STAR_LAYOFF_PTS = 2.5
UNCERTAIN_TOTAL_LAYOFF_PTS = 3.0

# DARKO "Do Not Bet" market-adjustment filter thresholds
FAKE_VALUE_MIN_MOVE_PTS = 1.5
FAKE_VALUE_MIN_DARKO_PTS = 1.5
FAKE_VALUE_RATIO = 0.60
FAKE_VALUE_UNMOVED_DARKO_PTS = 2.5
OVERREACTION_MIN_MOVE_PTS = 1.5
OVERREACTION_EXCESS_PTS = 1.5
OVERREACTION_RATIO = 2.0
GTD_STARTER_MIN_PTS = 0.75

FLAG_FAKE_VALUE = "FAKE_VALUE"
FLAG_OVERREACTION = "OVERREACTION"
FLAG_UNCERTAINTY = "UNCERTAINTY"


@dataclass(frozen=True)
class DarkoPlayer:
    asof_date: str
    nba_id: int
    player: str
    norm_name: str
    team: str
    position: str
    dpm: float
    o_dpm: float
    d_dpm: float
    x_minutes: float
    x_pace: float
    x_pts_100: float
    x_ast_100: float
    season_games: int

    @property
    def x_pa(self) -> float:
        """Projected Points + Assists per game from DARKO per-100 rates, minutes and pace."""
        return (self.x_pts_100 + self.x_ast_100) * (self.x_minutes / 48.0) * (self.x_pace / 100.0)


FIELDS = tuple(f.name for f in fields(DarkoPlayer))


@dataclass(frozen=True)
class ActiveInjury:
    team: str
    player: str
    norm_name: str
    status: str
    source: str  # "official" | "espn"
    reason: str = ""


@dataclass(frozen=True)
class GameInjuryDelta:
    away: str
    home: str
    away_out_pts: float
    home_out_pts: float
    net_home_swing: float  # away_out_pts - home_out_pts (>0 favors home ATS/ML)
    net_total_swing: float  # >0 leans Over, <0 leans Under
    away_uncertain_pts: float
    home_uncertain_pts: float
    away_key_out: tuple[str, ...]
    home_key_out: tuple[str, ...]


@dataclass(frozen=True)
class DarkoGameGauge:
    """Market-adjustment 'Do Not Bet' filter read for one NBA game.

    Compares the day's consensus spread move (``now - open``, home convention)
    against DARKO injury impact and sums multi-starter GTD uncertainty to flag:
    * ``FAKE_VALUE``   -- line moved for a real DARKO reason (do not fade the move on stale ratings)
    * ``OVERREACTION`` -- line moved far beyond DARKO injury impact (do not chase steam / potential fade)
    * ``UNCERTAINTY``  -- multiple starters or star(s) GTD/Q/D create coin-flip lineup variance
    """

    away: str
    home: str
    spread_move: float | None  # home spread now - open (>0 = line moved against home)
    darko_expected_move: float  # home_out_pts - away_out_pts (>0 = home got weaker)
    gtd_uncertainty_pts: float
    gtd_players: tuple[str, ...]
    flags: tuple[str, ...]  # subset of (FAKE_VALUE, OVERREACTION, UNCERTAINTY)
    reasons: tuple[str, ...]
    delta: GameInjuryDelta

    @property
    def flagged(self) -> bool:
        return bool(self.flags)

    def badge_text(self) -> str:
        if not self.flags:
            return "CLEAN"
        return " · ".join(f.replace("_", " ") for f in self.flags)

    def summary_line(self) -> str:
        if self.reasons:
            return "; ".join(self.reasons)
        bits: list[str] = []
        if abs(self.darko_expected_move) >= 0.5:
            weaker = self.home if self.darko_expected_move > 0 else self.away
            bits.append(f"net injury swing {abs(self.darko_expected_move):.1f} pts vs {weaker}")
        if self.gtd_uncertainty_pts >= 0.75:
            bits.append(f"GTD uncertainty {self.gtd_uncertainty_pts:.1f} pts")
        return f"CLEAN ({', '.join(bits)})" if bits else "CLEAN"


@dataclass(frozen=True)
class AlertImpact:
    detected_at: str
    game_date: str
    event_id: str
    matchup: str
    team: str
    player: str
    before: str
    after: str
    dpm: float
    x_minutes: float
    delta_p: float
    expected_spread: float  # home spread convention (<0 = home stronger)
    expected_total: float
    actual_spread_move: float | None
    unpriced_gap: float | None
    stale_book: str
    lag_pts: float | None


IMPACT_FIELDS = tuple(f.name for f in fields(AlertImpact))


def darko_dir(data_dir: Path) -> Path:
    return data_dir / "darko"


def snapshot_path(data_dir: Path, day: Date) -> Path:
    return darko_dir(data_dir) / f"{day.isoformat()}.csv.gz"


def normalize_injury_name(raw: str) -> str:
    """Convert ``'Last, First'`` (official NBA PDF) or ``'First Last'`` to canonical ``norm_name``."""
    s = (raw or "").strip()
    if "," in s:
        last, _, first = s.partition(",")
        s = f"{first.strip()} {last.strip()}"
    return norm_name(s)


def play_prob(status: str) -> float:
    return P_PLAY.get((status or "").strip().lower(), 1.0)


def parse_darko_payload(payload: object, fallback_date: str = "") -> tuple[str, list[DarkoPlayer]]:
    """Parse SvelteKit ``darko.app/__data.json`` columnar payload into ``DarkoPlayer`` rows."""
    if not isinstance(payload, dict):
        return fallback_date, []
    nodes = payload.get("nodes")
    if not isinstance(nodes, list) or len(nodes) < 2 or not isinstance(nodes[1], dict):
        return fallback_date, []
    data = nodes[1].get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return fallback_date, []
    root = data[0]
    asof = fallback_date
    rt_idx = root.get("ratingsThrough")
    if isinstance(rt_idx, int) and 0 <= rt_idx < len(data) and isinstance(data[rt_idx], str):
        asof = data[rt_idx]
    else:
        ao_idx = root.get("asOf")
        if isinstance(ao_idx, int) and 0 <= ao_idx < len(data) and isinstance(data[ao_idx], dict):
            d_idx = data[ao_idx].get("dataDate") or data[ao_idx].get("date")
            if isinstance(d_idx, int) and 0 <= d_idx < len(data) and isinstance(data[d_idx], str):
                asof = data[d_idx]

    p_idx = root.get("players")
    if not isinstance(p_idx, int) or not (0 <= p_idx < len(data)):
        return asof, []
    p_obj = data[p_idx]
    if not isinstance(p_obj, dict):
        return asof, []
    keys_idx = p_obj.get("keys")
    vals_idx = p_obj.get("values")
    if not (isinstance(keys_idx, int) and isinstance(vals_idx, int)):
        return asof, []
    keys = [str(data[i]) for i in data[keys_idx]]
    cols = [[data[j] for j in data[c_idx]] for c_idx in data[vals_idx]]
    if not cols:
        return asof, []
    n = len(cols[0])
    out: list[DarkoPlayer] = []
    for i in range(n):
        row = {keys[c]: cols[c][i] for c in range(min(len(keys), len(cols)))}
        name = str(row.get("player_name") or "").strip()
        if not name or row.get("dpm") is None:
            continue
        team_raw = str(row.get("team_name") or "").strip()
        tm = teamnames.code_for(team_raw) or team_raw
        out.append(
            DarkoPlayer(
                asof_date=asof,
                nba_id=int(row.get("nba_id") or 0),
                player=name,
                norm_name=norm_name(name),
                team=tm,
                position=str(row.get("position") or ""),
                dpm=round(float(row["dpm"]), 4),
                o_dpm=round(float(row.get("o_dpm") or 0.0), 4),
                d_dpm=round(float(row.get("d_dpm") or 0.0), 4),
                x_minutes=round(float(row.get("x_minutes") or 0.0), 3),
                x_pace=round(float(row.get("x_pace") or 100.0), 3),
                x_pts_100=round(float(row.get("x_pts_100") or 0.0), 3),
                x_ast_100=round(float(row.get("x_ast_100") or 0.0), 3),
                season_games=int(row.get("season_games") or 0),
            )
        )
    return asof, out


def fetch_darko(asof: Date | None = None, timeout: int = 20) -> tuple[str, list[DarkoPlayer]] | None:
    """Fetch live or point-in-time DARKO player ratings from ``darko.app``."""
    session = http.session(user_agent="nba-engine/0.1", timeout=timeout)
    params = {"asof": asof.isoformat()} if asof is not None else None
    try:
        resp = session.get(URL, params=params)
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        log.warning("DARKO fetch failed: %s", exc)
        return None
    fallback = asof.isoformat() if asof is not None else ""
    asof_str, players = parse_darko_payload(payload, fallback_date=fallback)
    return (asof_str, players) if players else None


def write_snapshot(data_dir: Path, day: Date, players: Sequence[DarkoPlayer]) -> Path | None:
    """Write immutable gzipped CSV snapshot if not already present."""
    if not players:
        return None
    path = snapshot_path(data_dir, day)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            for p in players:
                writer.writerow(asdict(p))
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_snapshot(path: Path) -> list[DarkoPlayer]:
    if not path.exists():
        return []
    out: list[DarkoPlayer] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                out.append(
                    DarkoPlayer(
                        asof_date=r.get("asof_date", ""),
                        nba_id=int(r.get("nba_id") or 0),
                        player=r.get("player", ""),
                        norm_name=r.get("norm_name") or norm_name(r.get("player", "")),
                        team=r.get("team", ""),
                        position=r.get("position", ""),
                        dpm=float(r["dpm"]),
                        o_dpm=float(r.get("o_dpm") or 0.0),
                        d_dpm=float(r.get("d_dpm") or 0.0),
                        x_minutes=float(r.get("x_minutes") or 0.0),
                        x_pace=float(r.get("x_pace") or 100.0),
                        x_pts_100=float(r.get("x_pts_100") or 0.0),
                        x_ast_100=float(r.get("x_ast_100") or 0.0),
                        season_games=int(r.get("season_games") or 0),
                    )
                )
            except (KeyError, ValueError):
                continue
    return out


def latest_snapshot_before(
    data_dir: Path, day: Date, *, max_lookback: int = 7, inclusive: bool = True
) -> list[DarkoPlayer]:
    """Read the newest cached DARKO snapshot on or before ``day`` within ``max_lookback`` days."""
    start = 0 if inclusive else 1
    for back in range(start, max_lookback + 1):
        p = snapshot_path(data_dir, day - timedelta(days=back))
        if p.exists():
            return read_snapshot(p)
    return []


def ensure_snapshot(data_dir: Path, day: Date, *, fetch: bool = True) -> list[DarkoPlayer]:
    """Return ``day``'s DARKO snapshot (fetching & archiving once if missing), with cached fallback."""
    path = snapshot_path(data_dir, day)
    if path.exists():
        return read_snapshot(path)
    if fetch:
        fetched = fetch_darko(asof=day)
        if fetched is not None:
            asof_str, players = fetched
            if asof_str and asof_str > day.isoformat():
                log.warning(
                    "darko snapshot for %s returned future ratingsThrough=%s; refusing to archive",
                    day.isoformat(),
                    asof_str,
                )
            else:
                write_snapshot(data_dir, day, players)
                return players
    return latest_snapshot_before(data_dir, day, max_lookback=7, inclusive=False)


def index_players(
    players: Sequence[DarkoPlayer],
) -> tuple[dict[tuple[str, str], DarkoPlayer], dict[str, DarkoPlayer]]:
    """Build ``(team, norm_name)`` and unique ``norm_name`` lookup tables."""
    by_team: dict[tuple[str, str], DarkoPlayer] = {}
    counts: dict[str, int] = {}
    single: dict[str, DarkoPlayer] = {}
    for p in players:
        by_team[(p.team, p.norm_name)] = p
        counts[p.norm_name] = counts.get(p.norm_name, 0) + 1
        single[p.norm_name] = p
    unique = {k: v for k, v in single.items() if counts.get(k) == 1}
    return by_team, unique


def lookup_player(
    name: str,
    team: str,
    by_team: Mapping[tuple[str, str], DarkoPlayer],
    unique: Mapping[str, DarkoPlayer],
) -> DarkoPlayer | None:
    key = normalize_injury_name(name)
    if not key:
        return None
    hit = by_team.get((team, key))
    if hit is not None:
        return hit
    return unique.get(key)


def _prior_out_keys(data_dir: Path, day: Date) -> tuple[set[tuple[str, str]], bool]:
    """Return ``((team, norm_name) already Out before ``day``, has_prior_archive)``.

    Merges ``day - 1`` ESPN and official NBA reports with the same
    official-over-ESPN precedence as :func:`load_active_injuries` so an
    official ``Questionable`` on ``day - 1`` is not overridden by a stale ESPN
    ``Out``.
    """
    prev_day = day - timedelta(days=1)
    prev_status: dict[tuple[str, str], str] = {}
    has_archive = False

    prev_feed = espn_injuries.latest_feed_path(data_dir, prev_day, lookback=1)
    if prev_feed is not None:
        has_archive = True
        for fr in espn_injuries.read_feed(prev_feed):
            key = normalize_injury_name(fr.player)
            if fr.team and key:
                prev_status[(fr.team, key)] = fr.status

    prev_official = injuries.read_latest(data_dir, prev_day)
    if prev_official:
        has_archive = True
        for ir in prev_official:
            tm = teamnames.code_for(ir.team) or ir.team
            key = normalize_injury_name(ir.player)
            if tm and key:
                prev_status[(tm, key)] = ir.status

    prior_out = {k for k, st in prev_status.items() if st.strip().lower() == "out"}
    return prior_out, has_archive


def _updated_before_day(updated: str, day: Date) -> bool:
    if len(updated) < 10:
        return False
    try:
        return Date.fromisoformat(updated[:10]) < day
    except ValueError:
        return False


def load_active_injuries(
    data_dir: Path,
    day: Date,
    *,
    fresh_only: bool = True,
) -> list[ActiveInjury]:
    """Merge the latest official NBA injury report and ESPN injury feed for ``day``.

    Official NBA status takes precedence over ESPN when both list the same player.
    When ``fresh_only`` is true (default), players already listed ``Out`` before
    ``day`` are excluded so DARKO filters react to same-day scratches rather than
    stale multi-day/season injuries already baked into opening prices.
    Unresolved statuses (Questionable/Day-To-Day/Doubtful) are always retained.
    """
    merged: dict[tuple[str, str], ActiveInjury] = {}
    espn_updated: dict[tuple[str, str], str] = {}
    feed_path = espn_injuries.latest_feed_path(data_dir, day, lookback=1)
    if feed_path is not None:
        for fr in espn_injuries.read_feed(feed_path):
            key = normalize_injury_name(fr.player)
            if not fr.team or not key:
                continue
            merged[(fr.team, key)] = ActiveInjury(
                team=fr.team,
                player=fr.player,
                norm_name=key,
                status=fr.status,
                source="espn",
                reason=fr.comment,
            )
            espn_updated[(fr.team, key)] = fr.updated
    for ir in injuries.read_latest(data_dir, day):
        tm = teamnames.code_for(ir.team) or ir.team
        key = normalize_injury_name(ir.player)
        if not tm or not key:
            continue
        merged[(tm, key)] = ActiveInjury(
            team=tm,
            player=ir.player,
            norm_name=key,
            status=ir.status,
            source="official",
            reason=ir.reason,
        )

    if fresh_only:
        prior_out, has_archive = _prior_out_keys(data_dir, day)
        filtered: list[ActiveInjury] = []
        for k, inj in merged.items():
            if inj.status.strip().lower() == "out":
                if has_archive:
                    if k in prior_out:
                        continue
                elif inj.source == "espn" and _updated_before_day(espn_updated.get(k, ""), day):
                    continue
            filtered.append(inj)
        return sorted(filtered, key=lambda x: (x.team, x.player))

    return sorted(merged.values(), key=lambda x: (x.team, x.player))


def player_spread_impact(player: DarkoPlayer, miss_prob: float) -> float:
    """Expected team point loss (positive = team gets weaker) if player misses with ``miss_prob``."""
    if miss_prob <= 0 or player.x_minutes <= 0:
        return 0.0
    above_rep = max(0.0, player.dpm - DPM_REP)
    return miss_prob * (player.x_minutes / 48.0) * (player.x_pace / 100.0) * above_rep


def player_total_impact(player: DarkoPlayer, miss_prob: float) -> float:
    """Expected game total shift if player misses: losing high O-DPM lowers total, high D-DPM raises it."""
    if miss_prob <= 0 or player.x_minutes <= 0:
        return 0.0
    off_loss = max(0.0, player.o_dpm - ODPM_REP)
    def_loss = max(0.0, player.d_dpm - DDPM_REP)
    return miss_prob * (player.x_minutes / 48.0) * (def_loss - off_loss)


def game_injury_delta(
    away: str,
    home: str,
    players: Sequence[DarkoPlayer],
    active: Sequence[ActiveInjury],
) -> GameInjuryDelta:
    """Aggregate DARKO injury-adjusted spread & total swings for ``away @ home``."""
    by_team, unique = index_players(players)

    def _side(team: str) -> tuple[float, float, float, tuple[str, ...]]:
        out_pts = 0.0
        tot_shift = 0.0
        uncertain_pts = 0.0
        notes: list[tuple[float, str]] = []
        for inj in active:
            if inj.team != team:
                continue
            mp = 1.0 - play_prob(inj.status)
            if mp <= 0.05:
                continue
            pl = lookup_player(inj.player, team, by_team, unique)
            if pl is None:
                log.debug("DARKO unmatched injury player: %s %s", team, inj.player)
                continue
            spr = player_spread_impact(pl, mp)
            tot = player_total_impact(pl, mp)
            out_pts += spr
            tot_shift += tot
            st_low = inj.status.strip().lower()
            if st_low in ("questionable", "day-to-day", "doubtful"):
                full_spr = player_spread_impact(pl, 1.0)
                if full_spr >= 1.5:
                    uncertain_pts += full_spr
            if spr >= 0.75:
                notes.append((spr, f"{pl.player} ({inj.status}, -{spr:.1f} pts)"))
        notes.sort(key=lambda x: -x[0])
        return (
            round(out_pts, 2),
            round(tot_shift, 2),
            round(uncertain_pts, 2),
            tuple(lbl for _, lbl in notes[:3]),
        )

    a_out, a_tot, a_unc, a_notes = _side(away)
    h_out, h_tot, h_unc, h_notes = _side(home)
    return GameInjuryDelta(
        away=away,
        home=home,
        away_out_pts=a_out,
        home_out_pts=h_out,
        net_home_swing=round(a_out - h_out, 2),
        net_total_swing=round(a_tot + h_tot, 2),
        away_uncertain_pts=a_unc,
        home_uncertain_pts=h_unc,
        away_key_out=a_notes,
        home_key_out=h_notes,
    )


def assess_game_filter(
    away: str,
    home: str,
    players: Sequence[DarkoPlayer],
    active: Sequence[ActiveInjury],
    *,
    spread_move: float | None = None,
    delta: GameInjuryDelta | None = None,
) -> DarkoGameGauge:
    """Classify one game under the DARKO 'Do Not Bet' market-adjustment filter.

    ``spread_move`` is the home spread move ``now - open`` (positive means the
    market moved *against* ``home``, e.g. ``-5.0 -> -1.5`` is ``+3.5``).
    """
    d = delta if delta is not None else game_injury_delta(away, home, players, active)
    by_team, unique = index_players(players)

    # Sum GTD/Questionable/Day-To-Day/Doubtful impact across rotation players on
    # both teams so multiple GTD starters add up even when each is below 1.5 pts.
    gtd_by_team: dict[str, float] = {away: 0.0, home: 0.0}
    gtd_items: list[tuple[float, str]] = []
    listed_teams: set[str] = set()
    for inj in active:
        if inj.team not in (away, home):
            continue
        st_low = inj.status.strip().lower()
        if play_prob(st_low) < 0.99:
            listed_teams.add(inj.team)
        if st_low not in ("questionable", "day-to-day", "doubtful"):
            continue
        pl = lookup_player(inj.player, inj.team, by_team, unique)
        if pl is None:
            continue
        full_spr = player_spread_impact(pl, 1.0)
        if full_spr >= GTD_STARTER_MIN_PTS:
            gtd_by_team[inj.team] += full_spr
            short_st = "D" if st_low == "doubtful" else "Q"
            gtd_items.append((full_spr, f"{pl.player} ({inj.team} {short_st}, {full_spr:.1f})"))
    gtd_items.sort(key=lambda x: -x[0])
    gtd_total = round(gtd_by_team[away] + gtd_by_team[home], 2)
    gtd_players = tuple(lbl for _, lbl in gtd_items[:4])

    # Home-spread convention: >0 means home lost more DARKO points than away.
    exp_move = round(d.home_out_pts - d.away_out_pts, 2)
    flags: list[str] = []
    reasons: list[str] = []

    if spread_move is not None and abs(spread_move) >= FAKE_VALUE_MIN_MOVE_PTS:
        moved_against = home if spread_move > 0 else away
        same_dir = spread_move * exp_move > 0
        aligned = exp_move if same_dir else 0.0
        who_list = d.home_key_out if moved_against == home else d.away_key_out
        who = ", ".join(who_list[:2]) or f"{moved_against} injuries"

        if (
            same_dir
            and abs(exp_move) >= FAKE_VALUE_MIN_DARKO_PTS
            and abs(exp_move) >= FAKE_VALUE_RATIO * abs(spread_move)
        ):
            flags.append(FLAG_FAKE_VALUE)
            reasons.append(
                f"FAKE VALUE ({moved_against}): spread moved {spread_move:+.1f} vs {moved_against}; "
                f"DARKO justifies {exp_move:+.1f} ({who}) — line moved for a reason"
            )
        else:
            excess = abs(spread_move) - abs(aligned)
            if (
                moved_against in listed_teams
                and abs(spread_move) >= OVERREACTION_MIN_MOVE_PTS
                and excess >= OVERREACTION_EXCESS_PTS
                and abs(spread_move) >= OVERREACTION_RATIO * max(0.5, abs(aligned))
            ):
                flags.append(FLAG_OVERREACTION)
                reasons.append(
                    f"OVERREACTION ({moved_against}): spread moved {spread_move:+.1f} vs {moved_against}, "
                    f"but DARKO injury impact is only {aligned:+.1f} — don't chase steam (potential fade)"
                )
    elif abs(exp_move) >= FAKE_VALUE_UNMOVED_DARKO_PTS:
        depleted = home if exp_move > 0 else away
        who_list = d.home_key_out if depleted == home else d.away_key_out
        who = ", ".join(who_list[:2]) or f"{depleted} injuries"
        flags.append(FLAG_FAKE_VALUE)
        reasons.append(
            f"FAKE VALUE ({depleted}): {abs(exp_move):.1f} pts net DARKO out ({who}) "
            f"— season ratings overrate {depleted}"
        )

    if (
        gtd_total >= UNCERTAIN_TOTAL_LAYOFF_PTS
        or max(gtd_by_team[away], gtd_by_team[home]) >= UNCERTAIN_STAR_LAYOFF_PTS
    ):
        flags.append(FLAG_UNCERTAINTY)
        who = ", ".join(gtd_players) or "GTD starters"
        reasons.append(
            f"UNCERTAINTY: {gtd_total:.1f} pts of GTD/Q/D DARKO impact ({who}) — pass until lineups clear"
        )

    return DarkoGameGauge(
        away=away,
        home=home,
        spread_move=round(spread_move, 2) if spread_move is not None else None,
        darko_expected_move=exp_move,
        gtd_uncertainty_pts=gtd_total,
        gtd_players=gtd_players,
        flags=tuple(flags),
        reasons=tuple(reasons),
        delta=d,
    )


def evaluate_game_pick(
    market: str,
    side: str,
    away: str,
    home: str,
    delta: GameInjuryDelta,
    *,
    gauge: DarkoGameGauge | None = None,
) -> tuple[str, str]:
    """Return ``(verdict, note)`` (``confirm`` | ``layoff`` | ``neutral``) for a game ATS/Total pick."""
    if market == "game_ats":
        bet_home = side == home
        side_swing = delta.net_home_swing if bet_home else -delta.net_home_swing
        own_unc = delta.home_uncertain_pts if bet_home else delta.away_uncertain_pts
        own_out = delta.home_key_out if bet_home else delta.away_key_out
        opp_out = delta.away_key_out if bet_home else delta.home_key_out
        if gauge is not None:
            if FLAG_OVERREACTION in gauge.flags and gauge.spread_move is not None:
                # Overreaction against home (spread_move > 0) means away is the chased steam side.
                chased_side = away if gauge.spread_move > 0 else home
                if side == chased_side:
                    why = next((r for r in gauge.reasons if r.startswith("OVERREACTION")), "")
                    return ("layoff", f"DARKO LAY OFF: {why}")
            if FLAG_FAKE_VALUE in gauge.flags:
                depleted = (
                    (home if gauge.spread_move > 0 else away)
                    if (gauge.spread_move is not None and abs(gauge.spread_move) >= FAKE_VALUE_MIN_MOVE_PTS)
                    else (home if gauge.darko_expected_move > 0 else away)
                )
                if side == depleted:
                    why = next((r for r in gauge.reasons if r.startswith("FAKE VALUE")), "")
                    return ("layoff", f"DARKO LAY OFF: {why}")
            if FLAG_UNCERTAINTY in gauge.flags:
                why = next((r for r in gauge.reasons if r.startswith("UNCERTAINTY")), "")
                return ("layoff", f"DARKO LAY OFF: {why}")
        if side_swing <= -GAME_SWING_LAYOFF_PTS:
            who = ", ".join(own_out) or f"{side} injuries"
            return (
                "layoff",
                f"DARKO LAY OFF: lineup swing {side_swing:+.1f} pts against {side} ({who}).",
            )
        if own_unc >= UNCERTAIN_STAR_LAYOFF_PTS:
            who = ", ".join(own_out) or f"{side} Q/D stars"
            return (
                "layoff",
                f"DARKO LAY OFF: {own_unc:.1f} pts of Questionable/Doubtful star uncertainty on {side} ({who}).",
            )
        if side_swing >= GAME_SWING_CONFIRM_PTS:
            who = ", ".join(opp_out) or "opponent injuries"
            return (
                "confirm",
                f"DARKO CONFIRM: lineup swing {side_swing:+.1f} pts favors {side} ({who}).",
            )
        return ("neutral", "")

    if market == "game_total":
        side_swing = delta.net_total_swing if side == "over" else -delta.net_total_swing
        tot_unc = delta.away_uncertain_pts + delta.home_uncertain_pts
        if gauge is not None and FLAG_UNCERTAINTY in gauge.flags:
            why = next((r for r in gauge.reasons if r.startswith("UNCERTAINTY")), "")
            return ("layoff", f"DARKO LAY OFF: {why}")
        if side_swing <= -GAME_SWING_LAYOFF_PTS:
            return (
                "layoff",
                f"DARKO LAY OFF: O/D-DPM injury shift {delta.net_total_swing:+.1f} pts opposes {side.title()}.",
            )
        if tot_unc >= UNCERTAIN_TOTAL_LAYOFF_PTS:
            return (
                "layoff",
                f"DARKO LAY OFF: {tot_unc:.1f} pts of Questionable/Doubtful star uncertainty in game.",
            )
        if side_swing >= GAME_SWING_CONFIRM_PTS:
            return (
                "confirm",
                f"DARKO CONFIRM: O/D-DPM injury shift {delta.net_total_swing:+.1f} pts supports {side.title()}.",
            )
        return ("neutral", "")

    return ("neutral", "")


def evaluate_prop_under(
    player_name: str,
    away: str,
    home: str,
    players: Sequence[DarkoPlayer],
    active: Sequence[ActiveInjury],
) -> tuple[str, str]:
    """Evaluate a player prop Under for teammate usage vacuums or missing defensive anchors."""
    by_team, unique = index_players(players)
    key = normalize_injury_name(player_name)
    target = (
        by_team.get((away, key))
        or by_team.get((home, key))
        or unique.get(key)
    )
    if target is None:
        return ("neutral", "")
    team = target.team
    opp = home if team == away else (away if team == home else "")

    teammate_vac: list[str] = []
    opp_def_out: list[str] = []
    for inj in active:
        st_low = inj.status.strip().lower()
        if st_low not in ("out", "doubtful"):
            continue
        if inj.norm_name == target.norm_name and inj.team == team:
            return (
                "layoff",
                f"DARKO LAY OFF: {target.player} listed {inj.status} (DNP/void risk).",
            )
        pl = lookup_player(inj.player, inj.team, by_team, unique)
        if pl is None:
            continue
        if inj.team == team and pl.x_minutes >= 24.0 and pl.o_dpm >= 0.5:
            teammate_vac.append(f"{pl.player} ({inj.status}, O-DPM {pl.o_dpm:+.1f})")
        elif opp and inj.team == opp and pl.x_minutes >= 24.0 and pl.d_dpm >= 1.5:
            opp_def_out.append(f"{pl.player} ({inj.status}, D-DPM {pl.d_dpm:+.1f})")

    if teammate_vac:
        return (
            "layoff",
            f"DARKO LAY OFF: teammate usage/minutes vacuum vs Under ({', '.join(teammate_vac[:2])}).",
        )
    if opp_def_out:
        return (
            "layoff",
            f"DARKO LAY OFF: opponent defensive anchor out vs Under ({', '.join(opp_def_out[:2])}).",
        )
    return (
        "confirm",
        f"DARKO CONFIRM: clean rotation (DPM {target.dpm:+.1f}, xMin {target.x_minutes:.0f}, xPace {target.x_pace:.1f}).",
    )


def alert_impact(
    *,
    detected_at: str,
    game_date: str,
    event_id: str,
    matchup: str,
    detail: str,
    before: str,
    after: str,
    players: Sequence[DarkoPlayer],
    prev_home_spread: float | None,
    cur_rows: Sequence[QuoteRow],
) -> AlertImpact | None:
    """Compute DARKO expected move, unpriced gap, and DK/BetMGM stale-book lag for an injury alert."""
    away, _, home = matchup.partition(" @ ")
    if not (away and home):
        return None
    head = detail.split(":")[0].strip()
    parts = head.split(" ", 1)
    if len(parts) != 2:
        return None
    tm, pname = parts[0].strip(), parts[1].strip()
    if tm not in (away, home):
        return None

    by_team, unique = index_players(players)
    pl = lookup_player(pname, tm, by_team, unique)
    if pl is None:
        return None

    dp = play_prob(after) - play_prob(before)
    if abs(dp) < 1e-6:
        return None

    full_spr = player_spread_impact(pl, 1.0)
    exp_team_delta = dp * full_spr  # >0 = team got stronger
    exp_home_spread = round(-exp_team_delta if tm == home else exp_team_delta, 2)
    exp_total = round(-dp * player_total_impact(pl, 1.0), 2)

    ev_rows = [
        r
        for r in cur_rows
        if r.event_id == event_id and r.market == "game_ats" and r.line is not None
    ]
    home_lines: list[float] = [
        r.line
        for r in ev_rows
        if r.side == home and r.opposite_american is not None and r.line is not None
    ]
    cur_home_spread = statistics.median(home_lines) if home_lines else None
    actual_move = (
        round(cur_home_spread - prev_home_spread, 2)
        if (cur_home_spread is not None and prev_home_spread is not None)
        else None
    )
    unpriced = round(exp_home_spread - actual_move, 2) if actual_move is not None else None

    stale_book = ""
    lag_pts: float | None = None
    if cur_home_spread is not None and abs(exp_home_spread) >= 0.5:
        want_side = home if exp_home_spread < 0 else away
        cons_side = cur_home_spread if want_side == home else -cur_home_spread
        exec_quotes: list[tuple[str, float, float]] = [
            (r.book, r.line, r.american)
            for r in ev_rows
            if r.side == want_side
            and r.book in EXEC_BOOKS
            and r.line is not None
            and r.american >= -125
        ]
        if exec_quotes:
            best_bk, best_ln, _ = max(exec_quotes, key=lambda x: (x[1], x[2]))
            lag = round(best_ln - cons_side, 2)
            lag_pts = lag
            if lag >= STALE_BOOK_LAG_PTS:
                stale_book = best_bk

    return AlertImpact(
        detected_at=detected_at,
        game_date=game_date,
        event_id=event_id,
        matchup=matchup,
        team=tm,
        player=pl.player,
        before=before,
        after=after,
        dpm=pl.dpm,
        x_minutes=pl.x_minutes,
        delta_p=round(dp, 3),
        expected_spread=exp_home_spread,
        expected_total=exp_total,
        actual_spread_move=actual_move,
        unpriced_gap=unpriced,
        stale_book=stale_book,
        lag_pts=lag_pts,
    )


__all__ = [
    "DPM_REP",
    "FIELDS",
    "FLAG_FAKE_VALUE",
    "FLAG_OVERREACTION",
    "FLAG_UNCERTAINTY",
    "IMPACT_FIELDS",
    "P_PLAY",
    "STALE_BOOK_LAG_PTS",
    "ActiveInjury",
    "AlertImpact",
    "DarkoGameGauge",
    "DarkoPlayer",
    "GameInjuryDelta",
    "alert_impact",
    "assess_game_filter",
    "darko_dir",
    "ensure_snapshot",
    "evaluate_game_pick",
    "evaluate_prop_under",
    "fetch_darko",
    "game_injury_delta",
    "index_players",
    "latest_snapshot_before",
    "load_active_injuries",
    "lookup_player",
    "normalize_injury_name",
    "parse_darko_payload",
    "play_prob",
    "player_spread_impact",
    "player_total_impact",
    "read_snapshot",
    "snapshot_path",
    "write_snapshot",
]
