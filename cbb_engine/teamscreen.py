"""Team screens (graded only): which teams beat or miss the spread, the moneyline and the total,
season to date and read as of a day, each game adjusted for the opponent's Torvik strength.

Per team-game the residual is what the market missed: the cover margin (margin + line) on the
spread, the win less its no-vig chance on the moneyline, the final total less the line on the
total. Each residual has the season's mean for that opponent tier taken off, so a cover against a
top-50 side counts against how top-50 opponents usually fare. A team is flagged when its mean
adjusted residual is ``Z_BAR`` pooled standard errors from zero on ``MIN_GAMES`` or more games.
Screens never price, gate or stake anything; they say which of the day's games are monitored and
grade the monitored side from the day each flag was read.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from statistics import mean

from cbb_engine.bands import market_expected
from cbb_engine.data.capture import ET
from engine_common.bands import BandRead
from engine_runtime import ledger

Z_BAR = 1.5
MIN_GAMES = 5
START = "2026-11-30"
PROCESS_BAND_START = "2026-12-28"
PROCESS_SD_CUT = 0.5
NIGHT_HOUR = 18
# A tip before 03:00 ET belongs to the previous evening's slate.
EVENING_SHIFT = timedelta(hours=3)
TIERS = ((50, "top 50"), (100, "51-100"), (200, "101-200"))

MARKETS = ("game_ats", "game_ml", "game_total")
TOP = 10
DK = "draftkings"
ALL_SCREENS = "all six screens"


@dataclass(frozen=True)
class Screen:
    name: str
    market: str
    lean: int  # +1 flags teams far above zero, -1 far below
    action: str  # how the monitored side is picked: "team", "opponent", "over", "under"


SCREENS: tuple[Screen, ...] = (
    Screen("Best ATS (SOS-adjusted): back the team", "game_ats", +1, "team"),
    Screen("Worst ATS (SOS-adjusted): fade the team", "game_ats", -1, "opponent"),
    Screen("Best moneyline (SOS-adjusted): back the team", "game_ml", +1, "team"),
    Screen("Worst moneyline (SOS-adjusted): fade the team", "game_ml", -1, "opponent"),
    Screen("Over team (SOS-adjusted): the Over", "game_total", +1, "over"),
    Screen("Under team (SOS-adjusted): the Under", "game_total", -1, "under"),
)


@dataclass(frozen=True)
class GameResult:
    """One finished game: Torvik names, final, and its main graded row per (market, side)."""

    event_id: str
    day: str  # evening the game belongs to (ET, tips before 03:00 count the night before)
    night: bool
    home: str
    away: str
    home_pts: int
    away_pts: int
    rows: Mapping[tuple[str, str], ledger.Row] = field(default_factory=dict)


@dataclass(frozen=True)
class Obs:
    team: str
    opp: str
    value: float
    hit: str  # "win" / "loss" / "push" from the team's (or the Over's) view


@dataclass
class TeamRead:
    team: str
    n: int
    record: tuple[int, int, int]
    raw: float
    adj: float
    se: float
    avg_opp_rank: float | None

    @property
    def z(self) -> float:
        return self.adj / self.se if self.se > 0 else 0.0


@dataclass(frozen=True)
class Pick:
    """A monitored side on the day's card."""

    screen: Screen
    team: TeamRead
    event_id: str
    tip_utc: str
    night: bool
    home: str
    away: str
    side: str
    line: float | None
    american: float | None
    book: str
    dk: ledger.Row | None = None
    p_fair: float | None = None


@dataclass(frozen=True)
class Graded:
    screen: Screen
    day: str
    team: str
    event_id: str
    night: bool
    outcome: str
    pnl: float
    expected: float = 0.0  # what the bet makes at its price if the side wins at its no-vig chance
    side: str = ""  # monitored ledger side: "home" / "away" / "over" / "under"


def evening(tip_utc: str) -> tuple[str, bool] | None:
    """(the evening a tip belongs to, whether it is a night game: 18:00 ET or later)."""
    try:
        at = datetime.fromisoformat(tip_utc.replace("Z", "+00:00")).astimezone(ET)
    except ValueError:
        return None
    shifted = at - EVENING_SHIFT
    return shifted.date().isoformat(), at.hour >= NIGHT_HOUR or at.hour < EVENING_SHIFT.seconds // 3600


def tier(rank: int | None) -> str:
    if rank is None:
        return "unranked"
    for top, name in TIERS:
        if rank <= top:
            return name
    return "201+"


def observations(g: GameResult, market: str) -> list[Obs]:
    out: list[Obs] = []
    if market == "game_total":
        r = g.rows.get(("game_total", "over")) or g.rows.get(("game_total", "under"))
        if r is None or r.line is None:
            return []
        resid = g.home_pts + g.away_pts - r.line
        hit = "win" if resid > 0 else "loss" if resid < 0 else "push"
        return [Obs(g.home, g.away, resid, hit), Obs(g.away, g.home, resid, hit)]
    for side, me, opp, margin in (
        ("home", g.home, g.away, g.home_pts - g.away_pts),
        ("away", g.away, g.home, g.away_pts - g.home_pts),
    ):
        r = g.rows.get((market, side))
        if r is None:
            continue
        if market == "game_ats":
            if r.line is None:
                continue
            value = margin + r.line
        else:
            if r.p_fair is None or r.outcome not in ("win", "loss"):
                continue
            value = (1.0 if r.outcome == "win" else 0.0) - r.p_fair
        out.append(Obs(me, opp, value, r.outcome or ""))
    return out


def read(
    games: Iterable[GameResult],
    market: str,
    rank: Mapping[str, int],
    before: str,
    *,
    min_games: int = MIN_GAMES,
) -> list[TeamRead]:
    """Every team with ``min_games`` or more, from games on evenings before ``before``, best first."""
    obs = [o for g in games if g.day < before for o in observations(g, market)]
    if len(obs) < 2:
        return []
    by_tier: dict[str, list[float]] = defaultdict(list)
    for o in obs:
        by_tier[tier(rank.get(o.opp))].append(o.value)
    tier_mean = {t: mean(vs) for t, vs in by_tier.items()}
    adj = [(o, o.value - tier_mean[tier(rank.get(o.opp))]) for o in obs]
    m = mean(a for _, a in adj)
    sd = math.sqrt(sum((a - m) ** 2 for _, a in adj) / (len(adj) - 1))
    per: dict[str, list[tuple[Obs, float]]] = defaultdict(list)
    for o, a in adj:
        per[o.team].append((o, a))
    out: list[TeamRead] = []
    for team, xs in per.items():
        if len(xs) < min_games:
            continue
        opp_ranks = [rank[o.opp] for o, _ in xs if o.opp in rank]
        out.append(
            TeamRead(
                team,
                len(xs),
                (
                    sum(o.hit == "win" for o, _ in xs),
                    sum(o.hit == "loss" for o, _ in xs),
                    sum(o.hit == "push" for o, _ in xs),
                ),
                mean(o.value for o, _ in xs),
                mean(a for _, a in xs),
                sd / math.sqrt(len(xs)),
                mean(opp_ranks) if opp_ranks else None,
            )
        )
    return sorted(out, key=lambda t: -t.z)


def flagged(reads: Iterable[TeamRead], screen: Screen, z_bar: float = Z_BAR) -> dict[str, TeamRead]:
    return {t.team: t for t in reads if screen.lean * t.z >= z_bar}


def top(reads: Iterable[TeamRead], screen: Screen, k: int = TOP) -> list[TeamRead]:
    """The ``k`` teams furthest in the screen's direction, flagged or not."""
    return sorted(reads, key=lambda t: -screen.lean * t.z)[:k]


def playing(day: str, rows: Iterable[ledger.Row], teams: Mapping[str, tuple[str, str]]) -> frozenset[str]:
    """Torvik names of the teams on ``day``'s evening card."""
    out: set[str] = set()
    for (eid, _, _), r in card_rows(rows).items():
        when = evening(r.tip_utc)
        if when is not None and when[0] == day and eid in teams:
            out.update(teams[eid])
    return frozenset(out)


def expected_by_chance(n_teams: int, z_bar: float = Z_BAR) -> float:
    """Teams one tail would flag with no real edge at all."""
    return n_teams * 0.5 * math.erfc(z_bar / math.sqrt(2))


def _side(screen: Screen, team_side: str) -> str:
    if screen.action == "team":
        return team_side
    if screen.action == "opponent":
        return "away" if team_side == "home" else "home"
    return screen.action


def card_rows(rows: Iterable[ledger.Row]) -> dict[tuple[str, str, str], ledger.Row]:
    """The card's quote per (event, market, side): the most-quoted line, median price."""
    groups: dict[tuple[str, str, str], list[ledger.Row]] = defaultdict(list)
    for r in rows:
        if r.bet_of_record and r.market in MARKETS and r.american is not None:
            groups[(r.event_id, r.market, r.side)].append(r)
    out: dict[tuple[str, str, str], ledger.Row] = {}
    for k, rs in groups.items():
        by_line: dict[float | None, list[ledger.Row]] = defaultdict(list)
        for r in rs:
            by_line[r.line].append(r)
        most = max(len(rs) for rs in by_line.values())
        top = next(rs for rs in by_line.values() if len(rs) == most)
        pick = sorted(top, key=lambda r: r.american or 0.0)
        out[k] = pick[len(pick) // 2]
    return out


def dk_rows(rows: Iterable[ledger.Row], card: Mapping[tuple[str, str, str], ledger.Row]) -> dict[tuple[str, str, str], ledger.Row]:
    """DraftKings' quote per (event, market, side): at the card's line when DK has it, else DK's
    most-quoted line; the median price."""
    groups: dict[tuple[str, str, str], list[ledger.Row]] = defaultdict(list)
    for r in rows:
        if r.bet_of_record and r.market in MARKETS and r.american is not None and r.book == DK:
            groups[(r.event_id, r.market, r.side)].append(r)
    out: dict[tuple[str, str, str], ledger.Row] = {}
    for k, rs in groups.items():
        by_line: dict[float | None, list[ledger.Row]] = defaultdict(list)
        for r in rs:
            by_line[r.line].append(r)
        c = card.get(k)
        top = by_line[c.line] if c is not None and c.line in by_line else max(by_line.values(), key=len)
        pick = sorted(top, key=lambda r: r.american or 0.0)
        out[k] = pick[len(pick) // 2]
    return out


def dk_label(dk: ledger.Row | None, card: ledger.Row | Pick) -> str:
    """DK's price, with its line when DK is not on the card's line; '-' when DK has no quote."""
    if dk is None or dk.american is None:
        return "-"
    price = f"{dk.american:+.0f}"
    if dk.line is None or dk.line == card.line:
        return price
    line = f"{dk.line:+g}" if dk.market == "game_ats" else f"{dk.line:g}"
    return f"{line} {price}"


def fair_label(p: float | None) -> str:
    return "-" if p is None else f"{p:.1%}"


def picks(
    day: str,
    rows: Iterable[ledger.Row],
    teams: Mapping[str, tuple[str, str]],
    flags: Mapping[Screen, Mapping[str, TeamRead]],
) -> list[Pick]:
    """The day's games with a flagged team, and the side each screen monitors. ``teams`` maps
    event id to (home, away) Torvik names."""
    rows = list(rows)
    quotes = card_rows(rows)
    dks = dk_rows(rows, quotes)
    events = {(eid, r.tip_utc) for (eid, _, _), r in quotes.items()}
    out: list[Pick] = []
    for eid, tip in sorted(events, key=lambda e: (e[1], e[0])):
        when = evening(tip)
        if when is None or when[0] != day or eid not in teams:
            continue
        home, away = teams[eid]
        for screen, flag in flags.items():
            for team_side, team in (("home", home), ("away", away)):
                if team not in flag:
                    continue
                side = _side(screen, team_side)
                q = quotes.get((eid, screen.market, side))
                if q is None or any(p.screen == screen and p.event_id == eid and p.side == side for p in out):
                    continue
                out.append(
                    Pick(screen, flag[team], eid, tip, when[1], home, away, side, q.line, q.american, q.book,
                         dks.get((eid, screen.market, side)), q.p_fair)
                )
    return out


def forward(
    games: Sequence[GameResult],
    rank_on: Callable[[str], Mapping[str, int]],
    start: str = START,
    z_bar: float = Z_BAR,
) -> list[Graded]:
    """Each screen graded on the monitored side from ``start``: the flags of evening D read from
    games before D only, then D's results at the card's line and price."""
    out: list[Graded] = []
    for day in sorted({g.day for g in games if g.day >= start}):
        rank = rank_on(day)
        tonight = [g for g in games if g.day == day]
        for market in MARKETS:
            reads = read(games, market, rank, day)
            for screen in (s for s in SCREENS if s.market == market):
                flag = flagged(reads, screen, z_bar)
                for g in tonight:
                    # Both teams can flag the same Over or Under; it settles once.
                    sides: set[str] = set()
                    for team_side, team in (("home", g.home), ("away", g.away)):
                        side = _side(screen, team_side)
                        if team not in flag or side in sides:
                            continue
                        sides.add(side)
                        r = g.rows.get((market, side))
                        if r is None or r.outcome not in ("win", "loss", "push"):
                            continue
                        out.append(
                            Graded(screen, day, team, g.event_id, g.night, r.outcome, r.pnl or 0.0, market_expected(r), side)
                        )
    return out


def season_reads(graded: Sequence[Graded]) -> list[BandRead]:
    """Each screen's forward record as a band read against the no-vig baseline (what the bets make
    with no edge at all), then every screen pooled. A game in two screens is one game in the pool."""

    def band(name: str, gs: Sequence[Graded]) -> BandRead:
        gs = sorted(gs, key=lambda g: (g.day, g.event_id))
        games: dict[tuple[str, str], list[float]] = {}
        for g in gs:
            games.setdefault((g.day, g.event_id), [0.0, 0.0])
            games[(g.day, g.event_id)][0] += g.pnl
            games[(g.day, g.event_id)][1] += g.expected
        return BandRead(
            name,
            [g.pnl for g in gs],
            [v[0] for v in games.values()],
            [g.expected for g in gs],
            [v[1] for v in games.values()],
        )

    return [band(s.name, [g for g in graded if g.screen == s]) for s in SCREENS] + [band(ALL_SCREENS, graded)]


def _american(a: float | None) -> str:
    return "" if a is None else f"{a:+.0f}"


def _tip_et(tip_utc: str) -> str:
    at = datetime.fromisoformat(tip_utc.replace("Z", "+00:00")).astimezone(ET)
    return at.strftime("%I:%M %p").lstrip("0")


def _side_label(p: Pick) -> str:
    if p.screen.market == "game_total":
        return f"{p.side.capitalize()} {p.line:g}" if p.line is not None else p.side.capitalize()
    name = p.home if p.side == "home" else p.away
    if p.screen.market == "game_ats" and p.line is not None:
        return f"{name} {p.line:+g}"
    return f"{name} ML"


def _units(m: str, x: float) -> str:
    return f"{x:+.1f}" + ("pt" if m in ("game_ats", "game_total") else "")


def _metric(screen: Screen, t: TeamRead) -> str:
    if screen.market == "game_ml":
        return f"{t.adj * 100:+.1f}% wins vs no-vig"
    return f"{t.adj:+.1f} pts vs the line"


def _wlp(t: TeamRead) -> str:
    w, lo, pu = t.record
    return f"{w}-{lo}" + (f"-{pu}" if pu else "")


def _record(gs: Sequence[Graded]) -> str:
    w = sum(g.outcome == "win" for g in gs)
    lo = sum(g.outcome == "loss" for g in gs)
    p = sum(g.outcome == "push" for g in gs)
    u = sum(g.pnl for g in gs)
    return f"{w}-{lo}" + (f"-{p}" if p else "") + f", {u:+.1f}u"


@dataclass
class Report:
    day: str
    z_bar: float
    reads: Mapping[str, Sequence[TeamRead]]
    flags: Mapping[Screen, Mapping[str, TeamRead]]
    picks: Sequence[Pick]
    graded: Sequence[Graded]
    start: str = START
    playing: frozenset[str] = frozenset()

    @property
    def subject(self) -> str:
        return f"CBB team screens - {self.day}: {len({p.event_id for p in self.picks})} game(s) monitored (graded only)"


def render_text(rep: Report) -> str:
    lines = [
        f"CBB team screens for {rep.day} - GRADED ONLY, NOT BETS.",
        f"A team is flagged at {rep.z_bar:g} standard errors or more on {MIN_GAMES}+ games, read from games"
        " before today, each game adjusted for the opponent's Torvik tier. Night = 6 PM ET or later.",
        "",
    ]
    for screen in SCREENS:
        flag = rep.flags.get(screen, {})
        n_teams = len(rep.reads.get(screen.market, ()))
        mine = [p for p in rep.picks if p.screen == screen]
        lines.append(f"== {screen.name} ==")
        lines.append(
            f"  {len(flag)} team(s) flagged of {n_teams}; about {expected_by_chance(n_teams, rep.z_bar):.0f}"
            " would be flagged by luck alone"
        )
        fwd = [g for g in rep.graded if g.screen == screen]
        lines.append(
            f"  since {rep.start}: all {_record(fwd)}; night {_record([g for g in fwd if g.night])}"
        )
        if mine:
            lines.append("  Today:")
            for p in mine:
                lines.append(
                    f"    {_tip_et(p.tip_utc):>8}{' *' if p.night else '  '} {p.away} @ {p.home}: "
                    f"{_side_label(p)} ({_american(p.american)}, {p.book}; DK {dk_label(p.dk, p)};"
                    f" fair {fair_label(p.p_fair)})  [{p.team.team} "
                    f"{_metric(screen, p.team)}, z {p.team.z:+.1f}, n {p.team.n}]"
                )
        else:
            lines.append("  Today: no games")
        if flag:
            lines.append("  Flagged teams:")
            for t in sorted(flag.values(), key=lambda t: -screen.lean * t.z):
                w, lo, pu = t.record
                opp = f", avg opp Torvik {t.avg_opp_rank:.0f}" if t.avg_opp_rank is not None else ""
                lines.append(
                    f"    {t.team}: {w}-{lo}" + (f"-{pu}" if pu else "")
                    + f", {_metric(screen, t)} (raw {_units(screen.market, t.raw) if screen.market != 'game_ml' else f'{t.raw * 100:+.1f}%'}),"
                    f" z {t.z:+.1f}{opp}"
                )
        best = top(rep.reads.get(screen.market, ()), screen)
        if best:
            lines.append(f"  Top {len(best)} (► = plays today):")
            for i, t in enumerate(best, 1):
                lines.append(
                    f"   {'►' if t.team in rep.playing else ' '}{i:>2}. {t.team}: {_wlp(t)}, {_metric(screen, t)},"
                    f" z {t.z:+.1f}, n {t.n}"
                )
        lines.append("")
    lines.append("* = night game. None of these is a bet: screens never price, gate or stake anything.")
    return "\n".join(lines)


def render_html(rep: Report, extra: str = "") -> str:
    from html import escape

    parts = [
        "<html><head><meta charset='utf-8'><style>body{font-family:sans-serif;font-size:10pt}"
        "table{border-collapse:collapse;margin-bottom:10px}td,th{border:1px solid #bbb;padding:2px 6px}"
        "th{background:#eee}h2{font-size:12pt;margin:14px 0 4px}</style></head><body>",
        f"<h1>CBB team screens - {escape(rep.day)}</h1>",
        f"<p><b>Graded only, not bets.</b> Flag: {rep.z_bar:g} standard errors or more on {MIN_GAMES}+ games before"
        " today, each game adjusted for the opponent's Torvik tier. Night = 6 PM ET or later.</p>",
    ]
    for screen in SCREENS:
        flag = rep.flags.get(screen, {})
        n_teams = len(rep.reads.get(screen.market, ()))
        fwd = [g for g in rep.graded if g.screen == screen]
        parts.append(f"<h2>{escape(screen.name)}</h2>")
        parts.append(
            f"<p>{len(flag)} flagged of {n_teams} (about {expected_by_chance(n_teams, rep.z_bar):.0f} by luck)."
            f" Since {escape(rep.start)}: all {escape(_record(fwd))}; night {escape(_record([g for g in fwd if g.night]))}.</p>"
        )
        mine = [p for p in rep.picks if p.screen == screen]
        if mine:
            parts.append("<table><tr><th>Tip (ET)</th><th>Night</th><th>Game</th><th>Monitored side</th>"
                         "<th>Price</th><th>DK</th><th>No-vig fair</th><th>Flagged team</th><th>Adjusted</th><th>z</th><th>n</th></tr>")
            for p in mine:
                parts.append(
                    f"<tr><td>{_tip_et(p.tip_utc)}</td><td>{'yes' if p.night else ''}</td>"
                    f"<td>{escape(p.away)} @ {escape(p.home)}</td><td>{escape(_side_label(p))}</td>"
                    f"<td>{_american(p.american)} {escape(p.book)}</td><td>{escape(dk_label(p.dk, p))}</td>"
                    f"<td>{fair_label(p.p_fair)}</td><td>{escape(p.team.team)}</td>"
                    f"<td>{escape(_metric(screen, p.team))}</td><td>{p.team.z:+.1f}</td><td>{p.team.n}</td></tr>"
                )
            parts.append("</table>")
        else:
            parts.append("<p>No games today.</p>")
        best = top(rep.reads.get(screen.market, ()), screen)
        if best:
            parts.append(f"<p>Top {len(best)} (<b>bold</b> = plays today):</p>")
            parts.append("<table><tr><th>#</th><th>Team</th><th>Record</th><th>Adjusted</th><th>z</th><th>n</th></tr>")
            for i, t in enumerate(best, 1):
                cells = (str(i), escape(t.team), _wlp(t), escape(_metric(screen, t)), f"{t.z:+.1f}", str(t.n))
                b, e = ("<b>", "</b>") if t.team in rep.playing else ("", "")
                parts.append("<tr>" + "".join(f"<td>{b}{c}{e}</td>" for c in cells) + "</tr>")
            parts.append("</table>")
    parts.append(extra)
    parts.append("</body></html>")
    return "".join(parts)


@dataclass(frozen=True)
class ProcessBand:
    """Graded-only fade band pairing the hot-ATS screen (z >= z_bar) with defensive process SD."""

    name: str
    key: str  # "good" | "poor"
    sign: int  # +1 => score_sd >= +cut; -1 => score_sd <= -cut
    note: str


PROCESS_BANDS: tuple[ProcessBand, ...] = (
    ProcessBand(
        "Fade hot ATS (z >= 1.5) + good process (score_sd >= +0.5)",
        "good",
        +1,
        "Primary lead: hot ATS + strong visible defense can get market-taxed (fade the team ATS).",
    ),
    ProcessBand(
        "Fade hot ATS (z >= 1.5) + poor process (score_sd <= -0.5)",
        "poor",
        -1,
        "Control / warning: books already price poor process into huge spreads (fade lost badly so far).",
    ),
)

_BEST_ATS_SCREEN = SCREENS[0]
_FADE_ATS_SCREEN = Screen("Fade hot ATS", "game_ats", +1, "opponent")


@dataclass(frozen=True)
class ProcessPick:
    band: ProcessBand
    pick: Pick
    score_sd: float


def _matches_process(band: ProcessBand, score_sd: float | None, cut: float = PROCESS_SD_CUT) -> bool:
    if score_sd is None:
        return False
    return score_sd >= cut if band.sign > 0 else score_sd <= -cut


def process_band_reads(
    games: Sequence[GameResult],
    rank_on: Callable[[str], Mapping[str, int]],
    process_on: Callable[[str], Mapping[str, float]],
    *,
    z_bar: float = Z_BAR,
    start: str = START,
    clean_start: str = PROCESS_BAND_START,
    cut: float = PROCESS_SD_CUT,
) -> list[tuple[ProcessBand, BandRead, BandRead]]:
    """Walk-forward BandRead (season-to-date and clean-start) for each Hot-ATS x Process-SD fade band."""
    season_gs: dict[str, list[Graded]] = {b.key: [] for b in PROCESS_BANDS}
    clean_gs: dict[str, list[Graded]] = {b.key: [] for b in PROCESS_BANDS}
    floor = min(start, clean_start)
    for day in sorted({g.day for g in games if g.day >= floor}):
        reads = read(games, "game_ats", rank_on(day), day)
        flag = flagged(reads, _BEST_ATS_SCREEN, z_bar)
        if not flag:
            continue
        proc = process_on(day)
        for g in (x for x in games if x.day == day):
            for band in PROCESS_BANDS:
                sides: set[str] = set()
                for team_side, team in (("home", g.home), ("away", g.away)):
                    if team not in flag or not _matches_process(band, proc.get(team), cut):
                        continue
                    opp_side = "away" if team_side == "home" else "home"
                    if opp_side in sides:
                        continue
                    r = g.rows.get(("game_ats", opp_side))
                    if r is None or r.outcome not in ("win", "loss", "push"):
                        continue
                    sides.add(opp_side)
                    gr = Graded(
                        _FADE_ATS_SCREEN,
                        day,
                        team,
                        g.event_id,
                        g.night,
                        r.outcome,
                        r.pnl or 0.0,
                        market_expected(r),
                        opp_side,
                    )
                    if day >= start:
                        season_gs[band.key].append(gr)
                    if day >= clean_start:
                        clean_gs[band.key].append(gr)

    def _to_read(name: str, gs: Sequence[Graded]) -> BandRead:
        gs = sorted(gs, key=lambda g: (g.day, g.event_id))
        by_game: dict[tuple[str, str], list[float]] = {}
        for g in gs:
            by_game.setdefault((g.day, g.event_id), [0.0, 0.0])
            by_game[(g.day, g.event_id)][0] += g.pnl
            by_game[(g.day, g.event_id)][1] += g.expected
        return BandRead(
            name,
            [g.pnl for g in gs],
            [v[0] for v in by_game.values()],
            [g.expected for g in gs],
            [v[1] for v in by_game.values()],
        )

    return [
        (
            b,
            _to_read(b.name, season_gs[b.key]),
            _to_read(f"{b.name}, from {clean_start} (clean start)", clean_gs[b.key]),
        )
        for b in PROCESS_BANDS
    ]


def process_band_picks(
    day: str,
    rows: Iterable[ledger.Row],
    teams: Mapping[str, tuple[str, str]],
    ats_flags: Mapping[str, TeamRead],
    process_today: Mapping[str, float],
    *,
    cut: float = PROCESS_SD_CUT,
) -> dict[str, list[ProcessPick]]:
    """Today's games matching each Hot-ATS x Process-SD fade band (monitoring the opponent ATS)."""
    out: dict[str, list[ProcessPick]] = {b.key: [] for b in PROCESS_BANDS}
    if not ats_flags or not process_today:
        return out
    rows = list(rows)
    quotes = card_rows(rows)
    dks = dk_rows(rows, quotes)
    events = {(eid, r.tip_utc) for (eid, _, _), r in quotes.items()}
    for eid, tip in sorted(events, key=lambda e: (e[1], e[0])):
        when = evening(tip)
        if when is None or when[0] != day or eid not in teams:
            continue
        home, away = teams[eid]
        for band in PROCESS_BANDS:
            for team_side, team in (("home", home), ("away", away)):
                if team not in ats_flags:
                    continue
                sd = process_today.get(team)
                if not _matches_process(band, sd, cut) or sd is None:
                    continue
                opp_side = "away" if team_side == "home" else "home"
                q = quotes.get((eid, "game_ats", opp_side))
                if q is None or any(pp.pick.event_id == eid and pp.pick.side == opp_side for pp in out[band.key]):
                    continue
                p = Pick(
                    _FADE_ATS_SCREEN,
                    ats_flags[team],
                    eid,
                    tip,
                    when[1],
                    home,
                    away,
                    opp_side,
                    q.line,
                    q.american,
                    q.book,
                    dks.get((eid, "game_ats", opp_side)),
                    q.p_fair,
                )
                out[band.key].append(ProcessPick(band, p, sd))
    return out


def _band_summary(r: BandRead) -> str:
    if r.n == 0:
        return f"0-0 (0.0u; {r.verdict})"
    return f"{r.record} ({r.units:+.1f}u, {r.roi * 100:+.1f}% ROI, excess {r.excess:+.1f} ± {r.se:.1f}u; {r.verdict})"


def render_process_bands_text(
    reads: Sequence[tuple[ProcessBand, BandRead, BandRead]],
    today_picks: Mapping[str, Sequence[ProcessPick]],
    *,
    start: str = START,
    clean_start: str = PROCESS_BAND_START,
) -> str:
    lines = [
        "== Hot ATS x Defensive Process SD Monitored Bands (graded only, flat 1u) ==",
        "Walk-forward fade of Best-ATS flagged teams split by SOS-adjusted defensive process SD (DRB% + 3P-rate D).",
    ]
    for band, season_r, clean_r in reads:
        lines.append(f"\n  {band.name}")
        lines.append(f"    {band.note}")
        lines.append(f"    since {start}: {_band_summary(season_r)}")
        lines.append(f"    clean start ({clean_start}): {_band_summary(clean_r)}")
        mine = today_picks.get(band.key, ())
        if mine:
            lines.append("    Today:")
            for pp in mine:
                p = pp.pick
                lines.append(
                    f"      {_tip_et(p.tip_utc):>8}{' *' if p.night else '  '} {p.away} @ {p.home}: "
                    f"{_side_label(p)} ({_american(p.american)}, {p.book}; DK {dk_label(p.dk, p)}; "
                    f"fair {fair_label(p.p_fair)})  [fade {p.team.team}: z {p.team.z:+.1f}, process SD {pp.score_sd:+.2f}]"
                )
        else:
            lines.append("    Today: no games")
    return "\n".join(lines)


def render_process_bands_html(
    reads: Sequence[tuple[ProcessBand, BandRead, BandRead]],
    today_picks: Mapping[str, Sequence[ProcessPick]],
    *,
    start: str = START,
    clean_start: str = PROCESS_BAND_START,
) -> str:
    from html import escape

    parts = [
        "<h2>Hot ATS &times; Defensive Process SD Monitored Bands (graded only)</h2>",
        "<p>Walk-forward fade of Best-ATS flagged teams split by SOS-adjusted defensive process SD "
        "(DRB% + 3P-rate D). Graded only, flat 1u; called at 150 games and 2 SE.</p>",
        "<table><tr><th>Band</th><th>Window</th><th>n</th><th>W-L</th><th>Units</th><th>ROI</th>"
        "<th>Excess vs no-vig</th><th>Verdict</th></tr>",
    ]
    for band, season_r, clean_r in reads:
        for label, r in ((f"since {start}", season_r), (f"clean ({clean_start})", clean_r)):
            parts.append(
                f"<tr><td>{escape(band.name)}</td><td>{escape(label)}</td><td>{r.n}</td>"
                f"<td>{escape(r.record)}</td><td>{r.units:+.1f}</td>"
                f"<td>{r.roi * 100:+.1f}%</td>"
                f"<td>{r.excess:+.1f} &plusmn; {r.se:.1f}</td>"
                f"<td>{escape(r.verdict)}</td></tr>"
            )
    parts.append("</table>")
    for band, _, _ in reads:
        mine = today_picks.get(band.key, ())
        parts.append(f"<h3>{escape(band.name)} — Today</h3><p><i>{escape(band.note)}</i></p>")
        if mine:
            parts.append(
                "<table><tr><th>Tip (ET)</th><th>Night</th><th>Game</th><th>Monitored fade</th>"
                "<th>Price</th><th>DK</th><th>No-vig fair</th><th>Faded team</th><th>z</th><th>Process SD</th></tr>"
            )
            for pp in mine:
                p = pp.pick
                parts.append(
                    f"<tr><td>{_tip_et(p.tip_utc)}</td><td>{'yes' if p.night else ''}</td>"
                    f"<td>{escape(p.away)} @ {escape(p.home)}</td><td>{escape(_side_label(p))}</td>"
                    f"<td>{_american(p.american)} {escape(p.book)}</td><td>{escape(dk_label(p.dk, p))}</td>"
                    f"<td>{fair_label(p.p_fair)}</td><td>{escape(p.team.team)}</td>"
                    f"<td>{p.team.z:+.1f}</td><td>{pp.score_sd:+.2f}</td></tr>"
                )
            parts.append("</table>")
        else:
            parts.append("<p>No games today.</p>")
    return "".join(parts)


__all__ = [
    "ALL_SCREENS",
    "DK",
    "GameResult",
    "Graded",
    "MARKETS",
    "PROCESS_BANDS",
    "PROCESS_BAND_START",
    "PROCESS_SD_CUT",
    "Pick",
    "ProcessBand",
    "ProcessPick",
    "Report",
    "SCREENS",
    "Screen",
    "TeamRead",
    "Z_BAR",
    "dk_label",
    "dk_rows",
    "evening",
    "expected_by_chance",
    "fair_label",
    "flagged",
    "forward",
    "picks",
    "playing",
    "process_band_picks",
    "process_band_reads",
    "read",
    "render_html",
    "render_process_bands_html",
    "render_process_bands_text",
    "render_text",
    "season_reads",
    "tier",
    "top",
]
