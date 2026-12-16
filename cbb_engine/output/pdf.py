"""CBB card PDF: the priced board per game with a Torvik team panel (display only).

Nothing here feeds pricing, gates or the ledger; it reads finished ledger rows and
Torvik's archived game logs.
"""

from __future__ import annotations

import html
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date as Date
from datetime import datetime
from statistics import fmean, pstdev
from zoneinfo import ZoneInfo

from cbb_engine.data import player_impact
from cbb_engine.data.capture import slate_date_of
from cbb_engine.data.injuries import Injury
from cbb_engine.data.player_impact import PlayerImpact
from cbb_engine.output.movement import Move
from cbb_engine.output.teamstats import Factors, Rated, Split, TeamStats, match_team
from engine_common.podcasts import render as podcast_render
from engine_common.podcasts.render import CSS as PODCAST_CSS
from engine_common.podcasts.render import game_block as podcast_game_block
from engine_common.podcasts.render import records_block as podcast_records_block
from engine_runtime import ledger

PodcastView = podcast_render.PodcastView[list[ledger.Row]]

ET = ZoneInfo("America/New_York")

_STYLE = """
@page { size: letter; margin: 0.45in; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 8.5pt; color: #111; }
h1 { font-size: 14pt; margin: 0 0 2px; } .sub { color: #555; margin: 0 0 8px; }
.game { break-inside: avoid; border-top: 1.5px solid #333; padding-top: 4px; margin-bottom: 10px; }
.gh { font-size: 10.5pt; font-weight: bold; } .gh span { font-weight: normal; color: #555; font-size: 8.5pt; }
table { border-collapse: collapse; } td, th { padding: 1.5px 5px; text-align: right; }
th { font-weight: bold; color: #333; border-bottom: 1px solid #999; } td.l, th.l { text-align: left; }
table.board { width: 100%; margin: 3px 0; } table.board td { border-bottom: 0.5px solid #ddd; }
tr.buy td { background: #e6f4e6; font-weight: bold; }
table.panel { width: 100%; } table.panel > tbody > tr > td { vertical-align: top; padding: 0 6px 0 0; width: 50%; }
table.inner th { font-size: 7.5pt; } table.inner td { white-space: nowrap; }
table.inner { width: 100%; } .rk { color: #999; font-size: 6.5pt; } .on { background: #eef2fa; }
.ctx { margin: 2px 0; } .cap { font-weight: bold; text-align: left; vertical-align: bottom; } .note { color: #777; font-size: 7pt; margin: 2px 0 0; }
"""

_MARKETS = {"game_total": "Total", "game_ats": "Spread", "game_ml": "Moneyline"}


def _utc(tip_utc: str) -> datetime:
    return datetime.fromisoformat(tip_utc.replace("Z", "+00:00"))


def _tip(tip_utc: str) -> str:
    try:
        t = datetime.fromisoformat(tip_utc.replace("Z", "+00:00")).astimezone(ET)
    except ValueError:
        return ""
    return t.strftime("%-I:%M %p ET")


def _rk(r: Rated, fmt: str) -> str:
    if r.value is None:
        return "—"
    rank = f" <span class='rk'>{r.rank}</span>" if r.rank else ""
    return f"{fmt.format(r.value)}{rank}"


def _board_key(r: ledger.Row) -> tuple[bool, float]:
    """A live buy beats any refused row at the same number (e.g. a higher-edge book capped by exposure)."""
    return (r.is_buy and r.status == "live", r.edge if r.edge is not None else -9.0)


def _board(rows: Sequence[ledger.Row]) -> str:
    """One line per market/side/number: the best-priced execution book."""
    best: dict[tuple[str, str, float | None], ledger.Row] = {}
    for r in rows:
        if r.market not in _MARKETS or r.american is None:
            continue
        k = (r.market, r.side, r.line)
        if k not in best or _board_key(r) > _board_key(best[k]):
            best[k] = r
    if not best:
        return "<p class='note'>No full-game prices on this pass.</p>"
    order = list(_MARKETS)
    body = []
    for r in sorted(best.values(), key=lambda r: (order.index(r.market), r.side, r.line or 0)):
        line = (
            "" if r.line is None else (f"{r.line:+g}" if r.market == "game_ats" else f"{r.line:g}")
        )
        verdict = (
            r.tier
            if r.is_buy
            else ("shadow" if r.status != "live" else ", ".join(r.gates) or "pass")
        )
        body.append(
            f"<tr class='{'buy' if r.is_buy and r.status == 'live' else ''}'>"
            f"<td class='l'>{_MARKETS[r.market]}</td><td class='l'>{html.escape(r.side)} {line}</td>"
            f"<td class='l'>{html.escape(r.book)}</td><td>{r.american:+.0f}</td>"
            f"<td>{'' if r.p_fair is None else f'{r.p_fair:.1%}'}</td>"
            f"<td>{'' if r.edge is None else f'{r.edge:+.1%}'}</td><td class='l'>{html.escape(verdict)}</td></tr>"
        )
    return (
        "<table class='board'><tr><th class='l'>Market</th><th class='l'>Side</th><th class='l'>Book</th>"
        "<th>Price</th><th>Fair</th><th>Edge</th><th class='l'>Status</th></tr>"
        + "".join(body)
        + "</table>"
    )


def _ratings(away: TeamStats | None, home: TeamStats | None, an: str, hn: str) -> str:
    """Off/def/net per 100 possessions at home and on the road; tonight's venue shaded."""
    cols: list[tuple[str, Split | None, bool]] = [
        (f"{an} road", away.away if away else None, True),
        (f"{an} home", away.home if away else None, False),
        (f"{hn} home", home.home if home else None, True),
        (f"{hn} road", home.away if home else None, False),
    ]
    head = (
        f"<tr><th class='l cap' rowspan='2'>Ratings</th><th colspan='2'>{html.escape(an)}</th>"
        f"<th colspan='2'>{html.escape(hn)}</th></tr><tr>"
        + "".join(
            f"<th class='{'on' if on else ''}'>{c.rsplit(' ', 1)[1].title()}</th>"
            for c, _, on in cols
        )
        + "</tr>"
    )
    rows = []
    for label, attr in (("Off rtg", "off"), ("Def rtg", "dfn"), ("Net", "net")):
        fmt = "{:+.1f}" if attr == "net" else "{:.1f}"
        cells = "".join(
            f"<td class='{'on' if on else ''}'>{_bold(_rk(getattr(s, attr), fmt) if s else '—', on and attr == 'net' and s is not None)}</td>"
            for _, s, on in cols
        )
        rows.append(f"<tr><td class='l'>{label}</td>{cells}</tr>")
    games = "".join(
        f"<td class='{'on' if on else ''}'>{s.games if s else 0}</td>" for _, s, on in cols
    )
    rows.append(f"<tr><td class='l'>Games</td>{games}</tr>")
    adj = "".join(
        f"<td colspan='2'>{_rk(t.adj_off, '{:.1f}')} / {_rk(t.adj_def, '{:.1f}')}</td>"
        if t
        else "<td colspan='2'>—</td>"
        for t in (away, home)
    )
    rows.append(f"<tr><td class='l'>Adj O / D</td>{adj}</tr>")
    return f"<table class='inner'>{head}{''.join(rows)}</table>"


def _factors(lg: League, away: TeamStats | None, home: TeamStats | None, an: str, hn: str) -> str:
    """Each offense beside the defense it meets tonight."""
    cols: list[tuple[str, Factors | None]] = [
        (f"{an} O", away.offense if away else None),
        (f"{hn} D", home.defense if home else None),
        (f"{hn} O", home.offense if home else None),
        (f"{an} D", away.defense if away else None),
    ]
    head = (
        f"<tr><th class='l cap' rowspan='2'>Four factors</th><th colspan='2'>{html.escape(an)} offense</th>"
        f"<th colspan='2'>{html.escape(hn)} offense</th></tr><tr>"
        f"<th>{html.escape(an)} O</th><th>{html.escape(hn)} D</th><th>{html.escape(hn)} O</th>"
        f"<th>{html.escape(an)} D</th></tr>"
    )
    rows = []
    for label, attr in (("eFG%", "efg"), ("TOV%", "tov"), ("OREB%", "orb"), ("FT rate", "ftr")):
        vals = [getattr(f, attr) if f else Rated() for _, f in cols]
        win = [False] * 4
        for o, d in ((0, 1), (2, 3)):
            side = factor_winner(lg, attr, vals[o].value, vals[d].value)
            if side is not None:
                win[o if side == "O" else d] = True
        units = ("offense", "defense", "offense", "defense")
        cells = "".join(
            f"<td>{_bold(_zcell(lg, u, attr, v), w)}</td>"
            for u, v, w in zip(units, vals, win, strict=True)
        )
        rows.append(f"<tr><td class='l'>{label}</td>{cells}</tr>")
    return f"<table class='inner'>{head}{''.join(rows)}</table>"


def _zcell(lg: League, unit: str, attr: str, r: Rated) -> str:
    """z-score (+ = better than the D-I average for this unit), raw rate in small grey."""
    z = _z(lg, unit, attr, r.value)
    if r.value is None:
        return "—"
    raw = f" <span class='rk'>{r.value:.1%}</span>"
    return f"{z:+.1f}{raw}" if z is not None else f"—{raw}"


def _bold(cell: str, on: bool) -> str:
    return f"<b>{cell}</b>" if on else cell


_FACTORS = (("efg", "eFG%"), ("tov", "TOV%"), ("orb", "OREB%"), ("ftr", "FT rate"))
FACTOR_EVEN_SD = 0.25
ADJ_EVEN_PTS = 1.0


@dataclass(frozen=True)
class League:
    """D-I mean and spread of each factor (offenses and defenses), and the mean Adj O / Adj D."""

    factors: Mapping[tuple[str, str], tuple[float, float]]
    adj_off: float | None = None
    adj_def: float | None = None


def league(stats: Mapping[str, TeamStats]) -> League:
    out: dict[tuple[str, str], tuple[float, float]] = {}
    for unit in ("offense", "defense"):
        for k, _ in _FACTORS:
            vals = [
                v for t in stats.values() if (v := getattr(getattr(t, unit), k).value) is not None
            ]
            if len(vals) >= 2 and pstdev(vals) > 0:
                out[(unit, k)] = (fmean(vals), pstdev(vals))
    ao = [t.adj_off.value for t in stats.values() if t.adj_off.value is not None]
    ad = [t.adj_def.value for t in stats.values() if t.adj_def.value is not None]
    return League(out, fmean(ao) if ao else None, fmean(ad) if ad else None)


def _z(lg: League, unit: str, attr: str, v: float | None) -> float | None:
    """How far a unit is better than the D-I average, in D-I standard deviations."""
    if v is None or (unit, attr) not in lg.factors:
        return None
    mean, sd = lg.factors[(unit, attr)]
    good_high = (attr == "tov") == (unit == "defense")
    return (v - mean) / sd if good_high else (mean - v) / sd


def factor_winner(lg: League, attr: str, off: float | None, dfn: float | None) -> str | None:
    """ "O" or "D": whose margin from the D-I average is bigger; None if within FACTOR_EVEN_SD or missing.

    An offense is good when its eFG%/OREB%/FT rate is high and TOV% low; a defense when
    it holds eFG%/OREB%/FT rate low and forces TOV% high. Comparing margins rather than
    raw numbers keeps a good offense from always beating a good defense.
    """
    zo, zd = _z(lg, "offense", attr, off), _z(lg, "defense", attr, dfn)
    if zo is None or zd is None or abs(zo - zd) < FACTOR_EVEN_SD:
        return None
    return "O" if zo > zd else "D"


def _rest_days(t: TeamStats | None, day: Date) -> int | None:
    return None if t is None or t.last_game is None else (day - t.last_game).days - 1


def _rest(t: TeamStats | None, day: Date) -> str:
    n = _rest_days(t, day)
    if n is None:
        return "no D-I game logged"
    return "back-to-back" if n == 0 else f"{n}d rest"


def rest_edge(away: TeamStats | None, home: TeamStats | None, day: Date, an: str, hn: str) -> str:
    """ "Duke +2 days rest"; a back-to-back is called out."""
    a, h = _rest_days(away, day), _rest_days(home, day)
    if a is None or h is None:
        return "rest unknown (a team has no D-I game logged yet)"
    if a == h:
        return f"even ({a}d each)"
    team, diff = (an, a - h) if a > h else (hn, h - a)
    tired = [n for n, d in ((an, a), (hn, h)) if d == 0]
    return f"{team} +{diff} day{'s' if diff > 1 else ''} rest" + (
        f" ({', '.join(tired)} on a back-to-back)" if tired else ""
    )


def unit_edge(lg: League, off: TeamStats | None, dfn: TeamStats | None, on: str, dn: str) -> str:
    """Adj O's margin above the D-I mean vs Adj D's margin below it, in points per 100; plus the factor tally."""
    if off is None or dfn is None:
        return f"{on} O vs {dn} D: no games logged yet"
    ao, ad = off.adj_off.value, dfn.adj_def.value
    if ao is None or ad is None or lg.adj_off is None or lg.adj_def is None:
        head = f"{on} O vs {dn} D: adjusted ratings unavailable"
    else:
        mo, md = ao - lg.adj_off, lg.adj_def - ad
        gap = mo - md
        who = (
            "even"
            if abs(gap) < ADJ_EVEN_PTS
            else f"edge {on} offense by {gap:.1f}"
            if gap > 0
            else f"edge {dn} defense by {-gap:.1f}"
        )
        head = (
            f"{on} O vs {dn} D: {who}{' pts/100' if who != 'even' else ''} "
            f"(Adj O {ao:.1f}, {mo:+.1f} vs D-I avg; Adj D {ad:.1f}, {md:+.1f} better than avg)"
        )
    sides = [
        factor_winner(lg, k, getattr(off.offense, k).value, getattr(dfn.defense, k).value)
        for k, _ in _FACTORS
    ]
    o = [lab for (_, lab), w in zip(_FACTORS, sides, strict=True) if w == "O"]
    d = [lab for (_, lab), w in zip(_FACTORS, sides, strict=True) if w == "D"]
    tally = f"factors: offense {len(o)}" + (f" ({', '.join(o)})" if o else "")
    tally += (
        f", defense {len(d)}"
        + (f" ({', '.join(d)})" if d else "")
        + f", even {4 - len(o) - len(d)}"
    )
    return f"{head}; {tally}"


def _injuries(
    items: Sequence[tuple[str | None, Injury]],
    team: str | None,
    label: str,
    *,
    by_team: Mapping[tuple[str, str], PlayerImpact] = {},
    unique: Mapping[str, PlayerImpact] = {},
    team_names: Sequence[str] = (),
) -> str:
    mine = [i for t, i in items if team is not None and t == team]
    if not mine:
        return f"{label}: none listed"
    parts = []
    for i in mine:
        pl = (
            player_impact.lookup_player(i.player, team or i.team, by_team, unique, team_names)
            if by_team
            else None
        )
        badge = player_impact.format_injury_badge(i, pl)
        parts.append(f"{i.player} ({i.position}, {i.injury}) {i.status}{badge}")
    unk = (
        player_impact.unknown_bpr_mass(team, items, by_team, unique, team_names)
        if (team is not None and by_team)
        else 0.0
    )
    unk_note = f" [GTD mass: {unk:.1f} pts]" if unk >= 1.0 else ""
    return f"{label}{unk_note}: " + "; ".join(parts)


def _movement(ms: Sequence[Move], an: str, hn: str) -> str:
    if not ms:
        return "no movement yet (one pass or none captured)"
    parts = []
    for m in ms:
        if m.market == "game_total":
            parts.append(f"Total {m.opened:g} → {m.now:g} ({m.delta:+g})")
        elif m.market == "game_ats":
            parts.append(f"Spread {hn} {m.opened:+g} → {m.now:+g} ({m.delta:+g})")
        else:
            parts.append(f"ML {hn} {m.opened:+.0f} → {m.now:+.0f}")
    return (
        " · ".join(parts)
        + f" <span class='rk'>(median of {ms[0].books} books, open {_tip(ms[0].opened_at)})</span>"
    )


def team_panel(
    away: TeamStats | None, home: TeamStats | None, an: str, hn: str, lg: League | None = None
) -> str:
    lg = lg or League({})
    if away is None and home is None:
        return (
            "<p class='note'><b>Team ratings</b> — no Torvik games logged yet for either team.</p>"
        )
    return (
        "<table class='panel'><tr>"
        f"<td>{_ratings(away, home, an, hn)}</td><td>{_factors(lg, away, home, an, hn)}</td></tr></table>"
    )


KEY = (
    "Team panels (display only, from Torvik game logs): off/def rtg = points scored/allowed per 100 possessions,"
    " season to date, raw; Adj O / D = Torvik's opponent-adjusted ratings. Four factors pool every game: eFG%,"
    " TOV% = turnovers per possession, OREB% = share of own misses rebounded, FT rate = FTA/FGA; each offense sits"
    " beside the defense it meets tonight. In ratings, grey # = rank among D-I teams (1 = best); tonight's venue shaded."
    " Four factors (all games, not opponent-adjusted) are z-scores: standard deviations better (+) or worse (−)"
    " than the D-I average for that unit, raw rate in grey (higher eFG%, OREB%, FT rate and lower TOV% are good"
    " for an offense; the reverse for a defense). Bold = the edge: tonight's-venue net rating (raw), and in each"
    " offense-vs-defense pair the higher z (none when within 0.25)."
    " Unit edge: Adj O's margin above the D-I average vs Adj D's margin below it, in points per 100"
    " ('even' within 1 pt). Early-season numbers rest on few games, so treat them as noisy."
)


def build_html(
    day: Date,
    rows: Sequence[ledger.Row],
    teams: Mapping[str, tuple[str, str]],
    stats: Mapping[str, TeamStats],
    *,
    title: str = "",
    injuries: Sequence[Injury] = (),
    injuries_source: str = "",
    moves: Mapping[str, Sequence[Move]] | None = None,
    podcast: PodcastView | None = None,
    tips: Mapping[str, str] | None = None,
    torvik_teams: Iterable[str] = (),
    players: Sequence[PlayerImpact] = (),
) -> str:
    """``teams`` maps event_id -> (home, away) as named by the Odds API; ``tips`` maps
    event_id -> tip (UTC) for games the card did not price. Only games tipping on ``day``
    (US Eastern) print, in tip order; a game with no known tip is left off.

    ``torvik_teams`` is every D-I team Torvik lists. Names are matched against it as well as
    ``stats`` so a team with no D-I game logged yet shows blank, not a school whose name it
    contains ("Missouri St Bears" is not Missouri).

    ``podcast`` adds the shows' bets under each game and their records at the back.
    """
    names = sorted(set(stats) | set(torvik_teams))
    lg = league(stats)
    by_team, unique, impact_teams = (
        player_impact.index_players(players) if players else ({}, {}, ())
    )
    listed = [(match_team(i.team, names), i) for i in injuries]
    unmatched = sorted({i.team for t, i in listed if t is None})
    by_event: dict[str, list[ledger.Row]] = defaultdict(list)
    for r in rows:
        by_event[r.event_id].append(r)
    buys = sum(1 for r in rows if r.is_buy and r.status == "live")
    blocks = []
    order: list[str] = []
    tip_of = {**(tips or {}), **{e: rs[0].tip_utc for e, rs in by_event.items()}}
    todays = [e for e in set(by_event) | set(teams) if slate_date_of(tip_of.get(e, "")) == day.isoformat()]
    for eid in sorted(todays, key=lambda e: (_utc(tip_of[e]), e)):
        home_name, away_name = teams.get(eid, ("", ""))
        if not home_name:
            continue
        ma, mh = (match_team(n, names) for n in (away_name, home_name))
        away, home = (stats.get(m or "") for m in (ma, mh))
        an, hn = (m or n.split()[0] for m, n in ((ma, away_name), (mh, home_name)))
        tip = _tip(tip_of[eid])
        order.append(f"{away_name} @ {home_name}")
        blocks.append(
            f"<div class='game'><div class='gh'>{html.escape(away_name)} at {html.escape(home_name)} "
            f"<span>{tip} · {an} {_rest(away, day)}, {hn} {_rest(home, day)}</span></div>"
            f"{_board(by_event[eid])}"
            f"{podcast_game_block(podcast, f'{away_name} @ {home_name}')}"
            f"<p class='ctx'><b>Line movement</b> — {_movement((moves or {}).get(eid, ()), an, hn)}</p>"
            f"{team_panel(away, home, an, hn, lg)}"
            f"<p class='ctx'><b>Unit edge</b> — {html.escape(unit_edge(lg, away, home, an, hn))}"
            f"<br>{html.escape(unit_edge(lg, home, away, hn, an))}</p>"
            f"<p class='ctx'><b>Rest</b> — {html.escape(rest_edge(away, home, day, an, hn))}</p>"
            f"<p class='ctx'><b>Injuries</b> {html.escape(injuries_source)}— "
            f"{html.escape(_injuries(listed, away.team if away else None, an, by_team=by_team, unique=unique, team_names=impact_teams))} · "
            f"{html.escape(_injuries(listed, home.team if home else None, hn, by_team=by_team, unique=unique, team_names=impact_teams))}</p></div>"
        )
    return (
        f"<html><head><meta charset='utf-8'><style>{_STYLE}{PODCAST_CSS if podcast else ''}</style></head><body>"
        f"<h1>CBB card — {day.isoformat()}</h1><p class='sub'>{html.escape(title)} {buys} live buy(s) · "
        f"{len(blocks)} games · paper only</p><p class='note'>{KEY}{_unmatched(unmatched)}</p>{''.join(blocks)}"
        f"{podcast_records_block(podcast, order)}</body></html>"
    )


def _unmatched(teams: Sequence[str]) -> str:
    if not teams:
        return ""
    return html.escape(
        f" Injury-list schools not matched to a Torvik team (not shown): {', '.join(teams)}."
    )


def render_pdf(html_body: str) -> bytes:
    from weasyprint import HTML

    return bytes(HTML(string=html_body).write_pdf())


__all__ = ["build_html", "render_pdf", "team_panel"]
