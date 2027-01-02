"""The reader-facing slate article (HTML/PDF) and its audio narration (MP3).

Built entirely from the persisted :class:`~cfb_engine.recommendations.Recommendation`
list -- it never re-runs the simulation. For each game it tells the projection
story (expected margin and total, the favorite, the market's number vs the
model's) and lists the buys in bold; a slate-wide "best bets" block gathers
every Strong/Moderate play strongest-first, and a separate block lists the
graded-only "line agrees" totals (:mod:`cfb_engine.market.lineagree`).

This is a model preview, not betting advice.
"""

from __future__ import annotations

import logging
from datetime import date as Date
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

from cfb_engine.audit.probation import Probation
from cfb_engine.audit.watchlist import AltRead, Watchlist
from cfb_engine.market import lineagree, lowtotal, strongest, unitranks
from cfb_engine.market.keys import side_of
from cfb_engine.market.ordering import order_buys, order_recs
from cfb_engine.market.tiers import Tier
from cfb_engine.output.brief import GameBrief, TeamBrief
from cfb_engine.output.podcast import CSS as POD_CSS
from cfb_engine.output.podcast import PodcastView, game_block, records_block
from cfb_engine.output.render import to_mp3, to_pdf
from cfb_engine.recommendations import Recommendation

logger = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")


def _kickoff(recs: list[Recommendation]) -> datetime | None:
    stamp = recs[0].kickoff_utc
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(EASTERN)
    except ValueError:
        return None


def _kick_label(recs: list[Recommendation]) -> str:
    dt = _kickoff(recs)
    if dt is None:
        return ""
    return dt.strftime("%-I:%M %p ET")


def _kick_prefix(r: Recommendation) -> str:
    label = _kick_label([r])
    return f"{label} · " if label else ""


def _slate_order(groups: dict[str, list[Recommendation]]) -> list[list[Recommendation]]:
    """Games early to late; a game with no kickoff stamp sorts after the rest."""

    def order(g: list[Recommendation]) -> tuple[bool, float, str]:
        dt = _kickoff(g)
        return dt is None, dt.timestamp() if dt else 0.0, g[0].matchup

    return sorted(groups.values(), key=order)


def _spread(x: float | None) -> str:
    if x is None:
        return ""
    return f"{x:+g}" if x else "pk"


def _move(open_: str, now: str) -> str:
    if not open_ or open_ == now:
        return f"{now} <span class='muted'>(unmoved)</span>" if open_ else now
    return f"{open_} → <b>{now}</b>"


def _movement_line(recs: list[Recommendation]) -> str:
    """Where each market opened (first board the engine saw) beside where it sits now."""
    bits: list[str] = []
    mls = [r for r in recs if r.market == "game_ml" and r.market_american is not None]
    if mls:
        fav = min(mls, key=lambda r: r.market_american or 0)
        bits.append(
            f"ML {escape(side_of(fav.selection))} {_move(_odds(fav.open_american), _odds(fav.market_american))}"
        )
    ats = _home_side(recs, "game_ats")
    if ats is not None and ats.line is not None:
        bits.append(
            f"Spread {escape(side_of(ats.selection))} {_move(_spread(ats.open_line), _spread(ats.line))}"
        )
    tot = _home_side(recs, "game_total")
    if tot is not None and tot.line is not None:
        bits.append(
            f"Total {_move('' if tot.open_line is None else f'{tot.open_line:g}', f'{tot.line:g}')}"
        )
    if not bits or all(r.open_line is None and r.open_american is None for r in recs):
        return ""
    return f"<p class='mkt'><b>Line movement</b> (open → now): {' &nbsp;|&nbsp; '.join(bits)}</p>"


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _odds(x: float | None) -> str:
    if x is None:
        return ""
    o = round(x)
    return f"+{o}" if o > 0 else str(o)


def _by_game(recs: list[Recommendation]) -> dict[str, list[Recommendation]]:
    out: dict[str, list[Recommendation]] = {}
    for r in recs:
        out.setdefault(r.game_id, []).append(r)
    return out


def _game_shape(recs: list[Recommendation]) -> tuple[str, str, str]:
    """(matchup, headline, description) for a game's recommendation group."""
    r = recs[0]
    matchup = r.matchup
    margin = r.exp_margin or 0.0
    total = r.exp_total or 0.0
    fav = r.home_abbrev if margin >= 0 else r.away_abbrev
    if total >= 58:
        env = "Shootout"
    elif total <= 45:
        env = "Rock fight"
    else:
        env = "Average-scoring"
    if abs(margin) >= 17:
        shape = "blowout-leaning"
    elif abs(margin) <= 4:
        shape = "coin-flip"
    else:
        shape = "one-score"
    headline = f"{env}, {shape}"
    desc = f"Model projects ~{total:.0f} total points and a {abs(margin):.1f}-point lean to {fav}."
    return matchup, headline, desc


def _ml_line(recs: list[Recommendation]) -> str:
    mls = [r for r in recs if r.market == "game_ml"]
    if not mls:
        return ""
    fav = min(mls, key=lambda r: r.market_american if r.market_american is not None else 1e9)
    return (
        f"<div class='ml'>Moneyline: <b>{fav.selection}</b> — market implies "
        f"<b>{_pct(fav.fair_prob)}</b>, model says <b>{_pct(fav.model_prob)}</b>, "
        f"edge <span class='{'pos' if (fav.edge or 0) >= 0 else 'neg'}'>{_pct(fav.edge)}</span>.</div>"
    )


def _best_bets(recs: list[Recommendation]) -> list[Recommendation]:
    return order_buys(recs)


ELITE_DEF_NOTE = (
    "<i>Italic</i> = a moneyline on a team with a top-25 defense, run defense or pass "
    "defense the opponent lacks, priced +110 or longer or −300 or shorter. Those sides lost "
    "on the 2026 ledger; the bet stands, and a skip screen is graded on it."
)


def _elite_defense(r: Recommendation, units: unitranks.UnitRanks | None) -> bool:
    """A buy the ``ml_refuse_top25_defense_price_ends`` candidate screen would skip."""
    if not units or r.tier == Tier.PASS:
        return False
    stamped = unitranks.stamp(r.market, r.selection, r.matchup, units)
    if stamped is None:
        return False
    return unitranks.elite_defense_price_end(r.market, r.market_american, *stamped)


RUSH_OFF_ATS_NOTE = (
    "<b>Top-25 Rush ATS</b> = promoted rule (<code>rush_off_top25_ats</code>): "
    "the backed spread side ranks top-25 in rushing offense PPA against an opponent outside it."
)


def _rush_off_ats(b: Recommendation, units: unitranks.UnitRanks | None) -> bool:
    """Whether ``b`` is a live ATS buy backed by the promoted ``rush_off_top25_ats`` rule."""
    if b.market != "game_ats" or b.tier == Tier.PASS:
        return False
    if any(unitranks.RUSH_OFF_ATS_RULE in reason for reason in b.reasons):
        return True
    return bool(units) and unitranks.rush_off_ats(b.market, b.selection, b.matchup, units)


def _rush_off_tag(b: Recommendation, units: unitranks.UnitRanks | None) -> str:
    if not _rush_off_ats(b, units):
        return ""
    return " <span class='novig'>&middot; Top-25 Rush ATS</span>"


def _rush_off_note(buys: list[Recommendation], units: unitranks.UnitRanks | None) -> str:
    return (
        f"<p class='elitenote'>{RUSH_OFF_ATS_NOTE}</p>"
        if any(_rush_off_ats(b, units) for b in buys)
        else ""
    )


def _bet_label(b: Recommendation, units: unitranks.UnitRanks | None) -> str:
    label = f"{b.selection} ({_odds(b.market_american)})"
    bold = f"<b><i>{label}</i></b>" if _elite_defense(b, units) else f"<b>{label}</b>"
    return bold + _rush_off_tag(b, units) + _pos_clv_tag(b) + _novig_tag(b)


POS_CLV_NOTE = (
    "<b>+CLV</b> = the market has already moved toward this side since the opener/first board "
    "(or the book price beats devigged consensus). Display only — all engine bets still publish."
)


def _pos_clv_tag(b: Recommendation) -> str:
    if not b.pos_clv_play:
        return ""
    move = b.pre_bet_move
    detail = f" ({move * 100:+.1f} pts)" if move is not None and move > 0.0 else ""
    return f" <span class='novig'>&middot; +CLV{detail}</span>"


def _pos_clv_note(buys: list[Recommendation]) -> str:
    return f"<p class='elitenote'>{POS_CLV_NOTE}</p>" if any(b.pos_clv_play for b in buys) else ""


NOVIG_NOTE = (
    "<b>Novig ✓</b> = Novig's number and price are at least as good as the book's: "
    "place this one on Novig. Novig is shown for reference otherwise; the stake is unchanged."
)


def _novig_tag(b: Recommendation) -> str:
    quote = b.novig_quote()
    if not quote:
        return ""
    if b.novig_at_least_as_good:
        return f" <span class='novig'>&middot; Novig {escape(quote)} ✓</span>"
    return f" <span class='novigx'>&middot; Novig {escape(quote)}</span>"


def _novig_note(buys: list[Recommendation]) -> str:
    return (
        f"<p class='elitenote'>{NOVIG_NOTE}</p>"
        if any(b.novig_american is not None for b in buys)
        else ""
    )


def _li(b: Recommendation) -> str:
    return "<li class='strongest'>" if b.strongest else "<li>"


def _strongest_note(buys: list[Recommendation]) -> str:
    return (
        f"<p class='elitenote'>{strongest.CARD_NOTE}</p>" if any(b.strongest for b in buys) else ""
    )


def _elite_note(buys: list[Recommendation], units: unitranks.UnitRanks | None) -> str:
    return (
        f"<p class='elitenote'>{ELITE_DEF_NOTE}</p>"
        if any(_elite_defense(b, units) for b in buys)
        else ""
    )


def _game_best_block(recs: list[Recommendation], units: unitranks.UnitRanks | None = None) -> str:
    buys = _best_bets(recs)
    if not buys:
        return "<p class='bets'><b>Best bets:</b> none clear the buy threshold — model passes.</p>"
    items = "".join(
        f"{_li(b)}{_bet_label(b, units)} — {b.display_category}, "
        f"model {b.model_prob * 100:.0f}%, edge {(b.edge or 0.0) * 100:+.1f}% · <i>{b.tier.value}</i></li>"
        for b in buys
    )
    return (
        f"<p class='bets'><b>Best bets</b></p><ul class='bets'>{items}</ul>"
        f"{_rush_off_note(buys, units)}{_elite_note(buys, units)}{_strongest_note(buys)}"
        f"{_pos_clv_note(buys)}{_novig_note(buys)}"
    )


def _home_side(recs: list[Recommendation], market: str) -> Recommendation | None:
    rows = [r for r in recs if r.market == market]
    for r in rows:
        if r.team_side == "home" or r.side == "over":
            return r
    return rows[0] if rows else None


def _market_line(recs: list[Recommendation]) -> str:
    """The market's no-vig probabilities beside the model's, one italic line."""
    bits: list[str] = []
    ml = _home_side(recs, "game_ml")
    if ml is not None:
        bits.append(
            f"ML {escape(ml.selection)} market {_pct(ml.fair_prob)} · model {_pct(ml.model_prob)}"
        )
    ats = _home_side(recs, "game_ats")
    if ats is not None:
        bits.append(
            f"ATS {escape(ats.selection)} market {_pct(ats.fair_prob)} · model {_pct(ats.model_prob)}"
        )
    tot = _home_side(recs, "game_total")
    if tot is not None:
        bits.append(
            f"Total {escape(tot.selection)} market {_pct(tot.fair_prob)} · model {_pct(tot.model_prob)}"
        )
    if not bits:
        return ""
    return f"<p class='mkt'><i>{' &nbsp;|&nbsp; '.join(bits)}</i></p>"


def _rank(n: int | None) -> str:
    return "—" if n is None else f"#{n}"


def _rating(x: float | None, rank: int | None) -> str:
    if x is None:
        return "—"
    return f"{x:+.1f} <span class='rk'>{_rank(rank)}</span>"


def _team_row(t: TeamBrief, *, ats: bool) -> str:
    name = escape(t.name)
    if t.poll_rank is not None:
        name = f"<span class='ap'>No. {t.poll_rank}</span> {name}"
    form = t.record
    if t.streak:
        form += f" <span class='streak'>{t.streak}</span>"
    other = (
        " / ".join(
            s
            for s in (
                f"TR {_rank(t.tr_rank)}" if t.tr_rank is not None else "",
                f"FPI {_rank(t.fpi_rank)}" if t.fpi_rank is not None else "",
            )
            if s
        )
        or "—"
    )
    sp = _rank(t.sp_rank) if t.rated else "<span class='muted'>unrated</span>"
    if t.rated and t.sp_rating is not None:
        sp += f" <span class='rk'>({t.sp_rating:+.1f})</span>"
    ats_cell = f"<td>{escape(t.ats or '—')}</td>" if ats else ""
    return (
        f"<tr><td class='tn'>{name}</td><td>{form}</td><td>{sp}</td>"
        f"<td>{_rating(t.off_rating, t.off_rank)}</td><td>{_rating(t.def_rating, t.def_rank)}</td>"
        f"<td>{other}</td>{ats_cell}</tr>"
    )


def _team_table(b: GameBrief) -> str:
    ats = bool(b.away.ats or b.home.ats)
    return (
        "<table class='teams'><thead><tr><th></th><th>Record</th><th>SP+</th>"
        f"<th>Offense</th><th>Defense</th><th>Other ranks</th>{'<th>ATS</th>' if ats else ''}</tr></thead><tbody>"
        f"{_team_row(b.away, ats=ats)}{_team_row(b.home, ats=ats)}</tbody></table>"
    )


def _players_line(b: GameBrief) -> str:
    parts = []
    for t in (b.away, b.home):
        names = t.leaders or t.key_players
        if names:
            parts.append(f"<b>{escape(t.name)}</b>: {escape('; '.join(names[:3]))}")
    if not parts:
        return ""
    src = (
        "ESPN leaders"
        if (b.away.leaders or b.home.leaders)
        else "season PPA, garbage time excluded"
    )
    return f"<p class='ctx'><b>Who matters</b> <span class='muted'>({src})</span> — {' · '.join(parts)}</p>"


def _out_line(b: GameBrief) -> str:
    parts = [
        f"<b>{escape(t.name)}</b>: {escape(', '.join(t.out))}" for t in (b.away, b.home) if t.out
    ]
    if not parts:
        return ""
    return (
        "<p class='ctx'><b>Out</b> <span class='muted'>(RotoWire designations; role from this "
        f"season's snaps/tackles)</span> — {' · '.join(parts)}</p>"
    )


def _watch_line(b: GameBrief) -> str:
    parts = [
        f"<b>{escape(t.name)}</b>: {escape('; '.join(t.watch))}"
        for t in (b.away, b.home)
        if t.watch
    ]
    if not parts:
        return ""
    return (
        "<p class='ctx'><b>Player watch</b> <span class='muted'>(Heisman best price, Tankathon "
        f"big board)</span> — {' · '.join(parts)}</p>"
    )


_UNIT_GAP = 25  # rank gap before a unit matchup is called an edge


def _grade(rank: int) -> str:
    if rank <= 15:
        return "elite"
    if rank <= 40:
        return "good"
    if rank <= 90:
        return "middling"
    return "poor"


def _poss(name: str) -> str:
    return name + ("'" if name.endswith("s") else "'s")


def _an(word: str) -> str:
    return ("an " if word[0] in "aeiou" else "a ") + word


def _unit_sentences(b: GameBrief) -> list[str]:
    """Each offense's run and pass game against the other side's defense, then the pass rush."""
    out: list[str] = []
    for off, dfn in ((b.away, b.home), (b.home, b.away)):
        for label, o_key, d_key in (
            ("pass", "pass_off", "pass_def"),
            ("run", "rush_off", "run_def"),
        ):
            o, d = off.units.get(o_key), dfn.units.get(d_key)
            if o is None or d is None:
                continue
            gap = d - o
            if gap >= _UNIT_GAP:
                verdict = f"edge {off.name}"
            elif gap <= -_UNIT_GAP:
                verdict = f"edge {dfn.name}"
            else:
                verdict = "even"
            out.append(
                f"{_poss(off.name)} {_grade(o)} {label} offense (#{o}) meets {_an(_grade(d))} "
                f"{dfn.name} {label} defense (#{d}) — {verdict}"
            )
    rush = [f"{t.name} #{t.units['pass_rush']}" for t in (b.away, b.home) if "pass_rush" in t.units]
    if rush:
        out.append("Pass rush (front-seven havoc + sacks): " + ", ".join(rush))
    return out


def _units_line(b: GameBrief) -> str:
    sentences = _unit_sentences(b)
    if not sentences:
        return ""
    return (
        "<p class='ctx'><b>Unit matchups</b> <span class='muted'>(CFBD PPA/play by play type, "
        f"FBS rank, garbage time excluded)</span> — {escape('. '.join(sentences))}.</p>"
    )


def _unit_edge(b: GameBrief) -> str | None:
    """The single widest unit mismatch, for the take and the narration."""
    best: tuple[int, str] | None = None
    for off, dfn in ((b.away, b.home), (b.home, b.away)):
        for label, short, o_key, d_key in (
            ("passing", "pass", "pass_off", "pass_def"),
            ("running", "run", "rush_off", "run_def"),
        ):
            o, d = off.units.get(o_key), dfn.units.get(d_key)
            if o is None or d is None:
                continue
            gap = d - o
            if abs(gap) < _UNIT_GAP or (best is not None and abs(gap) <= best[0]):
                continue
            if gap > 0:
                text = f"{_poss(off.name)} {label} game (#{o}) against a {dfn.name} {short} defense ranked #{d}"
            else:
                text = f"{_poss(dfn.name)} #{d} {short} defense against {_poss(off.name)} #{o} {label} game"
            best = (abs(gap), text)
    return best[1] if best else None


def _venue_line(b: GameBrief) -> str:
    bits: list[str] = []
    where = escape(b.venue) if b.venue else None
    if where and b.city:
        where += f", {escape(b.city)}"
    if where:
        if b.grass is True:
            where += " (grass)"
        elif b.grass is False:
            where += " (turf)"
        bits.append(where)
    if b.neutral_site:
        bits.append("neutral site — no home-field charge")
    elif b.hfa_pts is not None:
        src = "VSiN venue table" if b.hfa_listed else "flat league value"
        bits.append(f"home edge priced at <b>{b.hfa_pts:.1f} pts</b> ({src})")
    if b.dome:
        bits.append("indoors")
    else:
        wx = []
        if b.temperature_f is not None:
            wx.append(f"{b.temperature_f:.0f}°F")
        if b.wind_mph is not None:
            wx.append(f"wind {b.wind_mph:.0f} mph")
        elif b.gust_mph is not None:
            wx.append(f"gusts to {b.gust_mph:.0f} mph")
        if b.precipitation is not None and b.precipitation > 0:
            wx.append(f'{b.precipitation:.2f}" rain expected')
        elif b.precip_pct is not None:
            wx.append(f"{b.precip_pct:.0f}% rain chance")
        if wx:
            bits.append("kickoff forecast " + ", ".join(wx))
    if b.rest_home is not None and b.rest_away is not None and b.rest_home != b.rest_away:
        bits.append(f"rest {b.rest_home}d home vs {b.rest_away}d away")
    if b.conference_game:
        bits.append("conference game")
    if not bits:
        return ""
    return f"<p class='ctx'><b>Venue &amp; weather</b> — {'; '.join(bits)}.</p>"


def _story_line(b: GameBrief) -> str:
    if not b.headline and not b.story and not b.tags:
        return ""
    chips = "".join(f"<span class='chip'>{escape(t)}</span>" for t in b.tags)
    text = escape(b.headline or "")
    if b.story:
        text = f"<b>{text}</b> {escape(b.story)}" if text else escape(b.story)
    return f"<p class='story'>{chips}{text} <span class='muted'>— ESPN/AP preview</span></p>"


def _sharp_line(recs: list[Recommendation]) -> str:
    rows = [r for r in recs if r.sharp_div is not None and r.market in ("game_ats", "game_ml")]
    if not rows:
        return ""
    r = max(rows, key=lambda x: abs(x.sharp_div or 0.0))
    div = r.sharp_div or 0.0
    if abs(div) < 5:
        return ""
    lean = "money is heavier than tickets" if div > 0 else "tickets are heavier than money"
    return (
        f"<p class='ctx'><b>VSiN splits</b> — on {escape(r.selection)} the {lean} "
        f"({div:+.0f} pts handle minus tickets); <span class='muted'>recorded, priced only on the moneyline</span>.</p>"
    )


def _take(b: GameBrief, recs: list[Recommendation]) -> str:
    """The casual read, sentence by sentence, each one only if the data is there."""
    r = recs[0]
    margin = r.exp_margin or 0.0
    fav, dog = (b.home, b.away) if margin >= 0 else (b.away, b.home)
    parts: list[str] = []

    def tag(t: TeamBrief) -> str:
        s = f"{t.name} ({t.record}"
        if t.streak and t.wins + t.losses > 0:
            s += f", {t.streak}"
        if t.rated:
            s += f", SP+ {_rank(t.sp_rank)}"
        return s + ")"

    where = f"in {b.city.split(',')[0]}" if b.city else "on the road"
    if b.neutral_site:
        where = "at a neutral site"
    parts.append(f"{tag(b.away)} visits {tag(b.home)} {where}.")
    if b.away.last or b.home.last:
        lasts = [f"{t.name} {t.last}" for t in (b.away, b.home) if t.last]
        parts.append("Last time out: " + "; ".join(lasts) + ".")
    if fav.off_rank is not None and dog.def_rank is not None:
        parts.append(
            f"The matchup to watch is {fav.name}'s {_ordinal(fav.off_rank)}-ranked offense "
            f"against a {dog.name} defense SP+ has {_ordinal(dog.def_rank)}"
            + (" — a mismatch on paper." if fav.off_rank + 30 < dog.def_rank else ".")
        )
    elif not fav.rated or not dog.rated:
        unr = [t.name for t in (fav, dog) if not t.rated]
        parts.append(
            f"SP+ does not rate {' or '.join(unr)} (FCS), so the model leans on the market's number "
            "more than usual here."
        )
    edge = _unit_edge(b)
    if edge:
        parts.append(f"The widest unit mismatch is {edge}.")
    outs = [f"{t.name} is without {', '.join(t.out[:3])}" for t in (b.away, b.home) if t.out]
    if outs:
        parts.append("Injuries: " + "; ".join(outs) + ".")
    parts.append(
        f"Our sim has {fav.name} by {abs(margin):.1f} with about {r.exp_total or 0:.0f} total points"
        + (
            f"; ESPN's FPI gives the home side {b.fpi_home:.0f}%."
            if b.fpi_home is not None
            else "."
        )
    )
    ml = _home_side(recs, "game_ml")
    if ml is not None and ml.fair_prob is not None:
        gap = (ml.model_prob - ml.fair_prob) * 100
        if gap >= 3:
            parts.append(f"We like {ml.selection} more than the market does ({gap:+.1f} pts).")
        elif gap <= -3:
            parts.append(
                f"The market is higher on {ml.selection} than we are ({gap:+.1f} pts), so no moneyline play."
            )
        else:
            parts.append("Model and market are within a few points on the moneyline.")
    return f"<p class='take'>{escape(' '.join(parts))}</p>"


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _game_section(
    recs: list[Recommendation],
    podcast: PodcastView | None = None,
    units: unitranks.UnitRanks | None = None,
) -> str:
    matchup, headline, desc = _game_shape(recs)
    when = _kick_label(recs)
    kick = f" <span class='kick'>{when}</span>" if when else ""
    b = recs[0].brief
    context = ""
    if b is not None:
        context = (
            f"{_team_table(b)}{_take(b, recs)}{_story_line(b)}{_units_line(b)}{_players_line(b)}"
            f"{_watch_line(b)}{_out_line(b)}{_venue_line(b)}{_sharp_line(recs)}"
        )
    return (
        f"<div class='game'><h2>{escape(matchup)}{kick}</h2>"
        f"{_market_line(recs)}{_movement_line(recs)}"
        f"<div class='shape'><span class='tag'>{headline}</span> {desc}</div>"
        f"{context}"
        f"{game_block(podcast, matchup)}"
        f"{_ml_line(recs)}"
        f"{_game_best_block(recs, units)}</div>"
    )


def _by_kickoff(buys: list[Recommendation]) -> list[Recommendation]:
    """Early to late, strongest first within a game; no kickoff stamp sorts last."""

    def order(rb: tuple[int, Recommendation]) -> tuple[bool, float, int]:
        dt = _kickoff([rb[1]])
        return dt is None, dt.timestamp() if dt else 0.0, rb[0]

    return [b for _, b in sorted(enumerate(buys), key=order)]


def _slate_best_block(recs: list[Recommendation], units: unitranks.UnitRanks | None = None) -> str:
    buys = _by_kickoff(_best_bets(recs))
    if not buys:
        return (
            "<div class='slatebets'><h2>Slate best bets</h2>"
            "<p>The model passes the entire board today.</p></div>"
        )
    items = "".join(
        f"{_li(b)}{_kick_prefix(b)}{_bet_label(b, units)} — {b.display_category} "
        f"({b.matchup}), model {b.model_prob * 100:.0f}%, edge {(b.edge or 0.0) * 100:+.1f}% "
        f"· <i>{b.tier.value}</i></li>"
        for b in buys
    )
    return (
        "<div class='slatebets'><h2>Slate best bets</h2>"
        f"<p class='sbnote'>{len(buys)} plays clear the buy threshold, by kickoff:</p>"
        f"<ul class='bets big'>{items}</ul>{_rush_off_note(buys, units)}{_elite_note(buys, units)}"
        f"{_strongest_note(buys)}{_pos_clv_note(buys)}{_novig_note(buys)}</div>"
    )


def _shadow_watch_block(recs: list[Recommendation]) -> str:
    """Passes the near-market shadow price would buy; empty on cards priced without it."""
    if all(r.shadow_prob is None for r in recs):
        return ""
    picks = sorted((r for r in recs if r.shadow_watch), key=lambda r: r.kickoff_utc or "")
    if picks:
        items = "".join(
            f"<li>{_kick_prefix(r)}<b>{escape(r.selection)} ({_odds(r.market_american)})</b> "
            f"&mdash; {r.display_category} ({escape(r.matchup)}), shadow model "
            f"{(r.shadow_prob or 0.0) * 100:.1f}% vs market {(r.fair_prob or 0.0) * 100:.1f}%, "
            f"engine {r.model_prob * 100:.1f}%</li>"
            for r in picks
        )
        body = f"<ul class='bets'>{items}</ul>"
    else:
        body = "<p>No pass clears the gates at the near-market price today.</p>"
    return (
        f"<div class='lineagree'><h2>{strongest.WATCH_LABEL}</h2>"
        f"<p class='sbnote'>{strongest.WATCH_NOTE}</p>{body}</div>"
    )


def _line_agrees_block(recs: list[Recommendation], record: Probation | None) -> str:
    picks = sorted((r for r in recs if r.line_agrees), key=_line_agrees_order)
    if record is None:
        tally = "No graded record yet."
    else:
        tally = (
            f"Graded so far: {record.n} games, {record.roi * 100:+.1f}% ROI "
            f"(se {record.se * 100:.1f}), {record.status} &mdash; it needs 100 games, "
            "more than one standard error above zero and both halves positive before it "
            "can become a bet."
        )
    if picks:
        items = "".join(
            f"<li><b>{escape(r.selection)} ({_odds(r.market_american)})</b> &mdash; "
            f"{escape(r.matchup)}, model {r.model_prob * 100:.1f}% vs market "
            f"{(r.fair_prob or 0.0) * 100:.1f}%, {_opened(r)}market moved "
            f"{(r.pre_bet_move or 0.0) * 100:+.1f} pp our way</li>"
            for r in picks
        )
        body = f"<ul class='bets'>{items}</ul>"
    else:
        body = "<p>No total has moved toward the model's side yet today.</p>"
    return (
        f"<div class='lineagree'><h2>{lineagree.LABEL}</h2>"
        "<p class='sbnote'>Totals where the market has moved at least 1 pp (one point of "
        "no-vig probability, number and price together) toward the model's side since the "
        "opener. Tracked to test the rule; "
        f"these are not bets and carry no stake.</p>{body}<p class='sbnote'>{tally}</p></div>"
    )


def _low_total_block(recs: list[Recommendation], record: Probation | None) -> str:
    picks = [r for r in recs if r.low_total_under]
    if record is None:
        tally = "No graded record yet."
    else:
        tally = (
            f"Buys it would have skipped so far: {record.n}, {record.roi * 100:+.1f}% ROI "
            f"(se {record.se * 100:.1f}), {record.status} &mdash; it needs 100 graded buys, "
            "losing by more than a standard error in both halves, before it can refuse one."
        )
    if picks:
        items = "".join(
            f"<li><b>{escape(r.selection)} ({_odds(r.market_american)})</b> &mdash; "
            f"{escape(r.matchup)}, {r.tier.value}, model {r.model_prob * 100:.1f}% vs market "
            f"{(r.fair_prob or 0.0) * 100:.1f}%</li>"
            for r in sorted(picks, key=lambda r: r.kickoff_utc or "")
        )
        body = f"<ul class='bets'>{items}</ul>"
    else:
        body = "<p>No Under buy on a total below 50 today.</p>"
    return (
        f"<div class='lineagree'><h2>{lowtotal.LABEL}</h2>"
        f"<p class='sbnote'>Under buys on a total below {lowtotal.LINE_FLOOR:g} that this candidate "
        "screen would skip. The buys stand as priced; the screen is graded on them to see "
        f"whether skipping would have saved money.</p>{body}<p class='sbnote'>{tally}</p></div>"
    )


def _signed_pct(x: float) -> str:
    cls = "pos" if x > 0 else "neg" if x < 0 else ""
    return f"<span class='{cls}'>{x * 100:+.1f}%</span>"


def _alt_warning(watch: Watchlist) -> str:
    """Alternate lines to date: what buying down (fewer points, better price) did against taking more."""
    sold = [a for a in watch.alts if a.way == "sold"]
    if not sold:
        return ""

    def read(a: AltRead) -> str:
        return f"{a.kind} {a.wins}-{a.losses}-{a.pushes}, {_signed_pct(a.roi)} over {a.games} games"

    bought = "; ".join(read(a) for a in watch.alts if a.way == "bought")
    return (
        "<p class='sbnote'><b>Alternate lines: don't buy down.</b> Taking fewer points for a better price: "
        + "; ".join(read(a) for a in sold)
        + (f". Taking more points: {bought}" if bought else "")
        + ". Graded only, never bought; a cut needs ~150 games before it says anything.</p>"
    )


def _watching_block(watch: Watchlist | None) -> str:
    """Snapshot of every graded-only rule: its record so far and what it still needs."""
    if watch is None or not watch.rules:
        return ""
    head = (
        "<tr><th>Rule (graded only, not a bet)</th><th>N</th><th>ROI</th>"
        "<th>Older / newer</th><th>Status</th></tr>"
    )
    rows = ""
    group = ""
    for w in watch.rules:
        if w.kind != group:
            group = w.kind
            rows += f"<tr><td colspan='5' class='grp'>{escape(group)}s &mdash; want {escape(w.wants)}</td></tr>"
        rows += (
            f"<tr><td><b>{escape(w.what)}</b> <span class='rk'>{escape(w.name)}</span></td>"
            f"<td>{w.n}</td><td>{_signed_pct(w.roi)}</td>"
            f"<td>{_signed_pct(w.first_half)} / {_signed_pct(w.second_half)}</td>"
            f"<td>{escape(w.status)} <span class='rk'>{escape(w.needs)}</span></td></tr>"
        )
    shopped = [r for r in watch.shopping if r.n]
    if shopped:
        shop_html = (
            "<p class='sbnote'>Totals at other prices: "
            + "; ".join(
                f"{escape(r.label)} {r.wins}-{r.losses}-{r.pushes}, {r.roi * 100:+.1f}% (n={r.n})"
                for r in shopped
            )
            + ".</p>"
        )
    else:
        shop_html = (
            "<p class='sbnote'>Number shopping and Kalshi: no graded totals with a per-book "
            "capture yet.</p>"
        )
    return (
        "<div class='watch'><h2>What we're watching</h2>"
        f"{_alt_warning(watch)}"
        "<p class='sbnote'>Graded on the ledger, never staked. Each needs 100 graded rows, more "
        "than one standard error past zero and both halves agreeing before it can change the "
        f"card.</p><table class='watch'>{head}{rows}</table>{shop_html}</div>"
    )


def _opened(r: Recommendation) -> str:
    if r.open_line is None or r.line is None or r.open_line == r.line:
        return ""
    return f"opened {r.open_line:g}, "


def _line_agrees_order(r: Recommendation) -> tuple[str, float]:
    return (r.kickoff_utc or "", -(r.pre_bet_move or 0.0))


CSS = """
@page { size: A4; margin: 1.4cm 1.5cm 1.6cm; }
* { box-sizing: border-box; }
body{font-family:Georgia,'Times New Roman',serif;color:#1a1a1a;line-height:1.5;font-size:10.5pt;margin:0;}
.masthead{border-bottom:3px solid #16324f;padding-bottom:8px;margin-bottom:4px;}
.brand{font-size:12pt;letter-spacing:2px;color:#c8102e;font-weight:bold;text-transform:uppercase;}
.brand .pp{color:#16324f;}
h1{font-size:22pt;color:#16324f;margin:6px 0 2px;line-height:1.08;}
.sub{color:#6b7280;font-style:italic;font-size:10.5pt;margin:0 0 2px;}
.dateline{font-size:8.5pt;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-top:4px;}
h2{font-size:15pt;color:#16324f;border-bottom:1px solid #d7dbe0;padding-bottom:3px;margin:20px 0 6px;}
p{margin:6px 0;}
.lead{font-size:11pt;}
.game{page-break-inside:avoid;border-bottom:2px solid #eceef1;padding-bottom:10px;margin-bottom:6px;}
.shape{background:#eef2f6;border-left:4px solid #16324f;padding:6px 10px;margin:8px 0;font-size:9.8pt;}
.shape .tag{display:inline-block;background:#16324f;color:#fff;padding:1px 8px;border-radius:10px;font-size:8.4pt;font-family:'DejaVu Sans',sans-serif;margin-right:6px;}
.ml{font-size:10pt;margin:6px 0;}
.mkt{margin:-2px 0 4px;font-size:9.4pt;color:#4b5563;}
.kick{float:right;font-family:'DejaVu Sans',sans-serif;font-size:9pt;color:#6b7280;font-weight:normal;padding-top:4px;}
table.teams{width:100%;border-collapse:collapse;font-size:8.9pt;font-family:'DejaVu Sans',sans-serif;margin:6px 0 4px;}
table.teams th{text-align:left;font-weight:normal;color:#6b7280;border-bottom:1px solid #d7dbe0;padding:2px 6px;font-size:7.8pt;text-transform:uppercase;letter-spacing:.5px;}
table.teams td{padding:3px 6px;border-bottom:1px solid #eceef1;vertical-align:top;}
table.teams td.tn{font-weight:bold;color:#16324f;}
.rk{color:#6b7280;font-size:7.8pt;}.ap{color:#c8102e;font-weight:bold;}.streak{color:#16324f;font-weight:bold;}.muted{color:#6b7280;font-style:italic;font-size:8.6pt;}
.take{font-size:10.3pt;margin:6px 0;}
.ctx{font-size:9.2pt;margin:3px 0;color:#2b2f36;}
.story{font-size:9.4pt;margin:6px 0;background:#fbf7ec;border-left:3px solid #c8a951;padding:4px 8px;}
.chip{display:inline-block;background:#c8102e;color:#fff;padding:0 7px;border-radius:9px;font-size:7.6pt;font-family:'DejaVu Sans',sans-serif;margin-right:4px;text-transform:uppercase;letter-spacing:.4px;}
.pos{color:#2e7d32;font-weight:bold;}.neg{color:#b23b3b;font-weight:bold;}
p.bets{margin:10px 0 2px;font-size:11pt;color:#16324f;}
ul.bets{margin:2px 0 4px 0;font-size:10pt;}
ul.bets b{color:#111;}
.slatebets{page-break-inside:avoid;background:#0f2438;color:#f4f6f8;border-radius:6px;padding:12px 16px;margin:22px 0 8px;}
.slatebets h2{color:#ffd76a;border:none;margin:0 0 4px;}
.slatebets .sbnote{color:#c6ccd4;font-style:italic;font-size:9.4pt;margin:0 0 6px;}
.elitenote{color:#4b5563;font-size:8.4pt;margin:0 0 4px;}.slatebets .elitenote{color:#c6ccd4;}
ul.bets.big{font-size:10.5pt;}ul.bets.big b{color:#fff;}.slatebets i{color:#ffd76a;}
li.strongest{text-transform:uppercase;font-weight:900;letter-spacing:.3px;color:#111;}
.slatebets li.strongest{color:#fff;}
.novig{font-size:.85em;font-weight:bold;color:#0a7a3a;}
.slatebets .novig{color:#9be7b4;}
.novigx{font-size:.85em;color:#6b7280;}
.slatebets .novigx{color:#c9cdd3;}
.lineagree{page-break-inside:avoid;border:1px solid #9fb3c8;border-left:4px solid #1f4e79;background:#f3f7fb;border-radius:6px;padding:10px 14px;margin:14px 0 8px;}
.lineagree h2{border:none;margin:0 0 4px;color:#1f4e79;font-size:13pt;}
.watch{border:1px solid #9fb3c8;border-left:4px solid #1f4e79;background:#f3f7fb;border-radius:6px;padding:8px 12px;margin:12px 0 8px;}
.watch h2{border:none;margin:0 0 2px;color:#1f4e79;font-size:12pt;}
.watch .sbnote{color:#4b5563;font-style:italic;font-size:8.4pt;margin:2px 0 4px;}
table.watch{width:100%;border-collapse:collapse;font-size:7.6pt;font-family:'DejaVu Sans',sans-serif;}
table.watch th{text-align:left;font-weight:normal;color:#6b7280;border-bottom:1px solid #d7dbe0;padding:1px 4px;font-size:7pt;text-transform:uppercase;}
table.watch td{padding:1px 4px;border-bottom:1px solid #e6eaf0;vertical-align:top;}
table.watch td.grp{color:#1f4e79;font-weight:bold;padding-top:4px;}
.lineagree .sbnote{color:#4b5563;font-style:italic;font-size:9pt;margin:2px 0 4px;}
.fine{font-size:7.6pt;color:#9aa0a8;font-family:'DejaVu Sans',sans-serif;border-top:1px solid #e6e8ec;margin-top:16px;padding-top:6px;line-height:1.35;}
"""


def build_article(
    day: Date,
    recs: list[Recommendation],
    line_agrees_record: Probation | None = None,
    podcast: PodcastView | None = None,
    low_total_record: Probation | None = None,
    watching: Watchlist | None = None,
    units: unitranks.UnitRanks | None = None,
) -> tuple[str, str]:
    """Return ``(html, narration_text)`` for the slate."""
    groups = _by_game(recs)
    ordered_games = _slate_order(groups)
    nice = day.strftime("%A, %B %-d, %Y")
    n_bets = len(_best_bets(recs))
    masthead = (
        "<div class='masthead'>"
        "<div class='brand'><span class='pp'>Payoff</span> Pitch · Gridiron Slate</div>"
        "<h1>Today's Board</h1>"
        "<p class='sub'>Power ratings vs. the market — moneyline, spread, and totals.</p>"
        f"<div class='dateline'>Slate previewed · {nice}</div></div>"
    )
    lead = (
        f"Good morning — here's the {len(ordered_games)}-game college football board for "
        f"{nice.split(',')[0]}, listed by kickoff, early games first. For every matchup we project the expected margin and total "
        "from team power ratings, set the model's number next to the market's, and read the "
        f"edge across moneyline, spread, and total. The engine flagged <b>{n_bets}</b> best "
        "bets — in bold under each game and gathered at the bottom. Model preview, not betting advice."
    )
    body = _watching_block(watching)
    body += "".join(_game_section(g, podcast, units) for g in ordered_games)
    body += _slate_best_block(recs, units)
    body += _shadow_watch_block(recs)
    body += _line_agrees_block(recs, line_agrees_record)
    body += _low_total_block(recs, low_total_record)
    body += records_block(podcast, ordered_games)
    fine = (
        "<p class='fine'>Methodology: expected margin and total come from CFBD SP+ (and PFF, "
        "when supplied) adjusted offense/defense, blended toward the market and run through a "
        "Monte Carlo score simulation. Implied probability is the devig-free conversion of the "
        "best posted price; edge is model minus market. Model preview, not investment advice.</p>"
    )
    html = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}{POD_CSS}</style></head>"
        f"<body>{masthead}<p class='lead'>{lead}</p>{body}{fine}</body></html>"
    )
    return html, _narration(day, ordered_games, recs)


def _spoken_context(b: GameBrief) -> str:
    def say(t: TeamBrief) -> str:
        s = t.name
        if t.poll_rank is not None:
            s = f"number {t.poll_rank} {s}"
        if t.wins + t.losses > 0:
            s += f", {t.wins} and {t.losses}"
            if t.streak and int(t.streak[1:]) >= 2:
                s += f", {'won' if t.streak[0] == 'W' else 'lost'} {t.streak[1:]} straight"
        if t.rated:
            s += f", SP plus number {t.sp_rank}"
        return s

    out = f"{say(b.away)} at {say(b.home)}. "
    if b.tags:
        out += "Storyline: " + ", ".join(b.tags) + ". "
    edge = _unit_edge(b)
    if edge:
        out += f"Matchup to watch: {edge}. "
    outs = [
        f"{t.name} without {', '.join(_spoken_out(o) for o in t.out[:2])}"
        for t in (b.away, b.home)
        if t.out
    ]
    if outs:
        out += "Injuries: " + "; ".join(outs) + ". "
    stars = [_drop_pos(w.split(" — ", 1)[0]) for t in (b.away, b.home) for w in t.watch[:1]]
    if stars:
        out += "Names to know: " + " and ".join(stars) + ". "
    if not b.dome and b.precipitation and b.precipitation > 0:
        out += "Rain in the forecast. "
    elif not b.dome and b.wind_mph is not None and b.wind_mph >= 15:
        out += f"Windy, about {b.wind_mph:.0f} miles an hour. "
    return out


def _spoken_movement(recs: list[Recommendation]) -> str:
    """Only the numbers that actually moved since the open; silence otherwise."""
    bits: list[str] = []
    when = _kick_label(recs)
    if when:
        bits.append(f"Kickoff {when.replace(' ET', ' Eastern')}.")
    mls = [r for r in recs if r.market == "game_ml" and r.market_american is not None]
    if mls:
        fav = min(mls, key=lambda r: r.market_american or 0)
        if fav.open_american is not None and round(fav.open_american) != round(
            fav.market_american or 0
        ):
            bits.append(
                f"{side_of(fav.selection)} moneyline opened {_odds(fav.open_american)}, "
                f"now {_odds(fav.market_american)}."
            )
    tot = _home_side(recs, "game_total")
    if (
        tot is not None
        and tot.line is not None
        and tot.open_line is not None
        and tot.open_line != tot.line
    ):
        bits.append(f"The total opened {tot.open_line:g} and sits at {tot.line:g}.")
    return " ".join(bits) + " " if bits else ""


def _drop_pos(label: str) -> str:
    """``"WR Ny Carr"`` -> ``"Ny Carr"``; a label with no position prefix is unchanged."""
    head, _, rest = label.partition(" ")
    if rest and head.isupper() and len(head) <= 4:
        return rest
    return label


def _spoken_out(entry: str) -> str:
    """``"WR Ny Carr (starter)"`` -> ``"starter Ny Carr"``; no role -> the name alone."""
    name, _, role = entry.partition(" (")
    name = _drop_pos(name)
    return f"{role.rstrip(')')} {name}" if role else name


def _narration(day: Date, games: list[list[Recommendation]], recs: list[Recommendation]) -> str:
    nice = day.strftime("%A, %B %-d")
    parts = [
        f"What's up everybody, welcome into the Payoff Pitch Gridiron Slate for {nice}. "
        f"We've got {len(games)} games on the board, so let's run the card. "
    ]
    for group in games:
        matchup, headline, _ = _game_shape(group)
        r = group[0]
        fav = r.home_abbrev if (r.exp_margin or 0) >= 0 else r.away_abbrev
        parts.append(f"{matchup}. ")
        brief = r.brief
        if brief is not None:
            parts.append(_spoken_context(brief))
        parts.append(_spoken_movement(group))
        parts.append(
            f"The model likes a {headline.lower()} game, about "
            f"{r.exp_total or 0:.0f} points, leaning {fav}. "
        )
        buys = _best_bets(group)
        if buys:
            b = buys[0]
            parts.append(
                f"Best bet here: {b.selection} at {_odds(b.market_american)}, "
                f"{b.display_category}, model's got it at {b.model_prob * 100:.0f} percent. "
            )
        else:
            parts.append("No bet here, the model passes. ")
    strong = order_recs([r for r in recs if r.tier == Tier.STRONG])
    if strong:
        parts.append("Alright, the headline plays of the day. ")
        for b in strong[:5]:
            parts.append(f"{b.selection} at {_odds(b.market_american)}, {b.display_category}. ")
    parts.append(
        "That's the board. Bet the edges, skip the coin-flips, and we'll grade it all next week. "
        "Payoff Pitch, out."
    )
    return "".join(parts)


def generate_daily_card(
    recs: list[Recommendation],
    slate_date: Date,
    cfg,
    *,
    email: bool,
    to: str | None,
    extra_attachments: list[tuple[str, bytes]] | None = None,
    line_agrees_record: Probation | None = None,
    podcast: PodcastView | None = None,
    low_total_record: Probation | None = None,
    watching: Watchlist | None = None,
    units: unitranks.UnitRanks | None = None,
) -> dict[str, Path | None]:
    """Build the article PDF + MP3 and optionally email them with any extras."""
    out: dict[str, Path | None] = {"pdf": None, "mp3": None, "html": None}
    if not recs:
        logger.warning("no recommendations for %s; skipping card", slate_date)
        return out

    html, narr = build_article(
        slate_date, recs, line_agrees_record, podcast, low_total_record, watching, units
    )
    iso = slate_date.isoformat()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    html_path = cfg.output_dir / f"cfb_slate_{iso}.html"
    html_path.write_text(html)
    out["html"] = html_path

    attachments: list[tuple[str, bytes]] = list(extra_attachments or [])
    try:
        pdf_bytes = to_pdf(html)
        pdf_path = cfg.output_dir / f"PayoffPitch_CFB_Slate_{iso}.pdf"
        pdf_path.write_bytes(pdf_bytes)
        out["pdf"] = pdf_path
        attachments.insert(0, (pdf_path.name, pdf_bytes))
    except Exception as exc:  # noqa: BLE001
        logger.warning("slate article PDF not written: %s", exc)

    try:
        mp3_path = cfg.output_dir / f"PayoffPitch_CFB_Slate_{iso}.mp3"
        mp3_bytes = to_mp3(narr, mp3_path)
        out["mp3"] = mp3_path
        attachments.append((mp3_path.name, mp3_bytes))
    except Exception as exc:  # noqa: BLE001
        logger.warning("slate article MP3 not written: %s", exc)

    print("CFB slate article -> " + ", ".join(str(p) for p in (out["pdf"], out["mp3"]) if p))

    if email and attachments:
        from cfb_engine.output.email import EmailNotConfigured, send_card_email

        body_html = (
            "<div style='font-family:Georgia,serif;color:#1a1a1a;max-width:640px'>"
            "<h2 style='color:#16324f'>Payoff Pitch — CFB Slate</h2>"
            f"<p>Your college football card for <b>{slate_date.strftime('%A, %B %-d, %Y')}</b> "
            "is attached:</p>"
            "<ul><li><b>Excel bet sheet</b> — every priced moneyline, spread, and total.</li>"
            "<li><b>Slate article (PDF)</b> — per-game projection, edge, and best bets.</li>"
            "<li><b>Audio narration (MP3)</b> — the same read, sportscaster style.</li></ul>"
            "<p style='color:#6b7280;font-size:13px'>Model preview, not investment advice.</p></div>"
        )
        try:
            recipient = send_card_email(
                cfg,
                subject=f"Payoff Pitch — CFB Slate ({iso})",
                html_body=body_html,
                text_body="Your Payoff Pitch college-football slate (Excel + PDF + audio) is attached.",
                to=to,
                attachments=attachments,
            )
            print(f"Emailed CFB slate ({len(attachments)} attachments) to {recipient}")
        except EmailNotConfigured as exc:
            print(f"CFB slate email not sent: {exc}")

    return out
