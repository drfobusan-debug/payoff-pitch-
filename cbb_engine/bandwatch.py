"""Tonight's games in each graded-only band, split by the band's season ROI (graded only).

The daily team-screens email lists every card side that falls in a band, one table for bands
whose season record is up at its prices and one for bands that are down. A game sits in many
bands at once, so the rows are not independent signals, and none of them is a bet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape

from cbb_engine import bands, teamscreen
from engine_common.bands import BandRead
from engine_runtime import ledger


@dataclass(frozen=True)
class Watch:
    band: str
    read: BandRead
    row: ledger.Row
    home: str
    away: str
    night: bool
    dk: ledger.Row | None = None


def tonight(
    day: str,
    rows: Iterable[ledger.Row],
    teams: Mapping[str, tuple[str, str]],
    ctx: Mapping[str, bands.GameCtx],
    reads: Sequence[BandRead],
) -> list[Watch]:
    """Each card side for ``day``'s evening that a band with a graded season record takes."""
    rows = list(rows)
    quotes = {k: r for k, r in teamscreen.card_rows(rows).items() if k[1] in bands.MAIN}
    dks = teamscreen.dk_rows(rows, quotes)
    favs = bands.ats_favourites(quotes.values())
    spreads = bands.card_home_spreads(rows)
    by_name = {b.name: b for b in reads}
    out: list[Watch] = []
    for name, hit in bands.BANDS:
        read = by_name.get(name)
        if read is None or not read.n:
            continue
        for (eid, market, side), r in sorted(quotes.items(), key=lambda kv: (kv[1].tip_utc, kv[0])):
            when = teamscreen.evening(r.tip_utc)
            if when is None or when[0] != day or eid not in ctx or eid not in teams:
                continue
            c = replace(ctx[eid], ats_fav=favs.get(eid), home_spread=spreads.get(eid))
            if hit(r, c):
                out.append(Watch(name, read, r, teams[eid][0], teams[eid][1], when[1], dks.get((eid, market, side))))
    return out


def split(watches: Sequence[Watch]) -> tuple[list[Watch], list[Watch]]:
    """(bands up at their prices, best first; bands down or flat, worst first)."""
    up = sorted((w for w in watches if w.read.roi > 0), key=lambda w: (-w.read.roi, w.band, w.row.tip_utc))
    down = sorted((w for w in watches if w.read.roi <= 0), key=lambda w: (w.read.roi, w.band, w.row.tip_utc))
    return up, down


def _side(w: Watch) -> str:
    r = w.row
    if r.market == "game_total":
        return f"{r.side.capitalize()} {r.line:g}" if r.line is not None else r.side.capitalize()
    name = w.home if r.side == "home" else w.away
    if r.market == "game_ats" and r.line is not None:
        return f"{name} {r.line:+g}"
    return f"{name} ML"


def _season(b: BandRead) -> str:
    return f"{b.record}, {100 * b.roi:+.1f}% ROI, {b.verdict}"


def _price(r: ledger.Row) -> str:
    return "" if r.american is None else f"{r.american:+.0f} {r.book}"


TITLES = (
    "Bands with a positive season ROI",
    "Bands with a negative season ROI",
)
NOTE = ("Graded only, not bets. Season = the band's graded record before today at the card's prices."
        " One game sits in many bands, so these rows are not independent signals.")


def render_text(watches: Sequence[Watch]) -> str:
    lines = ["== Bands: tonight's games ==", f"  {NOTE}"]
    for title, ws in zip(TITLES, split(watches), strict=True):
        lines.append(f"  -- {title} --")
        if not ws:
            lines.append("    no games")
        band = None
        for w in ws:
            if w.band != band:
                band = w.band
                lines.append(f"    {w.band} ({_season(w.read)})")
            lines.append(
                f"      {teamscreen._tip_et(w.row.tip_utc):>8}{' *' if w.night else '  '} {w.away} @ {w.home}:"
                f" {_side(w)} ({_price(w.row)}; DK {teamscreen.dk_label(w.dk, w.row)};"
                f" fair {teamscreen.fair_label(w.row.p_fair)})"
            )
    return "\n".join(lines)


def render_html(watches: Sequence[Watch]) -> str:
    parts = ["<h2>Bands: tonight's games</h2>", f"<p>{escape(NOTE)}</p>"]
    for title, ws in zip(TITLES, split(watches), strict=True):
        parts.append(f"<h3>{escape(title)}</h3>")
        if not ws:
            parts.append("<p>No games today.</p>")
            continue
        parts.append("<table><tr><th>Band</th><th>Season</th><th>Tip (ET)</th><th>Night</th><th>Game</th>"
                     "<th>Side</th><th>Price</th><th>DK</th><th>No-vig fair</th></tr>")
        for w in ws:
            parts.append(
                f"<tr><td>{escape(w.band)}</td><td>{escape(_season(w.read))}</td>"
                f"<td>{teamscreen._tip_et(w.row.tip_utc)}</td><td>{'yes' if w.night else ''}</td>"
                f"<td>{escape(w.away)} @ {escape(w.home)}</td><td>{escape(_side(w))}</td>"
                f"<td>{escape(_price(w.row))}</td><td>{escape(teamscreen.dk_label(w.dk, w.row))}</td>"
                f"<td>{teamscreen.fair_label(w.row.p_fair)}</td></tr>"
            )
        parts.append("</table>")
    return "".join(parts)


__all__ = ["Watch", "render_html", "render_text", "split", "tonight"]
