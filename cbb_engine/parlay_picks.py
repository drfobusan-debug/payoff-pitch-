"""Daily positive-CLV band picks and 2-pick parlays (graded-only research leads).

Combines the daily CBB bands/audit read (positive-ROI bands, no refusal-candidate
conflict) with a pre-tip positive CLV proxy at DraftKings and BetMGM relative to
sharp consensus (Circa, LowVig, BetOnline). Builds non-overlapping same-book 2-pick
parlays in tipoff order with plain-English blurbs, splitting slates with >50 games
into Day (before 6:00 PM ET) and Night (6:00 PM ET+) windows.

Strictly graded-only: changes no live pricing, gates, ledger rows, or buys.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from statistics import median

from cbb_engine import bandwatch, teamscreen
from engine_common.bands import BandRead
from engine_runtime import quotes as rt_quotes

SHARP_BOOKS: tuple[str, ...] = ("circasports", "lowvig", "betonlineag")
FALLBACK_CONSENSUS_BOOKS: tuple[str, ...] = ("fanduel", "williamhill_us", "betrivers")
EXEC_BOOKS: tuple[str, ...] = ("draftkings", "betmgm")
ELIGIBLE_MARKETS: tuple[str, ...] = ("game_ats", "game_total")

LARGE_SLATE_GAMES = 50
MIN_ATS_LINE_EDGE = 1.0
MIN_TOTAL_LINE_EDGE = 0.5
MIN_PRICE_EDGE = 0.015
MAX_JUICE = -125.0
MAX_PARLAYS_FULL = 3
MAX_PARLAYS_WINDOW = 2

NOTE = (
    "Graded-only research leads, not engine live buys. True CLV is only known at tipoff; "
    "these legs use pre-tip DK/BetMGM line edge vs sharp consensus (Circa, LowVig, BetOnline) "
    "paired with positive-ROI bands. Stale lines move fast — verify each number before placing."
)

SEASON_REMINDER_TITLE = "Season-to-date band & conference-play reminder (2026-27)"
SEASON_REMINDER: tuple[tuple[str, str], ...] = (
    (
        "Price + structure are both required",
        "Through Dec 27 (52 slates, 27,283 rows), bands alone lost (-3.7% singles / -5.1% parlays) "
        "and +CLV alone was flat (+0.3% / -0.1%); only Band + Close EV > 0 turned positive "
        "(+7.9% singles, +31.9% 2-pick parlays, both front-loaded and still in research/probation). "
        "Skip any leg if the pre-tip number has already moved past sharp consensus.",
    ),
    (
        "Power vs. mid-major (fav 10-29.5) Under (+14.1%, clean OOS +12.2%)",
        "Strongest band of the season, driven by late-game buy-game benching and no intentional fouling. "
        "Volume drops near zero during Jan-Feb conference play and returns in March Madness, where "
        "starters stay in and trailing dogs foul — treat NCAA Tournament games as a separate regime.",
    ),
    (
        "Conference game Over (+13.6% actual / +17.5% no-vig)",
        "Faces heavy volume and expected regression toward 0% to +3% as books calibrate conference priors; "
        "judge it on its clean-start tracker (from 2026-12-19) rather than full-season numbers.",
    ),
    (
        "Weak-game dog (both Torvik >200, +10.1%) & Slow-game (<68.4 poss) home dog (+9.9%)",
        "Best winter staying power inside low/mid-major conference schedules; expect cooling from ~+10% "
        "toward +3% to +6% no-vig as conference priors tighten.",
    ),
    (
        "Broad underdog bands (Away dog +1.3%, Non-conf dog +1.1%)",
        "Beat no-vig fair (+5% to +6%) but live on razor-thin margins at -110 and likely compress in "
        "conference play where home-court advantage is cleaner.",
    ),
    (
        "Team screens: do not fade hot ATS (z > 2) poor-process teams",
        "Walk-forward across 2,131 games, fading z >= 2.0 ATS teams with poor defensive process SD "
        "(score_sd <= -0.5) lost badly (-52.7%, e.g. Mississippi Valley St. went 6-1 ATS vs huge "
        "spreads because books already price bad process into inflated lines). Neither poor-process "
        "nor 3P-luck fades on z > 2 teams are profitable; if anything, hot ATS + good process "
        "(score_sd >= +0.5) teams are the ones getting market-taxed (watch only, small sample).",
    ),
    (
        "Execution & live-totals note",
        "On low-vig exchanges (e.g. Novig), post maker limit orders — especially on thin Torvik >200 "
        "books — rather than crossing wide spreads. Skip live halftime carry-over totals: archived "
        "halftime lines (1,594 games) already price +5.5% carry-over and charge 5%-7% live vig.",
    ),
)


@dataclass(frozen=True)
class SharpSnapshot:
    sharp_line: float
    sharp_books: tuple[str, ...]
    sharp_novig: float | None
    used_fallback: bool
    exec_quotes: Mapping[str, tuple[float, float]]  # book -> (line, american)


@dataclass(frozen=True)
class CandidateLeg:
    event_id: str
    tip_utc: str
    night: bool
    away: str
    home: str
    market: str  # "game_ats" | "game_total"
    side: str  # "home" | "away" | "over" | "under"
    book: str  # "draftkings" | "betmgm"
    line: float
    american: float
    p_fair: float | None
    sharp_line: float
    sharp_books: tuple[str, ...]
    used_fallback: bool
    line_edge: float  # > 0 means exec line beats sharp consensus
    price_edge: float  # > 0 means sharp no-vig prob beats exec implied prob
    pos_bands: tuple[tuple[str, BandRead], ...]
    neg_bands: tuple[tuple[str, BandRead], ...]
    called_positive: bool
    score: float
    blurb: str


@dataclass(frozen=True)
class ParlayTicket:
    window: str  # "Full slate" | "Day (before 6 PM ET)" | "Night (6 PM ET+)"
    label: str  # e.g. "Primary 2-pick"
    book: str  # "draftkings" | "betmgm" | "mixed (DK / BetMGM)"
    legs: tuple[CandidateLeg, CandidateLeg]
    combined_american: float
    breakeven_prob: float
    fair_hit_prob: float | None
    blurb: str


@dataclass(frozen=True)
class ParlayReport:
    day: str
    total_games: int
    split_day_night: bool
    legs: tuple[CandidateLeg, ...]
    tickets: tuple[ParlayTicket, ...]
    snapshot_at: str = ""

    @property
    def subject(self) -> str:
        return f"CBB +CLV picks & 2-pick parlays {self.day}"


def _implied_prob(american: float) -> float:
    if american < 0:
        return (-american) / (-american + 100.0)
    return 100.0 / (american + 100.0)


def _novig_prob(american: float, opposite_american: float | None) -> float | None:
    if opposite_american is None:
        return None
    pa = _implied_prob(american)
    pb = _implied_prob(opposite_american)
    return pa / (pa + pb) if (pa + pb) > 0 else None


def _decimal_odds(american: float) -> float:
    return (1.0 + 100.0 / (-american)) if american < 0 else (1.0 + american / 100.0)


def combine_american(odds_a: float, odds_b: float) -> float:
    dec = _decimal_odds(odds_a) * _decimal_odds(odds_b)
    if dec >= 2.0:
        return round((dec - 1.0) * 100.0)
    return round(-100.0 / (dec - 1.0))


def _line_edge(market: str, side: str, exec_line: float, sharp_line: float) -> float:
    if market == "game_ats":
        return round(exec_line - sharp_line, 2)
    if side == "under":
        return round(exec_line - sharp_line, 2)
    return round(sharp_line - exec_line, 2)


def _side_label(away: str, home: str, market: str, side: str, line: float) -> str:
    if market == "game_total":
        return f"{side.capitalize()} {line:g}"
    team = home if side == "home" else away
    return f"{team} {line:+g}"


def _book_label(book: str) -> str:
    return {"draftkings": "DraftKings", "betmgm": "BetMGM", "circasports": "Circa", "lowvig": "LowVig",
            "betonlineag": "BetOnline", "fanduel": "FanDuel", "williamhill_us": "Caesars",
            "betrivers": "BetRivers"}.get(book, book)


def _is_called_positive(read: BandRead, by_name: Mapping[str, BandRead]) -> bool:
    if read.verdict in ("wins: clears the bar", "beats the fair, not the price"):
        return True
    if read.roi > 0 and read.mirror_of.startswith("mirror of "):
        target = by_name.get(read.mirror_of.removeprefix("mirror of "))
        if target is not None and target.verdict == "loses: refusal candidate":
            return True
    return False


def latest_sharp_snapshots(
    day_quotes: Iterable[rt_quotes.Quote],
) -> tuple[dict[tuple[str, str, str], SharpSnapshot], str]:
    """Latest pre-tip sharp consensus and DK/BetMGM quotes per ``(event_id, market, side)``."""
    latest_by_book: dict[tuple[str, str, str, str], rt_quotes.Quote] = {}
    latest_ts = ""
    for q in day_quotes:
        if q.market not in ELIGIBLE_MARKETS or q.line is None or q.american is None:
            continue
        if q.tip_utc and q.captured_at > q.tip_utc:
            continue
        k = (q.event_id, q.market, q.side, q.book)
        prev = latest_by_book.get(k)
        if prev is None or q.captured_at >= prev.captured_at:
            latest_by_book[k] = q
        if q.captured_at > latest_ts:
            latest_ts = q.captured_at

    grouped: dict[tuple[str, str, str], dict[str, rt_quotes.Quote]] = defaultdict(dict)
    for (eid, mkt, side, bk), q in latest_by_book.items():
        grouped[(eid, mkt, side)][bk] = q

    snaps: dict[tuple[str, str, str], SharpSnapshot] = {}
    for key, books in grouped.items():
        sharp_qs = [books[b] for b in SHARP_BOOKS if b in books]
        used_fallback = False
        if not sharp_qs:
            sharp_qs = [books[b] for b in FALLBACK_CONSENSUS_BOOKS if b in books]
            used_fallback = True
        if not sharp_qs:
            continue
        sharp_line = round(median(float(q.line) for q in sharp_qs if q.line is not None) * 2) / 2.0
        sharp_names = tuple(q.book for q in sharp_qs)
        novigs = [
            nv
            for q in sharp_qs
            if q.line == sharp_line and (nv := _novig_prob(float(q.american), q.opposite_american)) is not None
        ]
        sharp_novig = median(novigs) if novigs else None
        exec_quotes: dict[str, tuple[float, float]] = {}
        for b in EXEC_BOOKS:
            bq = books.get(b)
            if bq is not None and bq.line is not None and bq.american is not None:
                exec_quotes[b] = (float(bq.line), float(bq.american))
        if exec_quotes:
            snaps[key] = SharpSnapshot(sharp_line, sharp_names, sharp_novig, used_fallback, exec_quotes)
    return snaps, latest_ts


def _fmt_line(market: str, value: float) -> str:
    return f"{value:g}" if market == "game_total" else f"{value:+g}"


def _leg_blurb(
    away: str,
    home: str,
    market: str,
    side: str,
    book: str,
    line: float,
    american: float,
    sharp_line: float,
    sharp_books: tuple[str, ...],
    used_fallback: bool,
    line_edge: float,
    price_edge: float,
    pos_bands: Sequence[tuple[str, BandRead]],
    neg_bands: Sequence[tuple[str, BandRead]],
) -> str:
    top_name, top_read = pos_bands[0]
    extra = f" (+{len(pos_bands) - 1} other positive band{'s' if len(pos_bands) > 2 else ''})" if len(pos_bands) > 1 else ""
    sharp_src = ", ".join(_book_label(b) for b in sharp_books)
    if used_fallback:
        sharp_src += " consensus"
    if line_edge > 0:
        clv_txt = (
            f"{_book_label(book)} {_side_label(away, home, market, side, line)} ({american:+.0f}) sits "
            f"+{line_edge:g} pt ahead of {sharp_src} ({_fmt_line(market, sharp_line)})."
        )
    else:
        clv_txt = (
            f"{_book_label(book)} matches {sharp_src} at {_fmt_line(market, line)} "
            f"with a +{100 * price_edge:.1f}% price edge ({american:+.0f})."
        )
    caveat = ""
    if american <= -118:
        caveat = " Heavier juice — re-check before betting."
    elif neg_bands:
        caveat = f" Note: also touches {len(neg_bands)} negative band(s)."
    return f"{top_name} ({top_read.record}, {100 * top_read.roi:+.1f}% ROI){extra}. {clv_txt}{caveat}"


def select_legs(
    watches: Sequence[bandwatch.Watch],
    snapshots: Mapping[tuple[str, str, str], SharpSnapshot],
    *,
    min_ats_edge: float = MIN_ATS_LINE_EDGE,
    min_total_edge: float = MIN_TOTAL_LINE_EDGE,
    min_price_edge: float = MIN_PRICE_EDGE,
    max_juice: float = MAX_JUICE,
) -> list[CandidateLeg]:
    """Select qualifying positive-ROI band + pre-tip +CLV legs (at most one per game)."""
    by_name: dict[str, BandRead] = {w.band: w.read for w in watches}
    grouped: dict[tuple[str, str, str], list[bandwatch.Watch]] = defaultdict(list)
    for w in watches:
        if w.row.market in ELIGIBLE_MARKETS:
            grouped[(w.row.event_id, w.row.market, w.row.side)].append(w)

    candidates: list[CandidateLeg] = []
    for key, ws in grouped.items():
        snap = snapshots.get(key)
        if snap is None:
            continue
        # Exclude sides hit by a refusal-candidate band
        if any(w.read.verdict == "loses: refusal candidate" for w in ws):
            continue
        pos = sorted(
            ((w.band, w.read) for w in ws if w.read.roi > 0),
            key=lambda x: (-int(_is_called_positive(x[1], by_name)), -x[1].roi, x[0]),
        )
        if not pos:
            continue
        neg = sorted(((w.band, w.read) for w in ws if w.read.roi <= 0), key=lambda x: (x[1].roi, x[0]))
        called = any(_is_called_positive(r, by_name) for _, r in pos)
        top_roi = pos[0][1].roi
        # Require either a called positive band or a meaningful positive ROI on 20+ games
        if not called and pos[0][1].n < 20:
            continue

        sample = ws[0]
        eid, market, side = key
        # Evaluate each execution book (DK / BetMGM) and pick the best qualifying quote
        best_choice: tuple[float, str, float, float, float, float] | None = None
        for bk, (ex_line, ex_am) in snap.exec_quotes.items():
            if ex_am < max_juice:
                continue
            le = _line_edge(market, side, ex_line, snap.sharp_line)
            if le < 0:
                continue
            req_edge = min_total_edge if market == "game_total" else min_ats_edge
            pe = 0.0
            if market == "game_total" and le == 0 and snap.sharp_novig is not None:
                pe = snap.sharp_novig - _implied_prob(ex_am)
            if le < req_edge and not (market == "game_total" and le == 0 and pe >= min_price_edge):
                continue
            # Score: prioritize Totals +CLV (strongest across 4 seasons), larger line edge, called bands, lower vig
            mkt_bonus = 0.75 if market == "game_total" else 0.0
            called_bonus = 1.0 if called else 0.0
            neg_penalty = 0.15 * len(neg)
            vig_penalty = max(0.0, (-ex_am - 110.0) / 40.0) if ex_am < -110 else 0.0
            score = round(
                2.0 * le + 15.0 * max(0.0, pe) + mkt_bonus + called_bonus + 4.0 * min(top_roi, 0.25) - neg_penalty - vig_penalty,
                3,
            )
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, bk, ex_line, ex_am, le, pe)

        if best_choice is None:
            continue
        score, bk, ex_line, ex_am, le, pe = best_choice
        blurb = _leg_blurb(
            sample.away, sample.home, market, side, bk, ex_line, ex_am,
            snap.sharp_line, snap.sharp_books, snap.used_fallback, le, pe, pos, neg,
        )
        candidates.append(
            CandidateLeg(
                event_id=eid,
                tip_utc=sample.row.tip_utc,
                night=sample.night,
                away=sample.away,
                home=sample.home,
                market=market,
                side=side,
                book=bk,
                line=ex_line,
                american=ex_am,
                p_fair=sample.row.p_fair,
                sharp_line=snap.sharp_line,
                sharp_books=snap.sharp_books,
                used_fallback=snap.used_fallback,
                line_edge=le,
                price_edge=pe,
                pos_bands=tuple(pos),
                neg_bands=tuple(neg),
                called_positive=called,
                score=score,
                blurb=blurb,
            )
        )

    # Deduplicate to at most one leg per game (highest score)
    best_per_game: dict[str, CandidateLeg] = {}
    for c in candidates:
        prev = best_per_game.get(c.event_id)
        if prev is None or c.score > prev.score:
            best_per_game[c.event_id] = c
    return sorted(best_per_game.values(), key=lambda c: (c.tip_utc, -c.score, c.away))


def _pair_window(legs: Sequence[CandidateLeg], window: str, max_tickets: int) -> list[ParlayTicket]:
    """Build non-overlapping 2-pick parlays, preferring same-book pairs (DK or BetMGM)."""
    pool = sorted(legs, key=lambda c: (-c.score, c.tip_utc))
    used: set[str] = set()
    pairs: list[tuple[CandidateLeg, CandidateLeg]] = []

    # First pass: pair highest-scoring same-book legs
    for i, a in enumerate(pool):
        if len(pairs) >= max_tickets:
            break
        if a.event_id in used:
            continue
        partner = next((b for b in pool[i + 1 :] if b.event_id not in used and b.book == a.book), None)
        if partner is not None:
            pair = tuple(sorted((a, partner), key=lambda x: x.tip_utc))
            pairs.append((pair[0], pair[1]))
            used.add(a.event_id)
            used.add(partner.event_id)

    # Second pass: pair remaining cross-book legs only if no same-book pair was available
    rem = [c for c in pool if c.event_id not in used]
    while len(rem) >= 2 and len(pairs) < max_tickets:
        a, b = rem[0], rem[1]
        pair = tuple(sorted((a, b), key=lambda x: x.tip_utc))
        pairs.append((pair[0], pair[1]))
        rem = rem[2:]

    labels = ("Primary 2-pick", "Secondary 2-pick", "Optional 2-pick")
    tickets: list[ParlayTicket] = []
    for idx, (a, b) in enumerate(pairs):
        comb = combine_american(a.american, b.american)
        be = _implied_prob(comb)
        fair = (a.p_fair * b.p_fair) if (a.p_fair is not None and b.p_fair is not None) else None
        bk = _book_label(a.book) if a.book == b.book else f"Mixed ({_book_label(a.book)} / {_book_label(b.book)})"
        mkt_mix = (
            "two Totals +CLV legs (strongest historical CLV market)"
            if a.market == b.market == "game_total"
            else "Totals + ATS +CLV pairing"
            if a.market != b.market
            else "two ATS +CLV band legs"
        )
        fair_txt = f" No-vig hit rate ~{100 * fair:.1f}% vs {100 * be:.1f}% break-even." if fair is not None else ""
        book_note = (
            f"Single-ticket at {bk} ({comb:+.0f})."
            if a.book == b.book
            else f"Legs are best priced at different books ({bk}); check one book before parlaying."
        )
        blurb = (
            f"{book_note} Combines {mkt_mix} with +{a.line_edge:g} / +{b.line_edge:g} pt pre-tip edge "
            f"vs sharp consensus.{fair_txt}"
        )
        tickets.append(
            ParlayTicket(
                window=window,
                label=labels[idx] if idx < len(labels) else f"2-pick #{idx + 1}",
                book=bk,
                legs=(a, b),
                combined_american=comb,
                breakeven_prob=be,
                fair_hit_prob=fair,
                blurb=blurb,
            )
        )
    return tickets


def build_report(
    day: str,
    total_games: int,
    watches: Sequence[bandwatch.Watch],
    day_quotes: Iterable[rt_quotes.Quote],
    *,
    large_slate_games: int = LARGE_SLATE_GAMES,
    min_ats_edge: float = MIN_ATS_LINE_EDGE,
    min_total_edge: float = MIN_TOTAL_LINE_EDGE,
    min_price_edge: float = MIN_PRICE_EDGE,
    max_juice: float = MAX_JUICE,
) -> ParlayReport:
    """Build the daily +CLV band picks and 2-pick parlays report."""
    snapshots, snap_ts = latest_sharp_snapshots(day_quotes)
    legs = select_legs(
        watches,
        snapshots,
        min_ats_edge=min_ats_edge,
        min_total_edge=min_total_edge,
        min_price_edge=min_price_edge,
        max_juice=max_juice,
    )
    split = total_games > large_slate_games
    tickets: list[ParlayTicket] = []
    if split:
        day_legs = [c for c in legs if not c.night]
        night_legs = [c for c in legs if c.night]
        tickets.extend(_pair_window(day_legs, "Day (before 6 PM ET)", MAX_PARLAYS_WINDOW))
        tickets.extend(_pair_window(night_legs, "Night (6 PM ET+)", MAX_PARLAYS_WINDOW))
    else:
        tickets.extend(_pair_window(legs, "Full slate", MAX_PARLAYS_FULL))
    return ParlayReport(
        day=day,
        total_games=total_games,
        split_day_night=split,
        legs=tuple(legs),
        tickets=tuple(tickets),
        snapshot_at=snap_ts,
    )


def render_text(rep: ParlayReport) -> str:
    lines = [
        f"CBB +CLV band picks & 2-pick parlays — {rep.day}",
        f"Slate size: {rep.total_games} games"
        + (" (>50 games: split into Day before 6 PM ET and Night 6 PM ET+)" if rep.split_day_night else ""),
        f"Qualifying legs: {len(rep.legs)} | 2-pick parlays: {len(rep.tickets)}",
    ]
    if rep.snapshot_at:
        lines.append(f"Latest quote snapshot: {rep.snapshot_at}")
    lines.extend(["", NOTE, ""])

    if not rep.tickets:
        lines.append("== Daily 2-pick parlays ==")
        lines.append("  No qualifying 2-pick parlays today (fewer than 2 legs passed positive-ROI band + pre-tip +CLV).")
        lines.append("")
    else:
        lines.append("== Daily 2-pick parlays ==")
        cur_win = None
        for t in rep.tickets:
            if t.window != cur_win:
                cur_win = t.window
                lines.append(f"  -- {cur_win} --")
            lines.append(f"  {t.label} ({t.book}, {t.combined_american:+.0f})")
            lines.append(f"    {t.blurb}")
            for leg in t.legs:
                side = _side_label(leg.away, leg.home, leg.market, leg.side, leg.line)
                lines.append(
                    f"      {teamscreen._tip_et(leg.tip_utc):>8}  {leg.away} @ {leg.home}: "
                    f"{side} ({leg.american:+.0f} {_book_label(leg.book)}, sharp {leg.sharp_line:g}, edge +{leg.line_edge:g} pt)"
                )
                lines.append(f"                Why: {leg.blurb}")
            lines.append("")

    lines.append("== All qualifying +CLV band legs (tipoff order) ==")
    if not rep.legs:
        lines.append("  None today.")
    else:
        for leg in rep.legs:
            win = "Night" if leg.night else "Day  "
            side = _side_label(leg.away, leg.home, leg.market, leg.side, leg.line)
            lines.append(
                f"  {teamscreen._tip_et(leg.tip_utc):>8} [{win}] {leg.away} @ {leg.home}: "
                f"{side} ({leg.american:+.0f} {_book_label(leg.book)}; sharp {leg.sharp_line:g}; +{leg.line_edge:g} pt)"
            )
            lines.append(f"    {leg.blurb}")
    lines.extend(["", f"== {SEASON_REMINDER_TITLE} =="])
    for heading, body in SEASON_REMINDER:
        lines.append(f"  - {heading}: {body}")
    return "\n".join(lines)


def render_html(rep: ParlayReport) -> str:
    split_note = (
        f"<b>{rep.total_games} games (&gt;{LARGE_SLATE_GAMES}):</b> split into Day (before 6 PM ET) and Night (6 PM ET+)."
        if rep.split_day_night
        else f"<b>{rep.total_games} games</b> on today's slate."
    )
    snap_note = f" Latest quote snapshot: <code>{escape(rep.snapshot_at)}</code>." if rep.snapshot_at else ""
    parts = [
        "<html><head><meta charset='utf-8'><style>"
        "body{font-family:sans-serif;font-size:10pt;color:#222}"
        "table{border-collapse:collapse;width:100%;margin-bottom:12px}"
        "td,th{border:1px solid #bbb;padding:4px 6px;text-align:left;vertical-align:top}"
        "th{background:#eee}h1{font-size:14pt;margin:0 0 6px}h2{font-size:12pt;margin:14px 0 6px}"
        "h3{font-size:10.5pt;margin:10px 0 4px}.blurb{color:#333;margin:2px 0 8px}"
        ".card{border:1px solid #ccc;border-radius:4px;padding:8px 10px;margin-bottom:10px;background:#fafafa}"
        "</style></head><body>",
        f"<h1>CBB +CLV band picks &amp; 2-pick parlays — {escape(rep.day)}</h1>",
        f"<p>{split_note} Qualifying legs: <b>{len(rep.legs)}</b> | 2-pick parlays: <b>{len(rep.tickets)}</b>.{snap_note}</p>",
        f"<p><i>{escape(NOTE)}</i></p>",
        "<h2>Daily 2-pick parlays</h2>",
    ]
    if not rep.tickets:
        parts.append("<p>No qualifying 2-pick parlays today (fewer than 2 legs passed positive-ROI band + pre-tip +CLV).</p>")
    else:
        cur_win = None
        for t in rep.tickets:
            if t.window != cur_win:
                cur_win = t.window
                parts.append(f"<h3>{escape(cur_win)}</h3>")
            parts.append(
                f"<div class='card'><b>{escape(t.label)} — {escape(t.book)} ({t.combined_american:+.0f})</b>"
                f"<p class='blurb'>{escape(t.blurb)}</p>"
                "<table><tr><th>Tip (ET)</th><th>Game</th><th>Leg</th><th>Sharp</th><th>Edge</th><th>Why</th></tr>"
            )
            for leg in t.legs:
                side = _side_label(leg.away, leg.home, leg.market, leg.side, leg.line)
                sharp_str = f"{leg.sharp_line:g}" if leg.market == "game_total" else f"{leg.sharp_line:+g}"
                parts.append(
                    f"<tr><td>{escape(teamscreen._tip_et(leg.tip_utc))}</td>"
                    f"<td>{escape(leg.away)} @ {escape(leg.home)}</td>"
                    f"<td><b>{escape(side)}</b> ({leg.american:+.0f} {escape(_book_label(leg.book))})</td>"
                    f"<td>{escape(sharp_str)}</td>"
                    f"<td>+{leg.line_edge:g} pt</td>"
                    f"<td>{escape(leg.blurb)}</td></tr>"
                )
            parts.append("</table></div>")

    parts.append("<h2>All qualifying +CLV band legs (tipoff order)</h2>")
    if not rep.legs:
        parts.append("<p>None today.</p>")
    else:
        parts.append(
            "<table><tr><th>Tip (ET)</th><th>Window</th><th>Game</th><th>Leg</th><th>Sharp</th><th>Edge</th><th>Explanation</th></tr>"
        )
        for leg in rep.legs:
            side = _side_label(leg.away, leg.home, leg.market, leg.side, leg.line)
            sharp_str = f"{leg.sharp_line:g}" if leg.market == "game_total" else f"{leg.sharp_line:+g}"
            parts.append(
                f"<tr><td>{escape(teamscreen._tip_et(leg.tip_utc))}</td>"
                f"<td>{'Night' if leg.night else 'Day'}</td>"
                f"<td>{escape(leg.away)} @ {escape(leg.home)}</td>"
                f"<td><b>{escape(side)}</b> ({leg.american:+.0f} {escape(_book_label(leg.book))})</td>"
                f"<td>{escape(sharp_str)}</td>"
                f"<td>+{leg.line_edge:g} pt</td>"
                f"<td>{escape(leg.blurb)}</td></tr>"
            )
        parts.append("</table>")
    parts.append(f"<h2>{escape(SEASON_REMINDER_TITLE)}</h2><div class='card'><ul>")
    for heading, body in SEASON_REMINDER:
        parts.append(f"<li><b>{escape(heading)}:</b> {escape(body)}</li>")
    parts.append("</ul></div>")
    parts.append("</body></html>")
    return "".join(parts)


@dataclass(frozen=True)
class SavedLeg:
    event_id: str
    tip_utc: str
    night: bool
    away: str
    home: str
    market: str
    side: str
    book: str
    line: float
    american: float
    sharp_line: float
    line_edge: float
    top_band: str


@dataclass(frozen=True)
class SavedTicket:
    window: str
    label: str
    book: str
    combined_american: float
    legs: tuple[SavedLeg, SavedLeg]


@dataclass(frozen=True)
class GradedLeg:
    day: str
    leg: SavedLeg
    final: tuple[int, int] | None  # (away_pts, home_pts)
    outcome: str  # "win" | "loss" | "push" | "pending"
    close_line: float | None
    realised_clv: float | None


@dataclass(frozen=True)
class GradedTicket:
    day: str
    ticket: SavedTicket
    legs: tuple[GradedLeg, GradedLeg]
    outcome: str  # "win" | "loss" | "push" | "pending"
    pnl: float | None


@dataclass(frozen=True)
class AuditSummary:
    wins: int
    losses: int
    pushes: int
    pending: int
    units: float

    @property
    def decided(self) -> int:
        return self.wins + self.losses

    @property
    def roi(self) -> float:
        return self.units / self.decided if self.decided else 0.0

    @property
    def record(self) -> str:
        return f"{self.wins}-{self.losses}-{self.pushes}" if self.pushes else f"{self.wins}-{self.losses}"


@dataclass(frozen=True)
class ParlayAuditReport:
    day: str
    day_tickets: tuple[GradedTicket, ...]
    day_legs: tuple[GradedLeg, ...]
    season_tickets: tuple[GradedTicket, ...]
    season_legs: tuple[GradedLeg, ...]

    @property
    def subject(self) -> str:
        return f"CBB +CLV parlay audit {self.day}"


def save_snapshot(rep: ParlayReport, path: Path) -> None:
    """Persist the day's recommended legs and 2-pick tickets as JSON for next-day auditing."""
    def _leg_dict(leg: CandidateLeg) -> dict[str, object]:
        return {
            "event_id": leg.event_id,
            "tip_utc": leg.tip_utc,
            "night": leg.night,
            "away": leg.away,
            "home": leg.home,
            "market": leg.market,
            "side": leg.side,
            "book": leg.book,
            "line": leg.line,
            "american": leg.american,
            "sharp_line": leg.sharp_line,
            "line_edge": leg.line_edge,
            "top_band": leg.pos_bands[0][0] if leg.pos_bands else "",
        }

    payload = {
        "day": rep.day,
        "total_games": rep.total_games,
        "split_day_night": rep.split_day_night,
        "snapshot_at": rep.snapshot_at,
        "legs": [_leg_dict(leg) for leg in rep.legs],
        "tickets": [
            {
                "window": t.window,
                "label": t.label,
                "book": t.book,
                "combined_american": t.combined_american,
                "legs": [_leg_dict(t.legs[0]), _leg_dict(t.legs[1])],
            }
            for t in rep.tickets
        ],
    }
    path.write_text(json.dumps(payload, indent=2))


def load_snapshot(path: Path) -> tuple[str, list[SavedLeg], list[SavedTicket]]:
    raw = json.loads(path.read_text())

    def _to_leg(d: Mapping[str, object]) -> SavedLeg:
        return SavedLeg(
            event_id=str(d["event_id"]),
            tip_utc=str(d["tip_utc"]),
            night=bool(d["night"]),
            away=str(d["away"]),
            home=str(d["home"]),
            market=str(d["market"]),
            side=str(d["side"]),
            book=str(d["book"]),
            line=float(d["line"]),  # type: ignore[arg-type]
            american=float(d["american"]),  # type: ignore[arg-type]
            sharp_line=float(d["sharp_line"]),  # type: ignore[arg-type]
            line_edge=float(d["line_edge"]),  # type: ignore[arg-type]
            top_band=str(d.get("top_band", "")),
        )

    legs = [_to_leg(x) for x in raw.get("legs", [])]
    tickets = [
        SavedTicket(
            window=str(t["window"]),
            label=str(t["label"]),
            book=str(t["book"]),
            combined_american=float(t["combined_american"]),
            legs=(_to_leg(t["legs"][0]), _to_leg(t["legs"][1])),
        )
        for t in raw.get("tickets", [])
    ]
    return str(raw["day"]), legs, tickets


def _grade_leg_outcome(leg: SavedLeg, final: tuple[int, int] | None) -> str:
    if final is None:
        return "pending"
    away_pts, home_pts = final
    if leg.market == "game_ats":
        margin = (home_pts - away_pts) if leg.side == "home" else (away_pts - home_pts)
        diff = margin + leg.line
    else:
        total = away_pts + home_pts
        diff = (leg.line - total) if leg.side == "under" else (total - leg.line)
    if diff == 0:
        return "push"
    return "win" if diff > 0 else "loss"


def _ticket_outcome_pnl(a: GradedLeg, b: GradedLeg, combined_american: float) -> tuple[str, float | None]:
    outs = (a.outcome, b.outcome)
    if "loss" in outs:
        return "loss", -1.0
    if "pending" in outs:
        return "pending", None
    if outs == ("win", "win"):
        return "win", round(_decimal_odds(combined_american) - 1.0, 3)
    if outs == ("push", "push"):
        return "push", 0.0
    # One win + one push reduces a 2-pick parlay to a straight bet on the winning leg
    winner = a if a.outcome == "win" else b
    return "win", round(_decimal_odds(winner.leg.american) - 1.0, 3)


def summarize_tickets(tickets: Sequence[GradedTicket]) -> AuditSummary:
    w = sum(1 for t in tickets if t.outcome == "win")
    lo = sum(1 for t in tickets if t.outcome == "loss")
    p = sum(1 for t in tickets if t.outcome == "push")
    pend = sum(1 for t in tickets if t.outcome == "pending")
    u = round(sum(t.pnl for t in tickets if t.pnl is not None), 2)
    return AuditSummary(w, lo, p, pend, u)


def summarize_legs(legs: Sequence[GradedLeg]) -> AuditSummary:
    w = sum(1 for g in legs if g.outcome == "win")
    lo = sum(1 for g in legs if g.outcome == "loss")
    p = sum(1 for g in legs if g.outcome == "push")
    pend = sum(1 for g in legs if g.outcome == "pending")
    u = 0.0
    for g in legs:
        if g.outcome == "win":
            u += _decimal_odds(g.leg.american) - 1.0
        elif g.outcome == "loss":
            u -= 1.0
    return AuditSummary(w, lo, p, pend, round(u, 2))


def grade_snapshots(
    day: str,
    snapshot_paths: Sequence[Path],
    final_lookup: Callable[[str, str, str], tuple[int, int] | None],
    close_lookup: Callable[[str, str, str, str], float | None],
) -> ParlayAuditReport:
    """Grade ``day`` and all prior saved snapshots through ``day``."""
    season_tickets: list[GradedTicket] = []
    season_legs: list[GradedLeg] = []
    day_tickets: list[GradedTicket] = []
    day_legs: list[GradedLeg] = []

    for path in sorted(snapshot_paths):
        snap_day, legs, tickets = load_snapshot(path)
        if snap_day > day:
            continue

        def _grade(sl: SavedLeg, d: str = snap_day) -> GradedLeg:
            fin = final_lookup(d, sl.home, sl.away)
            cl = close_lookup(d, sl.event_id, sl.market, sl.side)
            rclv = _line_edge(sl.market, sl.side, sl.line, cl) if cl is not None else None
            return GradedLeg(d, sl, fin, _grade_leg_outcome(sl, fin), cl, rclv)

        g_legs = [_grade(sl) for sl in legs]
        by_key = {(g.leg.event_id, g.leg.market, g.leg.side): g for g in g_legs}
        g_tickets: list[GradedTicket] = []
        for t in tickets:
            ga = by_key.get((t.legs[0].event_id, t.legs[0].market, t.legs[0].side)) or _grade(t.legs[0])
            gb = by_key.get((t.legs[1].event_id, t.legs[1].market, t.legs[1].side)) or _grade(t.legs[1])
            out, pnl = _ticket_outcome_pnl(ga, gb, t.combined_american)
            g_tickets.append(GradedTicket(snap_day, t, (ga, gb), out, pnl))

        season_legs.extend(g_legs)
        season_tickets.extend(g_tickets)
        if snap_day == day:
            day_legs.extend(g_legs)
            day_tickets.extend(g_tickets)

    return ParlayAuditReport(
        day=day,
        day_tickets=tuple(day_tickets),
        day_legs=tuple(day_legs),
        season_tickets=tuple(season_tickets),
        season_legs=tuple(season_legs),
    )


def _audit_verdict(rep: ParlayAuditReport) -> str:
    st = summarize_tickets(rep.season_tickets)
    sl = summarize_legs(rep.season_legs)
    clvs = [g.realised_clv for g in rep.season_legs if g.realised_clv is not None]
    pos_clv = sum(1 for c in clvs if c > 0)
    clv_txt = f" Realised +CLV at close: {pos_clv}/{len(clvs)} legs ({100 * pos_clv / len(clvs):.0f}%)." if clvs else ""
    if st.decided == 0:
        return f"No graded 2-pick parlays through {rep.day} yet.{clv_txt}"
    sample_note = " Early sample — keep stakes small." if st.decided < 30 else ""
    return (
        f"Season to date: {st.record} on 2-pick parlays ({st.units:+.2f}u, {100 * st.roi:+.1f}% ROI), "
        f"individual legs {sl.record} ({sl.units:+.2f}u).{clv_txt}{sample_note}"
    )


def render_audit_text(rep: ParlayAuditReport) -> str:
    dt = summarize_tickets(rep.day_tickets)
    dl = summarize_legs(rep.day_legs)
    st = summarize_tickets(rep.season_tickets)
    sl = summarize_legs(rep.season_legs)
    tot_legs = summarize_legs([g for g in rep.season_legs if g.leg.market == "game_total"])
    ats_legs = summarize_legs([g for g in rep.season_legs if g.leg.market == "game_ats"])
    lines = [
        f"CBB +CLV parlay audit — {rep.day}",
        _audit_verdict(rep),
        "",
        f"== {rep.day} results ==",
        f"  2-pick parlays: {dt.record}, {dt.units:+.2f}u ({100 * dt.roi:+.1f}% ROI)"
        + (f", {dt.pending} pending" if dt.pending else ""),
        f"  Qualifying legs: {dl.record}, {dl.units:+.2f}u",
    ]
    if not rep.day_tickets:
        lines.append("  No 2-pick parlays were issued on this date.")
    else:
        for gt in rep.day_tickets:
            pnl_s = f"{gt.pnl:+.2f}u" if gt.pnl is not None else "pending"
            lines.append(
                f"  - [{gt.outcome.upper():7s}] {gt.ticket.window} | {gt.ticket.label} "
                f"({gt.ticket.book}, {gt.ticket.combined_american:+.0f}): {pnl_s}"
            )
            for gl in gt.legs:
                side = _side_label(gl.leg.away, gl.leg.home, gl.leg.market, gl.leg.side, gl.leg.line)
                fin_s = f"{gl.final[0]}-{gl.final[1]}" if gl.final else "no final"
                clv_s = f", close {_fmt_line(gl.leg.market, gl.close_line)} (realised CLV {gl.realised_clv:+g} pt)" if gl.close_line is not None and gl.realised_clv is not None else ""
                lines.append(
                    f"      [{gl.outcome.upper():7s}] {gl.leg.away} @ {gl.leg.home} ({fin_s}): "
                    f"{side} ({gl.leg.american:+.0f} {_book_label(gl.leg.book)}{clv_s})"
                )
    lines.extend([
        "",
        "== Season-to-date summary ==",
        f"  2-pick parlays : {st.record} | {st.units:+.2f}u ({100 * st.roi:+.1f}% ROI)",
        f"  All legs       : {sl.record} | {sl.units:+.2f}u ({100 * sl.roi:+.1f}% ROI)",
        f"  Totals legs    : {tot_legs.record} | {tot_legs.units:+.2f}u ({100 * tot_legs.roi:+.1f}% ROI)",
        f"  ATS legs       : {ats_legs.record} | {ats_legs.units:+.2f}u ({100 * ats_legs.roi:+.1f}% ROI)",
    ])
    return "\n".join(lines)


def render_audit_html(rep: ParlayAuditReport) -> str:
    dt = summarize_tickets(rep.day_tickets)
    st = summarize_tickets(rep.season_tickets)
    sl = summarize_legs(rep.season_legs)
    tot_legs = summarize_legs([g for g in rep.season_legs if g.leg.market == "game_total"])
    ats_legs = summarize_legs([g for g in rep.season_legs if g.leg.market == "game_ats"])
    parts = [
        "<html><head><meta charset='utf-8'><style>"
        "body{font-family:sans-serif;font-size:10pt;color:#222}"
        "table{border-collapse:collapse;width:100%;margin-bottom:12px}"
        "td,th{border:1px solid #bbb;padding:4px 6px;text-align:left}"
        "th{background:#eee}h1{font-size:14pt;margin:0 0 6px}h2{font-size:12pt;margin:14px 0 6px}"
        "</style></head><body>",
        f"<h1>CBB +CLV parlay audit — {escape(rep.day)}</h1>",
        f"<p><b>{escape(_audit_verdict(rep))}</b></p>",
        "<h2>Season-to-date summary</h2>",
        "<table><tr><th>Slice</th><th>Record</th><th>Flat units</th><th>ROI</th></tr>",
        f"<tr><td><b>2-pick parlays</b></td><td>{escape(st.record)}</td><td>{st.units:+.2f}u</td><td>{100 * st.roi:+.1f}%</td></tr>",
        f"<tr><td>All qualifying legs</td><td>{escape(sl.record)}</td><td>{sl.units:+.2f}u</td><td>{100 * sl.roi:+.1f}%</td></tr>",
        f"<tr><td>Totals legs</td><td>{escape(tot_legs.record)}</td><td>{tot_legs.units:+.2f}u</td><td>{100 * tot_legs.roi:+.1f}%</td></tr>",
        f"<tr><td>ATS legs</td><td>{escape(ats_legs.record)}</td><td>{ats_legs.units:+.2f}u</td><td>{100 * ats_legs.roi:+.1f}%</td></tr>",
        "</table>",
        f"<h2>{escape(rep.day)} 2-pick parlays ({escape(dt.record)}, {dt.units:+.2f}u)</h2>",
    ]
    if not rep.day_tickets:
        parts.append("<p>No 2-pick parlays were issued on this date.</p>")
    else:
        parts.append("<table><tr><th>Window</th><th>Ticket</th><th>Result</th><th>Units</th><th>Legs &amp; realised CLV</th></tr>")
        for gt in rep.day_tickets:
            pnl_s = f"{gt.pnl:+.2f}u" if gt.pnl is not None else "pending"
            leg_bits = []
            for gl in gt.legs:
                side = _side_label(gl.leg.away, gl.leg.home, gl.leg.market, gl.leg.side, gl.leg.line)
                fin_s = f"{gl.final[0]}-{gl.final[1]}" if gl.final else "pending"
                clv_s = f" | close {_fmt_line(gl.leg.market, gl.close_line)} ({gl.realised_clv:+g} pt)" if gl.close_line is not None and gl.realised_clv is not None else ""
                leg_bits.append(f"[{gl.outcome.upper()}] {escape(side)} ({escape(fin_s)}{escape(clv_s)})")
            parts.append(
                f"<tr><td>{escape(gt.ticket.window)}</td>"
                f"<td>{escape(gt.ticket.label)} ({escape(gt.ticket.book)}, {gt.ticket.combined_american:+.0f})</td>"
                f"<td><b>{escape(gt.outcome.upper())}</b></td><td>{escape(pnl_s)}</td>"
                f"<td>{'<br>'.join(leg_bits)}</td></tr>"
            )
        parts.append("</table>")
    parts.append("</body></html>")
    return "".join(parts)


__all__ = [
    "AuditSummary",
    "CandidateLeg",
    "EXEC_BOOKS",
    "GradedLeg",
    "GradedTicket",
    "LARGE_SLATE_GAMES",
    "MIN_ATS_LINE_EDGE",
    "MIN_PRICE_EDGE",
    "MIN_TOTAL_LINE_EDGE",
    "NOTE",
    "ParlayAuditReport",
    "ParlayReport",
    "ParlayTicket",
    "SHARP_BOOKS",
    "SavedLeg",
    "SavedTicket",
    "SharpSnapshot",
    "build_report",
    "combine_american",
    "grade_snapshots",
    "latest_sharp_snapshots",
    "load_snapshot",
    "render_audit_html",
    "render_audit_text",
    "render_html",
    "render_text",
    "save_snapshot",
    "select_legs",
    "summarize_legs",
    "summarize_tickets",
]
