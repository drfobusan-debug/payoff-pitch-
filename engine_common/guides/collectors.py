"""Live read-only audit collectors that build editorial guides for each league.

Every collector reads only local graded ledgers and audit modules — zero paid
API calls, zero writes to engine ledgers or scoring/pricing logic.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from collections.abc import Callable
from datetime import date as Date
from pathlib import Path
from types import SimpleNamespace

from engine_common.guides.render import (
    CalloutBlock,
    EditorialGuide,
    Section,
    StatCard,
    TableBlock,
)

log = logging.getLogger(__name__)


def _pct(x: float) -> str:
    return f"{100.0 * x:+.1f}%"


def _band_wl(band: object) -> str:
    pnls = getattr(band, "pnls", None)
    if pnls is not None:
        w = sum(1 for p in pnls if p > 0)
        losses = sum(1 for p in pnls if p < 0)
        return f"{w}-{losses}"
    rec = getattr(band, "record", None)
    if isinstance(rec, str):
        return rec
    return f"{getattr(band, 'wins', 0)}-{getattr(band, 'losses', 0)}"


def _units(x: float) -> str:
    return f"{x:+.2f}u"


def _is_recent(latest_date_str: str | None, as_of: Date, max_age_days: int) -> bool:
    if not latest_date_str:
        return False
    try:
        latest = Date.fromisoformat(latest_date_str[:10])
    except ValueError:
        return True
    return (as_of - latest).days <= max_age_days


def _first_existing(*candidates: Path) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def _league_dir(league: str, data_root: Path | None) -> Path:
    if data_root is not None:
        sub = data_root / league
        if sub.exists():
            return sub
        return data_root
    if league == "cfb":
        return Path(os.getenv("CFBE_DATA_DIR", str(Path.home() / ".cfb_engine"))).expanduser()
    if league == "mlb":
        return Path(os.getenv("MLBE_DATA_DIR", str(Path.home() / ".mlb_engine"))).expanduser()
    resolvers = {
        "cbb": ("cbb_engine.config", "data_dir"),
        "nfl": ("nfl_engine.config", "data_dir"),
        "nhl": ("nhl_engine.config", "data_dir"),
        "nba": ("nba_engine.config", "data_dir"),
    }
    mod_name, attr = resolvers[league]
    try:
        mod = __import__(mod_name, fromlist=[attr])
        fn = getattr(mod, attr, None)
        if callable(fn):
            return Path(fn())
    except Exception:
        log.debug("Falling back to default home data dir for %s", league, exc_info=True)
    return Path.home() / f".{league}_engine"


# ---------------------------------------------------------------------------
# CFB
# ---------------------------------------------------------------------------

def build_cfb_guide(
    as_of: Date,
    *,
    data_dir: Path | None = None,
    max_age_days: int = 45,
    include_stale: bool = False,
) -> EditorialGuide | None:
    from cfb_engine.audit import altlines as cfb_alt
    from cfb_engine.audit import ledger as cfb_ledger
    from cfb_engine.audit import probation as cfb_prob
    from engine_runtime import altlines as alt_rt

    root = data_dir or _league_dir("cfb", None)
    ledger_path = _first_existing(root / "audit" / "ledger.csv", root / "ledger.csv")
    if ledger_path is None:
        return None
    entries = [
        e for e in cfb_ledger.load_ledger(ledger_path) if e.result in {"win", "loss", "push"}
    ]
    if not entries:
        return None
    dates = sorted({e.date for e in entries if e.date})
    latest = dates[-1] if dates else None
    if not include_stale and not _is_recent(latest, as_of, max_age_days):
        return None

    tiers = {m.tier: m for m in cfb_ledger.overall_metrics(entries)}
    eng = tiers.get("Buy (S+M)") or cfb_ledger.engine_metrics(entries)
    markets = cfb_ledger.market_metrics(entries)
    prices = cfb_ledger.price_bucket_metrics(entries)
    probs = cfb_prob.probation_rows(entries)

    strong = tiers.get("Strong buy")
    moderate = tiers.get("Moderate buy")
    passes = tiers.get("Pass")

    promoted = [p for p in probs if p.status == "PROMOTE"]
    watching_pos = sorted(
        [p for p in probs if p.status != "PROMOTE" and p.n >= 15 and p.roi > 0 and p.kind != "screen"],
        key=lambda p: p.roi,
        reverse=True,
    )[:5]
    losing_rules = sorted(
        [p for p in probs if p.n >= 40 and p.roi < -0.05 and p.kind != "screen"],
        key=lambda p: p.roi,
    )[:6]
    skip_winners = sorted(
        [p for p in probs if p.kind == "screen" and p.n >= 20 and p.roi < -0.04],
        key=lambda p: p.roi,
    )[:5]

    clvs = [e.clv for e in entries if e.tier in {"Strong buy", "Moderate buy"} and e.clv is not None]
    mean_clv = sum(clvs) / len(clvs) if clvs else 0.0
    beat_clv = sum(1 for c in clvs if c > 0) / len(clvs) if clvs else 0.0

    best_mkt = max(markets, key=lambda m: m.roi) if markets else None
    worst_mkt = min(markets, key=lambda m: m.roi) if markets else None

    stat_cards = (
        StatCard(
            f"{eng.wins}-{eng.losses}",
            "Graded Buys Record",
            f"{_units(eng.units)} · {_pct(eng.roi)} ROI (n={eng.n})",
            "good" if eng.roi > 0 else "warn",
        ),
        StatCard(
            _pct(strong.roi) if strong else "n/a",
            "Strong Buys ROI",
            f"{strong.wins}-{strong.losses} ({_units(strong.units)})" if strong else "",
            "good" if strong and strong.roi > 0 else "default",
        ),
        StatCard(
            f"{100.0 * mean_clv:+.2f}%" if clvs else "n/a",
            "Mean Buy CLV",
            f"{100.0 * beat_clv:.0f}% beat close (n={len(clvs)})" if clvs else "No close read",
            "good" if mean_clv > 0 else "default",
        ),
        StatCard(
            f"{len(promoted)} Promoted",
            "Probation Signals",
            f"{len(probs)} rules & screens tracked",
            "good" if promoted else "default",
        ),
    )

    mkt_rows = tuple(
        (
            m.tier,
            str(m.n),
            f"{m.wins}-{m.losses}-{m.pushes}",
            f"{100.0 * m.win_pct:.1f}%",
            f"{100.0 * m.required_win_pct:.1f}%",
            _units(m.units),
            _pct(m.roi),
        )
        for m in markets
    )
    price_rows = tuple(
        (
            m.tier,
            str(m.n),
            f"{m.wins}-{m.losses}-{m.pushes}",
            _units(m.units),
            _pct(m.roi),
        )
        for m in prices
        if m.n > 0
    )

    pos_table_rows = tuple(
        (
            p.name,
            str(p.n),
            _pct(p.roi),
            f"{_pct(p.first_half)} / {_pct(p.second_half)}",
            p.status,
        )
        for p in (promoted + watching_pos)[:7]
    )
    trap_table_rows = tuple(
        (
            p.name,
            str(p.n),
            _pct(p.roi),
            f"{_pct(p.first_half)} / {_pct(p.second_half)}",
            p.status,
        )
        for p in losing_rules
    )
    screen_rows = tuple(
        (
            p.name,
            str(p.n),
            _pct(p.roi),
            f"{_pct(p.first_half)} / {_pct(p.second_half)}",
            p.status,
        )
        for p in skip_winners
    )

    sections: list[Section] = [
        Section(
            heading="1. Season Scoreboard: Where the CFB Engine Actually Won",
            paragraphs=(
                f"Across {len(entries):,} graded markets through {latest}, live buys sit at "
                f"{eng.wins}-{eng.losses}-{eng.pushes} ({_units(eng.units)}, {_pct(eng.roi)} ROI). "
                + (
                    f"Tier separation held cleanly: Strong buys returned {_pct(strong.roi)} "
                    f"({_units(strong.units)}, n={strong.n}), Moderate buys returned "
                    f"{_pct(moderate.roi)} ({_units(moderate.units)}, n={moderate.n}), and Pass rows "
                    f"bled {_pct(passes.roi)} ({_units(passes.units)}, n={passes.n})."
                    if strong and moderate and passes
                    else ""
                ),
            ),
            table=TableBlock(
                headers=("Market", "Bets", "W-L-P", "Win%", "Break-Even", "Units", "ROI"),
                rows=mkt_rows,
                numeric_cols=frozenset({1, 2, 3, 4, 5, 6}),
            ),
            callout=CalloutBlock(
                title="Market Split Takeaway",
                body=(
                    f"Best market: {best_mkt.tier} ({_pct(best_mkt.roi)}, {_units(best_mkt.units)}). "
                    f"Weakest market: {worst_mkt.tier} ({_pct(worst_mkt.roi)}, {_units(worst_mkt.units)}). "
                    "Lean into the markets beating break-even and keep stake sizes tight on the laggards."
                ),
                tone="good" if best_mkt and best_mkt.roi > 0 else "default",
            )
            if best_mkt and worst_mkt
            else None,
        ),
    ]

    if pos_table_rows:
        sections.append(
            Section(
                heading="2. Signals Earning Trust (Promoted & Positive Watchlist)",
                paragraphs=(
                    "Not every winning early-season trend holds up. The engine tracks each angle across "
                    "first-half and second-half splits before promoting it. Rules marked PROMOTE cleared "
                    "sample-size and consistency bars; WATCHING rules still need more games.",
                ),
                table=TableBlock(
                    headers=("Rule / Angle", "N", "ROI", "1st / 2nd Half", "Status"),
                    rows=pos_table_rows,
                    numeric_cols=frozenset({1, 2, 3}),
                ),
            )
        )

    if trap_table_rows:
        sections.append(
            Section(
                heading="3. Popular Football Myths That Bled Bankrolls",
                paragraphs=(
                    "Casual bettors routinely overpay for flashy passing offenses, marquee defenses on "
                    "the moneyline, and stale line moves. These graded-only bands lost consistently "
                    "across the board:",
                ),
                table=TableBlock(
                    headers=("Losing Angle", "N", "ROI", "1st / 2nd Half", "Status"),
                    rows=trap_table_rows,
                    numeric_cols=frozenset({1, 2, 3}),
                ),
            )
        )

    if screen_rows or price_rows:
        bullets = tuple(
            f"{p.name}: skipped bets lost {_pct(p.roi)} across {p.n} plays "
            f"(halves {_pct(p.first_half)} / {_pct(p.second_half)}, {p.status})."
            for p in skip_winners
        )
        sections.append(
            Section(
                heading="4. Price Buckets & Caution Screens",
                paragraphs=(
                    "Price matters as much as picking the right team. Heavy chalk forces you to risk "
                    "several units to win one, while skip screens flag low-total Unders and weak-vs-weak "
                    "spreads that consistently underperform.",
                ),
                table=TableBlock(
                    headers=("Price Bucket", "Bets", "W-L-P", "Units", "ROI"),
                    rows=price_rows,
                    numeric_cols=frozenset({1, 2, 3, 4}),
                )
                if price_rows
                else None,
                bullets=bullets,
            )
        )

    alt_path = _first_existing(
        root / "audit" / "alt_ledger.csv",
        root / "alt_ledger.csv",
        root / "alt_ledger.jsonl",
    )
    if alt_path is not None:
        alt_rows_raw = cfb_alt.alts(alt_path)
        if alt_rows_raw:
            alt_text = alt_rt.text(alt_rows_raw)[:6]
            sections.append(
                Section(
                    heading="5. Alternate Lines: Buying vs. Selling Points",
                    paragraphs=(
                        "Selling points on alternate lines for a bigger payout rarely compensates for the "
                        "extra vigorish. Stick to the main spread or total unless a key number justifies it.",
                    ),
                    bullets=tuple(alt_text),
                )
            )

    headline = f"{eng.wins}-{eng.losses} buys ({_units(eng.units)}, {_pct(eng.roi)} ROI; {len(promoted)} promoted)"
    return EditorialGuide(
        league="cfb",
        kicker=f"CFB Betting Insights · Periodic Audit Guide ({as_of.isoformat()})",
        title="What the 2026 College Football Data Say — Winners, Myths, and Caution Flags",
        dek=(
            f"Across {len(entries):,} graded markets through {latest}, live buys sit at "
            f"{_pct(eng.roi)} ROI while popular narratives like blind elite-defense moneylines and "
            "flashy passing offenses quietly drained casual bankrolls."
        ),
        byline=f"By the Numbers Desk · {as_of.isoformat()} · Source: Payoff Pitch CFB Engine Audit ({dates[0]} – {latest})",
        footer="Payoff Pitch · CFB Periodic Betting Guide",
        headline_summary=headline,
        stat_cards=stat_cards,
        intro=(
            f"Through {latest}, the Payoff Pitch CFB ledger has graded {len(entries):,} markets "
            f"({eng.n} live buys). This guide translates the raw audit into plain-English takeaways "
            "for the next three weeks of college football betting."
        ),
        sections=tuple(sections),
        checklist_title="The CFB Pre-Bet Checklist",
        checklist=(
            "Favor proven fundamentals (rushing/trench advantages and fair spread prices) over flashy passing hype.",
            "Avoid blindly paying moneyline juice on marquee defenses or heavy chalk (-250 or shorter).",
            "Think twice before forcing Unders on low totals or high-efficiency yards-per-play matchups.",
            "Bet the main number at the best shopped price instead of selling points on alternate lines.",
            "Check starting QB status and late opt-out/injury news before locking in any ticket.",
        ),
        disclaimer=(
            f"Figures come directly from the Payoff Pitch CFB graded ledger ({dates[0]} – {latest}; "
            f"{len(entries):,} rows). Probation rules require sufficient sample size and split-half "
            "consistency before promotion. Informational only; not betting or financial advice."
        ),
        filename_stem="PayoffPitch_CFB_Guide",
    )


# ---------------------------------------------------------------------------
# CBB
# ---------------------------------------------------------------------------

def build_cbb_guide(
    as_of: Date,
    *,
    data_dir: Path | None = None,
    max_age_days: int = 45,
    include_stale: bool = False,
) -> EditorialGuide | None:
    from cbb_engine import audit_report as cbb_ar
    from cbb_engine import pick_audit as cbb_pa
    from engine_runtime import ledger as rt_ledger

    root = data_dir or _league_dir("cbb", None)
    # Support both standard ~/.cbb_engine/ledger/cbb/YYYY-MM-DD and engine-state cbb/ledger/YYYY-MM-DD
    base_dir = root / "ledger" / "cbb"
    if not base_dir.is_dir():
        base_dir = root / "ledger"
    if not base_dir.is_dir():
        return None
    day_dirs = sorted(p for p in base_dir.iterdir() if p.is_dir() and len(p.name) == 10)
    if not day_dirs:
        return None

    rows_by_day: dict[str, list] = {}
    for ddir in day_dirs:
        day_str = ddir.name
        if base_dir == root / "ledger" / "cbb":
            rec = rt_ledger.record(root, "cbb", day_str)
            loaded = list(rec.values())
        else:
            raw_rows = []
            for p in sorted(ddir.glob("*.jsonl"), key=lambda x: x.stat().st_mtime):
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        raw_rows.append(rt_ledger.Row(**json.loads(line)))
            child = {r.supersedes: r for r in raw_rows if r.supersedes}
            rec_map = {}
            for r in raw_rows:
                key = (r.event_id, r.market, r.side, r.line, r.book)
                if r.supersedes or not r.bet_of_record or key in rec_map:
                    continue
                tip, seen = r, {r.row_hash}
                while (nxt := child.get(tip.row_hash)) is not None and nxt.row_hash not in seen:
                    tip = nxt
                    seen.add(tip.row_hash)
                rec_map[key] = tip
            loaded = list(rec_map.values())
        graded = [r for r in loaded if getattr(r, "outcome", None) in {"win", "loss", "push"}]
        if graded:
            rows_by_day[day_str] = graded
    if not rows_by_day:
        return None
    days = sorted(rows_by_day)
    latest = days[-1]
    if not include_stale and not _is_recent(latest, as_of, max_age_days):
        return None

    all_rows = [r for d in days for r in rows_by_day[d]]
    events = {r.event_id for r in all_rows}

    # Beat closing vig: timely pre-tip close_roi(close_consensus, american) > 0, max 1/game
    best_per_game: dict[str, tuple[float, object]] = {}
    for r in all_rows:
        cev = cbb_pa._close_ev(r)
        if cev is None or cev <= 0.0:
            continue
        prev = best_per_game.get(r.event_id)
        if prev is None or cev > prev[0]:
            best_per_game[r.event_id] = (cev, r)
    clv_seg = cbb_ar.segment("close EV > 0 (1/game)", [pair[1] for pair in best_per_game.values()])
    all_seg = cbb_ar.segment("all graded rows", all_rows)
    live_seg = cbb_ar.segment("live buys", cbb_ar.live_buys(all_rows))
    briers = cbb_ar.briers(all_rows)

    # Market-level board breakdown (spreads, totals, moneylines)
    mkt_groups: dict[str, list] = {}
    for r in all_rows:
        mkt_groups.setdefault(r.market, []).append(r)
    mkt_rows = []
    for mkt in sorted(mkt_groups):
        seg = cbb_ar.segment(mkt, mkt_groups[mkt])
        if seg.n:
            mkt_rows.append(
                (
                    mkt,
                    str(seg.n),
                    f"{seg.wins}-{seg.losses}-{seg.pushes}",
                    _units(seg.units),
                    _pct(seg.roi),
                    f"{seg.clv:+.2f}%" if seg.clv_n else "n/a",
                )
            )

    # Simple main-line directional splits (home/away fav/dog ATS, Over/Under)
    def _split_row(label: str, subset: list) -> tuple[str, ...]:
        seg = cbb_ar.segment(label, subset)
        return (
            label,
            str(seg.n),
            f"{seg.wins}-{seg.losses}-{seg.pushes}",
            _units(seg.units),
            _pct(seg.roi),
        )

    ats_rows = [r for r in all_rows if r.market in {"game_ats", "spreads"} and r.line is not None]
    tot_rows = [r for r in all_rows if r.market in {"game_total", "totals"} and r.line is not None]
    split_rows = tuple(
        row
        for row in (
            _split_row("Underdog ATS (getting points)", [r for r in ats_rows if r.line > 0]),
            _split_row("Favorite ATS (laying points)", [r for r in ats_rows if r.line < 0]),
            _split_row("Away Underdog ATS", [r for r in ats_rows if r.line > 0 and r.side == "away"]),
            _split_row("Home Favorite ATS", [r for r in ats_rows if r.line < 0 and r.side == "home"]),
            _split_row("Game Total Over", [r for r in tot_rows if r.side == "over"]),
            _split_row("Game Total Under", [r for r in tot_rows if r.side == "under"]),
        )
        if int(row[1]) > 0
    )

    stat_cards = (
        StatCard(
            f"{len(events):,} Games",
            f"{len(days)} Graded Slates",
            f"{len(all_rows):,} graded lines",
        ),
        StatCard(
            _pct(clv_seg.roi) if clv_seg.n else "n/a",
            "Close EV > 0 (1/Game)",
            f"{clv_seg.wins}-{clv_seg.losses} ({_units(clv_seg.units)}, n={clv_seg.n})"
            if clv_seg.n
            else "No timely closes",
            "good" if clv_seg.n and clv_seg.roi > 0 else "default",
        ),
        StatCard(
            f"{live_seg.wins}-{live_seg.losses}" if live_seg.n else "0 Live Buys",
            "Engine Live Buys",
            f"{_units(live_seg.units)} ({_pct(live_seg.roi)})"
            if live_seg.n
            else "Anchored to consensus",
        ),
        StatCard(
            _pct(all_seg.roi),
            "Blind Board Vig",
            f"Break-even {100.0 * all_seg.breakeven:.1f}%",
            "warn",
        ),
    )

    sections: list[Section] = [
        Section(
            heading="1. The Big Picture: Price-Beating (+CLV) vs. Blind Betting",
            paragraphs=(
                f"Across {len(days)} slates ({days[0]} through {latest}) and {len(events):,} D-I games, "
                f"blindly betting the board loses {_pct(all_seg.roi)} to the vigorish. "
                + (
                    f"By contrast, rows that beat the closing vig (close EV > 0, max 1 per game) went "
                    f"{clv_seg.wins}-{clv_seg.losses}-{clv_seg.pushes} ({_units(clv_seg.units)}, "
                    f"{_pct(clv_seg.roi)} ROI across {clv_seg.n} games). Shopping for a better number "
                    "before tip-off remains the clearest repeatable edge in college basketball."
                    if clv_seg.n
                    else ""
                ),
            ),
            table=TableBlock(
                headers=("Market", "Rows", "W-L-P", "Units", "ROI", "Mean CLV"),
                rows=tuple(mkt_rows[:8]),
                numeric_cols=frozenset({1, 2, 3, 4, 5}),
            ),
        ),
        Section(
            heading="2. Main-Line Splits: Underdogs, Favorites & Totals",
            paragraphs=(
                "College basketball's massive 360-team board creates wide swings between underdogs and "
                "favorites — especially as teams transition from non-conference mismatches into tight "
                "conference rivalries.",
            ),
            table=TableBlock(
                headers=("Directional Split", "Rows", "W-L-P", "Units", "ROI"),
                rows=split_rows,
                numeric_cols=frozenset({1, 2, 3, 4}),
            ),
            callout=CalloutBlock(
                title="Conference-Play Caution",
                body=(
                    "Non-conference blowouts and conference grinders behave like two different sports. "
                    "As familiarity rises in January–March, early-season underdog and Under trends "
                    "tighten quickly — treat probation bands as filters, not auto-bets."
                ),
                tone="warn",
            ),
        ),
    ]

    if briers:
        sections.append(
            Section(
                heading="3. Model vs. Closing Market Calibration (Brier Score)",
                paragraphs=(
                    "Lower Brier scores mean sharper probability calibration. Comparing our model against "
                    "opening and closing consensus shows how efficiently the CBB market prices main lines "
                    "by tip-off.",
                ),
                table=TableBlock(
                    headers=("Market", "Games", "Model Brier", "Open Market", "Closing Line"),
                    rows=tuple(tuple(str(c) for c in r[:5]) for r in briers),
                    numeric_cols=frozenset({1, 2, 3, 4}),
                ),
            )
        )

    headline = (
        f"{len(events):,} games ({len(days)} slates); close EV > 0 picks {clv_seg.wins}-{clv_seg.losses} "
        f"({_pct(clv_seg.roi)} ROI)"
    )
    return EditorialGuide(
        league="cbb",
        kicker=f"CBB Betting Insights · Periodic Audit Guide ({as_of.isoformat()})",
        title="Navigating the College Basketball Board — What the 2026–27 CBB Audit Reveals",
        dek=(
            f"Across {len(events):,} graded D-I games through {latest}, beating the closing number "
            "separated profit from vig while blind favorite and total chasing bled steadily."
        ),
        byline=f"By the Numbers Desk · {as_of.isoformat()} · Source: Payoff Pitch CBB Engine Audit ({days[0]} – {latest})",
        footer="Payoff Pitch · CBB Periodic Betting Guide",
        headline_summary=headline,
        stat_cards=stat_cards,
        intro=(
            f"With {len(days)} graded slates and {len(all_rows):,} archived lines in the books, "
            "this guide distills what is working, what is still on probation, and where casual "
            "college basketball bettors should stay disciplined over the next three weeks."
        ),
        sections=tuple(sections),
        checklist_title="The CBB Pre-Bet Checklist",
        checklist=(
            "Prioritize line shopping: rows beating the closing vig outperformed the blind board dramatically.",
            "Respect the non-conference vs. conference split — don't assume November blowout trends hold in league play.",
            "Be selective with heavy favorites and blind Unders; verify pace, rebounding, and 3-point luck regression.",
            "Keep 2-pick research parlays small until probation samples clear 150+ games.",
            "Skip games with unconfirmed late injury/rotation news or stale lines.",
        ),
        disclaimer=(
            f"Figures come directly from the Payoff Pitch CBB graded ledger ({days[0]} – {latest}; "
            f"{len(all_rows):,} rows across {len(events):,} games). Informational only; not betting "
            "or financial advice."
        ),
        filename_stem="PayoffPitch_CBB_Guide",
    )


# ---------------------------------------------------------------------------
# NFL
# ---------------------------------------------------------------------------

def build_nfl_guide(
    as_of: Date,
    *,
    data_dir: Path | None = None,
    max_age_days: int = 45,
    include_stale: bool = False,
) -> EditorialGuide | None:
    from nfl_engine.audit import ledger as nfl_ledger
    from nfl_engine.audit import tracked as nfl_tracked

    root = data_dir or _league_dir("nfl", None)
    ledger_path = _first_existing(root / "nfl_ledger.csv", root / "ledger.csv")
    if ledger_path is None:
        return None
    all_entries = nfl_ledger.load_ledger(ledger_path)
    graded = [e for e in all_entries if e.result in {"win", "loss", "push"}]
    if not graded:
        return None
    dates = sorted({e.date for e in graded if e.date})
    weeks = sorted({e.week for e in graded if e.week})
    latest = dates[-1] if dates else None
    if not include_stale and not _is_recent(latest, as_of, max_age_days):
        return None

    buys = [e for e in graded if e.tier in {"Strong buy", "Moderate buy"}]
    passes = [e for e in graded if e.tier == "Pass"]
    buy_wins = sum(1 for e in buys if e.result == "win")
    buy_losses = sum(1 for e in buys if e.result == "loss")
    buy_units = sum(e.pnl for e in buys)
    buy_roi = buy_units / len(buys) if buys else 0.0
    pass_units = sum(e.pnl for e in passes)
    pass_roi = pass_units / len(passes) if passes else 0.0

    # Model leans: entries where model_prob > fair_prob (or ev_model > 0)
    leans = [
        e
        for e in graded
        if e.fair_prob is not None and e.model_prob > e.fair_prob
    ]
    lean_by_mkt: dict[str, list] = {}
    for e in leans:
        lean_by_mkt.setdefault(e.market, []).append(e)

    mkt_rows = []
    for mkt in ("moneyline", "spread", "total"):
        sub = lean_by_mkt.get(mkt, [])
        if not sub:
            continue
        w = sum(1 for e in sub if e.result == "win")
        lo = sum(1 for e in sub if e.result == "loss")
        u = sum(e.pnl for e in sub)
        roi = u / len(sub)
        clv_evs = [e.clv_ev for e in sub if e.clv_ev is not None]
        clv_str = _pct(sum(clv_evs) / len(clv_evs)) if clv_evs else "n/a"
        mkt_rows.append((mkt.title(), str(len(sub)), f"{w}-{lo}", _units(u), _pct(roi), clv_str))

    rules = nfl_tracked.tracked(leans) if leans else []
    rule_rows = tuple(
        (
            r.label or r.name,
            str(r.verdict.n),
            f"{r.wins}-{r.losses}",
            _units(r.units),
            _pct(r.verdict.roi),
            f"{_pct(r.verdict.first_half)} / {_pct(r.verdict.second_half)}",
            r.verdict.status,
        )
        for r in rules
    )

    # Screen savings
    screen_buckets: dict[str, list] = {}
    for e in graded:
        for sc in (s.strip() for s in (e.screens or "").split(",") if s.strip()):
            screen_buckets.setdefault(sc, []).append(e)
    screen_rows = tuple(
        (
            sc,
            str(len(sub)),
            _units(-sum(e.pnl for e in sub)),
            _pct(sum(e.pnl for e in sub) / len(sub)),
        )
        for sc, sub in sorted(screen_buckets.items(), key=lambda kv: sum(e.pnl for e in kv[1]))[:6]
    )

    tot_leans = lean_by_mkt.get("total", [])
    tot_units = sum(e.pnl for e in tot_leans)
    tot_roi = tot_units / len(tot_leans) if tot_leans else 0.0
    week_span = f"Weeks {weeks[0]}–{weeks[-1]}" if weeks else f"{dates[0]} – {latest}"

    stat_cards = (
        StatCard(
            f"{len(graded):,} Rows",
            f"NFL {week_span}",
            f"{len(buys)} live buys · {len(passes):,} passes",
        ),
        StatCard(
            f"{buy_wins}-{buy_losses}" if buys else "0 Buys",
            "Live Buys Record",
            f"{_units(buy_units)} ({_pct(buy_roi)} ROI)" if buys else "Strict gating held",
            "good" if buys and buy_roi > 0 else "default",
        ),
        StatCard(
            _pct(tot_roi) if tot_leans else "n/a",
            "Totals Model Leans",
            f"{_units(tot_units)} (n={len(tot_leans)})" if tot_leans else "",
            "good" if tot_leans and tot_roi > 0 else "warn",
        ),
        StatCard(
            _pct(pass_roi),
            "Blind Pass Bleed",
            f"{_units(pass_units)} avoided by passing",
            "warn",
        ),
    )

    sections: list[Section] = [
        Section(
            heading="1. Why the NFL Is the Hardest Market to Beat",
            paragraphs=(
                f"Across {len(graded):,} graded NFL markets ({week_span}), the engine's strict execution "
                f"gates passed {len(passes):,} rows (which would have bled {_units(pass_units)}, "
                f"{_pct(pass_roi)} ROI) and fired on only {len(buys)} live buys. Comparing model leans "
                "across the three core markets shows where edges are thinnest and where real signal lives:",
            ),
            table=TableBlock(
                headers=("Market (Model Leans)", "N", "W-L", "Units", "ROI", "Close EV"),
                rows=tuple(mkt_rows),
                numeric_cols=frozenset({1, 2, 3, 4, 5}),
            ),
        ),
    ]

    if rule_rows:
        sections.append(
            Section(
                heading="2. Monitored NFL Angles: What's Watching vs. Not Yet",
                paragraphs=(
                    "Every monitored rule is graded out of sample across older and newer halves of the "
                    "season. Watch for split-half consistency: an angle that surges early and collapses "
                    "late (such as big +300 moneyline longshots) is variance, not an edge.",
                ),
                table=TableBlock(
                    headers=("Tracked Rule", "N", "W-L", "Units", "ROI", "1st / 2nd Half", "Status"),
                    rows=rule_rows,
                    numeric_cols=frozenset({1, 2, 3, 4, 5}),
                ),
            )
        )

    if screen_rows:
        sections.append(
            Section(
                heading="3. How the Engine's Safety Screens Protected the Bankroll",
                paragraphs=(
                    "Most casual NFL losses come from forcing action when the price has no execution edge "
                    "or fighting a sharp closing line. Here is what the engine's refusal screens blocked:",
                ),
                table=TableBlock(
                    headers=("Refusal Screen", "Blocked Rows", "Units Saved", "Blocked ROI"),
                    rows=screen_rows,
                    numeric_cols=frozenset({1, 2, 3}),
                ),
            )
        )

    headline = (
        f"{week_span}: {len(buys)} live buys ({buy_wins}-{buy_losses}, {_units(buy_units)}); "
        f"Totals leans {_pct(tot_roi)} ({_units(tot_units)})"
    )
    return EditorialGuide(
        league="nfl",
        kicker=f"NFL Betting Insights · Periodic Audit Guide ({as_of.isoformat()})",
        title="Why the NFL Remains the Sharpest Market — And What the 2026 Audit Says Next",
        dek=(
            f"Across {len(graded):,} graded lines ({week_span}), passing on negative-EV spots saved "
            f"{_units(-pass_units)} while Totals outperformed sides and big longshots proved too volatile to trust."
        ),
        byline=f"By the Numbers Desk · {as_of.isoformat()} · Source: Payoff Pitch NFL Engine Audit ({week_span})",
        footer="Payoff Pitch · NFL Periodic Betting Guide",
        headline_summary=headline,
        stat_cards=stat_cards,
        intro=(
            "The NFL attracts the sharpest money and tightest closing lines in sports. "
            f"Through {latest}, this guide distills what held up, what failed, and how casual "
            "bettors should navigate late-season and playoff slates."
        ),
        sections=tuple(sections),
        checklist_title="The NFL Pre-Bet Checklist",
        checklist=(
            "Respect passing: skipping negative-EV and no-execution-edge spots is your biggest bankroll saver.",
            "Favor Totals (especially disciplined Over leans) over forcing thin moneyline or spread sides.",
            "Distrust huge model-vs-market spread gaps — modest disagreements outperform dramatic ones.",
            "Skip +300 moneyline longshot chases; high variance creates illusions that vanish in the second half.",
            "Account for late-season motivation, resting starters, weather, and playoff market efficiency.",
        ),
        disclaimer=(
            f"Figures come directly from the Payoff Pitch NFL graded ledger ({week_span}; "
            f"{len(graded):,} rows). Monitored rules require 100–150+ games and split-half "
            "consistency before changing live behavior. Informational only; not financial advice."
        ),
        filename_stem="PayoffPitch_NFL_Guide",
    )


# ---------------------------------------------------------------------------
# NHL
# ---------------------------------------------------------------------------

def build_nhl_guide(
    as_of: Date,
    *,
    data_dir: Path | None = None,
    max_age_days: int = 45,
    include_stale: bool = False,
) -> EditorialGuide | None:
    from nhl_engine.audit import ledger as nhl_ledger
    from nhl_engine.audit import ledger_report, screens, vsin_picks
    from nhl_engine.data import availability

    root = data_dir or _league_dir("nhl", None)
    ledger_dir = root / "ledger"
    if not ledger_dir.is_dir():
        return None
    files = sorted(ledger_dir.glob("graded_*.json"))
    if not files:
        return None
    all_rows = [r for p in files for r in nhl_ledger.load_rows(p)]
    if not all_rows:
        return None
    nights = sorted({r.slate_date for r in all_rows})
    latest = nights[-1]
    if not include_stale and not _is_recent(latest, as_of, max_age_days):
        return None

    # Build offline B2B & availability context without live NHL API calls
    by_day_games: dict[str, set[tuple[str, str]]] = {}
    for r in all_rows:
        by_day_games.setdefault(r.slate_date, set()).add((r.home, r.away))

    def _schedule(d: Date):
        return [SimpleNamespace(home=h, away=a) for h, a in by_day_games.get(d.isoformat(), ())]

    def _played(d: Date) -> set[str]:
        return {t for g in _schedule(d) for t in (g.home, g.away)}

    avail_records = [
        a for n in nights for a in availability.read_log(root, Date.fromisoformat(n))
    ]
    ctx = screens.Context(
        b2b=screens.b2b_teams(nights, _played),
        late_news=screens.late_news_teams(all_rows, avail_records),
        long_road=screens.long_road_teams(nights, _schedule),
    )

    audit = ledger_report.build(all_rows, None, ctx, scheduled=None, fast=None)
    vsin_all = vsin_picks.load_all(root)

    games_count = sum(len(gs) for gs in by_day_games.values())
    b2b_bands = [b for b in audit.bands if "back-to-back" in b.name.lower()]
    worst_bands = sorted(
        [b for b in audit.bands if b.n >= 100],
        key=lambda b: b.roi,
    )[:6]
    best_bands = sorted(
        [b for b in audit.bands if b.n >= 60 and b.roi > 0],
        key=lambda b: b.roi,
        reverse=True,
    )[:4]

    saved_goalies = sum(s.saved for s in audit.screens if "goalie" in s.name)

    stat_cards = (
        StatCard(
            f"{games_count:,} Games",
            f"{len(nights)} Graded Nights",
            f"{len(all_rows):,} graded lines",
        ),
        StatCard(
            f"{audit.buys.wins}-{audit.buys.losses}",
            "Live Buys Record",
            f"{_units(audit.buys.pnl)} ({_pct(audit.buys.roi)} ROI)",
            "good" if audit.buys.roi > 0 else "warn",
        ),
        StatCard(
            _units(saved_goalies),
            "Saved Waiting on Goalies",
            "Probable + B2B unconfirmed",
            "good" if saved_goalies > 0 else "default",
        ),
        StatCard(
            _pct(audit.sim_buys.roi) if audit.sim_buys.n else "n/a",
            "Unanchored Sim Buys",
            f"{audit.sim_buys.wins}-{audit.sim_buys.losses} ({_units(audit.sim_buys.pnl)})",
            "warn" if audit.sim_buys.roi < 0 else "good",
        ),
    )

    sched_rows = tuple(
        (
            b.name,
            str(b.n),
            _band_wl(b),
            _units(b.units),
            _pct(b.roi),
            b.verdict,
        )
        for b in sorted(b2b_bands, key=lambda x: x.roi, reverse=True)[:6]
    )
    screen_rows = tuple(
        (
            s.name,
            str(s.n),
            _band_wl(s),
            _units(s.saved),
            s.verdict,
        )
        for s in audit.screens
    )
    trap_rows = tuple(
        (
            b.name,
            str(b.n),
            _band_wl(b),
            _units(b.units),
            _pct(b.roi),
            b.verdict,
        )
        for b in worst_bands
    )

    sections: list[Section] = [
        Section(
            heading="1. The Schedule Edge Worth Watching: Rested Teams vs. Back-to-Backs",
            paragraphs=(
                f"Across {len(nights)} graded nights ({nights[0]} – {latest}) and {games_count:,} games, "
                "hockey's built-in variance kept every monitored band in 'no edge' or 'probation'. "
                "Still, fading teams on the second night of a back-to-back stood out as the clearest "
                "schedule filter on the board:",
            ),
            table=TableBlock(
                headers=("Schedule Band", "Bets", "W-L", "Units", "ROI", "Verdict"),
                rows=sched_rows,
                numeric_cols=frozenset({1, 2, 3, 4}),
            ),
        ),
    ]

    if screen_rows:
        sections.append(
            Section(
                heading="2. The Single Easiest Habit: Wait for Confirmed Starting Goalies",
                paragraphs=(
                    "A surprise backup goalie can swing an NHL moneyline by 30–50 cents in seconds. "
                    "The engine's graded-only safety screens show how many units were saved simply by "
                    "refusing to fire before starters were officially confirmed:",
                ),
                table=TableBlock(
                    headers=("Safety Screen", "Buys Hit", "W-L", "Units Saved", "Verdict"),
                    rows=screen_rows,
                    numeric_cols=frozenset({1, 2, 3}),
                ),
            )
        )

    if trap_rows:
        sections.append(
            Section(
                heading="3. Expensive NHL Market Traps (Underdogs, Regulation Lines & Props)",
                paragraphs=(
                    "Blindly hunting hockey underdogs — especially 60-minute regulation dogs and home "
                    "puck-line dogs — alongside high-vig player and goalie props drained bankrolls "
                    "far faster than standard vig:",
                ),
                table=TableBlock(
                    headers=("Losing Band", "Bets", "W-L", "Units", "ROI", "Verdict"),
                    rows=trap_rows,
                    numeric_cols=frozenset({1, 2, 3, 4}),
                ),
                bullets=tuple(
                    f"Best positive side splits (still 'no edge' after vig): {b.name} "
                    f"({_band_wl(b)}, {_units(b.units)}, {_pct(b.roi)})."
                    for b in best_bands[:3]
                ),
            )
        )

    if audit.alts:
        alt_rows = tuple(tuple(str(c) for c in row[:6]) for row in audit.alts[:6])
        sections.append(
            Section(
                heading="4. Alternate Lines: Selling Goals Costs a Fortune",
                paragraphs=(
                    "Selling 0.5 to 1 goal on alternate puck lines or alternate totals for a juicier "
                    "payout is one of the worst taxes on the sportsbook menu:",
                ),
                table=TableBlock(
                    headers=("Alternate Cut", "Games", "Bets", "W-L-P", "Units", "ROI"),
                    rows=alt_rows,
                    numeric_cols=frozenset({1, 2, 3, 4, 5}),
                ),
            )
        )

    vsin_note = ""
    if vsin_all:
        vw = sum(1 for p in vsin_all if p.outcome == "win")
        vl = sum(1 for p in vsin_all if p.outcome == "loss")
        vsin_note = f" Tracked VSiN NHL Best Bets sit at {vw}-{vl} across {vw + vl} graded picks."

    headline = (
        f"{games_count} games ({len(nights)} nights); buys {audit.buys.wins}-{audit.buys.losses} "
        f"({_pct(audit.buys.roi)}); waiting on goalies saved {_units(saved_goalies)}"
    )
    return EditorialGuide(
        league="nhl",
        kicker=f"NHL Betting Insights · Periodic Audit Guide ({as_of.isoformat()})",
        title="Why Hockey Punishes Casual Instincts — And What the 2026–27 NHL Data Say Next",
        dek=(
            f"Across {games_count:,} games and {len(all_rows):,} graded lines through {latest}, "
            "unconfirmed goalies, puck-line longshots, and selling alternate goals drove the biggest leaks."
        ),
        byline=f"By the Numbers Desk · {as_of.isoformat()} · Source: Payoff Pitch NHL Engine Audit ({nights[0]} – {latest})",
        footer="Payoff Pitch · NHL Periodic Betting Guide",
        headline_summary=headline,
        stat_cards=stat_cards,
        intro=(
            f"Through {len(nights)} graded NHL nights, empty-net swings and tight closing lines "
            f"remind bettors that hockey profit starts with leak prevention.{vsin_note}"
        ),
        sections=tuple(sections),
        checklist_title="The NHL Pre-Bet Checklist",
        checklist=(
            "Wait for officially confirmed starting goalies before betting — especially on back-to-backs.",
            "Stop backing tired teams on the second night of a back-to-back without a steep price discount.",
            "Stick to main moneylines and main totals; skip selling goals on alternate puck lines and totals.",
            "Avoid blindly hunting 60-minute regulation underdogs and home puck-line underdogs.",
            "Watch out for high-vig goalie-save and anytime-goal props whose short-term streaks revert sharply.",
        ),
        disclaimer=(
            f"Figures come directly from the Payoff Pitch NHL graded ledger ({nights[0]} – {latest}; "
            f"{len(all_rows):,} rows across {games_count:,} games). Informational only; not financial advice."
        ),
        filename_stem="PayoffPitch_NHL_Guide",
    )


# ---------------------------------------------------------------------------
# NBA
# ---------------------------------------------------------------------------

def build_nba_guide(
    as_of: Date,
    *,
    data_dir: Path | None = None,
    max_age_days: int = 45,
    include_stale: bool = False,
) -> EditorialGuide | None:
    from engine_runtime import altlines as alt_rt
    from nba_engine import cli as nba_cli
    from nba_engine.audit import altlines as nba_alt
    from nba_engine.audit import darko_bands, schedule_bands, scorecard
    from nba_engine.audit import ledger as nba_ledger
    from nba_engine.audit import props as prop_reads

    root = data_dir or _league_dir("nba", None)
    days = nba_cli._ledger_days(root, None, None)
    if not days:
        return None
    rows = []
    for d in days:
        p = nba_ledger.graded_path(root, d)
        if p.exists():
            rows.extend(nba_ledger.load(p))
    if not rows:
        return None
    latest = days[-1].isoformat()
    if not include_stale and not _is_recent(latest, as_of, max_age_days):
        return None

    tables = scorecard.tables(rows, draws=200)
    board_tbl = {m.label: m for m in tables.get("board", [])}
    gate_tbl = {m.label: m for m in tables.get("gate", [])}

    prop_lines = prop_reads.lines(rows, data_dir=root)
    sched_reads = schedule_bands.read_bands(rows, schedule_bands.schedule_from(root, rows))
    darko_reads = darko_bands.read_bands(root, rows)
    alt_summary = alt_rt.text(nba_alt.alts(rows))

    games_n = len({r.event_id for r in rows})
    news_pending = gate_tbl.get("refused:news_pending")
    alt_ats = board_tbl.get("board:alt_ats")
    game_ats = board_tbl.get("board:game_ats")

    # Parse headline prop Under/Over lines directly from prop_reads output
    main_prop_rows = []
    oos_prop_rows = []
    in_oos = False
    for line in prop_lines:
        if "forward OOS" in line:
            in_oos = True
            continue
        if line.startswith("[watched"):
            break
        if "units" in line and "ROI" in line:
            # Structured cleanly for display as concise bullet/table
            (oos_prop_rows if in_oos else main_prop_rows).append(line.strip())

    board_rows = tuple(
        (
            m.label.replace("board:", ""),
            str(m.n),
            f"{m.wins}-{m.losses}-{m.pushes}",
            _pct(m.roi),
            _pct(m.mean_clv_ev),
        )
        for m in sorted(tables.get("board", []), key=lambda x: x.roi, reverse=True)
        if m.n > 0
    )

    stat_cards = (
        StatCard(
            f"{games_n:,} Games",
            f"{len(days)} Graded Slates",
            f"{len(rows):,} graded lines",
        ),
        StatCard(
            _pct(game_ats.roi) if game_ats else "n/a",
            "Main Spread Vig",
            f"Close EV {_pct(game_ats.mean_clv_ev)}" if game_ats else "",
        ),
        StatCard(
            _pct(alt_ats.roi) if alt_ats else "n/a",
            "Alt Spreads Bleed",
            f"Close EV {_pct(alt_ats.mean_clv_ev)}" if alt_ats else "",
            "warn",
        ),
        StatCard(
            _pct(news_pending.roi) if news_pending else "n/a",
            "Unsettled Injury Rows",
            f"{news_pending.n:,} news-pending passes" if news_pending else "Clean news gate",
            "warn" if news_pending else "default",
        ),
    )

    sections: list[Section] = [
        Section(
            heading="1. The NBA Board Menu: Main Lines vs. High-Vig Traps",
            paragraphs=(
                f"Across {len(days)} slates ({days[0]} – {latest}) and {games_n:,} games, main NBA "
                "game and first-half markets remain sharply priced around -3.5% to -4.3% vig, while "
                "player props and alternate-line ladders quietly charge far more:",
            ),
            table=TableBlock(
                headers=("Market", "Rows", "W-L-P", "Blind ROI", "Close EV"),
                rows=board_rows[:10],
                numeric_cols=frozenset({1, 2, 3, 4}),
            ),
        ),
    ]

    if main_prop_rows:
        sections.append(
            Section(
                heading="2. The Player-Prop 'Over Tax' & Selective PRA Unders",
                paragraphs=(
                    "Sportsbooks shade player-prop Overs heavily because casual bettors love cheering for "
                    "points, rebounds, and threes — while blowouts, foul trouble, and early benchings "
                    "naturally help Unders. Below is the live main-line prop read:",
                ),
                bullets=tuple(main_prop_rows[:7]),
                callout=CalloutBlock(
                    title="Forward Out-of-Sample DARKO + CLV Watch",
                    body=(
                        " | ".join(oos_prop_rows[:3])
                        if oos_prop_rows
                        else "Selective PRA Unders pairing DARKO projections with positive CLV remain on probation."
                    ),
                    tone="good",
                ),
            )
        )

    if alt_summary:
        sections.append(
            Section(
                heading="3. Alternate Lines: Selling Points Costs Nearly Double",
                paragraphs=(
                    "Buying or selling points around the main NBA spread or total rarely beats the vig, "
                    "and selling points for a juicier payout consistently bleeds the worst:",
                ),
                bullets=tuple(alt_summary[:8]),
            )
        )

    prob_bullets: list[str] = []
    for r in sched_reads:
        if r.n > 0:
            prob_bullets.append(
                f"Schedule ({r.name}): {_band_wl(r)} ({_units(r.units)}, {_pct(r.roi)}, {r.verdict})."
            )
    for r in darko_reads:
        if r.n > 0:
            prob_bullets.append(
                f"DARKO star-out ({r.name}): {_band_wl(r)} ({_units(r.units)}, {_pct(r.roi)}, {r.verdict})."
            )
    if prob_bullets:
        sections.append(
            Section(
                heading="4. Injury News, Star-Out Totals & Rest Spots (Probation)",
                paragraphs=(
                    "Late NBA load-management scratches move lines fast. Never bet into unresolved injury "
                    "reports, and treat small-sample star-out and rest trends with patience:",
                ),
                bullets=tuple(prob_bullets[:8]),
            )
        )

    headline = (
        f"{games_n} games ({len(days)} slates, {len(rows):,} lines); "
        f"main spreads {_pct(game_ats.roi) if game_ats else 'n/a'} vs alt spreads "
        f"{_pct(alt_ats.roi) if alt_ats else 'n/a'}"
    )
    return EditorialGuide(
        league="nba",
        kicker=f"NBA Betting Insights · Periodic Audit Guide ({as_of.isoformat()})",
        title="The NBA 'Over Tax' — And What the 2026–27 Audit Says Before the Next Stretch",
        dek=(
            f"Across {games_n:,} games and {len(rows):,} graded lines through {latest}, player-prop "
            "Overs and alternate-line ladders carried the steepest vig while selective Unders and "
            "waiting for injury reports protected bankrolls."
        ),
        byline=f"By the Numbers Desk · {as_of.isoformat()} · Source: Payoff Pitch NBA Engine Audit ({days[0]} – {latest})",
        footer="Payoff Pitch · NBA Periodic Betting Guide",
        headline_summary=headline,
        stat_cards=stat_cards,
        intro=(
            f"With {len(days)} graded NBA slates logged since {days[0]}, this guide translates "
            "the board baseline, prop Over/Under split, alternate-line tax, and injury/rest probation "
            "trackers into practical rules for the next three weeks."
        ),
        sections=tuple(sections),
        checklist_title="The NBA Pre-Bet Checklist",
        checklist=(
            "Stop paying the player-prop Over tax; lean selective Unders (especially inflated PRA lines) and shop prices.",
            "Wait for official 30-minute pre-tip injury reports — unsettled injury games bleed worse than the board.",
            "Skip alternate-line ladders where you sell points for a bigger payout; stick to main spreads and totals.",
            "Don't auto-fire Overs when a defensive anchor sits — books already adjust totals upward.",
            "Treat small-sample rest and individual-player streaks as watchlists until they clear 150+ games.",
        ),
        disclaimer=(
            f"Figures come directly from the Payoff Pitch NBA graded ledger ({days[0]} – {latest}; "
            f"{len(rows):,} rows across {games_n:,} games). Informational only; not financial advice."
        ),
        filename_stem="PayoffPitch_NBA_Guide",
    )


# ---------------------------------------------------------------------------
# MLB
# ---------------------------------------------------------------------------

def build_mlb_guide(
    as_of: Date,
    *,
    data_dir: Path | None = None,
    max_age_days: int = 45,
    include_stale: bool = False,
) -> EditorialGuide | None:
    root = data_dir or _league_dir("mlb", None)
    ledger_path = _first_existing(root / "audit" / "ledger.csv", root / "ledger.csv")
    if ledger_path is None:
        return None
    with ledger_path.open(encoding="utf-8", newline="") as fh:
        raw_rows = list(csv.DictReader(fh))
    graded = [r for r in raw_rows if (r.get("result") or "").lower() in {"win", "loss", "push"}]
    if not graded:
        return None
    dates = sorted({(r.get("date") or "")[:10] for r in graded if r.get("date")})
    latest = dates[-1] if dates else None
    if not include_stale and not _is_recent(latest, as_of, max_age_days):
        return None

    def _agg(sub: list[dict[str, str]]) -> tuple[int, int, int, int, float, float]:
        w = sum(1 for r in sub if r["result"].lower() == "win")
        lo = sum(1 for r in sub if r["result"].lower() == "loss")
        pu = sum(1 for r in sub if r["result"].lower() == "push")
        u = sum(float(r.get("pnl") or 0.0) for r in sub)
        roi = u / len(sub) if sub else 0.0
        return len(sub), w, lo, pu, u, roi

    buys = [r for r in graded if r.get("tier") in {"Strong buy", "Moderate buy"}]
    passes = [r for r in graded if r.get("tier") == "Pass"]
    bn, bw, bl, bp, bu, broi = _agg(buys)
    pn, _, _, _, pu_tot, proi = _agg(passes)

    by_mkt: dict[str, list[dict[str, str]]] = {}
    for r in buys or graded:
        by_mkt.setdefault(r.get("market") or "unknown", []).append(r)
    mkt_rows = []
    for mkt, sub in sorted(by_mkt.items(), key=lambda kv: -len(kv[1]))[:8]:
        n, w, lo, p_, u, roi = _agg(sub)
        mkt_rows.append((mkt, str(n), f"{w}-{lo}-{p_}", _units(u), _pct(roi)))

    stat_cards = (
        StatCard(
            f"{len(graded):,} Rows",
            f"MLB Season ({len(dates)} Days)",
            f"{bn} live buys · {pn:,} passes",
        ),
        StatCard(
            f"{bw}-{bl}" if bn else "0 Buys",
            "Live Buys Record",
            f"{_units(bu)} ({_pct(broi)} ROI)" if bn else "",
            "good" if bn and broi > 0 else "warn",
        ),
        StatCard(
            _pct(proi) if pn else "n/a",
            "Passed Rows ROI",
            f"{_units(pu_tot)} avoided",
            "warn",
        ),
        StatCard(
            latest or "n/a",
            "Latest Graded Slate",
            f"Since {dates[0]}",
        ),
    )

    headline = f"{bw}-{bl} buys ({_units(bu)}, {_pct(broi)} ROI across {len(dates)} slates)"
    return EditorialGuide(
        league="mlb",
        kicker=f"MLB Betting Insights · Periodic Audit Guide ({as_of.isoformat()})",
        title="Inside the MLB Ledger — What the Season Data Say for the Next Three Weeks",
        dek=(
            f"Across {len(dates)} graded slates ({dates[0]} – {latest}), live buys sit at "
            f"{bw}-{bl} ({_units(bu)}, {_pct(broi)} ROI) while passing on thin spots protected the bankroll."
        ),
        byline=f"By the Numbers Desk · {as_of.isoformat()} · Source: Payoff Pitch MLB Engine Audit ({dates[0]} – {latest})",
        footer="Payoff Pitch · MLB Periodic Betting Guide",
        headline_summary=headline,
        stat_cards=stat_cards,
        intro=(
            f"Baseball's 162-game marathon rewards discipline over hot-hand narratives. "
            f"Through {latest}, here is how the MLB engine's live buys and markets have performed."
        ),
        sections=(
            Section(
                heading="1. Market-by-Market Performance",
                paragraphs=(
                    "Comparing ROI across moneylines, run lines, totals, and player props highlights "
                    "where the model is clearing the vigorish and where variance dominates:",
                ),
                table=TableBlock(
                    headers=("Market", "Bets", "W-L-P", "Units", "ROI"),
                    rows=tuple(mkt_rows),
                    numeric_cols=frozenset({1, 2, 3, 4}),
                ),
            ),
        ),
        checklist_title="The MLB Pre-Bet Checklist",
        checklist=(
            "Wait for confirmed starting lineups and starting pitchers before locking in game or prop bets.",
            "Respect bullpen workload, ballpark weather/wind, and umpire/run-environment shifts.",
            "Shop for the best moneyline price — saving 5 to 10 cents compounds fast over 162 games.",
            "Avoid chasing single-week pitcher or batter streaks without underlying Statcast support.",
            "Pass freely when no market clears the execution-edge bar.",
        ),
        disclaimer=(
            f"Figures come directly from the Payoff Pitch MLB graded ledger ({dates[0]} – {latest}; "
            f"{len(graded):,} rows). Informational only; not betting or financial advice."
        ),
        filename_stem="PayoffPitch_MLB_Guide",
    )


COLLECTORS: dict[str, Callable[..., EditorialGuide | None]] = {
    "cfb": build_cfb_guide,
    "cbb": build_cbb_guide,
    "nfl": build_nfl_guide,
    "nhl": build_nhl_guide,
    "nba": build_nba_guide,
    "mlb": build_mlb_guide,
}


def collect_guide(
    league: str,
    as_of: Date,
    *,
    data_root: Path | None = None,
    max_age_days: int = 45,
    include_stale: bool = False,
) -> EditorialGuide | None:
    key = league.lower().strip()
    fn = COLLECTORS.get(key)
    if fn is None:
        raise ValueError(f"Unknown league: {league!r}")
    data_dir = _league_dir(key, data_root)
    try:
        return fn(
            as_of,
            data_dir=data_dir,
            max_age_days=max_age_days,
            include_stale=include_stale,
        )
    except Exception:  # noqa: BLE001 — one broken league must not block the others
        log.exception("Failed building %s editorial guide from %s", key, data_dir)
        return None
