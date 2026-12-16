"""Card renderers: terminal card, markdown brief, Excel workbook (outputs plan §2).

Every row on the card carries its gate stamps; buys are the ``pass_gate`` rows
with a non-Pass tier. Period markets and any market outside
``GateParams.live_markets`` show as "Period read"/"probation" -- priced and
graded, never a buy.
"""

from __future__ import annotations

from collections import Counter
from datetime import date as Date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from nhl_engine.audit.ledger import LedgerRow
from nhl_engine.audit.skater_watch import REACTION_LABELS, SkaterWatchReport
from nhl_engine.market.pricing import is_prop
from nhl_engine.pipeline import GameCard, SlateCard

_ORDER = [
    "game_ml",
    "game_ml3",
    "game_pl",
    "game_pl_alt",
    "game_total",
    "game_total_alt",
    "team_total",
    "team_total_alt",
]


def _fmt_line(r: LedgerRow) -> str:
    if r.line is None:
        return ""
    return f"{r.line:+.1f}" if "pl" in r.market else f"{r.line:.1f}"


def _sel(r: LedgerRow) -> str:
    ent = f" {r.entity}" if r.entity and r.entity not in (r.side,) else ""
    return f"{r.side}{ent} {_fmt_line(r)}".strip()


def _american(x: float) -> str:
    return f"{x:+.0f}"


def _game_header(g: GameCard) -> list[str]:
    s = g.summary
    hi, ai = g.home_in, g.away_in
    return [
        f"{g.matchup}   {ai.code} {ai.games}gp  {hi.code} {hi.games}gp",
        f"  home win {s['home_win']:.3f}  reg {s['home_reg_win']:.3f}/{s['draw_reg']:.3f} draw"
        f"  exp {s['exp_away']:.2f}-{s['exp_home']:.2f} total {s['exp_total']:.2f}"
        f"  P1/P2/P3 {s['p1_exp_total']:.2f}/{s['p2_exp_total']:.2f}/{s['p3_exp_total']:.2f}",
        f"  goalies {ai.starter.name} ({ai.starter.status}, {ai.starter.gsax60:+.2f} GSAx/60)"
        f" vs {hi.starter.name} ({hi.starter.status}, {hi.starter.gsax60:+.2f})",
        f"  5v5 xGF/xGA {ai.rates.get('xgf60_5v5', 0):.2f}/{ai.rates.get('xga60_5v5', 0):.2f}"
        f" | {hi.rates.get('xgf60_5v5', 0):.2f}/{hi.rates.get('xga60_5v5', 0):.2f}"
        f"   PP {ai.rates.get('pp_xgf60', 0):.1f}/{hi.rates.get('pp_xgf60', 0):.1f}"
        f" PK {ai.rates.get('pk_xga60', 0):.1f}/{hi.rates.get('pk_xga60', 0):.1f}",
        f"  lineup: {ai.lineup_source} | {hi.lineup_source}",
    ]


def _bet(r: LedgerRow) -> str:
    if r.bet_prob is None or abs(r.bet_prob - r.model_prob) < 5e-4:
        return ""
    return f" bet {r.bet_prob:.3f}"


def _row_line(r: LedgerRow) -> str:
    gates = "pass_gate" if r.pass_gate else ",".join(r.gates)
    return (
        f"    {r.market:<15s} {_sel(r):<22s} {_american(r.american):>6s} {r.book:<14s}"
        f" model {r.model_prob:.3f}{_bet(r)} mkt {r.consensus:.3f} edge {r.edge:+.3f} EV {r.ev:+.3f}"
        f"  {r.tier:<12s} {gates}"
    )


def _watch_summary_lines(watch: SkaterWatchReport | None) -> list[str]:
    if watch is None:
        return []
    lines = [
        f"STAR-OUT (RAPM/MoneyPuck) & DAILY +CLV WATCH (graded-only; {watch.impact_source})",
    ]
    if watch.star_out_games:
        for s in watch.star_out_games:
            mv = f"{s.actual_total_move:+.2f}g" if s.actual_total_move is not None else "n/a"
            stale = " [STALE]" if s.is_stale else ""
            lines.append(
                f"  STAR-OUT {s.matchup:<10s} [{REACTION_LABELS.get(s.reaction, s.reaction.upper()):<28s}] est {s.est_total_delta:+.2f}g"
                f" vs mkt {mv} -> {s.best_quote}{stale} | {'; '.join(s.missing)}"
            )
    else:
        lines.append("  STAR-OUT: none tonight")
    if watch.pos_clv_games:
        for c in watch.pos_clv_games[:10]:
            mv = f"move {c.move_prob * 100:+.1f}%" if c.move_prob is not None else ""
            sev = f"stale EV {c.stale_ev * 100:+.1f}%" if c.stale_ev > 0 else ""
            detail = ", ".join(x for x in (c.kind, mv, sev) if x)
            lines.append(
                f"  +CLV     {c.matchup:<10s} {c.selection:<16s} {_american(c.american):>5s}"
                f" {c.book:<11s} ({detail})"
            )
    else:
        lines.append("  +CLV: none tonight")
    if watch.b2b_fav_games:
        for b in watch.b2b_fav_games:
            u_flag = " [+CLV]" if b.under_pos_clv else ""
            ml_flag = " [+CLV]" if b.ml_pos_clv else ""
            lines.append(
                f"  B2B-FAV  {b.matchup:<10s} ({b.away_team} B2B vs rested {b.home_team})"
                f" {b.under_quote}{u_flag} | {b.ml_quote}{ml_flag}"
            )
    else:
        lines.append("  B2B-FAV: none tonight")
    if watch.audit_rows:
        lines.append("  AUDIT (season-to-date, graded-only):")
        for a in watch.audit_rows:
            clv_s = f"CLV {a.avg_clv * 100:+.1f}%" if a.avg_clv is not None else "CLV n/a"
            lines.append(
                f"    {a.name:<26s} [{a.split:<6s}] n={a.n:<3d} {a.record:<7s}"
                f" {a.units:+6.2f}u ({a.roi * 100:+5.1f}%) {clv_s} [{a.verdict}]"
            )
    lines.append("")
    return lines


def _watch_game_lines(matchup: str, watch: SkaterWatchReport | None) -> list[str]:
    if watch is None:
        return []
    out: list[str] = []
    for s in watch.star_out_games:
        if s.matchup == matchup:
            mv = f"{s.actual_total_move:+.2f}g" if s.actual_total_move is not None else "n/a"
            stale = " [STALE]" if s.is_stale else ""
            out.append(
                f"  [STAR-OUT WATCH: {REACTION_LABELS.get(s.reaction, s.reaction.upper())}] {s.source} est {s.est_total_delta:+.2f}g"
                f" vs mkt {mv} -> {s.best_quote}{stale} ({'; '.join(s.missing)})"
            )
    for b in watch.b2b_fav_games:
        if b.matchup == matchup:
            u_flag = " [+CLV]" if b.under_pos_clv else ""
            ml_flag = " [+CLV]" if b.ml_pos_clv else ""
            out.append(
                f"  [B2B RESTED FAV WATCH] {b.away_team} B2B vs rested {b.home_team}: "
                f"{b.under_quote}{u_flag} | {b.ml_quote}{ml_flag}"
            )
    clvs = [c for c in watch.pos_clv_games if c.matchup == matchup]
    if clvs:
        desc = "; ".join(
            f"{c.selection} {_american(c.american)} {c.book} ({c.kind})" for c in clvs[:4]
        )
        out.append(f"  [+CLV WATCH] {desc}")
    return out


def render_card(card: SlateCard, *, watch: SkaterWatchReport | None = None) -> str:
    lines = [
        f"NHL card {card.slate_date}  [{card.tag}]  priced {card.priced_at}  prior {card.prior_version}",
        *([card.level_note] if card.level_note else []),
        "",
    ]
    buys = [r for r in card.rows if r.is_buy]
    lines.append(f"BUYS ({len(buys)})")
    for r in sorted(buys, key=lambda r: -r.edge):
        lines.append(f"  {r.matchup:<10s}" + _row_line(r).lstrip())
    if not buys:
        lines.append("  none")
    lines.append("")
    lines.extend(_watch_summary_lines(watch))
    for g in card.games:
        lines.extend(_game_header(g))
        lines.extend(_watch_game_lines(g.matchup, watch))
        game_rows = sorted(
            [r for r in g.rows if not r.market.startswith("p") and not is_prop(r.market)],
            key=lambda r: (
                _ORDER.index(r.market) if r.market in _ORDER else 99,
                r.line or 0,
                r.side,
            ),
        )
        for r in game_rows:
            lines.append(_row_line(r))
        period = [r for r in g.rows if r.market.startswith("p")]
        if period:
            lines.append(
                f"    Period read ({len(period)} rows, probation): "
                + ", ".join(
                    f"{r.market} {_sel(r)} {r.edge:+.3f}"
                    for r in sorted(period, key=lambda r: -abs(r.edge))[:6]
                )
            )
        prop_rows = [r for r in g.rows if is_prop(r.market)]
        if prop_rows:
            lines.append(f"    Props read ({len(prop_rows)} rows, research_only -- not bettable):")
            for r in sorted(prop_rows, key=lambda r: -abs(r.edge))[:8]:
                lines.append(
                    f"      {r.market:<8s} {_sel(r):<30s} {_american(r.american):>6s} {r.book:<12s}"
                    f" model {r.model_prob:.3f} mkt {r.consensus:.3f} edge {r.edge:+.3f}"
                )
        lines.append("")
    if card.unpriced:
        lines.append("UNPRICED: " + "; ".join(card.unpriced))
    gate_counts = Counter(g for r in card.rows for g in r.gates)
    lines.append("gates: " + ", ".join(f"{k} {v}" for k, v in gate_counts.most_common()))
    return "\n".join(lines) + "\n"


def render_brief(card: SlateCard, *, watch: SkaterWatchReport | None = None) -> str:
    buys = [r for r in card.rows if r.is_buy]
    out = [f"# NHL brief {card.slate_date} ({card.tag})", ""]
    out.append(
        f"{len(card.games)} games priced, {len(card.rows)} selections read from one joint sim per game, {len(buys)} buys."
    )
    out.append("")
    if buys:
        out.append(
            "| game | market | selection | price | book | model | bet | market | edge | tier |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(buys, key=lambda r: -r.edge):
            out.append(
                f"| {r.matchup} | {r.market} | {_sel(r)} | {_american(r.american)} | {r.book} |"
                f" {r.model_prob:.3f} | {r.bet_prob if r.bet_prob is not None else r.model_prob:.3f} |"
                f" {r.consensus:.3f} | {r.edge:+.3f} | {r.tier} |"
            )
        out.append("")
    if watch is not None and (watch.star_out_games or watch.pos_clv_games or watch.b2b_fav_games):
        out.append("## Star-Out (RAPM/MoneyPuck) & +CLV Watch (graded-only)")
        for s in watch.star_out_games:
            mv = f"{s.actual_total_move:+.2f}g" if s.actual_total_move is not None else "n/a"
            out.append(
                f"- **{s.matchup} — {REACTION_LABELS.get(s.reaction, s.reaction.upper())}** ({s.source} est {s.est_total_delta:+.2f}g "
                f"vs mkt {mv} -> {s.best_quote}): {'; '.join(s.missing)}"
            )
        for c in watch.pos_clv_games[:10]:
            out.append(
                f"- **+CLV {c.matchup}**: {c.selection} {_american(c.american)} ({c.book}, {c.kind})"
            )
        for b in watch.b2b_fav_games:
            u_flag = " [+CLV]" if b.under_pos_clv else ""
            ml_flag = " [+CLV]" if b.ml_pos_clv else ""
            out.append(
                f"- **B2B Rested Fav {b.matchup}**: {b.under_quote}{u_flag} | {b.ml_quote}{ml_flag}"
            )
        out.append("")
    out.append("## Games")
    star_map = {s.matchup: s for s in watch.star_out_games} if watch else {}
    b2b_map = {b.matchup: b for b in watch.b2b_fav_games} if watch else {}
    clv_map: dict[str, list[str]] = {}
    if watch:
        for c in watch.pos_clv_games:
            clv_map.setdefault(c.matchup, []).append(f"{c.selection} {_american(c.american)} {c.book}")
    for g in card.games:
        s = g.summary
        tags = []
        if g.matchup in star_map:
            st = star_map[g.matchup]
            tags.append(f"Star-Out: {REACTION_LABELS.get(st.reaction, st.reaction.upper())} ({st.lean})")
        if g.matchup in b2b_map:
            bf = b2b_map[g.matchup]
            tags.append(f"B2B Rested Fav ({bf.under_quote}{' +CLV' if bf.under_pos_clv else ''}; {bf.ml_quote}{' +CLV' if bf.ml_pos_clv else ''})")
        if g.matchup in clv_map:
            tags.append("+CLV: " + ", ".join(clv_map[g.matchup][:2]))
        suffix = (" | " + " | ".join(tags)) if tags else ""
        out.append(
            f"- **{g.matchup}** home {s['home_win']:.1%}, total {s['exp_total']:.2f}; "
            f"{g.away_in.starter.name} ({g.away_in.starter.status}) vs {g.home_in.starter.name} ({g.home_in.starter.status}){suffix}"
        )
    if card.unpriced:
        out.append("")
        out.append("Unpriced: " + "; ".join(card.unpriced))
    out.append("")
    out.append(
        "Period markets and alternates are priced for the ledger only (probation) until ~100 graded rows per market."
    )
    return "\n".join(out) + "\n"


_COLS = [
    "matchup",
    "market",
    "side",
    "entity",
    "line",
    "ot_rule",
    "book",
    "american",
    "books",
    "consensus",
    "model_prob",
    "bet_prob",
    "push_prob",
    "edge",
    "ev",
    "tier",
    "pass_gate",
    "gates",
    "kelly",
    "away_goalie",
    "home_goalie",
    "goalie_status",
    "lineup_source",
    "priced_at",
    "card_tag",
]


def write_excel(card: SlateCard, path: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Buys"
    ws.append(_COLS)
    for r in sorted((r for r in card.rows if r.is_buy), key=lambda r: -r.edge):
        ws.append(_cells(r))
    all_ws = wb.create_sheet("All")
    all_ws.append(_COLS)
    for r in card.rows:
        all_ws.append(_cells(r))
    gm = wb.create_sheet("Games")
    keys = [
        "home_win",
        "home_reg_win",
        "draw_reg",
        "went_so",
        "exp_away",
        "exp_home",
        "exp_total",
        "sd_total",
        "p1_exp_total",
        "p2_exp_total",
        "p3_exp_total",
    ]
    gm.append(
        ["matchup", "away_goalie", "away_status", "home_goalie", "home_status", "lineup"] + keys
    )
    for g in card.games:
        gm.append(
            [
                g.matchup,
                g.away_in.starter.name,
                g.away_in.starter.status,
                g.home_in.starter.name,
                g.home_in.starter.status,
                f"{g.away_in.lineup_source} | {g.home_in.lineup_source}",
            ]
            + [round(g.summary[k], 4) for k in keys]
        )
    for sheet in wb.worksheets:
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for i, _ in enumerate(sheet[1], start=1):
            sheet.column_dimensions[get_column_letter(i)].width = 14
        sheet.freeze_panes = "A2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def _cells(r: LedgerRow) -> list[object]:
    return [
        r.matchup,
        r.market,
        r.side,
        r.entity,
        r.line,
        r.ot_rule,
        r.book,
        r.american,
        r.books,
        round(r.consensus, 4),
        round(r.model_prob, 4),
        round(r.bet_prob if r.bet_prob is not None else r.model_prob, 4),
        round(r.push_prob, 4),
        round(r.edge, 4),
        round(r.ev, 4),
        r.tier,
        r.pass_gate,
        ",".join(r.gates) or "pass_gate",
        round(r.kelly, 4),
        r.away_goalie,
        r.home_goalie,
        r.goalie_status,
        r.lineup_source,
        r.priced_at,
        r.card_tag,
    ]


def card_paths(out_dir: Path, slate: Date, tag: str) -> dict[str, Path]:
    stem = f"card_{slate.isoformat()}_{tag}"
    return {
        "txt": out_dir / f"{stem}.txt",
        "md": out_dir / f"brief_{slate.isoformat()}_{tag}.md",
        "xlsx": out_dir / f"{stem}.xlsx",
    }


def write_all(
    card: SlateCard, out_dir: Path, *, watch: SkaterWatchReport | None = None
) -> dict[str, Path]:
    paths = card_paths(out_dir, card.slate_date, card.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths["txt"].write_text(render_card(card, watch=watch), encoding="utf-8")
    paths["md"].write_text(render_brief(card, watch=watch), encoding="utf-8")
    write_excel(card, paths["xlsx"])
    return paths


__all__ = ["card_paths", "render_brief", "render_card", "write_all", "write_excel"]
