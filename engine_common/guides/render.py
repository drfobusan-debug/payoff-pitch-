"""Editorial magazine-style HTML + WeasyPrint PDF renderer for league guides."""

from __future__ import annotations

import html as _html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Tone = Literal["default", "good", "warn"]


@dataclass(frozen=True)
class Theme:
    primary: str
    accent: str
    soft_bg: str
    soft_border: str
    dark_bg: str
    dark_accent: str


THEMES: dict[str, Theme] = {
    "cfb": Theme(
        primary="#7f1d1d",
        accent="#b91c1c",
        soft_bg="#fef2f2",
        soft_border="#fecaca",
        dark_bg="#450a0a",
        dark_accent="#fca5a5",
    ),
    "cbb": Theme(
        primary="#1e3a8a",
        accent="#2563eb",
        soft_bg="#eff6ff",
        soft_border="#bfdbfe",
        dark_bg="#172554",
        dark_accent="#93c5fd",
    ),
    "nfl": Theme(
        primary="#14532d",
        accent="#15803d",
        soft_bg="#f0fdf4",
        soft_border="#bbf7d0",
        dark_bg="#052e16",
        dark_accent="#86efac",
    ),
    "nhl": Theme(
        primary="#0c4a6e",
        accent="#0369a1",
        soft_bg="#f0f9ff",
        soft_border="#bae6fd",
        dark_bg="#082f49",
        dark_accent="#bae6fd",
    ),
    "nba": Theme(
        primary="#9a3412",
        accent="#c2410c",
        soft_bg="#fff7ed",
        soft_border="#fed7aa",
        dark_bg="#7c2d12",
        dark_accent="#fed7aa",
    ),
    "mlb": Theme(
        primary="#065f46",
        accent="#047857",
        soft_bg="#ecfdf5",
        soft_border="#a7f3d0",
        dark_bg="#064e3b",
        dark_accent="#6ee7b7",
    ),
}


@dataclass(frozen=True)
class StatCard:
    number: str
    label: str
    sub: str = ""
    tone: Tone = "default"


@dataclass(frozen=True)
class TableBlock:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    numeric_cols: frozenset[int] = frozenset()
    caption: str = ""


@dataclass(frozen=True)
class CalloutBlock:
    title: str
    body: str
    tone: Tone = "default"


@dataclass(frozen=True)
class Section:
    heading: str
    paragraphs: tuple[str, ...] = ()
    bullets: tuple[str, ...] = ()
    table: TableBlock | None = None
    callout: CalloutBlock | None = None


@dataclass(frozen=True)
class EditorialGuide:
    league: str
    kicker: str
    title: str
    dek: str
    byline: str
    footer: str
    headline_summary: str
    stat_cards: tuple[StatCard, ...]
    intro: tuple[str, ...]
    sections: tuple[Section, ...]
    checklist_title: str
    checklist: tuple[str, ...]
    disclaimer: str
    filename_stem: str = field(default="")

    def pdf_name(self, as_of: str) -> str:
        if self.filename_stem:
            return f"{self.filename_stem}_{as_of}.pdf"
        return f"PayoffPitch_{self.league.upper()}_Guide_{as_of}.pdf"


def _esc(text: str) -> str:
    return _html.escape(text, quote=True)


def _cell_class(val: str, is_num: bool) -> str:
    classes: list[str] = []
    if is_num:
        classes.append("num")
    s = val.strip()
    if s.startswith("+") and any(c.isdigit() for c in s):
        classes.append("pos")
    elif s.startswith("-") and any(c.isdigit() for c in s):
        classes.append("neg")
    return f' class="{" ".join(classes)}"' if classes else ""


def _render_table(tbl: TableBlock) -> str:
    num_attr = ' class="num"'
    ths = "".join(
        f"<th{num_attr if i in tbl.numeric_cols else ''}>{_esc(h)}</th>"
        for i, h in enumerate(tbl.headers)
    )
    trs = []
    for row in tbl.rows:
        tds = "".join(
            f"<td{_cell_class(cell, i in tbl.numeric_cols)}>{_esc(cell)}</td>"
            for i, cell in enumerate(row)
        )
        trs.append(f"<tr>{tds}</tr>")
    cap = f'<p class="caption">{_esc(tbl.caption)}</p>' if tbl.caption else ""
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>{cap}"


def render_html(guide: EditorialGuide) -> str:
    theme = THEMES.get(guide.league.lower(), THEMES["nhl"])
    cards_html = []
    for c in guide.stat_cards:
        tone_cls = f" {c.tone}" if c.tone != "default" else ""
        sub_html = f'<div class="stat-sub">{_esc(c.sub)}</div>' if c.sub else ""
        cards_html.append(
            f'<div class="stat-card{tone_cls}">'
            f'<div class="stat-num">{_esc(c.number)}</div>'
            f'<div class="stat-label">{_esc(c.label)}</div>'
            f"{sub_html}</div>"
        )

    intro_html = "".join(f"<p>{_esc(p)}</p>" for p in guide.intro)

    sections_html = []
    for sec in guide.sections:
        parts = [f"<h2>{_esc(sec.heading)}</h2>"]
        for p in sec.paragraphs:
            parts.append(f"<p>{_esc(p)}</p>")
        if sec.table and sec.table.rows:
            parts.append(_render_table(sec.table))
        if sec.bullets:
            lis = "".join(f"<li>{_esc(b)}</li>" for b in sec.bullets)
            parts.append(f"<ul>{lis}</ul>")
        if sec.callout:
            c_tone = f" {sec.callout.tone}" if sec.callout.tone != "default" else ""
            parts.append(
                f'<div class="callout{c_tone}">'
                f'<div class="callout-title">{_esc(sec.callout.title)}</div>'
                f"{_esc(sec.callout.body)}</div>"
            )
        sections_html.append("\n".join(parts))

    checklist_items = "".join(f"<li>{_esc(item)}</li>" for item in guide.checklist)
    checklist_html = (
        f'<div class="checklist">'
        f"<h2>{_esc(guide.checklist_title)}</h2>"
        f"<ol>{checklist_items}</ol>"
        f"</div>"
        if guide.checklist
        else ""
    )

    css = f"""
  @page {{
    size: letter;
    margin: 0.40in 0.50in 0.44in 0.50in;
    @bottom-left {{
      content: "{_esc(guide.footer)}";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 7.4pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 7.4pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    color: #0f172a;
    font-size: 8.6pt;
    line-height: 1.35;
    margin: 0;
  }}
  .masthead {{
    border-top: 4px solid {theme.primary};
    border-bottom: 1.5px solid #cbd5e1;
    padding: 7px 0 8px 0;
    margin-bottom: 9px;
  }}
  .kicker {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 7.4pt;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: {theme.accent};
    margin-bottom: 3px;
  }}
  h1 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 16pt;
    line-height: 1.15;
    font-weight: 800;
    color: #0f172a;
    margin: 0 0 4px 0;
    letter-spacing: -0.015em;
  }}
  .dek {{
    font-size: 9.1pt;
    color: #334155;
    font-style: italic;
    margin: 0 0 5px 0;
    line-height: 1.30;
  }}
  .byline {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 7.6pt;
    color: #64748b;
  }}
  .stat-strip {{
    display: flex;
    gap: 8px;
    margin: 8px 0 9px 0;
  }}
  .stat-card {{
    flex: 1;
    background: {theme.soft_bg};
    border: 1px solid {theme.soft_border};
    border-top: 3px solid {theme.primary};
    border-radius: 3px;
    padding: 5.5px 7.5px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .stat-card.good {{
    background: #f0fdf4;
    border-color: #bbf7d0;
    border-top-color: #15803d;
  }}
  .stat-card.warn {{
    background: #fef2f2;
    border-color: #fecaca;
    border-top-color: #b91c1c;
  }}
  .stat-num {{
    font-size: 11.8pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.1;
  }}
  .stat-label {{
    font-size: 6.7pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    margin-top: 2px;
  }}
  .stat-sub {{
    font-size: 6.7pt;
    color: #64748b;
    margin-top: 1px;
  }}
  h2 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 10.5pt;
    font-weight: 800;
    color: {theme.primary};
    border-bottom: 1.5px solid #e2e8f0;
    padding-bottom: 2.5px;
    margin: 8.5px 0 4.5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 4.8px 0; }}
  ul, ol {{ margin: 2.5px 0 5.5px 0; padding-left: 16px; }}
  li {{ margin-bottom: 2.5px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4.5px 0 6.5px 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 7.3pt;
    page-break-inside: avoid;
  }}
  th {{
    background: {theme.primary};
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 3.5px 5.5px;
    font-size: 7pt;
    letter-spacing: 0.02em;
  }}
  th.num, td.num {{ text-align: right; }}
  td {{
    padding: 3px 5.5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .pos {{ color: #15803d; font-weight: 700; }}
  .neg {{ color: #b91c1c; font-weight: 700; }}
  .caption {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 6.9pt;
    color: #64748b;
    margin: -3px 0 6px 0;
  }}
  .callout {{
    background: {theme.soft_bg};
    border-left: 3.5px solid {theme.accent};
    padding: 6px 9px;
    margin: 5.5px 0 7px 0;
    font-size: 8.2pt;
    page-break-inside: avoid;
  }}
  .callout.good {{
    background: #f0fdf4;
    border-left-color: #15803d;
  }}
  .callout.warn {{
    background: #fff7ed;
    border-left-color: #c2410c;
  }}
  .callout-title {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-weight: 700;
    font-size: 7.8pt;
    color: {theme.primary};
    margin-bottom: 2px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .callout.good .callout-title {{ color: #166534; }}
  .callout.warn .callout-title {{ color: #9a3412; }}
  .checklist {{
    background: {theme.dark_bg};
    color: #f8fafc;
    border-radius: 4px;
    padding: 8px 11px;
    margin-top: 6px;
    page-break-inside: avoid;
  }}
  .checklist h2 {{
    color: {theme.dark_accent};
    border-bottom: 1px solid {theme.accent};
    margin: 0 0 5px 0;
    font-size: 9.8pt;
  }}
  .checklist ol {{
    margin: 0;
    padding-left: 16px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 7.8pt;
    line-height: 1.38;
  }}
  .checklist li {{ margin-bottom: 3px; }}
  .disclaimer {{
    margin-top: 7px;
    padding-top: 5px;
    border-top: 1px solid #cbd5e1;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 6.8pt;
    color: #64748b;
    line-height: 1.32;
  }}
"""

    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{_esc(guide.title)}</title>\n<style>{css}</style>\n</head>\n<body>\n"
        '<div class="masthead">\n'
        f'  <div class="kicker">{_esc(guide.kicker)}</div>\n'
        f"  <h1>{_esc(guide.title)}</h1>\n"
        f'  <p class="dek">{_esc(guide.dek)}</p>\n'
        f'  <div class="byline">{_esc(guide.byline)}</div>\n'
        "</div>\n"
        f'<div class="stat-strip">{"".join(cards_html)}</div>\n'
        f"{intro_html}\n"
        f"{''.join(sections_html)}\n"
        f"{checklist_html}\n"
        f'<div class="disclaimer"><strong>Methodology &amp; Disclaimer:</strong> {_esc(guide.disclaimer)}</div>\n'
        "</body>\n</html>\n"
    )


def write_pdf(guide: EditorialGuide, out_path: Path) -> Path:
    import weasyprint

    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_html(guide)
    weasyprint.HTML(string=html_text).write_pdf(str(out_path))
    return out_path
