from __future__ import annotations

from cbb_engine import bands, bandwatch
from engine_common.bands import BandRead
from engine_runtime import ledger


def _card(eid: str, market: str, side: str, line: float | None, *, tip: str = "2026-12-02T00:00:00Z",
          american: float = -110, p: float = 0.5) -> ledger.Row:
    return ledger.Row(slate_date="2026-12-01", event_id=eid, tip_utc=tip, market=market, side=side, line=line, book="dk",
                      pass_id="p", pass_kind="featured", bet_of_record=True, status="live", american=american, p_fair=p)


def _rows() -> list[ledger.Row]:
    return [
        _card("g1", "game_ats", "home", -6.5), _card("g1", "game_ats", "away", 6.5),
        _card("g1", "game_total", "over", 141.5), _card("g1", "game_total", "under", 141.5),
        _card("g2", "game_ats", "home", -3.0, tip="2026-12-03T00:00:00Z"),
        _card("g2", "game_ats", "away", 3.0, tip="2026-12-03T00:00:00Z"),
    ]


READS = [
    BandRead("home favourite ATS", pnls=[-1.0, -1.0, 0.91]),
    BandRead("away underdog ATS", pnls=[0.91, 0.91, -1.0]),
    BandRead("every Over", pnls=[]),
]
TEAMS = {"g1": ("Arizona St", "Montana"), "g2": ("Kansas", "Duke")}


def test_tonight_lists_card_sides_in_bands_with_a_season_record_split_by_roi() -> None:
    ctx = {e: bands.GameCtx() for e in TEAMS}
    ws = bandwatch.tonight("2026-12-01", _rows(), TEAMS, ctx, READS)
    assert {(w.band, w.row.event_id, w.row.side) for w in ws} == {
        ("home favourite ATS", "g1", "home"), ("away underdog ATS", "g1", "away"),
    }
    up, down = bandwatch.split(ws)
    assert [w.band for w in up] == ["away underdog ATS"]
    assert [w.band for w in down] == ["home favourite ATS"]


def test_render_puts_each_split_in_its_own_table() -> None:
    ctx = {e: bands.GameCtx() for e in TEAMS}
    ws = bandwatch.tonight("2026-12-01", _rows(), TEAMS, ctx, READS)
    text = bandwatch.render_text(ws)
    assert text.index("positive season ROI") < text.index("Montana +6.5") < text.index("negative season ROI")
    assert text.index("negative season ROI") < text.index("Arizona St -6.5")
    html = bandwatch.render_html(ws)
    assert html.count("<table>") == 2 and "Kansas" not in html


def test_an_empty_split_says_no_games() -> None:
    assert bandwatch.render_text([]).count("no games") == 2


def test_each_band_row_shows_the_dk_price_and_the_no_vig_fair() -> None:
    ctx = {e: bands.GameCtx() for e in TEAMS}
    rows = [*_rows(), ledger.Row(slate_date="2026-12-01", event_id="g1", tip_utc="2026-12-02T00:00:00Z",
                                 market="game_ats", side="away", line=7.0, book="draftkings", pass_id="p",
                                 pass_kind="featured", bet_of_record=True, status="live", american=-125, p_fair=0.52)]
    ws = bandwatch.tonight("2026-12-01", rows, TEAMS, ctx, READS)
    assert "Montana +6.5 (-110 dk; DK +7 -125; fair 50.0%)" in bandwatch.render_text(ws)
    html = bandwatch.render_html(ws)
    assert "<th>DK</th><th>No-vig fair</th>" in html and "<td>-</td><td>50.0%</td>" in html


def test_def_combo_ranking_renders_all_teams_with_sd_and_watch_flags() -> None:
    rows = [
        bands.DefCombo("Houston", 8, 0.785, 0.312, 1.45, 1.20, 2.65, 1.92),
        bands.DefCombo("Bryant", 10, 0.699, 0.297, 0.45, 2.12, 2.57, 1.78),  # one-dimensional: excluded from watch
        bands.DefCombo("Utah", 9, 0.680, 0.430, -1.10, -0.95, -2.05, -1.50),
    ]
    assert bandwatch.render_def_combo_text([]) == ""
    assert bandwatch.render_def_combo_html([]) == ""
    text = bandwatch.render_def_combo_text(rows, frozenset({"Houston"}))
    assert "Watch list: 1 team(s) of 3 (1 playing today" in text
    assert "►  1  Houston" in text and "WATCH" in text
    assert text.index("Watch list:") < text.index("All 3 ranked teams")
    html = bandwatch.render_def_combo_html(rows, frozenset({"Houston"}))
    assert html.count("<table") == 2  # dedicated Watch list table + full ranked table
    assert "<th>DRB SD</th>" in html and "<th>3P-D SD</th>" in html and "<th>SD vs Med</th>" in html
    assert html.count("background:#eef7ee") == 2  # Houston shaded once in watch table + once in full table
    assert "<b>Houston</b>" in html and "Bryant" in html and "Utah" in html
