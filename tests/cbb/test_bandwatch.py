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
