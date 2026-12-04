from __future__ import annotations

from datetime import date as Date

import pytest

from cbb_engine import audit_report, pace
from cbb_engine.bands import LogGame


def _log(day: Date, team: str, poss: float = 70.0, pts: float = 70.0) -> LogGame:
    # 20-40 inside, 8-24 from three: eFG = (20 + 1.5 * 8) / 64 = 50%
    return LogGame(day, team, poss, pts, 65.0, (20.0, 40.0), (8.0, 24.0))


def test_season_week_lines_two_seasons_up_from_the_week_holding_1_november() -> None:
    assert pace.season_week(Date(2024, 11, 4)) == pace.season_week(Date(2026, 11, 2)) == 1
    assert pace.season_week(Date(2024, 12, 2)) == pace.season_week(Date(2026, 11, 30)) == 5
    assert pace.season_week(Date(2027, 2, 3)) == pace.season_week(Date(2027, 2, 1))


def test_weekly_pace_shooting_and_totals() -> None:
    logs = [
        _log(Date(2026, 11, 3), "A", 72, 72),
        _log(Date(2026, 11, 3), "B", 68, 85),
        _log(Date(2026, 11, 10), "A"),
    ]
    totals = [
        (Date(2026, 11, 3), 150.0, 157.0),
        (Date(2026, 11, 4), 148.0, 145.0),
        (Date(2026, 11, 5), 140.0, 140.0),
    ]
    w1, w2, season = pace.weekly(logs, totals)
    assert (w1.start, w1.index, w1.team_games, w1.poss, w1.efg) == (
        Date(2026, 11, 2),
        1,
        2,
        70.0,
        0.5,
    )
    assert w1.ppp == pytest.approx(157 / 140)
    assert (w1.games, w1.overs, w1.unders, w1.close, w1.actual) == (
        3,
        1,
        1,
        pytest.approx(146.0),
        pytest.approx(442 / 3),
    )
    assert w1.diff == pytest.approx(4 / 3) and w1.se is not None
    assert (w2.games, w2.close, w2.diff) == (0, None, None)
    assert (season.index, season.team_games, season.games) == (-1, 3, 3)


def test_table_puts_last_seasons_same_week_beside_each_week() -> None:
    base = {
        1: pace.Week(Date(2024, 11, 4), 1, 10, 71.3, 0.505, 1.05, 5, 147.0, 149.0, 2.0, 1.0, 3, 2),
        2: pace.Week(
            Date(2024, 11, 11), 2, 10, 70.0, 0.501, 1.04, 5, 147.0, 146.0, -1.0, 1.0, 2, 3
        ),
    }
    logs = [_log(Date(2026, 11, 3), "A"), _log(Date(2026, 11, 10), "A")]
    rows = pace.table(pace.weekly(logs, [(Date(2026, 11, 3), 150.0, 157.0)]), base)
    assert rows[0][0] == "2026-11-02" and rows[0][-3:] == ("71.3", "50.5", "+2.0")
    assert rows[0][7] == "+7.0" and rows[0][8] == "1-0 (100%)"
    assert rows[1][-3:] == ("70.0", "50.1", "-1.0") and rows[1][5] == "-"
    assert rows[2][0] == "season to date" and rows[2][-1] == "+0.5"
    assert len(rows[0]) == len(pace.HEAD)


def test_shipped_baseline_is_2024_25_at_its_closes() -> None:
    base = pace.baseline()
    assert base[1].start == Date(2024, 11, 4) and base[5].start == Date(2024, 12, 2)
    assert sum(w.games for w in base.values()) > 5000
    assert 67 < base[14].poss < 69 and 0.50 < base[14].efg < 0.53


def test_audit_report_prints_the_pace_table() -> None:
    weeks = pace.weekly([_log(Date(2026, 11, 3), "A")], [(Date(2026, 11, 3), 150.0, 157.0)])
    text = audit_report.render_text(audit_report.build({}, Date(2026, 11, 20), pace_weeks=weeks))
    assert "League pace and shooting by week vs the closing total" in text and "2026-11-02" in text
    missing = audit_report.render_text(audit_report.build({}, Date(2026, 11, 20)))
    assert "pace table unavailable" in missing
