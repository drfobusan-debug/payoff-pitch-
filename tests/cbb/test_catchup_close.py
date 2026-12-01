from datetime import datetime, timedelta, timezone

from cbb_engine import cadence
from cbb_engine.audit import CLOSE_MAX_MIN
from cbb_engine.config import Cadence

NOW = datetime(2026, 11, 25, 23, 0, tzinfo=timezone.utc)
CAD = Cadence()
TIPS = {
    "t40": NOW + timedelta(minutes=40),
    "t20": NOW + timedelta(minutes=20),
    "t10": NOW + timedelta(minutes=10),
    "t2": NOW + timedelta(minutes=2),
    "t60": NOW + timedelta(minutes=60),
}


def test_on_time_engine_waits_for_the_normal_window() -> None:
    assert cadence.catchup_close_due(TIPS, set(), NOW - timedelta(minutes=5), NOW, CAD) == []


def test_stall_closes_every_unclosed_game_the_audit_would_still_grade() -> None:
    last = NOW - timedelta(minutes=35)
    assert cadence.catchup_close_due(TIPS, {"t20"}, last, NOW, CAD) == ["t10", "t40"]
    assert CAD.close_catchup_min <= CLOSE_MAX_MIN


def test_no_pass_yet_today_counts_as_a_stall() -> None:
    assert cadence.stalled(None, NOW, CAD)
    assert not cadence.stalled(NOW - timedelta(minutes=CAD.stall_min), NOW, CAD)
