"""21-day (every-3-weeks) cadence state for periodic editorial PDF guides."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path

from engine_common.guides import DEFAULT_INTERVAL_DAYS


def default_state_path() -> Path:
    raw = os.environ.get("PAYOFF_GUIDES_STATE", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".payoff_pitch" / "guides_cadence.json"


@dataclass(frozen=True)
class CadenceState:
    last_sent: Date | None
    leagues: tuple[str, ...] = ()
    recipient: str = ""


def load_state(path: Path | None = None) -> CadenceState:
    target = path or default_state_path()
    if not target.exists():
        return CadenceState(last_sent=None)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        sent_raw = raw.get("last_sent")
        last_sent = Date.fromisoformat(sent_raw) if sent_raw else None
        leagues = tuple(str(x) for x in raw.get("leagues", ()))
        recipient = str(raw.get("recipient", ""))
        return CadenceState(last_sent=last_sent, leagues=leagues, recipient=recipient)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return CadenceState(last_sent=None)


def is_due(
    as_of: Date,
    *,
    interval_days: int = DEFAULT_INTERVAL_DAYS,
    path: Path | None = None,
) -> bool:
    state = load_state(path)
    if state.last_sent is None:
        return True
    return (as_of - state.last_sent).days >= interval_days


def days_until_due(
    as_of: Date,
    *,
    interval_days: int = DEFAULT_INTERVAL_DAYS,
    path: Path | None = None,
) -> int:
    state = load_state(path)
    if state.last_sent is None:
        return 0
    remaining = interval_days - (as_of - state.last_sent).days
    return max(0, remaining)


def mark_sent(
    as_of: Date,
    *,
    leagues: tuple[str, ...] = (),
    recipient: str = "",
    path: Path | None = None,
) -> Path:
    target = path or default_state_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_sent": as_of.isoformat(),
        "leagues": list(leagues),
        "recipient": recipient,
    }
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target
