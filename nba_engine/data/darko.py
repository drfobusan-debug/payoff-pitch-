"""Point-in-time DARKO DPM snapshots from darko.app, archived immutably per slate.

Display and graded-only research: nothing here touches pricing, gates, or buys.
Snapshots live under ``<data_dir>/darko/<YYYY-MM-DD>.json`` and are read strictly
via ``as_of(data_dir, day)`` (latest snapshot dated ``<= day``) so historical
replays never look ahead.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date as Date
from pathlib import Path
from typing import Any

import requests

DARKO_URL = "https://www.darko.app/__data.json"
TIMEOUT_S = 15
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; payoff-pitch/1.0)"}
_SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]+")
_WS_RE = re.compile(r"\s+")

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DarkoPlayer:
    """One player's point-in-time DARKO DPM profile."""

    name: str
    team: str
    dpm: float
    o_dpm: float
    d_dpm: float
    x_min: float

    @property
    def est_total_drop(self) -> float:
        """Expected game-total drop (points) when this player sits: ``(O-DPM - D-DPM) * xMin / 48``.

        Positive values mean losing the player lowers expected game scoring (Under lean);
        negative values mean losing a defensive anchor raises expected scoring (Over lean).
        """
        return (self.o_dpm - self.d_dpm) * (self.x_min / 48.0)


def norm_name(name: str) -> str:
    """Fold accents, punctuation, and generational suffixes for cross-feed matching."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    s = _NON_ALNUM_RE.sub("", folded.lower().strip())
    s = _SUFFIX_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


def darko_dir(data_dir: Path) -> Path:
    return data_dir / "darko"


def snapshot_path(data_dir: Path, day: Date) -> Path:
    return darko_dir(data_dir) / f"{day.isoformat()}.json"


def _float(val: Any) -> float:
    try:
        return float(val) if val is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def parse_payload(payload: dict[str, Any]) -> list[DarkoPlayer]:
    """Decode darko.app's SvelteKit ``__data.json`` devalue table into ``DarkoPlayer`` rows."""
    nodes = payload.get("nodes") or []
    if len(nodes) < 2 or not isinstance(nodes[1], dict):
        return []
    arr = nodes[1].get("data") or []
    if not arr or not isinstance(arr[0], dict):
        return []

    def res(x: Any) -> Any:
        return arr[x] if isinstance(x, int) and 0 <= x < len(arr) else x

    meta = arr[0]
    pm = res(meta.get("players"))
    if not isinstance(pm, dict):
        return []
    keys = [str(res(k)) for k in (res(pm.get("keys")) or [])]
    val_indices = res(pm.get("values")) or []
    cols = [[res(v) for v in (res(ci) or [])] for ci in val_indices]
    if not keys or not cols or len(cols) != len(keys):
        return []
    n = len(cols[0])
    out: list[DarkoPlayer] = []
    for i in range(n):
        row = {keys[j]: cols[j][i] for j in range(len(keys)) if i < len(cols[j])}
        name = str(row.get("player_name") or "").strip()
        if not name:
            continue
        out.append(
            DarkoPlayer(
                name=name,
                team=str(row.get("team_name") or "").strip(),
                dpm=_float(row.get("dpm")),
                o_dpm=_float(row.get("o_dpm")),
                d_dpm=_float(row.get("d_dpm")),
                x_min=_float(row.get("x_minutes")),
            )
        )
    return out


def fetch(day: Date, *, timeout: int = TIMEOUT_S) -> list[DarkoPlayer]:
    """Fetch DARKO DPM ratings as of ``day`` from darko.app."""
    resp = requests.get(
        DARKO_URL,
        params={"asof": day.isoformat()},
        headers=_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_payload(resp.json())


def save(data_dir: Path, day: Date, players: list[DarkoPlayer]) -> Path:
    """Write ``<data_dir>/darko/<day>.json`` once; never overwrite an existing snapshot."""
    path = snapshot_path(data_dir, day)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(p) for p in players]), encoding="utf-8")
    tmp.replace(path)
    return path


def load(path: Path) -> dict[str, DarkoPlayer]:
    """Read one archived snapshot into a ``norm_name -> DarkoPlayer`` index."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, DarkoPlayer] = {}
    for item in raw:
        p = DarkoPlayer(
            name=str(item["name"]),
            team=str(item.get("team", "")),
            dpm=_float(item.get("dpm")),
            o_dpm=_float(item.get("o_dpm")),
            d_dpm=_float(item.get("d_dpm")),
            x_min=_float(item.get("x_min")),
        )
        out[norm_name(p.name)] = p
    return out


def available_dates(data_dir: Path) -> list[Date]:
    d = darko_dir(data_dir)
    if not d.is_dir():
        return []
    out: list[Date] = []
    for p in sorted(d.glob("*.json")):
        try:
            out.append(Date.fromisoformat(p.stem))
        except ValueError:
            continue
    return out


def as_of(data_dir: Path, day: Date) -> dict[str, DarkoPlayer]:
    """Latest archived DARKO snapshot dated ``<= day``, or ``{}`` when none exists."""
    dates = [d for d in available_dates(data_dir) if d <= day]
    if not dates:
        return {}
    return load(snapshot_path(data_dir, dates[-1]))


def ensure(data_dir: Path, day: Date, *, offline: bool = False) -> Path | None:
    """Return ``day``'s snapshot path, fetching from darko.app if missing and not offline."""
    path = snapshot_path(data_dir, day)
    if path.exists():
        return path
    if offline:
        return None
    try:
        players = fetch(day)
        if not players:
            log.warning("darko %s returned 0 players; skipping archive", day)
            return None
        return save(data_dir, day, players)
    except Exception as exc:  # noqa: BLE001 - research feed must never block the card
        log.warning("darko fetch failed for %s: %s", day, exc)
        return None


__all__ = [
    "DARKO_URL",
    "DarkoPlayer",
    "as_of",
    "available_dates",
    "darko_dir",
    "ensure",
    "fetch",
    "load",
    "norm_name",
    "parse_payload",
    "save",
    "snapshot_path",
]
