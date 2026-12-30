"""Periodic VSiN/RotoWire-style editorial PDF betting guides across all leagues.

Generates plain-English, statistically honest midseason/late-season betting
guides directly from each league's live graded ledger and audit modules,
tracks a 21-day (every-3-weeks) cadence, and emails the PDFs as attachments.
"""

from __future__ import annotations

LEAGUES: tuple[str, ...] = ("cfb", "cbb", "nfl", "nhl", "nba", "mlb")
DEFAULT_INTERVAL_DAYS: int = 21
