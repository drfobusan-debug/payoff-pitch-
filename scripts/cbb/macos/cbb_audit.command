#!/bin/bash
# 03:00: grade yesterday's bet-of-record rows on ESPN finals + close shards; email the audit PDF (last 7 days + season).
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "$0")/_env.sh"
# shellcheck disable=SC1091
. "$(dirname "$0")/_pull.sh"
pull_latest
AUDIT_DAY="$(date -v-1d +%F 2>/dev/null || date -d yesterday +%F)"
cbb-engine audit --date "$AUDIT_DAY" --email
# Grade research parlays for that day + season-to-date (after ledger grades land).
cbb-engine picks-audit --date "$AUDIT_DAY" --email || echo "research-parlay audit failed; the ledger audit is unaffected" >&2
