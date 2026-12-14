#!/bin/bash
# 03:00: grade yesterday's bet-of-record rows on ESPN finals + close shards; email the audit PDF (last 7 days + season).
set -uo pipefail
# shellcheck disable=SC1091
. "$(dirname "$0")/_env.sh"
# shellcheck disable=SC1091
. "$(dirname "$0")/_pull.sh"
pull_latest
YDAY="$(date -v-1d +%F 2>/dev/null || date -d yesterday +%F)"
cbb-engine audit --date "$YDAY" --email
cbb-engine parlays-audit --date "$YDAY" --email || echo "parlay audit failed; the main audit is unaffected" >&2
