#!/bin/bash
# Game-day keep-awake: holds idle and system sleep off from now to 23:59 so the 5-minute capture
# ticks keep landing. macOS honours this only on AC power with the lid open (or lid closed on an
# external display); a closed lid on battery still sleeps -- that is what cost the Nov 24 card.
set -uo pipefail
[ "$((10#$(date +%H)))" -ge "${CBB_CAPTURE_FIRST_HOUR:-9}" ] || exit 0
until_ts=$(date -j -f "%H:%M:%S" "23:59:00" +%s)
secs=$((until_ts - $(date +%s)))
[ "$secs" -gt 0 ] || exit 0
if pmset -g batt | grep -q "Battery Power"; then
    echo "[$(date)] on battery: plug in and keep the lid open, or capture stops when the lid closes" >&2
fi
exec caffeinate -i -s -t "$secs"
