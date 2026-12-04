#!/bin/bash
# Sourced by the CBB launchd jobs (after _env.sh, from inside the checkout): fast-forward `main`
# so a merged band or fix reaches the next scheduled run without a hand `git pull`.
#   * only on `main`, so a branch left checked out is never moved
#   * --ff-only, and git itself refuses when an uncommitted file would be overwritten; other
#     uncommitted files (e.g. docs/mlb_audits/*) stay exactly as they are
#   * GIT_TERMINAL_PROMPT=0 plus a low-speed abort, so a credential prompt or a stalled fetch
#     cannot hang a job with no terminal
#   * non-fatal throughout: on any failure the job runs the code on disk
# An editable reinstall follows a pull that moved HEAD, since a merge can add a dependency.
pull_latest() {
  local branch was now
  branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
  if [[ "$branch" != "main" ]]; then
    echo "[$(date)] on branch '$branch', not pulling; running the code on disk" >&2
    return 0
  fi
  was=$(git rev-parse HEAD)
  if GIT_TERMINAL_PROMPT=0 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=30 \
       pull --ff-only --quiet; then
    now=$(git rev-parse HEAD)
    if [[ "$was" != "$now" ]]; then
      echo "[$(date)] pulled ${was:0:8} -> ${now:0:8}"
      ${CBB_PULL_PIP:-pip} install -q -e . || echo "[$(date)] editable reinstall failed" >&2
    fi
  else
    echo "[$(date)] git pull failed; running the code on disk" >&2
  fi
  return 0
}
