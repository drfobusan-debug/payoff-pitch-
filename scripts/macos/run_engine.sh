#!/bin/bash
#
# scripts/macos/run_engine.sh -- the engine daemons' runner, versioned.
#
# setup_engine_autorun.sh installs /usr/local/bin/run_engine.sh as a thin shim
# that exports the schedule below and execs a copy of THIS file, so a merged
# change to a daemon step (a new once-a-day artifact, a reordered pass) reaches
# the Mac on the next `git pull` the runner itself performs -- without anyone
# re-running the installer with sudo. The shim only has to be reinstalled when
# the schedule or the paths change.
#
# Every knob is an environment variable with the installer's default, so the
# script also runs by hand:  bash scripts/macos/run_engine.sh slate-evening
#
set -euo pipefail
MODE="${1:-run}"

RUN_AS_USER="${RUN_AS_USER:-jong}"
REPO_DIR="${REPO_DIR:-/Users/jong/payoff-pitch-}"
VENV_DIR="${VENV_DIR:-$REPO_DIR/.venv}"
ENV_FILE="${ENV_FILE:-/etc/engine.env}"
AUDIT_CMD="${AUDIT_CMD:-mlb-engine audit --report --email}"
MORNING_WAKE_HHMM="${MORNING_WAKE_HHMM:-10:00}"
# MLB per-game close: launchd runs `close` every MLB_CLOSE_EVERY_MIN; each pass
# fetches only the games starting within MLB_CLOSE_WITHIN_MIN that have no close
# yet, and re-arms the next wake until MLB_CLOSE_LAST_HHMM. The morning job arms
# the first. Must match setup_engine_autorun.sh.
MLB_CLOSE_FIRST_WAKE_HHMM="${MLB_CLOSE_FIRST_WAKE_HHMM:-10:55}"
MLB_CLOSE_LAST_HHMM="${MLB_CLOSE_LAST_HHMM:-22:30}"
MLB_CLOSE_EVERY_MIN="${MLB_CLOSE_EVERY_MIN:-15}"
MLB_CLOSE_WITHIN_MIN="${MLB_CLOSE_WITHIN_MIN:-45}"
CFB_WAKE_HHMM="${CFB_WAKE_HHMM:-09:00}"
# NFL pre-kickoff closes: "weekday=HH:MM" wakes (launchd weekday, 0=Sun), five
# minutes ahead of each nfl-close run. Must match setup_engine_autorun.sh.
NFL_CLOSE_WAKES="${NFL_CLOSE_WAKES:-4=20:00 0=09:15 0=12:45 0=15:55 0=20:05 1=19:00 1=20:00 6=12:45 6=16:15 6=20:00}"
NFL_CLOSE_WITHIN_MIN="${NFL_CLOSE_WITHIN_MIN:-45}"
# NFL pre-kickoff pricing passes (Sun 11:30 = 90 min before the 1 pm games, the
# same lead before every other window): wakes five minutes ahead of each nfl-pre
# run. Must match setup_engine_autorun.sh.
NFL_PRE_WAKES="${NFL_PRE_WAKES:-4=18:40 0=11:25 0=14:30 0=18:45 1=17:40 1=18:40 6=11:25 6=14:55 6=18:40}"
NFL_PRE_WITHIN_MIN="${NFL_PRE_WITHIN_MIN:-120}"
NFL_WAKE_HHMM="${NFL_WAKE_HHMM:-08:00}"
NFL_OPEN_WAKE_HHMM="${NFL_OPEN_WAKE_HHMM:-08:00}"
NFL_EVE_WAKE_HHMM="${NFL_EVE_WAKE_HHMM:-20:00}"
SLATE_WINDOW_HOURS="${SLATE_WINDOW_HOURS:-3}"
# Wake times five minutes ahead of each slate pass (matinee 11:55 .. late 20:55).
SLATE_WAKES="${SLATE_WAKES:- 11:50 14:50 17:50 20:50}"
# The daemons run as the login user so the engine can read its own caches, but
# pmset is root-only -- unprivileged calls fail with "must be run as root" and
# the machine then never wakes for the next job. Escalate just this binary (see
# the sudoers drop-in setup_engine_autorun.sh writes).
pmset_() {
  if [[ $EUID -eq 0 ]]; then /usr/bin/pmset "$@"; else sudo -n /usr/bin/pmset "$@"; fi
}
[[ -f "${ENV_FILE}" ]] && set -a && source "${ENV_FILE}" && set +a
# Also read the user-level env file (same one the manual shortcut uses), so
# Gmail creds placed there work for the autorun too.
[[ -f "$HOME/.mlb_engine/engine.env" ]] && set -a && source "$HOME/.mlb_engine/engine.env" && set +a
[[ -f "$HOME/.cfb_engine/engine.env" ]] && set -a && source "$HOME/.cfb_engine/engine.env" && set +a
[[ -f "$HOME/.nfl_engine/engine.env" ]] && set -a && source "$HOME/.nfl_engine/engine.env" && set +a
# Source league-specific env files without letting blank template assignments
# (e.g. `GMAIL_USER=` in ~/.nba_engine/engine.env) clear shared credentials.
_source_nonempty() {
  local f="$1" line key val
  [[ -f "$f" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#export }"
    [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    key="${key// /}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [[ -z "$val" || "$val" == '""' || "$val" == "''" ]] && continue
    if [[ "$val" == \"*\" && "$val" == *\" ]]; then
      val="${val#\"}"
      val="${val%\"}"
    elif [[ "$val" == \'*\' && "$val" == *\' ]]; then
      val="${val#\'}"
      val="${val%\'}"
    fi
    val="${val//\$\{HOME\}/$HOME}"
    val="${val//\$HOME/$HOME}"
    [[ "$val" == "~/"* ]] && val="${HOME}/${val#~/}"
    export "${key}=${val}"
  done < "$f"
}
_source_nonempty "$HOME/.cbb_engine/engine.env"
_source_nonempty "$HOME/.nhl_engine/engine.env"
_source_nonempty "$HOME/.nba_engine/engine.env"
cd "${REPO_DIR}"
[[ -d "${VENV_DIR}" ]] && source "${VENV_DIR}/bin/activate"

# CA bundle: a fresh macOS venv has no root certificates, so the stdlib ssl
# used by the SMTP email step (and requests) fails with
# CERTIFICATE_VERIFY_FAILED. Point OpenSSL + requests at certifi's bundle.
_CERTS="$(python -m certifi 2>/dev/null || true)"
if [[ -n "$_CERTS" ]]; then
  export SSL_CERT_FILE="$_CERTS"
  export REQUESTS_CA_BUNDLE="$_CERTS"
fi

# The clock gate and the slate-pass window are the same number seen from two
# sides: the gate refuses a row priced more than MLBE_LINEUP_STALE_HOURS before
# first pitch, and a slate pass prices exactly the games inside
# SLATE_WINDOW_HOURS. Tied here so raising one cannot leave the other behind,
# refusing rows no pass ever comes back for.
export MLBE_LINEUP_STALE_HOURS="${MLBE_LINEUP_STALE_HOURS:-$SLATE_WINDOW_HOURS}"

# WeasyPrint (PDF export) loads pango/cairo/gdk-pixbuf via ctypes; on macOS
# those live in the Homebrew lib dir, which is NOT on the default dyld search
# path. Point at it so the slate-preview + audit PDFs render.
for _brew_lib in /opt/homebrew/lib /usr/local/lib; do
  [[ -d "$_brew_lib" ]] && export DYLD_FALLBACK_LIBRARY_PATH="$_brew_lib:${DYLD_FALLBACK_LIBRARY_PATH:-}"
done

# Take whatever has been merged since the last run. Without this a job prices
# the slate with the code that happened to be on disk when the Mac was last
# touched by hand, so a merged screen or bug fix silently never reaches a card.
# Deliberately conservative, because a run that fails is worse than one running
# yesterday's code:
#   * --ff-only, so a dirty or diverged checkout is left exactly as it is
#   * only on `main`, so a branch left checked out is never fast-forwarded
#   * GIT_TERMINAL_PROMPT=0 plus a low-speed abort, so neither a credential
#     prompt nor a stalled fetch can hang a daemon with no terminal to answer it
#     (there is no `timeout` on a stock macOS to lean on)
#   * non-fatal throughout: on any failure the run continues on disk code
# An editable reinstall follows a pull that actually moved HEAD, since a merge
# can add a dependency or a console entry point.
pull_latest() {
  branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
  if [[ "$branch" != "main" ]]; then
    echo "[$(date)] on branch '$branch', not pulling; running the code on disk" >&2
  elif ! git diff --quiet || ! git diff --cached --quiet; then
    echo "[$(date)] uncommitted changes in ${REPO_DIR}; not pulling" >&2
  else
    was=$(git rev-parse HEAD)
    if GIT_TERMINAL_PROMPT=0 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=30 \
         pull --ff-only --quiet; then
      now=$(git rev-parse HEAD)
      if [[ "$was" != "$now" ]]; then
        echo "[$(date)] pulled ${was:0:8} -> ${now:0:8}"
        pip install -q -e . || echo "[$(date)] editable reinstall failed" >&2
      fi
    else
      echo "[$(date)] git pull failed; running the code on disk" >&2
    fi
  fi
}

# Arm the next of today's slate passes, so the Mac is awake for it.
arm_next_slate() {
  local nowhm; nowhm=$(date +%H:%M)
  for hm in ${SLATE_WAKES}; do
    if [[ "$nowhm" < "$hm" ]]; then
      pmset_ schedule wake "$(date +%m/%d/%Y) $hm:00" \
        || echo "[$(date)] could not arm the $hm slate wake" >&2
      return 0
    fi
  done
}

# Arm the next NFL pre-kickoff wake (a pricing pass or a close) on launchd
# weekday $1 (0=Sun) later than $2 (HH:MM), on date $3 (mm/dd/YYYY). Each such
# run arms the next one, and the night job arms the first of tomorrow's.
arm_next_nfl_close() {
  local wd="$1" after="$2" day="$3" best="" spec hm
  for spec in ${NFL_CLOSE_WAKES} ${NFL_PRE_WAKES}; do
    [[ "${spec%%=*}" == "$wd" ]] || continue
    hm="${spec##*=}"
    if [[ "$after" < "$hm" ]] && { [[ -z "$best" ]] || [[ "$hm" < "$best" ]]; }; then
      best="$hm"
    fi
  done
  [[ -n "$best" ]] || return 0
  pmset_ schedule wake "$day $best:00" || echo "[$(date)] could not arm the $best NFL wake" >&2
  echo "[$(date)] armed NFL pre-kickoff wake for $day $best:00"
}

# MLB off-season: between MLB_OFFSEASON_FROM and MLB_OFFSEASON_TO (MM-DD,
# wrapping the new year) the MLB steps -- slate passes, closes, react, Opta and
# the morning audit -- are skipped; CFB/NFL passes and every wake still run.
# MLB_SEASON_FORCE=1 runs MLB anyway (e.g. a late regrade); move the dates to
# re-open early.
MLB_OFFSEASON_FROM="${MLB_OFFSEASON_FROM:-11-05}"
MLB_OFFSEASON_TO="${MLB_OFFSEASON_TO:-03-15}"
mlb_in_season() {
  [[ "${MLB_SEASON_FORCE:-0}" == "1" ]] && return 0
  local today="${MLB_TODAY_MMDD:-$(date +%m-%d)}"
  if [[ "$MLB_OFFSEASON_FROM" > "$MLB_OFFSEASON_TO" ]]; then
    [[ "$today" < "$MLB_OFFSEASON_FROM" && ! "$today" < "$MLB_OFFSEASON_TO" ]]
  else
    [[ "$today" < "$MLB_OFFSEASON_FROM" || ! "$today" < "$MLB_OFFSEASON_TO" ]]
  fi
}
mlb_off_note() { echo "[$(date)] MLB off-season ($MLB_OFFSEASON_FROM to $MLB_OFFSEASON_TO): skipping $1"; }

if [[ "$MODE" == "night" ]]; then
  # Keep-awake only: re-arm a one-shot wake for the NEXT morning at
  # ${MORNING_WAKE_HHMM} so the machine wakes after the 03:00 sleep. No engine work.
  NEXT=$(date -v+1d +"%m/%d/%Y")
  pmset_ schedule wake "$NEXT ${MORNING_WAKE_HHMM}:00" || echo "[$(date)] could not arm morning wake" >&2
  echo "[$(date)] armed morning wake for $NEXT ${MORNING_WAKE_HHMM}:00"
  arm_next_nfl_close "$(date -v+1d +%w)" "00:00" "$NEXT"
  # Friday night also arms the Saturday college football pass, which runs
  # before the MLB morning job.
  if [[ "$(date -v+1d +%u)" == "6" ]]; then
    pmset_ schedule wake "$NEXT ${CFB_WAKE_HHMM}:00" || echo "[$(date)] could not arm CFB wake" >&2
    echo "[$(date)] armed CFB wake for $NEXT ${CFB_WAKE_HHMM}:00"
  fi
  # Wednesday and Saturday nights arm the NFL pass (Thursday card, Sunday
  # close re-stamp). %u: 1=Mon .. 7=Sun.
  case "$(date -v+1d +%u)" in
    4|7)
      pmset_ schedule wake "$NEXT ${NFL_WAKE_HHMM}:00" || echo "[$(date)] could not arm NFL wake" >&2
      echo "[$(date)] armed NFL wake for $NEXT ${NFL_WAKE_HHMM}:00"
      ;;
    2)
      # Monday night arms Tuesday's opening-board capture.
      pmset_ schedule wake "$NEXT ${NFL_OPEN_WAKE_HHMM}:00" || echo "[$(date)] could not arm NFL open wake" >&2
      echo "[$(date)] armed NFL open wake for $NEXT ${NFL_OPEN_WAKE_HHMM}:00"
      ;;
  esac
elif [[ "$MODE" == "close" ]]; then
  # The per-game close, for tomorrow's CLV: each pass fetches only the games
  # starting within MLB_CLOSE_WITHIN_MIN that have no close stamped yet, so each
  # game is captured once, 30-45 min before first pitch -- the only close CLV
  # is scored on. A pass with nothing due is one free StatsAPI call.
  if mlb_in_season; then
  mlb-engine close --within "${MLB_CLOSE_WITHIN_MIN}" || echo "[$(date)] 'mlb-engine close' exited non-zero" >&2
  # Lineups posted since the last slate pass, stamped with when they were seen.
  # Free (StatsAPI); the close's own slate fetch records them too, but a close
  # that finds no pre-match board exits before it writes anything.
  mlb-engine lineups || echo "[$(date)] 'mlb-engine lineups' exited non-zero" >&2
  # Wake for the next pass until the day's last first pitch is closed.
  nexthm=$(date -v+"${MLB_CLOSE_EVERY_MIN}"M +%H:%M)
  if [[ "$nexthm" > "$(date +%H:%M)" && ! "$nexthm" > "$MLB_CLOSE_LAST_HHMM" ]]; then
    pmset_ schedule wake "$(date -v+"${MLB_CLOSE_EVERY_MIN}"M '+%m/%d/%Y %H:%M'):00" \
      || echo "[$(date)] could not arm the next close wake" >&2
  fi
  else
    mlb_off_note "the MLB close and lineups"
  fi
elif [[ "$MODE" == "react" ]]; then
  if ! mlb_in_season; then mlb_off_note "react"; exit 0; fi
  # Price-reaction watcher: poll the slate for lineups as they post and snapshot
  # the posted game's props at +0/+5/+15/+30 min, with an hourly before-price.
  # A measurement of how fast the books re-price a posted lineup -- nothing is
  # bought off it. Stays up four hours; caffeinate holds the Mac awake across
  # the slate passes it overlaps (they read the same lineups file, safely).
  /usr/bin/caffeinate -i -w $$ &
  pull_latest
  mlb-engine react --hours 4 || echo "[$(date)] 'mlb-engine react' exited non-zero" >&2
elif [[ "$MODE" == "cfb" ]]; then
  # Saturday: price today's college football board and email the article PDF +
  # MP3 + workbook as one message. Same caffeinate arrangement as the morning
  # job so WeasyPrint keeps its DYLD path.
  /usr/bin/caffeinate -i -w $$ &
  pull_latest
  cfb-engine run || echo "[$(date)] 'cfb-engine run' exited non-zero" >&2
elif [[ "$MODE" == "nfl" ]]; then
  # Thursday/Sunday: capture (board + player props) -> price -> close -> grade
  # -> props research -> card, emailed as one message (card PDF + workbook).
  # Same command as the one-click scripts/macos/run_nfl_week.command, minus
  # opening Excel. Prop prices exist nowhere for free after kickoff, so the
  # daemon must archive them. Off-season the board is empty (--days 8), so
  # nothing is priced and the job exits 0.
  /usr/bin/caffeinate -i -w $$ &
  arm_next_nfl_close "$(date +%w)" "$(date +%H:%M)" "$(date +%m/%d/%Y)"
  pull_latest
  nfl-engine job --props --card --email || echo "[$(date)] 'nfl-engine job' exited non-zero" >&2
elif [[ "$MODE" == "nfl-close" ]]; then
  # Ten minutes before each kickoff window: re-stamp the closing number on the
  # rows whose game is about to start, so CLV is read against the price at
  # kickoff and not the 08:05 job's morning number (or Thursday's, on a Sunday
  # the Mac slept through). Fetches only if a game starts inside
  # ${NFL_CLOSE_WITHIN_MIN} min (~3 Odds API credits); otherwise free. --props
  # also archives those games' prop prices, the prop close (~9 credits a game, one per prop market).
  arm_next_nfl_close "$(date +%w)" "$(date +%H:%M)" "$(date +%m/%d/%Y)"
  pull_latest
  nfl-engine close --within "${NFL_CLOSE_WITHIN_MIN}" --props || echo "[$(date)] 'nfl-engine close' exited non-zero" >&2
elif [[ "$MODE" == "nfl-pre" ]]; then
  # Sun 11:30 and the same lead before every other kickoff window: a second
  # look at the board once the inactives are out (~90 min before kickoff), when
  # a book is likeliest to be left behind. Prices only the games kicking off
  # inside ${NFL_PRE_WITHIN_MIN} min and writes only buys; emails the week's card
  # only when it added one. Fetches only if such a game exists (~3 Odds API
  # credits); otherwise free.
  /usr/bin/caffeinate -i -w $$ &
  arm_next_nfl_close "$(date +%w)" "$(date +%H:%M)" "$(date +%m/%d/%Y)"
  pull_latest
  nfl-engine price --within "${NFL_PRE_WITHIN_MIN}" --email || echo "[$(date)] 'nfl-engine price --within' exited non-zero" >&2
elif [[ "$MODE" == "nfl-audit" ]]; then
  # Sunday 23:59: the season audit of the NFL game ledger, emailed -- the
  # `nfl-engine report --all` table plus scripts.nfl.ledger_audit (buys, one lean
  # per game-market, screens, CLV, underdogs), with the text and the ledger CSV
  # attached. Read-only; games nflverse has not posted a final for stay ungraded.
  # The 23:00 night wake already has the Mac up. No Odds API credits.
  pull_latest
  python -m scripts.nfl.ledger_audit --email || echo "[$(date)] NFL ledger audit exited non-zero" >&2
elif [[ "$MODE" == "guides" ]]; then
  # Every 3 weeks (21-day cadence enforced by ~/.payoff_pitch/guides_cadence.json):
  # build VSiN/RotoWire-style editorial PDF betting guides from each active
  # league's graded ledger (CFB, CBB, NFL, NHL, NBA, MLB) and email them.
  # Read-only, zero Odds API credits.
  /usr/bin/caffeinate -i -w $$ &
  pull_latest
  payoff-guides --if-due --email || echo "[$(date)] payoff-guides exited non-zero" >&2
elif [[ "$MODE" == "nfl-open" ]]; then
  # Tue 08:05 (the week's open) and Wed/Sat/Sun 20:05 (the night before a game
  # day): archive the game board, price nothing, email nothing. Thursday's card
  # reads the earliest snapshot back as the open and stamps each row's drift;
  # the CLV sheet then shows open -> taken -> close. ~3 Odds API credits.
  # Tuesday's run also prices that same board into the early ledger (record
  # only, write-once per week, no extra fetch): `nfl-engine early-report`
  # compares it with the card at the close.
  pull_latest
  if [[ "$(date +%w)" == "2" ]]; then
    nfl-engine open --early || echo "[$(date)] 'nfl-engine open --early' exited non-zero" >&2
  else
    nfl-engine open || echo "[$(date)] 'nfl-engine open' exited non-zero" >&2
  fi
elif [[ "$MODE" == slate-* ]]; then
  # A slate pass: price the games starting inside the next ${SLATE_WINDOW_HOURS}
  # hours -- off posted lineups, on the board as it stands -- then write that
  # block's slate article and email it with the bet card. The run folds these
  # games into today's predictions/Excel and leaves every other game as it was,
  # so the audit still grades one card per slate and the refused early rows
  # keep their reasons. Same caffeinate arrangement as the morning job so
  # WeasyPrint keeps its DYLD path.
  BLOCK="${MODE#slate-}"
  if ! mlb_in_season; then mlb_off_note "slate pass $BLOCK"; exit 0; fi
  /usr/bin/caffeinate -i -w $$ &
  arm_next_slate
  pull_latest
  # Posted lineups, stamped now: a study of who a team sent out (and when that
  # was known) needs the nine as posted, not the box score's. The run records
  # them too; this catches a pass whose pricing fails before it gets there.
  mlb-engine lineups || echo "[$(date)] $BLOCK 'mlb-engine lineups' exited non-zero" >&2
  VSIN="$HOME/.mlb_engine/vsin_today.csv"
  if [[ -f "$VSIN" ]]; then
    mlb-engine run --within-hours ${SLATE_WINDOW_HOURS} --vsin-csv "$VSIN" \
      || echo "[$(date)] $BLOCK 'mlb-engine run' exited non-zero" >&2
  else
    mlb-engine run --within-hours ${SLATE_WINDOW_HOURS} \
      || echo "[$(date)] $BLOCK 'mlb-engine run' exited non-zero" >&2
  fi
  # Today's card only. "newest on disk" would silently email yesterday's slate
  # as today's on any day the run failed, which is exactly when it matters.
  OUT="$HOME/.mlb_engine/output"
  day=$(date +%Y-%m-%d)
  if [[ -f "$OUT/mlb_recommendations_$day.xlsx" ]]; then
    mlb-engine card || echo "[$(date)] $BLOCK card exited non-zero" >&2
    python -m scripts.regen_slate "$day" --block "$BLOCK" \
      || echo "[$(date)] $BLOCK slate article failed" >&2
    # A pass with no games in its window writes no article, and sends nothing.
    if [[ ! -f "$OUT/PayoffPitch_Slate_${day}_$BLOCK.pdf" ]]; then
      echo "[$(date)] no $BLOCK games today; nothing to email" >&2
    else
      # The regression articles, the power screen, the totals sheet and the
      # worksheet read the day's Statcast and the card as priced so far. Each is
      # written once, by the first pass of the day that can, and the once-a-day
      # pieces ride with the first pass that sends them. A piece whose generator
      # failed is retried by every later pass, and a pass that writes one after
      # the stamp is down sends the daily set again so it reaches the inbox.
      DAILY_STAMP="$OUT/.daily_sent_$day"
      WITH_DAILY=""
      [[ -f "$DAILY_STAMP" ]] || WITH_DAILY="--with-daily"
      if [[ ! -f "$OUT/PayoffPitch_Regression_$day.pdf" ]]; then
        pkl=$(ls -t "$HOME/.mlb_engine/cache/"statcast_*.pkl 2>/dev/null | head -1) || true
        if [[ -n "$pkl" ]]; then
          python -m scripts.regen_regression --date "$day" --statcast "$(basename "$pkl")" \
            && WITH_DAILY="--with-daily" \
            || echo "[$(date)] regression articles failed" >&2
        else
          echo "[$(date)] no Statcast cache pkl; skipping regression articles" >&2
        fi
      fi
      if [[ ! -f "$OUT/power_screen_$day.pdf" ]]; then
        python scripts/power_screen.py --date "$day" \
          && WITH_DAILY="--with-daily" \
          || echo "[$(date)] power screen failed" >&2
      fi
      # --if-stale: a sheet on an older band version is rescored, and one with a
      # TBD starter or a blank Engine column is rebuilt until the first pitch;
      # otherwise it is kept. Checked every pass; a rewrite re-sends the package.
      sheet_mark="$(mktemp -t totals_mark)"
      python -m scripts.totals_sheet "$day" --if-stale \
        && { [[ ! "$OUT/totals_sheet_$day.xlsx" -nt "$sheet_mark" ]] || WITH_DAILY="--with-daily"; } \
        || echo "[$(date)] totals sheet failed" >&2
      rm -f "$sheet_mark"
      if [[ ! -f "$OUT/totals_audit_$day.xlsx" ]]; then
        python -m scripts.totals_audit "$day" \
          && WITH_DAILY="--with-daily" \
          || echo "[$(date)] totals audit failed" >&2
      fi
      # The daily worksheet: matchup gaps + the prices they were written at,
      # yesterday's rows graded. Once a day, plus a rewrite before first pitch
      # while a game still lacks a starter score; a re-run re-writes only ungraded rows.
      ws_mark="$(mktemp -t worksheet_mark)"
      python -m scripts.daily_worksheet "$day" --if-incomplete \
        && { [[ ! "$OUT/worksheet_$day.xlsx" -nt "$ws_mark" ]] || WITH_DAILY="--with-daily"; } \
        || echo "[$(date)] daily worksheet failed" >&2
      rm -f "$ws_mark"
      # Season-to-date totals sheet + worksheet audit, after both ledgers are graded.
      if [[ ! -f "$OUT/season_audit_$day.pdf" ]]; then
        python -m scripts.season_audit --daily "$day" \
          && WITH_DAILY="--with-daily" \
          || echo "[$(date)] season audit failed" >&2
      fi
      # shellcheck disable=SC2086  # WITH_DAILY is one flag or nothing
      if python -m scripts.email_daily_package "$day" --block "$BLOCK" $WITH_DAILY; then
        if [[ -n "$WITH_DAILY" ]]; then touch "$DAILY_STAMP"; fi
      else
        echo "[$(date)] $BLOCK package email failed" >&2
      fi
    fi
  else
    echo "[$(date)] no workbook for $day; skipping the $BLOCK email" >&2
  fi
else
  # The morning job (before noon): capture the Opta benchmark, then grade
  # yesterday and email the ledger/report.
  #
  # Keep the Mac awake WITHOUT wrapping the engine in caffeinate: caffeinate is
  # a SIP-protected /usr/bin binary, and launching it strips DYLD_* from the
  # environment -- so WeasyPrint, run as caffeinate's child, could not find the
  # Homebrew libs. Instead hold a background caffeinate tied to THIS script's
  # PID and run the engine as a direct child, so DYLD_*/SSL_CERT_FILE survive.
  /usr/bin/caffeinate -i -w $$ &

  # Arm the day's first per-game close pass; each pass arms the next.
  if mlb_in_season; then
    pmset_ schedule wake "$(date +%m/%d/%Y) ${MLB_CLOSE_FIRST_WAKE_HHMM}:00" || echo "[$(date)] could not arm the first close wake" >&2
  fi
  # Wed/Sat/Sun also arm the NFL night-before board capture. %u: 1=Mon .. 7=Sun.
  case "$(date +%u)" in
    3|6|7)
      pmset_ schedule wake "$(date +%m/%d/%Y) ${NFL_EVE_WAKE_HHMM}:00" || echo "[$(date)] could not arm NFL night-before wake" >&2
      ;;
  esac

  # 0) take whatever has been merged since yesterday.
  pull_latest

  # Every-3-weeks multi-league editorial PDF guides: runs year-round (even
  # during MLB's off-season) and exits quietly unless 21+ days have elapsed
  # since the last send. Best effort so it never blocks the morning job.
  payoff-guides --if-due --email || echo "[$(date)] payoff-guides exited non-zero" >&2

  if ! mlb_in_season; then
    mlb_off_note "the morning slate arm, Opta, audit and power-screen article"
    exit 0
  fi

  # Arm the first of today's slate passes.
  arm_next_slate

  # 1)-2) nothing is priced or emailed here: a card written now would sit six or
  #       more hours out from most of the slate and be refused on the clock. The
  #       slate passes own the card, the articles and the email.

  # 3) capture the Opta benchmark, both halves of it. VSIN's day offset clamps
  #    at yesterday, so a slate missed by a day is gone permanently -- which is
  #    why this is a daemon step and not something to remember to run. day=-1
  #    brings back last night's graded outcomes; day=0 takes today's calls
  #    before the games start. Free, no credits, and a failure is not fatal.
  mlb-engine opta --day -1 || echo "[$(date)] 'mlb-engine opta --day -1' exited non-zero" >&2
  mlb-engine opta || echo "[$(date)] 'mlb-engine opta' exited non-zero" >&2

  # 4) grade yesterday + email the ledger/report.
  ${AUDIT_CMD} || echo "[$(date)] '${AUDIT_CMD}' exited non-zero" >&2

  # 5) the power screen's audit article: yesterday's screen graded (arms,
  #    every kept bat vs the starter, positions vs price), the season's ledger,
  #    and the commentary. --if-new sends nothing on a morning after no screen,
  #    so it closes after the last game and reopens with the next season's first
  #    screen. Best effort: it never blocks the rest of the morning.
  python scripts/power_screen_audit.py --article --email --if-new \
    || echo "[$(date)] power screen audit article failed" >&2
fi
