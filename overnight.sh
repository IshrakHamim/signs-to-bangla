#!/bin/bash
# overnight.sh — runs Claude Code on this project unattended.
#  - Starts Claude with PROMPT.md, then keeps starting fresh sessions until PROGRESS.md says ALL_DONE.
#  - Runs long jobs (training, extraction) itself on your Mac, with Claude switched off, so no usage is spent waiting.
#  - When your usage limit is hit, waits until the reset time shown in the message, then resumes.
#  - Keeps the Mac awake while it runs (plugged in, lid open).
#
# Usage:
#   ./overnight.sh           start or resume
#   ./overnight.sh --check   only run the pre-flight checks
#
# Options (environment variables):
#   MODE=auto                 permission mode (default). Use MODE=bypassPermissions only if auto mode is unavailable.
#   MODEL=opus                Claude model (default opus, the strongest for coding; MODEL=sonnet uses your limit more slowly)
#   ALLOW_SLEEP=1             sleep the Mac while waiting for a usage reset, but only when no job is running.
#                             Needs passwordless pmset (see the setup notes). Default 0 = stay awake.
#   SHUTDOWN=1                shut the Mac down when PROGRESS.md says ALL_DONE (default 1; SHUTDOWN=0 to keep it on).
#                             Needs passwordless shutdown (see the setup notes).

set -u
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
MODE="${MODE:-auto}"
MODEL="${MODEL:-opus}"
ALLOW_SLEEP="${ALLOW_SLEEP:-0}"
SHUTDOWN="${SHUTDOWN:-1}"
OV="$ROOT/.overnight"
LOGS="$ROOT/logs/overnight"
mkdir -p "$OV" "$LOGS" "$ROOT/logs/jobs"
export OVERNIGHT_RUNNER=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/overnight.log"; }

status() { grep -m1 '^STATUS:' PROGRESS.md 2>/dev/null | awk '{print $2}'; }

hash_progress() {
  if [ -f PROGRESS.md ]; then
    (md5 -q PROGRESS.md 2>/dev/null || md5sum PROGRESS.md | cut -d' ' -f1)
  else
    echo "none"
  fi
}

# ---------- keep the Mac awake ----------
CAF_PID=""
keep_awake() {
  if [ -n "$CAF_PID" ] && kill -0 "$CAF_PID" 2>/dev/null; then return; fi
  caffeinate -ims -w $$ &
  CAF_PID=$!
}
stop_keep_awake() {
  if [ -n "$CAF_PID" ]; then kill "$CAF_PID" 2>/dev/null; fi
  CAF_PID=""
}

# ---------- pre-flight ----------
preflight() {
  local ok=1
  command -v claude >/dev/null 2>&1 || { echo "MISSING: Claude Code CLI ('claude'). Install it and run 'claude' once to log in."; ok=0; }
  command -v docker >/dev/null 2>&1 || { echo "MISSING: Docker Desktop."; ok=0; }
  if command -v docker >/dev/null 2>&1; then
    docker info >/dev/null 2>&1 || { echo "Docker Desktop is not running. Open it."; ok=0; }
    docker model status >/dev/null 2>&1 || { echo "Docker Model Runner is not enabled (Docker Desktop > Settings > AI)."; ok=0; }
  fi
  command -v uv >/dev/null 2>&1 || { echo "MISSING: uv  ->  brew install uv"; ok=0; }
  command -v git >/dev/null 2>&1 || { echo "MISSING: git  ->  xcode-select --install"; ok=0; }
  # Kaggle credentials are not needed: the dataset downloads anonymously via the first job (.overnight/job.sh).
  [ -f PROMPT.md ] || { echo "MISSING: PROMPT.md in this folder."; ok=0; }
  if ! pmset -g batt 2>/dev/null | grep -q "AC Power"; then
    echo "WARNING: not on AC power. Plug in the charger and keep the lid open."
  fi
  if [ "$ok" = 1 ] && command -v claude >/dev/null 2>&1; then
    local t
    t=$(claude -p "Reply with exactly: READY" --permission-mode "$MODE" --model "$MODEL" 2>&1 | tail -n 5)
    if echo "$t" | grep -q "READY"; then
      echo "Claude login and permission mode '$MODE' OK."
    elif echo "$t" | grep -qiE "usage limit|limit reached|hit your limit|resets?"; then
      echo "Your usage limit is reached right now; the runner will wait for the reset and then start."
    else
      echo "Claude test call failed with MODE=$MODE:"; echo "$t"
      echo "If auto mode is unavailable on your account, run: MODE=bypassPermissions ./overnight.sh"
      echo "If Opus is unavailable on your plan, run: MODEL=sonnet ./overnight.sh"
      ok=0
    fi
  fi
  if [ "$SHUTDOWN" = 1 ]; then
    if sudo -n -l /sbin/shutdown >/dev/null 2>&1; then
      echo "Auto-shutdown when finished: ready."
    else
      echo "NOTE: auto-shutdown is not set up (SETUP.md step 5). The Mac will stay on when the build finishes."
    fi
  fi
  if [ "$ok" = 1 ]; then echo "Pre-flight OK."; return 0; fi
  return 1
}

# ---------- usage-limit handling ----------
# Prints the epoch time of the reset if the message says e.g. "resets 4am" or "resets 4:30am".
reset_epoch() {
  local s h m ap t now
  s=$(grep -oiE 'resets?( at)? [0-9]{1,2}(:[0-9]{2})? ?(am|pm)' "$1" 2>/dev/null | tail -n 1)
  [ -z "$s" ] && return 0
  h=$(echo "$s" | grep -oE '[0-9]{1,2}' | head -n 1)
  m=$(echo "$s" | grep -oE ':[0-9]{2}' | tr -d ':')
  [ -z "$m" ] && m="00"
  ap=$(echo "$s" | grep -oiE '(am|pm)' | tr '[:upper:]' '[:lower:]')
  h=$((10#$h))
  if [ "$ap" = "pm" ] && [ "$h" -lt 12 ]; then h=$((h + 12)); fi
  if [ "$ap" = "am" ] && [ "$h" -eq 12 ]; then h=0; fi
  t=$(date -j -f "%Y-%m-%d %H:%M:%S" "$(date +%Y-%m-%d) $(printf '%02d' "$h"):$m:00" +%s 2>/dev/null) || return 0
  now=$(date +%s)
  if [ "$t" -le "$now" ]; then t=$((t + 86400)); fi
  echo "$t"
}

hit_limit() {
  local size
  size=$(wc -c < "$LAST_OUT" | tr -d ' ')
  [ "$size" -lt 4000 ] || return 1
  grep -qiE "usage limit|limit reached|hit your limit|limit will reset|resets? (at )?[0-9]{1,2}(:[0-9]{2})? ?(am|pm)|out of usage|weekly limit" "$LAST_OUT"
}

wait_for_reset() {
  local target wake
  target=$(reset_epoch "$LAST_OUT")
  if [ -z "$target" ]; then target=$(( $(date +%s) + 20 * 60 )); fi
  target=$((target + 180))
  log "Usage limit reached. Waiting until $(date -r "$target" '+%H:%M'), then resuming."
  if [ "$ALLOW_SLEEP" = 1 ]; then
    wake=$(date -r "$target" '+%m/%d/%y %H:%M:%S')
    if sudo -n /usr/bin/pmset schedule wake "$wake" >/dev/null 2>&1; then
      log "Putting the Mac to sleep; wake scheduled for $wake."
      stop_keep_awake
      sleep 5
      pmset sleepnow >/dev/null 2>&1
    else
      log "ALLOW_SLEEP=1 but passwordless pmset is not set up; staying awake instead."
    fi
  fi
  while [ "$(date +%s)" -lt "$target" ]; do sleep 60; done
  keep_awake
}

# ---------- shutdown when finished ----------
shutdown_mac() {
  [ "$SHUTDOWN" = 1 ] || { log "SHUTDOWN=0, leaving the Mac on."; return; }
  git add -A >/dev/null 2>&1 && git commit -qm "Final state before shutdown" >/dev/null 2>&1
  log "Build finished. Shutting the Mac down in 2 minutes (Ctrl+C here cancels)."
  sleep 120
  stop_keep_awake
  if sudo -n /sbin/shutdown -h now "Signs to Bangla build finished" >/dev/null 2>&1; then
    log "Shutdown started."
  elif osascript -e 'tell application "System Events" to shut down' >/dev/null 2>&1; then
    log "Shutdown requested through System Events."
  else
    log "Could not shut down automatically (see SETUP.md step 5). Leaving the Mac on."
  fi
}

# ---------- jobs ----------
JOB_NOTE=""
run_job() {
  local ts jl start rc mins
  ts=$(date +%Y%m%d-%H%M%S)
  jl="logs/jobs/job-$ts.log"
  mv "$OV/job.sh" "$OV/running-job.sh"
  log "JOB start ($jl): $(head -c 240 "$OV/running-job.sh" | tr '\n' ' ')"
  start=$(date +%s)
  bash "$OV/running-job.sh" > "$jl" 2>&1
  rc=$?
  mins=$(( ($(date +%s) - start) / 60 ))
  mv "$OV/running-job.sh" "$OV/done-job-$ts.sh"
  printf 'job_file: .overnight/done-job-%s.sh\nexit_code: %s\nminutes: %s\nlog: %s\n' "$ts" "$rc" "$mins" "$jl" > "$OV/last_job.txt"
  log "JOB end: exit $rc after $mins min."
  JOB_NOTE="A long job just finished: read .overnight/last_job.txt, then only the last 40 lines of its log, and continue."
}

# ---------- Claude sessions ----------
LAST_OUT=""
LAST_RC=0
run_claude() {
  LAST_OUT="$LOGS/session-$(date +%Y%m%d-%H%M%S).log"
  log "Claude session start (mode=$MODE, model=$MODEL)."
  claude -p "$1" --permission-mode "$MODE" --model "$MODEL" > "$LAST_OUT" 2>&1
  LAST_RC=$?
  log "Claude session end (exit $LAST_RC): $(tail -c 300 "$LAST_OUT" | tr '\n' ' ')"
}

# ---------- main ----------
if [ "${1:-}" = "--check" ]; then preflight; exit $?; fi
preflight || { echo "Fix the items above, then run ./overnight.sh again."; exit 1; }

if [ ! -d .git ]; then
  git init -q
  git config user.name >/dev/null 2>&1 || git config user.name "Signs to Bangla"
  git config user.email >/dev/null 2>&1 || git config user.email "build@local"
  printf '.overnight/\nlogs/\ndata/raw/\ndata/landmarks/\ndata/*.sqlite\nmodels/\nmlflow/\n.venv/\n' > .gitignore
  git add -A && git commit -qm "Kit: build spec and overnight runner"
fi

keep_awake
trap 'stop_keep_awake; log "Runner stopped."; exit 0' INT TERM

if [ -f "$OV/running-job.sh" ]; then
  mv "$OV/running-job.sh" "$OV/job.sh"
  log "Found an interrupted job; running it again (jobs are resumable)."
fi

FINISHED=0
no_progress=0
last_hash="$(hash_progress)"
while true; do
  case "$(status)" in
    ALL_DONE) log "PROGRESS.md says ALL_DONE. Finished."; FINISHED=1; break ;;
    BLOCKED)  log "Blocked. Read NEEDS_USER.md, fix it, set STATUS: WORKING in PROGRESS.md, and run again."; break ;;
  esac

  if [ -f "$OV/job.sh" ]; then run_job; continue; fi

  if [ ! -f PROGRESS.md ]; then
    prompt="Read PROMPT.md in this folder completely: it is the full spec for this project. Start with milestone M0 and follow every rule in it."
  else
    prompt="Continue building this project. Read CLAUDE.md and PROGRESS.md first, then only the parts of PROMPT.md you need. $JOB_NOTE Do the next milestone, follow every rule in PROMPT.md, update PROGRESS.md and commit before you stop."
  fi

  run_claude "$prompt"
  if hit_limit; then wait_for_reset; continue; fi
  JOB_NOTE=""

  h="$(hash_progress)"
  if [ "$h" = "$last_hash" ] && [ ! -f "$OV/job.sh" ]; then
    no_progress=$((no_progress + 1))
  else
    no_progress=0
  fi
  last_hash="$h"
  if [ "$no_progress" -ge 3 ]; then
    log "Three sessions in a row made no progress; stopping to protect your usage. See $LAST_OUT."
    break
  fi
  if [ "$LAST_RC" -ne 0 ]; then
    log "Claude exited with code $LAST_RC; retrying in 5 minutes."
    sleep 300
  fi
done

stop_keep_awake
if [ "$FINISHED" = 1 ]; then shutdown_mac; fi
