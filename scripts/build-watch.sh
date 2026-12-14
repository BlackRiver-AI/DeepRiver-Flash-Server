#!/usr/bin/env bash
# Guarded compile for DeepRiver.
#
# Starts at 2 parallel jobs with low CPU and I/O priority, samples memory
# pressure every 10 s, raises to 4 jobs only while the host is comfortable, and
# falls back to 2 (or stops) if memory pressure rises. Only its own ninja
# process is ever signalled.
#
#   scripts/build-watch.sh            # target gufo
#   MAX_JOBS=6 scripts/build-watch.sh
#
# Logs: build/monitor-<stamp>.log
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BUILD_DIR="$PROJECT_DIR/build/out"
TARGET="${1:-gufo}"
MAX_JOBS="${MAX_JOBS:-4}"
START_JOBS="${START_JOBS:-2}"
SAMPLE_SECONDS="${SAMPLE_SECONDS:-10}"
UPGRADE_AFTER="${UPGRADE_AFTER:-240}"     # seconds at 2 jobs before considering 4

[[ -d "$BUILD_DIR" ]] || { echo "build-watch: $BUILD_DIR missing (configure first)" >&2; exit 1; }

if [[ -f "$PROJECT_DIR/deps/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "$PROJECT_DIR/deps/env.sh"
fi
if ! cargo --version >/dev/null 2>&1 && command -v rustup >/dev/null 2>&1; then
  toolchain="$(rustup toolchain list 2>/dev/null | awk '/^[0-9]/{print $1; exit}')"
  [[ -n "$toolchain" ]] && export RUSTUP_TOOLCHAIN="$toolchain"
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$PROJECT_DIR/build/monitor-$STAMP.log"

GIB=1073741824
mem_avail_gib() { awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo; }
swap_free_gib() { awk '/SwapFree/{printf "%.1f", $2/1048576}' /proc/meminfo; }
psi_avg() { # file metric
  awk -v want="$2" '{for(i=1;i<=NF;i++){split($i,a,"="); if(a[1]==want){print a[2]; exit}}}' /proc/pressure/"$1" 2>/dev/null
}
load1() { cut -d' ' -f1 /proc/loadavg; }
comfy_rss_gib() {
  local rss
  rss="$(ps -C python -o rss=,args= 2>/dev/null | awk '/ComfyUI|main.py --listen/{s+=$1} END{print s+0}')"
  awk -v r="$rss" 'BEGIN{printf "%.1f", r/1048576}'
}
gtt_gib() {
  local v
  v="$(cat /sys/class/drm/card1/device/mem_info_gtt_used 2>/dev/null || echo 0)"
  awk -v r="$v" 'BEGIN{printf "%.1f", r/1073741824}'
}

log() { printf '%s\n' "$*" | tee -a "$LOG"; }

sample() {
  local jobs="$1" note="$2"
  printf '%s jobs=%s mem_avail=%s swap_free=%s psi_mem10=%s psi_mem60=%s psi_io60=%s load1=%s comfy_rss=%s gtt=%s %s\n' \
    "$(date +%H:%M:%S)" "$jobs" "$(mem_avail_gib)" "$(swap_free_gib)" \
    "$(psi_avg memory avg10)" "$(psi_avg memory avg60)" "$(psi_avg io avg60)" \
    "$(load1)" "$(comfy_rss_gib)" "$(gtt_gib)" "$note" | tee -a "$LOG"
}

safe_to_raise() {
  awk -v m="$(mem_avail_gib)" -v p="$(psi_avg memory avg60)" -v s="$(swap_free_gib)" \
    'BEGIN{exit !(m>28 && p<2.0 && s>15)}'
}
unsafe() {
  awk -v m="$(mem_avail_gib)" -v p="$(psi_avg memory avg10)" -v s="$(swap_free_gib)" \
    'BEGIN{exit !(m<12 || p>10.0 || s<4)}'
}

NINJA_PID=""
PHASE="start"
JOBS="$START_JOBS"
DONE=0
bad_samples=0

launch() { # jobs
  JOBS="$1"
  nice -n 19 ionice -c3 ninja -C "$BUILD_DIR" -j "$JOBS" "$TARGET" >>"$LOG" 2>&1 &
  NINJA_PID=$!
  log "== phase: ninja -j$JOBS (pid $NINJA_PID), target $TARGET"
}

stop_ninja() {
  [[ -n "$NINJA_PID" ]] || return 0
  kill -INT "$NINJA_PID" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$NINJA_PID" 2>/dev/null || return 0; sleep 1; done
  kill -TERM "$NINJA_PID" 2>/dev/null || true
  for _ in $(seq 1 20); do kill -0 "$NINJA_PID" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "$NINJA_PID" 2>/dev/null || true
}

cleanup() { stop_ninja; }
trap cleanup EXIT INT TERM

log "== guarded build $(date -Iseconds)"
log "   host: MemTotal $(awk '/MemTotal/{printf "%.1f GiB", $2/1048576}' /proc/meminfo), target $TARGET, max $MAX_JOBS jobs"
sample "$JOBS" "initial"

launch "$JOBS"
phase_started=$SECONDS

while :; do
  if ! kill -0 "$NINJA_PID" 2>/dev/null; then
    wait "$NINJA_PID" || { rc=$?; log "== ninja exited rc=$rc"; DONE=0; break; }
    DONE=1
    break
  fi
  sleep "$SAMPLE_SECONDS"
  sample "$JOBS" "phase=$PHASE"

  if [[ "$PHASE" == "start" ]] && (( SECONDS - phase_started >= UPGRADE_AFTER )) && (( JOBS < MAX_JOBS )); then
    if safe_to_raise; then
      log "== conditions safe (mem $(mem_avail_gib) GiB, psi60 $(psi_avg memory avg60)): raising to $MAX_JOBS jobs"
      stop_ninja
      PHASE="raised"
      launch "$MAX_JOBS"
      phase_started=$SECONDS
      bad_samples=0
      continue
    else
      log "== staying at $JOBS jobs (mem $(mem_avail_gib) GiB, psi60 $(psi_avg memory avg60))"
      PHASE="raised"   # do not re-evaluate every minute
      continue
    fi
  fi

  if unsafe; then
    bad_samples=$((bad_samples + 1))
    log "== pressure rising ($bad_samples): mem $(mem_avail_gib) GiB psi10 $(psi_avg memory avg10) swap $(swap_free_gib) GiB"
    if (( bad_samples >= 3 )); then
      if (( JOBS > START_JOBS )); then
        log "== falling back to $START_JOBS jobs"
        stop_ninja
        PHASE="fallback"
        launch "$START_JOBS"
        phase_started=$SECONDS
        bad_samples=0
      else
        log "== stopping: host is under pressure even at $START_JOBS jobs"
        stop_ninja
        exit 3
      fi
    fi
  else
    bad_samples=0
  fi
done

if [[ "$DONE" == 1 ]]; then
  log "== build finished: $(date +%Y%m%d-%H%M%S)"
else
  log "== build stopped: $(date +%Y%m%d-%H%M%S)"
fi
sample "$JOBS" "final"
log "== log: $LOG"
