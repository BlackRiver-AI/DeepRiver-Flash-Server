#!/usr/bin/env bash
# BlackRiver DeepRiver Flash Server -- start.
#
# Loads nothing unless every gate passes AND the user confirms. Use --dry-run
# for a full preflight that never launches the server.
#
#   ./start.sh --dry-run            # preflight + effective configuration
#   ./start.sh                      # asks "type start to confirm"
#   ./start.sh --yes                # non-interactive confirmation
#   ./start.sh --yes --wait         # also wait for GET /ready
#
# This script never kills or stops anything, never tunes the system and never
# touches ComfyUI or any other workload.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
CONFIG_FILE="${DEEPRIVER_CONFIG:-$PROJECT_DIR/config/deepriver.env}"
PYTHON3="${PYTHON3:-python3}"

DRY_RUN=0
ASSUME_YES=0
WAIT_READY=0
PRINT_ONLY=0
ALLOW_COEXIST_CLI=0

usage() {
  sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --dry-run          Run every check, print the configuration, do not launch.
  --yes              Do not ask for confirmation (still refuses on failed gates).
  --wait             After launch, wait for GET /ready up to LOAD_TIMEOUT.
  --print-config     Print the effective configuration and exit.
  --allow-coexist    Allow launching beside ComfyUI/other GPU workloads.
  --config PATH      Use another configuration file.
  -h, --help         This text.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    --wait) WAIT_READY=1 ;;
    --print-config) PRINT_ONLY=1; DRY_RUN=1 ;;
    --allow-coexist) ALLOW_COEXIST_CLI=1 ;;
    --config) CONFIG_FILE="${2:?--config needs a path}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "start.sh: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

trap 'rc=$?; echo "start.sh: failed at line $LINENO (exit $rc)" >&2' ERR

# --- configuration ---------------------------------------------------------

if [[ ! -r "$CONFIG_FILE" ]]; then
  echo "start.sh: configuration not found: $CONFIG_FILE" >&2
  exit 2
fi
# An optional base file (DEEPRIVER_BASE_CONFIG) is sourced first so a small
# role file can override the reviewed defaults.
base_config="$(sed -n 's/^DEEPRIVER_BASE_CONFIG=//p' "$CONFIG_FILE" | head -n1 | tr -d '"')"
if [[ -n "$base_config" ]]; then
  case "$base_config" in
    /*) ;;
    *) base_config="$PROJECT_DIR/$base_config" ;;
  esac
  if [[ -r "$base_config" ]]; then
    set -a
    # shellcheck source=/dev/null
    source "$base_config"
    set +a
  else
    echo "start.sh: base configuration not readable: $base_config" >&2
    exit 2
  fi
fi
set -a
# shellcheck source=/dev/null
source "$CONFIG_FILE"
set +a

: "${HOST:=127.0.0.1}"
: "${PORT:=8091}"
: "${SERVED_MODEL_NAME:=blackriver-deepriver-flash-1214}"
: "${CONTEXT:=32768}"
: "${SESSIONS:=1}"
: "${MEMORY_PROFILE:=safe}"
: "${EXPERT_CACHE_BYTES:=}"
: "${STREAM_EXPERTS:=1}"
: "${ALLOW_COEXIST:=0}"
: "${DSPARK_ENABLED:=0}"
: "${VISION_ENABLED:=0}"
: "${CACHE_DISK:=$PROJECT_DIR/cache}"
: "${CACHE_RAM_BYTES:=}"
: "${SERVER_BINARY:=$PROJECT_DIR/bin/gufo}"
: "${LOG_DIR:=$PROJECT_DIR/logs}"
: "${RUN_DIR:=$PROJECT_DIR/run}"
: "${LOG_LEVEL:=info}"
: "${STOP_TIMEOUT:=120}"
: "${LOAD_TIMEOUT:=900}"
: "${EXTRA_ARGS:=}"
: "${THINK:=auto}"
: "${REASONING_EFFORT:=auto}"
: "${PREFILL_BATCH:=2048}"

if [[ "$ALLOW_COEXIST_CLI" == 1 ]]; then ALLOW_COEXIST=1; fi

export DEEPRIVER_CONFIG="$CONFIG_FILE"

mkdir -p "$LOG_DIR" "$RUN_DIR" "$PROJECT_DIR/cache"

# --- helpers ---------------------------------------------------------------

say()  { printf '%s\n' "$*"; }
fail() { printf 'start.sh: %s\n' "$*" >&2; exit 1; }

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "required command not found: $1"
}

# --- preconditions ---------------------------------------------------------

require_cmd "$PYTHON3"
[[ -d "$PROJECT_DIR/tools" ]] || fail "tools/ directory missing"

FIRST_SHARD="${FIRST_SHARD:-}"
if [[ -z "$FIRST_SHARD" ]]; then
  [[ -n "${MODEL_ROOT:-}" ]] || fail "MODEL_ROOT is not set in $CONFIG_FILE"
  mapfile -t _candidates < <(find "$MODEL_ROOT" -maxdepth 1 -name '*-00001-of-*.gguf' -print 2>/dev/null | sort)
  [[ ${#_candidates[@]} -eq 1 ]] || fail "expected exactly one *-00001-of-*.gguf in $MODEL_ROOT, found ${#_candidates[@]}"
  FIRST_SHARD="${_candidates[0]}"
fi
[[ -r "$FIRST_SHARD" ]] || fail "first shard not readable: $FIRST_SHARD"

DSPARK_ARG=()
if [[ "$DSPARK_ENABLED" == 1 ]]; then
  [[ -n "${DSPARK_MODEL:-}" && -r "$DSPARK_MODEL" ]] || fail "DSPARK_ENABLED=1 but DSPARK_MODEL is missing or unreadable"
  DSPARK_ARG=(--speculative dspark --dspark-model "$DSPARK_MODEL")
fi

MMPROJ_ARG=()
if [[ "$VISION_ENABLED" == 1 ]]; then
  [[ -n "${MMPROJ_MODEL:-}" && -r "$MMPROJ_MODEL" ]] || fail "VISION_ENABLED=1 but MMPROJ_MODEL is missing or unreadable"
  MMPROJ_ARG=(--mmproj "$MMPROJ_MODEL")
fi

# --- duplicate instance ----------------------------------------------------

PID_FILE="$RUN_DIR/deepriver.pid"
PROC_FILE="$RUN_DIR/deepriver.process.json"

if [[ -f "$PID_FILE" ]]; then
  candidate="$(head -n1 "$PID_FILE" | tr -dc '0-9')"
  if [[ -n "$candidate" && -d "/proc/$candidate" ]]; then
    cmdline="$(tr '\0' ' ' < "/proc/$candidate/cmdline" 2>/dev/null || true)"
    if [[ "$cmdline" == *"$SERVER_BINARY"* && "$cmdline" == *"serve"* ]]; then
      fail "DeepRiver is already running (pid $candidate). Use ./stop.sh first."
    fi
    fail "pid $candidate from $PID_FILE is alive but is not DeepRiver:
  $cmdline
  Inspect that process yourself; remove $PID_FILE only if it is stale."
  fi
  say "start.sh: removing stale pid file (the recorded process is gone)"
  rm -f "$PID_FILE" "$PROC_FILE"
fi

# --- preflight (read-only, no weights) -------------------------------------

PRE_ARGS=(--config "$CONFIG_FILE" --context "$CONTEXT" --sessions "$SESSIONS"
          --profile "$MEMORY_PROFILE" --prefill-batch "$PREFILL_BATCH")
if [[ -n "$EXPERT_CACHE_BYTES" ]]; then PRE_ARGS+=(--expert-cache-bytes "$EXPERT_CACHE_BYTES"); fi
if [[ "$ALLOW_COEXIST" == 1 ]]; then PRE_ARGS+=(--allow-coexist); fi

PRE_JSON="$RUN_DIR/preflight.json"
trap - ERR
set +e
"$PYTHON3" "$PROJECT_DIR/tools/preflight.py" "${PRE_ARGS[@]}" --json >"$PRE_JSON"
PRE_RC=$?
set -e
trap 'rc=$?; echo "start.sh: failed at line $LINENO (exit $rc)" >&2' ERR

if [[ $PRE_RC -ne 0 ]]; then
  say ""
  "$PYTHON3" - "$PRE_JSON" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
for note in d.get("notes", []):
    print(f"  note  {note}")
for warning in d.get("warnings", []):
    print(f"  warn  {warning}")
for problem in d.get("problems", []):
    print(f"  BLOCK {problem}")
PY
  say ""
  say "start.sh: preflight blocked (exit $PRE_RC); nothing was loaded" >&2
  exit "$PRE_RC"
fi

read -r CACHE_BYTES CACHE_GIB CACHE_PCT FIXED_GIB AVAIL_GIB HEADROOM_GIB < <("$PYTHON3" - "$PRE_JSON" <<'PYEOF'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
b, c = d["budget"]["budget"], d["budget"]["expert_cache"]
fixed = sum(b[k] for k in ("resident_dense_gib", "router_copy_gib", "kv_cache_gib",
                           "scratch_gib", "dspark_gib", "vision_gib"))
print(c["bytes"], f'{c["gib"]:.2f}', f'{c["share_of_experts_pct"]:.1f}',
      f"{fixed:.2f}", f'{b["mem_available_gib"]:.1f}', f'{b["headroom_gib"]:.1f}')
PYEOF
)

if [[ "$MEMORY_PROFILE" == maximum && "$ALLOW_COEXIST" != 1 && "$ASSUME_YES" != 1 && "$DRY_RUN" != 1 ]]; then
  say ""
  say "WARNING: the maximum memory profile leaves only ~4 GiB to the desktop,"
  say "ComfyUI and every other application. This is never the default."
fi

# --- effective configuration ----------------------------------------------

print_config() {
  cat <<EOF
BlackRiver DeepRiver Flash Server -- effective configuration
  project            $PROJECT_DIR
  binary             $SERVER_BINARY
  first shard        $FIRST_SHARD
  served model       $SERVED_MODEL_NAME
  bind               $HOST:$PORT
  context            $CONTEXT tokens (native maximum 1048576)
  sessions           $SESSIONS
  memory profile     $MEMORY_PROFILE
  expert cache       $CACHE_GIB GiB ($CACHE_PCT% of routed experts)
  fixed footprint    $FIXED_GIB GiB (dense + routers + KV + scratch + drafter + vision)
  host available     $AVAIL_GIB GiB  headroom kept $HEADROOM_GIB GiB
  stream experts     $STREAM_EXPERTS
  DSpark             $([[ ${#DSPARK_ARG[@]} -gt 0 ]] && echo "$DSPARK_MODEL" || echo off)
  vision             $([[ ${#MMPROJ_ARG[@]} -gt 0 ]] && echo "$MMPROJ_MODEL" || echo off)
  prompt cache disk  ${CACHE_DISK:-off}
  thinking           $THINK  (effort: $REASONING_EFFORT)
  log                $LOG_DIR
EOF
}

print_config
if [[ "$PRINT_ONLY" == 1 ]]; then
  say ""
  say "print-config: nothing was loaded"
  exit 0
fi

if [[ "$DRY_RUN" == 1 ]]; then
  say ""
  say "dry-run: every check passed; the server was not started and no weights were read."
  exit 0
fi

# --- explicit confirmation ------------------------------------------------

if [[ "$ASSUME_YES" != 1 ]]; then
  if [[ ! -t 0 ]]; then
    fail "no terminal to confirm on; rerun with --yes when you are ready to load the model"
  fi
  say ""
  say "This will load ~5.5 GiB of dense weights, map $([[ -n "$CACHE_GIB" ]] && echo "$CACHE_GIB GiB of") expert cache"
  say "and take the whole machine's memory budget shown above."
  printf 'Type "start" to continue: '
  read -r answer
  [[ "$answer" == "start" ]] || fail "not confirmed; nothing was loaded"
fi

# --- launch ----------------------------------------------------------------

CMD=("$SERVER_BINARY" serve llm
     --model "$FIRST_SHARD"
     --served-model-name "$SERVED_MODEL_NAME"
     --host "$HOST" --port "$PORT"
     --context "$CONTEXT" --sessions "$SESSIONS"
     --log-level "$LOG_LEVEL")
if [[ "$STREAM_EXPERTS" == 1 ]]; then CMD+=(--stream-experts); fi
if [[ -n "$CACHE_BYTES" && "$CACHE_BYTES" != 0 ]]; then CMD+=(--expert-cache-bytes "$CACHE_BYTES"); fi
if [[ -n "$CACHE_DISK" ]]; then CMD+=(--cache-disk "$CACHE_DISK"); fi
if [[ -n "$CACHE_RAM_BYTES" ]]; then CMD+=(--cache-ram-bytes "$CACHE_RAM_BYTES"); fi
if [[ -n "$THINK" ]]; then CMD+=(--think "$THINK"); fi
if [[ -n "$REASONING_EFFORT" ]]; then CMD+=(--reasoning-effort "$REASONING_EFFORT"); fi
if [[ ${#DSPARK_ARG[@]} -gt 0 ]]; then CMD+=("${DSPARK_ARG[@]}"); fi
if [[ ${#MMPROJ_ARG[@]} -gt 0 ]]; then CMD+=("${MMPROJ_ARG[@]}"); fi
if [[ -n "$EXTRA_ARGS" ]]; then
  read -r -a extra <<<"$EXTRA_ARGS"
  CMD+=("${extra[@]}")
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="$LOG_DIR/deepriver-$STAMP.log"
ln -sfn "$LOG_FILE" "$LOG_DIR/deepriver.log"

say ""
say "launching: ${CMD[*]}"
say "log:       $LOG_FILE"

cd "$PROJECT_DIR"
nohup "$SERVER_BINARY" "${CMD[@]:1}" >>"$LOG_FILE" 2>&1 </dev/null &
PID=$!
disown "$PID" 2>/dev/null || true

sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
  say ""
  say "the server exited during startup; last log lines:"
  tail -n 40 "$LOG_FILE" || true
  rm -f "$PID_FILE" "$PROC_FILE"
  fail "startup failed"
fi

STARTTIME="$(awk '{print $22}' "/proc/$PID/stat" 2>/dev/null || true)"
printf '%s\n' "$PID" >"$PID_FILE"
"$PYTHON3" - "$PROC_FILE" "$PID" "$STARTTIME" "$SERVER_BINARY" "$HOST" "$PORT" "$LOG_FILE" <<'PY'
import json, sys, time
path, pid, starttime, binary, host, port, log = sys.argv[1:]
with open(path, "w", encoding="utf-8") as f:
    json.dump({"pid": int(pid), "starttime": starttime, "binary": binary,
               "host": host, "port": int(port), "log": log,
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
PY

say ""
say "DeepRiver started: pid $PID"
say "  health   http://$HOST:$PORT/health"
say "  ready    http://$HOST:$PORT/ready"
say "  models   http://$HOST:$PORT/v1/models"
say "  logs     $LOG_FILE"
say "  stop     $PROJECT_DIR/stop.sh"

if [[ "$WAIT_READY" == 1 ]]; then
  probe_host="$HOST"
  [[ "$probe_host" == "0.0.0.0" ]] && probe_host="127.0.0.1"
  [[ "$probe_host" == "::" ]] && probe_host="[::1]"
  say ""
  say "waiting for /ready (up to ${LOAD_TIMEOUT}s); the first load reads shards from the SSD..."
  deadline=$((SECONDS + LOAD_TIMEOUT))
  until curl -fsS --max-time 3 "http://$probe_host:$PORT/ready" >/dev/null 2>&1; do
    if ! kill -0 "$PID" 2>/dev/null; then
      tail -n 60 "$LOG_FILE" || true
      fail "the server exited while loading"
    fi
    if (( SECONDS >= deadline )); then
      say "still not ready after ${LOAD_TIMEOUT}s; it may still be loading. Follow: tail -f $LOG_FILE"
      exit 0
    fi
    sleep 5
  done
  say "ready: http://$probe_host:$PORT/ready"
fi
