#!/usr/bin/env bash
# BlackRiver DeepRiver Flash Server -- stop.
#
# Stops only the instance this project started. The PID is validated against
# /proc (command line, binary path and start time) before any signal is sent.
# Never uses killall, pkill or a process-group kill, and never touches another
# Gufo, ComfyUI, Ollama or any other process.
#
#   ./stop.sh              # graceful SIGTERM, then SIGKILL only if needed
#   ./stop.sh --status     # report whether the tracked instance is running
#   ./stop.sh --timeout 60
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
CONFIG_FILE="${DEEPRIVER_CONFIG:-$PROJECT_DIR/config/deepriver.env}"
PYTHON3="${PYTHON3:-python3}"

: "${STOP_TIMEOUT:=120}"
STATUS_ONLY=0
FORCE=0

usage() {
  sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) STATUS_ONLY=1 ;;
    --force) FORCE=1 ;;
    --timeout) STOP_TIMEOUT="${2:?--timeout needs seconds}"; shift ;;
    --config) CONFIG_FILE="${2:?--config needs a path}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "stop.sh: unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ -r "$CONFIG_FILE" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$CONFIG_FILE"
  set +a
fi
local_config="$PROJECT_DIR/config/deepriver.local.env"
if [[ -r "$local_config" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$local_config"
  set +a
fi
: "${SERVER_BINARY:=$PROJECT_DIR/bin/gufo}"
: "${RUN_DIR:=$PROJECT_DIR/run}"
: "${PORT:=8091}"
: "${HOST:=127.0.0.1}"

PID_FILE="$RUN_DIR/deepriver.pid"
PROC_FILE="$RUN_DIR/deepriver.process.json"

if [[ ! -f "$PID_FILE" ]]; then
  echo "stop.sh: no PID file at $PID_FILE; DeepRiver is not running (or was not started by start.sh)"
  [[ -f "$PROC_FILE" ]] && rm -f "$PROC_FILE"
  exit 0
fi

PID="$(head -n1 "$PID_FILE" | tr -dc '0-9')"
if [[ -z "$PID" ]]; then
  echo "stop.sh: PID file is empty or corrupt; removing it" >&2
  rm -f "$PID_FILE" "$PROC_FILE"
  exit 1
fi

expected_starttime=""
expected_binary="$SERVER_BINARY"
if [[ -r "$PROC_FILE" ]]; then
  read -r expected_starttime recorded_binary < <("$PYTHON3" - "$PROC_FILE" <<'PYEOF'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
print(d.get("starttime", ""), d.get("binary", ""))
PYEOF
)
  if [[ -n "$recorded_binary" ]]; then expected_binary="$recorded_binary"; fi
fi

identity_ok() {
  local pid="$1"
  [[ -d "/proc/$pid" ]] || return 1
  local cmdline
  cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  [[ -n "$cmdline" ]] || return 1
  [[ "$cmdline" == *"$expected_binary"* ]] || return 1
  [[ "$cmdline" == *"serve"* ]] || return 1
  if [[ -n "$expected_starttime" ]]; then
    local starttime
    starttime="$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null || true)"
    [[ "$starttime" == "$expected_starttime" ]] || return 1
  fi
  return 0
}

if [[ ! -d "/proc/$PID" ]]; then
  echo "stop.sh: pid $PID is gone; removing stale files"
  rm -f "$PID_FILE" "$PROC_FILE"
  exit 0
fi

if ! identity_ok "$PID"; then
  echo "stop.sh: REFUSING to signal pid $PID: it is not the DeepRiver instance recorded here." >&2
  echo "  recorded binary: $expected_binary" >&2
  echo "  actual cmdline : $(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | cut -c1-200)" >&2
  echo "  Inspect it yourself; this script will not kill an unrelated process." >&2
  exit 1
fi

if [[ "$STATUS_ONLY" == 1 ]]; then
  echo "DeepRiver is running: pid $PID"
  echo "  $(tr '\0' ' ' < "/proc/$PID/cmdline" | cut -c1-200)"
  exit 0
fi

echo "DeepRiver pid $PID: requesting graceful shutdown (SIGTERM)"
echo "  pending prompt-cache writes are allowed to finish"
if [[ "$FORCE" == 1 ]]; then
  kill -TERM "$PID" 2>/dev/null || true
else
  kill -TERM "$PID" 2>/dev/null || true
fi

deadline=$((SECONDS + STOP_TIMEOUT))
while kill -0 "$PID" 2>/dev/null; do
  if (( SECONDS >= deadline )); then
    if ! identity_ok "$PID"; then
      echo "stop.sh: process identity changed while waiting; not escalating" >&2
      exit 1
    fi
    echo "still running after ${STOP_TIMEOUT}s; escalating to SIGKILL for pid $PID"
    kill -KILL "$PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$PID" 2>/dev/null || break
      sleep 0.5
    done
    break
  fi
  sleep 2
done

if kill -0 "$PID" 2>/dev/null; then
  echo "stop.sh: pid $PID did not exit; leaving the PID file in place" >&2
  exit 1
fi

rm -f "$PID_FILE" "$PROC_FILE"
echo "stopped: pid $PID exited, GPU memory and model mappings released"

probe_host="$HOST"
[[ "$probe_host" == "0.0.0.0" ]] && probe_host="127.0.0.1"
[[ "$probe_host" == "::" ]] && probe_host="[::1]"
if command -v curl >/dev/null 2>&1; then
  if curl -fsS --max-time 2 "http://$probe_host:$PORT/health" >/dev/null 2>&1; then
    echo "warning: something still answers on $probe_host:$PORT (another server?)" >&2
  fi
fi
exit 0
