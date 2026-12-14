#!/usr/bin/env bash
# DeepRiver benchmark driver. The server must already be running.
#
#   bench/bench.sh prefill            # 2K prompt, prompt tokens/s
#   bench/bench.sh decode             # short prompt, decode tokens/s + TTFT
#   bench/bench.sh cache              # same prompt twice, cached tokens
#   bench/bench.sh tools              # one tool call, JSON arguments valid?
#   bench/bench.sh agent --turns 6    # scripted tool loop
#   bench/bench.sh vision --image img.png
#
# Environment: BASE_URL (default http://127.0.0.1:8091), MODEL.
set -Eeuo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8091}"
MODEL="${MODEL:-blackriver-deepriver-flash-1214}"

if [[ $# -lt 1 ]]; then
  sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
fi

MODE="$1"; shift
exec python3 "$HERE/bench.py" --base-url "$BASE_URL" --model "$MODEL" --mode "$MODE" "$@"
