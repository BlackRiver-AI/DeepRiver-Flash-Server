#!/usr/bin/env bash
# Native-precision smoke test: requires the converted backbone, its manifest
# and config/native-capabilities.json decode+prefill=true. Starts DeepRiver
# with --profile native, asks one greedy question, prints the server's usage
# counters, then stops it. Never touches other processes.
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE="${BASE:-http://127.0.0.1:8091}"
CONFIG="$PROJECT_DIR/config/deepriver.native.env"
OUT="${NATIVE_OUT:-/opt/models/DeepSeek-V4.1-Flash-1214-Native-Lossless}"

[[ -r "$OUT/native-manifest.json" ]] || { echo "no native manifest in $OUT" >&2; exit 2; }
[[ "$("$PROJECT_DIR/start.sh" --list-profiles | awk '$1=="native"{print $5}')" == "yes" ]] || {
  echo "native profile is not available; see ./start.sh --list-profiles" >&2; exit 2; }

"$PROJECT_DIR/start.sh" --yes --config "$CONFIG" --profile native --context 32768 >/tmp/deepriver-native-start.log 2>&1 &
for _ in $(seq 1 180); do
  if curl -fsS --max-time 3 "$BASE/ready" >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS --max-time 5 "$BASE/ready" >/dev/null || { tail -20 /tmp/deepriver-native-start.log; echo "native server did not become ready" >&2; exit 1; }

curl -sS --max-time 300 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model":"DeepRiver-V4.1-Flash-Native",
  "messages":[{"role":"user","content":"What is the capital of France? Give only the city name."}],
  "temperature":0,"max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}' \
  | python3 -c '
import json,sys
d=json.load(sys.stdin); c=d["choices"][0]; u=d.get("usage",{})
print("text:",repr(c.get("message",{}).get("content")))
print("finish:",c.get("finish_reason"))
print("prefill_ms:",round(u.get("gufo",{}).get("prefill_ms",0),1),
      "decode_ms:",round(u.get("gufo",{}).get("decode_ms",0),1),
      "prompt:",u.get("prompt_tokens"),"completion:",u.get("completion_tokens"))
'
"$PROJECT_DIR/stop.sh" --timeout 120 | tail -2
