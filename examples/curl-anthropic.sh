#!/usr/bin/env bash
# Anthropic-compatible Messages endpoint (Claude-style clients).
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8091}"
MODEL="${MODEL:-blackriver-deepriver-flash-1214}"

curl -sS "$BASE/v1/messages" \
  -H 'Content-Type: application/json' \
  -d @- <<JSON
{
  "model": "$MODEL",
  "max_tokens": 256,
  "messages": [
    {"role": "user", "content": "Give three short bullet points about Strix Halo's unified memory."}
  ]
}
JSON
echo
