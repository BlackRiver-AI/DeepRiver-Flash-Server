#!/usr/bin/env bash
# Non-streaming chat completion.
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8091}"
MODEL="${MODEL:-blackriver-deepriver-flash-1214}"

curl -sS "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d @- <<JSON
{
  "model": "$MODEL",
  "messages": [
    {"role": "user", "content": "What is the capital of France? Give only the city name."}
  ],
  "temperature": 0,
  "max_tokens": 64
}
JSON
echo
