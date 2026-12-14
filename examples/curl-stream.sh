#!/usr/bin/env bash
# Streaming chat completion with reasoning tokens.
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8091}"
MODEL="${MODEL:-blackriver-deepriver-flash-1214}"

curl -sSN "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d @- <<JSON
{
  "model": "$MODEL",
  "messages": [
    {"role": "user", "content": "Explain in two sentences why a KV cache makes decoding cheaper."}
  ],
  "temperature": 0,
  "max_tokens": 512,
  "stream": true,
  "stream_options": {"include_usage": true}
}
JSON
