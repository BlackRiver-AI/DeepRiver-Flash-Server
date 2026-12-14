#!/usr/bin/env bash
# Native tool call (DeepSeek DSML is parsed server-side into OpenAI tool_calls).
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8091}"
MODEL="${MODEL:-blackriver-deepriver-flash-1214}"

curl -sS "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d @- <<JSON | python3 -m json.tool
{
  "model": "$MODEL",
  "messages": [
    {"role": "user", "content": "What is the weather in Paris right now? Use the tool."}
  ],
  "temperature": 0,
  "max_tokens": 256,
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Current weather for a city",
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"]
      }
    }
  }]
}
JSON
