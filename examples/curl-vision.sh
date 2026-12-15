#!/usr/bin/env bash
# Image input. Requires VISION_ENABLED=1 on the server.
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8091}"
MODEL="${MODEL:-blackriver-deepriver-flash-1214}"
IMAGE="${1:?usage: $0 IMAGE [PROMPT]}"
PROMPT="${2:-Describe this image in one sentence.}"

B64="$(base64 -w0 "$IMAGE")"
MIME="image/png"
case "${IMAGE,,}" in
  *.jpg|*.jpeg) MIME="image/jpeg" ;;
  *.webp) MIME="image/webp" ;;
esac

curl -sS "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d @- <<JSON
{
  "model": "$MODEL",
  "messages": [
    {"role": "user", "content": [
      {"type": "text", "text": "$PROMPT"},
      {"type": "image_url", "image_url": {"url": "data:$MIME;base64,$B64"}}
    ]}
  ],
  "temperature": 0,
  "max_tokens": 256,
  "thinking": {"type": "disabled"}
}
JSON
echo
