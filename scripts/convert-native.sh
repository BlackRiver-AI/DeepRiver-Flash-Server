#!/usr/bin/env bash
# Convert the official DeepSeek-V4.1-Flash-1214 safetensors into the DeepRiver
# native-precision GGUF split, bit-for-bit, without storing a second copy of the
# source checkpoint.
#
# The converter is libosmos v0.31.0's ds4_lossless_gguf.py (MIT, vendored under
# tools/convert with its notice). It reads bounded ranges from Hugging Face and
# writes one dense shard plus N expert shards. Output shards are written to a
# .part file and renamed, so rerunning resumes at the next missing shard.
#
#   scripts/convert-native.sh                 # all shards into the default dir
#   scripts/convert-native.sh --only 2,3      # specific expert shards
#   NATIVE_OUT=/path scripts/convert-native.sh
#
# The MXFP8 Engram is NOT produced here: the existing Unsloth table is reused.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODEL_HOME="${MODEL_HOME:-/opt/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF}"
BASE="${BASE_FIRST_SHARD:-$MODEL_HOME/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf}"
NATIVE_OUT="${NATIVE_OUT:-/opt/models/DeepSeek-V4.1-Flash-1214-Native-Lossless}"
CONVERTER="$PROJECT_DIR/tools/convert/ds4_lossless_gguf.py"
EXPECTED_NEED_BYTES=$((315 * 1024 * 1024 * 1024))   # ~299 GB weights + slack

[[ -r "$BASE" ]] || { echo "convert-native: base GGUF missing: $BASE" >&2; exit 2; }
[[ -x "$CONVERTER" || -r "$CONVERTER" ]] || { echo "convert-native: converter missing" >&2; exit 2; }

avail="$(df -B1 --output=avail "$(dirname "$NATIVE_OUT")" | tail -1 | tr -d ' ')"
if (( avail < EXPECTED_NEED_BYTES )); then
  echo "convert-native: need ~$((EXPECTED_NEED_BYTES/1024/1024/1024)) GiB free, have $((avail/1024/1024/1024)) GiB" >&2
  echo "  free space or set NATIVE_OUT to a larger filesystem; nothing was downloaded" >&2
  exit 3
fi

mkdir -p "$NATIVE_OUT"
echo "base:    $BASE"
echo "output:  $NATIVE_OUT"
echo "free:    $((avail/1024/1024/1024)) GiB"

# The converter fetches its own headers on first use and reuses headers.json.
exec python3 "$CONVERTER" "$BASE" "$NATIVE_OUT" "$@"
