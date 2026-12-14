#!/usr/bin/env bash
# CPU-only loader regression tests. No ROCm, no Gufo build, no model weights.
#
#  1. applies the DeepRiver patch series to a throwaway copy of vendor/gufo;
#  2. compiles runtime/shard_layout.cpp with g++ and runs its unit tests on
#     synthetic GGUF files (engram last/middle, missing/duplicate tables,
#     split and tensor-count mismatches, unsupported row types);
#  3. when MODEL_ROOT is set (or found in config/deepriver.env), runs the same
#     discovery on the real 1214 shards and prints the plan.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/deepriver-loader-XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

[[ -d "$PROJECT_DIR/vendor/gufo" ]] || { echo "vendor/gufo missing" >&2; exit 1; }

rsync -a --exclude '.git' "$PROJECT_DIR/vendor/gufo/" "$TMP/src/"
for p in "$PROJECT_DIR"/patches/*.patch; do
  [[ -e "$p" ]] || continue
  echo "applying $(basename "$p")"
  patch --batch --forward --silent -p1 -d "$TMP/src" <"$p"
done
if find "$TMP/src" -name '*.rej' -print -quit | grep -q .; then
  echo "patch rejection" >&2
  exit 1
fi

grep -q '_deepseek41flash_test(shard_layout' "$TMP/src/src/models/deepseek41flash/extension.cmake" || {
  echo "shard_layout_test is not registered in extension.cmake" >&2
  exit 1
}

echo "compiling the shard-layout unit"
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -I "$TMP/src/src/models/deepseek41flash" \
  "$TMP/src/src/models/deepseek41flash/runtime/shard_layout.cpp" \
  "$TMP/src/src/models/deepseek41flash/tests/shard_layout_test.cpp" \
  -o "$TMP/shard_layout_test"
"$TMP/shard_layout_test"

# Real model, headers only.
MODEL_ROOT="${MODEL_ROOT:-}"
if [[ -z "$MODEL_ROOT" && -r "$PROJECT_DIR/config/deepriver.env" ]]; then
  MODEL_ROOT="$(sed -n 's/^MODEL_ROOT="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$PROJECT_DIR/config/deepriver.env" | head -n1)"
fi
if [[ -n "$MODEL_ROOT" && -d "$MODEL_ROOT" ]]; then
  echo
  echo "checking the real shard layout in $MODEL_ROOT"
  g++ -std=c++20 -O2 -Wall -Wextra \
    -I "$TMP/src/src/models/deepseek41flash" \
    "$TMP/src/src/models/deepseek41flash/runtime/shard_layout.cpp" \
    "$PROJECT_DIR/tools/layout_check.cpp" -o "$TMP/layout_check"
  mapfile -t shards < <(find "$MODEL_ROOT" -maxdepth 1 -name '*-of-*.gguf' -print | sort)
  "$TMP/layout_check" "${shards[@]}" | tail -n 12
else
  echo
  echo "MODEL_ROOT not set; skipped the real-model layout check"
fi

echo
echo "loader tests: OK"
