#!/usr/bin/env bash
# Every check that needs no model load and no GPU. Safe to run any time.
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_DIR"

echo "== tools tests"
python3 tests/test_tools.py

echo
echo "== loader discovery tests"
scripts/test-loader.sh

echo
echo "== checkpoint compatibility"
MODEL_ROOT="$(sed -n 's/^MODEL_ROOT="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' config/deepriver.env | head -n1)"
MODEL_HOME="$(sed -n 's/^MODEL_HOME="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' config/deepriver.env | head -n1)"
ARGS=(--model-root "$MODEL_ROOT")
[[ -f "$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf" ]] && ARGS+=(--dspark "$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf")
[[ -f "$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf" ]] && ARGS+=(--mmproj "$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf")
python3 tools/model_compat_check.py "${ARGS[@]}"

echo
echo "== memory budget (default profile and context from config)"
CTX="$(sed -n 's/^CONTEXT=\([0-9]*\)$/\1/p' config/deepriver.env | head -n1)"
PROFILE="$(sed -n 's/^MEMORY_PROFILE=\(.*\)$/\1/p' config/deepriver.env | head -n1)"
python3 tools/memory_budget.py --model-root "$MODEL_ROOT" --context "${CTX:-1048576}" \
  --profile "${PROFILE:-maximum}" --dspark "$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf" \
  --mmproj "$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"

echo
echo "static checks: OK"
