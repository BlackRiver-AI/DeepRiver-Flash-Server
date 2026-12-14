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
echo "== memory budget (safe, 32K, text-only)"
python3 tools/memory_budget.py --model-root "$MODEL_ROOT" --context 32768 --profile safe

echo
echo "static checks: OK"
