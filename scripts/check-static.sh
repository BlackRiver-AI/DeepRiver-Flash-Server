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
# The tracked defaults are machine-independent; the untracked local overlay
# (sourced by start.sh) carries this machine's paths.
set -a
# shellcheck source=/dev/null
source config/deepriver.env
if [[ -r config/deepriver.local.env ]]; then
  # shellcheck source=/dev/null
  source config/deepriver.local.env
fi
set +a
ARGS=(--model-root "$MODEL_ROOT")
[[ -f "$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf" ]] && ARGS+=(--dspark "$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf")
[[ -f "$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf" ]] && ARGS+=(--mmproj "$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf")
python3 tools/model_compat_check.py "${ARGS[@]}"

echo
echo "== memory budget (default profile and context from config)"
CTX="${CONTEXT:-1048576}"
PROFILE="${MEMORY_PROFILE:-maximum}"
python3 tools/memory_budget.py --model-root "$MODEL_ROOT" --context "${CTX:-1048576}" \
  --profile "${PROFILE:-maximum}" --dspark "$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf" \
  --mmproj "$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"

echo
echo "static checks: OK"
