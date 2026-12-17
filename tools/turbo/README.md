# tools/turbo — BlackRiver hardware-aware quantization

Tools used to build and evaluate `DeepRiver-V4.1-Flash-Turbo` without touching
the native lossless checkpoint or the existing production profiles.

## Files

| file | role |
|---|---|
| `brquant.cpp` | custom quantizer: `measure` (staged native-reference error search), `build` (pure requantization from native MXFP4), `assemble` (complete split from native + reuse-safe mixed bytes + brquant only where the plan changes) |
| `plan_recipe.py` | three-signal planner: numerical sensitivity × activation-frequency cache model × measured gfx1151 kernel costs; `--zero-one-bit` excludes IQ1 types, `--imatrix` reports activation importance stats |
| `trace_histogram.py` | turns a native `DS41_EXPERT_TRACE` capture into per-layer/expert counts and a `DS41_EXPERT_HISTOGRAM_V1` cache-seeding sidecar |
| `calibration_prompts.json` | representative calibration mix (software engineering, math, tool calling, Blender, multilingual, long-context agent) |
| `coding_tasks.json` | small executed coding-task check used by `benchmarks/turbo_eval.py` |
| `lora` (sibling) | synthetic adapter helper, unrelated to Turbo |

## Build `brquant`

`brquant.cpp` links llama.cpp's `ggml-base` (MIT). In this workspace the pinned
llama.cpp source is `$HOME/llama.cpp/Rocm/llama.cpp`; build a minimal
Release `ggml-base` from a copy of its `ggml/` tree (the source checkout is
missing `ggml.pc.in`, so touch an empty one in the copy):

```sh
cp -a $HOME/llama.cpp/Rocm/llama.cpp/ggml /tmp/opencode/ggml-src
touch /tmp/opencode/ggml-src/ggml.pc.in
cmake -S /tmp/opencode/ggml-src -B /tmp/opencode/ggml-build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF
cmake --build /tmp/opencode/ggml-build --target ggml-base -j16
g++ -O3 -march=native -std=c++17 -I/tmp/opencode/ggml-src/include \
  tools/turbo/brquant.cpp /tmp/opencode/ggml-build/src/libggml-base.a \
  -pthread -lm -ldl -o /tmp/opencode/brquant
```

## Activation imatrix

```sh
# Capture per-layer routed input column importance on calibration decode
# (single-token steps; DS41_IMATRIX_DUMP is consumed by ds41_load_probe).
DS41_IMATRIX_DUMP=/tmp/opencode/imatrix.json \
  ds41_load_probe NATIVE --decode "$CALIB_IDS" --stream-experts \
  --expert-cache-bytes 34359738368
# Use it in measure/build/assemble (passed to ggml_quantize_chunk):
/tmp/opencode/brquant measure --source ... --imatrix /tmp/opencode/imatrix.json ...
/tmp/opencode/brquant build   --source ... --plan plan.json --imatrix /tmp/opencode/imatrix.json ...
# Zero-1-bit recipe (IQ2+ only) with imatrix stats in the report:
python3 tools/turbo/plan_recipe.py ... --zero-one-bit \
  --imatrix /tmp/opencode/imatrix.json --budget-gib 140 --out plan.json --report report.json
```

`brquant build` and `assemble` refuse to create output when the target
filesystem cannot hold the planned shards plus a 10% (min 8 GiB) safety margin.

## Staged search

```sh
# 1. Native activation frequency from representative workloads
#    (server started with DS41_EXPERT_TRACE=/tmp/calib.trace; prompts sent
#     from calibration_prompts.json; see artifacts/v0.4-turbo/)
python3 tools/turbo/trace_histogram.py --trace /tmp/calib.trace \
  --json artifacts/v0.4-turbo/calibration-frequency.json \
  --histogram artifacts/v0.4-turbo/turbo.expert-histogram

# 2. Numerical sensitivity on representative layers (stage 1)
/tmp/opencode/brquant measure \
  --source "$HOME/llama.cpp/GGUF Files/DeepSeek-V4.1-Flash-1214-Native-Lossless" \
  --layers 0,13,26,39 --experts 4 --threads 24 \
  --types MXFP4,IQ3_XXS,IQ2_XS,IQ2_XXS,IQ2_S,IQ1_M,IQ1_S \
  --out artifacts/v0.4-turbo/measure-stage1.json

# 3. Recipe plan + report (layer weights from hidden-state probe optional)
python3 tools/turbo/plan_recipe.py \
  --measure artifacts/v0.4-turbo/measure-stage1.json \
  --calibration artifacts/v0.4-turbo/calibration-frequency.json \
  --kernel-cost artifacts/v0.4-turbo/kernel-cost.json \
  --sensitivity artifacts/v0.4-turbo/layer-sensitivity.json \
  --budget-gib 120 --cache-gib 80 \
  --out artifacts/v0.4-turbo/plan-120.json \
  --report artifacts/v0.4-turbo/recipe-report-120.json
```

## Complete checkpoint

Pure requantization of all 46,080 expert-projection units with the CPU ggml
quantizers is a tens-of-CPU-hours job on 16 cores (stage 1 measured ~3.3 CPU-s
per sampled unit). `brquant assemble` writes a complete 9-shard native-layout
split quickly by:

1. hardlinking the native dense/MXFP8/BF16/F32 shard unchanged;
2. copying pre-quantized expert bytes from the existing GSQ-RCO mixed
   checkpoint when the planned type matches;
3. copying native MXFP4 bytes when the plan keeps MXFP4;
4. running `brquant` quantization from native MXFP4 only for planned tensors
   whose type differs.

```sh
/tmp/opencode/brquant assemble \
  --native "$HOME/llama.cpp/GGUF Files/DeepSeek-V4.1-Flash-1214-Native-Lossless" \
  --mixed  "$HOME/llama.cpp/GGUF Files/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ2_XXS" \
  --plan artifacts/v0.4-turbo/plan-delta.json \
  --out "$HOME/llama.cpp/GGUF Files/DeepSeek-V4.1-Flash-1214-Turbo" --threads 16
cp artifacts/v0.4-turbo/turbo.expert-histogram \
  "$HOME/llama.cpp/GGUF Files/DeepSeek-V4.1-Flash-1214-Turbo/DeepSeek-V4.1-Flash-1214-Turbo-00001-of-00009.gguf.expert-histogram"
```

`plan-delta.json` starts from the existing mixed checkpoint's per-layer types
and applies the strongest stage-1/activation/kernel signal change: layer 39
gate/up/down -> native MXFP4 (lossless copy) and layer 0 gate/up -> IQ1_S
(requantized by `brquant`). Every tensor's source is recorded in
`turbo-manifest.json`.
