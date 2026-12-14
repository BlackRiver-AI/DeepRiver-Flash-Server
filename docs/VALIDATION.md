# Validation programme

Two phases. **Phase A** is complete and contains no model execution. **Phase B**
loads the model and must be run by the operator, stage by stage, with explicit
approval each time.

Nothing in Phase B has been executed. No output, speed or correctness claim for
the 1214 checkpoint exists yet.

---

## Phase A — static (completed)

| # | Check | Command | Result |
| --- | --- | --- | --- |
| A1 | Files present, sizes match the pinned revision | `tools/preflight.py --hash-mode sample` | pass (9/9 GGUF) |
| A2 | SHA-256 values equal the pinned HF revision | manifest vs `SHA256SUMS` | pass (full hashing deferred) |
| A3 | GGUF headers well formed (v3, 1043 tensors) | `tools/gguf_inspect.py` | pass |
| A4 | Shard layout: Engram in shard 3 of 7 | `tools/layout_check` | pass |
| A5 | Loader discovery unit tests | `scripts/test-loader.sh` | pass (10 cases) |
| A6 | Upstream layout (table last) still supported | idem | pass |
| A7 | Every bound tensor name/shape/type | `tools/model_compat_check.py` | pass (1042 tensors) |
| A8 | All 384 experts in 40 layers | idem | pass |
| A9 | Architecture metadata vs engine constants | idem | pass (all keys) |
| A10 | Engram buckets, token map, row count, type | idem | pass (768,022,850 rows) |
| A11 | DSpark metadata and tensor shapes | idem | pass (78 tensors) |
| A12 | Vision metadata and tensor shapes | idem | pass (298 tensors) |
| A13 | Tokenizer, chat template, tool syntax | idem + template read | pass |
| A14 | Memory budget arithmetic | `tools/memory_budget.py` | pass |
| A15 | start/stop lifecycle (with a stub process) | `start.sh`/`stop.sh` | pass |
| A16 | Coexistence gate with ComfyUI running | `start.sh --dry-run` | blocks correctly |
| A17 | CMake configure for gfx1151 with patched tree | `scripts/build.sh` (configure) | pass |
| A18 | Full compile + `bin/gufo` | `scripts/build-watch.sh` | pass (0.42.0-deepriver, 455 MB) |
| A19 | Binary checks: `--version`, `ldd`, gfx1151 code objects, provider symbols | `bin/gufo --version`, `ldd`, `strings`, `nm` | pass |
| A20 | Preflight with the validation config | `start.sh --dry-run --allow-coexist` | pass (32K, 1 session, 32 GiB cache) |

Evidence for A15/A16: the stub launch recorded a PID, `stop.sh --status` found
it, `--dry-run` refused beside ComfyUI with exit 6, and a second start refused
with the running PID. No model was involved.

Phase A is complete. The compile ran under `scripts/build-watch.sh`: 2 jobs
initially, raised to 4 while `/proc/pressure/memory` stayed at 0 and
`MemAvailable` above 100 GiB, all under `nice 19`/`ionice idle`; ComfyUI was
never touched. The binary was verified with `--version`, `ldd` (no missing
libraries), gfx1151 code-object strings and provider symbols, and the full
preflight passes with `config/deepriver.validation.env`.

Nothing in Phase B has been executed, and it still requires explicit approval.

---

## Phase B — runtime (not executed)

Rules:

* Run only with explicit approval, one stage at a time.
* ComfyUI must be stopped by **you**, or coexistence explicitly authorised.
* Record the exact command, profile, context, and the `build/BUILD-INFO`.
* A stage that fails stops the programme; do not skip ahead.
* Do not report tokens/s before stage B10, and never from a single run.

### B0. Loader-only (no GPU)

The `load_probe` binary built by `BUILD_TESTS=1` opens the model with
`validate_only` and returns before ROCm initialisation or any allocation.

```sh
PROBE=$(find build/out -name deepseek41flash_load_probe -type f | head -1)
"$PROBE" "<MODEL_ROOT>/…-00001-of-00007.gguf" \
  --dspark "<MODEL_HOME>/DeepSeek-V4.1-Flash-1214-DSpark.gguf"
```

Pass: prints the shard layout, backbone size and Engram size; exits 0; no GPU
memory allocated. This is the first proof that the patched engine accepts the
real files.

### B1. Full-stack model load

The default configuration is the complete stack: native 1M context, DSpark,
BF16 vision, expert streaming and the dynamically calculated maximum cache.

```sh
./start.sh --wait
```

Pass: the log reports `Engram table in shard 3 of 7`, six backbone shards, the
resolved cache (≈85 GiB when the machine is otherwise idle), DSpark and vision
loads; `/ready` answers; `GET /v1/models` returns
`blackriver-deepriver-flash-1214`.

If this fails, do not lower quality: rerun with
`--config config/deepriver.validation.env` (32K, safe 32 GiB, DSpark/vision
off) to locate the failing component, then re-enable one axis at a time.

### B2. Ordinary autoregressive generation (DSpark on)

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"blackriver-deepriver-flash-1214","messages":[{"role":"user",
       "content":"What is the capital of France? Give only the city name."}],
       "temperature":0,"max_tokens":64}'
```

Pass: "Paris"-class answer; no repetition collapse; coherent multi-paragraph
output for three different prompts. Record the raw JSON.

### B3. Correctness and reference behaviour

* Tokenizer round-trip on the checkpoint's `chat_template.jinja` golden cases
  (upstream `deepseek41flash.chat_template_test`, CPU).
* Determinism: the same prompt twice at `temperature: 0` gives the same text
  (same session or fresh session).
* Reasoning: with thinking on, the answer contains a reasoned trace and ends
  with the expected stop token; with thinking off, no trace.
* Compare a handful of short factual prompts against the model's published
  examples (`examples.md`) qualitatively. No reference logits for 1214 exist
  locally; do **not** claim numerical parity with another engine without a
  proper logit comparison.

### B4. Expert streaming

* Watch `/metrics` and the log during a 2K prefill and 256 decode tokens.
* Hit/miss and read bytes must move; the process must not grow into swap.
* Restart and confirm a cold cache reproduces slower first tokens.
* Reduce `EXPERT_CACHE_BYTES` and confirm the smaller cache still serves.

Pass: no OOM, no swap growth beyond headroom, correct output throughout.

### B5. DSpark

Only after B2–B4. Start with `DSPARK_ENABLED=1`, `--wait`, then:

```sh
bench/bench.sh decode --max-tokens 256 --runs 3
```

Pass: greedy output identical to B2 for the same prompt; acceptance rate
reported; no crash on rejected drafts; disabling DSpark returns to B2
behaviour.

### B6. Prompt caching

```sh
bench/bench.sh cache --prompt-tokens 4096
```

Pass: the second request reports cached prompt tokens and is measurably faster;
changing `CONTEXT` or the model invalidates the cache rather than restoring
stale state; disk cache survives a restart and is rejected when incompatible.

### B7. Native tool calling

```sh
bench/bench.sh tools
bench/bench.sh agent --turns 6
```

Pass: a single `get_weather` call with valid JSON arguments; multi-turn loop
completes, tool ids are stable, results are accepted, and the final answer uses
them. Streamed tool calls must arrive incrementally and validate.

### B8. Vision

```sh
# VISION_ENABLED=1
bench/bench.sh vision --image /path/to.png
```

Pass: a correct, specific description; text-only requests unaffected with
vision disabled; no image bias allocated when disabled.

### B9. Long context at the native maximum

The default is `CONTEXT=1048576`; validate it directly rather than by changing
the parameter:

* prompts of 32K, 128K, 256K, 512K and ~1M tokens in the same server;
* memory before/after, KV growth close to 1.14 GiB at 1M;
* a needle-in-a-haystack prompt at each depth;
* prefill time and TTFT recorded at each depth.

Pass: no OOM, coherent recall at each depth. Accepting a `--context` value is
not proof of functional long context.

### B10. Performance

`docs/BENCHMARKS.md` protocol; report medians, cache state, acceptance and
hit rates. Targets are 20–30 tok/s decode with DSpark and 900–1,200 tok/s
prefill, measured, not assumed.

### B11. OpenCode integration

Point a copy of `examples/opencode.json` at `127.0.0.1:8091`, run a real coding
task, confirm streaming, reasoning display, tool calls, and a long session. Keep
the user's existing configuration untouched.

---

## Pass/fail policy

A capability is "validated" only when its stage above passed with recorded
evidence. Until then the status table in `README.md` says **no**, and no text in
this repository may imply otherwise.
