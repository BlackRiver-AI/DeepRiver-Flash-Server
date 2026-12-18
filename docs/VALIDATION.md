# Validation

This page records what was actually run against the 1214 checkpoint, in the
order it was run, with the command, the expected result, the observed result
and a status. It is a ladder: each rung assumes the ones above it passed.

Status vocabulary:

| Status | Meaning |
| --- | --- |
| **pass** | Ran, produced the expected result, evidence recorded |
| **passed-with-limits** | Ran and produced the expected result only within the stated scope |
| **not validated** | Not run, or run without evidence that answers the question |

Distributional equivalence of sampled speculative decoding remains **not
validated**. v0.5 adds single-fact needle retrieval through 1M tokens (one depth
at 1M; section 18), which is not general long-context quality. Statuses are
marked in the table and explained below; nothing is extrapolated from an
adjacent rung.

---

## 0. Evidence locations

| Path | Contents |
| --- | --- |
| `build/BUILD-INFO` | host, ROCm, HIP arch, upstream commit, binary sha256 |
| `run/preflight.json` | the last preflight report |
| `logs/deepriver-<stamp>.log`, `logs/deepriver.log` | server log |
| `benchmarks/data/*.json`, `benchmarks/data/index.csv` | campaign records |
| `bench/results/*.json` | single-mode bench records |
| `artifacts/v0.1/` | V0.1 baseline: binary, log, stats, props, slots |
| `artifacts/v0.2/` | greedy/sampled equality records, server log, source |

---

## 1. Ladder summary

| # | Rung | Status |
| ---: | --- | --- |
| 1 | Static checks (no model load) | pass |
| 2 | Loader discovery on the real files | pass |
| 3 | Memory budget arithmetic | pass |
| 4 | Dry-run preflight with the default config | pass |
| 5 | Full load, ready | pass |
| 6 | Warm decode | pass |
| 7 | Fresh prefill at 8K / 16K / 32K | pass |
| 8 | Greedy equality, DSpark vs no DSpark | pass |
| 9 | Sampled behaviour under speculation | **not validated** (distributional equivalence) |
| 10 | Prompt-cache restore | pass |
| 11 | Vision | passed-with-limits (one synthetic image, V0.2 feature run) |
| 12 | Tool calling | pass (`benchmarks/data/features.json`) |
| 13 | 32K prefill with Engram instrumentation | pass |
| 14 | 1M context: allocation | pass |
| 15 | Long-context retrieval | **passed-with-limits**: v0.5 Native single-fact retrieval 32K 3/3, 64K 3/3, 128K 1/1, 256K 1/1, 1M 1/1 (depth 0.5 at 1M); general long-context quality and other depths remain untested |
| 16 | Shutdown cleanliness | pass |
| 17 | Capability matrix (10 surfaces) | pass (`benchmarks/data/features.json`) |

The table is the index; the sections below are grouped by topic, so their
numbers do not match the rung numbers one to one.

---

## 2. Static checks (no model load, no GPU)

```sh
scripts/check-static.sh
```

Runs `tests/test_tools.py`, `scripts/test-loader.sh`,
`tools/model_compat_check.py` and `tools/memory_budget.py`.

Expected: every sub-check exits 0; the compatibility check reports 1042
backbone tensors, 78 DSpark tensors, 298 vision tensors, all 384 experts in 40
layers, 768,022,850 Engram rows.

Observed: all four pass. The loader suite reports 10 synthetic cases plus the
real shards.

Status: **pass**.

### 2.1 Loader discovery on the real checkpoint

```sh
scripts/test-loader.sh
```

Applies the patch series to a throwaway copy, compiles
`runtime/shard_layout.cpp` with g++ and runs the ten-case suite, then runs the
same discovery against the installed shards when `MODEL_ROOT` is set.

Expected: ten cases pass; the real run prints `Engram in shard 3 of 7`.

Status: **pass**.

### 2.2 Memory budget arithmetic

```sh
python3 tools/memory_budget.py \
  --model-root "$MODEL_ROOT" \
  --context 1048576 --sessions 1 --profile maximum \
  --dspark  "$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf" \
  --mmproj "$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
```

Expected: positive host and GTT room, cache >= 8 GiB, and the seven device
allocations matching the GGUF-derived sizes.

Observed: dense 5.46 GiB, router copy 0.15, KV 1.14, prefill workspace 2.45,
DSpark 8.42, vision 1.41, Engram staging 0.06 GiB. Resolved cache in the
`maximum` profile: 95,907,853,231 B (89.3 GiB) on the measured machine.

Status: **pass**.

### 2.3 Dry-run preflight

```sh
./start.sh --dry-run
```

Expected: every gate passes, the resolved configuration and allocations print,
exit 0, and nothing is loaded.

Status: **pass**.

---

## 3. Full load and readiness

```sh
./start.sh --yes --wait
```

Expected log lines: `GGUF layout: 7 shards, Engram table in shard 3 of 7, 6
backbone shard(s)`, the backbone and Engram sizes, the expert seed line, then
`event=load_completed`.

Observed:

* `load_completed` elapsed 91,687 ms in one run and 101,981 ms in another.
* Expert seed: 11,124 of 11,161 experts cached (99.7%) from 88.96 GiB in
  79.51 s, of which map 61.64 s and read 17.87 s.
* After load: RSS 96,678 MiB, host `MemAvailable` 4,872 MiB, GPU device used
  107,494 MiB of 114,688 MiB.

Health and readiness:

```sh
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/ready
curl -sS  http://127.0.0.1:8091/v1/models
```

Expected: `{"status":"ok"}`; `{"status":"ready","model":"blackriver-deepriver-flash-1214"}`;
a model list whose only entry is `blackriver-deepriver-flash-1214` with
`context_length` 1048576 and `input_modalities` `["text","image"]`.

Status: **pass**.

---

## 4. Warm decode

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase decode
```

Protocol: 2 warm-up runs discarded, 6 measured runs, 128 generated tokens,
temperature 0, thinking disabled, identical prompt per workload.

Expected: stable medians per workload, DSpark acceptance reported, no repetition
collapse.

Observed (median of 6, min–max, tokens/s):

| Workload | V0.1 baseline | V0.2 no DSpark | V0.2 DSpark |
| --- | --- | --- | --- |
| code | 19.07 (16.997–19.157) | 19.75 (19.559–20.062) | 34.06 (28.115–34.146) |
| prose | 18.96 (18.858–19.198) | 19.69 (19.481–19.779) | 21.62 (21.077–21.765) |
| reasoning | 18.58 (18.516–18.669) | 19.42 (19.347–19.538) | 31.65 (30.916–31.823) |

Cold first request (expert cache not yet settled):

| Workload | V0.1 | V0.2 no DSpark | V0.2 DSpark |
| --- | --- | --- | --- |
| code | 14.90 | 18.99 | 22.45 |
| prose | 14.33 | 19.43 | 15.26 |
| reasoning | 15.13 | 19.32 | 23.52 |

DSpark greedy acceptance: code 89–96%, reasoning 79–87%, prose 44–61%.

Status: **pass**.

---

## 5. Fresh prefill

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase prefill \
  --prompt-tokens 8192,16384,32768
```

Each prompt carries a unique UUID prefix and `cache_prompt: false`, so the
number is real prefill and not a restore.

Expected: prompt tokens/s in the hundreds, rising with prompt length, no OOM.

Observed (token/s):

| Prompt | V0.2 with DSpark | V0.2 without DSpark |
| ---: | ---: | ---: |
| 8,171 | 863.7 | 885.1 (8,166) |
| 16,314 | 917.4 | 943.9 (16,312) |
| 32,596 | 930.9 | 950.7 (32,593) |

V0.1 has no campaign prefill record. Its only prefill evidence is
`artifacts/v0.1/deepriver-baseline.log` and the aggregate in
`artifacts/v0.1/stats-after.txt` (361.5 tok/s prefill over mixed requests),
which is a different protocol and is not comparable.

Status: **pass** for V0.2.

---

## 6. Greedy equality: DSpark vs no DSpark

```sh
# same binary, two launches, greedy
python3 benchmarks/campaign.py --tag greedy-dspark --phase decode      # DSPARK_ENABLED=1
# restart with DSPARK_ENABLED=0, then:
python3 benchmarks/campaign.py --tag greedy-nodspark --phase decode
```

Expected: for each workload, the measured `decode` records have the same
`text_sha256` in both files.

```sh
python3 - <<'PY'
import glob, json
def table(tag):
    out = {}
    for path in glob.glob(f"benchmarks/data/*-{tag}.json"):
        for r in json.load(open(path))["records"]:
            if r.get("workload") == "decode" and r.get("phase") == "measured":
                out[r["name"]] = r["text_sha256"]
    return out
a, b = table("greedy-dspark"), table("greedy-nodspark")
for name in sorted(a):
    print(name, "identical" if a[name] == b.get(name) else "DIFFERENT")
PY
```

Observed: identical for code, prose and reasoning. The recorded evidence is
`artifacts/v0.2/dspark-greedy-correct.json` and
`artifacts/v0.2/nodspark-greedy.json`, which are ad-hoc captures keyed by
workload with the prompt, the `content`, `usage` and wall time; their `content`
fields match per workload.

Status: **pass**.

This is the correctness evidence for the grouped BF16 kernel (patch 0002) and
the Markov BF16 quantiser (patch 0004): if either made a token's result depend
on which other tokens shared the verification launch, greedy equality would
break.

---

## 7. Sampled behaviour under speculation

```sh
python3 bench/bench.py --mode decode --max-tokens 128 --runs 1 \
  --json-out artifacts/v0.2/dspark-sampled.json     # DSPARK_ENABLED=1
python3 bench/bench.py --mode decode --max-tokens 128 --runs 1 \
  --json-out artifacts/v0.2/nodspark-sampled.json   # DSPARK_ENABLED=0
```

Temperature 0.8, seed 42.

Expected (the only defensible expectation): the two runs produce different text
because the RNG streams differ.

Observed: different text. Coherence was read qualitatively on both.

Status: **not validated**. Producing different text is expected and is not
evidence either way. No test was run that could distinguish a correct sampler
under speculation from a subtly wrong one — that would need a distributional
test (many seeds, a divergence metric, or logit-level comparison), which does
not exist here. Any text in this repository that implies sampled speculation
is distributionally equivalent is wrong.

---

## 8. Prompt-cache restore

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase cache
```

Sends the same 4,132-token prompt twice and compares
`usage.cached_tokens`.

Expected: the second request restores all prompt tokens and prefills none.

Observed: cold run prefilled 4,132 tokens; warm run restored 4,132 of 4,132
tokens from the RAM cache, prefilled 0, restore 0.6 ms.

Status: **pass**.

Agent-shaped check (system prompt plus a growing transcript, 96 tokens per
turn, 4 turns): end-to-end 16.33 tok/s, 324 generated tokens in 19.84 s.
Per-turn cached/total: 32/35, 105/124, 211/230, 313/332.

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase agent --agent-turns 4
```

Status: **pass**.

---

## 9. Vision

```sh
python3 bench/bench.py --mode vision --image <synthetic-64x64.png>
```

Server launched with `VISION_ENABLED=1`.

Expected: a HTTP 200 with a description, and no effect on text-only requests.

Observed: a synthetic 64x64 image was accepted and encoded. That is the entire
scope of the evidence.

Status: **passed-with-limits**. One synthetic image is not a vision
validation: no real photograph, no OCR, no chart, no multi-image request, no
image-quality comparison against another engine was run.

---

## 10. Tool calling

```sh
python3 bench/bench.py --mode tools
```

Expected: one `get_weather` call, `valid_json_arguments: true`,
`finish_reason: "tool_calls"`.

Observed: two independent records.

- V0.1 baseline binary, `artifacts/v0.1/bench/tools.json`: three runs, each
  returning `{"city":"Paris"}` as valid JSON with `finish_reason: "tool_calls"`.
- V0.2 binary, `benchmarks/verify_features.py` (record in
  `benchmarks/data/features.json`): `tools.call PASS`, one
  `get_weather` call with `arguments: "{\"city\":\"Paris\"}"`.

Status: **pass** for single-call correctness on both builds. Multi-turn
agentic reliability has no recorded campaign; the agent benchmark in
`benchmarks/data/` measures a growing chat transcript, not a tool loop.

---

## 11. 32K prefill with Engram instrumentation

```sh
DS41_ENGRAM_STATS=1 ./start.sh --yes --wait
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase prefill \
  --prompt-tokens 32768
```

Expected: Engram interval and total lines in the server log, prefill in the
hundreds of tokens/s, no host wait spike.

Observed: a 17.7K-token prompt read 783,264 rows, 107.6 MiB, at 7.32–7.50
us/row read CPU and 0.63 us/row dequantise, with 0.00 ms host wait. The 32K
campaign prefill measured 930.9 tok/s with DSpark and 950.7 tok/s without.

Status: **pass** for I/O cost. Retrieval quality is a different question and is
not covered.

---

## 12. 1M context: allocation

```sh
# default config
grep '^CONTEXT=' config/deepriver.env      # CONTEXT=1048576
./start.sh --yes --wait
curl -sS http://127.0.0.1:8091/props | python3 -m json.tool
```

Expected: `/props` reports `default_generation_settings.n_ctx` 1048576; KV
accounting at 1.14 GiB; the process starts without OOM.

Observed: the server starts with `--context 1048576`, `/props` reports
1048576, and the load completes with the device at 107,494 of 114,688 MiB.
The historical allocation check sent no prompt near 1M tokens. In v0.5 a
1,042,076-token prompt was sent on Native and answered (section 18); the
allocation check is **pass**, and retrieval is validated only as that single
depth-0.5 probe.

---

## 13. Long-context retrieval

```sh
python3 benchmarks/needle.py --sizes 16384,65536 --depths 0.1,0.5,0.9
python3 benchmarks/needle.py --sizes 131072,262144 --depths 0.5
```

One unique access code is placed at a known depth in filler, the answer is
greedy, there is one attempt and no retry.

| context tokens | depths | result |
| ---: | --- | --- |
| 16,295 | 10%, 50%, 90% | 3/3 |
| 65,142 | 10%, 50%, 90% | 3/3 |
| 130,275 | 50% | 1/1 |
| 260,528 | 50% | 1/1 |

Observed: 8 of 8, with the codes reproduced exactly
(`benchmarks/data/needle-64k.json`, `benchmarks/data/needle-256k.json`).
Prefill at 65K measured 1,009 tok/s and at 130K 986 tok/s; decode at 130K
measured 28.5 tok/s. Memory after the 256K probe: 118 GiB used, 4 GiB
available, no swap growth.

Status: **passed-with-limits**. This is single-fact retrieval at four sizes and
three depths. It does not test multi-fact retrieval, ordering or position
sensitivity. v0.5 extends the record on Native to 32K/64K/128K/256K/1M
(section 18), still single-fact; the 1M probe is one depth (0.5) only.

---

## 14. Shutdown cleanliness

```sh
./stop.sh
tail -n 5 logs/deepriver.log
tools/stats.py --from-log logs/deepriver.log
```

Expected: `event=shutdown_requested signal=15`, a final expert-cache summary,
`Engram total` when instrumentation was on, exit of the tracked pid, no orphan
process, `/health` unreachable afterwards.

Observed: every recorded run logs `event=shutdown_requested signal=15` followed
by `expert cache total: …` and, with instrumentation, `ds41: Engram total: …`.
The final cache line of one run was `99.1% route hits, 1.86 MiB read/token,
2.61 ms host wait/token (1.95 routes, 0.54 reads), 89.32 GiB allocated,
139.95 GiB prefetched (4.96 GiB dropped)`. `stop.sh` reported the pid exited
and its post-stop `/health` probe found nothing listening.

Status: **pass**.

---

## 15. What was deliberately not run

| Not run | Why |
| --- | --- |
| 128K/256K/512K/1M retrieval | needs prompts and a recall protocol that do not exist here |
| Distributional test of sampled speculation | needs many seeds and a divergence metric |
| Multi-user concurrency | `--sessions 1`; no batching in this provider |
| Numeric parity against another engine | no reference logits for 1214 exist locally |
| Long-running soak (hours) | not run |
| Thermal or power measurement | not instrumented |
| Real-photograph vision | only a synthetic 64x64 image was used |

---

---

## 16. Capability matrix

`benchmarks/verify_features.py` exercises every surface the README claims
against a running server and writes one record per check. The run used for the
v0.2 release passed 10 of 10:

| Check | Surface | Result |
| --- | --- | --- |
| `health` | `GET /health` | 200 `{"status":"ok"}` |
| `ready` | `GET /ready` | 200 `{"status":"ready", ...}` |
| `models` | `GET /v1/models` | `blackriver-deepriver-flash-1214` listed |
| `chat.completion` | non-streaming chat | text returned with a usage block |
| `chat.stream` | SSE with `stream_options.include_usage` | first delta, final usage |
| `reasoning.native` | `thinking: {"type":"enabled"}` | `reasoning_content` populated |
| `tools.call` | function tool | one `tool_calls` entry, valid JSON arguments |
| `vision` | image input | correct colour named for a synthetic image |
| `messages.anthropic` | `POST /v1/messages` | text block returned |
| `cache.reuse` | repeated 4.5K-token prompt | 4,541 of 4,541 tokens cached |

```sh
python3 benchmarks/verify_features.py --json-out benchmarks/data/features.json
```

Status: **pass** for the matrix as a whole. It proves the surfaces answer; it
does not prove retrieval quality, sampling equivalence, concurrency or
long-run stability, which section 15 lists as not run.

### 16.1 Four profiles, v0.3.0

`benchmarks/verify_features.py` was run against each profile in turn, one fresh
process per profile, disk tier enabled. Every profile passed **10 of 10**,
including the Anthropic endpoint, SSE streaming, native reasoning, tool calls,
vision and cache reuse:

| Profile | Served names | checks |
| --- | --- | --- |
| DeepRiver-V4.1-Flash | profile name + `blackriver-deepriver-flash-1214` | 10/10 |
| DeepRiver-V4.1-Flash-Uncensored | same | 10/10 |
| DeepRiver-V4.1-Flash-High | same | 10/10 |
| DeepRiver-V4.1-Flash-High-Uncensored | same | 10/10 |

A scored task battery was then run on each profile
(`benchmarks/data/20261215-v030-profiles.json`): 14 arithmetic items with exact
answers, 5 coding tasks executed against hidden tests in an isolated
subprocess, 4 countable instruction constraints, a tool call with schema
validation, a structured-output check, a two-turn continuation and a synthetic
image. **All four profiles scored identically**: 13/14 arithmetic, 5/5 coding,
4/4 instruction, and pass on tool, structured, multi-turn and vision. The single
arithmetic failure is the same two-rate fill problem in every profile, so it is a
task-class limitation of the model, not a profile difference.

That result is the point: the Engram table and the adapter change *which values*
the model reads, and on this battery they change nothing observable. A battery
this size saturates, so it cannot rank the tables; ranking them needs perplexity
or reference logits, which this machine does not have. Do not read "both pass"
as "both are equally good" - read it as "this instrument does not separate
them".

Cache isolation was verified with the disk tier on: a checkpoint written by
`flash` is restored by `flash` (11.8 MB, `disk_hit=true`) and missed by `high`,
`flash-uncensored` and `high-uncensored`.

Greedy speculative equivalence was then confirmed on **all four profiles**: six
prompts each, speculative against serial (`DSPARK_ENABLED=0`), identical on 6/6
everywhere. That covers the adapter profile and the MXFP8 profile, so neither
changes the exactness of the verification path.

---

## 17. Reproducing the ladder

```sh
scripts/check-static.sh
./start.sh --dry-run
./start.sh --yes --wait
curl -fsS http://127.0.0.1:8091/ready
python3 benchmarks/campaign.py --tag local --phase all
python3 bench/bench.py --mode tools
python3 bench/bench.py --mode vision --image <file.png>
./stop.sh
tools/stats.py --from-log logs/deepriver.log
```

Expect the warm medians to land inside the ranges in section 4 only if the
expert cache has settled. The first few requests after a long prefill run at
about 55–75% of steady state while the cache settles after a process start; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## 13. v0.4 native-precision validation

Synthetic validation is not full-model validation. The table records which
layer of evidence exists (updated 2026-12-17 campaign III).

| Check | Result |
| --- | --- |
| Converted tensor sample vs Hugging Face bytes (MXFP4 expert, MXFP8 dense, BF16 embedding) | **exact** (`tools/verify_native_sample.py`) |
| MXFP4 single-row vs grouped expert GEMV, widths 1-8, gate/up and down | **bit-exact** (`expert_verify_bench_test`, MXFP4 cases) |
| MXFP8 dense GEMV vs independent CPU decode | **pass** (`deepseek41flash_native_gemv_test`) |
| MXFP4 expert GEMV vs independent CPU decode | **pass** (same test) |
| Full native model load + greedy answers | **pass**: 9 shards / 278.46 GiB, `Paris`, `4`, `DONE` |
| Wide MXFP4 prefill (patch 0024) | **pass**: 2,355 unique tokens at 25,773 ms = 91.4 tok/s with 64 GiB cache; 16-row old path 9.2 tok/s equivalent |
| Native DSpark drafter | **pass**: compact 4.68 GB IQ2_XS (4.31 GiB resident) and old 7.87 GiB drafter both load; greedy outputs byte-identical to serial on two 64-token prompts; compact +23%/+43% decode vs no DSpark at 80 GiB cache |
| Native adapter equivalence | **pass**: 122 pairs compatible with native base; all 122 sites executed (`attn 40, experts 40, shexp 40, engram 2`); `lora_adapter_test` and `lora_runtime_test` PASS |
| Native vision | **pass**: native-uncensored + VISION_ENABLED=1 answers `Blue` for a blue PNG (196 prompt tokens) |
| Native 1M context | **pass**: `--context 1048576` loaded; 10,348-token depth-needle prompt answered `cobalt-orchid-47`; cold prefill 80.37 s (128.7 tok/s) at 64 GiB cache |
| MXFP8 dense matrix-core path (type 43, patch 0025) | **pass**: `native_gemv_test` matches independent CPU decode; native N=4/8 batch logits equal serial bit-for-bit |
| Sub-expert streaming waves / piece readiness (patch 0025) | **pass**: `expert_stream_test` covers `PartsReady`/`DemandDone`/`DemandFailed`, prefetch cancellation/isolation and mixed-class slot reuse; native N=4/8 probe equals serial |
| Sub-expert wave readiness race fix (patch 0027) | **pass**: reproduced stale-scan failure on Flash at 60 GB cache (request 2 failed before fix; diagnostic showed `ready=0x7` after `DemandDone`), fixed build passed the same seed and 24/24 stress requests at ~87% route hits |
| Adaptive DSpark depth (patch 0025) | **pass**: `ds41_v41_logit_margin` kernel test (top1-top2, ties, single finite); `draft_sampling_test` covers learned confidence; greedy outputs unaffected by width policy |
| Legacy Turbo candidate (preserved archive) | **archived**: 384/384 experts, 126.60 GiB experts, native dense shard hardlinked; 320-token PPL 8.70 vs native 7.95; coding eval 9/13; 12.5 tok/s with compact DSpark at 92 GiB cache; manifest/recipe/results in `reports/legacy-turbo-20261217/` |
| Rebuilt zero-1-bit Turbo | **built and measured (experimental)**: 9 shards, 139.91 GiB experts, all 384 experts/layer, zero IQ1, activation imatrix, native dense hardlinked; 320-token PPL 8.556 vs Native 7.763 / Flash 8.307, top-1 83.7% vs Native; code 23.3 / ocean 16.9 / reasoning 18.1 tok/s at 92.1 GiB cache (Flash 30.8/24.1/31.8; Native 10.4/6.1/8.8); 30–40 tok/s target not reached, stays experimental; report 0026 |

The capability file `config/native-capabilities.json` has `decode: true`,
`prefill: true`, `adapter: true` after these checks. Native profiles remain
gated by that file and never fall back to the mixed checkpoint.


---

## 18. v0.5.0 migration to Gufo 0.43.0 (2026-12-18)

The v0.5 engine is upstream Gufo 0.43.0 (`b4ffa66`) plus the four-patch
BlackRiver series (`patches/0001`–`0004`); see
[`reports/0028-v05-gufo-043-migration.md`](../reports/0028-v05-gufo-043-migration.md)
for the full decision record, bugs found and raw measurements.

| Check | Result |
| --- | --- |
| Clean patch apply + `BUILD_TESTS=1 scripts/build.sh` | **pass**: 4 patches, binary `gufo version 0.43.0-deepriver (b4ffa66)` |
| Engine unit tests | **pass**: `expert_stream_test`, expert store, shard/weights layout, native GEMV/MMQ, draft sampling, candidate mask, attention, HC pass, tokenizer, chat template, vision prompt |
| Flash mixed feature suite | **pass**: 10/10 checks (health, ready, models, chat, stream, reasoning, tools, vision, Anthropic, cache reuse) |
| Native + LoRA feature suite | **pass**: 10/10 checks with the AtomicChat adapter active (vision Blue, tool JSON arguments, reasoning and streaming passed) |
| Turbo feature suite | 9/10: only `tools.call` failed (0 tool_calls; malformed output on the experimental zero-1-bit model); other surfaces passed |
| Request-scoped / multi-adapter LoRA | **pass**: registration, scale 0/0.5/1, subsets, combined adapters, streaming, `/lora-adapters` POST/GET, request validation 400s, per-selection cache identity, concurrent selections |
| Native long-context retrieval 32K–256K | **pass**: 32K 3/3 (depth 0.1/0.5/0.9), 64K 3/3, 128K 1/1 (130,273 tokens in 137.9 s), 256K 1/1 (260,529 tokens in 297.2 s = 876.5 tok/s) |
| Native 1M retrieval | **pass**: 1/1 found (`QX-B9493C`) at depth 0.5; 1,042,076 prompt tokens, TTFT 1,653.9 s = 630.1 tok/s, total 1,656.3 s; process RSS 74.2 GB, host available 17.5 GB while running |
| Disk cache restoration (Native 256K) | **pass**: cold 42.6 s; after restart 31,830/31,833 tokens restored (40,274,032 B) in 5.65 s, 3 prefilled tokens, correct answer |
| Multi-turn long-document agent (Native 256K, 32K shared document, 4 turns) | **measured**: turn 1 31,832 prompt tokens, TTFT 56.3 s; turns 2–4 reused 31,857–31,963 live cached tokens, prefilled 23–27 new tokens, decode 0.91–1.49 tok/s, 34.4–36.9 s/turn |
| Profile launcher / Workspace | **pass**: 8 standard profiles + Turbo preserved; `start.sh --profile` translates uncensored adapter to `--lora`, preflight budgets factors, dry-run and managed launch verified; Workspace 6.13.135 runtime unchanged (delegates to start.sh) |
| Final profile benchmarks | **pass** (raw JSON `20261218-v05-{flash,native,turbo}.json`): Flash 32.38 code / 23.37 prose / 36.13 reasoning / 30.93 ocean / 16.4 agent / 378 cold 4K prefill (767.5 warm repeat); Native 10.74 / 5.98 / 7.58 / 5.64 / 4.14 / 258.7; Turbo 25.61 / 14.49 / 17.60 / 15.44 / 10.44 / 534.4 tok/s |
| Publication gate | **pass**: patches/SHA256SUMS, patched-tree, no personal paths, py_compile, bash -n, JSON parse |

Memory planner additions: 256 MiB EngramRowCache, 9.5 GiB worst-case 16K-row
wide prefill scratch, ~0.22 GiB F16 LoRA factors when selected; workspace
profile resolves the Flash expert cache to 63.01 GiB (flash-uncensored, 1M context); native-256k resolves 64.80 GiB; high-uncensored start.sh smoke resolved 67.78 GiB; maximum profile at 1M context for Flash resolves 73.76 GiB.

## 19. Optional `DEEPRIVER_CONSTRUCT` prompt hook (PR #12, 2026-12-18)

Patch `0005-deepseek-construct-hook.patch` (contributed by @DravenRayne) adds an
optional process-wide construct/policy block to the DeepSeek V4.1 chat
formatter. Validation used the v0.5.0 build plus patch 0005 on mixed Flash
(model `DeepRiver-V4.1-Flash`, 60 GiB explicit cache, 32K context, DSpark and
vision enabled):

| Check | Result |
| --- | --- |
| Patch apply, manifests, build, existing tests | **pass**: 5 patches apply, publication gate passes; `chat_template_test` 38 cases and all other extension tests pass with `DEEPRIVER_CONSTRUCT` unset |
| Unchanged default | **pass**: unset renders the stock prompt (e.g. thinking-off user prompt 52 chars, thinking-on 152 chars; `/apply-template` matches the baseline); stock marker question answers no validation codeword |
| Thinking off + construct | **pass**: file text appears in the initial system block (`<｜System｜><construct>\n\n…`); live response returns `CONSTRUCT-ALPHA-9472` |
| Thinking on + construct | **pass**: construct follows the `Reasoning Effort` line (`<｜System｜>Reasoning Effort: 75…\n\n<construct>…`); live response returns `CONSTRUCT-ALPHA-9472` with a reasoning trace |
| Tool calling + construct | **pass**: tools prompt follows construct with blank-line separation; request returns `get_weather` with valid JSON arguments `{"city":"Paris"}` |
| Vision + construct | **pass**: image request returns `Blue`; construct is part of the prompt prefix and vision expansion still works |
| System message + construct | **pass**: construct precedes an existing system message (`system_off`/`system_on` templates render in the expected order) |
| Cache isolation | **pass**: after baseline cached the probe prompt, construct A first request had `cached_tokens=0` (354 prompt tokens) and its repeat reused 354; construct B first had `0` (351 tokens) and its repeat reused 351; A/B prompts did not reuse baseline or each other |
| Unreadable/empty file | **pass**: missing path returns HTTP 400 `invalid_prompt` `DEEPRIVER_CONSTRUCT is set but its file cannot be read: …`; empty file returns HTTP 400 `DEEPRIVER_CONSTRUCT file is empty: …` on both `/apply-template` and chat completions |
| `DEEPRIVER_CONSTRUCT` lifecycle | **pass**: read once per process; restart required to change contents; cache identity follows rendered tokens/prompt selection |

Status: **pass**.

