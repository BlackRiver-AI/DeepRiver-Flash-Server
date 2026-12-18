# Report 0028: v0.5.0 migration to Gufo 0.43.0 (DeepRiver v0.5.0)

Date: 2026-12-18. Release: v0.5.0.

## 1. Decision and scope

BlackRiver DeepRiver Flash Server v0.5.0 migrates the engine base from Gufo
0.42.0 (`adb90a3618869d27ec94d10908324d899527f7b2`) to Gufo 0.43.0
(`b4ffa663343bc76d565d554a91a4985e8fe005e7`, 51 upstream commits) while
preserving the BlackRiver feature set on existing checkpoints without pruning
experts, reducing precision, rebuilding checkpoints or downloading weights.
The v0.5 tree is a four-patch series (`patches/0001`–`0004`) on the clean
upstream tag. v0.4.0/v0.4.1 tags and the historical binary remain rollback
targets.

Upstream v0.43.0 already supplies several features that BlackRiver had carried
as custom patches in v0.4.x:

- request-scoped text LoRA (`--lora`, `--lora-scaled`, request `lora` array,
  `/lora-adapters`, per-selection cache identity) -- upstream #2092;
- 16,384-row partial-mapped wide prefill, burst expert reads, in-pass
  checkpoints -- upstream #2047;
- DeepSeek 1214 template/tokenizer v2 fixes -- #2053, #2072, #2073, #2104;
- decode eviction size-class retention -- #2017;
- faster router/prefill-attention/indexer kernels -- #2126;
- Q2_K_XL/IQ2_XXS decode/prefill improvements -- #2116;
- image scratch admission and page-cache accounting -- #2102;
- plus other TP2, cache, Qwen and Loom changes in the release.

BlackRiver therefore retired its custom LoRA runtime (`patches 0008–0013/0015`
and LoRA parts of `0016`) and its custom MXFP4 expert kernels (superseded by
upstream `Format<39>`/`routed_f16` in #2047), and preserved its remaining
capabilities in the four-patch series:

1. `0001-mxfp8-dense-kernels-and-mmx`: MXFP8 dense GEMV + FP16 matrix-core
   path, MXFP8 indexer, `ds41_v41_logit_margin`, tests/probes/bench
   registration.
2. `0002-native-engram-shard-layout-and-store`: content-based Engram/shard
   discovery, external Engram layout, `DS41_F32_ROUTERS`, MXFP8 indexer
   validation, store readiness API.
3. `0003-streaming-waves-and-wide-prefill`: sub-expert streaming waves, wave
   readiness rescan (v0.4.1 fix), deterministic 8 MiB lookahead, Engram I/O
   stats, activation imatrix dump, MXFP8 dispatch, 16-worker burst-read store.
4. `0004-dspark-session-and-engram-identity`: BF16 grouped DSpark projection
   and Markov BF16 path, adaptive DSpark margin/residency, external Engram
   SHA-256 cache identity, lazy vision upload, always-on wide-prefill policy.

## 2. Issues found and fixed during migration

### 2.1 Native prefill failure (BF16 embedding/head decode)

The first merged native build failed every request in ~2–45 ms with
`DeepSeek prefill failed: ROCm evaluation failed`. The merge had dropped the
`DS41_TENSOR_BF16` case from `dequant_row` in `runtime/v41_decode.cpp`, used
for the native BF16 token embedding/head rows. Restoring the exact BF16
widening fixed native load/inference (the native `Paris` request and all
subsequent 256K/1M work).

### 2.2 Store read workers: upstream 32 vs BlackRiver 16

Upstream #2047 raised `kReadWorkers` to 32 and added burst tasks. Merging that
with BlackRiver's per-expert tagged demand tasks and wave readiness caused a
severe streamed regression on the reference host:

| Measurement (Native, final checks) | 16 workers | 32 workers |
| --- | ---: | ---: |
| 4,094-token prefill, fresh server | **294 tok/s** | 142 tok/s |
| two-prompt speculation trace | **faster (~30% verify)** | slower verify |

The final store keeps **16 read workers** with the per-expert tagged tasks and
upstream burst-read logic (512 KiB tasks for phases <= 128 MiB). After the
revert, a fresh native 4K prefill probe measured 294 tok/s and the final
profile bench measured 258.7 tok/s (vs 228.5 tok/s v0.4.1 at the same 85 GiB
cache); speculative verification returned to v0.4.1 timings.

### 2.3 Wide prefill policy (upstream Worthwhile gate)

Upstream #2047 added a `Worthwhile` gate that skipped wide prefills when the
narrow passes had not yet measured 256 rows or when read-per-row was low (as on
cache-heavy models). On this 128 GB host with an 85 GiB cache (measured on the
pre-worker-revert candidate build), mixed Flash 4K prefill fell to 527 tok/s
with the gate vs 696 tok/s with the wide pass; the gate's read-wait model does
not credit the wider pass's savings on dense weights and attention. BlackRiver
patch 0004 maps the wide pass for every prompt that wants one, using upstream's
partial mapping (memory proportional to the prompt; 0.15–2.48 s to map a 4K
prompt on the final build depending on host pressure, 767.5 tok/s warm repeat)
and letting the expert cache give memory back when tight. The narrow/wide
decision remains deterministic.

### 2.4 Memory accounting and launcher

- `tools/memory_budget.py` and `tools/preflight.py` now reserve:
  - 256 MiB upstream `EngramRowCache`;
  - 9.5 GiB worst-case 16K-row wide-prefill scratch (9358–9574 MiB measured at
    32K–1M context);
  - LoRA adapter factors (F32 `.lora_a/.lora_b` estimated as F16 = ~0.22 GiB
    for the 439 MiB AtomicChat adapter, plus 8 MiB alignment/scratch).
- `config/deepriver.env` documents the new terms.
- `start.sh` translates profile `adapter: uncensored` from the old internal
  `DS41_LORA` env to upstream `--lora` (or `--lora-scaled` when
  `DS41_LORA_SCALE` is not 1), passes `--lora` to preflight, and budgets the
  factors in the planner. The installed Workspace 6.13.135 delegates launches
  to `start.sh --profile`, parses `--list-profiles`/preflight JSON, and needs
  no code change; its RuntimeAdmission estimate includes the new allocations.
- Preflight resolves the workspace cache to `63.01 GiB` for `flash-uncensored` at 1M context (workspace profile), `64.80 GiB` for `native-256k`, and `67.78 GiB` for the `high-uncensored` workspace launch; the `maximum` profile at 1M context for Flash resolves `73.76 GiB` (dry-run and start smoke 2026-12-18).

## 3. Request-scoped LoRA validation

Validated on the Native lossless checkpoint with external MXFP8 Engram and
compact IQ2_XS DSpark (context 32,768, 60 GiB cache), registering two adapter
IDs from the shipped rank-1 AtomicChat GGUF:

- `/lora-adapters` lists IDs 0 and 1; `POST /lora-adapters` accepts scale
  replacement, clears with `[]`, and rejects duplicate IDs (400), unknown IDs
  (400), and missing scale (400).
- Request `lora` selection works: default registration, explicit scale 0
  (stock), 0.5 and 1.0, subset selection (only id 0 / only id 1), combined
  `[id0:1, id1:1]`, and streaming SSE with an explicit selection.
- Cache identity isolation: each distinct selection first gets
  `component_cache.reuse = none` (prefilled), then reuses its own RAM/disk
  checkpoints on repeat; stock and another scale do not reuse each other's
  entries (e.g. stock-omit `0/152` cached -> stock-zero `152/152`, explicit
  0.5 first `0/152` then `152/152`).
- Concurrency: concurrent requests with different selections complete
  correctly and return their expected outputs (per upstream, different
  selections serialize decode rounds rather than share a pass).
- Invalid selections return HTTP 400 with typed errors; no nonfinite logits
  were observed and no stale cache crossed selections.
- Greedy speculative equivalence with request-scoped LoRA on Native
  (`[{id:0,scale:0.5}]`, 4 fixed prompts, 64 tokens): **4/4 byte-identical**
  between DSpark and `--speculative off`
  (`benchmarks/data/20261218-v05-spec-equivalence-native.json`).

Final start.sh smoke (``DEEPRIVER_MEMORY_PROFILE=workspace ./start.sh --profile high-uncensored --yes --wait`: resolved 67.78 GiB cache, passed the adapter path with `--lora`, served both profile and alias names, passed all 10 feature checks (including external Engram + LoRA, vision, tools, streaming, reasoning), and `stop.sh` exited cleanly`) verified the profile path.

## 4. Validation results

- Clean source prepare (4 patches), clean build with `BUILD_TESTS=1`, unit
  tests (`expert_stream_test`, expert store, shard/weights layout, native
  GEMV/MMQ, draft sampling, candidate mask, attention, hc pass, tokenizer,
  chat template, vision prompt) all passed.
- Flash (mixed) feature suite: `10/10 checks passed (health, ready, models, chat.completion, chat.stream, reasoning.native, tools.call, vision, messages.anthropic, cache.reuse)`.
- Native + LoRA feature suite: `10/10 checks passed with the AtomicChat adapter active (same checks; vision answered Blue, tool call returned valid JSON arguments, reasoning and streaming passed)`.
- Turbo feature suite: `9/10 checks passed; tools.call failed with 0 tool_calls (the zero-1-bit model emitted malformed text instead of a DSML tool call; the other nine checks passed)` (tool-call formatting failed on
  the zero-1-bit experimental model; simple answers match v0.4.1, and other
  engine surfaces work).
- Long-context retrieval (Native, `needle.py`, greedy, thinking disabled):
  - 32K: 3/3 at depths 0.1/0.5/0.9; TTFT 39.4–72.3 s (450–827 tok/s;
    cold/warm variation).
  - 64K: 3/3 at depths 0.1/0.5/0.9; TTFT 68.5–86.0 s (757–951 tok/s).
  - 128K: 1/1 at depth 0.5; 130,273 tokens in 137.9 s = 944 tok/s.
  - 256K: 1/1 at depth 0.5; 260,529 tokens in 297.2 s = 877 tok/s.
  - 1M: **1/1** at depth 0.5 (`QX-B9493C`); 1,042,076 tokens, TTFT
    1,653.9 s = **630.1 tok/s**, total 1,656.3 s (5 decoded tokens at 2.1
    tok/s). While it ran: process RSS 74.2 GB, host MemAvailable 17.5 GB, GTT
    used 28.5 GB, process VmSwap 0. Raw record:
    `benchmarks/data/20261218-v05-needle-native-1m.json`.
- Cache restoration: Native 32K-context cache: cold prefill 42.6 s; after full
  server restart the same 31,833-token prompt restored 31,830 tokens from the
  disk cache (40,274,032 bytes) in 5.65 s total, prefilled only 3 tokens, and
  answered `[cache-restore-20261218]` correctly.
- Realistic multi-turn agent workload (Native 256K, 32K-token shared document,
  4 turns, greedy, thinking disabled): turn 1 cold 31,832 prompt tokens,
  25 generated, TTFT 56.3 s; turns 2–4 reused 31,857–31,963 cached tokens
  (live reuse) and prefilled 23–27 new tokens; per-turn decode
  0.91–1.49 tok/s (native after long prefill is expert-read bound, route hits
  67–75%, ~0.5–0.7 s host wait/token), total per-turn 34.4–36.9 s. Evidence:
  `benchmarks/data/20261218-v05-long-agent-native.json`.

## 5. Performance on the final candidate

Same host, power profile `performance`, 32,768 context, greedy, thinking
disabled, 85 GiB explicit expert cache, same flags as the v0.4.1 comparison
runs. v0.4.0 published baseline figures (different cache) are shown for the
project's historical targets; v0.4.1 was re-measured on this machine at the
same 85 GiB cache.

| Workload (median of 3, 128 tok) | Flash 0.4.0 | Flash 0.4.1 | **Flash 0.5** | Native 0.4.0 | Native 0.4.1 | **Native 0.5** | Turbo 0.4.0 | Turbo 0.4.1 | **Turbo 0.5** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code-greedy tok/s | 30.82 | 26.25 | **32.38** | 10.42 | 9.61 | **10.74** | 23.25 | 19.31 | **25.61** |
| prose-greedy tok/s | 20.43 | 20.05 | **23.37** | 6.15 | 5.82 | **5.98** | 14.76 | 15.33 | 14.49 |
| reasoning-greedy tok/s | 31.79 | 32.39 | **36.13** | 8.81 | 9.72 | 7.58 | 18.11 | 19.42 | 17.60 |
| ocean-128 tok/s | 24.06 | 27.27 | **30.93** | 6.07 | 6.33 | 5.64 | 16.94 | 13.65 | **15.44** |
| 4-turn agent tok/s | 13.93 | 15.40 | **16.40** | 3.96 | 3.80 | **4.14** | 9.24 | 10.21 | **10.44** |
| cold 4,096-token prefill tok/s | 809.7 | 781.3 | 378.2* | 206.6 | 228.5 | **258.7** | 484.3 | 596.4 | 534.4 |
| DSpark draft acceptance (code) | 92.5% | 97.9% | 94.9% | 85.1% | 85.1% | 87.5% | 83.8% | 82.6% | 89.4% |

\* Single v0.5 Flash prefill record includes a 2.48 s cold wide-scratch map
(host available 6.47 GiB at that moment; map_ms 2478, release 52 ms). Two
immediate repeats on the same final binary measured **579.9** and **767.5
tok/s** (5.33 s TTFT, map 146–750 ms, release 40 ms). Native and Turbo map costs
were 196 ms and 299 ms. v0.4.1 columns are this campaign's reruns at the same
85 GiB cache; v0.4.0 columns are the published 2026-12-17 campaign at ~91–92
GiB caches. Because the v0.5 planner now reserves wide scratch, Engram row
cache and adapter factors, production preflight resolves 73.76 GiB maximum
(Flash 1M no adapter), 63.01 GiB workspace (flash-uncensored 1M), 64.80 GiB
workspace (native-256k) and 67.78 GiB workspace (high-uncensored 1M).

**Other v0.5 evidence:** Native 32K/64K/128K/256K retrieval 8/8 (details
above); disk restore 5.65 s; 4-turn 32K agent reuse 31,857–31,963 tokens;
`high-uncensored` start.sh workspace smoke 10/10 features with external Engram
+ `--lora` and cache 67.78 GiB; Native+LoRA speculative equivalence 4/4
byte-identical; all engine unit tests, static checks and the publication gate
pass.

## 6. Reproducibility and evidence

- Patches: `patches/0001`–`0004`, `patches/SHA256SUMS`,
  `patches/patched-tree.sha256`.
- Raw JSON: `benchmarks/data/20261218-v05-*.json`.
- Server logs: recorded under `/tmp/opencode/v05-*.log` during the campaign and
  summarised here without personal paths; sanitised excerpts are in
  `benchmarks/data/20261218-v05-*` and `docs/VALIDATION.md`.
- Build: `./scripts/prepare-source.sh && BUILD_TESTS=1 ./scripts/build.sh`;
  `bin/gufo --version` reports `gufo version 0.43.0-deepriver
  (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.

## 7. Known limitations and targets

- Development decode targets (Flash 40+ tok/s, Turbo 30–40 tok/s, Native
  12–15 tok/s) remain targets, not guarantees; see the measured table above
  for what this host actually delivered. Turbo remains experimental.
- 1M retrieval is a single-fact needle protocol at depth 0.5, not general
  long-context quality; other depths/sizes above those tested are not claimed.
- Native decode after a long prefill is dominated by expert-cache misses on
  the 123–269 GiB expert sets (Flash mixed 123 GiB, Turbo 140 GiB, Native
  269 GiB); cache residency determines throughput. On Native, adaptive DSpark
  declined drafts on some cache-heavy runs (prose/reasoning medians varied).
- Sampled speculative decoding distributional equivalence remains unproven
  (greedy equivalence only).
- Vision validation uses a synthetic image; tools/vision/reasoning/streaming
  smoke tests pass on Flash and Native, but Turbo's experimental quantization
  sometimes fails tool-format generation.
- Workspace 6.13.135 remains open during the campaign; its installed runtime
  delegates profile launch to the updated `start.sh`.
