# Architecture

BlackRiver DeepRiver Flash Server is a product layer around a patched Gufo
engine. The engine is upstream Gufo 0.43.0 at commit
`b4ffa663343bc76d565d554a91a4985e8fe005e7` (MIT), modified by
`patches/0001`–`0004`. DeepRiver wrote none of the HIP kernels, the decoder,
the MoE path, the attention path, the Engram kernels, the vision tower or the
DSpark algorithm; those are upstream. See
[THIRD_PARTY.md](THIRD_PARTY.md) and the attribution section of
[OPTIMIZATIONS.md](OPTIMIZATIONS.md).

The parts DeepRiver does own on the v0.5 base are a four-patch series:
`0001` adds MXFP8 dense GEMV, the MXFP8 matrix-core path, the MXFP8 indexer
and the top1-top2 logit-margin kernel; `0002` adds content-based external
Engram/shard discovery, the F32-router switch and the store readiness API;
`0003` adds sub-expert streaming waves, deterministic 8 MiB lookahead, Engram
I/O stats, activation-imatrix capture, MXFP8 dispatch and the 16-worker
burst-read store; `0004` adds the BF16 drafter projection and Markov path,
adaptive DSpark depth/margin/residency, external Engram SHA-256 cache
identity, lazy vision upload and BlackRiver's wide-prefill policy. Everything
outside `build/src/` (`start.sh`, `stop.sh`, `tools/`, `bench/`, `benchmarks/`)
is also DeepRiver's. Upstream v0.43.0 supplies request-scoped LoRA, the
16K-row partial-mapped wide prefill, tokenizer v2/template releases, burst
reads and the base kernels.

---

## 1. Process layout

```
start.sh / stop.sh                 operator entry points; no model work
        |
        v
bin/gufo  (upstream 0.43.0-deepriver)
 |
 +-- serving/api            HTTP transport, route table, OpenAI/Anthropic
 |                          handlers, streaming SSE encoders
 +-- serving/text           scheduler, request admission, component prompt
 |                          cache, sampling, stop/grammar constraints
 +-- models/deepseek41flash the 1214 provider: runner, decoder, drafter,
 |                          expert store, Engram reader, vision encoder
 +-- runtime/hip             expert_stream store, HIP page/stream primitives
 +-- platform/               files, pages, sockets
```

One process serves one model. There is no request router, no second binary and
no multi-process worker pool; the only pools are threads inside the process (the
Engram reader and the expert-store I/O workers).

---

## 2. End-to-end request path

```mermaid
flowchart TD
    A[client POST /v1/chat/completions] --> B[HttpServer::handle_request]
    B --> C[HandleOpenAiChat]
    C --> D[DecodeChatRequest]
    D -->|invalid| E[400 invalid_request_error]
    D --> F[TextGenerationBackend::start_chat]
    F --> G[TextGenerationScheduler admits a Request]
    G --> H{component cache\nprefix hit?}
    H -->|yes| I[restore snapshot: KV + Engram history + ring]
    H -->|no| J[full prefill]
    I --> K[DeepSeekTextRunner::Prefill]
    J --> K
    K --> L{max_input_tokens > PrefillBatch\nand WantsWidePrefill?}
    L -->|yes| M[WidePrefill::Acquire + MapWideScratch]
    L -->|no| N[narrow batch rows]
    M --> O[ds41_decoder eval_rows per layer]
    N --> O
    O --> P[router -> ExpertStore::Prepare]
    P --> Q[expert_stream reads from NVMe]
    O --> R[EngramPool::Submit for layers 1 and 14]
    R --> S[positioned reads + dequant]
    O --> T{DSpark enabled?}
    T -->|yes| U[ds41_dspark_draft: 3 stages, up to 5 drafts]
    U --> V[target verifies drafts in one pass]
    T -->|no| W[one token per step]
    V --> X[sampler / greedy]
    W --> X
    X --> Y[GenerationEvent stream]
    Y --> Z[SSE data: frames, usage, DONE]
    X --> AA[component cache capture, optional disk write]
```

The path in order:

1. `HttpServer::handle_request` matches the path and dispatches. `/health`,
   `/ready`, `/v1/models` and `/metrics` are handled before the route table;
   everything else goes through it (`register_routes`).
2. `HandleOpenAiChat` decodes the body in Rust through `DecodeChatRequest`
   (`src/protocol/chat_request`), then asks the compatibility validator whether
   each field is allowed on that endpoint.
3. `TextGenerationBackend::start_chat` creates a scheduler `Request`. Admission
   is serial: with `--sessions 1` one request owns the GPU; others wait and are
   counted in `llamacpp:requests_deferred`.
4. `TextGenerationScheduler::Request::Wait` drives the generation loop and
   forwards `TokenPiece` callbacks to the SSE writer. TTFT and inter-token
   latency are recorded into the Prometheus histograms by
   `RecordServerMetrics`.
5. The runner either restores a prompt-cache snapshot or prefills. In both
   cases decoding runs through `DeepSeekTextRunner::Decode` /
   `Session::Evaluate`, which calls `eval_rows` on the decoder.

Streaming and non-streaming share the generation path; only the encoder
differs (`ChatStream::emit_text_delta`, `gufo_chat_stream_tool_delta`,
`gufo_chat_stream_finish`).

---

## 3. Component responsibilities

| File | Responsibility | Named entry points |
| --- | --- | --- |
| `src/serving/api/api_routes.cpp` | route table, health/ready/metrics, `/props`, `/slots`, completion and chat wiring, SSE plumbing | `HttpServer::register_routes`, `HttpServer::handle_request`, `UsageJson`, `WithTiming`, `LlamaProps`, `LlamaSlots` |
| `src/serving/api/openai_chat.cpp` | OpenAI chat handler: request decode, stream encoding, tool deltas | `HandleOpenAiChat`, `GenerationStream::Feed` |
| `src/serving/text/text_generation_scheduler.cpp` | request admission, one GPU batch at a time, cache lookup, cancellation, metrics | `TextGenerationScheduler`, `Request::Wait`, `WriteGenerationTrace` |
| `src/serving/text/text_model_runner.cpp` | bridges the scheduler to the model runner; leases, prefill offsets, snapshot save/restore | `TextModelRunner`, `lease->cached_tokens()` |
| `src/serving/text/component_text_cache.cpp` | RAM/disk component prompt cache: capture, restore, compatibility, eviction | `ComponentTextCache`, `Lease::cached_tokens` |
| `src/models/deepseek41flash/runner.cpp` | 1214 runner: tokenization, vision prompt assembly, prefill policy, wide-prefill ownership, expert-cache claim | `DeepSeekTextRunner::Prefill`, `PrepareImagePrompt`, `WidePrefill::Acquire`, `WidePrefill::End`, `ResourceClaim` |
| `runtime/v41_decode.cpp` | 40-layer decoder graph: attention, MoE, hyper-connections, Engram lookup, KV store, wide rows | `eval_rows`, `make_activations`, `ds41_decoder_map_wide`, `ds41_decoder_release_wide`, `EngramPool::Submit` |
| `runtime/v41_dspark.cpp` | three-stage drafter, 128-row KV ring per stage, injection, draft batches, Markov rerank | `ds41_dspark_draft`, `ds41_dspark_draft_batch`, `ds41_dspark_inject_batch`, `moe`, `attention` |
| `runtime/expert_store.cpp` | routed-expert store wiring for this checkpoint: layout, ranking, headroom | `ds41_expert_store_fit_available`, `ds41_expert_store_prefetch` |
| `runtime/shard_layout.cpp` | **DeepRiver**: content-based Engram shard discovery | `deepriver::DiscoverLayout`, `ScanShard` |
| `runtime/model_data.cpp` | GGUF open, metadata validation, weight binding, Engram table open, DSpark load | `ds41_engine_open`, `engram_open`, `weights_bind`, `config_validate_model` |
| `runtime/v41_session.cpp` | per-session position, snapshots, restoration | session snapshot API |
| `kernels/rocm/*.hip.cpp` | gfx1151 kernels: GEMV, MMQ, attention, MoE, Engram, vision, native MXFP4/MXFP8 and FP16 matrix-core dense/routed paths | `ds41_v41_matmul_bf16`, `ds41_v41_matmul_bf16_batch`, `ds41_v41_dense_f16` (types 13/43 etc.), `ds41_v41_routed_f16` (type 39), `ds41_v41_logit_margin` |
| `runtime/hip/expert_stream/store.{hpp,cpp}` | streamed expert store: demand/prefetch stages, sub-expert readiness, cache classes | `Prepare`, `Prefetch`, `Predict`, `PartsReady`, `DemandDone`, `ResidentFraction` |
| `tools/turbo/brquant.cpp`, `plan_recipe.py` | custom Turbo quantizer, activation imatrix weighting, zero-1-bit recipe planner, disk guard | `measure`, `build`, `assemble`, `--imatrix`, `--zero-one-bit` |
| `vision/encoder.hip` | `deepseek41v` BF16 tower and 3x3 aligner | `vision::Encoder::Upload`, `vision::Expand` |
| `tools/memory_budget.py` | memory planner used by preflight and by the launcher's report | `model_accounting`, `PROFILES`, `kv_bytes_per_token` |

---

## 4. Shard-layout discovery

The checkpoint is a 7-shard split of 232 GiB (249 GB). The 103.00 GiB Engram table is
shard 3, not the last shard. Upstream and the reference extension both assumed
`shards.back()`.

`deepriver::DiscoverLayout` (`runtime/shard_layout.cpp`) reads every shard's
GGUF header and identifies the table by content: exactly one shard holding
only `per_layer_token_embd.weight`, a 2-D table with a supported row type
(`Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `MXFP4`, `MXFP8`), and
consistent `split.no` / `split.count` / `split.tensors.count` bookkeeping.

```mermaid
flowchart LR
    S[7 shard paths] --> H[ScanShard each header]
    H --> V{split.no == index\nsplit.count == 7?}
    V -->|no| X[fail: inconsistent split]
    V -->|yes| T{per_layer_token_embd.weight\nin exactly one shard?}
    T -->|none or two| X2[fail: ambiguous layout]
    T -->|one| U{table shard has 1 tensor,\n2-D, supported type?}
    U -->|no| X3[fail: not a table-only shard]
    U -->|yes| P[LayoutPlan: backbone = other 6 shards,\nengram = shard 3]
    P --> M[model_open backbone only]
    P --> E[engram_open table alone + FADV_RANDOM]
```

`model_open` maps only the six backbone shards plus the metadata shard. The
table is mapped separately by `engram_open`, which also checks the row count
derived from the per-head bucket sizes and sets `POSIX_FADV_RANDOM` so
read-ahead cannot grow page cache at the expert cache's expense.

Ambiguity is an error, never a guess: two table shards, a table shard carrying
other tensors, a mismatched split count, a non-2-D table, an unsupported row
type or a single-shard split all abort with a message. The upstream layout
(table last) still works. `scripts/test-loader.sh` runs ten synthetic cases
against the real source and then the same discovery against the installed
checkpoint.

Log line produced by a successful start:

```
GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)
```

---

## 5. Expert store: seeding and eviction

All 384 experts of all 40 layers are streamed; nothing is pruned, merged or
requantised. The cache is a GPU-accessible buffer owned by
`gufo::expert_stream::Store` (`runtime/hip/expert_stream/store.cpp`).

Sizing: `Fit(grant_bytes)` is called after the sessions, the prompt-cache
backing and the wide rows exist, with a grant computed by the launcher's
planner and re-checked by the engine (`TextRunnerExpertCacheClaim`, headroom
`kExpertHeadroomBytes` = 2 GiB). The historical v0.2 configuration resolved
95,907,853,231 B (89.3 GiB); v0.5 preflight reserves wide-prefill scratch,
Engram row cache and adapter factors before resolving the live cache (see
`reports/0028-v05-gufo-043-migration.md`).

Seeding: `Fit` reads `Policy::ranking` into the room left, while more than
`live_floor_bytes` stay available. The ranking comes from
`default_ranking` in `runtime/expert_store.cpp`, a built-in V4.1 frequency
table (`expert_rank.inc`) covering the 11,161 expert-layer pairs the seed
reports; an external `DS41_EXPERT_HISTOGRAM_V1` file can replace it. Each
seeded expert receives
`seed_uses * min(8, log2(1 + count))` uses, enough to survive the first
eviction rounds. Measured seed: 11,124 of 11,161 experts (99.7%) from
88.96 GiB in 79.51 s, of which 61.64 s mapping and 17.87 s reading.

Eviction is class-LRU (after llama.cpp's ClassLRU), per layer:

* uses decay with a half-life of 2,048 tokens of that layer's clock;
* a `Prepare` counts at most `use_cap` = 4 uses per expert and advances the
  clock by at most `clock_rows` = 16 tokens;
* the victim is the slot with the largest `age / 2^class`, where
  `class = floor(log2(uses))`, capped at `max_class` = 7.

Reads: 1 MiB read tasks cut at alignment, several I/O workers, a demand stage
and two prefetch halves. `Prefetch`/`Predict` stage the router's predicted
next-layer experts without displacing anything; a prefetch that no later
`Prepare` adopts is dropped and counted in
`Stats::prefetch_dropped_bytes`. Once the cache is full, a batch larger than
`recent_rows` = 16 tokens admits only experts that its last 16 tokens route
and that it routes at least `max(4, tokens/32)` times; batches of at least
`sweep_tokens` = 1,024 adopt a prefill-scale prefetch.

`Release(bytes)` gives memory back to the host (used when the RAM prompt cache
or a wide acquire needs room) and `Restore()` lets the cache grow back.
`FloorBytes()` is the free-memory floor the cache respects.

**Sub-expert streaming (patch 0003).** Every read task carries its
`(expert, piece)` identity. Completion atomics mark each piece ready and
decrement a phase counter, exposed through `Store::PartsReady(layer, expert,
mask)`, `DemandDone()` and `DemandFailed()`. The decoder overlap callback polls
inside the demand phase: for route batches up to 128 slots it launches the
resident rows immediately, launches gate+up wave kernels as pieces 0/1 land,
and launches down rows as piece 2 lands, using a pinned ring of route masks
(`kWaveMaxRows = 128`, `kWaveRing = 16`). Dropped route rows are zeroed
explicitly. Larger prefill batches keep the resident-hit overlap and finish
miss rows after the read phase. Small-batch lookahead uses a deterministic
8 MiB cold-demand byte threshold (`kLookaheadMinBytes`, no timing input);
prefetch jobs remain target-window isolated and are cancelled/charged as
dropped when overtaken. `acquire` reuses the smallest free slot of the same
or a larger size class before growing a new chunk, avoiding waste on mixed
type builds.

---

## 5b. Native backbone, MXFP8 matrix cores and profiles (v0.4)

The v0.4 native checkpoint is a 9-shard GGUF (298,996,916,224 B) with MXFP4
routed experts, MXFP8 dense weights, BF16 embedding/head and F32 routers,
converted bit-for-bit from the official safetensors with the vendored
libosmos `ds4_lossless_gguf.py` (`scripts/convert-native.sh`). The external
MXFP8 Engram table is shared with the mixed backbone and never modified.
`DS41_F32_ROUTERS=1` keeps the checkpoint's F32 routers; `DS41_NATIVE_BACKBONE`
selects the native path where required.

Kernel paths in v0.5:

* MXFP4 routed-expert decode GEMV (single, grouped, streamed tables) and
  batched prefill (`Format<39>`) on the FP16 matrix-core `routed_f16` kernel
  come from upstream Gufo 0.43.0 (#2047), replacing the v0.4 custom MXFP4
  kernels; wide passes use up to 16,384 rows with partial mapping.
* Patch 0001 adds MXFP8 dense decode GEMV, the type-43 MXFP8 dense
  matrix-core path in `ds41_dense_f16` (E4M3 values + E8M0 scales decoded into
  exact FP16 WMMA weights), the MXFP8 indexer path and `ds41_v41_logit_margin`.
* Patch 0003 keeps the shared `dense_f16` pair projection and 2,048-row
  narrow batch default; patch 0004 carries the native F32 router path.

`config/model-profiles.json` exposes the mixed profiles (`flash`,
`flash-uncensored`, `high`, `high-uncensored`) and the fixed-context native
profiles (`native-256k`, `native-1m`, and their `-uncensored` variants); the
legacy CLI profiles `native`/`native-uncensored` keep arbitrary context and
the experimental `turbo` profile is shown in Workspace 6.13.135 under an explicit Experimental group and warning.
`start.sh` resolves profile backbone, Engram table, adapter, fixed context and
compact IQ2_XS DSpark declaratively and never modifies the checkpoint.

Turbo quantization is a separate offline pipeline in `tools/turbo/`:
`brquant` decodes native MXFP4 experts through ggml reference decoders and
requantizes with ggml quantizers using an optional activation imatrix;
`plan_recipe.py` combines reconstruction error, activation frequencies,
hidden-state sensitivity and kernel bandwidths into a per-layer
`(gate_up, down)` recipe. The zero-1-bit recipe restricts types to IQ2+ and
`brquant assemble` refuses to start without filesystem headroom. Turbo weights
are not stored in this repository.

---

## 6. Engram worker pool

The Engram table is a 768,022,850-row, 144 B/row IQ4_NL table on NVMe. For
each token the runtime hashes 4-grams into 48 rows (2 layers x 24 columns).
Rows are read with positioned reads from the mapping, dequantised on the CPU,
and uploaded in a batch.

`EngramPool` (`runtime/v41_decode.cpp`) is a persistent worker pool, not a
per-step thread spawn:

* `Submit(engine, rows, n, HostRows)` waits until fewer than `kRing` = 16 jobs
  are outstanding, then publishes a ticket. Jobs run in strict FIFO order, so
  layer 1's rows are always read before layer 14's and the current batch's
  before the lookahead's.
* Up to `kMaxWorkers` = 32 workers; the number woken is
  `ceil(rows / 4)` capped at 32, where `rows` is the job's row count
  (`tokens * 48`). A single-token decode therefore wakes 12 workers for its 48
  rows; a 2,048-token prefill saturates the pool.
* Two pinned buffer sets per layer alternate, so the next batch's rows land
  while the current batch runs (lookahead). `join_engram_ahead` waits for the
  lookahead at the point the decoder needs it.
* `Wait(ticket)` blocks the caller on the batch. With `DS41_ENGRAM_STATS=1`
  the pool counts jobs, rows, bytes, read CPU time, dequantise time and caller
  wait, and logs an interval line every 2 s plus a `total` line at close.

Measured on a 17.7K-token prompt: 783,264 rows, 107.6 MiB, 7.32–7.50 us/row
read CPU, 0.63 us/row dequantise, 0.00 ms host wait.

---

## 7. Wide prefill workspace lifecycle

A prompt longer than `PREFILL_BATCH` (2,048) can run in wider passes up to
16,384 rows (upstream #2047). The wide rows live in a reserved address range;
only the rows the prompt needs are mapped with `hipMemCreate`/`hipMemMap`
(upstream partial mapping): about 2.1 GiB for a 4K prompt, up to ~9.5 GiB
(9,358–9,574 MiB measured at 32K–1M context) for a >=16K prompt. The mapping is
released when the prompt ends, and `WidePrefill` in `runner.cpp` permits one
owner session at a time.

```mermaid
stateDiagram-v2
    [*] --> Narrow
    Narrow --> Mapped: Acquire(remaining), MapWideScratch(remaining)
    Mapped --> Narrow: prompt end -> release + Store::Restore
    Narrow --> Refused: Acquire found no room
    Refused --> Narrow: prompt ends, refusal cleared
```

Rules encoded in the state machine:

* `WidePrefill::Acquire` computes `Session::WideScratchBytes(remaining)`, makes
  room through `Store::Release` when host available is below
  `bytes + FloorBytes + 512 MiB`, and maps the prompt-sized rows.
* BlackRiver always attempts the wide pass for a prompt that wants one:
  upstream's `Worthwhile` gate skipped it on cache-heavy models and cost ~30%
  of 4K Flash prefill (and ~40% on Native) on the reference host.
* `WidePrefill::End` unmaps and calls `Store::Restore()` so the expert cache
  regrows; `Idle` clears refusals. `tools/memory_budget.py` reserves the 9.5 GiB
  worst case so this does not consume RuntimeAdmission headroom.
* The v0.4 persistent prewarm/30-minute retention (`prepare_wide`,
  `WidePrefill::Prewarm`) was superseded by upstream partial mapping;
  mapping a 4K prompt measured 0.14–0.57 s on this host.

## 8. DSpark propose / verify loop

DSpark is a 3-stage draft model (`general.architecture = dflash`, block size 5,
128 experts with 3 used per stage, MXFP4 experts, BF16 dense). It consumes the
hyper-connection mean of the target's residual stream at layers 37, 38 and 39,
keeps a 128-row KV ring per stage, and proposes up to 5 tokens per round. The
target verifies them in one batched forward pass.

```mermaid
sequenceDiagram
    participant T as target decoder
    participant D as DSpark drafter
    participant V as verification batch
    note over T: token t decoded, layers 37-39 residual saved
    T->>D: hc-mean of layers 37-39 (inject)
    D->>D: ds41_dspark_inject -> stage 1..3 with KV ring
    D->>D: acceptance head (conf_proj) + Markov rerank
    D-->>V: up to 5 draft tokens
    V->>V: one forward pass over t+1..t+5
    V-->>T: verified drafts; rejected ones fall back to ordinary decoding
    note over T: accepted drafts enter the KV/Engram history as normal tokens
```

Details that matter:

* The drafter's grouped attention-output projection `o_a` is BF16 in this
  checkpoint. It is dispatched to `ds41_v41_matmul_bf16_batch` (patch 0002),
  which reads each BF16 weight row once for up to eight tokens and keeps one
  FP32 accumulator per token. The K-tile order, weight decode and warp shuffle
  reduction are the single-token `ds41_v41_matmul_bf16` kernel's, so a token's
  result does not depend on which other tokens share the launch. That
  row-invariance is what lets a batched verification pass compute the same
  per-token values as verifying drafts one at a time; greedy byte-equality
  against the non-speculative binary confirms it end to end.
* `markov_w2` is `[256, 129280]` BF16. `ds41_v41_quantize_markov_q4` is
  templated on the source type (patch 0004) and produces the 18.6 MB Q4 rerank
  working set that fits gfx1151's 32 MiB MALL.
* Prompt lookup (copies from the prompt's own n-grams) is a separate
  speculative source, verified through the same path and counted separately in
  `gufo_spec_lookup_tokens_total` / `gufo_spec_lookup_accepted_tokens_total`.
* Greedy output with DSpark is byte-identical to the same binary with
  speculation disabled. Sampled output is not claimed to be distributionally
  equivalent; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

Patch 0004 adds adaptive draft depth: `ds41_v41_logit_margin` computes each
draft row's top1–top2 finite logit gap, the drafter returns it with the learned
acceptance head output, and the session's width policy multiplies confidence by
a margin factor and by target expert-cache residency
(`ds41_expert_store_resident_fraction`), while scaling verification cost by
cache coldness. The width policy still never changes greedy emitted tokens.

Measured greedy acceptance (v0.2/v0.3 mixed profiles): code 89–96%, reasoning
79–87%, prose 44–61%. Native compact-DSpark acceptance and the rebuilt Turbo
candidate results are recorded in [PROJECT_STATUS](../PROJECT_STATUS.md) and benchmark data.

---

## 9. KV, compressed attention and prompt cache

* Native context 1,048,576 tokens (YaRN x16 over 65,536).
* KV is stored only at source layers 2, 8, 14, 20 as FP4-compressed rows
  (288 B) plus index-K rows (68 B), giving about 1,162 B/token: 38 MB at 32K,
  1.14 GiB at 1M. The 128-row sliding-window ring is per decoder, not per
  token.
* Selection: the indexer scores 32 heads of dimension 128, top-k 512, with
  candidate blocks of 8 (top 2,048 blocks) sourced from layer 20.
* The prompt cache (`serving/text/component_text_cache.cpp`) stores decoder
  component snapshots: KV at the source layers, Engram history and the ring.
  It checks model identity, tokenizer and runtime settings before restoring,
  and invalidates instead of restoring incompatible state. Budgets: 4 GiB RAM
  (explicit, so it cannot silently evict experts) and 32 GiB on disk.
* Measured restore: a 4,132-token prompt repeated restores all 4,132 tokens
  from RAM in 0.6 ms with 0 tokens prefilled.

---

## 10. Memory planner

`tools/memory_budget.py` computes, before anything is loaded, the device-fixed
and host-fixed allocations from the real GGUF metadata and live host memory,
then applies two independent ceilings:

```
host_room = MemAvailable - host_fixed - headroom
gtt_room  = gtt_total - foreign_gtt - device_fixed - gtt_reserve
cache     = max(0, min(host_room, gtt_room))     # then the profile cap
```

`start.sh` runs it through `tools/preflight.py`, prints every allocation and
the resolved cache, and passes `--expert-cache-bytes` to the engine. The
engine re-checks the value; a stale preflight cannot overcommit silently.
Formulas, profiles and the measured result are in
[MEMORY-BUDGET.md](MEMORY-BUDGET.md).

---

## 11. Vision

The BF16 `deepseek41v` tower (927 MiB, 298 tensors) runs only when an image is
present. `PrepareImagePrompt` calls `EnsureVisionUploaded`, which hashes and
uploads the tower under `std::call_once` on the first image request (patch
0006). Images are padded to patch/aligner multiples, encoded, merged 3x3,
projected to the 5120-wide language embedding and spliced at the
`<｜deepseek_image｜>` span (token 129264). Text-only sessions never pay for the
tower, and `VISION_ENABLED=0` removes the path entirely.

---

## 12. Lifecycle and ownership

`start.sh` writes `run/deepriver.pid` and `run/deepriver.process.json` (pid,
`/proc` start time, binary, host/port, log path) and logs to
`logs/deepriver-<stamp>.log` with `logs/deepriver.log` as a symlink. `stop.sh`
validates pid, start time and recorded binary before signalling, gives the
engine time to flush prompt-cache writes and release GPU memory, and escalates
to SIGKILL only against the verified process. Neither script touches another
process, and the preflight refuses to start beside another GPU workload unless
`--allow-coexist` is explicit.
