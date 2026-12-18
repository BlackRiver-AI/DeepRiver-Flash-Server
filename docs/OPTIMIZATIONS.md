# Optimizations

Four patches change the pinned Gufo tree in v0.5 (the longer per-patch narrative
below originated in the v0.4 series and is retained as historical detail). This page gives, for each, the
symptom, the root cause, the change, why it is correct, what was measured, and
which alternatives were rejected. It closes with the techniques borrowed from
other Strix Halo work that were considered and where they landed.

**Attribution.** The engine, the HIP kernels, the 40-layer decoder, the MoE and
attention paths, the Engram kernels, the DSpark algorithm and the vision tower
are upstream Gufo 0.43.0 (MIT, commit
`b4ffa663343bc76d565d554a91a4985e8fe005e7`). DeepRiver wrote patches 0001–0004
(MXFP8 dense/indexer/logit-margin kernels in 0001, native Engram/shard layout
and store readiness in 0002, streaming waves/lookahead/stats/imatrix and the
16-worker burst store in 0003, DSpark BF16/adaptive depth, Engram identity,
lazy vision and wide policy in 0004). Upstream v0.43.0 supplies request-scoped
LoRA, the 16K partial-mapped wide prefill, burst reads and the base kernels.
The kernel additions are `ds41_v41_matmul_bf16_batch`/logit margin plus the
MXFP8 dense/indexer paths; no upstream file was rewritten wholesale. No upstream file was rewritten wholesale; `scripts/prepare-source.sh`
applies the series to a clean copy.

**What is not claimed.** Per-patch decode throughput is not attributed where
two patches act on the same path. Patch 0002 and 0004 both gate DSpark; the
measured DSpark figures are reported as the combined effect. Nothing here is a
profile; every number is either a server counter, a log line, or a wall-clock
measurement around an HTTP exchange.

---

## 0001 — Content-based Engram shard discovery

**Symptom.** The 1214 checkpoint did not load. The engine either tried to map
110,595,290,592 B of Engram table as part of the backbone (a resident mapping
of the whole table) or failed outright with a shard error.

**Root cause.** Both upstream and the reference extension assume the Engram
table is the last shard (`shards.back()`). In this build it is shard 3 of 7.
The filename says so; the code never looked.

**Change.** New `runtime/shard_layout.{h,cpp}` with
`deepriver::DiscoverLayout`. It scans every shard header and returns
`{backbone_paths, engram_path}`. The table shard is identified by content:
exactly one shard holding only `per_layer_token_embd.weight`, a 2-D table, a
supported row type (`Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `MXFP4`,
`MXFP8`), and split bookkeeping that agrees across all shards.
`model_open` maps only the backbone; `engram_open` takes the table alone,
verifies the row count against the per-head bucket sizes, and sets
`POSIX_FADV_RANDOM`. `tests/shard_layout_test.cpp` is registered in
`extension.cmake` and `extension.json`.

**Correctness.** Ambiguity is an error, never a guess. Rejected with a message:
no table, two table shards, a table shard carrying other tensors, `split.no` or
`split.count` inconsistent with the resolved paths, `split.tensors.count`
different from the sum over shards, an unsupported row type, a non-2-D table,
and a split whose only shard is the table. The upstream layout (table last)
remains supported and is covered by the same suite, so this is a
generalisation, not a special case. Ten synthetic cases pass.

**Measured effect.** Without the patch the model does not load at all. With it,
`load_completed` elapsed 91,687 ms and 101,981 ms in two recorded runs, and the
log prints `GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone
shard(s)`.

**Rejected alternatives.**

* *Special-case "shard 3" or read `split.no` from the filename.* Rejected: it
  would break the upstream layout and any future repack, and it trusts exactly
  the field the loader should verify.
* *Try the last shard, fall back on failure.* Rejected: a failed open still
  costs a full header scan and leaves an ambiguous state; content-based
  discovery answers once.
* *Load the table as backbone and rely on page cache.* Rejected: it creates a
  103 GiB resident mapping on a unified-memory machine and destroys the
  expert-cache budget.

---

## 0002 — BF16 grouped projection for the DSpark drafter

**Symptom.** DSpark could not produce usable drafts on this checkpoint. The
drafter's attention-output projection fell through the grouped-MMQ path and the
draft rows were wrong.

**Root cause.** The 1214 drafter stores its grouped `o_a` projection as BF16,
while the backbone's equivalent is Q5_K. The grouped MMQ dispatcher in
`kernels/rocm/ds41_gemv.hip.cpp` is quantized-weight only and has no BF16 case
(`ds41_mmq_grouped_vec_typed(30)`).

**Change.** New kernel `ds41_v41_matmul_bf16_batch` plus the
`matmul_bf16_vec8_batch_kernel<8>` template in `ds41_v41.hip.cpp`. One wave
loads a BF16 weight row once and folds it into one FP32 accumulator per token,
for up to eight tokens. `x` is `[token][group][k]` and `out` is
`[token][group][lora]`, rows = `groups * m`. `v41_dspark.cpp` dispatches
`o_a.type == BF16` to it before the Q4_K grouped branch, in chunks of eight
rows.

**Correctness.** The per-token arithmetic is the single-token
`ds41_v41_matmul_bf16` kernel's: same weight decode, same K-tile order, same
warp-shuffle reduction, with the group slice selected per token
(`x + (t * groups + group) * k`). Therefore a token's result does not depend on
which other tokens share the launch. That row-invariance is exactly the
property batched draft verification needs, and greedy byte-equality against
the non-speculative binary confirms it end to end. Argument guards reject
`k % 256 != 0`, `n > 8`, `rows != groups * m` and misaligned pointers.

**Measured effect.** DSpark became usable; the combined DSpark stack lifts warm
code decode from 19.75 to 34.06 tok/s and reasoning from 19.42 to 31.65 tok/s
(median of 6). Greedy output is byte-identical with and without speculation on
code, prose and reasoning prompts. The 0002 / 0004 split is not isolated, so no
per-patch share is claimed.

**Rejected alternatives.**

* *Convert the BF16 weight to F16 at load and reuse the F16 path.* Rejected:
  adds 129,280-row conversion memory and a second copy of the projection, and
  the F16 grouped case did not exist either.
* *One launch per token with the single-token kernel.* Correct but rejected:
  it re-reads the same BF16 weight row once per drafted token, which is the
  cost the grouped kernel exists to avoid.
* *Use the matrix-core BF16 matmul (`ds41_v41_matmul_bf16` batched variant).*
  Rejected for this shape: it splits activations into three bfloat16 terms over
  the 4096-wide grouped layout, while the drafter needs one row per group with
  a small `m`; the vec8 batch kernel is the matching shape and keeps the
  single-token reduction order.

---

## 0003 — Persistent wide-prefill mapping

**Symptom.** The first long prompt after a load stalled for minutes. A 32K
prompt could sit for over two minutes before prefill started, and every later
long prompt paid seconds again. Agent sessions additionally lost the mapping
between turns.

**Root cause.** The wide prefill rows (about 1.37 GiB, 1,468,071,936 B, of
GPU-mapped tail pages plus pinned host rows) were created lazily on the first
long prompt, after the expert cache had already filled the host. On gfx1151
that `hipMemCreate` + `hipHostMalloc` sequence took 124,731.021964 ms once and
several seconds afterwards. V0.1 also unmapped the rows after every prefill.

**Change.** Two parts.

1. `prepare_wide` (`runtime/v41_decode.cpp`) creates and pins the tail pages,
   the Engram wide rows and the embedding rows inside `make_activations`,
   while the host is still empty. `MapWideScratch` then only switches views,
   and `wide_prepared` records that the buffers exist.
2. `WidePrefill` (`runner.cpp`) prewarms at first-session bind
   (`WidePrefill::Prewarm`), keeps the mapping across consecutive turns of the
   same conversation, releases it after `kWidePrefillRetention` (30 minutes)
   or when a later acquire needs the memory, and still refuses a session for
   the rest of its prompt after a failed acquire so a transient pressure
   episode cannot release the cache every turn.

**Correctness.** The mapping is a prepared view over the same buffers; retention
changes lifetime, not contents. `wide_prepared` is reset on release, so a later
acquire either reuses a valid mapping or recreates it exactly as before.
Failure leaves the session on the narrow batch; nothing is silently widened or
half-mapped. `kWidePrefillMarginBytes` (512 MiB) keeps the acquire from
emptying the last of the cache.

**Measured effect.** First map latency: 124,731.021964 ms (V0.1, first
acquire) to 0.055 ms (V0.2, pre-mapped during `make_activations`). The
per-prefill unmap disappeared (V0.1 `unmap_ms` 23–120). For agent sessions this
removes a multi-second stall from the first long turn after the cache settles.

**Rejected alternatives.**

* *Map the rows at process start, before the model is open.* Rejected: the
  decoder does not exist yet, and the size depends on the resolved context and
  batch.
* *Keep a pool of pre-mapped rows shared by all sessions.* Rejected for
  `--sessions 1`: it would reserve the memory permanently for a feature only
  one session uses.
* *Never release the mapping.* Rejected: under pressure the acquire path must
  be able to reclaim the 1,468,071,936 B for the expert cache; a 30-minute idle
  expiry bounds the cost.

---

## 0004 — BF16 Markov drafter weight path

**Symptom.** The Markov rerank produced wrong scales, so DSpark's rerank
selected the wrong drafts and acceptance was poor.

**Root cause.** `markov_w2` is `[256, 129280]` in the 1214 drafter and is
stored BF16. The on-GPU Q4 quantiser for the rerank
(`quantize_markov_q4_kernel`) assumed `_Float16` input, so it reinterpreted
BF16 bit patterns as half precision.

**Change.** `quantize_markov_q4_kernel` is templated on the source type and
converts with `__uint_as_float(h << 16)` for BF16 or a native half load for
F16. `ds41_v41_quantize_markov_q4` takes a `bf16` flag, and
`model_data.cpp` now recognises `DS41_TENSOR_BF16` as a valid `markov_w2`
source when the destination shape matches `[rank, vocab]`. The call site in
`v41_dspark.cpp` passes `t->type == DS41_TENSOR_BF16`.

**Correctness.** The quantiser arithmetic is unchanged for F16; only the
element interpretation is selected at compile time. The shape guard still
requires `k == markov_rank` and `rows == vocab`, so a differently shaped BF16
tensor is not silently accepted. The rerank runs on the same Q4 approximation
as before, now built from correct values. `tests/mmq_typed_test.cpp` passes the
F16 case explicitly (`bf16 = 0`).

**Measured effect.** With 0002, DSpark acceptance is 89–96% on code, 79–87% on
reasoning and 44–61% on prose (greedy). The quantised working set is 18.6 MB
for 129,280 rows (16 B of quants plus 16 B of scales per row), which fits
gfx1151's 32 MiB MALL across sequential slots, so the rerank does not become a
memory-bound pass over the full vocabulary weights.

**Rejected alternatives.**

* *Keep `markov_w2` in BF16 and rerank at full precision.* Rejected: it would
  read 66 MB per rerank instead of 18.6 MB, and the approximation was already
  the design.
* *Convert to F16 on the host at load, then use the old kernel.* Rejected:
  doubles peak host memory for a 66 MB tensor and adds a hidden load cost, for
  no accuracy gain over a compile-time template.
* *Detect the type inside the kernel.* Rejected: a divergent branch in the hot
  path for a property known at load.

---

## 0005 — Engram I/O instrumentation

**Symptom.** Engram row reads are positioned I/O inside the decoder with no
timer around them. Host wait on 48 rows per token was invisible, so any claim
about Engram cost would have been speculation.

**Root cause.** No instrumentation, not a defect.

**Change.** With `DS41_ENGRAM_STATS=1`, `EngramPool` counts jobs, rows and
bytes, times the read call and the dequantise step per row, and times the
caller's wait on the batch ticket. It logs an interval line every 2 s and a
`total` line at close (`Log("interval")`, `Log("total")`, `MaybeLog`). Without
the variable the atomics and clocks are not touched.

**Correctness.** Additive and disabled by default. The read path is
byte-for-byte the same; the clocks bracket only the read and dequantise calls.
Relaxed atomics cannot reorder the I/O. What is reported is wall-clock CPU time
per row, which is what the reader needs to attribute cost.

**Measured effect.** A 17.7K-token prompt: 783,264 rows, 107.6 MiB, read CPU
7.32–7.50 us/row, dequantise 0.63 us/row, host wait 0.00 ms. This establishes
that Engram is not a stall source at that prompt size. It does **not** measure
retrieval quality.

**Rejected alternatives.**

* *Leave it uninstrumented and reason from the table size.* Rejected: it would
  have produced a number nobody measured.
* *Add a Prometheus family instead of stderr lines.* Rejected for this build:
  the store sits behind the model extension's private state, and the engine
  exposes no metrics registration for it.

---

## 0006 — Lazy vision upload

**Symptom.** A text-only run lost 927 MiB of expert-cache budget to a tower it
never used.

**Root cause.** `PrepareVision` hashed and uploaded the BF16 vision sidecar at
load, unconditionally.

**Change.** `PrepareVision` is removed. `PrepareImagePrompt` calls
`EnsureVisionUploaded`, which hashes and uploads under `std::call_once` on the
first image request. The load no longer pays the upload for text-only
sessions.

**Correctness.** The upload happens before prompt expansion, so the image path
never observes a half-uploaded tower. `std::call_once` makes concurrent first
images upload exactly once. A failed upload propagates as an error instead of
leaving a partially initialised encoder, and the existing `vision_` null check
still routes text-only requests around the whole path.

**Measured effect.** 927 MiB (1.41 GiB with encoder scratch in the budget
estimate) stays available to the expert cache until an image arrives. Vision
itself is verified only with one synthetic 64x64 image, so this patch changes
residency, not validated image quality.

**Rejected alternatives.**

* *Disable vision by default and require a restart to use images.* Rejected:
  it is a worse operator experience for the same memory, and the upload is a
  one-off cost on the request that needs it.
* *Upload on a background thread at load.* Rejected: it still consumes the
  memory for text-only sessions and makes load timing non-deterministic.

---

## Techniques considered from StrixFold / TensorFold

These are systems techniques from the wider Strix Halo ecosystem that were
evaluated against this specific checkpoint. "Adopted" means the property exists
in this build; it does not mean code was copied — none was.

| Technique | Applies to this checkpoint? | Where it landed |
| --- | --- | --- |
| BF16/FP16 dense weights with FP32 accumulation | Yes, already upstream | The drafter's BF16 projections use it; not introduced here |
| Direct I/O (`O_DIRECT`) for the Engram table | No | 144-byte rows would defeat direct I/O and its alignment rules; buffered positioned reads plus `FADV_RANDOM` measured 7.32–7.50 us/row |
| Asynchronous I/O for expert and Engram reads | Yes, already upstream | `expert_stream` I/O workers and the `EngramPool` FIFO ring |
| Prompt checkpoints every 256 tokens | Not adopted | This build uses Gufo's component continuation cache; no 256-token cadence was measured, so no claim is made either way |
| Prefill splitting by token count | Not adopted in this form | Patch 0003 keeps narrow and wide rows and prewarms the wide set; it does not split a prompt into chunks |
| L2 prefetch into gfx1151's 32 MiB MALL | Not adopted | MALL is already occupied by the 18.6 MB Q4 Markov working set; no L2 prefetch experiment was measured |
| Adaptive switching between draft sources | Not adopted | DSpark's acceptance head and Markov rerank rank drafts; switching sources was not measured |
| Expert pruning / merging / skipping | Rejected | Would change model quality; all 384 experts are preserved |
| Engram table requantisation | Rejected | The IQ4_NL table is used as published |
| Weight requantisation for speed | Rejected | The build's GSQ-RCO mix is used as published |
| Treating the last shard as the Engram table | Rejected | Fails on this checkpoint; replaced by content-based discovery |
| Single-session serial scheduling | Adopted (upstream) | `--sessions 1`; batching is not implemented for this provider |

---

## Rejected / negative results

Recorded so they are not re-attempted as if untried.

| Idea | Outcome | Why |
| --- | --- | --- |
| Larger `PREFILL_BATCH` than 2,048 | Not pursued | The 2,048 batch already resolves to a 2.45 GiB prefill workspace; larger batches grow scratch and the measured 32K prefill is already 930.9 tok/s with DSpark. No larger-batch measurement exists, so no claim is made. |
| `maximum` profile with a bigger RAM prompt cache | Rejected as default | The engine's auto RAM cache is half of free RAM (up to 32 GiB) and would silently evict experts. It is pinned to 4 GiB. |
| Disabling the disk prompt cache to cut write volume | Rejected as default | Restart-safe sessions are worth about 12 MB of writes per short request; the budget is capped at 32 GiB. |
| Tuning the expert store's `use_half_life` / `max_class` | Not measured | Defaults are the engine's measured values for this model; no sweep was run. |
| Using the 1M context as a validated retrieval claim | Rejected | Allocation is not retrieval. Beyond 32K tokens is unmeasured. |
| Reporting sampled speculative decoding as distributionally equivalent | Rejected | RNG streams differ; equivalence is not proven. |
| Reporting a V0.1 prefill number from the campaign data | Not possible | No V0.1 prefill campaign record exists; the only V0.1 numbers are the baseline log and `artifacts/v0.1/stats-after.txt` (aggregate 361.5 tok/s prefill over mixed requests), which is not the same protocol. |

## Patch 0007 — IQ1_M verification schedule and the expert-verify harness

**Symptom.** Five-row speculative verification measured ~101 ms against ~46 ms
for a single-row step, and was the largest single cost in a cycle.

**Root cause.** The grouped expert GEMV already reads each expert's weights once
for all rows routed to it, so there was little reuse left to add. Verification
cost is set by two things: the number of *distinct* experts the rows select
(about 30 at width 5 — drafted rows barely overlap), and how fast the IQ1_M
dequantiser turns those bytes into products (165 GB/s gate/up and 117 GB/s down,
against 203 GB/s for IQ2_XXS through the same code).

**Change.** For IQ1_M, the 1214 build's routed expert type, gate/up uses the
task-major schedule at 2-6 columns. It is 1.78x faster when rows share experts,
1.40x at partial overlap and 1.06x at the routing the model actually produces,
never slower, and bit-identical. `tests/expert_verify_bench_test.cpp` is the
harness that measured it and keeps checking it: 84 cases, grouped against the
single-slot launch, refusing to time a case that is not exact.

**Effect.** A genuine kernel-level gain and an end-to-end change inside session
variance; it is not claimed as a throughput improvement. The report, including
the variants that lost, is `reports/v03-p7-verification.md`.

### Rejected: sequenced gate/up (libosmos v0.30.0 technique)

libosmos v0.30.0 sequences the gate and up matrices in its expert SwiGLU
kernel to remove register spills. Applying the same sequencing to
`expert_group_task_kernel` in this engine made gate/up 13-18% slower at every
verification width (5 rows / 30 distinct: 1.089 versus 0.945 ms), with all 84
bit-exact cases still passing. The interleaved body is not spilling, and the
two independent decodes provide instruction-level parallelism. Reverted; see
`reports/v03-p7-verification.md` §9.

---

## Patch 0025 — v0.4 campaign IV: streaming waves, MXFP8 matrix cores, adaptive DSpark

**Motivation.** Native and Turbo profiles stream expert weights from NVMe while
the GPU waits; the previous overlap only launched resident gate/up rows and
waited for the whole demand phase. The native backbone also fell back to
16-row MXFP8 dense GEMV chunks for wide prefill, and DSpark width ignored per-row
confidence margin and target cache residency.

**Changes.**

- **MXFP8 dense matrix-core path (`ds41_dense_f16`, type 43).** Native MXFP8
  weights decode exact FP16 lanes (E8M0 scale + E4M3 values) into the shared
  256x128 FP16 WMMA kernel; `native_gemv_test` checks the CPU decode and native
  N=4/8 batch logits equal serial logits bit-for-bit.
- **Sub-expert streaming (`expert_stream` + `v41_decode`).** Each read task
  carries its `(expert, piece)` identity; completion atomics expose
  `PartsReady(layer, expert, mask)`, `DemandDone()` and `DemandFailed()`. Inside
  the demand phase, small route batches (<=128 slots) launch resident rows,
  then gate+up waves as pieces 0/1 finish and down rows as piece 2 finishes.
  Dropped rows are zeroed explicitly. Larger prefill batches keep the resident
  hit overlap and finish miss rows after the read phase.
- **Deterministic stall-time lookahead.** Next-layer router lookahead for small
  batches triggers on a fixed 8 MiB unguessed cold-demand byte threshold,
  independent of measured timing; large prompt batches keep lookahead.
- **Adaptive DSpark depth.** `ds41_v41_logit_margin` computes top1-top2 logit
  margin per draft row; the session combines it with learned confidence and
  target expert-cache residency and scales verification cost by cache coldness.
  Greedy emitted tokens remain unchanged by the width policy.
- **Cache allocation.** `Store::acquire` reuses the smallest free slot of the
  same or larger size class before growing a new chunk, so mixed-type layers
  do not waste cache budget while a larger free slot exists.

**Campaign V follow-up (patch 0026).** The MXFP8 dense GEMV now builds exact
E4M3 values by bit construction (no `ldexpf` per value) and reads each 33-byte
lane from nine aligned 32-bit words with funnel shifts, raising dense GEMV from
~100 to 160–200 GB/s; the deterministic lookahead threshold was retuned to
8 MiB so one cold compressed expert triggers it. Adaptive-DSpark coefficients
were softened so learned drafting stays active on lower-residency profiles.

**Verification.** `native_gemv_test` (MXFP8 dense + logit margin),
`draft_sampling_test`, `expert_stream_test` (sub-expert readiness, prefetch
cancellation/isolation, larger-class slot reuse), and backbone probes on Flash,
High and Native (48-token tool-planning prompt, 8 greedy tokens, 32 GiB cache)
pass. Patch 0027 closes a wave readiness check/complete race in the patch 0025 overlap loop (see [`reports/0027-wave-readiness-race-handoff.md`](../reports/0027-wave-readiness-race-handoff.md)). See [`reports/0025-campaign-iv-handoff.md`](../reports/0025-campaign-iv-handoff.md) and [`reports/0026-zero1bit-turbo-handoff.md`](../reports/0026-zero1bit-turbo-handoff.md) for measured results.
