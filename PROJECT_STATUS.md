# Project status

- **Repository:** <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server>
- **Release:** <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server/releases/tag/v0.5.0>
- **Issues:** <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server/issues>

Always-current summary. Measurements are from the reference machine; unmeasured
items say so. Nothing here is a promise.

## Versions and commits

- **Current stable:** v0.5.0 (`v0.5.0`, branch `main`), 2026-12-18: upstream
  Gufo 0.43.0 (`b4ffa663343bc76d565d554a91a4985e8fe005e7`) plus the four-patch
  BlackRiver series `patches/0001`–`0004`. Retires the custom LoRA runtime in
  favour of upstream request-scoped LoRA, adopts upstream 16K partial-mapped
  wide prefill/burst expert reads and pinned V4.1 templates, and preserves the
  native MXFP4/MXFP8 backbone, external MXFP8 Engram, shard discovery,
  streaming waves/readiness fix, deterministic lookahead, adaptive DSpark,
  Engram I/O stats, activation imatrix, memory planner updates and Turbo
  tooling. All 384 experts and existing checkpoints are untouched.
- **Development:** `v0.5-dev` (public branch; v0.5.0 released from it on
  `main`). See `reports/0028-v05-gufo-043-migration.md` for the decision record,
  bugs fixed (native BF16 dequant restore, 16-worker store revert, always-on
  wide policy), LoRA validation, long-context results (up to 1M) and
  benchmarks.
- **Previous releases:** v0.4.1 (`v0.4.1`), v0.4.0 (`v0.4.0`), v0.3.2
  (`v0.3.2`), v0.2.0 (`v0.2.0`) and v0.1.0 (`v0.1.0`), preserved as rollback
  targets.
- **Latest development commit:** run `git log -1`.
- **Engine:** upstream Gufo 0.43.0, commit
  `b4ffa663343bc76d565d554a91a4985e8fe005e7`, plus patches 0001-0004.
  `bin/gufo --version` reports `gufo version 0.43.0-deepriver
  (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
- **Model profiles:** eight standard Workspace-visible profiles (`flash`,
  `flash-uncensored`, `high`, `high-uncensored`, `native-256k`, `native-1m`,
  `native-uncensored-256k`, `native-uncensored-1m`), legacy CLI profiles
  `native`/`native-uncensored`, and the experimental `turbo` profile exposed in
  Workspace 6.13.135 under an explicit Experimental group and warning. The
  installed Workspace reads serverRelease 0.5.0 dynamically from this
  repository's changelog; it delegates launches to `start.sh --profile`, which
  now passes `--lora` for uncensored profiles.
- **Served model names:** the selected profile plus
  `blackriver-deepriver-flash-1214` as an alias.

## Reference machine

AMD Ryzen AI MAX+ PRO 395 (16 cores / 32 threads, one NUMA node), AMD Radeon
8060S integrated GPU at `gfx1151`, 128 GB unified memory (114,688 MiB reported
usable device memory), Samsung SSD 990 EVO Plus 4 TB NVMe, Ubuntu 26.04.1 LTS,
kernel 7.0.0-48-generic, ROCm/HIP 7.15.26333-0000000 with AMD clang 23.0.0git.
Hostname and user paths are deliberately omitted.

## Best verified benchmark results

Warm decode: median of six runs, 128 generated tokens, greedy, temperature 0,
thinking disabled, expert cache settled. Min-max is for the 0.2.0 DSpark run.

| Workload | 0.1.0 baseline | 0.2.0 no DSpark | 0.2.0 DSpark | 0.2.0 DSpark min-max |
| --- | --- | --- | --- | --- |
| code | 19.07 tok/s | 19.75 tok/s | **34.06 tok/s** | 28.115-34.146 |
| prose | 18.96 tok/s | 19.69 tok/s | **21.62 tok/s** | 21.077-21.765 |
| reasoning | 18.58 tok/s | 19.42 tok/s | **31.65 tok/s** | 30.916-31.823 |

Fresh prefill, unique prompt, no cache:

| Prompt tokens | 0.1.0 baseline | 0.2.0 no DSpark | 0.2.0 DSpark |
| --- | --- | --- | --- |
| 8,167 / 8,166 / 8,171 | 809.0 tok/s | 885.1 tok/s | 863.7 tok/s |
| 16,312 (all three) | 865.7 tok/s | 943.9 tok/s | 917.4 tok/s |
| 32,593 / 32,593 / 32,596 | 923.4 tok/s | 950.7 tok/s | 930.9 tok/s |

Cold first request with DSpark (cache not settled): code 22.45 tok/s, prose
15.26 tok/s, reasoning 23.52 tok/s. Cold and warm figures are not comparable.

Prompt cache, 4,132-token prompt repeated: cold 4,132 prompt tokens prefilled;
warm 4,132 of 4,132 restored from RAM cache, 0 prefilled, 0.6 ms restore.
DSpark draft acceptance: code 89-96%, reasoning 79-87%, prose 44-61%.

Load: 91,687 ms and 101,981 ms in two runs. Expert seed: 11,124 of 11,161
experts (99.7%) from 88.96 GiB in 79.51 s (61.64 s map, 17.87 s read). After
load: RSS 96,678 MiB, host MemAvailable 4,872 MiB, GPU used 107,494 MiB of
114,688 MiB.

The complete protocol is in `docs/BENCHMARKING.md`; the raw JSON records are in
`benchmarks/data/` and the sanitized log excerpts in `benchmarks/evidence/`.

## Architecture in five lines

1. Upstream Gufo 0.43.0 at a pinned commit, patched by the 0001–0004 series;
   the inference engine is not reimplemented here, while the custom brquant
   quantizer and streaming/adaptive-DSpark policy edits live in `patches/` and
   `tools/turbo/`.
2. DeepSeek V4.1 Flash 1214: 40 layers, 384 routed experts per layer, all 384
   preserved, 6 routed plus 1 shared per token.
3. The 103.00 GiB IQ4_NL Engram table lives on the SSD and is read by 4-gram
   rows; it is never resident.
4. Routed experts stream from NVMe through a bounded GPU-accessible cache
   (preflight resolves live host/GTT room after reserving dense weights, full
   KV, wide-prefill scratch, DSpark, vision, Engram row cache and LoRA factors)
   with demand-first reads, sub-expert gate/up waves, deterministic 8 MiB
   lookahead and 16-worker burst reads.
5. One HTTP process serves OpenAI and Anthropic APIs on loopback with one
   session, 1,048,576-token native context, optional DSpark and optional BF16
   vision.

## V0.5 Gufo 0.43.0 migration campaign (2026-12-18)

- **Engine:** upstream Gufo 0.43.0 (`b4ffa66`) + four BlackRiver patches;
  clean apply/build/tests/publication gate pass; binary
  `gufo version 0.43.0-deepriver (b4ffa66...)`.
- **Migration fixes:** restored native BF16 embedding/head dequant; kept
  16 read workers after upstream 32 regressed streamed Native prefill ~2x and
  speculative verification ~30%; kept wide prefill always-on for prompts that
  want it (Flash 4K 527 -> 696 tok/s vs upstream gate); planner reserves
  256 MiB EngramRowCache, 9.5 GiB 16K wide scratch and F16 LoRA factors;
  `start.sh` translates uncensored profiles to `--lora`.
- **Request-scoped LoRA:** validated on Native (two IDs, scales 0/0.5/1,
  subsets/combined, streaming, cache isolation, concurrency, 400 validation).
- **Features:** Flash 10/10, Native+LoRA 10/10; Turbo 9/10 (tool-format
  failure on the experimental zero-1-bit quantization).
- **Long context (Native):** needle retrieval 32K 3/3, 64K 3/3, 128K 1/1
  (130,273 tokens, 137.9 s = 944 tok/s), 256K 1/1 (260,529 tokens, 297.2 s =
  876.5 tok/s), 1M `**1/1** (1,042,076 tokens, TTFT 1,653.9 s = 630.1 tok/s, 1,656.3 s total, answer found)`. Disk restore 31,830/31,833 tokens in
  5.65 s after restart. 4-turn 32K agent: live cache reuse 31,857–31,963
  tokens, decode 0.91–1.49 tok/s after long prefill on Native.
- **Performance (v0.5 vs v0.4.1 re-measured, same host/flags/85 GiB cache):**
  `Flash code 32.38 / prose 23.37 / reasoning 36.13 / ocean 30.93 / agent 16.4 / prefill 378 cold (767.5 warm); Native 10.74 / 5.98 / 7.58 / 5.64 / 4.14 / 258.7; Turbo 25.61 / 14.49 / 17.60 / 15.44 / 10.44 / 534.4 tok/s. v0.4.0 published code baselines: Flash 30.82 / Native 10.42 / Turbo 23.25. Production preflight caches: 73.76 GiB maximum (Flash 1M), 63.01 GiB workspace (flash-uncensored 1M), 64.80 GiB workspace (native-256k), 67.78 GiB workspace (high-uncensored 1M).`.
- **Profiles/Workspace:** all 8 standard + experimental Turbo profiles remain
  available; start.sh/preflight integration verified; Workspace 6.13.135
  contract preserved without closing the open app or cloudflared tunnel.

## V0.4 native-precision campaign

Completed and measured on 2026-12-17:

- **Lossless native backbone**: 9-shard GGUF, 298,996,916,224 B, 1,042 tensors
  (MXFP4 routed experts 268.95 GiB, MXFP8 dense, BF16 embedding/head, F32
  routers), converted bit-for-bit from the publisher's safetensors with the
  vendored libosmos converter; external MXFP8 Engram (202,758,032,592 B)
  reused unchanged. A sample of converted tensors is byte-identical to the
  original safetensors.
- **Native kernels**: MXFP4 routed decode GEMV (single/grouped/streamed
  tables), branchless E2M1, wide MXFP4 prefill (`Format<39>`, patch 0024),
  MXFP8 dense decode GEMV and MXFP8 dense matrix-core path (type 43, patch
  0025), MXFP8 indexer. Native N=4/8 batch logits equal serial bit-for-bit.
- **Native full-model validation**: loads and answers correctly with external
  MXFP8 Engram; maximum cache 97.49 GiB: 83.5% route hits, 722.83 MiB
  read/token, 3.89 tok/s decode (longer warm decode 4.19 tok/s at 87.7% hits,
  557 MiB/token); cold 32 GiB cache: 32.4% hits, 1.5 tok/s. Native decode is
  storage-bound. Wide prefill: **91.4 tok/s** on 2,355 tokens with 64 GiB
  cache; **128.7 tok/s** on a 10,348-token 1M-context needle.
- **Compact IQ2_XS DSpark** (4,680,438,752 B, 4.31 GiB resident): validated
  with hash-identical greedy output and +23-43% vs native decode without
  DSpark. Native DSpark drafter (8.5 GB) measured slower on native MXFP4
  verification at the tested cache sizes.
- **Native adapters/profiles**: 122 LoRA sites load and execute (greedy equals
  serial on six prompts); native profiles `native`, `native-uncensored` (CLI)
  and fixed-context Workspace/CLI profiles `native-256k`, `native-1m` plus
  Uncensored variants are available; exact 262,144/1,048,576 context enforced;
  LoRA only on Uncensored. Vision, tools and Anthropic endpoint verified on a
  live profile.
- **Campaign IV (patch 0025, commit f3583f9 on v0.4-dev)**:
  - sub-expert streaming readiness (`PartsReady`/`DemandDone`/`DemandFailed`)
    and gate/up→down wave launches for small batches;
  - deterministic stall-time lookahead with 8 MiB cold-demand threshold;
  - adaptive DSpark depth (learned confidence + top1-top2 logit margin +
    expert-cache residency + verification-cost scaling), greedy output
    unchanged;
  - cache slot reuse across mixed size classes before growing a chunk;
  - MXFP8 dense matrix-core type 43 (CPU-reference unit test);
  - tests: MXFP8 dense, logit margin, sub-expert readiness, prefetch
    cancellation/isolation, cache reuse;
  - probe validation on Flash/High/Native backbones (48-token agent prompt,
    8 greedy tokens, 32 GiB cache): median step 193.3 / 182.9 / 530.2 ms.
  - patch 0027 closes a check/complete race in the wave readiness loop: it
    rescans piece readiness after `DemandDone()` before treating a phase as
    stuck, eliminating intermittent `failed to stage experts or run overlapped
    work` / `DSpark verification failed` errors under cache misses (reproduced
    on Flash at 60 GB cache; fixed build passed 24/24 stress requests).
- **Turbo revisit**: activation imatrix capture (`DS41_IMATRIX_DUMP`),
  `brquant --imatrix`, `plan_recipe.py --zero-one-bit`; zero-1-bit 139.91 GiB
  plan uses only IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/MXFP4, predicted weighted RMSE
  0.2251 vs 0.3522 uniform IQ2_XXS; `brquant build/assemble` disk guard rejects
  plans without headroom. Legacy experimental Turbo manifest/recipe/eval
  preserved in `reports/legacy-turbo-20261217/` after authorized deletion of
  its checkpoint; its dense shard hardlink was verified unaffected (same
  inode/sha256; link count 2→1). Rebuilt zero-1-bit checkpoint build and
  measured results are updated below when complete.

## V0.4 campaign V: zero-1-bit Turbo rebuild (measured, experimental)

- Authorized deletion of the legacy Turbo checkpoint freed ~126.6 GiB after
  preserving its manifest, recipe, evaluation results and hardlink proof in
  `reports/legacy-turbo-20261217/`. The native dense shard stayed on the same
  inode/device with identical sha256; link count went 2→1. No other checkpoint
  or BlackRiver Workspace was touched.
- Rebuilt `DeepSeek-V4.1-Flash-1214-Turbo` from the native checkpoint using
  `plan-zero1bit-140.json` (139.91 GiB experts; IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/
  MXFP4 only; zero IQ1) and the 288-token activation imatrix: 80 tensors
  brquant, 37 mixed-copy, 3 native-copy; 9 shards, 120 expert tensors, all 384
  experts/layer, dense shard hardlinked to native, external MXFP8 Engram
  shared. Raw build: 150.23 GB expert shards; manifest records the imatrix
  hash, source counts and zero-1-bit flag.
- Campaign V code (patches 0026): exact bit-built E4M3 decode and nine-word
  coalesced loads in the MXFP8 dense GEMV (unit test passes; dense GEMV
  1.4–1.8× faster), deterministic 8 MiB lookahead threshold covering one
  cold compressed expert, and gentler adaptive-DSpark coefficients that keep
  learned drafting active on lower-residency Native/Turbo profiles.
- Measured quality on 320 held-out tokens (Native reference): Native PPL
  7.763; Flash 8.307 (dNLL +0.0678 ± 0.0388, top-1 80.3%); Turbo 8.556
  (dNLL +0.0973 ± 0.0828, KL mean 0.210, p99 2.06, top-1 83.7%). Legacy Turbo
  was PPL 8.703 / KL 0.256 / top-1 79.3% on the earlier reference.
- Measured sustained decode (performance power profile, 32,768 context,
  production maximum caches ~92 GiB, greedy, 128 tokens, median of 3):
  Flash 30.82 code / 31.79 reasoning / 24.06 ocean / 20.43 prose / 13.93 agent
  tok/s; Native 10.42 / 8.81 / 6.07 / 6.15 / 3.96 tok/s; Turbo 23.25 / 18.11 /
  16.94 / 14.76 / 9.24 tok/s. Prefill 4K: Flash 809.7, Native 206.6, Turbo
  484.3 tok/s. Coding tasks 9/13 on all three. Raw records:
  `benchmarks/data/20261217-campaign-v-*.json`.
- Turbo remains **experimental** and is shown in Workspace 6.13.135 under an
  explicit Experimental group and warning: it improved from the legacy
  12.5 tok/s to 23.3 tok/s (code) but did not reach the 30–40 tok/s development
  target; expert-cache misses on 139.91 GiB experts with a ~92 GiB cache
  (65.7% resident) and resulting host wait are the binding limit.

## V0.3 investigation (in progress, no accepted throughput patch yet)

The first V0.3 measurement campaign re-scoped the roadmap; the evidence is in
`reports/v03-investigation.md` and the JSON records named there.

- Warm decode at v0.2.0 defaults, re-measured: code 35.95, prose 21.16,
  reasoning 30.32 tok/s (median of six, two warm-ups). The v0.2.0 published
  figures (34.06 / 21.62 / 31.65) are inside session-to-session variance, so no
  improvement is claimed.
- The "17 ms host wait per token" is latency, not an idle GPU: `rocm-smi`
  sampled 97.5% median GPU use during a decode burst.
- No post-prefill decode cliff: ten decodes immediately after a fresh 32K
  prefill measured 35.7–38.4 tok/s. The cold-start effect is real and is the
  first requests after a process start (55–75% of steady state).
- Expert I/O is hidden at 89.1 GiB (99.5% hits, 4.2 MiB/token) and dominant at
  40 GiB (87–91% hits, 270 MiB/token, 11.5 tok/s).
- DSpark round: 24–26 ms drafter pass + 101 ms verification of five rows.
  Multi-row verification costs 2.2× a one-row pass; this is the largest
  measured inefficiency (new roadmap item P7).
- Rejected in this campaign: recalibrated draft-cost priors (34.78 vs 38.80
  tok/s) and `PREFILL_BATCH=4096` (805 vs 954 tok/s at 8K).
- Long context: prefill 1,009 tok/s at 65K and 986 at 130K; decode 28.5 tok/s
  at 130K; single-fact retrieval 8/8 at 16K–260K.

## P7 multi-row verification (in progress)

- Bit-exact harness `deepseek41flash_expert_verify_bench_test`: 84 cases,
  widths 1-8, IQ1_M and IQ2_XXS, three routing patterns, zero mismatches.
- Accepted: IQ1_M gate/up now uses the task-major schedule at 2-6 columns
  (1.78x at shared routing, 1.06x at the real routing, never slower).
- Refuted: five drafted rows route to ~30 distinct experts, so cross-row
  weight reuse has almost nothing to exploit.
- End to end the change is inside session variance; no speedup is claimed.
  Clean campaign after the change: code 34.21, prose 21.51, reasoning 33.07
  tok/s against 35.95 / 21.16 / 30.32 before it
  (`benchmarks/data/20261215-073620-v0.3-final.json`).
- Phase II corrects the Phase I limit: measured per **weight**, gate/up is at
  parity with IQ2_XXS (800.5 vs 804.9 G weights/s) and the GB/s gap was a
  units artifact. Only the down projection is behind (526.6 vs 622.7, 15%).
- The IQ1_M task kernel uses 70 VGPRs with **zero spills**, so register
  pressure is not the problem.
- Codebook staging confirmed: reading the 8 KiB table from global memory is
  11-23% slower at both shapes and widths, so the LDS copy is not the down
  projection's problem (Phase III §15).
- Occupancy: the task kernel is healthy at 7 waves/SIMD (72 VGPRs), but the
  **lane kernel uses 192 VGPRs and runs at 2 waves/SIMD** while accounting for
  16.5% of decode kernel time. That is the next kernel target (§16).
- Full-cycle kernel profile (§17): expert GEMMs 40.6%, dense 23.2%, BF16 dense
  14.2%, hyper-connections 5.6%, routing 3.9%, planning 0.2%.
- Production census (§19, `DS41_GEMM_STATS=1`): 13,258 grouped expert GEMMs
  over four decodes, **100.0% distinct-expert share** (no cross-row reuse at
  all), widths 2-6 all present (4 most common), and experts routed through
  **three** types: IQ1_M 55%, IQ2_XXS 31%, IQ2_XS 15%.
- Harness extended to IQ2_XS: 126 cases, 0 mismatches. Down is behind gate/up
  for every type — 31.6% (IQ1_M), 19.7% (IQ2_XXS), 24.3% (IQ2_XS) — so the
  shape dominates but a quantization interaction is not excluded (§20).
- Report: `reports/v03-p7-verification.md`.

## Native LoRA (branch `feature/deepseek-native-lora`)

- Inspected the AtomicChat adapter: a **rank-1 abliteration adapter**, alpha
  1.0, 122 sites — 40 attention output, 40 routed down (per expert), 40 shared
  down, 2 Engram.
- Patch 0008 adds `ds41_lora_probe()`: GGUF adapter parsing, target resolution
  against the bound base tensors, rank/shape/expert-count validation, role
  classification and `alpha / rank` scaling. Off by default, no execution.
- `lora_adapter_test` validates the real adapter (compatible, rank 1, 122
  pairs, 384 experts per site, no mismatches) and that the base checkpoint is
  rejected as an adapter. Skips without model files so CI stays green.
- Patches 0009-0012 add the low-rank kernels (bit-exact against a scalar
  reference), runtime ownership, the four integrated call sites, memory
  accounting in `start.sh` and an adapter-aware cache identity. The real
  adapter (244 tensors, 122 sites, 459,703,296 B) loads and executes.
- Patch 0015 fixes the one real defect found: a wide batch keeps its routed
  SwiGLU rows in FP16 and the adapter read the float buffer nothing wrote, so
  every prefill wider than 16 tokens used uninitialised memory. With that
  fixed, speculative and serial greedy output are byte-identical on six
  prompts across three processes.
- **Not implemented:** dynamic profile switching, a benchmark-corpus and
  scored-quality campaign. See `reports/v03-lora-status.md`.

## Native MXFP8 Engram (branch `feature/native-mxfp8-engram`)

- The published MXFP8 table (202,758,032,592 B) is byte-verified against the
  publisher's LFS SHA-256 and is the same tensor at the same geometry as the
  table inside the checkpoint, re-encoded from IQ4_NL to type 43.
- Measured: it is **not** a re-encode of the IQ4_NL data. 14.6% of its values
  fall where IQ4_NL has no code at all and 3.3% disagree in sign, so it carries
  finer information, consistent with derivation from the publisher's BF16 table.
- `DS41_ENGRAM_PATH` selects it at startup; the checkpoint's own table stays the
  default and its files are untouched. The selection becomes part of the
  prompt-cache identity (`engram=` in the identity line).
- Cost: cold prefill 443 ms against 220 ms for IQ4_NL on the same 2173-token
  prompt (2.0x); decode within noise. See `reports/v03-mxfp8-engram.md`.

## Confirmed working

- Loads the pinned 7-shard checkpoint with the Engram table in shard 3 of 7;
  content-based discovery also supports the upstream table-last layout.
- Warm and cold decode on code, prose and reasoning workloads.
- Fresh prefill up to 32,596 tokens.
- RAM prompt-cache restore (4,132 of 4,132 tokens, 0.6 ms).
- Four-turn growing chat: 324 generated tokens in 19.84 s, 16.33 tok/s end to
  end; per-turn cached/total 32/35, 105/124, 211/230, 313/332.
- DSpark with byte-identical greedy output versus the same binary with
  speculation disabled.
- Lazy vision upload and one synthetic 64x64 image request.
- The 10-surface capability matrix passes: health, ready, models, chat,
  streaming, native reasoning, tool calls, vision, Anthropic `/v1/messages`
  and prompt-cache reuse (`benchmarks/data/features.json`).
- Engram row-read statistics with `DS41_ENGRAM_STATS=1`.
- `1,048,576`-token context is allocated and accepted; retrieval beyond 32K is
  **not** validated.

## Known issues

- Decode depends on expert-cache residency. After a 32K prefill, the next
  several requests run at 55-75% of steady state until the process-start cache settling finishes. Measurement in `reports/v03-investigation.md` shows a long prefill on a settled server does *not* cause this.
- Single-fact retrieval is validated to 260K (8/8); multi-fact retrieval,
  position sensitivity and the full 1,048,576-token window are not validated.
- Sampled decoding under speculation is not proven distributionally
  equivalent; the RNG streams differ.
- Vision was verified with a synthetic 64x64 image only.
- Single session only; no batching.
- The disk prompt cache writes about 12 MB per short request.
- Isolated impact of the Markov drafter Q4 quantization and of lazy vision on
  load time is not measured yet.

## Current optimisation priorities

Re-scoped by the V0.3 investigation (`reports/v03-investigation.md`); the
earlier ordering assumed the decode path was I/O-stalled and that is not what
the measurements show.

- **P7, next:** multi-row expert verification. Five rows cost 101 ms against
  46 ms for one; the marginal row runs at 3-4 GB/s. This is the largest
  measured inefficiency and it multiplies with speculation (issue #9).
- **P2 (re-scoped):** prefetch coverage, not the route copy. 63-72% of misses
  are prefetched today; the 89 GiB cache hides the rest with little margin
  (40 GiB collapses to 11.5 tok/s).
- **P5:** process-start cost. Load is 92-102 s and the first requests run at
  55-75% of steady state; a workload-informed seed attacks the second half.
- **P4:** 256-token prompt checkpoints for divergent agent turns.
- **P3 (deprioritised):** Engram AIO / `O_DIRECT`. 7.3-7.5 us/row with 0.00 ms
  exposed wait; no evidence of a stall to remove.
- **P6 (mostly done upstream):** the draft policy already adapts width,
  probes and uses a learned confidence head. The remaining cost is
  verification, not the gate.

No v0.3.0 release is planned on these measurements alone: they correct the
record and re-scope the work, but no throughput patch has been accepted yet.

`ROADMAP.md` has the problem, approach, expected benefit, risk and acceptance
evidence for each item. Nothing is promised.

## Latest technical reports

The engineering record is indexed in `reports/README.md`; reports 0001-0006 are
published at this commit (`0001-engram-shard-discovery.md`,
`0002-dspark-bf16-grouped.md`, `0003-wide-prefill-workspace.md`,
`0004-markov-drafter-q4.md`, `0005-engram-instrumentation.md`,
`0006-lazy-vision.md`). The published evidence bundle is
`benchmarks/evidence/correctness/` (greedy and sampled records on both builds),
`benchmarks/evidence/v0.1/` and `benchmarks/evidence/v0.2/` (sanitized
server-log excerpts), and `benchmarks/data/features.json` (capability matrix);
`docs/METRICS.md` documents the counters.

## Latest benchmark files

- `benchmarks/data/20261215-032222-v0.2-dspark-on-prefill.json`
- `benchmarks/data/20261215-032115-v0.2-dspark-on-agent.json`
- `benchmarks/data/20261215-032046-v0.2-dspark-on-warm.json`
- `benchmarks/data/index.csv` (every record, append-only)
- `benchmarks/evidence/` (sanitized log excerpts cited by the reports)

## Next recommended engineering tasks

1. Implement P2 behind a configuration switch and run the warm-decode campaign
   with byte-identical greedy checks.
2. Publish the v0.2.0 summary report under `reports/` with the P2 baseline
   before changing the expert path again.
3. Measure the isolated effect of the Markov drafter Q4 quantization and lazy
   vision, both currently "not measured yet".
4. Validate retrieval beyond 32K tokens before making any long-context claim.

## Repository infrastructure

`.github/workflows/checks.yml` checks out the pinned engine submodule, verifies
`vendor/UPSTREAM` against the checked-out commit and runs
`scripts/check-publication.sh --history`: no personal paths, no credentials, no
compiled artefacts, the patch series reproduces byte-for-byte against
`patches/patched-tree.sha256`, Python and shell parse, JSON parses, and the
commit history is scanned. `.github/workflows/docs.yml` resolves every relative
Markdown link in this repository's own documentation. Both run on pull requests,
on pushes to `main` and on demand; both pass at the current `main`.
