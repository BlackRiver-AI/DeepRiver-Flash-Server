# Changelog

All notable changes to BlackRiver DeepRiver Flash Server are recorded here.

The format follows Keep a Changelog 1.1.0. Versions follow Semantic
Versioning 2.0.0. Every measurement below was taken on the reference machine
described in `PROJECT_STATUS.md`; a figure that does not exist is written as
"not measured yet" rather than estimated.

Scope note: the inference engine is upstream Gufo (MIT), pinned at commit
`b4ffa663343bc76d565d554a91a4985e8fe005e7` (version 0.43.0). BlackRiver
contributes the four-patch series in `patches/` and the launcher, preflight,
benchmark and validation tooling. The checkpoint is AtomicChat's quantization
of DeepSeek's model.

## [Unreleased]

### Added
- **Optional `DEEPRIVER_CONSTRUCT` prompt hook (PR #12, contributed by
  @DravenRayne).** `patches/0005-deepseek-construct-hook.patch` reads a text
  file named by the `DEEPRIVER_CONSTRUCT` environment variable once per process
  and prepends its contents to the initial system block: after the Reasoning
  Effort line when thinking is enabled, or as the initial system block when
  thinking is off. Unset keeps the stock render unchanged; a set but
  unreadable or empty file fails loudly with HTTP 400 `invalid_prompt`.
  Validated on v0.5.0 with thinking on/off, tool calling, vision, cache
  isolation across default/construct-A/construct-B restarts and the existing
  chat-template/unit suite.

## [0.5.0] - 2026-12-18 (Gufo 0.43.0 migration)

### Changed
- Rebased the engine from Gufo 0.42.0 (`adb90a3`) to Gufo 0.43.0 (`b4ffa66`,
  51 upstream commits). Upstream now provides request-scoped text LoRA (#2092),
  16K-row partial-mapped wide prefill and burst expert reads (#2047), pinned
  DeepSeek V4.1 templates/tokenizer v2 (#2053/#2072/#2073/#2104), router/prefill
  attention/indexer speedups (#2126), Q2_K_XL/IQ2_XXS improvements (#2116),
  decode size-class eviction retention (#2017) and image scratch admission
  fixes (#2102).
- Replaced the 27-patch v0.4 series with a clean four-patch BlackRiver series
  on v0.43.0: `0001` MXFP8 dense GEMV/matrix-core/indexer + logit margin;
  `0002` native Engram/shard layout, external Engram, F32 routers, store
  readiness; `0003` sub-expert streaming waves, deterministic 8 MiB lookahead,
  Engram I/O stats, activation imatrix, 16-worker burst store; `0004` DSpark
  BF16/adaptive margin/residency, external Engram SHA-256 cache identity, lazy
  vision upload and always-on wide-prefill policy.
- Retired the custom BlackRiver LoRA runtime (`DS41_LORA`, custom factors) in
  favour of upstream `--lora`/`--lora-scaled`, request `lora` selections and
  `/lora-adapters`. `start.sh` translates `adapter: uncensored` profiles to
  `--lora` (or `--lora-scaled` with `DS41_LORA_SCALE`) and passes `--lora` to
  preflight. Adapter factors are stored as F16 (about 0.22 GiB resident for the
  shipped 439 MiB AtomicChat rank-1 adapter).
- `tools/memory_budget.py`, `tools/preflight.py` and `config/deepriver.env`
  now reserve the 256 MiB upstream `EngramRowCache`, 9.5 GiB worst-case 16K-row
  wide prefill scratch (9358–9574 MiB measured at 32K–1M context) and LoRA
  adapter factors; the resolved production caches are therefore smaller than
  the v0.4 estimates.
- Memory-budget and launcher tests cover the new reservations; `start.sh`
  `--list-profiles` keeps all eight standard profiles and the experimental
  Turbo profile; Workspace 6.13.135's `start.sh --profile` contract and
  RuntimeAdmission estimate format are preserved.

### Fixed
- Restored the native BF16 embedding/head `dequant_row` case lost in the merge
  (all native prefill requests failed with `ROCm evaluation failed` before).
- Reverted the merged expert-store read worker count from upstream 32 to
  BlackRiver's 16 while retaining upstream burst tasks: 32 workers regressed
  streamed Native 4K prefill from ~294 to ~142 tok/s and speculative
  verification by roughly 30% on the reference host.
- Removed upstream's `Worthwhile` wide-prefill skip for this cache-heavy host:
  mixed Flash 4K prefill was 527 tok/s with the gate vs 696 tok/s with the wide
  pass (v0.4.1 measured 781 tok/s). The wide pass is mapped on demand with
  upstream partial mapping; the expert store returns memory when tight.
- Kept the v0.4.1 sub-expert wave readiness rescan (`DemandDone()` followed by
  a readiness rescan) inside patch 0003.

### Verification and measurements
- Clean patch apply, clean `BUILD_TESTS=1 scripts/build.sh`, engine unit tests,
  static checks and the publication gate pass; `bin/gufo` reports
  `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
- Features: Flash 10/10, Native + LoRA 10/10; Turbo 9/10 (tool-call formatting
  fails on the experimental zero-1-bit model; other surfaces pass).
- Request-scoped/multi-adapter LoRA validated on Native (two registered IDs,
  scales 0/0.5/1, subsets, combined adapters, streaming, per-selection cache
  identity, concurrency, HTTP 400 validation).
- Long context (Native, external Engram + compact DSpark): needle retrieval
  32K 3/3, 64K 3/3, 128K 1/1 (130,273 tokens, 137.9 s = 944 tok/s), 256K 1/1
  (260,529 tokens, 297.2 s = 876.5 tok/s), 1M `1/1 (1,042,076 tokens, TTFT 1,653.9 s = 630.1 tok/s, 1,656.3 s total, answer found)`. Disk prompt
  cache restored 31,830/31,833 tokens (40.3 MB) in 5.65 s after restart; 4-turn
  32K-document agent workload reused 31,857–31,963 live cached tokens per turn.
- Final profile benchmarks (same host/flags, 32K context, 85 GiB explicit
  cache, vs v0.4.1 re-measured): `Flash code 32.38 / prose 23.37 / reasoning 36.13 / ocean 30.93 / agent 16.40 / prefill 378 cold (767.5 warm repeat); Native 10.74 / 5.98 / 7.58 / 5.64 / 4.14 / 258.7; Turbo 25.61 / 14.49 / 17.60 / 15.44 / 10.44 / 534.4 tok/s (v0.4.0 published baselines: Flash 30.82, Turbo 23.25, Native 10.42 code tok/s). Flash's single prefill record paid a 2.48 s cold wide-map; repeated warm prefill reached 767.5 tok/s. Production preflight caches after new reservations: 73.76 GiB maximum (Flash, 1M), 63.01 GiB workspace (flash-uncensored, 1M), 64.80 GiB workspace (native-256k), 67.78 GiB workspace (high-uncensored, 1M).`.
- Known limits: development throughput targets remain targets (Turbo stays
  experimental; Flash/Turbo/Native target figures not all reached), 1M retrieval
  is a single depth-0.5 needle, sampled speculative distributional equivalence
  remains unproven, and vision validation remains synthetic.

## [0.4.1] - 2026-12-17 (sub-expert wave readiness race fix)

### Fixed
- **Intermittent `failed to stage experts or run overlapped work` /
  `DSpark verification failed`** during decode and short prefill on all
  profiles (Flash, High, Native, Turbo). In the sub-expert streaming overlap
  callback (patch 0025), the wave loop checked expert piece readiness, then
  checked `DemandDone()` and failed when no work had been ready in that scan.
  A worker could publish the last piece bit between those two checks, leaving
  a finished phase classified as stuck and aborting the request with HTTP 500
  (or a stream error). Patch 0027 rescans the readiness bits after
  `DemandDone()` returns true and only fails if no piece is ready, closing the
  check/complete race. No checkpoint, profile, model output or cache layout
  changed.

### Verification
- Reproduced reliably on Flash with a 60 GB expert cache: request 2 failed on
  the pre-0027 binary at layer 8 (`wave demand done without progress`,
  `ready=0x7`, `tasks=9`). The fixed binary passed the same seed and a
  24-request stress run at that reduced cache with ~87% route hits.
- Clean `scripts/prepare-source.sh` (patches 0001–0004), `BUILD_TESTS=1
  scripts/build.sh`, engine unit tests (`expert_stream_test`, native GEMV,
  draft sampling) and `scripts/check-publication.sh` pass.

## [0.4.0] - 2026-12-17 (campaign V: zero-1-bit Turbo rebuilt and measured)

### Zero-1-bit Turbo rebuild
- Preserved the legacy Turbo manifest, recipe, evaluation results and native
  dense hardlink proof in `reports/legacy-turbo-20261217/`, then deleted only
  the authorized old `DeepSeek-V4.1-Flash-1214-Turbo` directory. Native inode
  and sha256 unchanged; all other checkpoints and BlackRiver Workspace intact.
- Built the new experimental Turbo from the native checkpoint with
  `plan-zero1bit-140.json` + `activation-imatrix.json` (139.91 GiB experts,
  zero IQ1 types, 80 brquant + 37 mixed-copy + 3 native-copy tensors, all 384
  experts/layer, dense shard hardlinked, external MXFP8 Engram shared).
- Quality (320 held-out tokens vs Native 7.763 PPL): Turbo PPL 8.556, dNLL
  +0.0973 ± 0.0828, KL mean 0.210, top-1 83.7% (legacy: 8.703/0.256/79.3%);
  Flash/High PPL 8.307, dNLL +0.0678, top-1 80.3%.
- Sustained performance at 32K context and production ~92 GiB caches
  (performance platform profile): Turbo code 23.3, reasoning 18.1, ocean 16.9,
  prose 14.8, agent 9.2 tok/s; Flash 30.8/31.8/24.1/20.4/13.9; Native
  10.4/8.8/6.1/6.2/4.0. Coding tasks 9/13 on all three. Turbo stays
  experimental: 30–40 tok/s target not reached.

### Engine (patch 0026)
- MXFP8 dense GEMV: exact bit-built E4M3 decode and nine-word coalesced loads;
  unit test passes, dense GEMV 1.4–1.8× faster; Native decode improves from
  7.75 to 10.42 tok/s code, Turbo from 14.64 to 23.25 tok/s code.
- Deterministic stall-time lookahead threshold retuned to 8 MiB so one cold
  compressed expert triggers next-layer lookahead while remaining timing-free.
- Adaptive DSpark depth coefficients softened (margin/residency/cost remain in
  the policy) so learned drafting stays active on Native/Turbo; greedy output
  unchanged by width policy.
- Added `benchmarks/profile_bench.py`, tracked campaign V benchmark records,
  coding-task results and quality comparison; updated README, PROJECT_STATUS,
  ARCHITECTURE, NATIVE, STREAMING, TURBO, VALIDATION, BENCHMARKING, OPERATIONS
  and model profiles.

## [0.4.0] - 2026-12-17 (campaign IV: streaming waves, MXFP8 dense, adaptive DSpark)

### Engine
- **MXFP8 dense matrix-core path** (GGUF type 43): native MXFP8 dense weights
  now run the shared FP16 WMMA GEMM (`ds41_dense_f16`), replacing the 16-row
  chunked GEMV fallback for prefill. Unit-tested against the CPU decode;
  native N=4/8 batch decode remains bit-identical to serial.
- **Sub-expert streaming**: the expert store tracks per-task piece readiness
  (`PartsReady`, `DemandDone`, `DemandFailed`) and the decoder overlap callback
  launches gate+up waves as pieces 0/1 complete, then down rows as piece 2
  lands, for small batches (<= 128 route rows).
- **Deterministic stall-time lookahead**: cold-demand byte threshold (16 MiB,
  no timing input) triggers next-layer router lookahead on small batches.
- **Adaptive DSpark depth**: new `ds41_v41_logit_margin` top1-top2 margin
  kernel, expert-cache residency fraction, and verification-cost scaling feed
  the learned draft-width policy; greedy outputs are unchanged.
- **Expert-cache allocation**: smaller-class experts reuse the smallest free
  larger-class slot before growing a new chunk.
- Tests: MXFP8 dense and logit-margin kernels, sub-expert piece readiness,
  prefetch target isolation/cancellation accounting, larger-class slot reuse.

### Turbo revisit
- Added activation imatrix capture (`DS41_IMATRIX_DUMP`), `brquant --imatrix`
  support, and `plan_recipe.py --zero-one-bit --imatrix`.
- Generated zero-1-bit plan/report (no IQ1 types; 139.91 GiB experts at the
  140 GiB budget). No checkpoint written: disk capacity is insufficient beside
  existing checkpoints; Turbo stays experimental CLI-only.

## [0.4.0] - 2026-12-17 (campaign III + Turbo candidate)

### Native finalization

- **Wide MXFP4 prefill (patch 0024)**: `Format<39>` added to the FP16
  matrix-core `routed_f16` kernel; the native prefill cap is removed (default
  2,048-token passes). A 2,355-token cold prompt prefilled in 25.77 s
  (**91.4 tok/s**, 37% route hits, 64 GiB cache); a 10,348-token 1M-context
  needle prefilled in 80.37 s (**128.7 tok/s**) and answered correctly.
- **Compact IQ2_XS DSpark drafter**: downloaded `mrsirg97-rgb/osmos-evo-1214`
  @`b10d2d0c` (4.68 GB) and fixed `tools/convert/dspark_bin_to_gguf.py` to fuse
  the 128 per-expert tensors into `[cols, rows, 128]` 3-D tensors, map
  top-level shared tensors, and write the correct file size (81 tensors,
  4.68 GB; 4.31 GiB resident vs 7.87 GiB). At 80 GiB cache, greedy outputs
  hash-identical to serial on two 64-token prompts; compact DSpark gave
  20.88 s / 12.80 s vs 25.82 s / 18.34 s without (2.48/3.49 tok/s) and old
  18.22 s / 13.91 s. Regression test added to `tests/test_tools.py`.
- **Native functionality**: adapter (122 sites; all 122 executed through
  `native-uncensored`, tests PASS), native vision (answers `Blue`), native 1M
  context (10.3K needle), Workspace profile/availability/resident estimate,
  and libosmos benchmark-condition analysis (12 tok/s = 8x256 resumed DSpark
  session; 528.9 tok/s = incremental warm prefill; cold T1 162.3 tok/s vs our
  128.7 tok/s 10.3K cold).

### DeepRiver-V4.1-Flash-Turbo candidate

- Added `tools/turbo/brquant.cpp` (staged native-reference `measure`, pure
  `build`, and `assemble`), `plan_recipe.py` (numerical sensitivity x
  activation-frequency cache model x measured gfx1151 kernel cost),
  `trace_histogram.py`, calibration prompts and coding tasks.
- Stage 1 measured all seven candidate types on representative native layers;
  native hidden-state sensitivity, a native `DS41_EXPERT_TRACE` activation
  table (175,560 routed uses), and `ds41_gemv_bench` / `ds41_f16_bench` costs
  produced `plan-120.json`.
- Assembled the complete **Turbo candidate** in `DeepSeek-V4.1-Flash-1214-Turbo`:
  native lossless dense shard hardlinked, 384/384 experts preserved, 126.60 GiB
  experts (116 reused GSQ-RCO mixed tensors, native MXFP4 layer 39, brquant
  IQ3_XXS layer 38 down), calibration histogram sidecar, new gated `turbo`
  profile and preflight support.
- Evaluation: 320-token PPL 8.70 vs native 7.95 / mixed 8.31 (dNLL +0.091,
  SE 0.049; KL 0.256; top-1 79.3%); coding eval 9/13 same as native;
  12.47 tok/s ocean / 11.91 tok/s code with compact DSpark at 92 GiB cache
  (95.6% hits, 84 MiB/token, 51.6 ms host wait). **40+ tok/s target not
  reached**; limits identified (cache misses/ranking, no MXFP8 dense GEMM,
  DSpark verification compute).

## [0.4.0] - 2026-12-17 (unreleased)

Native-precision development campaign. Nothing below is a release claim; the
native profiles stay unavailable until their runtime capabilities pass the
validation in `docs/VALIDATION.md`.

### Added

- **Lossless native backbone conversion**: libosmos v0.31.0's MIT converter is
  vendored unchanged (`tools/convert/`) and wrapped by
  `scripts/convert-native.sh`. It streams bounded HF ranges into a 9-shard GGUF
  (MXFP4 routed experts, MXFP8 dense, BF16 embed/head) without a second copy of
  the source checkpoint, and resumes per shard.
- **Native manifest** (`tools/native_manifest.py`): validates the lossless
  layout, hashes every shard on request, records the external MXFP8 Engram
  identity, and writes `native-manifest.json`.
- **Native model profiles** `native` and `native-uncensored` in
  `config/model-profiles.json`, gated by `config/native-capabilities.json` and
  the presence of the backbone, manifest, Engram and adapter. `--list-profiles`
  prints the reason a profile is unavailable; an unavailable profile refuses to
  start instead of falling back.
- **BF16 host row decode** for the native token embedding (the host decoder had no BF16 case).
- **Native decode kernels**: MXFP4 routed-expert decode in the single-slot,
  grouped and streamed-table expert GEMV, and MXFP8 dense GEMV with a 16-row
  chunked fallback above the decode width. Loader type validation accepts the
  native types. `DS41_F32_ROUTERS=1` keeps the checkpoint's F32 routers.
  Validated synthetically: MXFP4 single-row vs grouped is bit-exact at widths
  1-8 for gate/up and down, and both MXFP4 and MXFP8 GEMV match an independent
  CPU decode. A converted tensor sample (expert MXFP4, dense MXFP8, BF16
  embedding) is byte-identical to the publisher's safetensors.
- **Workspace integration**: the managed DeepRiver runtime reads availability
  from the launcher, lists native profiles, and refuses an unavailable profile
  with its missing files/capabilities before spawning anything.
- **Streaming tunables**: `DS41_READ_CHUNK_KIB` (256 KiB-8 MiB read tasks,
  default 1 MiB), `DS41_DEMAND_STAGE_ROWS` and `DS41_PREFETCH_STAGE_ROWS`
  (8-512 rows) expose the bounded read stages without changing eviction.
- **Native prefill pass width**: `DS41_PREFILL_BATCH` (8-4096) lets a native
  profile use the grouped MXFP4 kernel for prompts; the native profile sets 16
  until a batched prefill kernel exists.
- Docs: `docs/NATIVE.md`.

### Known limits

- The native backbone loads, prefills and decodes correctly (first smoke:
  `Paris`, finish stop) with the grouped 16-row MXFP4 path and the external
  MXFP8 Engram. The batched MXFP4 prefill kernel is not implemented, so native
  prefill is slow; the native profiles are available for validation but not
  advertised as production-speed. Measured with a 97.49 GiB cache: 83.5% route
  hits, 722.83 MiB read/token, 3.89 tok/s decode; a 32 GiB cold run gave 32.4%
  hits and 1.5 tok/s. Native DSpark is a measured regression at this cache
  size (3.32 vs 3.89 tok/s), so the native performance config keeps it off
  until the MXFP4 compute kernels improve.
- Native adapter equivalence, full-model native correctness and native
  performance are unmeasured.

## [0.4.0] - 2026-12-17 (campaign II)

- Branchless E2M1 decode in the MXFP4 expert kernels (nibble LUT + float sign
  bit): 4.9x faster single-row gate/up, 3.6x down, still bit-exact. Native
  16-token prefill 2.65x faster.
- Native traffic study: 557 MiB/token at 87.7% hits gives 4.19 tok/s; 12 tok/s
  needs <=273 MiB/token. Native DSpark remains a measured loss and stays off.
- libosmos IQ2_XS drafter mapped and a bin-to-GGUF converter written and
  validated on a synthetic pair; not integrated because speculation is
  traffic-negative at this cache size.

## [0.3.2] - 2026-12-15

- `start.sh` provides the ROCm runtime library path itself. Started from an
  application that does not inherit a login shell's `LD_LIBRARY_PATH`, session
  creation failed with `decoder allocation failed` and the 1.4 GiB batch scratch
  was never allocated; the same command from a terminal worked. The launcher now
  prepends the discovered ROCm library directories (or `ROCM_LIB_PATHS`), so it no
  longer depends on the caller. See `docs/KNOWN_ISSUES.md` DR-17.
- An empty `CACHE_DISK` is the project cache again, as documented; the 0.3.1 fix
  had made it mean "disabled", which silently turned the prompt cache off.

## [0.3.1] - 2026-12-15

- `start.sh --context N` starts the engine with a smaller context than the
  configuration for that run only (512..2097152), applied after the config so it
  always wins and validated before the preflight sizes the KV budget. The
  configured maximum stays the default; the flag exists for a session that does
  not need the whole window.

## [0.3.0] - 2026-12-15

Three capabilities on the unchanged backbone, one adapter defect fixed, and two
earlier measurements withdrawn. Tag `v0.3.0`.

### Added

- **Four model profiles**, selected at startup from
  `config/model-profiles.json`: `flash`, `flash-uncensored`, `high`,
  `high-uncensored`. One backbone, no weight duplication. The profile name is
  the primary served identifier and `blackriver-deepriver-flash-1214` remains an
  alias. `./start.sh --list-profiles` prints availability.
- **Native GGUF adapters**: validation against the bound backbone, dense and
  per-expert HIP low-rank kernels (bit-exact against a scalar reference),
  runtime ownership, four integrated call sites, memory reserved from the expert
  cache, SHA-256 and exact strength in the cache identity.
- **External MXFP8 Engram** via `DS41_ENGRAM_PATH`, byte-verified against the
  publisher's LFS SHA-256. Measured to carry information the embedded IQ4_NL
  table lost: 14.6% of its values fall in the IQ4_NL codebook gap.
- Full-content SHA-256 Engram identity, cached in a sidecar record keyed on the
  file's size and modification time (426 s first start, 106 s cached).

### Fixed

- The routed adapter contribution read `mid6`, which the FP16 routed path never
  writes: every prefill wider than 16 tokens used uninitialised device memory.
  Speculative and serial output are now byte-identical on the validation suite.
- The FP16 attention-output shortcut can no longer skip the attention delta.
- `CACHE_DISK=off` created and used a cache named `off`; it now disables the
  disk tier.

### Changed

- Adapter strength in the cache identity is keyed on its IEEE-754 bit pattern.

### Measurement corrections

- Prefill: 584 tok/s at 1,762 tokens and 846 tok/s at 7,012 on an unseen prompt
  in a fresh process. A previously reported 9,892 tok/s was a warmed-cache
  artifact and is withdrawn; the corrected figure agrees with the v0.2 baseline.
- The MXFP8 table is not 2x slower at prefill; the two tables are within 1-3%.
- Expert projections are mixed (IQ1_M, IQ2_XXS, IQ2_XS), not uniformly IQ1_M.

### Known limits

The task battery saturates, so it does not rank the Engram tables; no scored
quality comparison or long-context comparison exists. Profile switching is at
startup only. See `docs/KNOWN_ISSUES.md`.

## [0.2.0] - 2026-12-15

Five changes on top of the 0.1.0 baseline, one patch each. Tag `v0.2.0`; the
figures below are the measurements recorded for this release.

### Measured results for this line

Warm decode (median of six runs, 128 generated tokens, greedy, temperature 0,
thinking disabled, expert cache settled):

| Workload | 0.1.0 baseline | 0.2.0 without DSpark | 0.2.0 with DSpark |
| --- | --- | --- | --- |
| code | 19.07 tok/s | 19.75 tok/s | 34.06 tok/s |
| prose | 18.96 tok/s | 19.69 tok/s | 21.62 tok/s |
| reasoning | 18.58 tok/s | 19.42 tok/s | 31.65 tok/s |

Fresh prefill (unique prompt, no cache) with DSpark: 8,171 prompt tokens at
863.7 tok/s; 16,314 at 917.4 tok/s; 32,596 at 930.9 tok/s. Without DSpark:
8,166 at 885.1 tok/s; 16,312 at 943.9 tok/s; 32,593 at 950.7 tok/s.

Load completed in 91,687 ms and 101,981 ms in two measured runs. The expert
seed cached 11,124 of 11,161 experts (99.7%) from 88.96 GiB in 79.51 s, of
which 61.64 s was mapping and 17.87 s reading. After load: RSS 96,678 MiB,
host MemAvailable 4,872 MiB, GPU device used 107,494 MiB of 114,688 MiB.

### Added

- Support BF16 DSpark grouped attention output projection
  (`patches/0002-dspark-bf16-grouped-projection.patch`). The drafter's
  grouped attention output projection runs as one batched kernel that reads
  each BF16 weight row once for all drafted tokens, while preserving the
  single-token kernel's per-token summation order. Measured effect of the
  release line, not of this patch in isolation: warm code 34.06 tok/s with
  DSpark versus 19.75 without; prose 21.62 versus 19.69; reasoning 31.65
  versus 19.42. Greedy output with DSpark is byte-identical to the same
  binary with speculation disabled.
- Engram row-read instrumentation
  (`patches/0005-engram-io-instrumentation.patch`), enabled with
  `DS41_ENGRAM_STATS=1`. A 17.7K-token prompt read 783,264 rows (107.6 MiB)
  at 7.32-7.50 us/row of read CPU and 0.63 us/row of dequantization, with
  0.00 ms host wait. This is observable instrumentation; no throughput
  change is claimed.
- Lazy vision upload
  (`patches/0006-lazy-vision-upload.patch`). The 972,208,064 B (927 MiB) BF16
  vision tower is uploaded on the first image request instead of during
  startup. The load-time saving is not measured yet.

### Changed

- Persist and prewarm the wide prefill workspace
  (`patches/0003-wide-prefill-persistent-mapping.patch`). The workspace is
  mapped during `make_activations`, before the expert cache is seeded, and is
  retained across consecutive agent turns. First-acquire map time fell from
  124,731.021964 ms in 0.1.0 to 0.055 ms in 0.2.0. The 0.1.0 engine unmapped
  the rows after every prefill (23-120 ms per unmap); 0.2.0 keeps the mapping
  until idle expiry or memory pressure. End-to-end prefill effect is not
  isolated.
- Quantize the BF16 Markov drafter W2 to Q4 at load
  (`patches/0004-markov-drafter-bf16-q4.patch`). The loader now distinguishes
  BF16 from FP16 before quantizing. Isolated throughput and memory effect:
  not measured yet.

### Fixed

- The BF16 grouped attention output projection of the DSpark drafter is
  accepted and executed; the 0.1.0 engine had no batched BF16 path for that
  layout.
- The wide prefill workspace is no longer unmapped and remapped between long
  agent turns; it is released on explicit idle expiry or when a later acquire
  needs the memory.
- The Markov drafter W2 is read with the correct BF16 interpretation instead
  of being reinterpreted as FP16.
- Vision is uploaded at most once, on first use, through `std::call_once`.
- Engram row reads can be counted and timed without changing the decode path
  when `DS41_ENGRAM_STATS` is unset.

### Known issues

- The 1,048,576-token context is allocated and accepted, but retrieval quality
  beyond 32K tokens has not been validated.
- Decode throughput depends strongly on expert-cache residency. After a 32K
  prefill the next several requests run at about 15-16 tok/s until the cache
  settles; the warm figures above are post-settlement.
- Sampled decoding (for example temperature 0.8, seed 42) produces different
  text with and without speculation because the RNG streams differ. It is not
  proven distributionally equivalent.
- Vision was verified with a synthetic 64x64 image only.
- The server runs a single session (`--sessions 1`); there is no batching.
- The disk prompt cache writes about 12 MB per short request.

## [0.1.0] - 2026-12-14

The baseline: the checkpoint loads and serves on one `gfx1151` machine.

### Added

- Initial server on the pinned Gufo engine: `BlackRiver DeepRiver Flash
  Server: 1214 on gfx1151`.
- Content-based Engram discovery in the loader
  (`patches/0001-loader-content-based-engram-discovery.patch`). The patched
  engine reads GGUF headers, finds the single table-only shard holding
  `per_layer_token_embd.weight`, and supports both the upstream layout (table
  last) and the AtomicChat layout (table in shard 3 of 7).
- Pinned upstream record and submodule: `Record vendor/gufo as a pinned
  submodule`.
- Isolated build dependencies and a reproducible patch application:
  `Prepare isolated deps, fix patch series, verify CMake configure`.
- Memory profiles `safe`, `balanced`, `performance` and `maximum`, plus the
  conservative validation configuration: `Add balanced/performance/maximum
  profiles and the initial validation config`.
- Verified `gfx1151` build installed as `bin/gufo`, reporting
  `gufo version 0.43.0-deepriver
  (b4ffa663343bc76d565d554a91a4985e8fe005e7)`:
  `Build gfx1151 engine and record the verified binary`.
- Full-stack default: native 1,048,576-token context, DSpark, BF16 vision,
  streamed experts and a cache calculated from live memory:
  `Default to the full stack at calculated maximum memory`.
- Analysis and statistics tools made executable: `Make the analysis and stats
  tools executable`.
- Preflight, budget, start/stop and benchmark tooling.

### Fixed

- Replaced upstream's assumption that the Engram table is the last shard with
  content-based discovery; ambiguous or inconsistent splits are rejected.
- The coexistence refusal now explains itself with live numbers and next
  steps: `Explain the coexistence refusal with live numbers and next steps`.

### Measured baseline

Warm decode (median of six runs, 128 generated tokens, greedy, temperature 0):
code 19.07 tok/s, prose 18.96 tok/s, reasoning 18.58 tok/s.
