# Project status

- **Repository:** <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server>
- **Release:** <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server/releases/tag/v0.2.0>
- **Issues:** <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server/issues>

Always-current summary. Measurements are from the reference machine; unmeasured
items say so. Nothing here is a promise.

## Versions and commits

- **Current stable:** v0.3.2 (`v0.3.2`, branch `main`), 2026-12-15.
- **Development:** `v0.4-dev`, native-precision campaign (unreleased; see
  `docs/NATIVE.md` and the changelog). Native profiles are present but
  unavailable until the batched MXFP4 prefill kernel lands.
- **Previous releases:** v0.2.0 (`v0.2.0`) and v0.1.0 (`v0.1.0`), both rollback targets.
- **Development branch:** `v0.2-optimization` (equal to `main` at release).
- **Latest development commit:** run `git log -1`; v0.3.0 is `0985f20`.
- **Engine:** upstream Gufo 0.42.0, commit
  `adb90a3618869d27ec94d10908324d899527f7b2`, plus patches 0001-0016.
  `bin/gufo --version` reports `gufo version 0.42.0-deepriver
  (adb90a3618869d27ec94d10908324d899527f7b2)`.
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

1. Upstream Gufo 0.42.0 at a pinned commit, patched by a six-patch series; the
   inference kernels are not reimplemented here.
2. DeepSeek V4.1 Flash 1214: 40 layers, 384 routed experts per layer, all 384
   preserved, 6 routed plus 1 shared per token.
3. The 103.00 GiB IQ4_NL Engram table lives on the SSD and is read by 4-gram
   rows; it is never resident.
4. Routed experts stream from NVMe through a GPU-accessible cache of
   95,907,853,231 B (89.3 GiB) under the measured configuration.
5. One HTTP process serves OpenAI and Anthropic APIs on loopback with one
   session, 1,048,576-token native context, optional DSpark and optional BF16
   vision.

## V0.4 native-precision campaign (in progress)

- **Lossless native backbone**: the libosmos v0.31.0 converter (MIT, vendored)
  writes a 9-shard GGUF with MXFP4 routed experts, MXFP8 dense, BF16
  embed/head; the existing MXFP8 Engram is reused. A sample of the converted
  backbone is byte-identical to the publisher's safetensors.
- **Native decode kernels**: MXFP4 expert GEMV (single, grouped, streamed
  tables) and MXFP8 dense GEMV. Synthetic tests: single vs grouped bit-exact
  for MXFP4 at widths 1-8; MXFP4/MXFP8 GEMV match an independent CPU decode.
- **Profiles**: `native` and `native-uncensored` exist but are unavailable
  until the backbone, manifest, Engram and capabilities are present. The
  launcher and Workspace report the exact missing piece.
- **Streaming**: read-task size and stage rows are tunable; demand-first,
  split reads, bounded prefetch and prefetch isolation were already present.
- **Native full-model validation (2026-12-17)**: the 278.46 GiB backbone
  loaded and answered correctly with the external 202.76 GB MXFP8 Engram.
  Maximum cache (97.49 GiB): 83.5% route hits, 722.83 MiB read/token, 3.89 tok/s
  decode, 0 ms cache-restored prefill. Cold 32 GiB: 32.4% hits, 1.5 tok/s.
  Native DSpark measured slower (3.32 vs 3.89 tok/s): smaller cache plus
  MXFP4 verification cost. Native best config: `config/deepriver.native-perf.env`.
- **Kernel pass**: branchless E2M1 lifted MXFP4 GEMV 4.9x (gate 266 GB/s) and
  native 16-token prefill 2.65x. Longer warm decode reached 4.19 tok/s at
  87.7% hits and 557 MiB/token; 12 tok/s would need <=273 MiB/token, so storage
  traffic, not the kernels, is now the binding limit.
- **Campaign III native finalization**: wide MXFP4 prefill (patch 0024) raised
  cold prefill to 91.4 tok/s on 2,355 tokens and 128.7 tok/s on a 10,348-token
  1M-context needle; compact 4.68 GB IQ2_XS DSpark drafter validated with
  hash-identical greedy output (+23-43% vs no DSpark); native adapter (all 122
  sites), vision, 1M context and Workspace profile switching validated. The
  libosmos 12 tok/s headline is an 8x256 resumed DSpark session, and its
  528.9 tok/s "prefill" is incremental warm prefill (cold T1 162.3 tok/s).
- **Turbo candidate**: `DeepRiver-V4.1-Flash-Turbo` profile assembled from the
  native dense shard + mixed-precision experts (all 384 experts, 126.60 GiB):
  116 reused GSQ-RCO tensors, native MXFP4 layer 39, brquant IQ3_XXS layer 38
  down. 320-token PPL 8.70 vs native 7.95 / mixed 8.31; coding eval 9/13 same
  as native; 12.5 tok/s with compact DSpark at 92 GiB cache. The 40+ tok/s
  target was not reached; cache misses/ranking and native MXFP8 dense compute
  are the measured limits (`docs/TURBO.md`).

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
