# BlackRiver DeepRiver Flash Server — engineering reports

This directory holds the engineering record for the BlackRiver contribution to
the DeepRiver Flash Server. The inference engine itself is **upstream Gufo
0.43.0** at commit `b4ffa663343bc76d565d554a91a4985e8fe005e7` (MIT,
<https://github.com/gufo-org/gufo>). Reports 0001–0027 are the historical v0.1–v0.4
record (their patch numbers refer to the v0.4 series); the current v0.5
BlackRiver series is `patches/0001..0004` on Gufo 0.43.0, plus the BlackRiver
launcher, preflight, budget and benchmark tooling.
No kernel, layer or sampler in this project is a BlackRiver reimplementation of
Gufo: the reports describe the smallest edits that made the pinned 1214
checkpoint work on this machine and removed measured stalls.

Engine version string as built:

```
gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)
```

## Index

| Report | Commit | Patch | Status | Headline result |
| --- | --- | --- | --- | --- |
| [0001 — Engram shard discovery](0001-engram-shard-discovery.md) | `7f9f301` (tag `v0.1-baseline`) | `patches/0001-loader-content-based-engram-discovery.patch` | landed, in the v0.1 baseline | the 1214 split loads at all; `Engram table in shard 3 of 7, 6 backbone shard(s)`; load completes in 91,687 ms and 101,981 ms |
| [0002 — BF16 DSpark grouped projection](0002-dspark-bf16-grouped.md) | `4429a13` | `patches/0002-dspark-bf16-grouped-projection.patch` | landed (v0.2) | DSpark produces drafts again: 77,328 `unsupported type 30` warnings and 0 draft tokens become 97–118 drafts per 128-token answer; warm code decode 19.75 → 34.06 tok/s (combined DSpark stack, no per-patch split) |
| [0003 — Wide prefill workspace](0003-wide-prefill-workspace.md) | `9c22fdb` | `patches/0003-wide-prefill-persistent-mapping.patch` | landed (v0.2) | the 124,731.021964 ms first-long-prompt map disappears: 19 map events per V0.1 session (344.68 s total) become one 0.055 ms view switch at bind; first long-prefill TTFT 146,188.0 ms (9,167 tokens) → 17,084.0 ms (16,342 tokens); per-prompt `unmap_ms` 23.880304–120.518927 gone |
| [0004 — Markov drafter Q4 from BF16](0004-markov-drafter-q4.md) | `48d6aec` | `patches/0004-markov-drafter-bf16-q4.patch` | landed (v0.2) | `markov_w2` is quantized instead of silently kept in BF16: 18.6 MB MALL-resident working set instead of 66.2 MB; greedy output byte-identical to no-speculation |
| [0005 — Engram I/O instrumentation](0005-engram-instrumentation.md) | `8914acb` | `patches/0005-engram-io-instrumentation.patch` | landed (v0.2), off by default | 16.3K-token prefill: 783,264 rows / 107.56 MiB at 7.32–7.50 µs/row read CPU, 0.63 µs/row dequant, `host_wait=0.00 ms`; cold first-touch rows 180–450 µs |
| [0006 — Lazy vision upload](0006-lazy-vision.md) | `c642c4f` | `patches/0006-lazy-vision-upload.patch` | landed (v0.2) | 970,985,472 B (927 MiB) of device memory and 1,854–2,045 ms of identity hashing are no longer paid at load; the first image request pays them |
| [Architecture audit](architecture-audit.md) | `7f9f301` | `0001` only | baseline record | V0.1: 19.07 / 18.96 / 18.58 tok/s warm decode, 383,728 ms cold load, 0 speculative tokens, 124,731.021964 ms wide map |
| [StrixFold comparison](strixfold-comparison.md) | `7f9f301`…`c642c4f` | `0001..0006` | analysis | four technique families transferred or were already in the engine, one was adopted in a different shape, four did not transfer; the largest wins here (shard discovery, wide-workspace scheduling) are checkpoint-specific |
| [V0.3 investigation](v03-investigation.md) | `e9cee39` (v0.2.0) | none (measurement) | investigation | host wait overlaps GPU work (97.5% GPU use during decode); no post-prefill decode cliff (35.7–38.4 tok/s after a 32K prefill); a 40 GiB cache collapses to 11.5 tok/s, so the margin is one cache size wide; draft 24–26 ms + verify 101 ms per 5-token cycle; single-fact retrieval 8/8 to 260K |
| [P7 multi-row verification](v03-p7-verification.md) | `ab4860b` + patch 0007 | `patches/0007-iq1m-verification-schedule-and-harness.patch` | harness landed, schedule accepted | 84 bit-exact cases, widths 1-8, three overlap patterns; IQ1_M gate/up task-major is 1.78x faster at shared routing and 1.06x at the real 30-distinct routing; end-to-end neutral; the remaining limit is IQ1_M decode at 165 GB/s against 203 for IQ2_XXS |
| [Negative results](negative-results.md) | — | — | rejected experiments | FP32 widening of the drafter, the first single-stride BF16 kernel, `PREFILL_BATCH=4096` as a prefill speedup, and several imported techniques |
| [0025 — Campaign IV handoff](0025-campaign-iv-handoff.md) | `f3583f9` | `patches/0025-native-streaming-mxfp8-dspark.patch` | landed on v0.4-dev | MXFP8 dense matrix-core type 43, sub-expert streaming waves, deterministic lookahead, adaptive DSpark depth, cache slot reuse; native N=4/8 batch equals serial bit-for-bit |
| [0026 — Campaign V zero-1-bit Turbo handoff](0026-zero1bit-turbo-handoff.md) | `499cc81` | `patches/0026-fast-mxfp8-gemv-and-adaptive-turbo.patch` | measured, Turbo experimental | legacy Turbo archived/deleted after hardlink check; zero-1-bit 139.91 GiB Turbo rebuilt with activation imatrix; PPL 8.556 vs Native 7.763 / Flash 8.307; code 23.3 tok/s vs Flash 30.8 / Native 10.4 at ~92 GiB caches; 30–40 target not reached |
| [0027 — Wave readiness race handoff](0027-wave-readiness-race-handoff.md) | v0.4.1 | `patches/0027-fix-wave-readiness-race.patch` | historical v0.4.1 | rescans piece readiness after `DemandDone()` so a piece published between scan and completion check cannot fail a finished wave phase; reproduced at 60 GB cache then 24/24 stress requests passed |
| [0028 — v0.5 Gufo 0.43.0 migration](0028-v05-gufo-043-migration.md) | v0.5.0 | `patches/0001..0004` | released | rebases all BlackRiver features onto upstream Gufo 0.43.0, retires custom LoRA for request-scoped upstream LoRA, fixes native BF16 dequant/32-worker/wide-policy regressions, updates memory planner, validates long context through 1M and benchmarks Flash/Native/Turbo |

## Conventions used in every report

- **Measured numbers only.** Every figure in these reports comes from
  `benchmarks/data/*.json`, `benchmarks/data/index.csv`, `artifacts/v0.1/*`,
  `artifacts/v0.2/*` or a server log in `logs/`. When a metric does not exist,
  the text says *not measured* rather than estimating it.
- **Log lines are quoted verbatim**, with one sanitisation: the model root
  (`…/llama.cpp/GGUF Files/…`) and the project root are written as
  `/opt/deepriver/models/…` and `/opt/deepriver`, and the host name is not
  reproduced.
- **The benchmark protocol** is `benchmarks/campaign.py`: 2 warm-up runs
  discarded, 6 measured runs, 128 generated tokens, thinking disabled,
  temperature 0, a unique prompt per prefill request, `cache_prompt: false` for
  prefill. Medians are of the 6 measured runs.
- **Attribution.** Where a number is produced by the DSpark stack as a whole
  (0002 + 0004 together) the report says so and claims no per-patch share.

## Reading order

1. [architecture-audit.md](architecture-audit.md) — what V0.1 did and where its
   time went.
2. 0001 → 0006 in numeric order — each report is self-contained.
3. [negative-results.md](negative-results.md) — the experiments that were
   rejected, including the two that produced plausible-looking numbers.
4. [strixfold-comparison.md](strixfold-comparison.md) — which imported ideas
   transferred and which are specific to this checkpoint.

## Reproduction environment

| Item | Value |
| --- | --- |
| APU | AMD Ryzen AI MAX+ PRO 395, 16 cores / 32 threads, 1 NUMA node |
| GPU | AMD Radeon 8060S (integrated), `gfx1151`, 114,688 MiB reported usable |
| Memory | 128 GB unified |
| Disk | Samsung SSD 990 EVO Plus 4TB NVMe |
| OS / kernel | Ubuntu 26.04.1 LTS, 7.0.0-48-generic |
| ROCm / HIP | 7.15.26333-0000000, AMD clang 23.0.0git |
| Checkpoint | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, revision `253fc5128d161f8824a2f3a52f7335dfdf71685f` |
| Quantization | IQ2_XXS backbone + IQ4_NL Engram, 7 shards, 232 GiB (249 GB) |
| Runtime | `--context 1048576 --sessions 1 --stream-experts`, `PREFILL_BATCH=2048`, `--speculative dspark` |

## Scope

These reports cover the text path end to end, the DSpark drafter, the Engram
side table and the vision sidecar's residency. They do not claim:

- general long-context quality from the 1M-token context (v0.5 records single-fact needle retrieval at 32K–1M in report 0028; other depths/tasks are not claimed);
- distributional equivalence of *sampled* decoding under speculation (not
  proven; greedy is byte-identical);
- a time breakdown inside individual HIP kernels (not measured; the engine
  reports phases, not kernel durations);
- any multi-session or batched behaviour (`--sessions 1`).
