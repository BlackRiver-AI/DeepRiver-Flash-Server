# Campaign V: zero-1-bit Turbo rebuild handoff

Date: 2026-12-17. Branch: `v0.4-dev`.

## Authorization and legacy preservation

The first experimental `DeepSeek-V4.1-Flash-1214-Turbo` checkpoint was deleted
only after preserving its manifest, quantization recipe, calibration/evaluation
results and hardlink verification in `reports/legacy-turbo-20261217/` (raw
archive under `artifacts/v0.4-turbo/legacy-turbo-20261217/`). Before deletion
the old dense shard shared device 66306, inode 143146508, link count 2 and
sha256 `573a8674ad96899307bf4d84c803c6f414aa6831c7f94f15e0dcc24aa4dcfa43`
with the native dense shard. After deleting only the Turbo directory, the
native shard remained at the same device/inode with nlink 1 and the identical
sha256. No other checkpoint and no BlackRiver Workspace file was modified.

## Checkpoint build

- **Source:** `DeepSeek-V4.1-Flash-1214-Native-Lossless` (MXFP4 routed experts,
  MXFP8 dense, BF16 embedding/head, F32 routers); no downloaded weights.
- **Recipe:** `artifacts/v0.4-turbo/plan-zero1bit-140.json` — 139.91 GiB of
  experts, types only `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `MXFP4`, zero
  IQ1 types, all 384 experts in all 40 layers.
- **Activation imatrix:** `artifacts/v0.4-turbo/activation-imatrix.json`
  (288 single-token calibration tokens across 12 prompts; SHA-256 recorded in
  the manifest).
- **Tooling:** `brquant assemble` with `--imatrix`; tensor sources: 80
  `brquant` (quantized from native MXFP4 with the imatrix), 37 `mixed-copy`
  (existing local mixed checkpoint bytes where the planned type already
  matched) and 3 `native-copy` (layer 39 MXFP4). No download, no deletion of
  other models.
- **Output:** 9 shards; expert shards 150.23 GB = 139.91 GiB; total 149.42 GiB
  including the hardlinked native dense shard; `turbo-manifest.json` records
  the layer plan, source counts, zero-1-bit flag and imatrix hash; the
  calibration histogram sidecar is beside shard 1. The MXFP8 external Engram
  table is shared unchanged.
- **Verification:** GGUF header scan found 120 expert tensors across 40 layers,
  each with 384 experts; types present are exactly IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS and MXFP4; the dense shard has the same inode as the native shard
  with link count 2.

## Quality (320 held-out tokens, Native reference)

| Run | PPL | dNLL vs Native | SE | KL mean | KL p99 | KL max | top-1 vs Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 7.763 | — | — | — | — | — | — |
| Flash | 8.307 | +0.0678 | 0.0388 | 0.239 | 2.20 | 4.07 | 80.3% |
| High | 8.307 | +0.0678 | 0.0388 | 0.239 | 2.20 | 4.07 | 80.3% |
| Rebuilt Turbo | 8.556 | +0.0973 | 0.0828 | 0.210 | 2.06 | 4.28 | 83.7% |

The legacy Turbo candidate measured PPL 8.703, KL mean 0.256 and 79.3% top-1
agreement on the same token set against the earlier Native run (PPL 7.947).
The rebuilt zero-1-bit Turbo improves PPL, KL and top-1 agreement over it.
Source: `benchmarks/data/20261217-campaign-v-quality.txt`.

Executed coding tasks (`benchmarks/turbo_eval.py`): palindrome 5/5,
merge-intervals 0/4 (strict list-vs-tuple test), max-subarray 4/4 = 9/13 on
Flash, Native and Turbo (`benchmarks/data/20261217-campaign-v-*-coding.json`).

## Sustained performance (performance power profile)

Protocol: 32,768-token context, one session, greedy (temperature 0), thinking
disabled, production `maximum` memory profile. Resolved expert caches: Flash
91.04 GiB, Native 91.80 GiB, Turbo 92.13 GiB. Median of 3 measured 128-token
runs after one warm-up; 4-turn agent uses 96 tokens per turn; raw JSON in
`benchmarks/data/20261217-campaign-v-{flash,native,turbo}.json`.

| Workload | Flash | Native | Turbo |
| --- | ---: | ---: | ---: |
| code-greedy tok/s | 30.82 | 10.42 | 23.25 |
| reasoning-greedy tok/s | 31.79 | 8.81 | 18.11 |
| ocean-128 tok/s | 24.06 | 6.07 | 16.94 |
| prose-greedy tok/s | 20.43 | 6.15 | 14.76 |
| 4-turn agent tok/s | 13.93 | 3.96 | 9.24 |
| cold 4,096-token prefill tok/s | 809.7 | 206.6 | 484.3 |
| DSpark acceptance, code | 92.5% | 85.1% | 83.8% |

The legacy Turbo measured 12.47 tok/s ocean-128 and 11.91 tok/s code-64 at a
92 GiB cache; the rebuilt zero-1-bit Turbo raises that to 16.94 and 23.25
tok/s while improving quality. It does **not** reach the 30–40 tok/s
development target: with 65.7% of the 139.91 GiB routed experts resident in a
~92 GiB production cache, expert misses and host wait remain the binding
limit. Turbo remains **experimental** and CLI-only.

## Engine changes in campaign V (patch 0026)

- **MXFP8 dense GEMV optimization:** exact E4M3->FP32 bit construction (no
  `ldexpf` per value) and nine aligned 32-bit word loads per 33-byte lane
  with 64-bit funnel shifts. `deepseek41flash_native_gemv_test` passes; dense
  GEMV bandwidth rose from ~100 to 160–200 GB/s; dense shard decode is faster
  on both Native and Turbo (Native code 7.75→10.42 tok/s, Turbo
  14.64→23.25 tok/s).
- **Deterministic lookahead:** threshold retuned from 16 MiB to 8 MiB so one
  cold compressed expert (~8.7–9.4 MiB) triggers next-layer lookahead while
  staying timing-free; native cold experts are larger and already triggered.
- **Adaptive DSpark:** margin/residency/verification-cost terms softened
  (`res_factor=0.90+0.10*residency`, `verify_scale=1+0.15*(1-residency)`,
  margin weight 10%) so learned drafting remains active on lower-residency
  Native/Turbo profiles; greedy outputs are unchanged by the width policy.
- Tests: `native_gemv_test` (MXFP8 dense GEMV + matrix-core + logit margin),
  `draft_sampling_test`, `expert_store_test`, `expert_stream_test`, LoRA apply
  and vision prompt tests pass; `scripts/prepare-source.sh` builds the tree
  with patches 0001–0026 and the publication gate passes.

## Public synchronization

The `v0.4-dev` branch is pushed to `BlackRiver-AI/DeepRiver-Flash-Server` with
the legacy archive, sanitized public files, documentation, reproduction
instructions, benchmark records and this report. Model weights, private
Workspace source, credentials and temporary files are not tracked. The
installed BlackRiver Workspace 6.13.133 and its eight production profiles are
untouched.
