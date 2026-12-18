# DeepRiver-V4.1-Flash-Turbo — hardware-aware quantization

> **v0.5 note.** Turbo was re-measured on upstream Gufo 0.43.0 with the four-patch BlackRiver series; the checkpoint is unchanged (all 384 experts, zero-1-bit plan, activation imatrix, hardlinked native dense shard). v0.5 results and the experimental status are in `reports/0028-v05-gufo-043-migration.md` and `docs/VALIDATION.md`.

Turbo is a **candidate** profile for the Strix Halo 128 GB reference machine.
It keeps the lossless native backbone's dense weights, routers, norms,
embedding and head (the native MXFP8/BF16/F32 shard is hardlinked unchanged),
keeps the shared MXFP8 Engram table untouched, and mixes routed-expert
precision across layers and projections while preserving **all 384 experts of
every layer**. The production profiles and the original native checkpoint are
unchanged.

```sh
./start.sh --profile turbo --config config/deepriver.native-perf.env \
  --context 32768
```

The candidate is described by `turbo-manifest.json` beside its shards. Its
dense shard is the native lossless shard (same inode), so the high-precision
sensitive tensors are bit-identical to the native reference.

## 1. Tooling

### `tools/turbo/brquant.cpp`

A standalone C++ quantizer that reads the lossless native MXFP4 expert shards,
decodes each expert with ggml's reference decoders, quantizes with
llama.cpp's ggml quantizers (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
`IQ3_XXS`, `MXFP4`), and writes GGUF expert tensors in the layout DeepRiver's
engine binds (`[cols, rows, 384]`, one type per tensor; gate/up share one type
per layer, down can differ). It uses 256-value blocks and an activation-based
importance matrix captured from calibration decode (or a uniform vector when no
imatrix is supplied).

Subcommands:

- `measure` — staged search. For representative layers/projections and candidate
  types, quantizes sampled experts from the native reference, dequantizes and
  records relative reconstruction RMSE, bytes/expert and quantize time. With
  `--imatrix` the quantizer weights error by captured activation importance.
- `build` — complete requantization from native MXFP4 using a `plan.json`
  (`brquant build --source ... --plan ...`), optional `--imatrix`.
- `assemble` — writes a complete 9-shard Turbo split from a plan. For each
  tensor it copies the existing pre-quantized bytes when a reference mixed
  checkpoint already stores the planned type (avoiding a duplicate
  quantization pass), copies native MXFP4 bytes when the plan keeps MXFP4, and
  otherwise requantizes from native MXFP4 with `brquant` (and `--imatrix` when
  supplied). Every source decision is recorded in `turbo-manifest.json` under
  `tensor_sources`.
- `build` and `assemble` check free disk space before creating output: the
  planned expert shards plus a 10% (minimum 8 GiB) safety margin must fit;
  otherwise they exit without writing or deleting anything.

### `tools/turbo/plan_recipe.py`

Combines the three independent signals (plus optional activation-imatrix
concentration statistics in the report) into one `(gate_up, down)` precision
pair per layer (the grain the engine supports; per-expert mixed types within one
tensor are not a GGUF layout the engine accepts) and writes `plan.json` plus a
comparison/sweep report:

1. **Numerical sensitivity against the native reference** —
   activation-weighted reconstruction RMSE measured by `brquant measure`
   (stage 1, four representative layers × all candidate types × four experts)
   multiplied by a hidden-state sensitivity weight measured on native with
   `ds41_load_probe` single-token decode (16 calibration tokens; layer residual
   RMS² normalised to mean 1). The hidden-state energy spans ~37× from layer 0
   to layer 39; weight-only error spans only ~1% across depth, so the
   activation-energy weight is what allocates precision by depth.
2. **Expert activation frequency on representative workloads** —
   `tools/turbo/calibration_prompts.json` covers software engineering,
   mathematics, tool calling, Blender scripting, multilingual and long-context
   agent tasks. One native `DS41_EXPERT_TRACE` run (three concatenated groups,
   1,043 prompt tokens, 175,560 routed uses) yields per-layer/per-expert counts
   via `trace_histogram.py` and a `DS41_EXPERT_HISTOGRAM_V1` cache seeding
   sidecar. The frequency table weights reconstruction errors and drives the
   cache-residency simulation (top experts filled first, route-weighted hit
   fraction, MiB read/token, SSD latency).
3. **Actual kernel and memory cost on gfx1151** —
   `ds41_gemv_bench` measured decode bandwidth (6 experts, widths 1–16):
   IQ1_S 140 GB/s, IQ1_M 140 GB/s, IQ2_XXS 162 GB/s, IQ2_XS 165 GB/s,
   IQ2_S 160 GB/s, IQ3_XXS 198 GB/s, MXFP4 240 GB/s (from the branchless E2M1
   benchmark). `ds41_f16_bench --tokens 2048` measured the FP16 matrix-core
   prefill path for every candidate at 33.4–37.0 ms for gate+up and
   17.2–19.5 ms for down (per 384 experts, 2048 tokens). Byte costs are
   exact (50/56/66/74/82/98/136 bytes per 256 values).

## 2. Stage 1 — representative-layer search

`artifacts/v0.4-turbo/measure-stage1.json` (layers 0, 13, 26, 39; 4 experts
each; all seven types, 84 tensor rows):

| type | bytes / 256 | rel. RMSE (native MXFP4 ref) | err²/byte (relative) | gfx1151 decode |
|---|---:|---:|---:|---:|
| IQ1_S | 50 | 0.491 | 4.84e-3 | 140 GB/s |
| IQ1_M | 56 | 0.456 | 3.73e-3 | 140 GB/s |
| IQ2_XXS | 66 | 0.352 | 1.89e-3 | 162 GB/s |
| IQ2_XS | 74 | 0.308 | 1.29e-3 | 165 GB/s |
| IQ2_S | 82 | 0.263 | 8.44e-4 | 160 GB/s |
| IQ3_XXS (down only in engine) | 98 | 0.188 | 3.60e-4 | 198 GB/s |
| MXFP4 (native) | 136 | 0 | 0 | 240 GB/s |

The relative error is almost constant across layers (<1% variation), so a
pure weight-error metric gives no depth preference. The hidden-state
energy signal does: early encoder layers are cheap to perturb while late
decoder layers dominate the residual. Full uniform plans and the chosen
`plan-120.json` at a 120 GiB expert budget (80 GiB assumed cache):

| recipe | experts GiB | weighted rel. RMSE | simulated hits | read MiB/tok | compute ms/tok |
|---|---:|---:|---:|---:|---:|
| uniform IQ1_S | 98.88 | 0.491 | 100.0% | 0.0 | 11.85 |
| uniform IQ1_M | 110.74 | 0.456 | 100.0% | 0.0 | 13.27 |
| uniform IQ2_XXS | 130.52 | 0.352 | 99.1% | 0.1 | 13.52 |
| uniform IQ2_XXS/IQ3_XXS | 151.61 | 0.282 | 97.6% | 0.2 | 14.48 |
| uniform MXFP4 | 268.95 | 0 | 87.5% | 2.2 | 18.80 |
| chosen plan-120 | 119.97 | 0.247 | 99.8% | 0.0 | 13.13 |

`plan-120.json` puts IQ1_S on early low-energy layers, IQ2_XXS/IQ2_S on
layers 28–38, IQ3_XXS on later downs and lossless MXFP4 on layer 39. The
predicted cache hit fraction is optimistic (it assumes the calibration
distribution holds), so it is a planning metric, not a benchmark promise.

## 3. Complete candidate checkpoint

A full requantization of all 46,080 expert-projection units (543 billion
values) with ggml's CPU quantizers measured ~15.4 effective cores and ~3.3
CPU-s per sampled expert-projection unit in stage 1 (336 samples, 1,105 CPU-s
over 72 s); a complete pure `brquant build` is a tens-of-CPU-hours offline job
(~40 CPU-hours before SMT scaling). To deliver a complete, immediately testable
candidate in this campaign while avoiding unnecessary duplicate artifacts, the
shipped Turbo candidate was assembled with `brquant assemble` from:

- **Dense shard 1**: native lossless shard hardlinked unchanged (MXFP8 dense,
  BF16 embedding/head, F32 routers/norms), preserving the high-precision
  sensitive dense tensors.
- **Routed experts** (all 384 experts of every layer):
  - the existing GSQ-RCO mixed checkpoint's pre-quantized expert bytes
    (IQ1_M / IQ2_XXS / IQ2_XS) for the 115 tensors whose planned type matches
    (byte-identical copies, avoiding a duplicate quantization pass);
  - **layer 39 gate/up/down -> native MXFP4** (lossless copy from the native
    reference shard: highest hidden-state sensitivity layer, +3.07 GiB);
  - **layer 38 down -> IQ3_XXS** (quantized from native MXFP4 by `brquant`,
    384 experts, +0.53 GiB; nominal measured error 0.188 vs 0.309/0.352 for
    IQ2_XS/IQ2_XXS).
- **Sidecar**: `<first-shard>.expert-histogram` from the native calibration
  trace.

Total candidate routed experts: **126.59 GiB**; 136.11 GiB total backbone +
hardlinked native dense shard; all 384 experts preserved. `turbo-manifest.json`
records `native-copy` (3 tensors), `brquant` (1 tensor), and `mixed-copy` (116
tensors). The full pure-brquant plan is reproducible with `brquant build --source
NATIVE-LOSSLESS --out DIR --plan artifacts/v0.4-turbo/plan-120.json`.

The engine binds one tensor type per layer projection (gate/up share a type,
down may differ); per-expert mixed types inside a single GGUF tensor are not a
layout the current engine accepts. That is the granularity limit of this
candidate and a documented future extension.

## 4. Evaluation

Teacher-forced logits on 320 tokens of held-out technical text
(`artifacts/v0.4-turbo/logits-compare.txt`; `ds41_load_probe --decode IDS
--batch`, same external MXFP8 Engram and F32 routers for all runs):

| run | PPL | dNLL vs native | KL mean | KL p99 | top-1 vs native |
|---|---:|---:|---:|---:|---:|
| native (lossless reference) | 7.947 | - | - | - | - |
| mixed GSQ-RCO baseline (IQ1_M/IQ2 experts, mixed dense) | 8.307 | +0.044 ± 0.042 | 0.239 | 2.19 | 80.9% |
| Turbo candidate (native dense, mixed experts) | 8.703 | +0.091 ± 0.049 | 0.256 | 2.19 | 79.3% |

The Turbo-vs-native NLL difference is 0.091 ± 0.049 nats on 320 tokens; the
Turbo-vs-mixed difference is 0.047 nats (~1 s.e.). Routing changes caused by
the higher-precision native dense shard make the difference noisier than a
same-routing comparison; the distribution shift is real but small-ish, not a
claim of equivalence. The coding tasks are a small executed check
(`palindrome` 5/5, `merge-intervals` 0/4 because the test's strict
list-vs-tuple assertion failed on the model's answer, `max-subarray` 4/4),
9/13 for both native and Turbo: the instrument separates gross breakage, not
subtle model quality.

Executed coding tasks (`benchmarks/turbo_eval.py`, `tools/turbo/coding_tasks.json`):
palindrome 5/5 assertions, max-subarray 4/4, merge-intervals 0/4 because the
strict list-vs-tuple assertion rejected the model's answer — **9/13 for both
native and the final Turbo candidate** (`artifacts/v0.4-turbo/coding-eval-native.json`,
`coding-eval-turbo-final.json`). This check detects gross regressions, not
subtle quality differences.

Speed (32K context, greedy, compact IQ2_XS DSpark, 92 GiB explicit expert
cache, calibration histogram sidecar): Turbo measured **12.47 tok/s** on a
128-token ocean listing (10.26 s decode, 78.4% draft acceptance) and **11.91
tok/s** on a 64-token coding answer (5.37 s decode, 85.5% acceptance),
95.6% route hits, 84.0 MiB read/token, 51.6 ms host wait/token, 13.1 GiB
prefetched. At 80 GiB cache without the sidecar it measured 7.5 tok/s
(no DSpark) and with compact DSpark 9.3 tok/s; the mixed baseline at the same
80 GiB cache measured 12.8 tok/s (no DSpark) and 15-18 tok/s (compact DSpark).
**The 40+ tok/s target was not reached**, and 60 tok/s is far out of reach on
this candidate. Measured limits: (1) cache misses still read ~80-90 MiB/token
and add ~50 ms/token host wait because the calibration ranking covers the
calibration prompts but not an unseen factual prompt's hot experts; (2) the
native MXFP8 dense projections have no dedicated FP16/matrix-core GEMM and use
chunked `ds41_v41_gemv` (slower than the mixed checkpoint's FP16 dense path;
the native dense shard was preserved for quality); (3) DSpark verification
adds compute on top of both. Reaching 40+ tok/s requires a near-fully-resident
expert set (~99.5%+ route hits), a dense MXFP8 GEMM, and a workload-general
expert ranking — not merely changing quantization types.

## 5. Zero-1-bit recipe and activation imatrix (campaign IV)

The original Turbo candidate used IQ1_S/IQ1_M on early layers. The revisited
pipeline keeps the same native dense backbone and all 384 experts per layer,
but supports a **zero-1-bit** recipe restricted to IQ2_XXS/IQ2_XS/IQ2_S/
IQ3_XXS/MXFP4, and an **activation-based importance matrix**:

- `ds41` can dump per-layer column importance from calibration decode with
  `DS41_IMATRIX_DUMP=/path/imatrix.json` (squared input activations for routed
  gate/up and routed SwiGLU columns for down, single-token decode).
- `brquant measure|build|assemble --imatrix imatrix.json` normalises each
  layer's importance row to mean 1 and passes it to `ggml_quantize_chunk`, so
  quantization error is weighted by activation importance instead of uniform.
- `plan_recipe.py --zero-one-bit --imatrix ...` excludes IQ1 types and records
  imatrix concentration statistics in its report.

Generated from 288 calibration tokens (12 prompts, 24 tokens each) and the
stage-1 measurements: `artifacts/v0.4-turbo/activation-imatrix.json`,
`plan-zero1bit-140.json` and `recipe-report-zero1bit-140.json`. The chosen
140 GiB recipe uses only IQ2_S/IQ2_XS/IQ2_XXS/IQ3_XXS/MXFP4 (139.91 GiB
experts, predicted 99.8% hit rate in the calibration model; rel. RMSE 0.2251
vs 0.3522 for uniform IQ2_XXS). The 140 GiB expert set plus the native dense
shard could not fit safely beside the old 152 GiB-free volume without deleting
existing models, so campaign IV stopped after the recipe/report and disk guard.
Campaign V then received explicit authorization to delete only the legacy
Turbo checkpoint; the rebuild is recorded in section 7 below.

## 6. Legacy candidate archive

The first experimental Turbo checkpoint was deleted on 2026-12-17 with explicit
authorization to make room for the zero-1-bit rebuild. Its manifest,
quantization recipe, evaluation results and the native-dense-shard hardlink
verification are preserved in `reports/legacy-turbo-20261217/`:
`turbo-manifest.json`, `plan-delta.json`, `plan-120.json`,
`recipe-report-120.json`, `eval-turbo-92gib.json`, `eval-dspark.json`,
`coding-eval-turbo-final.json`, `logits-compare.txt`, `hardlink-before.txt` and
`hardlink-after-delete.txt`. Deleting the Turbo directory changed the native
dense shard's link count from 2 to 1 while its inode and sha256 stayed
identical; all other checkpoints and BlackRiver Workspace were untouched.

## 7. Rebuilt zero-1-bit checkpoint (campaign V)

After preserving the legacy archive in `reports/legacy-turbo-20261217/` and
verifying the native dense hardlink (same inode/sha256, nlink 2→1) the old
Turbo directory was deleted and rebuilt from the native checkpoint with
`plan-zero1bit-140.json` + `activation-imatrix.json`:

- **Checkpoint:** 9 shards, 150.23 GB expert shards = 139.91 GiB, total
  149.42 GiB including the hardlinked native dense shard; external MXFP8
  Engram shared unchanged; 120 expert tensors / 40 layers, **all 384 experts
  per layer**, types only `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `MXFP4`
  (zero IQ1). Tensor sources: 80 `brquant` (native + imatrix), 37
  `mixed-copy`, 3 `native-copy`. `turbo-manifest.json` records the recipe,
  imatrix SHA-256 and source counts; the calibration histogram sidecar is
  copied beside shard 1.
- **Quality (320 held-out tokens, Native reference):** Native PPL 7.763;
  Flash/High 8.307 (dNLL +0.0678 ± 0.0388, KL mean 0.239, top-1 80.3%);
  rebuilt Turbo **8.556** (dNLL +0.0973 ± 0.0828, KL mean 0.210, p99 2.06,
  top-1 83.7%), improving on legacy Turbo 8.703 / KL 0.256 / top-1 79.3%.
  Executed coding tasks: 9/13 for Flash, Native and Turbo.
- **Sustained performance (performance power profile, 32,768 context, one
  session, production caches ~92 GiB, greedy, 128 tokens, median of 3):**

  | workload | Flash | Native | Turbo |
  | --- | ---: | ---: | ---: |
  | code | 30.82 | 10.42 | 23.25 |
  | reasoning | 31.79 | 8.81 | 18.11 |
  | ocean-128 | 24.06 | 6.07 | 16.94 |
  | prose | 20.43 | 6.15 | 14.76 |
  | 4-turn agent | 13.93 | 3.96 | 9.24 |
  | 4K cold prefill | 809.7 | 206.6 | 484.3 |

  Raw records are tracked in `benchmarks/data/20261217-campaign-v-*.json`.
- **Campaign V engine changes (patch 0026):** exact bit-built E4M3 decode and
  nine-word coalesced loads in the MXFP8 dense GEMV (unit test passes; dense
  GEMV 1.4–1.8× faster; Native code decode 7.75→10.42 tok/s, Turbo
  14.64→23.25 tok/s), deterministic lookahead threshold retuned from 16 MiB
  to 8 MiB so one cold compressed expert triggers next-layer lookahead, and
  gentler margin/residency/cost coefficients in adaptive DSpark so learned
  drafting stays active on Native/Turbo. Greedy outputs are unchanged by the
  width policy.
- **Status:** Turbo remains **experimental** and CLI-only. It improved from
  12.5 to 23.3 tok/s (code) but did not reach the 30–40 tok/s target; with
  65.7% of the 139.91 GiB experts resident in a ~92 GiB production cache,
  expert miss reads and host wait remain the binding limit.
