# Campaign IV handoff: streaming waves, MXFP8 dense, adaptive DSpark, zero-1-bit Turbo

Date: 2026-12-17.  Workspace 6.13.133 and the eight production-facing profiles
(`flash`, `flash-uncensored`, `high`, `high-uncensored`, `native-256k`,
`native-1m`, `native-uncensored-256k`, `native-uncensored-1m`) are unchanged.

## Implemented in patch `0025-native-streaming-mxfp8-dspark.patch`

1. **MXFP8 dense matrix cores** — `ds41_dense_f16.hip.cpp` decodes GGUF type 43
   (MXFP8: E8M0 scale + 32 E4M3 lanes per block) into the shared FP16 WMMA
   GEMM; `v41_decode.cpp` dispatches type 43 through it for wide passes.  The
   kernel is checked against an independent CPU decode in
   `deepseek41flash_native_gemv_test`; native N=4/8 batch logits equal serial
   logits bit-for-bit.
2. **Sub-expert streaming** — `expert_stream::Store` tags every read task with
   its (expert, piece), publishes `PartsReady(layer, expert, mask)`,
   `DemandDone()` and `DemandFailed()`, and accounts adopted prefetch tasks
   per piece.  The decoder overlap callback launches gate+up waves as pieces
   0/1 land and down rows as piece 2 lands for route batches up to 128 slots
   (`kWaveMaxRows`), with dropped rows zeroed explicitly.
3. **Deterministic stall-time lookahead** — small-batch next-layer router
   lookahead triggers on unguessed cold demand bytes >= 16 MiB
   (`kLookaheadMinBytes`, matching libosmos `FWD_LOOK_MIN_BYTES`); no read
   timing enters the decision.  Large prompt batches keep unconditional
   lookahead.
4. **Adaptive DSpark depth** — new `ds41_v41_logit_margin` kernel computes each
   draft row's top1-top2 finite logit margin; `ds41_dspark_draft_batch` returns
   it alongside the learned confidence; `ExpertStore::ResidentFraction()` is
   exposed to the session policy.  `finish_draft` combines confidence, margin
   and residency into acceptance estimates and scales verification cost by
   cache coldness before choosing width.  Greedy emitted tokens remain
   independent of the width policy.
5. **Expert-cache allocation** — `Store::acquire` reuses the smallest free slot
   of the same or a larger size class before growing a new chunk, so mixed-type
   layers no longer buy a class-sized chunk while a larger slot sits free.
6. **Prefetch isolation/cancellation verification** — tests cover wrong-window
   rejection, cancellation via `Release`, dropped-byte accounting, and
   per-piece readiness inside the overlap callback.

## Validation

- Unit tests: `deepseek41flash_native_gemv_test` (MXFP8 dense + logit margin),
  `deepseek41flash_draft_sampling_test`, `expert_stream_test` (sub-expert
  readiness, prefetch cancel/isolation, larger-class slot reuse).
- Full pipeline: `scripts/prepare-source.sh` rebuilt `build/src` from
  `vendor/gufo` + patches 0001–0025; `BUILD_TESTS=1 scripts/build.sh` passed.
- Backbone agent probe (48-token tool-planning prompt from the calibration
  set, 8 greedy tokens, 32 GiB streaming cache, fresh `bin/gufo` build):

  | backbone | profile semantics | rc | wall | 56 decode steps median | min / max step | first 8 generated ids |
  | --- | --- | ---: | ---: | ---: | ---: | --- |
  | Flash | IQ2_XXS mixed, embedded IQ4_NL Engram | 0 | 25.75 s | 193.3 ms | 95.7 / 580.1 ms | 260, 15255, 4245, 14, 440, 1531, 1257, 51441 |
  | High | IQ2_XXS mixed + external MXFP8 Engram | 0 | 22.32 s | 182.9 ms | 99.8 / 575.3 ms | 3608, 24483, 17, 70360, 23042, 16781, 778, 4105 |
  | Native | native lossless MXFP4/MXFP8 + external MXFP8 Engram, F32 routers | 0 | 42.45 s | 530.2 ms | 304.0 / 1054.4 ms | 3608, 24483, 17, 70360, 23042, 16781, 1205, 1531 |

  The probe ran the same 48-token prompt + 8 generated tokens (56 decoder
  steps, single-token path exercising sub-expert wave streaming and the
  deterministic lookahead threshold). Outputs differ between Flash/High/Native
  as expected from the different Engram tables and backbone weights.
- Live server smoke on `flash-uncensored` (context 4096, compact DSpark and
  AtomicChat LoRA loaded): `benchmarks/verify_features.py` passed
  health/ready/models/chat/stream/reasoning/tools/vision/Anthropic checks
  (9/10); the remaining `cache.reuse` request returned HTTP 400 because its
  long probe prompt exceeds the deliberately small 4096 context.  The server
  stopped cleanly via `stop.sh`.
- `scripts/check-publication.sh`: patch series applies with no rejects,
  `patched-tree.sha256` and `SHA256SUMS` match, Python/shell/JSON checks pass;
  the only failures are pre-existing absolute local paths in tracked
  docs/scripts (`docs/NATIVE.md`, `tools/turbo/README.md`, `scripts/convert-native.sh`,
  `scripts/validate-native-smoke.sh`, `config/deepriver.native*.env`,
  `artifacts/v0.4-turbo/eval-dspark.json`), left untouched here.
- `brquant` disk guard check: rejected the 140 GiB zero-1-bit plan before
  creating any output directory (`need 153.9 GiB, only 150.9 GiB free`).
- `python3 tests/test_tools.py` and `scripts/test-loader.sh` pass.

## Turbo revisit

- Added `DS41_IMATRIX_DUMP` activation calibration to `v41_decode` (squared
  input column sums for routed gate/up and down) and `--imatrix` loading to
  `brquant measure|build|assemble`, passed to `ggml_quantize_chunk`.
- Captured `activation-imatrix.json` over 288 calibration tokens (12 prompts
  x 24 tokens, native single-token decode).
- Added `plan_recipe.py --zero-one-bit --imatrix` (excludes IQ1_S/IQ1_M and
  reports imatrix concentration). Generated `plan-zero1bit-140.json` and
  `recipe-report-zero1bit-140.json`: 139.91 GiB expert budget, types only
  IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/MXFP4, weighted rel. RMSE 0.2251 (uniform
  IQ2_XXS 0.3522), predicted 99.8% hit fraction in the calibration model.
- **No full zero-1-bit checkpoint was written.**  `brquant build/assemble` now
  computes planned expert bytes and refuses to start when the target
  filesystem lacks the plan plus a 10% (min 8 GiB) safety margin.  The guard
  rejected the 140 GiB plan on this volume: 139.9 GiB planned + 14.0 GiB
  safety = 153.9 GiB needed, 150.9 GiB free; no output directory was created
  and no existing model was touched.  Turbo remains experimental CLI-only;
  generate the checkpoint only after authorizing replacement of the existing
  Turbo directory or freeing space.

## Known limits / next steps

- Sub-expert wave launches intentionally cover batches up to 128 route rows;
  larger prefill batches keep the resident-hit overlap and finish miss rows
  after the read phase.
- Native full-context and 1M-token profiles were not re-run end-to-end here;
  the Workspace 6.13.133 installation and its eight profiles were preserved.
- No stable release tag was published; benchmark the zero-1-bit checkpoint on
  a broader agent workload set before promoting Turbo or issuing a new stable
  release.
