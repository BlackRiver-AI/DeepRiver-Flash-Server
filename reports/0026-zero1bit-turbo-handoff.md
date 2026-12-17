# Campaign V: zero-1-bit Turbo rebuild handoff

Date: 2026-12-17. Branch: `v0.4-dev`.

## Authorization and legacy preservation

The first experimental `DeepSeek-V4.1-Flash-1214-Turbo` checkpoint was deleted
only after preserving its manifest, quantization recipe, calibration/evaluation
results and hardlink verification in `reports/legacy-turbo-20261217/` (raw
archive under `artifacts/v0.4-turbo/legacy-turbo-20261217/`). The old dense
shard was a hardlink to the native shard (device 66306, inode 143146508,
nlink 2, sha256 `573a8674...`). After deleting only the Turbo directory, the
native shard stayed at the same inode with nlink 1 and the identical sha256;
all other checkpoints and BlackRiver Workspace were untouched.

## Build inputs

- Source: `DeepSeek-V4.1-Flash-1214-Native-Lossless` (MXFP4 routed experts,
  MXFP8 dense, BF16 embedding/head, F32 routers), no downloaded weights.
- Recipe: `artifacts/v0.4-turbo/plan-zero1bit-140.json` (139.91 GiB experts,
  IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/MXFP4 only, zero IQ1 types).
- Activation imatrix: `artifacts/v0.4-turbo/activation-imatrix.json` (288
  calibration tokens across 12 prompts, single-token native decode).
- Reuse: existing local mixed checkpoint bytes only where the planned tensor
  type matches; all other tensors are quantized from native MXFP4 with the
  imatrix by `brquant assemble`. Native dense shard hardlinked unchanged;
  external MXFP8 Engram shared unchanged; all 384 experts per layer preserved.

## Validation and measured results

To be filled after the checkpoint build completes: manifest/384-expert checks,
quality comparison (320-token teacher-forced PPL/KL vs Native and Flash),
profile benchmarks with production-sized expert caches (Flash, Native, Turbo),
executed coding tasks, and the decision on experimental status / target 30–40
tok/s.
