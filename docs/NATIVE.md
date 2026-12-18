# Native-precision backbone (v0.4; v0.5 rebase noted)

> **v0.5 note.** The native backbone now runs on upstream Gufo 0.43.0 with the four-patch BlackRiver series (0001–0004). Upstream #2047's `Format<39>`/`routed_f16` MXFP4 kernels replace the custom v0.4 MXFP4 kernels; the native checkpoint was re-validated (load, greedy answers, 256K/1M context, retrieval, LoRA, vision/tools/streaming). Adapters now use upstream request-scoped LoRA (`--lora`, `/lora-adapters`, request `lora` field) instead of the retired custom `DS41_LORA` runtime; the old `DS41_LORA_TRACE`/custom tests below are historical. Current results are in `reports/0028-v05-gufo-043-migration.md` and `docs/VALIDATION.md`.

The v0.4 branch adds a second backbone: the official
`deepseek-ai/DeepSeek-V4.1-Flash-1214` weights, repacked **bit-for-bit** into a
GGUF split with no additional quantization.

| | Mixed checkpoint (v0.3) | Native (v0.4) |
| --- | --- | --- |
| Routed experts | IQ1_M / IQ2_XXS / IQ2_XS | **MXFP4** (E2M1 + E8M0/32) |
| Dense projections | Q5_K / Q8_0 | **MXFP8** (E4M3 + 32×32 E8M0) |
| Token embedding / head | Q5_K | **BF16** |
| Routers / norms | F32 / BF16 | **F32** (kept, not narrowed) |
| Engram | IQ4_NL embedded or MXFP8 external | **MXFP8 external** (shared) |
| Backbone size | 128.89 GiB | ~299 GB |
| Experts | 384 × 40 | 384 × 40 |

"Lossless" means exactly that: the bytes the publisher stored are the bytes
used, with no second rounding. It does **not** mean the mixed checkpoint and the
native backbone produce identical logits — they are different stored
representations of the same trained weights.

## Conversion

The converter is **libosmos v0.31.0**'s `ds4_lossless_gguf.py`, MIT, vendored
unchanged under `tools/convert/` with its notice. It reads bounded ranges from
Hugging Face (no full safetensors download) and writes one dense shard plus
eight expert shards. Each shard is written to `.part` and renamed, so a rerun
skips finished shards and resumes at the next one.

```sh
scripts/convert-native.sh              # all shards
scripts/convert-native.sh --only 1     # dense shard only
scripts/convert-native.sh --only 5,6   # specific expert shards
```

Output defaults to
`/opt/models/DeepSeek-V4.1-Flash-1214-Native-Lossless`
and needs **~300 GB**; the script refuses to start if the filesystem cannot
hold it. The existing Unsloth MXFP8 Engram
(`DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file`, 202,758,032,592 bytes,
type 43, `[256, 768022850]`) is reused, never modified.

After conversion:

```sh
python3 tools/native_manifest.py \
  --dir  ".../DeepSeek-V4.1-Flash-1214-Native-Lossless" \
  --engram ".../DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file" --hash
```

The manifest records every shard's size and SHA-256, the tensor inventory, the
Engram identity, and fails on any shape/type that does not match the lossless
layout (40 layers, 384 experts, MXFP4 experts, MXFP8 dense, BF16 embed/head).

## Runtime support in this branch

| Piece | State |
| --- | --- |
| GGUF type table, row/offset math, loader acceptance | implemented |
| MXFP4 routed-expert decode GEMV (single and grouped, streamed tables) | implemented; needs full-model validation |
| MXFP8 dense matrix-core path (type 43, wide prefill) | implemented in patch 0025; unit-tested against CPU decode, native N=4/8 batch equals serial bit-for-bit |
| BF16 embedding/head | uses the existing BF16 paths |
| F32 routers | `DS41_F32_ROUTERS=1` keeps them; no BF16 narrowing |
| MXFP4 batched prefill kernel | not implemented; native prompts run through the 16-row grouped kernel (`DS41_PREFILL_BATCH=16`), correct but slow |
| Native adapter equivalence | **not validated**; `native-uncensored` stays unavailable |

Because the batched MXFP4 prefill kernel is missing, a native profile caps the
prefill pass at 8 rows; that path is correct but far below the mixed checkpoint's
prefill rate. Until the capability file says otherwise, the native profiles are
listed by `./start.sh --list-profiles` with **NO** and an explicit reason. They
refuse to start rather than fall back to the mixed checkpoint. The capability
file `config/native-capabilities.json` is the single switch used by the
launcher; do not set it to true until the full-model checks in
`docs/VALIDATION.md` pass.

## Using a native profile once available

```sh
./start.sh --list-profiles
./start.sh --profile native --wait
```

The profile selects the native backbone, the external MXFP8 Engram, F32
routers, and the same 1M context, DSpark, vision, tools and prompt cache as the
mixed profiles. Cache identity includes the backbone manifest, Engram hash,
adapter hash and strength, so a cache from the mixed checkpoint is never
restored into a native session.

## Storage and rollback

* Native backbone: ~299 GB (9 shards).
* Engram: 202.76 GB, shared with the `high` profiles.
* Mixed checkpoint: untouched.
* Delete the native directory to reclaim ~299 GB; the four v0.3 profiles keep
  working and `v0.3.2` remains the rollback tag.

## First native validation (2026-12-17)

The lossless backbone (9 shards, 278.46 GiB, 1042 tensors) loaded with the
external MXFP8 Engram and answered a greedy prompt correctly:

```
text: Paris   finish: stop
prefill_ms 8257.7 for 17 prompt tokens, decode_ms 658.3 for 1 token
expert cache 32.00 GiB safe: 32.4% route hits, 1736 MiB read/token
```

A maximum-cache run (97.49 GiB granted, 32K context) measured:

```
request 1: 2.79 tok/s decode, prefill 4597.9 ms for 16 tokens
request 2: 3.89 tok/s decode (16 prompt tokens cached, prefill 0 ms)
expert cache: 83.5% route hits, 722.83 MiB read/token, 294 ms host wait/token
```

Correctness is established; performance is not. Native decode is limited by
the MXFP4 GEMV and by streaming 723 MiB/token through a 36% resident expert set,
and native prefill by the 16-row grouped passes. A batched MXFP4 prefill kernel
and a faster MXFP4 GEMV are the next performance work, not a correctness
prerequisite.

### Native DSpark: negative result (2026-12-17)

With the same 32K native profile and a maximum cache:

| | decode tok/s | cache | read/token | host wait |
|---|---:|---:|---:|---:|
| DSpark off | **3.89** | 97.49 GiB | 722.83 MiB | 294 ms |
| DSpark on | 3.32 | 87.77 GiB | 625.47 MiB | 218 ms |

Speculation lowers storage traffic but the 7.87 GiB drafter removes cache
residency and each five-row verification runs on the slower MXFP4 GEMV, so it
loses. Native DSpark stays off in `config/deepriver.native-perf.env` until a
faster MXFP4 GEMV and the batched prefill kernel exist. This does **not** affect
the mixed checkpoint, where DSpark remains a measured large win.

## v0.4 campaign II measurements (2026-12-17)

### Kernel improvement: branchless E2M1 (patch 0023)

Synthetic MXFP4 expert GEMV, bit-exact throughout:

| shape | before | after | gain |
|---|---:|---:|---:|
| gate/up, 1 row | 54.5 GB/s | **266.3 GB/s** | 4.9x |
| down, 1 row | 60.3 GB/s | **217.4 GB/s** | 3.6x |
| grouped, 3-5 rows | 28-57 GB/s | **179-256 GB/s** | 4-7x |

Native 16-token prefill fell from 4597.9 ms to 1736.0 ms (2.65x).

### Decode is a storage-traffic wall

| Native 32K, max cache | decode | route hits | read/token | host wait |
|---|---:|---:|---:|---:|
| 43 tokens, warm | 3.89 tok/s | 83.5% | 722.83 MiB | 294 ms |
| 256 tokens, warm | **4.19 tok/s** | 87.7% | 557.34 MiB | 257.5 ms |
| 43 tokens, DSpark on | 1.94 tok/s | 83.5% | 732.55 MiB | 409 ms |

12 tok/s at the measured 3.28 GB/s aggregate needs <=273 MiB/token. The best
measured workload is 557 MiB; its ceiling is ~5.9 tok/s before compute. DSpark
does not amortise reads here (rejected drafts still route experts, and the
drafter costs ~10 GiB of cache), so native keeps it off. The remaining levers
are admission/reuse policy (hit rate) and expert read granularity, not kernels.

### DSpark drafter assessment

`mrsirg97-rgb/osmos-evo-1214/dspark-iq2xs` is a 4.68 GB flat `dspark.bin` plus
`dspark.json` (1224 tensors, IQ2_XS experts, Q8_0 dense, 3 layers, targets
37/38/39). It is not GGUF; `tools/convert/dspark_bin_to_gguf.py` maps its mtp.*
names and shapes to DeepRiver's dflash layout (validated on a synthetic pair).
It was not integrated: native speculation is already traffic-negative here, and
the 3.2 GiB saved adds only ~3% cache. The existing 7.87 GiB drafter stays.


## v0.4 campaign III (2026-12-17): wide prefill, compact DSpark, native feature validation

### What libosmos v0.31.0 actually measured

Reading `libosmos` `README.md`, `CHANGELOG.md`, `docs/STRIX-HALO.md`, `tools/serve/session_bench.py` and `src/ds4/hip_ds4_*.c` resolves the apparent 12 tok/s / 500 tok/s gap:

* The **12.1-12.5 tok/s** headline is `rig-resume-oneshot.v2`: an **8-turn x 256-token** resumed agent session, greedy or sampled, with the **4.68 GB IQ2_XS DSpark** drafter, deterministic `guess=ON` prefetch (`6,376 / 10,044` guessed hits) and their `109.85 GiB` pool. The underlying raw-streamed native figure in `STRIX-HALO.md` is **~61.7 tok/s prompt prefill** (`10,240` tokens in `166 s`).
* The **528.9 tok/s "prefill"** figure is the **median incremental prefill across the 8 turns** (with prefix reuse), while the first turn is reported separately as **`162.3 tok/s` cold for 6,117 tokens**. It is not a cold ~500 tok/s full-prompt rate.
* Why their numbers were higher than ours: (1) our previous native profile capped prefill at 16 rows and had no MXFP4 wide kernel, so long prompts re-read expert weights in 16-token batches; (2) their prefill headline is incremental on a warm session; (3) our NVMe measures 2.4 GB/s single-stream and 3.2 GB/s aggregate over 16 streams; (4) their cache pool is ~110 GiB and their drafter is 4.68 GB, versus our previous 97 GiB cache and 7.87 GiB drafter.

### Wide MXFP4 prefill (patch 0024)

`Format<39>` was added to the FP16 matrix-core `routed_f16` kernel and dispatched for type 39. Native prompts longer than the grouped decode width now use up to 2,048-token prefill batches (`DS41_PREFILL_BATCH` default restored to 2048) instead of 16-row grouped GEMV passes.

| check | result |
|---|---|
| Greedy "capital of France" | `Paris` |
| Greedy "2+2" | `4` |
| 2,355-token unique prompt, 64 GiB expert cache, greedily answering DONE | **25,773 ms = 91.4 tok/s**, finish `stop`, content `DONE` |
| Expert stats on that prompt | 37.0% route hits, 37.73 MiB read/token, 10.45 ms host wait/token, 50.8% prefetched |
| Previous 16-row path | 16 tokens / 1,736 ms = 9.2 tok/s equivalent; 2,355 tokens would take >148 batches with cache churn |

The bounded-replay architecture (`ROCM.md`) explains the remaining ceiling: encoder layers 0-19 run over every prompt token (20 x 384 experts ~135 GiB touched cold), while decoder layers 20-39 replay only the last 140 positions. At the measured 3.2 GB/s aggregate NVMe and ~37% cached routes, a 6,117-token cold prefill therefore lands around the low hundreds of tok/s, not 500; libosmos's 162 tok/s cold T1 is in the same regime on a faster drive / larger cache.

### MXFP8 dense matrix cores and sub-expert streaming (patch 0025)

`Format<43>` (MXFP8, E4M3 values with E8M0 scales) joined the FP16 matrix-core
`ds41_dense_f16` GEMM, so native prefill no longer falls back to 16-row MXFP8
GEMV chunks. The kernel decodes scale and E4M3 lanes into the exact FP16
weights and is checked against the CPU reference in `native_gemv_test`.

The expert store now publishes per-piece readiness (`PartsReady`,
`DemandDone`, `DemandFailed`) and the decoder overlap callback launches
gate+up waves as pieces 0/1 land, then down rows as piece 2 lands (route
batches up to 128 slots). Small-batch next-layer lookahead is gated by a
deterministic 8 MiB cold-demand threshold, and DSpark depth combines learned
confidence, logit margin and target cache residency.

### Compact IQ2_XS DSpark drafter

`mrsirg97-rgb/osmos-evo-1214` revision `b10d2d0c...`, path `dspark-iq2xs/` (`dspark.bin` 4,676,398,848 B, `dspark.json` 98,052 B) was downloaded and converted with `tools/convert/dspark_bin_to_gguf.py`. The first converter attempt exposed two bugs, both fixed and covered by `tests/test_tools.py`:

* the writer added each tensor offset on top of the current file position (creating a 93 GB sparse file instead of 4.68 GB);
* libosmos stores 128 experts as 128 separate tensors and names shared tensors under `mtp.0.*`, whereas DeepRiver binds one fused 3-D expert tensor per layer (`blk.N.ffn_{gate,up,down}_exps.weight`, `[cols, rows, 128]`) plus top-level `fc.weight`, `enc.output_norm.weight`, `output_norm.weight`, `markov_w1/w2`, `conf_proj`.

Converted output: 81 tensors, 4.68 GB, 9 fused IQ2_XS expert tensors + 25 Q8_0 dense + 45 F32 + 2 BF16 Markov heads. The engine loads it at **4.31 GiB resident** (existing drafter: 7.87 GiB).

Same 32K context, 80 GiB explicit expert cache, greedy, two 64-token prompts, all three drafter configurations produce **byte-identical output** (`artifacts/v0.4-native/dspark-bench.json`):

| drafter | ocean 64 tok | code 64 tok | acceptance (ocean/code) | resident |
|---|---:|---:|---:|---:|
| off | 25.82 s (2.48 tok/s) | 18.34 s (3.49 tok/s) | - | - |
| compact IQ2_XS | **20.88 s (3.07 tok/s)** | **12.80 s (5.00 tok/s)** | 70.4% / 80.0% | 4.31 GiB |
| old 7.87 GiB | 18.22 s (3.51 tok/s) | 13.91 s (4.60 tok/s) | 63.8% / 75.0% | 7.87 GiB |

Compact DSpark is +23%/+43% over no DSpark and uses half the memory; the old drafter is slightly faster on one prompt and slightly slower on the other. Correctness is exact: all three outputs hash-identical, and earlier at 64 GiB cache compact = serial on the same prompt.

### Native feature validation

* **Adapter / Native-Uncensored** — `deepseek41flash_lora_adapter_test` and `lora_runtime_test` pass against the native base: 122 pairs (rank 1, alpha 1.0; attn 40, routed down 40, shared down 40, Engram 2), 438 MiB device. Starting `--profile native-uncensored` with `DS41_LORA_TRACE=2` logs all **122 distinct sites executed** (40/40/40/2 layers) on one request; greedy text returns `Paris`. `config/native-capabilities.json` now has `adapter: true`.
* **Vision** — native-uncensored with `VISION_ENABLED=1` accepts an image request (`prompt_tokens=196`) and answers `Blue` correctly; the projector path is unchanged by the MXFP4/MXFP8 backbone.
* **Workspace** — `DeepRiverRuntimeManager.profiles()` now reports `native`, `native-uncensored` and `turbo` available (after the local overlay fix), and `residentEstimate()` returns their resolved resident requirement (~115.6 GiB at 32K / unset explicit cache).
* **Long context** — native loaded with `--context 1048576` (KV 1.14 GiB at 32K cache math / 64 GiB expert cache), and answered a **10,348-token** depth-needle prompt correctly (`cobalt-orchid-47`), cold prefill **80,366 ms = 128.7 tok/s** at 64 GiB cache, 2.6 s decode. This is the same order as libosmos's cold T1 162 tok/s and confirms the 528.9 tok/s figure was incremental rather than cold full-prompt.

Native DSpark keeps the compact drafter optional; `config/deepriver.native-perf.env` remains DSpark-off for a portable best default, and `config/deepriver.native-dspark.env` enables DSpark when `DSPARK_MODEL` points at the compact GGUF.

The 8-turn x 256-token loop is scripted in `benchmarks/native_repro.py` (cold
T1 prompt, prefix-reused turns, speculative acceptance, /proc read_bytes and
server cache counters). This campaign ran the cold 10,348-token prefill and
the 64/128-token compact-DSpark decode/acceptance measurements rather than the
full 8x256 loop; the source-level measurement analysis above is what settles
the cold-vs-incremental prefill discrepancy.

## Workspace Native profiles (2026-12-17)

The Workspace exposes four fixed-context native configurations on the shared
lossless backbone and external MXFP8 Engram:

| profile id | served name | context | adapter | drafter |
|---|---|---:|---|---|
| `native-256k` | DeepRiver-V4.1-Flash-Native — 256K | 262,144 | none | compact IQ2_XS DSpark |
| `native-1m` | DeepRiver-V4.1-Flash-Native — 1M | 1,048,576 | none | compact IQ2_XS DSpark |
| `native-uncensored-256k` | DeepRiver-V4.1-Flash-Native-Uncensored — 256K | 262,144 | AtomicChat LoRA | compact IQ2_XS DSpark |
| `native-uncensored-1m` | DeepRiver-V4.1-Flash-Native-Uncensored — 1M | 1,048,576 | AtomicChat LoRA | compact IQ2_XS DSpark |

`start.sh --profile` enforces the declared context exactly (a mismatching
`--context` is rejected), resolves the compact DSpark GGUF through
`NATIVE_DSPARK_MODEL` (derived from the checkpoint layout when unset), and
applies the adapter only to the Uncensored profiles. Expert cache is still
calculated by preflight from live memory and the selected context; Workspace
managed launches use the admission-aware `workspace` memory profile (12% RAM
headroom) so RuntimeAdmission admits the launch. Each configuration passed a
managed startup/streaming/reasoning/tool/vision smoke test at its exact declared
context (no full-length-context claim). The legacy `native` and
`native-uncensored` profiles remain available and also use the compact drafter.
`turbo` is marked experimental and is shown in Workspace 6.13.135 under an explicit Experimental group and warning.
