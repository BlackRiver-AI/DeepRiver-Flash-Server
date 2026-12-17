# Native-precision backbone (v0.4)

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
| MXFP8 dense decode GEMV (16-row chunks above the decode width) | implemented; needs full-model validation |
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
