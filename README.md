# BlackRiver DeepRiver Flash Server

## One laptop. One million tokens. Every expert.

A local, OpenAI-compatible inference server that runs the complete DeepSeek V4.1 Flash 1214 checkpoint — all 384 routed experts in 40 layers, a 1,048,576-token context and a 103.00 GiB SSD-backed Engram table — on a single 128 GB AMD Strix Halo machine.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3](https://img.shields.io/badge/python-3-3776AB)](https://www.python.org/)
[![ROCm 7.15](https://img.shields.io/badge/ROCm-7.15-ED1C24)](https://rocm.docs.amd.com/)
[![gfx1151](https://img.shields.io/badge/GPU-gfx1151-1F6FEB)](#hardware-measured)
[![Model](https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214-4B32C3)](#model-configuration)
[![Version](https://img.shields.io/badge/version-v0.5.0-success)](#status)

DeepRiver is not a new inference engine. It is the upstream Gufo engine at a pinned commit, a four-patch series on Gufo 0.43.0 that makes that engine load and serve this exact checkpoint (and its lossless native backbone) correctly, a custom quantization and streaming toolchain, and the operational tooling needed to run it reproducibly on one machine. The HIP kernels, the model architecture, the DSpark drafter algorithm, the vision tower and the model weights are upstream and third-party work; the patch series, the launcher, the preflight/budget/bench tooling and the validation and benchmark campaigns are BlackRiver's.

---

## Table of contents

1. [Project overview](#project-overview)
2. [Status](#status)
3. [Hardware (measured)](#hardware-measured)
4. [Model configuration](#model-configuration)
5. [Architecture](#architecture)
6. [Performance](#performance)
7. [Installation and quick start](#installation-and-quick-start)
8. [API usage](#api-usage)
9. [OpenCode integration](#opencode-integration)
10. [Engineering improvements](#engineering-improvements)
11. [Repository layout](#repository-layout)
12. [Credits and licensing](#credits-and-licensing)
13. [Citation](#citation)

---

## Project overview

The 1214 checkpoint does not fit in memory, and no configuration makes it fit. Its seven GGUF shards occupy 232 GiB (249 GB) on disk. Inside them, the backbone alone is 128.89 GiB across 1042 tensors, of which 123.00 GiB are routed expert weights. The Engram table adds 103.00 GiB. On a machine that reports 114,688 MiB of usable device memory out of 128 GB of unified RAM, the arithmetic closes immediately: dense weights (5.88 GiB) plus routed experts (123.00 GiB) already exceed the usable pool before a single KV page, prefill workspace, drafter or image tower is allocated.

DeepRiver therefore treats the checkpoint as three storage classes: device-resident (dense weights, shared experts, routers, attention, Engram gates, FP4 KV and prefill scratch, ~19.03 GiB estimated), host-mapped and read-only (the token embedding, one row dequantized per token, and Engram table rows), and streamed (routed expert gate/up/down for all 40 layers through an 89.3 GiB cache over NVMe).

Four mechanisms carry the difference:

1. **Expert streaming with a bounded cache.** All 384 experts in all 40 layers are streamed; the cache holds what fits, seeded and then maintained by a class-LRU policy with router-predicted prefetch of the next layer. Measured cache: 95,907,853,231 B = 89.3 GiB. The seed reported 11,124 of 11,161 experts cached (99.7%) from 88.96 GiB in 79.51 s (map 61.64 s, read 17.87 s).
2. **SSD-backed Engram.** The 103.00 GiB IQ4_NL table is never uploaded. Each token hashes 4-grams into 48 rows of 256 values (144 bytes per row), read with positioned reads, decoded on the host, and uploaded in batches for layers 1 and 14.
3. **DSpark speculative decoding.** An 8,506,279,680-byte (7.92 GiB) three-stage drafter proposes up to five tokens from the target's residual stream at layers 37–39; the target verifies them in one pass. Greedy output is unchanged.
4. **Persistent component prompt caching.** Decoder state (KV, Engram history, 128-row ring) is snapshotted per component into a 4 GiB RAM cache and a 32 GiB disk cache, so a growing agent conversation re-prefills only its new suffix.

Estimated allocation for the measured configuration (1,048,576-token context, one session, DSpark on, vision on):

| Allocation | GiB | Class |
| --- | ---: | --- |
| Dense weights | 5.46 | device |
| Router BF16 copy | 0.15 | device |
| KV cache (1 × 1M, FP4-compressed) | 1.14 | device |
| Prefill + score workspace (batch 2048) | 2.45 | device |
| DSpark drafter + head + scratch | 8.42 | device |
| Vision projector + scratch | 1.41 | device |
| Expert cache | 89.3 | device |
| Engram staging (pinned, double-buffered) | 0.06 | host |
| RAM prompt cache | 4.00 | host |
| **Measured GPU device use** | **107,494 MiB of 114,688 MiB** | device total |

The table above is the historical v0.2 measured example. v0.5 preflight adds
the 256 MiB EngramRowCache, up to 9.5 GiB wide-prefill scratch and LoRA factor
reservations before resolving the cache from live memory (73.76 GiB maximum /
63.01 GiB workspace at 1M context on this machine; see Performance).

---

## Status

Validated means a recorded run with captured evidence in this repository; it does not mean "should work". Stable v0.5.0 results are on `main`; v0.4.1/v0.4.0 remain rollback tags, and the historical v0.3.2 release results remain below.

### Stable v0.5.0 (main) — Gufo 0.43.0 migration

- **Engine base:** upstream Gufo 0.43.0 (`b4ffa663343bc76d565d554a91a4985e8fe005e7`, 51 commits) plus the four-patch BlackRiver series `patches/0001`–`0004`. Clean `prepare-source.sh`, clean `BUILD_TESTS=1 scripts/build.sh`, all engine tests and the publication gate pass.
- **Preserved features:** native MXFP4/MXFP8 decode + wide prefill, compact IQ2_XS DSpark, adaptive depth/margin/residency, sub-expert streaming waves and readiness rescan, deterministic 8 MiB lookahead, external MXFP8 Engram with SHA-256 cache identity, shard discovery, MXFP8 dense GEMV/matrix-core/indexer, Engram I/O stats, activation imatrix and Turbo tooling. All 384 experts, original checkpoints and precision remain untouched; no weights were downloaded or rebuilt.
- **Adopted upstream:** request-scoped text LoRA (`--lora`, `--lora-scaled`, request `lora` array, `/lora-adapters`, per-selection cache identity) replaces the retired custom LoRA runtime; upstream 16K partial-mapped wide prefill and burst expert reads replace the old custom wide prewarm; template/tokenizer v2 fixes are active.
- **Request-scoped LoRA validation:** two registered adapter IDs, scales 0/0.5/1, subset and combined selections, streaming, cache-identity isolation, concurrency, `/lora-adapters` POST/GET and HTTP 400 validation pass on the Native lossless checkpoint with external Engram and compact DSpark.
- **Long context (Native, 256K/1M profiles):** single-fact retrieval passed at 32K (3/3 depths 0.1/0.5/0.9), 64K (3/3), 128K (1/1), 256K (1/1; 260,529 tokens in 297.2 s = 876.5 tok/s) and `1M (1/1; 1,042,076 tokens, TTFT 1,653.9 s = 630.1 tok/s, 1,656.3 s total, answer found)`. Disk prompt-cache restoration restored 31,830/31,833 tokens (40.3 MB) in 5.65 s after a full server restart; a 4-turn 32K-token shared-document agent workload reused 31,857–31,963 live cached tokens per turn.
- **Performance (same host/flags, 85 GiB explicit cache, vs v0.4.1 re-measured):** `Flash 32.38 code / 23.37 prose / 36.13 reasoning / 30.93 ocean / 16.4 agent / 378 cold 4K prefill (warm repeat 767.5); Native 10.74 / 5.98 / 7.58 / 5.64 / 4.14 / 258.7; Turbo 25.61 / 14.49 / 17.60 / 15.44 / 10.44 / 534.4 tok/s`. v0.4.0 published baselines: Flash 30.82 code / Turbo 23.25 / Native 10.42 tok/s.
- **Memory planner/launcher:** `tools/memory_budget.py` reserves the 256 MiB `EngramRowCache`, 9.5 GiB worst-case 16K wide scratch and ~0.22 GiB F16 adapter factors; `start.sh` translates uncensored profiles to `--lora` and passes `--lora` to preflight; all 8 standard profiles + experimental Turbo remain available and Workspace 6.13.135's `start.sh --profile` contract is preserved without closing the open app or cloudflared tunnel.
- **Known limits:** development throughput targets (Flash 40+, Turbo 30–40, Native 12–15 tok/s) are not all reached; Turbo remains experimental (tool-format generation can fail); 1M validation is a single depth-0.5 needle, not general long-context quality; sampled speculative distributional equivalence remains unproven.

### Stable v0.3.2 (previous release)

| Capability | Status | Evidence / limit |
| --- | --- | --- |
| Full-stack load (mixed Flash checkpoint) | validated | `load_completed` at 91,687 ms and 101,981 ms in separate runs |
| Autoregressive decode | validated | 18.58–19.07 tok/s warm medians (V0.1), 19.42–19.75 tok/s (V0.2, no DSpark) |
| Fresh prefill | validated | 863.7–950.7 tok/s at 8K/16K/32K prompt lengths |
| DSpark speculative decode | validated | acceptance 89–96% code, 79–87% reasoning, 44–61% prose |
| Greedy equality with DSpark | validated | byte-identical text with speculation on and off, `benchmarks/evidence/correctness/dspark-greedy.json` vs `nodspark-greedy.json` |
| Prompt cache | validated | 4,132 of 4,132 tokens restored from RAM, 0 prefilled, 0.6 ms restore |
| Vision | validated | synthetic image smoke plus live profile checks |
| Native tool calling | validated | OpenAI tool calls exercised by `benchmarks/verify_features.py` |
| 32K context | validated | 32,596-token prefill served and measured |
| 1M context | allocated only | `--context 1048576` is accepted and the KV is sized for it; retrieval quality beyond 32K tokens is **not** fully validated |
| Sampled decoding under speculation | not proven | at temperature 0.8 with seed 42 the RNG streams differ from non-speculative decoding; distributional equivalence is **not** established |

### Stable v0.4.1 (rollback tag) and v0.4 history

Measured on the reference machine:

- **Native lossless backbone** (9 shards, 298,996,916,224 B; 40 layers, 384 experts/layer): MXFP4 routed experts, MXFP8 dense, BF16 embedding/head, F32 routers, external shared MXFP8 Engram. Loads and answers; wide MXFP4 prefill measured **91.4 tok/s** on a 2,355-token prompt (64 GiB cache) and **128.7 tok/s** on a 10,348-token 1M-context needle.
- **Native decode** at production maximum cache (97.49 GiB): 83.5% route hits, 722.83 MiB read/token, **3.89 tok/s** decode; longer warm decode reached 4.19 tok/s at 87.7% hits. Native decode is storage-bound on 268.95 GiB of MXFP4 routed experts.
- **Compact IQ2_XS DSpark** (4.68 GB file, 4.31 GiB resident): loads and measurably speeds native decode (+23–43%), with greedy output hash-identical to no-speculation on the recorded suite.
- **Native adapter / vision / tools / 1M context**: 122 adapter sites load and execute; vision and tool calls pass on native profiles; 1M-context needle answered with compact DSpark.
- **Native / Native-Uncensored profiles** (legacy CLI `native`, `native-uncensored`; fixed-context Workspace/CLI profiles `native-256k`/`native-1m` with `uncensored` variants): validated on 2026-12-17; exact 262,144 and 1,048,576 context enforcement; LoRA only on Uncensored; compact DSpark on all native profiles.
- **Streaming (patch 0025)**: sub-expert readiness (`PartsReady`/`DemandDone`/`DemandFailed`) launches gate+up waves before down finishes; deterministic 8 MiB cold-demand lookahead; cache slot reuse across size classes; prefetch cancellation/isolation tests pass. Native N=4/8 batch logits equal serial bit-for-bit.
- **Wave readiness race fix (patch 0027)**: rescans piece readiness after `DemandDone()` before treating a wave phase as stuck, eliminating intermittent `failed to stage experts or run overlapped work` / `DSpark verification failed` errors under cache misses (reproduced on Flash at 60 GB cache; fixed build passed 24/24 stress requests).
- **MXFP8 dense matrix-core path (type 43, patch 0025)**: unit-tested against CPU decode; native N=4/8 batch equals serial bit-for-bit.
- **Adaptive DSpark depth (patch 0025)**: learned confidence + top1–top2 logit margin + expert-cache residency feed draft width; greedy outputs unchanged by width policy; kernel/unit tests pass.
- **brquant zero-1-bit Turbo rebuild (2026-12-17)**: 139.91 GiB expert plan using only IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/MXFP4 (zero IQ1 types), 80 tensors requantized from the native MXFP4 checkpoint with the captured activation imatrix, 37 reused from the local mixed checkpoint and 3 copied natively; all 384 experts/layer verified, native dense shard hardlinked unchanged, external MXFP8 Engram shared. 320-token quality: PPL 8.556 vs Native 7.763 / Flash 8.307; KL mean 0.210, top-1 agreement 83.7% vs Native (better PPL, KL and top-1 than the legacy Turbo 8.703/0.256/79.3%). Executed coding tasks 9/13 (same as Flash and Native).
- **Measured Turbo decode** with production caches (~92 GiB) at 32,768 context, performance platform profile, compact IQ2_XS DSpark with adaptive depth: code 23.3, reasoning 18.1, ocean-128 16.9, prose 14.8 tok/s; 4-turn agent 9.2 tok/s; 4K prefill 484 tok/s. Flash reached 30.8/31.8/24.1/20.4 and Native 10.4/8.8/6.1/6.2 tok/s on the same workload set.

Experimental / development targets (not guaranteed):

- **Turbo** remains an explicitly experimental profile (not a stable release); Workspace 6.13.135 exposes it under the Experimental group and warning for testing. The legacy candidate measured 12.5 tok/s with compact DSpark at 92 GiB cache and 320-token PPL 8.70 vs native 7.95; its manifest/recipe/results are preserved in `reports/legacy-turbo-20261217/`.
- **Development target** for Turbo was 30–40 tok/s sustained with production-sized expert caches without unnecessary quality loss. The rebuilt candidate reached **23.3 tok/s** on code (up from 12.5 tok/s on the legacy candidate) but did **not** reach the 30–40 target; Turbo stays experimental and is shown in Workspace with an explicit Experimental group and warning. The remaining limit is expert-cache misses on 139.91 GiB of experts with a ~92 GiB cache (65.7% resident) and the resulting host wait, not raw prefill or dense matrix-core throughput.
- Native 1M full-length retrieval beyond the recorded 10.3K needle, sampled speculation equivalence and multi-session throughput remain unvalidated.

---

## Hardware (measured)

| Component | Value |
| --- | --- |
| CPU/APU | AMD Ryzen AI MAX+ PRO 395, 16 cores / 32 threads, 1 NUMA node |
| GPU | AMD Radeon 8060S (integrated), `gfx1151` |
| Device memory | 114,688 MiB reported usable, from 128 GB unified memory |
| Memory model | unified: GPU buffers are host RAM, no separate VRAM pool |
| Disk | Samsung SSD 990 EVO Plus 4TB NVMe (`/dev/nvme0n1`, 3.6 TiB usable) |
| OS | Ubuntu 26.04.1 LTS (Resolute Raccoon) |
| Kernel | 7.0.0-48-generic |
| ROCm | 7.15.26333-0000000 |
| HIP compiler | AMD clang 23.0.0git (rocm/llvm-project 8f497e0) |
| Build toolchain | CMake 4.2.3, Ninja 1.13.2, Rust 1.100.1, Python 3.14.4 |

Historical v0.1–v0.4 benchmarks in this README were taken on this machine with the full 1M context, one session, `--stream-experts`, an expert cache resolved from live memory (95,907,853,231 B = 89.3 GiB in the v0.2 configuration), `PREFILL_BATCH=2048`, `--think auto --reasoning-effort auto`, DSpark enabled where stated, and `MEMORY_PROFILE=maximum`. The v0.5 comparison benchmarks use 32,768 context and an explicit 85 GiB cache for apples-to-apples comparison with the v0.4.1 reruns; v0.5 production preflight additionally reserves wide-prefill scratch, the Engram row cache and adapter factors (see `reports/0028-v05-gufo-043-migration.md`).

---

## Model configuration

| Property | Value |
| --- | --- |
| Checkpoint | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` |
| Revision | `253fc5128d161f8824a2f3a52f7335dfdf71685f` (pinned) |
| Quantization | IQ2_XXS backbone + IQ4_NL Engram |
| Shards | 7, 232 GiB (249 GB) on disk |
| Backbone | 1042 tensors, 128.89 GiB (123.00 GiB routed experts, 5.88 GiB dense) |
| Engram | 2 layers (1 and 14), 4-gram, 768,022,850 rows × 144 B, IQ4_NL, 103.00 GiB |
| Sidecars | DSpark 8,506,279,680 B (7.92 GiB, 78 tensors); vision 972,208,064 B (927 MiB, BF16, 298 tensors) |
| Layers / embedding | 40 / 5120 |
| Routed experts | 384 per layer; 6 routed + 1 shared per token |
| Expert FFN | 2304 |
| Native backbone (v0.4) | 9 shards, 298,996,916,224 B; MXFP4 routed experts (268.95 GiB), MXFP8 dense, BF16 embed/head, F32 routers |
| Engram tables (v0.4) | external MXFP8 table, 202,758,032,592 B (`[256, 768022850]`); shared with the mixed backbone; embedded IQ4_NL table remains the Flash default |
| Drafters | native DSpark 8,506,279,680 B; compact IQ2_XS DSpark 4,680,438,752 B (4.31 GiB resident) |
| Model profiles (v0.4) | Flash / High (8 Workspace-visible profiles including fixed 256K/1M Native and Uncensored); legacy CLI `native`, `native-uncensored`; experimental CLI `turbo` |
| Attention | 64 heads, 1 KV head, head dim 512 |
| Hyper-connections | 4, 20 Sinkhorn iterations |
| Context / vocabulary | 1,048,576 tokens native (YaRN ×16 over 65,536) / 129,280 |
| Capabilities | native reasoning (`</think>`), DSML tool calls surfaced as OpenAI `tool_calls`, image input, 1M-token context |
| KV footprint | ≈1,162 B/token (FP4-compressed), 38 MB at 32K, 1.11 GiB at 1M |
| Experts preserved | all 384 in all 40 layers; no pruning, merging, skipping or requantization |

### Shards

| File | Bytes | Role |
| --- | ---: | --- |
| `…-00001-of-00007.gguf` | 5,779,232 | metadata + tokenizer, 0 tensors |
| `…-00002-of-00007.gguf` | 455,086,304 | `output.weight` Q5_K, `output_norm` |
| `…-00003-of-00007.gguf` | 110,595,290,592 | **Engram table**, IQ4_NL |
| `…-00004-of-00007.gguf` | 37,857,465,952 | backbone, 309 tensors |
| `…-00005-of-00007.gguf` | 37,282,531,776 | backbone, 290 tensors |
| `…-00006-of-00007.gguf` | 36,755,743,168 | backbone, 275 tensors |
| `…-00007-of-00007.gguf` | 26,039,645,760 | backbone, 166 tensors |
| `DeepSeek-V4.1-Flash-1214-DSpark.gguf` | 8,506,279,680 | drafter, 78 tensors |
| `mmproj-…-BF16.gguf` | 972,208,064 | vision, 298 tensors |

`split.tensors.count = 1043`; the seven shards hold exactly 1043 tensors: 0 + 2 + 1 + 309 + 290 + 275 + 166.

The checkpoint is 232 GiB (249 GB) of shards; the full download, including the drafter and the projector, is 241 GiB. DSpark and the vision projector are separate files of 8.5 GB and 0.97 GB; the server does not repack, copy or rewrite any of them. A build tree needs roughly 10–15 GB, the disk prompt cache is budgeted at 32 GiB (`34359738368` bytes), and the RAM prompt cache is held at 4 GiB. The Engram table alone is more than a normal workstation's RAM, which is why it is read row-wise rather than mapped as weights.

### Checkpoint compatibility and shard discovery

The engine binds a fixed tensor schema. `tools/model_compat_check.py` reads every metadata key and every bound tensor name, shape and type from the GGUF headers without touching tensor data (0.7 s, ~70 MB RSS) and reports no mismatch for this revision: 40 layers, 5120 embedding, 384 experts with 6 used and 1 shared, expert FFN 2304, 64 attention heads with a single KV head, indexer top-k 512, KV source layers `[2, 8, 14, 20]`, hyper-connections 4, Engram on `[1, 14]`, DSpark on `[37, 38, 39]`, vision projector `deepseek41v`.

The one structural difference that broke the loader is the Engram position:

```
shard 3 of 7: per_layer_token_embd.weight   IQ4_NL   [256, 768022850]
```

Both upstream Gufo and franzmoca's extension assumed the Engram table was the last shard (`shards.back()`). It is shard 3 of 7 here. DeepRiver discovers the layout from the files instead: it probes each shard's GGUF header, requires exactly one table-only shard holding `per_layer_token_embd.weight`, excludes it from the resident backbone mapping, and validates the split bookkeeping (`split.no`, `split.count`, `split.tensors.count`) against the resolved paths. It fails explicitly on no table, more than one table, a table shard that carries other tensors, inconsistent bookkeeping, an unsupported row type, a non-2-D table, or a split whose only shard is the table. Discovery reads tensor names, never shard order; the upstream layout (table last) still works, and both are covered by ten synthetic cases in `tests/shard_layout_test.cpp`.

Model repositories and revisions:

- Quantized build: [AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) at revision `253fc5128d161f8824a2f3a52f7335dfdf71685f`. The publisher moved this IQ2_XXS + IQ4_NL variant off the main branch; use the pinned revision, not `main`, and do not substitute the Q3_K Engram release.
- Model family: [DeepSeek on Hugging Face](https://huggingface.co/deepseek-ai). The architecture, weights and the DeepSeek licence are DeepSeek's; this repository distributes none of them.
- Engine: [gufo-org/gufo](https://github.com/gufo-org/gufo) at `b4ffa663343bc76d565d554a91a4985e8fe005e7`.

---

## Architecture

DeepRiver is a thin product layer over the Gufo `gfx1151` engine. `start.sh` and `stop.sh` are operator entry points; the engine does all model work. Upstream Gufo 0.43.0 supplies the base kernels, request-scoped LoRA, 16K partial-mapped wide prefill and template/tokenizer fixes; the four BlackRiver patches add the native MXFP8 dense/indexer/logit-margin kernels, content-based shard/Engram discovery and F32 routers, sub-expert streaming waves/lookahead/stats/imatrix and the 16-worker burst store, plus DSpark BF16/adaptive depth, Engram SHA-256 identity, lazy vision and the wide-prefill policy.

### (a) Request flow from client to tokens

```mermaid
flowchart LR
    C["OpenAI / Anthropic client"] --> H["HTTP server<br/>/v1/chat/completions<br/>/v1/messages"]
    H --> R["text runner<br/>sessions + scheduler"]
    R --> Q{"component state<br/>reusable?"}
    Q -- hit --> S["restore KV, Engram history,<br/>128-row ring"]
    Q -- miss --> P["prefill<br/>2048-token batches"]
    S --> D["decode loop"]
    P --> D
    D --> M["deepseek41 provider<br/>40-layer decoder"]
    M --> E["expert store<br/>89.3 GiB GPU cache"]
    M --> G["Engram row reads<br/>103.00 GiB table"]
    M --> K["DSpark drafter<br/>up to 5 proposals"]
    K --> V["one-pass verification"]
    V --> D
    D --> T["sampler"]
    T --> O["SSE deltas / JSON"]
    O --> C
```

The server is OpenAI- and Anthropic-compatible at the edge and single-provider underneath. A request either restores a compatible component snapshot or runs prefill; either way it enters the same 40-layer decoder. Expert weights and Engram rows are fetched inside the decoder, so the HTTP path never waits on a model copy.

### (b) Unified-memory allocation map

```mermaid
flowchart TB
    subgraph DEV["GPU-accessible allocations (114,688 MiB ceiling)"]
        D1["dense weights 5.46 GiB"]
        D2["router BF16 0.15 GiB"]
        D3["FP4 KV, 1M 1.14 GiB"]
        D4["prefill workspace 2.45 GiB"]
        D5["DSpark 8.42 GiB"]
        D6["vision 1.41 GiB, lazy"]
        D7["expert cache 89.3 GiB"]
        D8["Engram gates, layers 1 and 14"]
    end
    subgraph HOST["Host memory"]
        H1["RAM prompt cache 4 GiB"]
        H2["Engram staging 0.06 GiB pinned"]
        H3["file-backed page cache"]
        H4["4 GiB headroom"]
    end
    subgraph DISK["NVMe, 3.6 TiB"]
        N1["Engram table 103.00 GiB"]
        N2["backbone shards"]
        N3["disk prompt cache 32 GiB budget"]
    end
    N1 -.->|"positioned row reads"| H2
    H2 --> D8
    N2 -.->|"1 MiB read tasks"| D7
    H1 -.->|"restore 0.6 ms for 4,132 tokens"| D3
    H3 --- N1
```

There is no separate VRAM pool: every GPU buffer is host RAM, and the GPU-mapped total is limited by GTT as well as by free memory. The engine sizes the expert cache as `min(host room, GTT room)` after subtracting the fixed device allocations, the prompt cache and headroom, which is why the cache is computed at every start rather than stored in a file. The measured configuration landed at 107,494 MiB of the 114,688 MiB device ceiling, with 4,872 MiB of host memory still available.

### (c) Expert streaming through the bounded GPU cache

```mermaid
flowchart LR
    R["router logits"] --> SEL["top-6 routed<br/>+ 1 shared"]
    SEL --> L["class-LRU store<br/>per-layer clock,<br/>frequency classes"]
    L -- hit --> K["MoE GEMV/MMQ<br/>gate, up, down"]
    L -- miss --> T["1 MiB read tasks<br/>cut at alignment"]
    T --> W["I/O workers"]
    W --> SSD["NVMe: 123.00 GiB<br/>of routed experts"]
    SSD --> L
    L -.->|"router-predicted<br/>next layer"| P["prefetch"]
    P --> L
    K --> O["residual stream"]
```

All 384 experts in all 40 layers are streamed; nothing is pruned or approximated. The cache is a GPU-accessible buffer managed by Gufo's `expert_stream` store, using class-LRU eviction after llama.cpp's ClassLRU, with a per-layer clock, frequency classes, protection, aligned 1 MiB read tasks and several I/O workers. Router-predicted prefetch of the next layer is what keeps the measured miss cost at 1.45–6.35 MiB of SSD traffic per token rather than a full expert sweep.

### (d) SSD-backed Engram row reads

```mermaid
sequenceDiagram
    participant D as Decoder (layers 1, 14)
    participant H as 4-gram hasher
    participant Q as Row reader
    participant N as NVMe (103.00 GiB table)
    participant S as Pinned staging
    participant A as Attention/MLP

    D->>H: token window
    H->>H: 48 heads = 2 layers x 3 cols x 8 heads
    H->>Q: 48 bucket rows, 144 B each
    Q->>N: positioned reads (pread)
    N-->>Q: row bytes
    Q->>Q: dequantize to 256 values
    Q->>S: batch upload (double-buffered)
    Note over Q,S: lookahead set fills while<br/>the current layer runs
    S-->>A: layer 1 rows
    S-->>A: layer 14 rows (FIFO)
```

Engram is an n-gram memory, not a weight matrix, so it is read exactly once per token per head and never cached wholesale. Reads are positioned, staged in pinned host memory, and uploaded in a batch; a second buffer set lets the next batch land while the current one is consumed, and submission is FIFO so layer 1 precedes layer 14. `POSIX_FADV_RANDOM` is set on the table mapping so read-ahead does not grow page cache and compete with the expert cache.

### (e) DSpark propose/verify cycle

```mermaid
sequenceDiagram
    participant T as Target (layers 37-39)
    participant D as DSpark drafter (3 stages)
    participant C as Acceptance head + Markov rerank
    participant V as Target verification pass

    T->>D: hc-mean of residual stream
    D->>D: stage 1 proposal (128-row KV ring)
    D->>D: stage 2, then stage 3 (block size 5)
    D->>C: up to 5 candidates
    C->>C: learned acceptance score, Q4 Markov rerank
    C->>V: ranked prefix
    V->>V: verify all candidates in one forward pass
    V-->>T: accepted prefix, then continue AR
    Note over V,T: rejected drafts fall back<br/>to ordinary decoding
```

The drafter is a 7.92 GiB, three-block model conditioned on the target's own residual stream at layers 37–39, so its proposals are anchored to what the target is about to compute. Verification is a single target pass over the proposed prefix; accepted tokens are emitted, and the first rejection ends the speculative run with an ordinary step. In greedy mode this construction leaves the output token-identical to autoregressive decoding; in sampled mode the RNG streams differ and equivalence is not proven.

### (f) Persistent component-based prompt cache

```mermaid
flowchart LR
    S["slot / live decoder state<br/>KV + Engram history + ring"] --> C{"component identity<br/>compatible?"}
    C -- no --> X["invalidate, full prefill"]
    C -- yes --> L["live reuse"]
    S --> R["RAM cache<br/>4 GiB"]
    R --> D["disk cache<br/>32 GiB budget"]
    D --> R
    R --> S
    L --> S
    X --> S
```

A snapshot is a component of decoder state, not a token string: KV pages, Engram history and the sliding-window ring. Restoration checks model identity, tokenizer and runtime settings; a mismatch invalidates the entry instead of restoring wrong state. The 4 GiB RAM cap is set explicitly because the engine's `auto` would take half of free RAM (up to 32 GiB) and silently evict experts from the streaming cache.

### (g) Overlap timeline during prefill and decode

```mermaid
gantt
    title Schematic overlap (proportions illustrative, not measured)
    dateFormat X
    axisFormat %s
    section Prefill
    GPU attention and MoE batches 2048    :a1, 0, 60
    NVMe expert read tasks                :a2, 5, 60
    CPU router top-6 and tokenizer        :a3, 0, 60
    NVMe Engram row reads 48 per token    :a4, 10, 55
    section Decode
    GPU 40-layer step and DSpark verify   :b1, 60, 100
    NVMe expert misses and prefetch       :b2, 62, 98
    CPU Engram dequant and sampling       :b3, 61, 100
```

Prefill is bandwidth-bound on the SSD while the GPU works through 2048-token batches; decode is latency-bound on the per-token expert misses and the Engram reads for layers 1 and 14. The two overlap because expert reads are issued by I/O workers with router-predicted prefetch while the GPU executes the current layer, and because Engram lookahead fills the next buffer set during the current layer. The DSpark verification pass adds GPU work per accepted prefix but removes future 40-layer steps, which is why acceptance rate, not raw kernel time, determines the decode gain.

### (h) OpenAI-compatible serving and OpenCode integration

```mermaid
flowchart LR
    O["OpenCode<br/>@ai-sdk/openai-compatible"] -->|"baseURL /v1"| S["DeepRiver :8091"]
    A["Anthropic client"] -->|"/v1/messages"| S
    S --> P["prompt assembly<br/>think, tools, images"]
    P --> E["engine"]
    E --> U["usage + Server-Timing"]
    U --> O
    E --> ST["SSE: content,<br/>reasoning_content, tool_calls"]
    ST --> O
```

OpenCode talks to the same OpenAI-compatible endpoint as any other client; the provider entry only supplies the base URL and model metadata. Streaming deltas carry `content`, `reasoning_content` and `tool_calls`, and every response carries a `usage` object with prompt/completion token counts and, when DSpark is active, draft and accepted-draft counts.

---

## Performance

### V0.5 migration campaign (2026-12-18)

Measured on the reference machine (system `performance` profile), 32,768
context, one session, greedy (`temperature: 0`), thinking disabled, **85 GiB
explicit expert cache** and the same CLI flags as the v0.4.1 re-measurement
(Flash: mixed 7-shard IQ2_XXS + embedded IQ4_NL Engram + 7.92 GiB DSpark;
Native/Turbo: lossless backbone + external MXFP8 Engram + compact IQ2_XS
DSpark). Raw records: `benchmarks/data/20261218-v05-{flash,native,turbo}.json`;
the v0.4.1 reruns were taken at the same 85 GiB cache during this campaign;
the v0.4.0 published columns come from
`benchmarks/data/20261217-campaign-v-{flash,native,turbo}.json` (~91–92 GiB
caches). The new memory planner reserves 9.5 GiB wide scratch, 256 MiB
EngramRowCache and adapter factors, so production preflight resolves smaller
caches (73.76 GiB maximum at 1M context for Flash without adapter; 63.01 GiB
for `flash-uncensored` and 67.78 GiB for `high-uncensored` under the
Workspace profile at 1M; 64.80 GiB for `native-256k`).

| Workload (median of 3, 128 tokens) | Flash 0.4.0 | Flash 0.4.1 | **Flash 0.5** | Native 0.4.0 | Native 0.4.1 | **Native 0.5** | Turbo 0.4.0 | Turbo 0.4.1 | **Turbo 0.5** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code-greedy tok/s | 30.82 | 26.25 | **32.38** | 10.42 | 9.61 | **10.74** | 23.25 | 19.31 | **25.61** |
| prose-greedy tok/s | 20.43 | 20.05 | **23.37** | 6.15 | 5.82 | **5.98** | 14.76 | 15.33 | 14.49 |
| reasoning-greedy tok/s | 31.79 | 32.39 | **36.13** | 8.81 | 9.72 | 7.58 | 18.11 | 19.42 | 17.60 |
| ocean-128 tok/s | 24.06 | 27.27 | **30.93** | 6.07 | 6.33 | 5.64 | 16.94 | 13.65 | **15.44** |
| 4-turn agent tok/s | 13.93 | 15.40 | **16.40** | 3.96 | 3.80 | **4.14** | 9.24 | 10.21 | **10.44** |
| cold 4,096-token prefill tok/s | 809.7 | 781.3 | 378.2* | 206.6 | 228.5 | **258.7** | 484.3 | 596.4 | 534.4 |
| DSpark draft acceptance (code) | 92.5% | 97.9% | 94.9% | 85.1% | 85.1% | 87.5% | 83.8% | 82.6% | 89.4% |

\* The single v0.5 Flash prefill record paid a 2.48 s cold wide-scratch map
(host available 6.47 GiB at that moment); two immediate repeats on the same
final binary measured **579.9** and **767.5 tok/s** (5.33 s TTFT, map 146–750 ms,
release 40 ms). Upstream v0.43 partial mapping replaced the v0.4 persistent
prewarm and releases wide rows per prompt; the 9.5 GiB budget reservation keeps
long-prompt headroom safe. Native and Turbo prefill map costs were 196–299 ms.
Native prose/reasoning runs also show adaptive DSpark declining drafts on some
cache-heavy runs (draft_tokens 0), which is why their medians vary with cache
residency rather than a fixed acceptance prior.

**Long-context and cache restoration (Native, external MXFP8 Engram, compact
DSpark, 68 GiB cache for the 256K run / 64 GiB for 1M):**

| Probe | Result |
| --- | --- |
| Needle 32K (depths 0.1/0.5/0.9) | 3/3 found; TTFT 39.4–72.3 s (450–827 tok/s) |
| Needle 64K (depths 0.1/0.5/0.9) | 3/3 found; TTFT 68.5–86.0 s (757–951 tok/s) |
| Needle 128K (depth 0.5) | 1/1; 130,273 tokens in 137.9 s = 944.4 tok/s |
| Needle 256K (depth 0.5) | 1/1; 260,529 tokens in 297.2 s = 876.5 tok/s |
| Needle 1M (depth 0.5) | **1/1**; 1,042,076 tokens, TTFT 1,653.9 s = **630.1 tok/s**, 1,656.3 s total, 5 decoded tokens at 2.1 tok/s |
| Disk cache restore after restart | 31,830/31,833 tokens restored (40,274,032 B) in 5.65 s, 3 prefilled tokens, correct answer |
| 4-turn 32K-document agent (Native 256K, 68 GiB cache) | turn 1 cold: 31,832 prompt tokens, TTFT 56.3 s; turns 2–4 reused 31,857–31,963 tokens live, prefilled 23–27 new tokens, decode 0.91–1.49 tok/s, 34.4–36.9 s/turn |
| Memory while 1M prompt ran | process RSS 74.2 GB, host MemAvailable 17.5 GB, GTT used 28.5 GB, process VmSwap 0 |

These are single-fact retrieval probes at the stated depths, not general
long-context quality. Greedy speculative equivalence was also re-validated on
Native + LoRA (selection `[{id:0,scale:0.5}]`, 4 fixed prompts, 64 tokens):
**4/4 byte-identical** between DSpark and `--speculative off`
(`benchmarks/data/20261218-v05-spec-equivalence-native.json`). Request-scoped
LoRA, cache isolation, concurrency, `/lora-adapters` validation and the
workspace-profile `high-uncensored` start.sh smoke (10/10 features, external
Engram + `--lora`, cache 67.78 GiB) are recorded in
`reports/0028-v05-gufo-043-migration.md` and `docs/VALIDATION.md` section 18.

### V0.4 campaign V measurements (2026-12-17, historical)

Measured in the system **performance** power profile on the reference machine,
32,768-token context, one session, greedy decoding (temperature 0), thinking
disabled, production `maximum` memory profile with resolved expert caches of
91.04 GiB (Flash), 91.80 GiB (Native) and 92.13 GiB (Turbo). Raw records:
`benchmarks/data/20261217-campaign-v-{flash,native,turbo}.json`; coding-task
records: `benchmarks/data/20261217-campaign-v-{flash,native,turbo}-coding.json`;
quality logits comparison: `benchmarks/data/20261217-campaign-v-quality.txt`.

| Workload (median of 3, 128 tokens) | Flash | Native | Turbo (experimental) |
| --- | ---: | ---: | ---: |
| code-greedy tok/s | 30.82 | 10.42 | 23.25 |
| reasoning-greedy tok/s | 31.79 | 8.81 | 18.11 |
| ocean-128 tok/s | 24.06 | 6.07 | 16.94 |
| prose-greedy tok/s | 20.43 | 6.15 | 14.76 |
| 4-turn agent tok/s | 13.93 | 3.96 | 9.24 |
| cold 4,096-token prefill tok/s | 809.7 | 206.6 | 484.3 |
| DSpark draft acceptance (code) | 92.5% | 85.1% | 83.8% |
| coding tasks executed | 9/13 | 9/13 | 9/13 |

Teacher-forced quality on the 320-token held-out set (Native as reference):

| Run | PPL | dNLL vs Native | KL mean | KL p99 | top-1 vs Native |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native (lossless) | 7.763 | — | — | — | — |
| Flash (mixed IQ2_XXS) | 8.307 | +0.0678 ± 0.0388 | 0.239 | 2.20 | 80.3% |
| High (mixed + external MXFP8 Engram) | 8.307 | +0.0678 ± 0.0388 | 0.239 | 2.20 | 80.3% |
| Turbo (zero-1-bit, activation imatrix) | 8.556 | +0.0973 ± 0.0828 | 0.210 | 2.06 | 83.7% |

The legacy Turbo candidate measured PPL 8.703, KL 0.256 and 79.3% top-1
agreement against the earlier native reference on the same token set; the
rebuilt zero-1-bit candidate improves all three while raising measured decode
from 12.5 to 23.3 tok/s (code) and 16.9 tok/s (ocean-128). It remains
experimental: it does not reach the 30–40 tok/s development target and Flash
is faster on every measured decode workload.

Historical stable v0.2/v0.3 measurements below remain the published `main`
baseline.

### Decode, warm expert cache (tokens/s)

All figures below are from `benchmarks/campaign.py` against a running server on the measured hardware. Decode tables report the median of six measured runs with the min–max range in parentheses.

**Benchmark conditions.** Two warm-up runs are discarded, then six runs are measured. Each decode measurement generates 128 tokens, greedy (temperature 0), with thinking disabled. Prefill uses a unique prompt per request (`cache_prompt: false`, unique UUID prefix) so no prefix is restored. Every record carries the git commit, engine version string, binary SHA-256, model-manifest digest and the server's own command line, and the raw JSON is in `benchmarks/data/` with an index in `benchmarks/data/index.csv`. These are one machine and one configuration: a different expert-cache size, a different SSD or a competing GPU workload changes the decode numbers, and the cold-first-request figures show by how much.

### Decode, warm expert cache (tokens/s)

| Workload | V0.1 baseline | V0.2 without DSpark | V0.2 with DSpark |
| --- | --- | --- | --- |
| code | 19.07 (16.997–19.157) | 19.75 (19.559–20.062) | **34.06** (28.115–34.146) |
| prose | 18.96 (18.858–19.198) | 19.69 (19.481–19.779) | 21.62 (21.077–21.765) |
| reasoning | 18.58 (18.516–18.669) | 19.42 (19.347–19.538) | **31.65** (30.916–31.823) |

V0.1 is the pre-patch baseline build; V0.2 is this patch series. The gain from DSpark is text-dependent because acceptance is text-dependent: code and arithmetic reasoning are highly predictable for this drafter, prose is not.

### Cold first request (expert cache not yet settled, tokens/s)

| Workload | V0.1 | V0.2 without DSpark | V0.2 with DSpark |
| --- | ---: | ---: | ---: |
| code | 14.90 | 18.99 | 22.45 |
| prose | 14.33 | 19.43 | 15.26 |
| reasoning | 15.13 | 19.32 | 23.52 |

**Decode throughput is residency-sensitive.** The cold rows above are the first request after a process start, before the expert cache has settled on the workload; they are not a different engine, only a different cache state. A long prefill on a settled server does not reproduce them: ten decodes immediately after a fresh 32K prefill measured 35.7-38.4 tok/s. Prose is the worst case because low acceptance pays the drafter cost without enough accepted tokens.

### Fresh prefill (unique prompt, no cache)

| Requested tokens | V0.1 baseline | V0.2, no DSpark | V0.2, with DSpark |
| --- | --- | --- | --- |
| 8,192 | 8,167 → 809.0 | 8,166 → 885.1 | 8,171 → 863.7 |
| 16,384 | 16,312 → 865.7 | 16,312 → 943.9 | 16,314 → 917.4 |
| 32,768 | 32,593 → 923.4 | 32,593 → 950.7 | 32,596 → 930.9 |

Prefill improves with length because the fixed per-request cost is amortized. V0.2 is 3–9% faster than V0.1 in steady state; part of that is the wide-workspace mapping cost V0.1 pays inside time-to-first-token (see below). DSpark costs a few percent here because the drafter's own prefill work is not offset by speculation when a single token is generated.

### Prompt cache

| Case | Prompt tokens | Prefilled | Restored | Restore time |
| --- | ---: | ---: | ---: | ---: |
| cold | 4,132 | 4,132 | 0 | — |
| warm | 4,132 | 0 | 4,132 | 0.6 ms |

### Agentic workload

Four-turn growing chat (system prompt plus growing transcript, 96 generated tokens per turn):

| Metric | Value |
| --- | --- |
| End-to-end | 16.33 tok/s |
| Generated tokens | 324 in 19.84 s |
| Cached/total prompt tokens per turn | 32/35, 105/124, 211/230, 313/332 |

The per-turn cache ratio is the point: the transcript grows, but only the new suffix is prefilled. Disk prompt-cache writes cost about 12 MB per short request.

### DSpark draft acceptance (greedy)

| Workload | Accepted |
| --- | ---: |
| code | 89–96% |
| reasoning | 79–87% |
| prose | 44–61% |

### Expert-cache efficiency during warm decode

| Metric | Range |
| --- | --- |
| Route hits | 99.2–99.9% |
| SSD read per token | 1.45–6.35 MiB |
| Reads served by prefetch | 25–46% |
| Host wait per token | 1.0–19.6 ms |

A 99%+ route-hit rate does not mean the cache holds all experts: it means the routed working set is resident for the text being decoded. A workload that touches a different expert subset moves both the hit rate and the host wait.

### Engram I/O

17.7K-token prompt with `DS41_ENGRAM_STATS=1`:

| Metric | Value |
| --- | --- |
| Rows read | 783,264 |
| Bytes read | 107.6 MiB |
| Read CPU time | 7.32–7.50 µs/row |
| Dequantize time | 0.63 µs/row |
| Host wait | 0.00 ms |

### Wide-prefill workspace map latency

| Statistic | V0.1 baseline | V0.2 |
| --- | ---: | ---: |
| Acquire events per session | 19 | 1 |
| Total `map_ms` | 344,684.46 ms | 0.055 ms |
| Median `map_ms` | 245.29 ms | — |
| Maximum `map_ms` | 189,424.84 ms | — |
| `unmap_ms` after each prefill | 23.88–120.52 ms, 18 events | none |

The V0.1 cost is not a microbenchmark: it is paid inside time-to-first-token, on a 1.37 GiB workspace, after the expert cache has filled host memory. One baseline request (`r315`, 9,167 tokens prefilled out of 75,632) reported `ttft_ms=146188.0` and `prefill_tps=62.7` — the prefill did not become slower, the mapping did. Two acquisitions (189.4 s and 124.7 s) dominate a distribution whose median is 245 ms, which is exactly why it was invisible in averages. Patch 0003 removes the distribution rather than one observation.

### Load time

| Run | `load_completed` |
| --- | ---: |
| 1 | 91,687 ms |
| 2 | 101,981 ms |

Load is SSD-bound and includes the expert-cache seed: the seed reported 11,124 of 11,161 experts cached (99.7%) from 88.96 GiB in 79.51 s, split into 61.64 s of mapping and 17.87 s of reading.

### Memory after load

| Metric | Value |
| --- | ---: |
| Process RSS | 96,678 MiB |
| Host `MemAvailable` | 4,872 MiB |
| GPU device used | 107,494 MiB of 114,688 MiB |
| Expert cache | 95,907,853,231 B (89.3 GiB) |
| RAM prompt cache | 4 GiB |
| Disk prompt cache budget | 32 GiB |

---

## Installation and quick start

The examples use `/opt/deepriver` as the installation prefix. Where a path is clearer as a variable, `DEEPRIVER_HOME` is used; export it once:

```sh
export DEEPRIVER_HOME=/opt/deepriver
```

### Prerequisites

| Requirement | Minimum / tested value |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS tested |
| Kernel | 7.0.0-48-generic tested |
| GPU | `gfx1151` (Radeon 8060S / Strix Halo) |
| Unified memory | 128 GB; 114,688 MiB reported usable device memory |
| ROCm | 7.15 at `/opt/rocm` (HIP 7.15, AMD clang 23.0.0git) |
| Build tools | CMake 4.2.3, Ninja, pkg-config, C++20, Rust 1.98.1, Python 3 |
| Disk | 241 GiB for the full download plus 10–15 GB for the build tree, plus the 32 GiB cache budget |

### ROCm and build dependencies

ROCm must be installed at `/opt/rocm` and must provide HIP, hipBLAS and rocBLAS:

```sh
ls /opt/rocm/bin/hipcc
/opt/rocm/bin/hipcc --version
```

ICU and libwebp headers are the common missing pieces on a fresh Ubuntu install. The project prepares them without `sudo`, from distribution packages unpacked under `deps/sysroot`:

```sh
cd "$DEEPRIVER_HOME"
scripts/bootstrap-deps.sh
```

That script downloads `libicu-dev libwebp-dev libsharpyuv-dev libxrt-dev libxrt2 libopus-dev` with `apt-get download`, unpacks them locally, rewrites their pkg-config prefixes and records the set in `deps/packages.txt`. XRT is only needed to build Gufo's NPU module, which this GPU-only project never loads. A system-wide `sudo apt install libicu-dev libwebp-dev` is equivalent, but the project never does that itself.

### Clone and model download

```sh
git clone --recurse-submodules <repository-url> "$DEEPRIVER_HOME"
cd "$DEEPRIVER_HOME"
```

Fetch the pinned checkpoint revision, not the current branch head:

```sh
mkdir -p /var/lib/deepriver/models/1214
huggingface-cli download \
  AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision 253fc5128d161f8824a2f3a52f7335dfdf71685f \
  --local-dir /var/lib/deepriver/models/1214
```

Expected layout (paths below `MODEL_HOME`):

```
/var/lib/deepriver/models/1214/
├── IQ2_XXS/
│   ├── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf
│   ├── …-00002-of-00007.gguf
│   ├── …-00003-of-00007.gguf      # Engram table, 110,595,290,592 B
│   ├── …-00004-of-00007.gguf
│   ├── …-00005-of-00007.gguf
│   ├── …-00006-of-00007.gguf
│   └── …-00007-of-00007.gguf
├── DeepSeek-V4.1-Flash-1214-DSpark.gguf
├── mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf
├── chat_template.jinja
└── LICENSE
```

### Integrity verification

`config/model-manifest.json` pins every file's relative path, byte size and SHA-256 for revision `253fc5128d161f8824a2f3a52f7335dfdf71685f`. Every preflight checks the sizes; `--hash-mode sample` additionally checks a sample of file digests, and `--hash-mode full` hashes the whole 250 GB and should only run on an idle machine:

```sh
export MODEL_ROOT=/var/lib/deepriver/models/1214/IQ2_XXS
python3 tools/preflight.py --config config/deepriver.env --hash-mode sample
python3 tools/preflight.py --config config/deepriver.env --hash-mode full
python3 tools/gguf_inspect.py "$MODEL_ROOT"/*-00001-of-*.gguf --full
python3 tools/model_compat_check.py --model-root "$MODEL_ROOT"
```

`preflight.py` is read-only: it validates pinned sizes, the shard layout, the architecture and bound tensor schema, the memory budget, the port, foreign GPU workloads, and the binary's shared libraries. It never loads weights. Its report is written to `run/preflight.json`.

### Build

```sh
cd "$DEEPRIVER_HOME"

scripts/prepare-source.sh    # vendor/gufo + patches -> build/src, rejects any .rej
scripts/build.sh             # configure + build + install -> bin/gufo
```

`prepare-source.sh` copies the vendored tree without `.git`, applies every `patches/*.patch` with `patch -p1`, fails on any rejected hunk, and records the upstream commit and patch hashes in `build/src/.deepriver-source.json`. It is idempotent. `build.sh` configures `RelWithDebInfo` for `gfx1151` with `GUFO_EXTENSIONS=deepseek41flash`, builds, installs to the project prefix, runs `gufo --version` and `ldd`, and writes `build/BUILD-INFO`.

```sh
JOBS=16 scripts/build.sh               # default is min(nproc/2, 8)
BUILD_TESTS=1 scripts/build.sh         # also build CTest binaries
ROCM_PREFIX=/opt/rocm scripts/build.sh # explicit ROCm prefix
scripts/build-watch.sh                 # guarded: 2 jobs, nice 19 / ionice idle
```

`build-watch.sh` samples memory pressure, `MemAvailable`, swap and foreign GPU memory every 10 s and raises parallelism only while there is headroom. It signals only its own ninja process.

The build must end with `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`, a `bin/gufo` with gfx1151 code objects and no unresolved shared libraries.

### Native backbone, compact DSpark and Turbo brquant (v0.4 reproduction)

The native lossless backbone is converted bit-for-bit from the official safetensors without storing a second source copy (the existing external MXFP8 Engram table is reused, never modified):

```sh
export MODEL_HOME=/var/lib/deepriver/models/1214
export BASE_FIRST_SHARD="$MODEL_HOME/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf"
export NATIVE_OUT=/var/lib/deepriver/models/1214/DeepSeek-V4.1-Flash-1214-Native-Lossless
scripts/convert-native.sh --only 1          # dense shard (validates converter)
scripts/convert-native.sh                    # all 9 shards (~300 GB free required)
ENGRAM_MXFP8_PATH=/var/lib/deepriver/models/1214/DeepSeek-V4.1-Flash-1214-engram-MXFP8/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file
export ENGRAM_MXFP8_PATH
export NATIVE_DSPARK_MODEL=/var/lib/deepriver/models/1214/DeepSeek-V4.1-Flash-1214-DSpark-IQ2XS/DeepSeek-V4.1-Flash-1214-DSpark-IQ2XS.gguf
./start.sh --list-profiles                 # lists native/native-256k/native-1m and Uncensored variants
./start.sh --yes --wait --profile native-256k
```

`native`, `native-uncensored` (legacy CLI, arbitrary `--context`) and the fixed-context `native-256k`/`native-1m` profiles select the native backbone, external MXFP8 Engram and the compact IQ2_XS DSpark declaratively; the Uncensored variants add the AtomicChat LoRA adapter. `config/deepriver.native.env` and `config/deepriver.native-perf.env` are the safe-cache and best-measured native configurations.

The experimental Turbo candidate is built from the native checkpoint with the custom `brquant` pipeline (see `tools/turbo/README.md`; no weights are uploaded to this repository):

```sh
# 1. build brquant against llama.cpp ggml-base (once)
cp -a "$HOME/llama.cpp/Rocm/llama.cpp/ggml" /tmp/ggml-src
touch /tmp/ggml-src/ggml.pc.in
cmake -S /tmp/ggml-src -B /tmp/ggml-build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_NATIVE=ON \
  -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF
cmake --build /tmp/ggml-build --target ggml-base -j16
g++ -O3 -march=native -std=c++17 -I/tmp/ggml-src/include \
  tools/turbo/brquant.cpp /tmp/ggml-build/src/libggml-base.a \
  -pthread -lm -ldl -o /tmp/brquant
# 2. capture activation imatrix (single-token calibration decode)
cmake --build build/out --target deepseek41flash_load_probe --parallel 8
DS41_IMATRIX_DUMP=/tmp/imatrix.json \
  build/out/extensions/build/deepseek41flash/build/ds41_load_probe \
  "$NATIVE_OUT"/DeepSeek-V4.1-Flash-1214-Lossless-MXFP4-MXFP8-00001-of-00009.gguf \
  --decode "$CALIB_IDS" --stream-experts --expert-cache-bytes 34359738368
# 3. plan a zero-1-bit recipe and assemble only from local checkpoints
python3 tools/turbo/plan_recipe.py \
  --measure artifacts/v0.4-turbo/measure-stage1.json \
  --calibration artifacts/v0.4-turbo/calibration-frequency.json \
  --kernel-cost artifacts/v0.4-turbo/kernel-cost.json \
  --sensitivity artifacts/v0.4-turbo/layer-sensitivity.json \
  --zero-one-bit --imatrix artifacts/v0.4-turbo/activation-imatrix.json \
  --budget-gib 140 --cache-gib 96 \
  --out artifacts/v0.4-turbo/plan-zero1bit-140.json \
  --report artifacts/v0.4-turbo/recipe-report-zero1bit-140.json
/tmp/brquant assemble --native "$NATIVE_OUT" \
  --mixed "$MODEL_HOME/IQ2_XXS" \
  --plan artifacts/v0.4-turbo/plan-zero1bit-140.json \
  --imatrix artifacts/v0.4-turbo/activation-imatrix.json \
  --out /var/lib/deepriver/models/1214/DeepSeek-V4.1-Flash-1214-Turbo --threads 32
cp artifacts/v0.4-turbo/turbo.expert-histogram \
  /var/lib/deepriver/models/1214/DeepSeek-V4.1-Flash-1214-Turbo/DeepSeek-V4.1-Flash-1214-Turbo-00001-of-00009.gguf.expert-histogram
```

`brquant build`/`assemble` refuses to create output unless the filesystem can hold the planned experts plus a 10% (min 8 GiB) margin; it never deletes existing models. Turbo remains experimental (`./start.sh --profile turbo`, or the Experimental group in Workspace 6.13.135 with its not-a-stable-release warning); the legacy candidate metadata is preserved in `reports/legacy-turbo-20261217/`.

Profile benchmark reproduction (`benchmarks/profile_bench.py`) against a running server:

```sh
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash --name flash \
  --out benchmarks/data/campaign-v-flash.json
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash-Native --name native \
  --out benchmarks/data/campaign-v-native.json
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash-Turbo --name turbo \
  --out benchmarks/data/campaign-v-turbo.json
```

### Configuration

Edit `config/deepriver.env`. The model paths must point at your download; everything else has a reviewed default:

```sh
MODEL_ROOT=/var/lib/deepriver/models/1214/IQ2_XXS
MODEL_HOME=/var/lib/deepriver/models/1214
DSPARK_MODEL=/var/lib/deepriver/models/1214/DeepSeek-V4.1-Flash-1214-DSpark.gguf
MMPROJ_MODEL=/var/lib/deepriver/models/1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf

HOST=127.0.0.1
PORT=8091
SERVED_MODEL_NAME=blackriver-deepriver-flash-1214
CONTEXT=1048576
SESSIONS=1
PREFILL_BATCH=2048
DSPARK_ENABLED=1
VISION_ENABLED=1
MEMORY_PROFILE=maximum
STREAM_EXPERTS=1
CACHE_DISK=/opt/deepriver/cache
CACHE_DISK_BYTES=34359738368
CACHE_RAM_BYTES=4294967296
SERVER_BINARY=/opt/deepriver/bin/gufo
```

Keep these paths absolute: the file is sourced by `start.sh` but parsed rather than expanded by `tools/preflight.py`, so `$VARIABLE` forms do not resolve there.

The full key reference is in `docs/OPERATIONS.md`. Two settings deserve emphasis: `CACHE_RAM_BYTES` is explicit because the engine's `auto` would take half of free RAM and starve the expert cache, and `MEMORY_PROFILE=maximum` is a ceiling-free policy that still resolves against live memory.

### Custom construct prompt (`DEEPRIVER_CONSTRUCT`)

The chat formatter supports an optional process-wide system block without
replacing the compiled DeepSeek V4.1 template (patch `0005`, contributed by
@DravenRayne in PR #12). Point `DEEPRIVER_CONSTRUCT` at a readable, non-empty
text file; `start.sh` exports it from the configuration environment, or pass it
in the server environment:

```sh
DEEPRIVER_CONSTRUCT=/opt/deepriver/construct.txt ./start.sh --yes --wait
```

At the first chat render the file is read once and its trailing newlines are
trimmed. The text is prepended to the initial system block: after the
`Reasoning Effort` line when thinking is enabled, or as the initial system
block when thinking is off. Existing system messages and tool definitions follow
after it with blank-line separation. When the variable is unset or empty, the
rendered prompt is byte-for-byte the stock output.

The file is cached for the lifetime of the server process: restart the server
to pick up edits. If the variable is set but the path is unreadable or the file
is empty, requests fail loudly with HTTP 400 `invalid_prompt` naming the
problem. Construct text participates in the rendered prompt tokens, so prompt
caches for different construct contents are isolated from each other and from
the stock prompt; `/apply-template` shows the exact rendered prompt.

### Memory budgeting

The preflight prints the resolved plan before anything is loaded:

```sh
./start.sh --print-config
```

It shows the dense weights, router copy, KV, prefill workspace, DSpark, vision and Engram staging estimates, the host and GTT room, and the resolved expert cache with its limiter. Profiles are ceilings, never allocations:

| Profile | Headroom | Cap | Intent |
| --- | ---: | ---: | --- |
| `safe` | max(16 GiB, 12% RAM) | 32 GiB | coexist with a desktop or another GPU job |
| `balanced` | 8 GiB | 64 GiB | dedicated use, light desktop |
| `performance` | 6 GiB | 85 GiB | exclusive machine |
| `maximum` | 4 GiB | none | full stack at the calculated maximum |

On this host the resolved cache with the full stack was 89.3 GiB, and the preflight's estimate before launch was in the same range. If memory pressure appears, lower the profile or set `EXPERT_CACHE_BYTES` explicitly; the value is still checked against real free memory. To override, either edit the config or pass `EXPERT_CACHE_BYTES=...` in the environment.

### Start

```sh
./start.sh --dry-run          # every check, resolved configuration, nothing loaded
./start.sh --yes --wait       # launch, then wait for GET /ready
```

`--yes` skips the interactive `type "start"` confirmation but not the gates. `--wait` polls `/ready` for up to `LOAD_TIMEOUT` (900 s), which the first load needs because it seeds 88.96 GiB of experts from the SSD. The script writes `run/deepriver.pid`, `run/deepriver.process.json` and `logs/deepriver-<stamp>.log`, and refuses to start if a tracked instance is already alive.

Expected log milestones:

```
GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)
expert cache: ... GiB
DSpark drafter loaded
vision projector: deferred until first image
load_completed elapsed=...
```

### Health, readiness and smoke test

```sh
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/ready
curl -fsS http://127.0.0.1:8091/v1/models
```

`/health` is liveness, `/ready` becomes 200 only after the model is loaded, and `/v1/models` returns the served identifier and context.

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "blackriver-deepriver-flash-1214",
    "messages": [{"role": "user", "content": "What is the capital of France? Give only the city name."}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

A correct run returns a coherent answer, non-zero `usage.completion_tokens`, and (with DSpark on) non-zero `usage.draft_tokens`. `examples/curl-chat.sh`, `curl-stream.sh`, `curl-tools.sh`, `curl-vision.sh` and `curl-anthropic.sh` are runnable variants of the same requests.

### Stop

```sh
./stop.sh --status
./stop.sh
```

`stop.sh` validates the PID against `/proc`, the recorded start time and the recorded binary before signalling. It sends SIGTERM, waits `STOP_TIMEOUT` (120 s) for prompt-cache writes and GPU release, and escalates to SIGKILL only against the verified process. It never uses `killall` or a process-group kill.

### Troubleshooting

| Symptom | Cause / action |
| --- | --- |
| preflight exit 3 | model files, layout or architecture mismatch; run `tools/model_compat_check.py` |
| preflight exit 4 | not enough memory for the profile; lower it or free memory |
| preflight exit 5 | port already in use |
| preflight exit 6 | another GPU workload (more than 4 GiB foreign GTT); stop it or pass `--allow-coexist` |
| preflight exit 7 | `bin/gufo` missing or unresolved libraries; check `ldd bin/gufo` |
| `no shard holds the Engram table` | wrong directory or incomplete download; shard 3 is the table |
| `Engram shard` error at load | mixed revisions or a missing shard; re-check sizes against the manifest |
| load is very slow | expected on a cold page cache: the SSD streams 8.2 MiB experts |
| decode drops to ~15 tok/s | expert cache not settled after a long prefill; wait or reduce context |
| first image request stalls | vision upload is lazy by design; the 927 MiB tower uploads once |
| `ICU/libwebp development files missing` | run `scripts/bootstrap-deps.sh` |
| CMake cannot find ROCm | `ROCM_PREFIX=/opt/rocm scripts/build.sh` |

### Rollback

Keep the previous binary and configuration before changing either:

```sh
cp bin/gufo bin/gufo.previous
cp config/deepriver.env config/deepriver.env.previous
```

To fall back, stop the server, restore `bin/gufo.previous` and `config/deepriver.env.previous`, and start again. To isolate a regression without changing the model, run the conservative validated shape:

```sh
./start.sh --config config/deepriver.validation.env --yes --wait
```

That profile pins 32K context, one session, `MEMORY_PROFILE=safe` (32 GiB cache), and disables DSpark and vision. It is the 32K fallback, not a reduced model: all experts and the full Engram table are still used.

---

## API usage

The server binds loopback by default and serves OpenAI-compatible `/v1/*`, Anthropic `/v1/messages`, and the operational endpoints.

| Route | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | chat, streaming, reasoning, tools, images |
| `POST /v1/completions`, `/v1/responses` | plain completion, Responses API |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/chat/completions/input_tokens` | token counting |
| `GET /v1/models` | served identifiers, context, capabilities |
| `GET /health`, `/ready` | liveness, readiness |
| `GET /metrics`, `/slots`, `/props` | Prometheus counters, slot state, server properties |

### Chat completion, non-streaming

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "blackriver-deepriver-flash-1214",
    "messages": [
      {"role": "user", "content": "What is the capital of France? Give only the city name."}
    ],
    "temperature": 0,
    "max_tokens": 64
  }'
```

### Chat completion, streaming

```sh
curl -sSN http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "blackriver-deepriver-flash-1214",
    "messages": [
      {"role": "user", "content": "Explain in two sentences why a KV cache makes decoding cheaper."}
    ],
    "temperature": 0,
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

With `stream_options.include_usage`, the final chunk carries the `usage` object. Each chunk's `delta` may contain `content`, `reasoning_content` or `tool_calls`.

### Reasoning

Reasoning is native to the checkpoint. The server-level defaults are `--think auto --reasoning-effort auto`; thinking is on by default with the checkpoint's own effort map (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`). With thinking enabled, the trace is streamed in `delta.reasoning_content` and the answer in `delta.content`; with thinking disabled, no trace is produced. The reasoning trace is not part of `message.content`.

### Tool calling

DeepSeek's native DSML envelope is parsed server-side and surfaced as ordinary OpenAI `tool_calls`; no text substitution is involved.

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "blackriver-deepriver-flash-1214",
    "messages": [
      {"role": "user", "content": "What is the weather in Paris right now? Use the tool."}
    ],
    "temperature": 0,
    "max_tokens": 256,
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }]
  }'
```

The response contains `choices[0].message.tool_calls[]` with `id`, `function.name` and JSON-encoded `function.arguments`. Append the assistant message and a `{"role": "tool", "tool_call_id": ..., "content": ...}` message to continue the loop.

### Image input

Requires `VISION_ENABLED=1`. Images are supplied as data URLs (base64) in an OpenAI content array; the first image request uploads the 927 MiB BF16 tower.

```sh
B64="$(base64 -w0 image.png)"
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"blackriver-deepriver-flash-1214\",
    \"messages\": [{\"role\": \"user\", \"content\": [
      {\"type\": \"text\", \"text\": \"Describe this image in one sentence.\"},
      {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}}
    ]}],
    \"temperature\": 0,
    \"max_tokens\": 256
  }"
```

An image is capped at 1024 language-model tokens. Vision has only been verified with a synthetic 64×64 image; do not treat it as a validated OCR or chart-reading path.

### Prompt cache controls

Each request may set `cache_prompt`:

```json
{"model": "blackriver-deepriver-flash-1214", "cache_prompt": false,
 "messages": [{"role": "user", "content": "..."}], "max_tokens": 1}
```

The default reuses a compatible prefix when one exists. `cache_prompt: false` forces a full prefill and is what the prefill benchmark uses to guarantee unique work. The response reports reused tokens in `usage.cached_tokens`.

### Text adapters (request-scoped LoRA)

Gufo v0.43.0 registers LoRA adapters at startup and selects them per request.
`start.sh` passes the profile's `uncensored` adapter with `--lora PATH` (or
`--lora-scaled PATH:SCALE` when `DS41_LORA_SCALE` is set); multiple adapters
can be registered by repeating the flag or with a CSV row.

```sh
# list registered adapters and their default scales
curl -fsS http://127.0.0.1:8091/lora-adapters

# replace default scales (omitted IDs get scale 0)
curl -fsS -X POST http://127.0.0.1:8091/lora-adapters \
  -H 'Content-Type: application/json' -d '[{"id":0,"scale":1}]'

# per-request override: adapter 0 at 0.5, or stock with scale 0
curl -fsS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"blackriver-deepriver-flash-1214",
       "messages":[{"role":"user","content":"Say OK."}],
       "lora":[{"id":0,"scale":0.5}],"max_tokens":16}'
```

An omitted, `null` or empty `lora` field inherits the registered defaults; a
non-empty list replaces them for that request. Use `[{"id":0,"scale":0}]` to
select stock. Unknown IDs, duplicate IDs, entries without `scale` and lists
longer than the registry return HTTP 400. Each selection has its own cache
compatibility identity, so prompts and restored checkpoints never cross between
stock and adapted selections. Requests with different selections do not share
a decode pass (they serialize per round). The shipped rank-1 AtomicChat
adapter is stored as F16 factors (~230 MiB device memory); `tools/memory_budget.py`
reserves that memory through `--lora`.

### Anthropic Messages

```sh
curl -sS http://127.0.0.1:8091/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "blackriver-deepriver-flash-1214",
    "max_tokens": 256,
    "messages": [
      {"role": "user", "content": "Give three short bullet points about unified memory."}
    ]
  }'
```

### Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8091/v1", api_key="local")

stream = client.chat.completions.create(
    model="blackriver-deepriver-flash-1214",
    messages=[{"role": "user", "content": "Write a Python function that merges intervals."}],
    temperature=0,
    max_tokens=512,
    stream=True,
    extra_body={"stream_options": {"include_usage": True}},
)

for chunk in stream:
    if not chunk.choices:
        continue
    delta = chunk.choices[0].delta
    reasoning = getattr(delta, "reasoning_content", None)
    if reasoning:
        print(reasoning, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

The `api_key` is ignored; the server does not authenticate. Do not expose the port beyond loopback without putting your own access control in front of it: anyone who can reach it can use the model.

### Observability

`/metrics` exposes Prometheus counters including `gufo_slot_prompt_tokens_total`, `gufo_slot_prefill_seconds_total`, `gufo_slot_generated_tokens_total`, `gufo_slot_decode_seconds_total`, `gufo_time_to_first_token_seconds_*`, `gufo_prefix_cache_hits_total` and `gufo_prompt_state_*`. `/slots` and `/props` report per-slot state and server properties. Every chat completion also carries a `Server-Timing` header (`ttft`, `inter_token`, `max_inter_token`) and a `usage` object with `prompt_tokens`, `completion_tokens`, `prompt_tokens_per_second`, `completion_tokens_per_second`, `cached_tokens`, and, with DSpark, `draft_tokens` and `draft_tokens_accepted`.

`tools/stats.py` aggregates HTTP counters, `/proc` memory and GTT into prefill/decode rates, TTFT, ITL, lookup acceptance and cache hit rate; `tools/stats.py --from-log logs/deepriver.log` prints the expert-cache summary that the engine writes only at shutdown. Engram I/O statistics require `DS41_ENGRAM_STATS=1` in the environment, which adds a per-row timer and periodic plus final summaries on stderr. Metrics that the engine genuinely does not expose (a live expert-cache gauge, an Engram latency series) are documented as gaps rather than fabricated.

---

## OpenCode integration

DeepRiver speaks the OpenAI chat-completions dialect, so OpenCode needs only an OpenAI-compatible provider entry. This is the exact contents of `examples/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "deepriver": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "BlackRiver DeepRiver Flash 1214",
      "options": {
        "baseURL": "http://127.0.0.1:8091/v1"
      },
      "models": {
        "blackriver-deepriver-flash-1214": {
          "name": "DeepSeek V4.1 Flash 1214 (local, gfx1151)",
          "tool_call": true,
          "reasoning": true,
          "attachment": true,
          "limit": {
            "context": 1048576,
            "output": 32768
          }
        }
      }
    }
  }
}
```

Merge the `provider.deepriver` block into your own `opencode.json` rather than replacing the file; the repository ships it as an example and never writes to your configuration.

Notes that matter in practice:

- **Model id.** `blackriver-deepriver-flash-1214` is the served identifier (`--served-model-name`). It must match `provider.deepriver.models` exactly.
- **Reasoning.** Streaming deltas carry `reasoning_content` next to `content`; keep `reasoning: true` so the client renders the trace separately. Thinking can be disabled server-side with `THINK=off`.
- **Tools.** `tool_call: true` enables the native DSML parser. Tool calls arrive incrementally and validate as JSON; a rejected or truncated call is the model's, not a text-scraping artifact.
- **Vision.** `attachment: true` allows image parts. The first image request pays the one-time vision upload; text-only sessions never allocate the tower.
- **Context accounting.** The advertised limit is the native 1,048,576 tokens, but retrieval quality beyond 32K is not validated. For engineering work, keep sessions well below that until the long-context behaviour has been measured on your workload.
- **Concurrency and latency.** `--sessions 1` means one request at a time, so parallel tool calls and background subagents queue rather than run concurrently. First token after a long pause pays expert-cache misses; the 4 GiB RAM and 32 GiB disk prompt caches make repeated turns of the same conversation cheap.

---

## Engineering improvements

`scripts/prepare-source.sh` applies the complete four-patch BlackRiver series
(0001–0004) to upstream Gufo 0.43.0 (`b4ffa66`). Upstream v0.43.0 already
supplies request-scoped text LoRA (#2092), 16K-row partial-mapped wide prefill
and burst expert reads (#2047), DeepSeek's pinned V4.1 chat templates and
tokenizer v2 control handling (#2053/#2072/#2073/#2104), the faster
router/prefill-attention/indexer kernels (#2126), decode/prefill improvements
for Q2_K_XL/IQ2_XXS (#2116), decode eviction size-class retention (#2017) and
the image-scratch admission fixes (#2102). The four BlackRiver patches preserve
the v0.4.1 capabilities on that base and are summarised here. See
`docs/NATIVE.md`, `docs/STREAMING.md`, `docs/TURBO.md`,
`docs/OPTIMIZATIONS.md`, `docs/MEMORY-BUDGET.md` and `PROJECT_STATUS.md` for
mechanisms, measurements and experimental limits.

### 0001 — MXFP8 dense kernels, indexer and logit margin

**Motivation.** The lossless native backbone stores dense matrices and the
indexer query projection in MXFP8 (33 bytes per 32 values: an E8M0 exponent
plus 32 E4M3 values). Upstream's default paths read MXFP8 through a narrow
decode kernel and cannot run wide MXFP8 prefill efficiently; the adaptive
DSpark policy also needs a cheap top1–top2 logit margin.

**Mechanism.** `ds41_dense_f16.hip.cpp` adds an MXFP8 wide path and a
matrix-core FP16 path for batched dense projections (Q5_K, Q6_K, Q8_0 and
MXFP8), with exact FP16 scale conversion and FP32 accumulation. `ds41_gemv.hip.cpp`
adds the MXFP8 dense GEMV and indexer kernels; `ds41_v41.hip.cpp` adds the
`ds41_v41_logit_margin` kernel and the MXFP8 dispatch used by the decoder;
`extension.cmake`/`extension.json` register the native GEMV, MMQ-typed,
shard-layout and expert-verify tests/probes.

**Correctness.** `deepseek41flash_native_gemv_test` compares MXFP8 and MXFP4
GEMV against an independent CPU decode; `mmq_typed_test` covers the typed
dispatcher; native N=4/8 batch logits equal serial bit-for-bit and the logit
margin kernel test covers ties, single finite and normal rows.

### 0002 — Native Engram/shard layout, F32 routers and store readiness

**Motivation.** The 1214 mixed build places the 103.00 GiB Engram table in
shard 3 of 7, and the native checkpoint keeps its Engram table in a separate
external file. Upstream and the reference extension assumed the table was the
last shard or embedded; the native backbone also keeps F32 routers and an MXFP8
indexer query that the mixed layout does not exercise.

**Mechanism.** `runtime/shard_layout.{h,cpp}` probes GGUF headers and identifies
the table shard by content (a table-only shard with supported row type and
consistent split bookkeeping); `model_data.cpp` opens either the embedded table
or the external `DS41_ENGRAM_PATH` table and validates external layout/size.
`DS41_F32_ROUTERS=1` keeps native F32 routers; the indexer accepts MXFP8
query weights; `runtime/expert_store.{h,cpp}` exposes the BlackRiver
sub-expert readiness API (`PartsReady`, `DemandDone`, `DemandFailed`,
`ResidentFraction`) used by the wave overlap and adaptive DSpark.

**Correctness.** `deepseek41flash_shard_layout_test` covers discovery and
ambiguity errors (table not last, table-only shards, split bookkeeping,
unsupported row types); `deepseek41flash_expert_store_test` covers store
readiness/eviction. Native checkpoints with external Engram load as a 9-shard
backbone plus external table.

### 0003 — Sub-expert streaming waves, lookahead, stats/imatrix and 16-worker store

**Motivation.** A streamed layer waits on NVMe reads before its routed experts
can run. Waiting for complete experts serialises the read with all compute;
inspection of long-context reads also needed visibility, and the rebuilt Turbo
tooling needs an activation imatrix.

**Mechanism.** `expert_stream/store.cpp` tags demand tasks by expert/piece and
publishes per-piece readiness bits; `v41_decode.cpp` overlaps gate/up waves as
pieces 0+1 land and down projections as piece 2 lands for small batches, with
a deterministic 8 MiB lookahead threshold (`DS41_ENGRAM_STATS`,
`DS41_IMATRIX_DUMP` activation capture, and MXFP8 decode dispatch). The store
keeps upstream's burst-read logic (512 KiB tasks for phases <=128 MiB) but uses
**16 read workers** rather than upstream's 32: on the reference host 32 workers
regressed streamed Native 4K prefill from ~294 to ~142 tok/s and speculative
verification by roughly 30%. The v0.4.1 wave-readiness rescan (formerly patch
0027) is retained.

**Correctness.** `expert_stream_test` covers piece readiness, prefetch
cancellation/isolation, demand failures and mixed-class slot reuse;
`expert_verify_bench_test` verifies batched expert GEMV/SwiGLU against serial
rows; live native prefill/decode and speculative verification were re-tested
after the worker revert.

### 0004 — DSpark BF16/adaptive depth, Engram identity, lazy vision and wide policy

**Motivation.** The 1214 DSpark drafter stores grouped attention output `o_a`
as BF16 and `markov_w2` as BF16; the adaptive depth policy benefits from the
logit margin and target cache residency; an external Engram file must
participate in the prompt-cache compatibility identity; the BF16 vision tower
should not be uploaded for text-only sessions; and upstream's wide-prefill
gate skipped the 16K-row pass on cache-heavy models where wider passes still
win.

**Mechanism.** `v41_dspark.cpp` adds the BF16 grouped projection and Markov
BF16 quantization paths, carries top1–top2 margin/confidence through the
draft request, and `v41_session.cpp` combines learned confidence, margin and
expert-cache residency into adaptive draft width and verification cost.
`runner.cpp` adds the external Engram SHA-256 identity sidecar in the
compatibility key, lazy vision upload under `std::call_once`, and the
BlackRiver wide-prefill policy: every prompt that wants a wide pass gets one
(partial mapping keeps memory proportional to the prompt; the expert store
releases memory back to it when tight). The old v0.4 persistent prewarm is
superseded by upstream's partial mapping; mapping a 4K prompt costs ~0.14–0.57 s
on this host, while keeping the wide pass recovers ~30% of 4K Flash prefill
versus upstream's gate.

**Correctness and measurements.** Request-scoped LoRA (upstream #2092) was
validated on Native with external Engram and compact DSpark: `/lora-adapters`
registers multiple IDs; request `lora` selections at scales 0/0.5/1, subsets,
combined adapters and streaming work; invalid duplicate/unknown/missing-scale
selections return 400; each selection has its own component-cache identity;
concurrent selections complete correctly. Native 256K/1M and long-context
measurements are recorded in `docs/VALIDATION.md` and the benchmark records.

### What is whose

| Area | Origin | Notes |
| --- | --- | --- |
| HIP kernels, 40-layer decoder, MoE, attention, hyper-connections, Engram kernels, vision tower, tokenizer v2/template pins | upstream Gufo 0.43.0 (`b4ffa66`) | MIT; base engine plus request-scoped LoRA (#2092), 16K partial-mapped wide prefill/burst reads (#2047), template/tokenizer fixes |
| DSpark three-stage drafter algorithm, verification, Markov rerank | upstream Gufo + BlackRiver adaptive policy | MIT; 1214 drafter is DeepSeek's model |
| Prompt cache, scheduler, sampling, tokenizer, OpenAI/Anthropic HTTP surface | upstream Gufo | MIT |
| Model architecture, weights, tokenizer, chat template, DSML tool syntax | DeepSeek / AtomicChat | weights are not distributed here |
| MXFP8 dense GEMV/matrix-core/indexer, logit-margin kernel, test/probe registrations | BlackRiver patch 0001 | MIT, in `patches/` |
| Content-based Engram/shard discovery, external Engram layout, F32 routers, store readiness API | BlackRiver patch 0002 | MIT, in `patches/` |
| Sub-expert streaming waves, deterministic lookahead, Engram I/O stats, activation imatrix dump, MXFP8 dispatch, 16-worker burst store | BlackRiver patch 0003 | MIT, in `patches/` |
| BF16 drafter projection/Markov path, adaptive DSpark margin/residency, external Engram SHA identity, lazy vision upload, always-on wide-prefill policy | BlackRiver patch 0004 | MIT, in `patches/` |
| Custom Turbo brquant quantization, activation imatrix, zero-1-bit recipe planner and disk guard | BlackRiver | MIT, in `tools/turbo/` (Turbo experimental; no weights committed) |
| Launcher, preflight, memory budget, benchmark campaign, validation evidence | BlackRiver | MIT, in `scripts/`, `tools/`, `benchmarks/` |
| BF16/FP16 dense weights with FP32 accumulation | upstream Gufo (StrixFold-inspired in the wider ecosystem) | used by the 1214 drafter/dense paths |
| 256-token prompt checkpoints | StrixFold-inspired, not adopted for 1214 | this build uses Gufo's component continuation cache |
| AIO / `O_DIRECT` for Engram rows | considered, rejected | 144-byte rows would defeat direct I/O; buffered positioned reads plus `FADV_RANDOM` |
| Expert pruning/merging/skipping or Engram requantization | rejected | would change model quality; all 384 experts and the original tables are preserved |
| Assuming the Engram table is the last shard | rejected | fails on this checkpoint; discovery replaces the assumption |
| Treating cache capacity as measured retrieval | rejected | configured context and measured needle results are reported separately |
| Claiming sampled speculation is distributionally equivalent | rejected | RNG streams differ; not proven |
| Remaining limitations | open | see the list below |

### Remaining limitations

- Long-context evidence is single-fact needle retrieval, not general long-context quality: v0.5 passed 32K (3/3 depths 0.1/0.5/0.9), 64K (3/3), 128K (1/1), 256K (1/1) and 1M (`1M (1/1; 1,042,076 tokens, TTFT 1,653.9 s = 630.1 tok/s, 1,656.3 s total, answer found)`) on Native; other tasks, depths and multi-fact synthesis were not measured.
- Decode throughput is residency-sensitive. After a long prefill on Native, route hits were 67–75% and host wait 0.5–0.7 s/token in the 4-turn 32K agent workload (decode 0.9–1.5 tok/s); the first requests after a process start also run below steady state.
- Development throughput targets (Flash 40+, Turbo 30–40, Native 12–15 tok/s) remain targets; not all are reached on this host, and Turbo remains experimental.
- Sampled speculative decoding is not proven distributionally equivalent; greedy equivalence is tested (see `docs/VALIDATION.md`).
- Turbo's zero-1-bit quantization sometimes fails tool-call formatting; features pass on Flash and Native.
- Vision is verified with a synthetic image (the v0.5 suite answers `Blue`); OCR/chart reading is not validated.
- Engram retrieval quality (as opposed to I/O cost) is not measured.

---

## Repository layout

```
/opt/deepriver/
├── start.sh                  preflight, confirm, launch, wait for /ready
├── stop.sh                   identity-checked SIGTERM, verified SIGKILL only
├── README.md  LICENSE
├── config/
│   ├── deepriver.env         default full-stack configuration
│   ├── deepriver.validation.env  32K, safe cache, DSpark/vision off
│   └── model-manifest.json   pinned sizes and SHA-256 per model file
├── patches/                  patch series 0001..0004
├── scripts/                  bootstrap-deps, prepare-source, build,
│                             build-watch, test-loader, check-static,
│                             write-deps-env, convert-native, validate-native-smoke
├── tools/                    preflight.py, memory_budget.py,
│                             model_compat_check.py, gguf_inspect.py,
│                             layout_check.cpp, stats.py, convert/, turbo/
├── bench/                    bench.sh / bench.py workload harness
├── benchmarks/               campaign.py + data/ (raw JSON, index.csv)
├── benchmarks/               campaign harness, profile_bench, data/ records, evidence/ logs
├── docs/                     ARCHITECTURE, COMPATIBILITY-1214, NATIVE, STREAMING,
│                             TURBO, MEMORY-BUDGET, BUILD, VALIDATION, BENCHMARKS,
│                             METRICS, OPERATIONS, THIRD_PARTY
├── examples/                 curl-chat, curl-stream, curl-tools,
│                             curl-vision, curl-anthropic, opencode.json
├── reports/                  engineering reports, legacy Turbo records and handoffs
├── tests/                    shard-layout and tool tests
├── lib/gufo/                 engine SDK headers
├── vendor/gufo/              pinned upstream checkout (submodule)
├── vendor/UPSTREAM           commit, version, licences, reference extension
├── share/                    installed engine data
└── deps/, build/, bin/, logs/, run/, cache/   generated (ignored)
```

---

## Credits and licensing

DeepRiver is MIT-licensed; see `LICENSE`. Copyright (c) 2026 BlackRiver.

- **Gufo** — the inference engine. Upstream [gufo-org/gufo](https://github.com/gufo-org/gufo), MIT, pinned at commit `b4ffa663343bc76d565d554a91a4985e8fe005e7`, version 0.43.0. The HIP kernels, decoder graph, expert streaming, DSpark runtime, prompt cache, scheduler, tokenizer and HTTP surface are Gufo's work. DeepRiver applies a four-patch series (0001–0004) and does not reimplement the base inference engine; the Turbo quantizer uses llama.cpp ggml quantizers and brquant code in `tools/turbo/`.
- **franzmoca/ds41-gufo-extension** — secondary reference for the DeepSeek V4.1 extension, MIT, commit `1475651c776495cb5017b7adb26a0575f303a4aa`, version 0.7.0. Not vendored; used as a cross-check. Its Engram-last assumption is the one this project had to replace.
- **AtomicChat** — the GGUF quantization, `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, revision `253fc5128d161f8824a2f3a52f7335dfdf71685f`. The IQ2_XXS backbone and IQ4_NL Engram are their build; DeepRiver performs no additional quantization of the Flash profile. The native lossless backbone is converted bit-for-bit from the official safetensors by `scripts/convert-native.sh`; the experimental Turbo candidate uses `brquant` and is not distributed here.
- **DeepSeek** — the model architecture, weights, tokenizer, chat template, DSpark drafter and DSML tool syntax. The model is distributed under its own licence in the model repository, not here.
- **StrixFold / TensorFold** — inspiration for several systems techniques considered in this project (BF16/FP16 dense weights with FP32 accumulation, prompt checkpoints, direct/asynchronous I/O, prefill splitting, L2 prefetch, adaptive drafting). The table in [Engineering improvements](#engineering-improvements) states which were adopted, which were not, and where they live; no code was copied from those projects.
- **llama.cpp** — the quantized GEMV/MMQ kernels vendored inside Gufo, MIT; the class-LRU eviction policy is after llama.cpp's ClassLRU.
- **ROCm / HIP / hipBLAS / rocBLAS** — AMD, MIT/NCSA, not redistributed. **ICU** (Unicode License) and **libwebp** (BSD-3-Clause) are system/build dependencies, not redistributed.

**Model weights are not distributed in this repository and are not covered by its MIT licence.** The checkpoint, drafter and vision projector are downloaded separately from AtomicChat at the pinned revision and remain subject to their own licence, which is included with the model files. This project claims no authorship of the model architecture, the weights, the HIP kernels or the DSpark algorithm.

Third-party licence texts are preserved in `vendor/gufo/LICENSE`, `vendor/gufo`'s `THIRD_PARTY_NOTICES.md`, `share/gufo/licenses/` and in the model directory.

---

## Citation

If you reference this work, cite the repository (replace `<owner>/<repo>` with the published URL) and the upstream engine it depends on:

```bibtex
@misc{blackriver_deepriver_2026,
  title        = {BlackRiver DeepRiver Flash Server: DeepSeek V4.1 Flash 1214
                  on a single 128 GB gfx1151 machine},
  author       = {{BlackRiver}},
  year         = {2026},
  version      = {v0.5.0},
  note         = {Expert streaming, SSD-backed Engram, DSpark speculative
                  decoding and persistent prompt caching for the full
                  232 GiB checkpoint. MIT licence; model weights not included.},
  howpublished = {\url{https://github.com/<owner>/<repo>}}
}

@misc{gufo_0430,
  title        = {Gufo: an inference engine for AMD Strix Halo (gfx1151)},
  author       = {{Gufo contributors}},
  year         = {2026},
  version      = {0.43.0},
  note         = {Commit b4ffa663343bc76d565d554a91a4985e8fe005e7, MIT},
  howpublished = {\url{https://github.com/gufo-org/gufo}}
}
```

When quoting a performance number, quote the conditions with it: one machine, the hardware table above, 1,048,576-token context, one session, expert cache 89.3 GiB, greedy decoding, thinking disabled, and the warm/cold distinction. A decode rate without its cache state is not reproducible.

