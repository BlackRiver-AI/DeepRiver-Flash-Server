# BlackRiver DeepRiver Flash Server

## One laptop. One million tokens. Every expert.

A local, OpenAI-compatible inference server that runs the complete DeepSeek V4.1 Flash 1214 checkpoint — all 384 routed experts in 40 layers, a 1,048,576-token context and a 103.00 GiB SSD-backed Engram table — on a single 128 GB AMD Strix Halo machine.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3](https://img.shields.io/badge/python-3-3776AB)](https://www.python.org/)
[![ROCm 7.15](https://img.shields.io/badge/ROCm-7.15-ED1C24)](https://rocm.docs.amd.com/)
[![gfx1151](https://img.shields.io/badge/GPU-gfx1151-1F6FEB)](#hardware-measured)
[![Model](https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214-4B32C3)](#model-configuration)
[![Version](https://img.shields.io/badge/version-v0.4.1-success)](#status)

DeepRiver is not a new inference engine. It is the upstream Gufo engine at a pinned commit, a 25-patch series that makes that engine load and serve this exact checkpoint (and its lossless native backbone) correctly, a custom quantization and streaming toolchain, and the operational tooling needed to run it reproducibly on one machine. The HIP kernels, the model architecture, the DSpark drafter algorithm, the vision tower and the model weights are upstream and third-party work; the patch series, the launcher, the preflight/budget/bench tooling and the validation and benchmark campaigns are BlackRiver's.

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

---

## Status

Validated means a recorded run with captured evidence in this repository; it does not mean "should work". Stable v0.4.1 results are on `main`; the historical v0.3.2 release results remain below, and `v0.4-dev` stays public for follow-up development.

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

### Stable v0.4.1 (main) and continuing v0.4-dev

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

Every benchmark in this README was taken on this machine with the full 1M context, one session, `--stream-experts`, an expert cache resolved from live memory (95,907,853,231 B = 89.3 GiB in the configuration reported below), `PREFILL_BATCH=2048`, `--think auto --reasoning-effort auto`, DSpark enabled where stated, and `MEMORY_PROFILE=maximum`.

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
- Engine: [gufo-org/gufo](https://github.com/gufo-org/gufo) at `adb90a3618869d27ec94d10908324d899527f7b2`.

---

## Architecture

DeepRiver is a thin product layer over the Gufo `gfx1151` engine. `start.sh` and `stop.sh` are operator entry points; the engine does all model work. The patch series changes one engine concern (content-based shard/Engram discovery) and adds four narrowly scoped fixes plus one instrumentation patch; it adds no kernels of its own.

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

### V0.4 campaign V measurements (2026-12-17)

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

The build must end with `gufo version 0.42.0-deepriver (adb90a3618869d27ec94d10908324d899527f7b2)`, a `bin/gufo` with gfx1151 code objects and no unresolved shared libraries.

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

`scripts/prepare-source.sh` applies the complete patch series (0001–0027) from `vendor/gufo` in order. Patches 0001–0006 are summarised here; the v0.4 series (0007–0027) adds LoRA, external MXFP8 Engram, native MXFP4/MXFP8 kernels, wide prefill, streaming waves, adaptive DSpark and MXFP8 matrix cores. See `docs/NATIVE.md`, `docs/STREAMING.md`, `docs/TURBO.md`, `docs/OPTIMIZATIONS.md` and `PROJECT_STATUS.md` for mechanisms, measurements and experimental limits.

### 0001 — Content-based Engram discovery

**Motivation.** The 1214 build places the 103.00 GiB Engram table in shard 3 of 7. Upstream and the reference extension both take `shards.back()`, so the loader either mapped the table as backbone (110 GB of resident mapping) or failed outright.

**Mechanism.** A new `runtime/shard_layout.{h,cpp}` probes each shard's GGUF header and returns `{backbone_paths, engram_path}`. The table shard is identified by content: exactly one shard holding only `per_layer_token_embd.weight`, as a 2-D table with a supported row type (IQ4_NL, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, MXFP4, MXFP8) and consistent `split.*` bookkeeping. `model_open` maps only the backbone shards; `engram_open` maps the table alone, checks the row count from the per-head bucket sizes, and sets `POSIX_FADV_RANDOM`.

**Correctness.** Ambiguity is an error, not a guess: two table shards, a table shard carrying other tensors, inconsistent split counts, a non-2-D table, an unsupported row type, or a single-shard split all abort with a message. The upstream layout (table last) remains supported, and `tests/shard_layout_test.cpp` covers ten synthetic cases. `tools/layout_check` runs the same discovery against the real files.

**Measured impact.** Without this patch the checkpoint does not load at all. With it, load completes in 91,687 ms and 101,981 ms in two recorded runs, with the log line `Engram table in shard 3 of 7, 6 backbone shard(s)`.

### 0002 — BF16 grouped projection for the DSpark drafter

**Motivation.** The 1214 drafter stores its grouped attention-output projection (`o_a`) as BF16, while the backbone's equivalent is Q5_K. The grouped MMQ dispatcher is quantized-weight-only and has no BF16 case, so the drafter's output projection fell through to a path that could not handle it.

**Mechanism.** A new `ds41_v41_matmul_bf16_batch` kernel reads each BF16 weight row once for up to eight tokens and keeps one FP32 accumulator per token. It is the single-token `matmul_bf16` reduction order, tiled over K and lane-reduced identically, with the group slice selected per token (`x` is `[token][group][k]`, `out` is `[token][group][lora]`). `v41_dspark.cpp` dispatches `o_a.type == BF16` to it before the Q4_K grouped MMQ branch.

**Correctness.** A token's result does not depend on which other tokens share the launch: the weight decode, K-tile order and shuffle reduction are the single-token kernel's, and the comment in the kernel states that invariant. That is what makes batched verification of drafted rows equivalent to verifying them one at a time, which greedy byte-equality then confirms end to end.

**Measured impact.** DSpark became usable on this checkpoint; the combined DSpark stack lifts warm code decode from 19.75 to 34.06 tok/s and reasoning from 19.42 to 31.65 tok/s. The split between 0002 and 0004 was not isolated, so no per-patch share is claimed.

### 0003 — Persistent wide-prefill mapping

**Motivation.** The wide prefill rows are about 1.37 GiB of GPU-mapped tail pages plus pinned host rows. Creating them on the first long prompt, after the expert cache had filled the host, cost 91 ms to 189,424 ms per acquire (19 acquires, 344,684 ms in one session, median 245 ms); V0.1 also unmapped them after every prefill (23–120 ms each time).

**Mechanism.** Two changes. `prepare_wide` creates and pins the tail pages, Engram wide rows and embedding rows during `make_activations`, while the host is still empty, and `MapWideScratch` then only switches views. `WidePrefill` keeps the mapping across consecutive agent turns, releases it only after a 30-minute idle (`kWidePrefillRetention`), and still releases it when a later acquire needs the memory. A failed acquire is still refused for the rest of that prompt, so a transient pressure episode cannot release the cache every turn.

**Correctness.** The mapping is a prepared view over the same buffers; retention changes lifetime, not contents. `wide_prepared` is reset on release, so a later acquire either reuses a valid mapping or recreates it exactly as before. Failure leaves the session on the narrow batch rather than corrupting state.

**Measured impact.** First map latency fell from 124,731.021964 ms to 0.055 ms, and the per-prefill unmap disappeared. For agent sessions this removes a multi-second stall from the first long turn after the cache has settled.

### 0004 — BF16 Markov drafter weight path

**Motivation.** `markov_w2` is `[256, 129280]` in the 1214 drafter. The on-GPU Q4 quantizer for the Markov rerank assumed F16 input, so a BF16 tensor was reinterpreted as half precision, producing wrong scales for the rerank.

**Mechanism.** `quantize_markov_q4_kernel` is templated on the source type and converts BF16 with `__uint_as_float(h << 16)` or F16 with a native load. The public entry takes a `bf16` flag, and the model loader now recognizes BF16 as a valid `markov_w2` source when the destination shape matches `[rank, vocab]`. The quantized result is 18.6 MB for 129,280 rows at 144 B per row (4-bit quants plus FP16 scales), which fits gfx1151's 32 MiB MALL across sequential slots.

**Correctness.** The quantizer's arithmetic is unchanged for F16; only the element interpretation is selected at compile time. The shape guard still requires `k == markov_rank` and `rows == vocab`, so a differently shaped BF16 tensor is not silently accepted. The rerank then operates on the same Q4 approximation as before, now built from the correct values.

**Measured impact.** With 0002, DSpark acceptance is 89–96% on code, 79–87% on reasoning and 44–61% on prose, and greedy output is byte-identical to the same binary with speculation disabled. The 18.6 MB working set stays inside MALL, so the rerank does not add a memory-bound pass over the full vocabulary weights.

### 0005 — Engram I/O instrumentation

**Motivation.** Engram reads are positioned I/O inside the decoder. Before this patch there was no timer around them, so host wait on 48 rows per token was invisible and any claim about Engram cost would have been speculative.

**Mechanism.** With `DS41_ENGRAM_STATS=1`, the reader counts jobs, rows and bytes, times the `ReadFileAt` call and the dequantize step per row, and times the caller's wait on the batch ticket. It logs an interval summary every 2 s and a final `total` line at close. Without the variable the atomics and clocks are not touched.

**Correctness.** Instrumentation is additive and disabled by default; the read path is byte-for-byte the same, and the timing brackets only the read and dequant calls. Counters are relaxed atomics, so they cannot reorder the I/O. The numbers are wall-clock CPU time per row, which is what a reader needs to attribute the cost.

**Measured impact.** A 17.7K-token prompt read 783,264 rows / 107.6 MiB at 7.32–7.50 µs/row read CPU and 0.63 µs/row dequant, with 0.00 ms host wait. That establishes that Engram is not a stall source at this prompt size; it does not measure retrieval quality.

### 0006 — Lazy vision upload

**Motivation.** The BF16 vision tower is 927 MiB. Uploading it at load permanently removed that memory from the expert cache for text-only sessions, which are the common case.

**Mechanism.** `PrepareVision` at load is removed. `EnsureVisionUploaded` runs under `std::call_once` from `PrepareImagePrompt`, so the tower is hashed and uploaded on the first image request and never for a text-only session. The load log now records the deferral.

**Correctness.** The upload happens before prompt expansion, so the image path never observes a half-uploaded tower. `std::call_once` makes concurrent first images upload exactly once, and a failed upload propagates as an error instead of a partially initialized encoder.

**Measured impact.** 927 MiB (1.41 GiB with encoder scratch in the budget estimate) stays available to the expert cache until an image arrives. Vision itself has only been verified with a synthetic 64×64 image, so this patch changes residency, not validated image quality.

### What is whose

| Area | Origin | Notes |
| --- | --- | --- |
| HIP kernels, 40-layer decoder, MoE, attention, hyper-connections, Engram kernels, vision tower | upstream Gufo 0.42.0 (`adb90a3`) | MIT; DeepRiver adds no kernel |
| DSpark three-stage drafter algorithm, verification, Markov rerank | upstream Gufo | MIT; the 1214 drafter is DeepSeek's model |
| Prompt cache, scheduler, sampling, tokenizer, OpenAI/Anthropic HTTP surface | upstream Gufo | MIT |
| Model architecture, weights, tokenizer, chat template, DSML tool syntax | DeepSeek / AtomicChat | weights are not distributed here |
| Engram shard discovery, BF16 drafter projection, Markov BF16 quantizer, wide-prefill retention and prewarm, Engram I/O instrumentation, lazy vision upload | BlackRiver patch series 0001–0006 | MIT, in `patches/` |
| LoRA runtime, external MXFP8 Engram, native MXFP4/MXFP8 decode + wide prefill, indexer MXFP8, branchless E2M1, sub-expert streaming waves, deterministic lookahead, adaptive DSpark, MXFP8 dense matrix cores, wave readiness fix | BlackRiver patch series 0007–0027 | MIT, in `patches/` |
| Custom Turbo brquant quantization, activation imatrix, zero-1-bit recipe planner and disk guard | BlackRiver | MIT, in `tools/turbo/` (Turbo experimental; no weights committed) |
| Launcher, preflight, memory budget, benchmark campaign, validation evidence | BlackRiver | MIT, in `scripts/`, `tools/`, `benchmarks/` |
| BF16/FP16 dense weights with FP32 accumulation | upstream Gufo (StrixFold-inspired in the wider ecosystem) | used by the 1214 drafter path; not introduced here |
| 256-token prompt checkpoints | StrixFold-inspired, not adopted for 1214 | this build uses Gufo's component continuation cache; no 256-token cadence was measured |
| AIO / `O_DIRECT` for Engram rows | considered, rejected | 144-byte rows would defeat direct I/O; buffered positioned reads plus `FADV_RANDOM` measured at 7.32–7.50 µs/row |
| Prefill split / wide batch rows | adopted in a different form | patch 0003 keeps narrow and wide rows and prewarms the wide set; it does not split a prompt by token count |
| L2 prefetch | not adopted | gfx1151's 32 MiB MALL is used by the Q4 Markov working set; no L2 prefetch experiment was measured |
| Adaptive draft switching | not adopted | DSpark's acceptance head and Markov rerank rank drafts; switching between draft sources was not measured |
| Expert pruning/merging/skipping or Engram requantization | rejected | would change model quality; all 384 experts and the original IQ4_NL table are preserved |
| Assuming the Engram table is the last shard | rejected | fails on this checkpoint; discovery replaces the assumption |
| Treating the 1M context as validated retrieval | rejected | allocation is not retrieval; beyond 32K is unmeasured |
| Claiming sampled speculation is distributionally equivalent | rejected | RNG streams differ; not proven |
| Remaining limitations | open | 1M retrieval beyond 32K, sampled equivalence, vision quality, tool reliability, single session |

### Remaining limitations

- 1M context is allocated and accepted; retrieval beyond 32K tokens is not validated.
- Decode throughput is residency-sensitive: the first requests after a process start run at 55-75% of steady state while the cache settles. A long prefill alone does not cause this.
- Sampled speculative decoding is not proven distributionally equivalent.
- Vision is verified only with a synthetic 64×64 image.
- Disk prompt cache writes about 12 MB per short request.
- Tool calling has a parser and a smoke workload but no recorded multi-turn reliability campaign.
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
├── patches/                  patch series 0001..0027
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

- **Gufo** — the inference engine. Upstream [gufo-org/gufo](https://github.com/gufo-org/gufo), MIT, pinned at commit `adb90a3618869d27ec94d10908324d899527f7b2`, version 0.42.0. The HIP kernels, decoder graph, expert streaming, DSpark runtime, prompt cache, scheduler, tokenizer and HTTP surface are Gufo's work. DeepRiver applies a 25-patch series and does not reimplement the base inference engine; the Turbo quantizer uses llama.cpp ggml quantizers and brquant code in `tools/turbo/`.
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
  version      = {v0.4.1},
  note         = {Expert streaming, SSD-backed Engram, DSpark speculative
                  decoding and persistent prompt caching for the full
                  232 GiB checkpoint. MIT licence; model weights not included.},
  howpublished = {\url{https://github.com/<owner>/<repo>}}
}

@misc{gufo_0420,
  title        = {Gufo: an inference engine for AMD Strix Halo (gfx1151)},
  author       = {{Gufo contributors}},
  year         = {2026},
  version      = {0.42.0},
  note         = {Commit adb90a3618869d27ec94d10908324d899527f7b2, MIT},
  howpublished = {\url{https://github.com/gufo-org/gufo}}
}
```

When quoting a performance number, quote the conditions with it: one machine, the hardware table above, 1,048,576-token context, one session, expert cache 89.3 GiB, greedy decoding, thinking disabled, and the warm/cold distinction. A decode rate without its cache state is not reproducible.

