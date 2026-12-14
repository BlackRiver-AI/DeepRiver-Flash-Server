# Architecture

BlackRiver DeepRiver Flash Server is a thin, explicit product layer around the
Gufo `gfx1151` engine:

```
start.sh / stop.sh                operator entry points (no model work)
        │
        ▼
gufo  (upstream 0.42.0 + DeepRiver patch)
 ├── HTTP server            OpenAI /v1/*, Anthropic /v1/messages, /health, /ready,
 │                          /metrics, /props, prompt-cache manager
 ├── text runner            sessions, scheduler, sampling, DSpark, prompt lookup,
 │                          reasoning/tool contracts, vision prompt assembly
 └── deepseek41 provider
      ├── runtime/model_data.cpp   GGUF open, metadata validation, weight binding,
      │   ├── shard_layout.cpp     ← DeepRiver: content-based Engram discovery
      │   └── engram_open          table mmap, row reader, fadvise(RANDOM)
      ├── runtime/v41_decode.cpp   40-layer decoder graph, KV sources, indexer,
      │                            Engram lookup, FP4 KV, prompt batches
      ├── runtime/v41_session.cpp  per-session state, snapshots, restoration
      ├── runtime/v41_dspark.cpp   3-stage drafter, verification, Markov rerank
      ├── runtime/expert_store.cpp routed-expert cache over HIP expert_stream
      ├── kernels/rocm/*.hip.cpp   gfx1151 kernels (GEMV/MMQ, attention, MoE,
      │                            hyper-connections, Engram, vision)
      └── vision/encoder.hip       deepseek41v vision tower + 3×3 aligner
```

DeepRiver changes **one** engine concern (shard/Engram discovery) and adds no
kernels. Everything else is upstream behaviour at a pinned commit.

---

## 1. Load sequence

1. `start.sh` runs `tools/preflight.py`: pinned file sizes, layout, full
   architecture/tensor check, memory budget, port, foreign GPU workloads,
   binary and its shared libraries. Nothing is loaded.
2. On confirmation the server starts; the provider probes
   `general.architecture == deepseek41`.
3. `ds41_engine_open`:
   * resolves the shard list from `-00001-of-0000N.gguf`;
   * `deepriver::DiscoverLayout` reads each shard's GGUF header, requires
     exactly one table-only Engram shard, validates split bookkeeping and
     returns `{backbone_paths, engram_path}`;
   * `model_open(backbone)` maps only the six backbone shards (plus the
     metadata shard) — the 103 GiB table is never part of the resident map;
   * `config_validate_model` checks every semantic metadata value;
   * `weights_bind` binds the fixed tensor schema and validates every shape and
     type;
   * `engram_open` maps the table alone, checks `split.tensors.count`, the row
     count from the metadata bucket sizes, the row type, and sets
     `POSIX_FADV_RANDOM`;
   * DSpark (if configured) is opened and shape-validated the same way.
4. With `validate_only` (the probe tool) the engine stops here: **no GPU
   initialisation, no allocation**. This is the Phase A loader check.
5. Otherwise ROCm initialises, dense weights upload, routers are narrowed to
   BF16, and the expert store is sized from available memory.

Failure is always explicit: unsupported, ambiguous or inconsistent structures
throw and the server exits; nothing is guessed.

---

## 2. Memory model

Strix Halo is unified-memory: there is no separate VRAM pool. The engine treats
memory in three classes.

| Class | Contents | Where |
| --- | --- | --- |
| Device-resident | dense weights, shared experts, routers, attention, Engram gates, KV, scratch | GPU-accessible allocations |
| Host-mapped, read-only | token embedding (one row dequantized per token), Engram table (rows read on demand) | file mappings + page cache |
| Streamed | routed expert gate/up/down | NVMe → bounded GPU cache |

No silent CPU fallback exists for GPU math: if a kernel or allocation fails, the
engine reports it. Host work is limited to tokenizer, orchestration,
dequantizing embedding rows, Engram row decode and I/O staging.

The streamed expert cache is sized at startup as
`min(MemAvailable − our fixed allocations − headroom, GTT_total − foreign GTT −
device allocations − reserve)`, so both the host and the GPU-mapping ceiling
are respected; exact numbers are in [MEMORY-BUDGET.md](MEMORY-BUDGET.md).

---

## 3. Engram: SSD-backed n-gram memory

* 48 heads (2 layers × 3 columns × 8 heads), each with its own bucket range in
  one IQ4_NL table of 768,022,850 rows × 256 values (144 bytes/row).
* For each token the runtime hashes 4-grams per head into 48 rows. Rows are
  read with positioned reads from the mapped file, staged in **pinned host
  memory**, then uploaded in a batch. A second buffer set lets the next batch's
  rows land while the current batch runs (lookahead), and submission is FIFO
  (layer 1 before layer 14).
* `POSIX_FADV_RANDOM` stops read-ahead from growing page cache and competing
  with the expert cache. The table is never uploaded wholesale.
* Row type is validated at load (`Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`,
  `IQ4_NL`, `MXFP4`, `MXFP8`), so a future higher-precision table can be
  swapped in without a code change.

---

## 4. Expert streaming

* All 384 experts × 40 layers × 3 projections are streamed; nothing is pruned.
* The cache is a GPU-accessible buffer managed by Gufo's `expert_stream` store:
  **class-LRU** eviction (after llama.cpp's ClassLRU) with a per-layer clock,
  frequency classes and protection, 1 MiB read tasks cut at alignment, several
  I/O workers, and router-predicted prefetch of the next layer.
* The size is either derived (profile + real `MemAvailable` minus a fixed
  footprint and headroom) or given explicitly and checked against free memory.
* Instrumentation: hit/miss counters, displaced/read bytes and lookup
  statistics are exposed through `/metrics` and the session stats.

---

## 5. Decoding

* **Autoregressive**: one token per step; decode batches of up to 8 rows share
  kernel launches.
* **DSpark** (optional): the drafter consumes the hc-mean of the target's
  residual stream at layers 37–39, keeps a 128-row KV ring per stage, proposes
  up to 5 tokens (block size 5) with a learned acceptance head and Markov
  rerank, and the target verifies them in one pass. Rejected drafts fall back to
  ordinary decoding. Greedy output is identical to AR by construction; sampled
  output follows the same distribution.
* **Prompt lookup**: copies from the prompt's own n-grams are verified through
  the same speculative path; independent of DSpark and separately counted.
* Reasoning is native (`</think>`); thinking effort follows the checkpoint's
  own `effort_map`.

---

## 6. Context, KV and caching

* Native context 1,048,576 tokens; `--context` sets a per-request limit.
* KV is FP4-compressed and stored only at KV source layers (2, 8, 14, 20);
  indexer selections are cached per index source layer. ≈1,162 B/token.
* Prompt cache: RAM snapshots of decoder state (KV + Engram history + ring),
  optionally persisted to disk (`--cache-disk`), with a compatibility check on
  model identity, tokenizer and runtime settings; mismatches invalidate the
  cache instead of restoring wrong state.
* Sessions reserve a full context each; the scheduler serialises GPU batches.

---

## 7. Vision

The BF16 `deepseek41v` tower runs only when an image is present. Images are
padded to patch/aligner multiples, encoded, merged 3×3, projected to the 5120
language embedding and spliced at the image placeholder span. Vision weights
are uploaded lazily and can be disabled entirely for text-only operation
(`VISION_ENABLED=0`).

---

## 8. API

OpenAI-compatible `GET /v1/models`, `POST /v1/chat/completions` (streaming and
non-streaming, reasoning, tools, images), `/v1/completions`, `/v1/responses`;
Anthropic `POST /v1/messages`; `GET /health`, `/ready`, `/metrics`, `/slots`,
`/props`. The served identifier is `blackriver-deepriver-flash-1214`
(`--served-model-name`).

---

## 9. Process and lifecycle

* One process per model. `start.sh` writes `run/deepriver.pid` and
  `run/deepriver.process.json` (pid, `/proc` start time, binary, host/port,
  log path) and logs to `logs/deepriver-<stamp>.log`.
* `stop.sh` validates pid + start time + recorded binary before SIGTERM, waits
  for cache writes and GPU release, and only escalates to SIGKILL against the
  verified process.
* No other process is ever signalled, inspected destructively or tuned.
