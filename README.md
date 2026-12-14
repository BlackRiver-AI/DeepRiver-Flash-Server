# BlackRiver DeepRiver Flash Server

A standalone, local inference server for **DeepSeek V4.1 Flash 1214** on one
AMD Strix Halo machine (Ryzen AI MAX+ 395 / Radeon 8060S, `gfx1151`, 128 GB
unified memory), with:

* all **384 routed experts** preserved in **40 layers** (no pruning, merging,
  skipping or requantization);
* the original **IQ2_XXS backbone + IQ4_NL Engram** from AtomicChat, pinned at
  revision `253fc5128d161f8824a2f3a52f7335dfdf71685f`;
* **SSD-backed Engram** (103 GiB table, never resident);
* **expert streaming** through a bounded GPU-accessible cache;
* **DSpark speculative decoding** (8.5 GB drafter) and **vision** (BF16
  projector), both optional;
* native 1,048,576-token context, reasoning, native DSML tool calls, an
  OpenAI-compatible API and Anthropic `/v1/messages`;
* model identity `blackriver-deepriver-flash-1214` on `127.0.0.1:8091`.

The engine is **upstream Gufo at a pinned commit plus one reviewed patch** that
fixes the Engram shard assumption. DeepRiver does not reimplement the HIP
kernels; it makes the mature `gfx1151` engine load and run *this* checkpoint
correctly and gives it production startup/shutdown, preflight and validation
tooling.

> **Status:** implementation, static validation and the gfx1151 build are
> complete (binary `bin/gufo`, 0.42.0-deepriver). Runtime
> validation (loading, inference, DSpark, vision, long context, API) has **not**
> been performed and must not be claimed. See
> [docs/VALIDATION.md](docs/VALIDATION.md) and the status table below.

---

## Why a patch is required

Upstream Gufo (and franzmoca's `ds41-gufo-extension` before it) assumes the
Engram table is the **last** shard:

```cpp
const std::string engram_path = shards.back();
if (shards.size() > 1) shards.pop_back();
```

The AtomicChat 1214 build stores the Engram table in **shard 3 of 7**. With the
position rule the engine would either reject the build or, worse, keep the
103 GiB table inside the "resident backbone" and try to upload it.

DeepRiver replaces the assumption with **content-based discovery**: it reads
GGUF headers only, finds the single table-only shard holding
`per_layer_token_embd.weight`, excludes it from the backbone, and rejects
ambiguous or inconsistent splits. Both the upstream layout (table last) and the
AtomicChat layout (table in the middle) are supported, with regression tests for
ten failure modes.

The patch is `patches/0001-loader-content-based-engram-discovery.patch` and is
generated from `vendor/gufo` at the pinned commit.

---

## Verified facts about this checkpoint

Everything below was read from the local GGUF headers with
`tools/model_compat_check.py` (no weights loaded):

| Item | Value |
| --- | --- |
| Architecture | `deepseek41`, 40 layers, 5120 embedding |
| Routed experts | 384 per layer, 6 used, 1 shared expert |
| Expert FFN | 2304, sqrt-softplus gating, weight scale 1.5 |
| Attention | MLA, 64 heads, 1 KV head, 512 head dim, q-lora 1280, o-lora 1024 |
| Hyper-connections | 4, Sinkhorn 20 iterations |
| Indexer | 32 heads × 128, top-k 512, 512 candidate blocks |
| Compressed KV | ratio 2 for layers 2–19, ratio 1 for 20–39 |
| Engram | 2 layers (1, 14), 4-gram, 8 heads, 256 dim, 48 buckets, 768,022,850 rows |
| Engram table | IQ4_NL, 103.00 GiB, **shard 3 of 7** |
| Backbone | 1042 tensors, 128.89 GiB (123.00 GiB routed experts, 5.88 GiB dense) |
| Context | 1,048,576 native (YaRN ×16 over 65,536) |
| Vocabulary | 129,280 tokens, GPT-2 BPE, `joyai-llm` pre-tokenizer |
| DSpark | `dflash`, 3 stages, block 5, 128 experts (3 used), targets 37/38/39, 7.92 GiB |
| Vision | `clip` / `deepseek41v`, 32 blocks, 1024 hidden, patch 14, merge 3×3, 927 MiB |
| Files | sizes and SHA-256 match the pinned HF revision |

See [docs/COMPATIBILITY-1214.md](docs/COMPATIBILITY-1214.md) for the full
comparison and the exact validation the engine performs at load time.

---

## Quick start

```sh
cd /opt/deepriver

# 1. Read-only checks: files, layout, 1214 metadata, memory, port, workloads.
./start.sh --dry-run

# 2. Build (see docs/BUILD.md; needs ICU/libwebp dev files):
scripts/bootstrap-deps.sh      # project-local sysroot, no sudo
scripts/prepare-source.sh      # vendor/gufo + patches -> build/src
scripts/build.sh               # gfx1151 release build -> bin/gufo

# 3. Start only when you decide to, and never beside a busy ComfyUI:
./start.sh                     # prints the plan and asks you to type "start"
./stop.sh
```

The default configuration is the full stack: native 1M context, DSpark,
BF16 vision, expert streaming and a dynamically calculated maximum expert
cache. `./start.sh` prints every resolved allocation and the actual cache size,
then asks for confirmation.

```sh
./start.sh                 # full stack, asks you to type "start"
./start.sh --yes --wait    # non-interactive
```

Conservative fallbacks (32K/safe, or the safe/balanced/performance profiles)
live in `config/deepriver.validation.env` and `config/deepriver.env`, to
isolate a bottleneck without touching model quality. There is no auto-tuning, no
automatic process killing and no public binding by default.

---

## Layout

```
config/deepriver.env         every option, with defaults
config/model-manifest.json   pinned revision, sizes, SHA-256
patches/                     the DeepRiver patch series
vendor/gufo/                 pinned upstream checkout (read-only)
vendor/UPSTREAM              commit, version, license, references
scripts/                     deps, prepare, build, guarded build, loader tests
tools/                       GGUF inspector, compat check, mem budget, preflight
start.sh / stop.sh           the only entry points that load/stop a model
docs/                        architecture, compatibility, memory, validation
bench/                       benchmark harness (manual, server must be up)
examples/                    OpenCode provider config and curl requests
```

Build output lives in `build/` and `bin/`; logs, cache and PID/identity files in
`logs/`, `cache/` and `run/`. Nothing outside this directory is modified.

---

## Capability status

| Capability | Implemented | Statically validated | Runtime validated |
| --- | --- | --- | --- |
| 1214 backbone load / tensor layout | yes (upstream) | yes (all 1042 tensors) | **no** |
| Engram discovery from tensor names | yes (patch) | yes (unit + real files) | **no** |
| SSD Engram row reads | yes (upstream) | code reviewed | **no** |
| All 384 experts, no pruning | yes | yes | **no** |
| Expert streaming + cache | yes (upstream) | code reviewed | **no** |
| DSpark drafter | yes, enabled by default | metadata/shape match | **no** |
| Vision projector | yes, enabled by default | metadata/tensor match | **no** |
| Native tool calls (DSML) | yes (upstream) | template ↔ parser match | **no** |
| 1M context | default `CONTEXT=1048576` | KV accounting computed | **no** |
| OpenAI + Anthropic API | yes (upstream) | documented endpoints | **no** |
| Build for gfx1151 | yes | binary built + verified (`--version`, `ldd`, gfx1151 objects) | server not started |

"Runtime validated: no" means exactly that. No tokens have been generated on
this checkpoint; no tokens/s figure is claimed anywhere in this repository.

---

## Safety rules baked into the scripts

* `start.sh` never runs without an explicit confirmation or `--yes`; the
  first-run shape is pinned in `config/deepriver.validation.env`.
* Preflight refuses to start when ComfyUI (or > 4 GiB of foreign GTT) is
  present, unless `ALLOW_COEXIST=1`/`--allow-coexist` is passed deliberately.
* The default profile (`maximum`) computes the cache from live `MemAvailable`
  and the GTT ceiling after every allocation, keeping 4 GiB of host headroom and
  2 GiB of GTT reserve. `safe` (32 GiB), `balanced` (64 GiB) and `performance`
  (85 GiB) remain available as fallbacks.
* No profile prunes experts, merges experts or lowers Engram precision.
* `stop.sh` validates PID **and** process start time **and** recorded binary
  before signalling; it never uses `killall`, `pkill` or group kills.
* No model file is ever modified, repacked or requantized.

---

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — how the engine works
* [docs/COMPATIBILITY-1214.md](docs/COMPATIBILITY-1214.md) — checkpoint analysis
* [docs/MEMORY-BUDGET.md](docs/MEMORY-BUDGET.md) — real numbers and profiles
* [docs/BUILD.md](docs/BUILD.md) — pinned toolchain and build
* [docs/OPERATIONS.md](docs/OPERATIONS.md) — config, API, OpenCode, stop
* [docs/VALIDATION.md](docs/VALIDATION.md) — Phase A/B programme
* [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — measurement protocol
* [docs/METRICS.md](docs/METRICS.md) — runtime statistics and known gaps
* [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) — licenses and attribution

License: MIT for this repository's own code; the vendored engine and the model
weights keep their own licenses (see THIRD_PARTY).
