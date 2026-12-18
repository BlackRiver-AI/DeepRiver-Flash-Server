# Memory budget

Strix Halo has 128 GB of unified memory. There is no VRAM pool to fill: every
GPU buffer is host RAM, so another workload competes with the expert cache
directly. The number that matters is therefore computed at every start from the
real GGUF metadata and live memory, not stored in a file.

All figures below come from `tools/memory_budget.py`, the GGUF headers, the
host's `/proc/meminfo`, and the server's own load log. None is a guess.

---

## 1. What the model is made of

| Component | Size | Resident? |
| --- | ---: | --- |
| Backbone tensors (1042) | 128.89 GiB | partly |
| — routed experts (384 x 40 x 3) | 123.00 GiB | streamed |
| — dense + shared experts + head | 5.88 GiB | device, minus the embedding |
| — token embedding (row-decoded) | 0.42 GiB | host mapping |
| Engram table (IQ4_NL) | 103.00 GiB | **never** (row reads) |
| DSpark drafter | 7.92 GiB | device |
| Vision projector | 927 MiB (0.91 GiB) | device, lazy |

Expert granularity: 123.00 / (40 x 384) = about **8.2 MiB per expert per
layer**; one layer is about 3.07 GiB. Engram rows are 144 bytes each, so at 48
bucket reads per token the table costs NVMe traffic, not model memory.

---

## 2. The allocation formulas

From `tools/memory_budget.py`. Engine constants are mirrored from the runtime
and must stay in sync with it.

```
router_bytes   = 40 * 5120 * 384 * 2                    # BF16 router copy
kv_per_token   = sum(comp_row_bytes / ratio(layer) for layer in [2,8,14,20])
               + sum(index_row_bytes / ratio(layer) for layer in [2,8,14,20,24,28,32,36])
               = 144*3 + 288 + 34*3 + 68*5 = 1,162 B
kv_bytes       = (context * kv_per_token + context * 8 + 1 MiB) * sessions
scratch_bytes  = 1 GiB + prefill_batch * 0.6 MiB + 256 MiB
wide_scratch   = 9.5 GiB * clamp((16384 - prefill_batch) / (16384 - 2048), 0, 1.25)
                 # 0 when prefill_batch >= 16384; ~9.4-9.6 GiB measured at 16K rows
dspark_bytes   = dspark_tensor_bytes + 0.5 GiB
vision_bytes   = mmproj_tensor_bytes + 0.5 GiB
adapter_bytes  = sum(factor_bytes / 2 for F32 .lora_a/.lora_b tensors)
                 + 8 MiB                   # F16 factors (FitsHalf), alignment/scratch
engram_staging = 0.06 GiB                # pinned double buffers
engram_rows    = 0.25 GiB                # EngramRowCache: 256 MiB host row cache
host_overhead  = 1.0 GiB                 # process, tokenizer, queues, page tables

device_fixed   = resident_dense + router_bytes + kv_bytes + scratch_bytes
               + wide_scratch + dspark_bytes + vision_bytes + adapter_bytes
host_fixed     = device_fixed + engram_staging + engram_rows
               + ram_prompt_cache + host_overhead

host_room      = MemAvailable - host_fixed - headroom
gtt_room       = gtt_total - foreign_gtt - device_fixed - gtt_reserve

cache          = max(0, min(host_room, gtt_room))
cache          = min(cache, profile_cap)          # if the profile has a cap
```

Where `ratio(layer)` is `0` below layer 2, `2` below layer 20, and `1` from
layer 20 up; the compressed KV row is 288 B and the index-K row is 68 B. The
extra `context * 8` term covers per-token position bookkeeping and the 1 MiB
covers the fixed state block.

Constants not derived from a model file:

| Constant | Value | Reason |
| --- | ---: | --- |
| `GTT_RESERVE_GIB` | 2.0 | keep GPU allocations away from the hard limit |
| `HOST_OVERHEAD_GIB` | 1.0 | process, tokenizer, queues, page tables |
| `ENGRAM_STAGING_GIB` | 0.06 | pinned double buffers for 2048-token batches |
| `ENGRAM_ROW_CACHE_GIB` | 0.25 | upstream `EngramRowCache` 256 MiB host row cache |
| `WIDE_PREFILL_SCRATCH_GIB` | 9.5 | worst-case mapped extra rows of a 16K-row wide prompt (9358–9574 MiB measured at 32K–1M context) |
| `VISION_SCRATCH_GIB` | 0.5 | encoder activations up to 1024 image tokens |
| `DSPARK_EXTRA_GIB` | 0.5 | draft head + per-batch verification scratch |
| `LORA_SCRATCH_GIB` | 0.008 | 8 MiB over 16-byte aligned F16 factors (the shipped 439 MiB rank-1 adapter becomes ~0.22 GiB resident) |

### 2.1 Why two ceilings, not two pools

* `MemAvailable` already nets out other processes and reclaimable page cache,
  so only **our** non-reclaimable allocations are subtracted from it.
* GTT is a separate hardware ceiling on GPU-mapped buffers (112.0 GiB here).
  Foreign GTT is subtracted there once.
* Taking `min()` of the two rooms is not double counting: neither quantity is
  subtracted twice, and the two limits bound the same physical memory from
  different directions.
* Engram page cache is reclaimable and is **not** subtracted.

---

## 3. Estimated allocations (default configuration)

Full stack, 1,048,576 tokens, one session, DSpark and vision on. Values as the
launcher prints them before launch:

| Allocation | GiB | Class |
| --- | ---: | --- |
| Dense weights (device) | 5.46 | device |
| Router BF16 copy | 0.15 | device |
| KV cache (1 x 1M, FP4-compressed) | 1.14 | device |
| Prefill + score workspace (2048 batch) | 2.45 | device |
| Wide prefill scratch (16K rows, transient) | 9.50 | device |
| DSpark drafter + draft head + scratch | 8.42 | device |
| Vision projector + encoder scratch | 1.41 | device |
| LoRA adapter factors (when profile selects one) | 0.22 | device |
| Engram staging (pinned, double-buffered) | 0.06 | host |
| Engram row cache (256 MiB) | 0.25 | host |
| RAM prompt cache (explicit) | 4.00 | host |
| Process overhead | 1.00 | host |
| Host headroom | 4.00 | reserve |
| GTT reserve | 2.00 | reserve |

KV is 1,162 B/token thanks to FP4 compression: 38 MB at 32K, 151 MB at 128K,
1.14 GiB at the native 1M. Long context is cheap in memory here; it is not
cheap in prefill time.

---

## 4. The measured result (historical v0.2 run; v0.5 preflight in report 0028)

The runtime configuration actually measured:

```
--context 1048576 --sessions 1 --stream-experts
expert cache 95,907,853,231 B (89.3 GiB)
RAM prompt cache 4 GiB, disk prompt cache 32 GiB budget
PREFILL_BATCH=2048
--think auto --reasoning-effort auto
--speculative dspark --dspark-model ...
memory profile maximum
```

| Quantity | Measured |
| --- | ---: |
| Resolved expert cache | 95,907,853,231 B = 89.3 GiB |
| Share of the 123.00 GiB routed experts | 72.6 % |
| Experts cached at seed | 11,124 of 11,161 (99.7 %) |
| Seed volume and time | 88.96 GiB in 79.51 s (map 61.64 s, read 17.87 s) |
| GPU device used after load | 107,494 MiB of 114,688 MiB (104.97 of 112.0 GiB) |
| Device headroom left | 7,194 MiB (7.02 GiB) |
| Process RSS after load | 96,678 MiB (94.4 GiB) |
| Host `MemAvailable` after load | 4,872 MiB (4.76 GiB) |
| Load elapsed | 91,687 ms and 101,981 ms in two runs |

Interpretation:

* The cache is the dominant allocation: 89.3 GiB of the 104.97 GiB the device
  reports in use. Everything else in section 3 is small by comparison except
  DSpark.
* The plan in section 3 sums to a slightly different device total than the
  measurement. The planner is deliberately conservative and models the engine's
  fixed costs from constants; it does not reproduce the runtime's byte-level
  allocation. Use it to decide whether a configuration fits, not to predict the
  device counter to the gigabyte.
* 4.76 GiB of host `MemAvailable` is the thin margin described in
  [KNOWN_ISSUES.md](KNOWN_ISSUES.md) DR-06. It is the intended shape of the
  `maximum` profile, not an accident.
* The remaining 33.7 GiB of routed experts are streamed from the SSD by design.
  There is no configuration in this project that makes all 123.00 GiB resident
  beside the dense set on a 128 GB machine.

---

## 5. Profiles

A cap is a **ceiling, never an allocation**. Every profile is still resolved
against the live host and GTT ceilings.

| Profile | Headroom | Cap | Intent |
| --- | ---: | ---: | --- |
| `safe` | max(16 GiB, 12 % of RAM) | 32 GiB | fallback: desktop / other workload coexist |
| `balanced` | 8 GiB | 64 GiB | fallback: dedicated use, light desktop |
| `performance` | 6 GiB | 85 GiB | fallback: exclusive machine |
| `maximum` (default) | 4 GiB | none | full stack at the calculated maximum |

The planner also refuses a resolved cache under 8 GiB (`--profile` independent)
and warns when the explicit `EXPERT_CACHE_BYTES` exceeds what the ceilings
allow.

Resolved cache with the full 1M + DSpark + vision stack, by free memory, as
reported by the planner:

| MemAvailable | safe | balanced | performance | maximum |
| ---: | ---: | ---: | ---: | ---: |
| 118 GiB | 32.0 | 64.0 | 85.0 | 89.9 |
| 100 GiB | 32.0 | 64.0 | 69.9 | 71.9 |
| 80 GiB | 32.0 | 47.9 | 49.9 | 51.9 |

(GiB; these are planner outputs for the stated free memory, not measurements.)

The conservative fallbacks remain available with `MEMORY_PROFILE=safe`, or
`--config config/deepriver.validation.env`, which also pins 32K and disables
DSpark and vision. Neither changes model quality: all 384 experts, the IQ4_NL
Engram and the KV layout are untouched. Only residency changes.

---

## 6. Why the default keeps 4 GiB + 2 GiB

The `maximum` profile is aggressive, but not blind:

* 4 GiB of host headroom covers the desktop, an SSH session and the kernel
  while a 1M-token prefill allocates its workspaces.
* 2 GiB of GTT reserve keeps the last GPU allocations away from the hard
  ceiling, where `amdgpu` failures surface as `device_lost`.
* The RAM prompt cache is pinned at 4 GiB instead of the engine's auto (half of
  free RAM, up to 32 GiB), so it cannot silently evict tens of GiB of experts.
  It still holds several long agent checkpoints; a 4,132-token prompt restores
  in 0.6 ms.
* The engine re-checks memory at startup and its own expert-cache sizing
  applies a headroom (`kExpertHeadroomBytes`, 2 GiB), so a stale preflight
  cannot overcommit silently.
* The wide prefill path reserves the mapped rows in the budget because upstream maps them on demand up to 16,384 rows; BlackRiver keeps the wide pass enabled even for cache-heavy models, and the store gives memory back only when the host is tight. The path also carries its own 512 MiB margin before it maps the
  1.37 GiB (1,468,071,936 B) of extra rows.

If a full run shows pressure (swap growth, stalls, a refused wide acquire), the
documented fallbacks are one config line away.

---

## 7. Host observations used here

Read-only, on the measured machine:

| Metric | Value |
| --- | ---: |
| MemTotal | 122.8 GiB |
| MemAvailable | 80–114 GiB depending on other workloads; 4.76 GiB after load |
| GTT total / used | 112.0 GiB / 0.5–68 GiB depending on other workloads |
| VRAM aperture | 512 MiB (display) |
| Free disk | about 335 GiB observed |
| `CmaFree` | 0 |

The preflight refuses to start beside ComfyUI or more than 4 GiB of foreign GTT
unless `--allow-coexist` is passed, because the resolved cache collapses to a
few GiB in that state and the SSD becomes the bottleneck.

---

## 8. Reading the plan before loading

```sh
python3 tools/memory_budget.py \
  --model-root "$MODEL_ROOT" --dspark "$DSPARK_MODEL" --mmproj "$MMPROJ_MODEL" \
  --context 1048576 --sessions 1 --profile maximum

./start.sh --print-config
```

The second command runs the same arithmetic through the preflight and prints
the allocations plus `expert cache … limited by host|gtt|profile cap`. That
`limited by` field is the answer to "why is my cache this size".
