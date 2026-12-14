# Memory budget

Strix Halo has 128 GB of unified memory. There is no VRAM pool to fill: every
GPU buffer is host RAM, and a ComfyUI job competes with the expert cache
directly. The number that matters is therefore computed at every start, not
stored in a file.

All figures come from the local GGUF metadata and the live host, via
`tools/memory_budget.py`; none is a benchmark.

---

## 1. What the model is made of

| Component | Size | Resident? |
| --- | ---: | --- |
| Backbone tensors (1042) | 128.89 GiB | partly |
| — routed experts (384 × 40 × 3) | 123.00 GiB | streamed |
| — dense + shared experts + head | 5.88 GiB | device, minus the embedding |
| — token embedding (row-decoded) | 0.42 GiB | host mapping |
| Engram table (IQ4_NL) | 103.00 GiB | **never** (row reads) |
| DSpark drafter | 7.92 GiB | default on |
| Vision projector | 0.93 GiB | default on |

Expert granularity: 123.00 / (40 × 384) ≈ **8.2 MiB per expert per layer**;
one layer is ≈3.07 GiB. Engram rows are 144 bytes; at 48 bucket reads per token
the table costs NVMe traffic, not model memory.

---

## 2. Two ceilings, one cache

The default (`maximum`) resolves the expert cache as:

```
device_fixed = dense + routers + KV(sessions, context) + prefill/score workspace
             + DSpark + vision + Engram staging
host_fixed   = device_fixed + RAM prompt cache + process overhead

host_room = MemAvailable − host_fixed − host headroom (4 GiB)
gtt_room  = gtt_total − foreign GTT − device_fixed − GTT reserve (2 GiB)

cache = max(0, min(host_room, gtt_room))          # maximum profile
cache = min(cache, profile cap)                   # safe/balanced/performance
```

* `MemAvailable` already nets out other processes and reclaimable page cache,
  so only **our** non-reclaimable allocations are subtracted from it.
* GTT (112 GiB here) is a separate hardware ceiling on GPU-mapped buffers;
  foreign GTT is subtracted there once. Taking `min()` of two ceilings is not
  double counting — neither is subtracted twice.
* Engram page cache is reclaimable and is **not** subtracted.
* No profile changes the model: all 384 experts, the IQ4_NL Engram, the
  backbone and the KV layout are untouched. Only residency changes.

---

## 3. Estimated allocations (default configuration)

Full stack, 1,048,576 tokens, one session, DSpark and vision on:

| Allocation | GiB | Class |
| --- | ---: | --- |
| Dense weights (device) | 5.46 | device |
| Router BF16 copy | 0.15 | device |
| KV cache (1 × 1M, FP4-compressed) | 1.14 | device |
| Prefill + score workspace (2048 batch) | 2.45 | device |
| DSpark drafter + draft head + scratch | 8.42 | device |
| Vision projector + encoder scratch | 1.41 | device |
| Engram staging (pinned, double-buffered) | 0.06 | host |
| RAM prompt cache (explicit) | 4.00 | host |
| Process overhead | 1.00 | host |
| Host headroom | 4.00 | reserve |
| GTT reserve | 2.00 | reserve |

On this host, with ComfyUI idle but resident (113.6 GiB available), the
resolved cache is **85.5 GiB (69.5 % of the experts, ≈10,700 rows)**, limited
by the host. With the machine fully idle (118 GiB) it reaches **89.9 GiB
(73.1 %)** and becomes GTT-bound. That is the practical maximum: the remaining
33 GiB of experts are streamed from the SSD by design.

KV is 1,162 B/token thanks to FP4 compression: 38 MB at 32K, 151 MB at 128K,
1.14 GiB at the native 1M. Long context is cheap here; prefill time is not.

---

## 4. Profiles

A cap is a **ceiling, never an allocation**. Every profile is still resolved
against the live host and GTT ceilings.

| Profile | Headroom | Cap | Intent |
| --- | ---: | ---: | --- |
| `safe` | max(16 GiB, 12 % RAM) | 32 GiB | fallback: desktop/ComfyUI coexist |
| `balanced` | 8 GiB | 64 GiB | fallback: dedicated use, light desktop |
| `performance` | 6 GiB | 85 GiB | fallback: exclusive machine |
| `maximum` (default) | 4 GiB | none | full stack at the calculated maximum |

Resolved cache with the full 1M + DSpark + vision stack, by free memory:

| MemAvailable | safe | balanced | performance | maximum |
| ---: | ---: | ---: | ---: | ---: |
| 118 GiB | 32.0 | 64.0 | 85.0 | 89.9 |
| 100 GiB | 32.0 | 64.0 | 69.9 | 71.9 |
| 80 GiB | 32.0 | 47.9 | 49.9 | 51.9 |

The conservative fallbacks remain available with `MEMORY_PROFILE=safe`
(or `--config config/deepriver.validation.env`, which also pins 32K and disables
DSpark/vision) to isolate a bottleneck without touching model quality.

---

## 5. Why the default keeps 4 GiB + 2 GiB

The default is the aggressive profile you asked for, but not a blind one:

* 4 GiB of host headroom covers the desktop, the SSH session and the kernel
  while a 1M-token prefill allocates its workspaces.
* 2 GiB of GTT reserve keeps the last GPU allocations away from the hard GTT
  limit, where amdgpu failures would surface as `device_lost`.
* The RAM prompt cache is pinned at 4 GiB instead of the engine's auto
  (half of free RAM, up to 32 GiB), so it cannot silently evict 30 GiB of
  experts. It still holds several long agent checkpoints.
* The engine re-checks memory at startup and its own expert-cache sizing
  applies the same headroom, so a stale preflight cannot overcommit.

If the first full run shows pressure (swap growth, stalls), the documented
fallbacks are one config line away; nothing about the model changes.

---

## 6. Host observations used here

Read-only, on this machine:

| Metric | Value |
| --- | --- |
| MemTotal | 122.8 GiB |
| MemAvailable | 80–114 GiB depending on other workloads |
| GTT total / used | 112.0 GiB / 0.5–68 GiB |
| VRAM aperture | 512 MiB (display) |
| Free disk | ~335 GiB |
| `CmaFree` | 0 |

The preflight refuses to start beside ComfyUI or > 4 GiB of foreign GTT
unless `--allow-coexist` is passed, because the resolved cache collapses to a
few GiB in that state and the SSD becomes the bottleneck.
