# Memory budget

Strix Halo has 128 GB of unified memory shared by CPU, GPU and everything else.
There is no VRAM pool to fill: every GPU buffer is host memory, and a ComfyUI
job competes with the expert cache directly.

All numbers below are computed from the local GGUF metadata by
`tools/memory_budget.py`; none is a benchmark.

---

## 1. What the model is made of

| Component | Size | Resident? |
| --- | ---: | --- |
| Backbone tensors (1042) | 128.89 GiB | partly |
| — routed experts (120 tensors, 384/layer × 40) | 123.00 GiB | streamed |
| — dense + shared experts + head | 5.88 GiB | device, except the embedding |
| — token embedding (dequantized row by row) | 0.42 GiB | host mapping |
| Engram table (IQ4_NL) | 103.00 GiB | **never** (row reads) |
| DSpark drafter | 7.92 GiB | optional |
| Vision projector | 0.93 GiB | optional |

Expert granularity: 123.00 GiB / (40 × 384) ≈ **8.2 MiB per expert per layer**;
one whole layer is ≈ 3.07 GiB. The class-LRU cache can hold whole experts only.

Engram rows are 144 bytes (IQ4_NL, 256 values). At 48 bucket reads per token the
table contributes SSD traffic, not model memory.

---

## 2. Fixed footprint

These costs exist whenever the corresponding feature is enabled:

| Component | Text | +DSpark | +Vision | +both |
| --- | ---: | ---: | ---: | ---: |
| Dense weights (device) | 5.46 | 5.46 | 5.46 | 5.46 |
| Router BF16 copy | 0.15 | 0.15 | 0.15 | 0.15 |
| Prefill scratch (2048 batch) | 3.20 | 3.20 | 3.20 | 3.20 |
| Drafter weights + draft scratch | — | 8.42 | — | 8.42 |
| Vision tower | — | — | 0.91 | 0.91 |
| KV at 32K | 0.04 | 0.04 | 0.04 | 0.04 |
| KV at 1M | 1.14 | 1.14 | 1.14 | 1.14 |
| **Total at 32K** | **8.84** | **17.26** | **9.75** | **18.17** |
| **Total at 1M** | **9.95** | **18.37** | **10.85** | **19.27** |

KV is 1,162 B/token: 38 MB at 32K, 151 MB at 128K, 1.14 GiB at the native 1M.

---

## 3. Profiles

The profile decides the host headroom and the cache cap; the actual cache is
also limited by what is really available.

| Profile | Host headroom | Proposed cache cap | Intent |
| --- | ---: | ---: | --- |
| `safe` (default) | max(16 GiB, 12 % RAM) | 32 GiB | desktop, browser, ComfyUI coexist |
| `balanced` | 8 GiB | 64 GiB | dedicated use, light desktop |
| `performance` | 6 GiB | 85 GiB | exclusive machine, maximum residency |
| `maximum` | 4 GiB | none | fully dynamic: whatever is left |

A cap is a **ceiling, never an allocation**. The real cache is always

```
min(cap, MemAvailable − fixed footprint − headroom)
```

where the fixed footprint includes the enabled features, context and sessions.
`maximum` has no ceiling, so it is computed entirely from the live state; it is
the profile to choose only when DeepRiver owns the machine.

Expert-cache capacity with DSpark **and** vision, 32K context, by free memory
(arithmetic from `tools/memory_budget.py`, not measurements):

| MemAvailable | safe | balanced | performance | maximum |
| ---: | ---: | ---: | ---: | ---: |
| 110 GiB | 32.0 | 64.0 | 85.0 | 87.8 |
| 90 GiB | 32.0 | 63.8 | 65.8 | 67.8 |
| 70 GiB | 32.0 | 43.8 | 45.8 | 47.8 |
| 50 GiB | 15.8 | 23.8 | 25.8 | 27.8 |

With today's ComfyUI load (MemAvailable 33 GiB, both features enabled) even
`performance` resolves to 18.3 GiB, not 85 — the formula, not the label,
decides.

With 60–80 GiB of GTT already used by another job, even `safe` leaves a small
cache; the preflight refuses to start beside ComfyUI unless coexistence is
explicitly authorised, because the cache would thrash the SSD.

At 32K the default profile keeps 32 GiB of experts resident (26 % of 123 GiB,
≈4,000 expert-layer rows). Expect a cold cache after every restart: the first
requests read experts from the NVMe and the hit rate rises as a conversation
reuses its experts.

---

## 4. How the number is derived

```
cache = MemAvailable
      − dense − routers − scratch − KV(sessions, context)
      − drafter − vision
      − headroom(profile)
        capped by profile and by (MemAvailable − fixed − 4 GiB)
```

* `MemAvailable` is read from `/proc/meminfo` at preflight and again by the
  engine at startup (`HostAvailableBytes`).
* An explicit `EXPERT_CACHE_BYTES` overrides the profile cap but is still
  refused when it would leave less than 4 GiB to the host.
* The engine additionally warns when `CmaFree` is large (Ubuntu 26.04 KHO
  scratch), because CMA memory cannot hold GPU buffers. This host reports
  `CmaFree: 0`.

## 5. Host observations

Taken on this machine, read-only, while ComfyUI was working:

| Metric | Value |
| --- | --- |
| MemTotal | 122.8 GiB |
| MemAvailable | 40–90 GiB (varies with the ComfyUI job) |
| GTT total / used | 112 GiB / 24–60 GiB |
| VRAM aperture | 512 MiB (407 MiB used by the display/ComfyUI) |
| Free disk | ~336 GiB (model already present) |

The wide GTT variance is exactly why the scripts re-measure at every start
instead of trusting a stored number.

## 6. What is not accounted as "free"

* Page cache for the 0.42 GiB token embedding and any Engram rows that happen
  to be cached; `fadvise(RANDOM)` keeps this bounded.
* Kernel and driver overhead below `MemAvailable`.
* The desktop session (several GiB) — covered by the profile headroom.
* ComfyUI's residency if it runs beside DeepRiver — hence the coexistence gate.

## 7. Practical guidance

* Start with the `safe` profile and 32K context. Watch the `safe` headroom: the
  desktop must stay responsive during long prefills.
* `balanced` (64 GiB) is the first step up once other GPU work is idle.
* `performance` (85 GiB) is for a machine DeepRiver owns; it still needs ~6 GiB
  of headroom and leaves little for a desktop.
* `maximum` computes the ceiling from live memory and 4 GiB of headroom; use it
  only with explicit intent, never unattended.
* None of these profiles changes model quality: all 384 experts stay, the
  IQ4_NL Engram stays, and the cache only decides how many experts are resident
  versus streamed.
* 1M context costs only ~1.1 GiB of KV; the expensive part at long context is
  prefill time, not memory.
* If the cache is under ~8 GiB, streaming becomes SSD-bound and the value of
  the 1214 checkpoint over a smaller build is questionable; stop other work
  first.
