# Hardware

This page records the machine the published numbers were measured on, explains
the memory thresholds the launcher acts on, and describes how to move the
project to another unified-memory machine.

Nothing on this page is a specification of what "should" work. The figures in
the first table were read from the host; the memory figures in the second were
read from `/proc/meminfo` and `/sys/class/drm/card*/device/mem_info_gtt_*`.

---

## 1. The measured machine

| Component | Value |
| --- | --- |
| CPU/APU | AMD Ryzen AI MAX+ PRO 395 |
| Cores / threads | 16 / 32 |
| NUMA | 1 node |
| GPU | AMD Radeon 8060S (integrated) |
| GPU ISA | `gfx1151` |
| Reported usable device memory | 114,688 MiB (112 GiB) out of 128 GB unified |
| GTT total | 112.0 GiB |
| VRAM aperture | 512 MiB (display scanout) |
| Memory total | 122.8 GiB visible to the OS |
| Storage | Samsung SSD 990 EVO Plus 4TB NVMe (`/dev/nvme0n1`, 3.6 TiB usable) |
| OS | Ubuntu 26.04.1 LTS (Resolute Raccoon) |
| Kernel | 7.0.0-48-generic |
| ROCm / HIP | 7.15.26333-0000000 |
| Compiler | AMD clang 23.0.0git (rocm/llvm-project `8f497e0`) |

The hostname is deliberately not published; logs are quoted as `<host>`.

**Why 122.8 GiB visible out of 128 GB.** The firmware reserves a slice for the
GPU and for the platform. The number that matters for planning is the one the
kernel reports (`MemTotal`) and the one the DRM device reports
(`mem_info_gtt_total`), not the marketing capacity.

---

## 2. Unified memory versus VRAM

On Strix Halo there is no separate VRAM pool to fill. Consequences that shape
this project:

* **One physical pool.** Every GPU buffer is host RAM. A GPU allocation and the
  page cache compete for the same DIMMs, so "GPU memory used" and "host memory
  available" are two views of one budget.
* **Two accounting ceilings, not two pools.** The launcher respects
  `MemAvailable` *and* the GTT ceiling. They are independent limits on the same
  memory, so the resolved expert cache is the smaller of the two rooms. This is
  not double counting: neither quantity is subtracted twice.
* **GTT is a mapping ceiling.** GTT (`Graphics Translation Table`) bounds how
  much system memory can be mapped for the GPU. `mem_info_gtt_total` here is
  112 GiB, and `mem_info_gtt_used` reports foreign mappings. Exceeding GTT
  surfaces as allocation failures deep in the driver, which the engine reports
  as `device_lost`, so the planner keeps a 2 GiB reserve below it.
* **`VRAM` is the small aperture.** 512 MiB of VRAM is display scanout. It is
  irrelevant to model residency; do not read `mem_info_vram_used` as "model
  memory".
* **No silent CPU fallback.** There is no host compute path for the model's
  math. If a kernel or an allocation fails, the engine reports it instead of
  quietly running on the CPU. Host work is limited to the tokenizer,
  orchestration, embedding-row dequantisation, Engram row decode and I/O
  staging.
* **Page-cache pressure is a first-class cost.** The Engram table is 103.00 GiB
  on NVMe and the experts are 123.00 GiB on NVMe. Both are read through the
  page cache (Engram with `FADV_RANDOM`, experts through the store's own read
  path). Reclaim pressure therefore shows up as prefill latency, not as a swap
  event.

---

## 3. What each threshold means

| Threshold | Value used here | What happens at it |
| --- | --- | --- |
| Host headroom | 4 GiB (`maximum`), 6/8/16 GiB (`performance`/`balanced`/`safe`) | Below it, reclaim starts; prefill slows and the wide-prefill acquire may fail |
| GTT reserve | 2 GiB | Below it, allocations can fail as `device_lost` |
| Minimum expert cache | 8 GiB | The planner refuses a resolved cache under 8 GiB |
| Wide prefill margin | 512 MiB | Extra room required before mapping the 1.37 GiB (1,468,071,936 B) wide rows |
| Expert store headroom | 2 GiB | Engine-side reserve above the cache |
| Coexistence gate | 4 GiB foreign GTT | Startup blocks unless `--allow-coexist` |

Measured at load in the `maximum` profile: RSS 96,678 MiB, host
`MemAvailable` 4,872 MiB, device used 107,494 MiB of 114,688 MiB.

Interpretation: the machine runs with roughly 4–5 GiB of host headroom and about
7 GiB below the GTT ceiling. Both margins are intentional and both are thin.

---

## 4. `gfx1151` notes

* RDNA 3.5 integrated part with a **32 MiB MALL** (infinity cache). The Q4
  Markov rerank working set is 18.6 MB by design so that it fits across
  sequential slots and does not become a memory-bound pass over the full
  vocabulary weights.
* The build is configured with `-DCMAKE_HIP_ARCHITECTURES=gfx1151` and produces
  `gfx1151` code objects only. A binary built for another architecture will
  fail at load.
* Creating large GPU mappings (`hipMemCreate`) and pinned host memory
  (`hipHostMalloc`) *after* the host has filled is very slow here: the first
  wide-prefill map cost 124,731 ms once. This is why the wide rows are created
  while the host is still empty (patch 0003). Anywhere this machine creates a
  large mapping late, expect the same behaviour.
* The engine's expert stream issues 1 MiB read tasks cut at alignment and
  prefetches the router's predicted next-layer experts. The measured SSD read
  during warm decode is 1.45–6.35 MiB per token, so the drive's random-read
  behaviour matters more than its sequential bandwidth.
* Upstream Gufo also supports `gfx1150` (Strix Point) as a build target. That
  target was **not** tested by this project; no number here applies to it.

---

## 5. Storage requirements

| Item | Size | Notes |
| --- | ---: | --- |
| Backbone shards 1, 2, 4–7 | 138,396,252,192 B (128.9 GiB) | 5,779,232 + 455,086,304 + 37,857,465,952 + 37,282,531,776 + 36,755,743,168 + 26,039,645,760 B |
| Engram shard 3 | 110,595,290,592 B (103.0 GiB) | the table alone |
| Seven shards | 248,991,542,784 B (231.9 GiB) | sum of the pinned sizes; `du` reports the whole download as 242 GiB |
| DSpark drafter | 8,506,279,680 B (7.92 GiB) | separate file |
| Vision projector | 972,208,064 B (927 MiB) | BF16, separate file |
| Disk prompt cache | up to 32 GiB | `CACHE_DISK_BYTES=34359738368` |
| Build tree | roughly 10–15 GB | `build/` is generated and ignored |
| Binary | 455,238,424 B | RelWithDebInfo, not stripped |
| Free disk during operation | about 335 GiB observed | before artifacts and logs |

Practical rule: budget 300 GB for the model plus caches and 15 GB for a build.
The model files are immutable and are never copied or repacked by any script.

---

## 6. Thermals, power and sustained load

**not measured yet.** No temperature, package power, clock or fan data was
collected. The published decode and prefill figures come from short runs (128
generated tokens per measurement, 6 measured runs per workload) on an otherwise
idle machine.

What that means for interpretation:

* Sustained throughput over tens of minutes is unknown. A fanless or
  thermally-limited chassis may throttle where this machine did not.
* No run in this repository was long enough to distinguish a steady state from
  a burst.
* If you measure on different hardware, record temperature and power alongside
  tokens/s, or state that you did not.

---

## 7. Adapting to another unified-memory machine

The project is not hard-wired to this machine, but three things are
machine-specific: the HIP architecture, the GTT discovery path, and the memory
profile constants.

### 7.1 Checklist

1. **Same vendor and ISA family.** The engine's kernels are HIP for
   `gfx1151`/`gfx1150`. Other vendors (Intel, Apple, NVIDIA) are not supported
   by this build; there is no fallback path.
2. **Enough unified memory.** The checkpoint needs 128.89 GiB of backbone, of
   which 123.00 GiB is streamed. The 8 GiB minimum cache is the floor; a
   64 GB machine will run with a small cache and SSD-bound decode, and the
   planner will say so before anything loads.
3. **Rebuild for the new arch.**
   ```sh
   CMAKE_HIP_ARCHITECTURES=gfx1150 scripts/build.sh
   ```
   (or pass the flag through your own CMake invocation). Verify with
   `strings bin/gufo | grep -c gfx1150` and `bin/gufo --version`.
4. **Check GTT discovery.** `tools/memory_budget.py` reads
   `/sys/class/drm/card*/device/mem_info_gtt_total` and `mem_info_gtt_used`. If
   those files are absent the planner falls back to the host room alone and
   prints no `gtt` line. Confirm the fallback is what you want before trusting
   the resolved cache.
5. **Re-derive the profiles.** The caps (32 / 64 / 85 GiB) and headrooms
   (16 / 8 / 6 / 4 GiB) are constants tuned for 128 GB. For a 64 GB machine,
   halve the caps and keep the headroom; for a 256 GB machine, raise the cap
   only after confirming the GTT ceiling.
6. **Re-measure, do not copy.** Every number in this documentation is for the
   `maximum` profile on the machine in section 1. Run
   `benchmarks/campaign.py` with your own tag and publish your own figures.
7. **Keep the model files on NVMe.** The expert path is 1.45–6.35 MiB of random
   reads per token at warm decode. A SATA or network volume turns decode into
   an I/O benchmark.

### 7.2 What transfers unchanged

* The shard-layout discovery: it is content-based, so any repack with a
  table-only shard works (and the upstream layout is still accepted).
* The memory planner's formulas: they read GGUF headers and live memory.
* The API surface, prompt cache, DSpark logic and tool/vision plumbing.
* The validation ladder and benchmark protocol.

### 7.3 What must be re-established

| Claim | Must be re-measured on new hardware |
| --- | --- |
| Decode tok/s | yes, per workload; acceptance is text-dependent |
| Prefill tok/s | yes; it is SSD- and memory-bound |
| Expert-cache hits and read volume | yes |
| Load and seed time | yes; it is map- and read-bound |
| 1M allocation feasibility | yes; KV is 1.14 GiB and the scratch is batch-sized |
| Anything about thermals | yes, and it was never measured here either |
