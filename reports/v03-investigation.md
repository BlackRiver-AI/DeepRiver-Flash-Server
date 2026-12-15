# V0.3 investigation — where a token's time actually goes

**Status:** investigation complete, one experiment rejected, three measurements
promoted from "assumed" to "measured". No throughput patch is proposed by this
report; it exists to stop the V0.3 campaign from optimising the wrong thing.

**Date:** 2026-12-15
**Baseline:** v0.2.0 (`e9cee39`), engine `adb90a3` + patches 0001-0006
**Evidence:** `benchmarks/data/20261215-053434-v0.3-baseline.json`,
`benchmarks/data/context-sweep.json`,
`benchmarks/data/context-sweep-long.json`,
`benchmarks/data/needle-64k.json`, `benchmarks/data/needle-256k.json`,
`benchmarks/data/20261215-050338-v0.3-baseline-trace.json`

---

## 1. The question

`ROADMAP.md` P2 (issue #1) assumed expert-read synchronisation was the top
decode bottleneck, on the strength of "17.5 ms host wait/token" in the expert
cache interval log. That number deserved a check before anyone rewrote the
read path: a metric called "host wait" can be either a stall or harmless
overlap, and the difference decides the whole campaign.

Four things were measured:

1. Is the GPU idle while the host waits?
2. Does decode really collapse after a long prefill?
3. What does a speculative round actually cost, draft versus verify?
4. How much of the remaining time is expert I/O versus GPU work?

---

## 2. The GPU is busy while the host "waits"

`rocm-smi` sampled every 0.6 s during a six-request decode burst:

| metric | value |
| --- | --- |
| GPU use, median | **97.5 %** |
| GPU use, mean | 81.2 % |
| package power, median | 70.1 W |
| decode | 37.2 tok/s median |

The expert cache interval over the same work reported 17.5 ms "host wait" per
token. Both are true: `Prepare` blocks the host waiting for the router's route
copy, but the copy is queued behind GPU work, so the GPU is executing during
that wait. The number is a *latency*, not a *stall*, and optimising it would
not move throughput much on its own.

The conclusion is not "ignore it": the route copy does serialise host and GPU
per layer, and it costs GPU time in the sense that the host cannot run ahead.
But it is not 17 ms of idle GPU per token, which is what the roadmap assumed.

---

## 3. Decode does not collapse after a long prefill

A probe (`benchmarks/regression_probe.py`) alternates warm decodes, a fresh
32K prefill and ten decodes:

```
cycle 0 warm    19.92 tok/s      (first request after idle)
cycle 0 warm    35.11 tok/s
cycle 0 prefill 32595 tok at 992.3 tok/s
cycle 0 recov  0  35.70 tok/s cached=41/41
cycle 0 recov  1  37.62 tok/s
...
cycle 0 recov  7  37.75 tok/s
```

No recovery ramp. The 15-16 tok/s figures recorded in v0.2 came from the first
requests after a *process start*, when the expert cache is seeded but not yet
settled on the workload, not from the prefill that preceded them.

A context sweep makes the same point across sizes (fresh prompt per point, so
each decode runs immediately after a prefill of that length):

| context | prefill tok/s | decode tok/s | draft acceptance |
| ---: | ---: | ---: | ---: |
| 1,094 | 475.1 | 23.53 | 93.5 % |
| 4,149 | 888.1 | 30.64 | 94.2 % |
| 8,219 | 953.7 | 31.59 | 94.1 % |
| 16,357 | 1,003.7 | 32.65 | 96.1 % |
| 32,644 | 1,025.5 | 31.61 | 92.4 % |
| 65,203 | 1,009.0 | 22.53 | 90.9 % |
| 130,332 | 986.1 | 28.52 | 94.3 % |

Decode is flat from 4K to 32K and still 22-29 tok/s at 65K-130K. The 1,094
point is the first request after load: 23.5 tok/s is the cold-cache figure, not
a context effect.

Prefill also improves with length (475 → 1,026 tok/s), which is the fixed
per-request cost being amortised, not a change in marginal rate.

**Correction to the record:** the roadmap's "decode falls to 15-16 tok/s after
a 32K prefill" is a cold-start artefact. What is real is that the *first*
requests after a load run at 55-75 % of steady state, and that a small prompt
(≈1K) prefills at roughly 60 % of the marginal rate of a long one.

---

## 4. What a speculative round costs

`GUFO_DEEPSEEK41_DSPARK_TRACE=1` prints one line per cycle. Over 1,349 cycles
of mixed workloads, grouped by the width the policy chose:

| drafted width | cycles | drafter pass (median) | verify (median) | tokens/cycle |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 321 | 23.9 ms | 62.7 ms | 2 |
| 2 | 290 | 24.1 ms | 75.4 ms | 3 |
| 3 | 247 | 24.1 ms | 87.6 ms | 4 |
| 4 | 167 | 25.6 ms | 101.3 ms | 5 |
| 5 | 324 | 26.2 ms | 111.7 ms | 6 |

Three facts follow.

**The drafter pass costs 24-26 ms regardless of width.** It is one batched
pass, so drafting four tokens instead of one is nearly free on top of the pass
itself. The cost model's prior for this (`draft_ms = 5.5`) is 5× too low, but
the policy's own EMA corrects it within about twenty cycles.

**Verification scales badly.** A plain one-row step is ≈46 ms; verifying five
rows is ≈101 ms. The marginal row costs 12-17 ms, which for six experts
(≈49 MB) is 3-4 GB/s of effective expert traffic. The multi-row expert path is
latency-bound, not bandwidth-bound. This is the largest single inefficiency
found in this investigation: at a perfect 46 ms for five rows, a cycle would be
≈72 ms for five tokens (≈69 tok/s) instead of 127 ms (≈39 tok/s).

**The policy is already near-optimal for the measured costs.** With its
learned acceptance and cost estimates it picks width 4 on code and width 1-3 on
prose, which is what the cost table says to do. See §6 for the experiment that
tried to beat it and failed.

---

## 5. Expert I/O is hidden at the production cache size, with little margin

The expert cache holds 11,124 of 15,360 experts (72 %) in 89.1 GiB. Re-running
the same sweep with a 40 GiB cache isolates how much the remaining I/O matters:

| cache | context | prefill tok/s | decode tok/s | route hits | SSD read/token | host wait/token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 89.1 GiB | 1,096 | 630 | 23.5 | 99.5 % | 4.2 MiB | 1.5 ms |
| 40.0 GiB | 1,096 | **161** | **10.5** | 87-91 % | **270 MiB** | **83 ms** |
| 89.1 GiB | 8,216 | 954 | 31.6 | 99.5 % | 3.8 MiB | 1.5 ms |
| 40.0 GiB | 8,216 | **529** | **11.7** | — | — | — |
| 89.1 GiB | 32,641 | 1,026 | 31.6 | 99.5 % | 3.3 MiB | 1.1 ms |
| 40.0 GiB | 32,641 | 907 | 11.5 | 97.5 % | 3.3 MiB | 1.1 ms |

Two readings, both important:

- **At 89 GiB the system is not I/O-bound.** 4.2 MiB/token of reads at 3 GB/s
  is ≈1.4 ms of a 26-31 ms token, and 63-72 % of it is prefetched. Reads are
  not what limits decode.
- **The margin is one cache size wide.** Halve the cache and the same workload
  becomes 90 % I/O: 270 MiB/token, 83 ms host wait, 11.5 tok/s. Nothing in the
  engine degrades gracefully here; the working set either fits or it does not.

This also kills a tempting idea: raising `PREFILL_BATCH` to 4,096. The store
reserves more headroom for a wider batch, which shrinks the cache, and the
measured result is worse at both sizes (8,218: 805 tok/s versus 954; 32,639:
946 versus 1,026). Rejected.

---

## 6. Rejected experiment: recalibrating the draft cost priors

**Hypothesis.** The cost model starts from `draft_ms = 5.5`, but a drafter pass
costs 26 ms. Setting the priors to the measured values (`draft_ms = 26`,
`verify_ms = {46, 63, 80, 90, 102, 160}`) should make the first cycles of every
request choose better widths, which matters for short generations.

**Result.** Worse on every workload:

| workload | baseline priors | recalibrated priors |
| --- | ---: | ---: |
| code | 38.80 tok/s | 34.78 tok/s |
| prose | 22.40 tok/s | 22.04 tok/s |
| reasoning | 33.73 tok/s | 33.53 tok/s |

The trace explains it: the recalibration shifted the width distribution to
mostly 3 (468 of 994 cycles) while the per-width cost of width 4 in that
session was 184 ms, not the 102 ms prior. The policy's online estimates are
better than a static prior taken from another session, because verification
cost depends on how many *distinct* experts five rows route to, which varies
per request. Reverted; no patch.

---

## 7. Long context, including retrieval

Prefill and generation both hold to 130K, and the needle test — one unique code
placed at a known depth, greedy answer, one attempt, no retry — passes:

| context | depth | result |
| ---: | ---: | --- |
| 16,295 | 10 / 50 / 90 % | 3/3 found |
| 65,142 | 10 / 50 / 90 % | 3/3 found |
| 130,275 | 50 % | found |
| 260,528 | 50 % | found |

8 of 8. Memory after the 256K probe: 118 GiB used, 4 GiB available, no swap
growth. This is retrieval at four sizes and three depths; it is **not** a
validation of 1M-token retrieval, which remains untested. It does move the
claim from "allocated only" to "retrieval verified to 260K on single-fact
probes".

---

## 8. What this changes in the roadmap

| Roadmap item | Before | After this investigation |
| --- | --- | --- |
| P2 expert read sync | "top decode bottleneck, 17 ms stall/token" | Host wait overlaps GPU work; decode is not I/O-bound at 89 GiB. Re-scope to *prefetch coverage* and *the 40 GiB cliff*, not the route copy. |
| P3 Engram AIO | possible win | Engram read CPU is 7.3-7.5 µs/row with 0.00 ms exposed wait; no evidence of a stall. Deprioritise. |
| P5 startup | open | Still open: load 92-102 s, first requests 55-75 % of steady state. |
| P6 draft gating | "implement an adaptive policy" | The engine already has one (acceptance EMA, cost model, probing, learned confidence). The remaining work is the cost of multi-row verification, not the gate. |
| New | — | **Multi-row verification efficiency** is the largest measured inefficiency (12-17 ms marginal rows, 3-4 GB/s effective). |

---

## 9. Remaining opportunities, in measured order

1. **Multi-row expert verification.** Five rows cost 2.2× a one-row pass. Any
   improvement here multiplies with speculation. Requires kernel work in
   `ds41_expert_gemv.hip.cpp` with bit-exactness tests.
2. **Cold-start and small-prompt fixed cost.** A 1K prompt prefills at 630
   tok/s against a 1,187 tok/s marginal rate; the difference is fixed overhead
   plus cold routing. Agents send many such prompts.
3. **Prefetch coverage** (63-72 % → higher) to widen the 89 GiB margin, so a
   smaller cache or a busier machine degrades gracefully.
4. **Long-context decode at 65K** measured 22.5 tok/s on a cold cache; the warm
   figure needs a settle-then-measure protocol before it is quoted.

---

## 10. Reproduction

```sh
GUFO_DEEPSEEK41_DSPARK_TRACE=1 ./start.sh --yes --wait
python3 benchmarks/campaign.py --tag v0.3-baseline-trace --phase decode
python3 benchmarks/regression_probe.py --prefill-tokens 32768 --cycles 1
python3 benchmarks/context_sweep.py --sizes 1024,4096,8192,16384,32768
python3 benchmarks/context_sweep.py --sizes 65536,131072 --gen 128
python3 benchmarks/needle.py --sizes 16384,65536 --depths 0.1,0.5,0.9
# cache A/B
printf '\nEXPERT_CACHE_BYTES=42949672960\n' >> /tmp/cache40.env
./start.sh --config /tmp/cache40.env --yes --wait
python3 benchmarks/context_sweep.py --sizes 1024,8192,32768 --gen 128
```

All figures above come from the JSON records named in the header; the GPU
utilisation sample is in §2 and was taken with `rocm-smi --showuse --showpower`
at 0.6 s intervals during a six-request burst.
