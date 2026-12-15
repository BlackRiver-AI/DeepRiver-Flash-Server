# Architecture audit — V0.1 baseline

This is the audit that motivated the V0.2 patch series. It records what the
baseline engine (upstream Gufo 0.42.0 + patch 0001) actually did on this machine,
what the captured evidence shows about its cost, and which of those costs turned
out to be real. It is deliberately written from the artifacts only; where a
number does not exist it says so.

Everything below describes the **engine**, which is upstream Gufo at
`adb90a3618869d27ec94d10908324d899527f7b2`. The BlackRiver contribution is the
patch series `patches/0001..0006` and the tooling; the audit's job is to say
which parts of the engine's behaviour on this checkpoint needed a patch.

## 1. Evidence base

| Artifact | What it is |
| --- | --- |
| `artifacts/v0.1/gufo` | the baseline binary, `sha256 8adcfc77f85be9f326760d9be27ba7d9c2afde33533e3b5a7f78341f49fd669d` |
| `artifacts/v0.1/BUILD-INFO` | `targets=293`, RelWithDebInfo, `gfx1151`, ROCm 7.15 |
| `artifacts/v0.1/.deepriver-source.json` | upstream `adb90a3` + patch 0001 only |
| `artifacts/v0.1/deepriver-baseline.log` | 4.2 MB server log, 23:55:54 → 02:03 |
| `artifacts/v0.1/metrics-after.txt` | `/metrics` snapshot taken from the live process |
| `artifacts/v0.1/stats-after.txt` | `tools/stats.py` aggregation of the same session |
| `artifacts/v0.1/props.json`, `slots.json`, `preflight.json` | server properties, slot state, preflight gates |
| `artifacts/v0.1/bench/decode.json`, `prefill4k.json`, `tools.json` | early bench harness runs |
| `benchmarks/data/20261215-031633-v0.1-baseline-warm.json` | the 6-run warm campaign, later |

The baseline log is a real working session (an agentic chat that grew to a 500K+
token transcript), not a synthetic run. That is a strength for finding stalls and
a weakness for attributing throughput: prompts, cache state and expert residency
change from request to request.

## 2. Configuration as measured

```
--context 1048576 --sessions 1 --stream-experts
PREFILL_BATCH=2048
--think auto --reasoning-effort auto
--speculative dspark --dspark-model <1214 drafter>
--mmproj <1214 vision, BF16>
expert cache 95,907,853,231 B (89.3 GiB)
RAM prompt cache 4 GiB, disk prompt cache 32 GiB budget
```

Preflight warnings in `artifacts/v0.1/preflight.json` already flagged the shape of
the machine: `"maximum profile leaves 4 GiB of host headroom and 2 GiB of GTT
reserve; the desktop may become sluggish during long prefills"`.

## 3. What the baseline does at load

Cold baseline run, timestamps from `artifacts/v0.1/deepriver-baseline.log`:

| time | event | note |
| --- | --- | --- |
| 23:55:54 | `load_started`, `GGUF layout: 7 shards, Engram table in shard 3 of 7` | discovery (patch 0001) |
| 23:55:54 | `backend initialized on AMD Radeon 8060S Graphics (gfx1151)` | |
| 23:55:54 | `native MMQ enabled`, `streaming routed experts: 5.31 GiB dense weights, 115.50 GiB available unified memory` | |
| 23:55:56 | `ROCm startup model cache prepared 5.17 GiB of tensor spans in 2.118s` | |
| 23:56:05 | `DSpark drafter …: 8.09 GiB resident` | |
| 23:57:52 | `event=vision_prepared resident_bytes=970985472 identity_ms=1854.253800 upload_ms=109.735119` | |
| 23:57:53 | `event=backing_prepared … prepare_ms=334`; `expert_cache_grant … grant_bytes=98650206208` | |
| 00:02:17 | `expert seed … cached 10971 of 10984 experts … from 87.78 GiB in 264.48 s (map=177.25s read=87.23s)` | |
| 00:02:17 | `event=load_completed … elapsed_ms=383728 … rss_mib=94672 host_available_mib=5156 gpu_device_used_mib=105738` | |

Two observations the log supports directly:

- **The expert seed is 69 % of the load** (264.48 s of 383.73 s) and of that,
  `map=177.25 s` dominates `read=87.23 s`. Mapping 87.78 GiB of expert pages is
  the single most expensive operation in the process.
- **There is a 107 s gap with no event** between the drafter line (23:56:05) and
  `vision_prepared` (23:57:52). A later run of the same binary does the same two
  steps in under a second of log time, so the gap is disk/page-cache state, not
  code. The audit records it as *unattributed* rather than guessing a phase.

The load is not reproducible in wall time: the same binary records 383,728 ms
(cold), 264,424 ms, and — later, with a warm page cache — 87,031 ms. The code is
identical; only the state of the 232 GiB of model files in the page cache differs.

## 4. Memory layout after load

From the same `load_completed` line and the surrounding events:

| quantity | value |
| --- | --- |
| host RSS | 94,672 MiB |
| host MemAvailable after load | 5,156 MiB |
| GPU device used | 105,738 MiB of 114,688 MiB |
| expert cache granted | 98,650,206,208 B |
| expert cache filled at seed | 87.78 GiB of experts |
| RAM prompt cache | 4,294,967,296 B requested, 3,802,267,648 B backing prepared |
| device estimate before launch | dense 5.46 GiB, router copy 0.15, KV 1.14, prefill workspace 2.45, DSpark 8.42, vision 1.41, Engram staging 0.06 GiB |

The machine is full by design: 4.7 GiB of host headroom is less than the wide
prefill workspace's 1.37 GiB plus the expert cache's floor. Every subsequent
allocation either fits in that headroom or triggers reclaim. This is the
precondition for the wide-prefill stall in report 0003.

## 5. The decode path as measured

Warm decode, 6 measured runs per workload (`benchmarks/data/20261215-031633-v0.1-baseline-warm.json`):

| workload | median tok/s | min | max |
| --- | --- | --- | --- |
| code | 19.073 | 16.997 | 19.157 |
| prose | 18.960 | 18.858 | 19.198 |
| reasoning | 18.577 | 18.516 | 18.669 |

At 19.07 tok/s the token time is 52.4 ms. The engine's own decomposition of that
time is not available — there is no per-kernel timer — but three counters bound
it:

- **Expert streaming wait.** Warm intervals: 1.0–19.6 ms host wait per token
  (`docs/METRICS.md` §5, derived from the same engine counters), i.e.
  2–37 % of the 52.4 ms token time. In the late, contended part of the baseline
  session the same field reads much worse; these are the last six interval lines
  of the baseline log:

```
2026-12-15 01:57:51 [INFO] [ds41] expert cache interval: 99.0% route hits, 23.18 MiB read/token (27.6% prefetched), 64.59 ms host wait/token (44.80 routes, 17.66 reads), 87.91 GiB allocated, 67 tokens
2026-12-15 01:57:54 [INFO] [ds41] expert cache interval: 99.1% route hits, 23.27 MiB read/token (42.7% prefetched), 45.05 ms host wait/token (29.66 routes, 12.77 reads), 87.91 GiB allocated, 64 tokens
2026-12-15 01:57:59 [INFO] [ds41] expert cache interval: 99.2% route hits, 20.81 MiB read/token (31.6% prefetched), 54.10 ms host wait/token (38.33 routes, 13.63 reads), 87.91 GiB allocated, 75 tokens
2026-12-15 01:58:04 [INFO] [ds41] expert cache interval: 99.3% route hits, 18.56 MiB read/token (35.5% prefetched), 66.62 ms host wait/token (40.88 routes, 23.56 reads), 87.91 GiB allocated, 72 tokens
2026-12-15 01:58:08 [INFO] [ds41] expert cache interval: 99.5% route hits, 14.23 MiB read/token (46.8% prefetched), 57.72 ms host wait/token (32.27 routes, 24.19 reads), 87.91 GiB allocated, 64 tokens
2026-12-15 01:58:13 [INFO] [ds41] expert cache interval: 99.0% route hits, 23.43 MiB read/token (38.2% prefetched), 72.42 ms host wait/token (43.37 routes, 27.22 reads), 87.91 GiB allocated, 64 tokens
```

  Those intervals follow a long prefill, when the expert cache has been pushed
  out; the measured wait (45–72 ms/token) exceeds the warm token time, which is
  why the post-prefill decode rate in the request log is 15–16 tok/s and the warm
  figure is 19.
- **Speculation.** Zero drafts (section 6), so no verification work and no
  acceptance benefit.
- **Prefix cache.** 97.5 % hits over 17,256,021 queries (`stats-after.txt`), so
  prefill work is mostly cache restoration, not computation.

The 19 tok/s decode is therefore best described as "one forward pass per token,
with expert streaming wait of 1–20 ms per token in the warm state and much worse
after a long prefill". A finer breakdown is **not measured**: the engine exposes
phases, not kernel durations.

## 6. Speculation

`--speculative dspark` was enabled, the drafter was loaded (8.09 GiB resident),
and it produced nothing. Three independent pieces of evidence:

```
artifacts/v0.1/metrics-after.txt
llamacpp:spec_decode_num_drafts_total 1065
llamacpp:spec_decode_num_draft_tokens_total 0
llamacpp:spec_decode_num_accepted_tokens_total 0
```

```
artifacts/v0.1/deepriver-baseline.log — 77,328 occurrences
ds41_mmq_grouped_vec_typed: unsupported type 30
```

and `draft_accepted=0 draft_proposed=0` on every completed request, with
`draft_rounds` as high as 41. The only speculative mechanism still working was
the prompt-lookup copier (`artifacts/v0.1/stats-after.txt`:
`lookup 87.0% accepted of 7774 tokens (prompt lookup)`).

Root cause and fix: report 0002. The consequence for the audit is that the
baseline's 19 tok/s is the *unspeculated* rate, and the 34 tok/s DSpark figure in
V0.2 is not an optimisation of the baseline's decode loop but the first time the
feature worked.

## 7. Engram

The 103.00 GiB table is read row by row, 48 rows per token (2 layers × 3 n-gram
columns × 8 heads), 144 B per row. V0.1 had no timers on that path and said so:

```
artifacts/v0.1/stats-after.txt
engram       not instrumented in this build
```

The audit could therefore only observe that a 17,713-token prefill cost
`ttft_ms=77246.0` end to end (request `r423`), with no way to separate Engram
I/O from attention and experts. Instrumenting it (report 0005) later showed the
read is 7.32–7.50 µs/row warm with `host_wait=0.00 ms`, i.e. **the Engram was not
a stall source at that size** — a conclusion the baseline could not have reached,
and one that closed an investigation rather than opening an optimisation.

## 8. The wide prefill workspace

The single largest stall in the baseline: 19 `wide_prefill_acquire` events
totalling 344,684 ms of mapping in one session, of which the first was
124,731.021964 ms, and an unmap of 23–121 ms after every prefill. Request `r315`
(9,167 tokens prefilled) reports `ttft_ms=146188.0` at `prefill_tps=62.7`. Root
cause and fix: report 0003.

## 9. The prompt cache

From `artifacts/v0.1/metrics-after.txt`:

```
llamacpp:prompt_tokens_total 413693
llamacpp:prompt_tokens_cached_total 16823635
```

16.8 M of 17.2 M prompt tokens were served from cache; 413,693 were actually
prefilled. `stats-after.txt` puts the prefix-cache hit rate at 97.5 % and the
disk-cache write volume at ~12 MB per short request (`cache_disk_queued_bytes`
≈ 11.8–12.0 MB in the request lines).

This is the reason prefill *throughput* was a secondary concern in the baseline:
the agentic workload rarely re-prefills. It also produced the audit's most
dangerous measurement trap — a cache restore looks like a very fast prefill if
the harness divides prompt tokens by wall time. See `negative-results.md`.

## 10. Where the time went

Attributable, measured, in the cold baseline process:

| block | time | share of load | source |
| --- | --- | --- | --- |
| expert seed (map 177.25 s + read 87.23 s) | 264.48 s | 68.9 % of 383.73 s | `expert seed … 264.48 s` |
| vision identity hash + upload | 1.964 s | 0.5 % | `identity_ms=1854.253800 upload_ms=109.735119` |
| ROCm tensor-span cache | 2.118 s | 0.6 % | `prepared 5.17 GiB of tensor spans in 2.118s` |
| everything else (shard mapping, dense weight placement, GPU init, session creation) | 115.2 s (= 383.73 − 264.48 − 1.964 − 2.118), which includes a 107 s span with no log event | not attributed | no event |

During requests, the measured costs were:

| block | value | source |
| --- | --- | --- |
| wide-workspace map | 91.6–189,424.8 ms per acquire, 19 times | `wide_prefill_acquire` |
| wide-workspace unmap | 23.9–120.5 ms per prefill, 18 times | `wide_prefill_release` |
| expert streaming wait per token | 1.0–19.6 ms warm; 45–72 ms after a long prefill | `expert cache interval` |
| speculation | 0 tokens | `/metrics` |
| Engram row I/O | not measured | `stats-after.txt` |
| prompt cache restore | 0.4–12.6 ms per request | `cache_restore_ms` |

Not measured at all: kernel-level time inside attention, MoE, hyper-connections,
the Engram dequantize and the sampler; SSD service time per read; GPU occupancy.

## 11. What was *not* the bottleneck

An audit that only lists defects is misleading. Three suspects were cleared:

- **Expert cache hit rate.** 99.2–99.9 % in warm decode intervals. The store is
  doing its job; the cost is the 1.45–6.35 MiB/token that still has to come from
  the SSD, not a miss storm.
- **Engram I/O.** Proven cheap after instrumentation (7.32 µs/row, zero host
  wait) — the 103 GiB table's existence was a *memory-layout* problem (shard
  discovery) rather than a runtime I/O problem.
- **The prompt cache.** 97.5 % hit rate; the 4 GiB RAM / 32 GiB disk split was
  sufficient for this workload. Cache misses were 413,693 of 17.2 M tokens.

## 12. The defects, and where each is fixed

Six patches address five defects plus one observability gap; 0005 is
instrumentation, not a fix.

| # | observed | mechanism | addressed by |
| --- | --- | --- | --- |
| 1 | checkpoint does not load | Engram table assumed last; it is shard 3 of 7 | 0001 |
| 2 | 77,328 warnings, 0 drafts | grouped MMQ has no BF16 case; drafter `o_a` is BF16 | 0002 |
| 3 | 124.7 s first-long-prompt stall, 19 maps/session | 1.37 GiB of pages created under host pressure, released after every prompt | 0003 |
| 4 | Markov stage on the slow path | Q4 quantizer and its loader predicate were F16-only; `markov_w2` is BF16 | 0004 |
| 5 | Engram cost unknown | no timers on the row reader | 0005 |
| 6 | 927 MiB given to an unused tower | vision uploaded at load | 0006 |

## 13. Baseline vs V0.2 at a glance

| quantity | V0.1 | V0.2 | source |
| --- | --- | --- | --- |
| warm decode, code | 19.07 tok/s | 34.06 tok/s (DSpark) / 19.75 (no DSpark) | campaigns |
| warm decode, reasoning | 18.58 | 31.65 / 19.42 | campaigns |
| warm decode, prose | 18.96 | 21.62 / 19.69 | campaigns |
| draft tokens | 0 | 97–118 per 128-token answer | `/metrics` vs request lines |
| first wide map (pages not yet created) | 124,731.021964 ms | not timed (moved into load) | logs |
| map events per session | 19 | 1 | logs |
| first long-prefill TTFT | 146,188.0 ms for 9,167 tokens | 17,084.0 ms for 16,342 tokens | logs |
| drafter residency | 8.09 GiB | 8.05 GiB | load lines |
| vision at load | 970,985,472 B | 0 | load lines |
| fresh prefill 32K | 923.44 tok/s (with a 674.19 ms map in the session) | 930.93 tok/s (DSpark) / 950.68 (no DSpark) | campaigns |
| Engram I/O | not measured | 7.32–7.50 µs/row, host_wait 0.00 ms | instrumented run |

## 14. What the audit cannot say

- **No kernel profile.** There is no measurement of where inside a forward pass
  the 52.4 ms goes beyond the expert-streaming wait. `perf`/`rocprof` runs are
  not part of the captured evidence.
- **No SSD service-time distribution.** `read/token` is bytes, not latency; an
  implied bandwidth can be derived but the engine does not record elapsed read
  time (`docs/METRICS.md` §5 says so explicitly).
- **No multi-session or batched data.** `--sessions 1` throughout.
- **No long-context quality data.** The baseline's transcript exceeded 500K
  tokens (`llamacpp:n_tokens_max 512596`), but retrieval quality was never
  evaluated; allocation is not quality.
- **No cold-start repetition.** The load figure is a single cold run plus two
  later warm ones; there is no distribution.
- **No A/B per patch.** The V0.2 numbers are a stack; only the wide-workspace
  latency, the drafter residency and the vision residency are isolated by
  construction.

## 15. Method notes

- The baseline binary and its source pin are preserved under `artifacts/v0.1/`,
  including the single patch it carries, so the audit's "before" can be rebuilt
  and re-measured.
- The `/metrics` snapshot is a live scrape (`artifacts/v0.1/metrics-after.txt`),
  the stats file is `tools/stats.py`'s aggregation of the same process, and the
  log is the engine's own output. Where they disagree, the log wins.
- Numbers in this document are quoted, not recomputed, except where an arithmetic
  ratio is labelled as such (the 52.4 ms token time, the 68.9 % seed share).
