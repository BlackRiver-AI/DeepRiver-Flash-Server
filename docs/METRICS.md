# Runtime metrics

DeepRiver exposes what the pinned Gufo engine actually instruments, plus two
DeepRiver additions (Engram I/O counters, wide-prefill log events). Nothing
below is estimated at runtime; gaps are named rather than filled.

Ways to read them:

```sh
tools/stats.py                                  # one snapshot (HTTP + /proc + /sys)
tools/stats.py --watch 10                       # interval rates every 10 s
tools/stats.py --from-log logs/deepriver.log    # expert-cache summary after stop
curl -sS http://127.0.0.1:8091/metrics
curl -sS http://127.0.0.1:8091/slots | python3 -m json.tool
curl -sS http://127.0.0.1:8091/props | python3 -m json.tool
```

Every generated response also carries a `Server-Timing` header
(`ttft;dur=…, inter_token;dur=…, max_inter_token;dur=…`) and a `usage` object.

---

## 1. Requested metrics

| Metric | Source | Status |
| --- | --- | --- |
| **Prefill tokens/s** | `/metrics`: `gufo_slot_prompt_tokens_total / gufo_slot_prefill_seconds_total`; per request `usage.prompt_tokens_per_second`; `/slots` `prompt_ms` | live |
| **Decode tokens/s** | `/metrics`: `gufo_slot_generated_tokens_total / gufo_slot_decode_seconds_total`; `usage.completion_tokens_per_second`; `gufo_inter_token_latency_seconds_*` | live |
| **DSpark acceptance** | per response only: `usage.draft_tokens_accepted / usage.draft_tokens`; global counters exist for drafts and accepted tokens but not for rounds accepted per draft | live (aggregate by hand) |
| **Expert-cache hit rate** | internal `expert_stream::Stats` (`hits/uses`); printed as `expert cache total: N% route hits …` when the store closes | shutdown only |
| **SSD read throughput** | same line: `MiB read/token`, plus `expert reads: N direct, M buffered`. No MiB/s series | shutdown only |
| **Engram lookup latency** | `DS41_ENGRAM_STATS=1`: per-interval and total lines with read CPU, dequantise time and host wait per row (patch 0005) | instrumented, off by default |
| **Wide prefill mapping** | log events `wide_prefill_acquire` / `wide_prefill_release` with `map_ms`, `unmap_ms`, `wide_bytes`, available before/after | log only |
| **GPU memory** | `/sys/class/drm/card*/device/mem_info_gtt_total`, `mem_info_gtt_used`, `mem_info_vram_used` (via `tools/stats.py`); no `/metrics` gauge | external |
| **Host memory** | `/proc/meminfo` (MemTotal, MemAvailable, Swap), `/proc/pressure/memory`; via `tools/stats.py` | external |
| **Prompt-cache statistics** | `gufo_prefix_cache_queries_total`, `gufo_prefix_cache_hits_total`; `/slots` `n_prompt_tokens_cache`; `usage.cached_tokens`; `gufo_prompt_state_*` | live |

---

## 2. Live Prometheus families

Counters and gauges worth knowing. Names keep upstream's `llamacpp:` prefix for
llama-server compatibility; that is not a claim about the backend.

| Family | Type | Meaning |
| --- | --- | --- |
| `llamacpp:prompt_tokens_total` | counter | prompt tokens processed, **excluding** cache hits |
| `llamacpp:prompt_tokens_cached_total` | counter | prompt tokens reused from cache |
| `llamacpp:prompt_seconds_total` | float counter | prompt processing time |
| `llamacpp:tokens_predicted_total` | counter | generated tokens |
| `llamacpp:tokens_predicted_seconds_total` | float counter | decode time |
| `llamacpp:prompt_tokens_seconds` | gauge | last prefill rate |
| `llamacpp:predicted_tokens_seconds` | gauge | last decode rate |
| `llamacpp:requests_processing` | int gauge | admitted requests |
| `llamacpp:requests_deferred` | int gauge | requests waiting for a session |
| `llamacpp:kv_cache_usage_ratio` | gauge | in-flight tokens / (sessions x context) |
| `llamacpp:n_tokens_max` | max counter | largest observed sequence |
| `llamacpp:spec_decode_num_drafts_total` | counter | verification rounds |
| `llamacpp:spec_decode_num_draft_tokens_total` | counter | draft tokens proposed |
| `llamacpp:spec_decode_num_accepted_tokens_total` | counter | draft tokens accepted |
| `gufo_spec_lookup_tokens_total` | counter | prompt-lookup copies proposed |
| `gufo_spec_lookup_accepted_tokens_total` | counter | prompt-lookup copies accepted |
| `gufo_prompt_tokens_total` | counter | admitted prompt tokens, including cache |
| `gufo_prefix_cache_queries_total` | counter | tokens queried on cache-enabled admission |
| `gufo_prefix_cache_hits_total` | counter | tokens reused on cache-enabled admission |
| `gufo_time_to_first_token_seconds` | histogram | TTFT |
| `gufo_inter_token_latency_seconds` | histogram | ITL |
| `gufo_time_per_output_token_seconds` | histogram | mean per-token time per request |
| `gufo_e2e_request_latency_seconds` | histogram | arrival to completion |
| `gufo_request_queue_seconds` | histogram | arrival to admission |
| `gufo_request_prefill_time_seconds`, `gufo_request_decode_time_seconds` | histogram | phase time per request |
| `gufo_request_prompt_tokens`, `gufo_request_generation_tokens` | histogram | request sizes |
| `gufo_request_params_max_tokens` | histogram | requested output caps |
| `gufo_request_success_total{finished_reason}` | counter | `stop` / `length` |
| `gufo_request_preemptions_total` | counter | stopped to free shared state |
| `gufo_shared_state_*` | gauges/counters | shared session-state accounting (hidden unless shared) |
| `gufo_prompt_state_*` | gauges | RAM prompt-cache admission budget |
| `gufo_slot_prompt_tokens_total{slot}`, `gufo_slot_prefill_seconds_total{slot}`, `gufo_slot_generated_tokens_total{slot}`, `gufo_slot_decode_seconds_total{slot}` | counters | per-session totals |
| `gufo_device_lost_total` | counter | confirmed GPU context losses |

Histogram buckets: request latency spans 1 ms to 1,200 s; token latency spans
1 ms to 30 s; prompt/generation size buckets run 1 to 1,048,576.

---

## 3. Reading DSpark acceptance

Acceptance is reported per response, not as a global ratio:

```json
"usage": {
  "prompt_tokens": 41, "completion_tokens": 128,
  "cached_tokens": 41,
  "completion_tokens_per_second": 30.61125907827138,
  "draft_tokens": 117, "draft_tokens_accepted": 100
}
```

`100 / 117 = 85.5 %` for that request. `bench/bench.py` and
`benchmarks/campaign.py` record the same fields.

Measured greedy acceptance on the reference machine: code 89–96%, reasoning
79–87%, prose 44–61%. Prose is where DSpark earns little; see
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) DR-07.

Do not compute acceptance by dividing the two counters across a mixed
workload: the ratio is text-dependent and a mixed average describes no
workload in particular.

---

## 4. Engram I/O (DeepRiver instrumentation)

Set `DS41_ENGRAM_STATS=1` in the server environment. `EngramPool` then counts
jobs, rows, bytes, read CPU time, dequantise time and caller wait, and logs an
`interval` line every 2 s plus a `total` line at close:

```
ds41: Engram interval: jobs=536 rows=2501232 read=343.49 MiB read_cpu=44807.04 ms (17.91 us/row) dequant=1315.10 ms (0.53 us/row) host_wait=170.01 ms
ds41: Engram total: jobs=542 rows=2502048 read=343.60 MiB read_cpu=46452.44 ms (18.57 us/row) dequant=1315.42 ms (0.53 us/row) host_wait=184.18 ms
```

A cleaner measurement comes from a single long prompt. On a 17.7K-token
prompt: 783,264 rows, 107.6 MiB, read CPU 7.32–7.50 us/row, dequantise
0.63 us/row, host wait 0.00 ms.

What this says: at that prompt size Engram reads were not a stall. What it does
not say: nothing about retrieval quality, and nothing about a 1M-token prompt.

The atomics and clocks are only touched when the variable is set; there is no
cost when it is not.

---

## 5. Expert cache and SSD after a run

`stop.sh` lets the engine close cleanly, which writes the only expert-cache
summary:

```
expert cache total: 99.1% route hits, 1.86 MiB read/token, 2.61 ms host wait/token
  (1.95 routes, 0.54 reads), 89.32 GiB allocated, 139.95 GiB prefetched (4.96 GiB dropped)
```

```sh
tools/stats.py --from-log logs/deepriver.log
```

The fields:

| Field | Meaning |
| --- | --- |
| route hits % | `hits / uses` over the run |
| MiB read/token | demand bytes read per generated token |
| host wait/token | time the decoder waited for demand reads |
| routes, reads | average routed rows and read tasks per token |
| allocated | final cache size |
| prefetched, dropped | bytes staged by background prefetch, and bytes no `Prepare` consumed |

From `read/token` and the measured decode rate you can derive an implied SSD
bandwidth (MiB/token x tokens/s), but the engine does not record elapsed read
time, so there is no MiB/s gauge.

Note that this line is an average over the whole process lifetime. A run that
included a long prefill and a cold start will show worse numbers than the warm
steady state, which the per-interval lines in the log show separately
(99.2–99.9% route hits, 1.45–6.35 MiB/token, 25–46% prefetched, 1.0–19.6 ms
wait during warm decode).

---

## 6. Lifecycle events in the log

| Event | Fields |
| --- | --- |
| `GGUF layout` | shard count, Engram shard index, backbone count |
| `Engram table …` | path, shard position, GiB, row bytes |
| `expert seed (…)` | cached/total experts, ranking source, GiB, seconds, map and read split |
| `load_completed` | `elapsed_ms`, sessions, context, `speculative`, `draft_limit`, `disk_cache`, `rss_mib`, `host_available_mib`, `gpu_device_used_mib`, `gpu_device_total_mib` |
| `wide_prefill_acquire` | `mapped`, `remaining_tokens`, `wide_bytes`, `released_bytes`, `release_ms`, `map_ms`, available before/after |
| `wide_prefill_release` | `unmap_ms`, `restored_bytes` |
| `shutdown_requested` | signal number |
| `expert cache total` | section 5 |
| `Engram interval` / `Engram total` | section 4 |

A per-request trace is available when the server is started with tracing
enabled; it writes `prompt_tokens`, `cache` (`memory`/`disk`/`miss`),
`cached_tokens`, `common_prefix_tokens`, `nearest_checkpoint_tokens`,
`generated_tokens`, `finish` and the piece boundaries. It is off by default.

---

## 7. Known gaps and why

* **Live expert-cache/SSD stats.** `expert_stream::Stats` lives behind the
  model extension's private store and is only logged on close. Exposing it as a
  Prometheus family needs an extension-metrics API this Gufo build does not
  provide.
* **DSpark acceptance aggregate.** Available per response and as raw draft
  counters; a rolling acceptance gauge would need a new registration in the
  runner.
* **Engram retrieval quality.** The counters measure I/O cost, not whether the
  right rows were selected. That needs a task-level evaluation, which does not
  exist here.
* **GPU clocks, temperature, power.** Not collected. See
  [HARDWARE.md](HARDWARE.md) section 6.
* **Disk-cache I/O volume.** The server logs `cache_disk_queued_bytes` per
  request; there is no cumulative byte counter in `/metrics`.

These are documented limits of the current build, not silently missing
features.
