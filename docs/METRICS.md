# Runtime metrics

DeepRiver exposes what the pinned Gufo engine actually instruments. Nothing
below is estimated at runtime; gaps are named.

Two ways to read them:

```sh
tools/stats.py                 # one snapshot (HTTP + /proc + /sys)
tools/stats.py --watch 10      # interval rates every 10 s
tools/stats.py --from-log logs/deepriver.log   # expert-cache summary after stop
curl -sS http://127.0.0.1:8091/metrics
curl -sS http://127.0.0.1:8091/slots | python3 -m json.tool
curl -sS http://127.0.0.1:8091/props | python3 -m json.tool
```

Every chat completion also carries a `Server-Timing` header
(`ttft;dur=…, inter_token;dur=…, max_inter_token;dur=…`) and a `usage` object.

---

## 1. Requested metrics

| Metric | Source | Status |
| --- | --- | --- |
| **Prefill tokens/s** | `/metrics`: `gufo_slot_prompt_tokens_total / gufo_slot_prefill_seconds_total`; per request `usage.prompt_tokens_per_second`; `/slots` `prompt_ms` | live |
| **Decode tokens/s** | `/metrics`: `gufo_slot_generated_tokens_total / gufo_slot_decode_seconds_total`; `usage.completion_tokens_per_second`; `gufo_inter_token_latency_seconds_*` (mean ITL) | live |
| **DSpark acceptance** | per response only: `usage.draft_tokens_accepted / usage.draft_tokens` (also `draft_rounds` internally). No global counter. | partial |
| **Expert-cache hit rate** | internal `expert_stream::Stats` (`hits/uses`); printed once when the engine closes: `expert cache total: N% route hits …`. | shutdown only |
| **SSD read throughput** | same shutdown line: `MiB read/token`, plus `expert reads: N direct, M buffered`. No MiB/s series. | shutdown only |
| **Engram lookup latency** | not instrumented anywhere in the engine. | **missing** |
| **GPU memory** | `/sys/class/drm/card*/device/mem_info_gtt_total|_used`, `mem_info_vram_used` (via `tools/stats.py`); `/metrics` has no GPU gauge. | external |
| **Host memory** | `/proc/meminfo` (MemTotal, MemAvailable, Swap), `/proc/pressure/memory`; `tools/stats.py`. | external |
| **Prompt-cache statistics** | `gufo_prefix_cache_hits_total`, `gufo_prefix_cache_queries_total`; `/slots` `n_prompt_tokens_cache`; `usage.cached_tokens`; `gufo_prompt_state_*` (budget/reserved/available). Disk-cache volumes appear in logs. | live |

## 2. Other live counters worth knowing

| Counter | Meaning |
| --- | --- |
| `gufo_time_to_first_token_seconds_*` | TTFT histogram (mean from `_sum/_count`) |
| `gufo_prompt_tokens_total` | prompts processed |
| `gufo_request_prefill_time_seconds_*`, `gufo_request_decode_time_seconds_*` | per-request phase time |
| `gufo_request_queue_seconds_*` | scheduling wait |
| `gufo_request_preemptions_total`, `gufo_shared_state_pauses_total` | memory-pressure preemption |
| `gufo_shared_state_bytes`, `_charged_bytes`, `_reclaimable_bytes` | session-state accounting |
| `gufo_prompt_state_budget_bytes`, `_reserved_bytes`, `_available_bytes` | prompt-cache admission |
| `gufo_spec_lookup_tokens_total`, `gufo_spec_lookup_accepted_tokens_total` | prompt-lookup acceleration (not DSpark) |
| `gufo_device_lost_total` | GPU reset/loss |
| `gufo_slot_*` | per-slot token and time totals |

`/props` adds `n_ctx`, `total_slots`, `max_prompt_tokens` and the sampling
defaults; `/slots` adds `speculative`, `n_prompt_tokens`, `n_prompt_tokens_cache`,
`prompt_ms`, `predicted_ms`.

## 3. Reading DSpark acceptance

The engine reports it per request, not globally:

```json
"usage": {
  "prompt_tokens": 32768, "completion_tokens": 256,
  "prompt_tokens_per_second": 980.1, "completion_tokens_per_second": 25.4,
  "draft_tokens": 178, "draft_tokens_accepted": 121
}
```

`121/178 = 68 %` acceptance for that request. `bench/bench.py` records the same
fields in `bench/results/*.json`.

## 4. Expert cache and SSD after a run

`stop.sh` lets the engine close cleanly, which writes the only expert-cache
summary:

```
expert cache total: 72.4% route hits, 3.81 MiB read/token, 0.42 ms host wait/token
  (6.02 routes, 3.12 reads), 85.5 GiB allocated, 12.1 GiB prefetched (0.4 GiB dropped)
expert reads: 1823441 direct, 91202 buffered
```

```sh
tools/stats.py --from-log logs/deepriver.log
```

From `read/token` and the measured decode rate you can derive SSD bandwidth
(`MiB/token × tokens/s`), but the engine does not record elapsed read time, so
no MiB/s gauge exists.

## 5. Known gaps and why

* **Engram latency** — the row reads are positioned I/O inside the decoder;
  there is no timer around them. Adding one would touch the hot path and needs
  its own validation; it is not fabricated here.
* **Live expert-cache/SSD** — `Stats` lives behind the engine's private store
  and is only logged on close. Exposing it as a Prometheus family needs an
  extension-metrics API that this Gufo build does not provide.
* **DSpark acceptance aggregate** — available per response; a rolling gauge
  would need a new registration in the runner.

These are deliberate, documented limits of the current build, not silently
missing features.
