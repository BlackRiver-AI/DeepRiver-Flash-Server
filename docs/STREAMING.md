# Streaming expert I/O (v0.4 review)

The v0.3 engine already streams routed experts through Gufo's
`expert_stream` store: demand-first scheduling, two demand/prefetch stages,
1 MiB read tasks cut at 4 KiB file offsets, sixteen read workers, class-LRU
eviction with a per-layer clock, router-predicted prefetch and a separate
prefetch half so speculative reads never occupy the demand stage.

This page compares that against the libosmos v0.31.0 techniques named in the
v0.4 campaign, and records what changed.

| Technique | v0.3 state | v0.4 action |
| --- | --- | --- |
| Bounded speculative SSD prefetch | `prefetch_stage_rows` per half, jobs dropped when their window is stale | exposed as `DS41_PREFETCH_STAGE_ROWS`; default unchanged |
| Cancellation of obsolete speculative reads | a prefetch job for a layer the decoder already passed is dropped and counted (`prefetch_dropped_bytes`) | no code change needed; already present |
| Demand-first read scheduling | demand stage is serviced before the background sweep; prefetch yields | documented |
| ~1 MiB split reads, tunable | fixed `kReadBytes = 1 MiB` | `DS41_READ_CHUNK_KIB` (256 KiB-8 MiB) |
| Bounded speculative read-ahead | the two prefetch halves hold `2 x prefetch_stage_rows`; a prepare waits only for its own rows | exposed `DS41_PREFETCH_STAGE_ROWS` |
| Isolation of speculative reads from the cache | prefetch writes its own parity half, never a live cache slot | documented |
| Promotion without copies | a consumed prefetch row becomes the cache row in place | documented |
| Compute as soon as weights arrive | the streamed store runs resident gate/up during reads (`gate_up_done`), then the decode kernel finishes the rows the reads filled | already present for the IQ types; the native MXFP4 path uses the same hook |
| Overlap reads / GPU / routing | router prediction is submitted with the prepare; the next layer's prefetch runs during this layer's decode | already present |
| Streaming-aware DSpark depth | draft length is model-set and fixed | **not implemented**; would need a stall-aware policy and its own A/B, not added speculatively |
| Deterministic eviction independent of I/O completion | eviction is clock/class based; slot choice does not depend on completion order, but promotion timing does | reviewed; no reproducible ordering defect found, no change |

## What was measured

Synthetic MXFP4 expert GEMV (v0.4 native decode) runs at 54-60 GB/s per
single-slot gate/up pass against the IQ2 formats' ~200 GB/s; the native
backbone therefore relies more on cache hits than the mixed checkpoint. No
end-to-end native streaming measurement exists yet.

## Tuning knobs

```
DS41_READ_CHUNK_KIB=1024         # read task size (256..8192)
DS41_DEMAND_STAGE_ROWS=64        # demand stage rows (8..512)
DS41_PREFETCH_STAGE_ROWS=96      # rows per prefetch half (8..512)
DS41_PREFILL_BATCH=8             # native pass width until a batched kernel exists
```

These change staging and read granularity only; the eviction policy, cache
capacity and correctness are unchanged. Measure with `tools/stats.py` and the
shutdown `expert cache total:` line before changing defaults.
