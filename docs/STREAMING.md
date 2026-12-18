# Streaming expert I/O (v0.4 review; v0.5 rebase noted)

> **v0.5 note (upstream Gufo 0.43.0, patches 0001–0004).** Upstream #2047 now supplies the 16,384-row partial-mapped wide prefill with in-pass checkpoints and burst expert reads; it replaced the old v0.4 MXFP4 expert kernels and persistent wide prewarm/retention. BlackRiver patch 0003 keeps the sub-expert readiness API and wave overlap, the deterministic 8 MiB lookahead, Engram I/O stats and activation imatrix, and keeps **16 read workers** (upstream's 32 workers regressed streamed Native 4K prefill ~2× and speculative verification ~30% on the reference host). Patch numbers and v0.4 measurements below are the historical v0.4 record; the current series is summarised in README "Engineering improvements" and reports/0028.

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
| Compute as soon as weights arrive | the streamed store runs resident gate/up during reads (`gate_up_done`), then the decode kernel finishes the rows the reads filled | **sub-expert streaming**: per-task piece readiness (`PartsReady`/`DemandDone`/`DemandFailed`) exposes gate/up and down separately; the overlap callback launches gate+up waves as pieces 0+1 land, then down rows as piece 2 lands, for small batches (<= 128 route rows). Bit-identical to the serial path on native N=4/8 probe checks. Patch 0027 rescans piece readiness after `DemandDone()` so a piece published between the scan and completion check cannot fail a finished phase. |
| Overlap reads / GPU / routing | router prediction during the read overlap, gated by whether the layer missed | **deterministic stall-time lookahead**: small batches predict the next layer when the layer's unguessed cold demand reaches a fixed 8 MiB byte threshold (`kLookaheadMinBytes`), matching libosmos `FWD_LOOK_MIN_BYTES`; zero timing dependence |
| Streaming-aware DSpark depth | draft length was fixed / confidence-only | **adaptive depth**: combines the learned acceptance head, per-row top1-top2 logit margin (new `ds41_v41_logit_margin`), and target expert-cache residency (`ResidentFraction`), while scaling verification cost by cache coldness; greedy token outputs unchanged |
| Cache allocation | first free class slot or grow own class | **mixed-class reuse**: a smaller-class expert reuses the smallest free larger-class slot before growing a new chunk, avoiding budget waste on mixed-type builds |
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
DS41_PREFILL_BATCH=8             # native pass width (kept for compatibility)
DS41_IMATRIX_DUMP=/path.json     # Turbo calibration only: accumulate routed input activation columns
```

These change staging and read granularity only; the eviction policy, cache
capacity and correctness are unchanged. Measure with `tools/stats.py` and the
shutdown `expert cache total:` line before changing defaults.
