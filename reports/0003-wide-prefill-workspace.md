# 0003 — Persistent, prewarmed wide prefill workspace

## 1. Summary

The wide prefill rows are ~1.37 GiB of device-mapped tail pages plus pinned host
rows. V0.1 created them on the first long prompt — after the expert cache had
filled host memory — and unmapped them after every prefill. The first acquire in
the recorded baseline took **124,731.021964 ms**, the next two took
7,446.854806 ms and 5,319.380693 ms, and steady state cost 101–245 ms per long
prompt plus a 23–120 ms unmap. V0.2 prepares the mapping at session bind, before
the expert cache is seeded, and keeps it: the recorded acquire is
`map_ms=0.055415`.

## 2. Problem statement

A long prompt runs with a wider batch than the default (4,096 rows instead of
2,048), which needs extra rows in every aliased activation buffer. Those extra
rows live in a reserved address range whose pages are mapped on demand. Two
things were wrong with V0.1's handling:

1. **When** the pages were created: on the first long prompt, i.e. after the
   expert cache had already consumed the host's free memory. Creating ~1.2 GiB of
   pinned/backed pages at that moment is the slowest possible time to do it.
2. **How long** they lived: `WidePrefill::End` released the rows when a prompt
   finished, so the next agent turn paid the whole cost again, and every release
   also let the expert cache grow back, changing residency for the following
   requests.

## 3. Original implementation

`runtime/v41_decode.cpp`, `ds41_decoder_map_wide`, before the patch:

```c
  /* A pending lookahead read writes the Engram host rows. */
  join_engram_ahead(sh);
  sh.wide_mapped = true;
  const uint64_t extra = sh.wide.capacity - sh.narrow.capacity;
  bool ok = sh.tail_pages.Map();
  for (auto& set : sh.engram_wide)
    for (float*& p : set)
      ok = ok &&
           hipHostMalloc(&p, extra * kEngramIn * sizeof(float)) == hipSuccess;
  ok = ok && hipHostMalloc(&sh.wide.embd_pinned,
                           sh.wide.capacity * (kDim + kHc) * sizeof(float)) ==
                 hipSuccess;
  for (const auto& [p, bytes] : sh.wide_rows)
    ok = ok && hipMemset(p, 0, bytes) == hipSuccess;
  ok = hipDeviceSynchronize() == hipSuccess && ok;
  if (!ok) {
    (void)hipGetLastError();
    fprintf(stderr, "ds41: wide batch rows not mapped\n");
    release_wide(sh);
    return 1;
  }
  sh.views = sh.wide;
```

`runner.cpp`, `WidePrefill`, before the patch:

```c
  void Acquire(Session& session, std::size_t remaining) {
    const std::lock_guard lock(mutex_);
    auto* store = model_->ExpertStore();
    const std::uint64_t bytes = session.WideScratchBytes();
    if (owner_ || refused_ == &session || !bytes)
      return;
    ...
    const bool mapped = after >= need && session.MapWideScratch();
```

```c
  // Ends `session`'s prompt: releases the rows if it holds them.
  void End(const Session& session) noexcept {
    const std::lock_guard lock(mutex_);
    if (refused_ == &session)
      refused_ = nullptr;
    if (owner_ == &session)
      ReleaseLocked();
  }
```

There was no `Prewarm`, no retention time, and `Idle` released unconditionally:

```c
  void Idle() noexcept {
    const std::lock_guard lock(mutex_);
    refused_ = nullptr;
    if (owner_)
      ReleaseLocked();
  }
```

## 4. Evidence of the bottleneck

All lines below are from `artifacts/v0.1/deepriver-baseline.log`
(also `logs/deepriver-20261214-235554.log`).

First long prompt of the session, 9,167 tokens remaining to prefill:

```
2026-12-15 00:14:24 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=9167 wide_bytes=1468071936 released_bytes=0 release_ms=0.078829 map_ms=124731.021964 available_before_bytes=4675022848 available_after_release_bytes=4675022848
2026-12-15 00:14:46 [INFO] [prefill] event=wide_prefill_release unmap_ms=120.518927 restored_bytes=0
```

The next two:

```
2026-12-15 00:16:04 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=17713 wide_bytes=1468071936 released_bytes=0 release_ms=0.103916 map_ms=7446.854806 available_before_bytes=5262684160 available_after_release_bytes=5262684160
2026-12-15 00:17:14 [INFO] [prefill] event=wide_prefill_release unmap_ms=23.880304 restored_bytes=0
2026-12-15 00:17:43 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=12850 wide_bytes=1468071936 released_bytes=0 release_ms=0.149101 map_ms=5319.380693 available_before_bytes=5493497856 available_after_release_bytes=5493497856
2026-12-15 00:18:06 [INFO] [prefill] event=wide_prefill_release unmap_ms=24.470287 restored_bytes=0
```

Steady state, three consecutive long prompts:

```
2026-12-15 00:18:22 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=9365 wide_bytes=1468071936 released_bytes=0 release_ms=0.136467 map_ms=101.237271 available_before_bytes=6016520192 available_after_release_bytes=6016520192
2026-12-15 00:18:34 [INFO] [prefill] event=wide_prefill_release unmap_ms=31.892998 restored_bytes=0
2026-12-15 00:19:05 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=11316 wide_bytes=1468071936 released_bytes=0 release_ms=0.137639 map_ms=106.818502 available_before_bytes=6036877312 available_after_release_bytes=6036877312
2026-12-15 00:19:20 [INFO] [prefill] event=wide_prefill_release unmap_ms=47.670709 restored_bytes=0
2026-12-15 00:19:40 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=10355 wide_bytes=1468071936 released_bytes=0 release_ms=0.080241 map_ms=101.923275 available_before_bytes=5993127936 available_after_release_bytes=5993127936
2026-12-15 00:19:54 [INFO] [prefill] event=wide_prefill_release unmap_ms=42.643583 restored_bytes=0
```

The visible effect on a request is a TTFT that has nothing to do with prefill
speed. Request `r315` (9,167 tokens prefilled out of a 75,632-token prompt)
reports `ttft_ms=146188.0` at `prefill_tps=62.7`, in the same log:

```
2026-12-15 00:15:57 [INFO] [http] request=r315 event=completed ... ttft_ms=146188.0 prefill_tps=62.7 decode_tps=12.5 ... draft_accepted=0 draft_proposed=0 draft_rounds=15 ...
```

Aggregate over the baseline session (`artifacts/v0.1/deepriver-baseline.log`,
19 acquire lines):

| statistic | value |
| --- | --- |
| acquire events | 19 |
| total `map_ms` | 344,684.462271 ms |
| minimum | 91.589451 ms |
| median | 245.286061 ms |
| maximum | 189,424.841709 ms |
| release events | 18 |
| total `unmap_ms` | 798.894936 ms |
| `unmap_ms` range | 23.880304 – 120.518927 ms |

The 124,731.021964 ms and 189,424.841709 ms values are the two outliers that make
the distribution useless as an average; they are real and dominate the session.

A later V0.1 run (`logs/deepriver-20261215-032242.log`, same baseline binary,
warm host) shows the same shape at smaller scale — the per-prompt cost does not
go away just because the machine has been running:

```
2026-12-15 03:24:25 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=14264 wide_bytes=1468071936 released_bytes=0 release_ms=0.194417 map_ms=125.942209 available_before_bytes=4975108096 available_after_release_bytes=4975108096
2026-12-15 03:24:41 [INFO] [prefill] event=wide_prefill_release unmap_ms=37.479471 restored_bytes=0
2026-12-15 03:24:42 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=32593 wide_bytes=1468071936 released_bytes=0 release_ms=0.088657 map_ms=674.187850 available_before_bytes=4976574464 available_after_release_bytes=4976574464
2026-12-15 03:25:16 [INFO] [prefill] event=wide_prefill_release unmap_ms=47.537048 restored_bytes=0
```

After the patch, the same message in every V0.2 run:

```
2026-12-15 02:51:04 [INFO] [prefill] event=wide_prefill_acquire mapped=1 remaining_tokens=0 wide_bytes=1468071936 released_bytes=0 release_ms=0.138000 map_ms=0.055415 available_before_bytes=4846403584 available_after_release_bytes=4846403584
```

`remaining_tokens=0` is the signature of the prewarm call: it runs from
`BindComponentState`, before any prompt exists.

## 5. Root-cause analysis

**What the 1.37 GiB actually is.** `wide_bytes=1468071936` is
`wide_extra_bytes(sh)`:

```c
uint64_t wide_extra_bytes(const SharedActivations& sh) {
  if (!sh.wide_va)
    return 0;
  const uint64_t extra = sh.wide.capacity - sh.narrow.capacity;
  return sh.tail_pages.bytes() +
         2 * DS41_N_ENGRAM_LAYER * extra * kEngramIn * sizeof(float) +
         (uint64_t)sh.wide.capacity * (kDim + kHc) * sizeof(float);
}
```

It is not a `hipMalloc` of anonymous memory. `tail_pages` is an `AliasPool`
whose pages are created with `hipMemCreate` and mapped into a reserved virtual
address range at fixed offsets:

```c
        ok = hipMemMap(at, len, 0, handles_[i], 0) == hipSuccess;
```

On gfx1151 with unified memory, `hipMemCreate` allocates *physical* pages that
must be pinnable and GPU-visible. Doing that when `MemAvailable` is ~4.7 GiB
(the acquire line records `available_before_bytes=4675022848`) forces the kernel
to reclaim and compact to satisfy a 1.2 GiB contiguous-ish request. That is why
the same call takes 91 ms, 5 s, 124 s or 189 s depending on the moment: it is a
memory-pressure operation, not a computation. The three orders of magnitude are
the fragmentation distribution, not noise.

**Why it was slow *every* prompt.** `MapWideScratch` was called after the
expert cache had been sized to fill the machine, and `End()` released the pages
immediately. The release also let the store restore the memory it had given up
(`restored_bytes=`), so the next prompt repeated the whole cycle: shrink the
expert cache, create pages, prefill, unmap, restore the expert cache. Each cycle
paid `release_ms + map_ms + unmap_ms` and perturbed residency.

**Why doing it during load is correct and cheap.** `prepare_wide` is called from
`make_activations`, which runs while the decoder is created — in the log, the
`batch scratch 2048 rows, 4096 for long prompts (1400 MiB while they run)` line
is printed at 02:45:35, before `expert seed` at 02:47:04. At that moment the host
still has ~116 GiB available (the load line says
`streaming routed experts: 5.31 GiB dense weights, 116.22 GiB available unified
memory`) and no expert pages have been pinned. The bind-time `Prewarm` then runs
later, on the first request, when the expert cache *is* seeded — but by then
`wide_prepared` is already true, so `MapWideScratch` only switches the views,
which is why the logged acquire costs tens of microseconds.

**What the 0.055 ms does and does not measure.** It measures the acquire, not the
page creation. V0.2 moves the ~1.2 GiB of `hipMemCreate` and `hipHostMalloc` work
into load, where it is not separately timed, so the honest claim is "no request
pays it" rather than "the same operation became 2,000,000× faster". The V0.1
numbers are the cost of doing it at request time; the V0.2 number is the cost of
a view switch after doing it earlier. Section 11 gives the request-level
measurement (TTFT) that shows the stall is gone.

**Why retention is safe.** The rows are a *view* over buffers whose contents are
rewritten by every pass; keeping them mapped changes lifetime, not contents.
Retention is nevertheless bounded (30 minutes of idleness) and preemptible (a
later acquire that needs the memory releases it), so the mapping cannot pin
memory forever or starve another session.

## 6. Technical solution

Two independent changes.

**Prepare once, at load.** A new `prepare_wide` in `runtime/v41_decode.cpp`
performs the page creation, the pinned host allocations, the zeroing and one
device synchronize, and is called from `make_activations` while the host is
empty:

```c
bool prepare_wide(SharedActivations& sh) {
  if (sh.wide_prepared || !sh.wide_va ||
      sh.wide.capacity <= sh.narrow.capacity)
    return true;
  if (!sh.tail_pages.Map())
    return false;
  const uint64_t extra = sh.wide.capacity - sh.narrow.capacity;
  for (auto& set : sh.engram_wide)
    for (float*& p : set)
      if (!p && hipHostMalloc(&p, extra * kEngramIn * sizeof(float)) !=
                    hipSuccess) {
        (void)hipGetLastError();
        return false;
      }
  if (!sh.wide.embd_pinned &&
      hipHostMalloc(&sh.wide.embd_pinned,
                    sh.wide.capacity * (kDim + kHc) * sizeof(float)) !=
          hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  for (const auto& [p, bytes] : sh.wide_rows)
    if (hipMemset(p, 0, bytes) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
  if (hipDeviceSynchronize() != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  sh.wide_prepared = true;
  return true;
}
```

`ds41_decoder_map_wide` then only switches the views, and retries `prepare_wide`
if the load-time attempt failed:

```c
  if (!sh.wide_prepared && !prepare_wide(sh)) {
    fprintf(stderr, "ds41: wide batch rows not mapped\n");
    release_wide(sh);
    return 1;
  }
  sh.wide_mapped = true;
```

**Keep it mapped across turns.** `WidePrefill` gains `Prewarm`, a retention
constant and a `last_used_` stamp:

```c
constexpr auto kWidePrefillRetention = std::chrono::minutes(30);
```

```c
  void Prewarm(Session& session) {
    Acquire(session, 0);
  }
```

```c
  void End(const Session& session) noexcept {
    const std::lock_guard lock(mutex_);
    if (refused_ == &session)
      refused_ = nullptr;
    if (owner_ == &session)
      last_used_ = std::chrono::steady_clock::now();
  }

  void Idle() noexcept {
    const std::lock_guard lock(mutex_);
    refused_ = nullptr;
    if (owner_ && std::chrono::steady_clock::now() - last_used_ >=
                      kWidePrefillRetention)
      ReleaseLocked();
  }
```

and `BindComponentState` prewarms the session:

```c
    Session& session = deepseek.GetSession(slot);
    /* The host is still empty here (the expert cache has not been seeded),
     * so the wide rows can be created without the first long prompt's
     * allocation stall. A failure leaves this session on the narrow batch. */
    wide_->Prewarm(session);
```

Note a second-order effect that is visible in the logs: because `Acquire` returns
early once `owner_` is set, V0.2 emits **one** `wide_prefill_acquire` line per
process instead of one per long prompt. The reduction from 19 acquire events to
1 is structural, not a logging change.

Alternatives rejected:

- **Allocate the wide rows with plain `hipMalloc` at load.** Rejected: the
  aliased buffer design requires the wide rows to alias the same physical pages
  as the phase regions; `AliasPool` is what makes the 1400 MiB fit at all.
- **Keep V0.1's per-prompt map but make it asynchronous.** Rejected: the stall is
  the allocation under pressure, not the wait for it; moving it to another thread
  only moves the contention.
- **Never unmap (drop `ReleaseLocked` entirely).** Rejected: it would make the
  engine unresponive to another process needing memory and would contradict the
  "release when a later acquire needs room" rule.
- **Raise the batch for all prompts instead of a wide view.** Rejected: the
  2,048-row narrow batch is what fits with the expert cache sized at maximum; a
  permanently wider batch would cost expert residency on every request.

## 7. Implemented changes

| File | Function | Change |
| --- | --- | --- |
| `runtime/v41_decode.cpp` | `SharedActivations` | adds `bool wide_prepared` |
| `runtime/v41_decode.cpp` | `prepare_wide` (new) | creates and clears the tail pages, Engram wide rows and embedding rows |
| `runtime/v41_decode.cpp` | `make_activations` | calls `prepare_wide(*sh)` after the batch scratch line is printed |
| `runtime/v41_decode.cpp` | `ds41_decoder_map_wide` | maps only the views; `prepare_wide` fallback; sets `wide_mapped` |
| `runtime/v41_decode.cpp` | `release_wide` | clears `wide_prepared` together with `wide_mapped` |
| `runner.cpp` | constants | adds `kWidePrefillRetention = 30 minutes` |
| `runner.cpp` | `WidePrefill::Prewarm` (new) | `Acquire(session, 0)` |
| `runner.cpp` | `WidePrefill::Acquire` | early-return when owned (refreshes `last_used_`); stamps `last_used_` on success |
| `runner.cpp` | `WidePrefill::End` | keeps the mapping, stamps `last_used_` |
| `runner.cpp` | `WidePrefill::Idle` | releases only after `kWidePrefillRetention` |
| `runner.cpp` | `DeepSeekTextRunner::BindComponentState` | calls `wide_->Prewarm(session)` before constructing the state |

## 8. Numerical correctness considerations

- The mapping is an address-space operation. No tensor value changes: the same
  physical pages back the same rows, and `hipMemset(p, 0, bytes)` still runs
  before the first use, exactly as in V0.1.
- `sh.wide_prepared` is reset in `release_wide`, so a subsequent acquire either
  reuses a valid prepared mapping or repeats the original sequence. There is no
  state in which `wide_mapped` is true and the rows are not backed.
- Failure is fail-open to the narrow batch, not to a partially mapped wide batch:
  `prepare_wide` returns `false`, `MapWideScratch` leaves `views` narrow, and the
  prompt runs with 2,048-row passes. Slower, never wrong.
- `last_used_` is a `steady_clock` stamp taken under the same mutex as the
  ownership decision, so two concurrent acquires cannot both decide to release.
- The one real hazard is a stale `refused_` pointer: `End` clears it for the same
  session so a transient failure cannot blacklist a session forever. That
  behaviour is preserved from V0.1.
- Nothing here touches arithmetic, so greedy equality with the previous build is
  preserved by construction. It was nevertheless re-checked end to end
  (`artifacts/v0.2/dspark-greedy-correct.json` vs `nodspark-greedy.json`).

## 9. Regression tests performed

- **Prewarm at bind.** The acquire line must appear with `remaining_tokens=0`
  when the first request binds the session, not with a token count. Verified in
  every V0.2 log listed in section 12: in `logs/deepriver-20261215-024927.log`
  the `request=r2 event=received` line is immediately followed by the acquire
  with `remaining_tokens=0`.
- **No per-prompt remap.** Long prompts after the prewarm must not emit a second
  `wide_prefill_acquire`. Verified in `logs/deepriver-20261215-031714.log`: one
  acquire at 03:18:47 (`remaining_tokens=0`) and later requests with
  `prompt_tokens=32596` and no further acquire line.
- **Load path.** `load_completed` still completes with the same expert seed
  (`expert seed … cached 11124 of 11161 experts … in 79.51 s`) and the same
  `batch scratch 2048 rows, 4096 for long prompts (1400 MiB while they run)`.
- **Correctness.** Greedy DSpark output byte-identical to no-speculation
  (see 0002, section 9); prefill token counts unchanged
  (`prefill_tokens=16345` at `reuse=none` on a fresh prompt).
- **Failure path not exercised.** A forced `prepare_wide` failure (no memory at
  load) was not reproduced; the fallback is code-reviewed, not tested.

## 10. Benchmark methodology

The acquire latency is taken from the engine's own `wide_prefill_acquire` event,
which brackets `session.MapWideScratch()` with `std::chrono::steady_clock`
(`ms(mapping, end)` in `WidePrefill::Acquire`). `release_ms` brackets the expert
cache release. Request-level latency (`ttft_ms`) comes from the server's own
request log. The load-time `prepare_wide` cost is **not** separately timed; it is
inside `load_completed elapsed_ms`. Throughput numbers use
`benchmarks/campaign.py` as described in the index. The wide-prefill numbers are
therefore *latency* measurements, reported as single events rather than as
medians of 6: an acquire event is not repeatable within a process after the
patch, by design.

## 11. Before/after measurements

| quantity | V0.1 | V0.2 | source |
| --- | --- | --- | --- |
| acquire on a request, pages not yet created | 124,731.021964 ms | n/a | `deepriver-baseline.log` |
| second acquire | 7,446.854806 ms | n/a | |
| third acquire | 5,319.380693 ms | n/a | |
| steady-state acquire per prompt | 101.237271 / 106.818502 / 101.923275 ms | n/a (no per-prompt acquire) | |
| acquire after the pages exist | n/a | 0.055415 ms | `deepriver-20261215-024927.log` |
| acquire events per session | 19 | 1 (at bind) | log line counts |
| total `map_ms` per session | 344,684.462271 ms | 0.055415 ms | sums of the 19 / 1 events |
| `unmap_ms` per prefill | 23.880304 – 120.518927 ms (18 events, 798.894936 ms total) | 0 | |
| warm re-run, per prompt | 125.942209 and 674.187850 ms | n/a | `logs/deepriver-20261215-032242.log` |
| TTFT, first long prefill of a session | 146,188.0 ms for 9,167 prefilled tokens (`prefill_tps=62.7`) | 17,084.0 ms for 16,342 prefilled tokens (`prefill_tps=957.9`) | `deepriver-baseline.log` r315 / `logs/deepriver-20261215-024523.log` r7 |

The TTFT row is the one that matters: V0.1 spent 124.7 s of a 146.2 s TTFT in
the map; V0.2 does a *larger* prefill (16,342 tokens against 9,167) in 17.1 s,
at 957.9 tok/s, with no map in the window.

V0.2 acquire latencies recorded across 12 process starts: min 0.034455 ms,
median 0.042556 ms, max 0.444117 ms (`logs/deepriver-20261215-0[2-3]*.log`,
excluding the two V0.1-binary events in `logs/deepriver-20261215-032242.log`).

What this does **not** claim: that prefill throughput improved. The 2,048/4,096
row schedule is unchanged. The measured effect is that a long prompt no longer
pays a map stall, which is visible as TTFT, not as tokens/s. The V0.1 prefill
campaign (`benchmarks/data/20261215-032516-v0.1-baseline-prefill.json`, 808.99 /
865.71 / 923.44 tok/s for 8K/16K/32K) was recorded in a session that paid
`map_ms=125.942209` and `674.187850` on two of its requests; those TTFTs include
the stall, so the V0.1 prefill numbers are pessimistic by up to that amount.

## 12. Raw supporting evidence

- `artifacts/v0.1/deepriver-baseline.log` — all 19 acquire and 18 release lines
  quoted above; line 3298 is the 124,731.021964 ms event.
- `logs/deepriver-20261215-032242.log` — the warm V0.1 re-run (125.942209 /
  674.187850 ms) with `artifacts/v0.1/gufo`.
- `logs/deepriver-20261215-024927.log` line 27 — `map_ms=0.055415`,
  `remaining_tokens=0`.
- `logs/deepriver-20261215-021722.log` line 29 — `map_ms=0.055474`.
- `logs/deepriver-20261215-024104.log` line 29 — `map_ms=0.038322`.
- `logs/deepriver-20261215-031714.log` line 28 — `map_ms=0.042521`, and a later
  `prompt_tokens=32596` request with no second acquire.
- `artifacts/v0.1/deepriver-baseline.log` line 4078 — request `r315`,
  `ttft_ms=146188.0`, `prefill_tokens=9167`, `prefill_tps=62.7`.
- `logs/deepriver-20261215-024523.log` line 100 — request `r7`,
  `ttft_ms=17084.0`, `prefill_tokens=16342`, `prefill_tps=957.9`.
- `benchmarks/data/20261215-032516-v0.1-baseline-prefill.json` — V0.1 prefill
  throughput in a session that paid the map.

## 13. Known limitations

- The prewarm reserves the wide rows for the lifetime of the process (subject to
  the 30-minute idle release). On a machine where another workload needs that
  1.37 GiB before any long prompt, the memory is unavailable until the first
  `Idle` after the retention window.
- `Prewarm` is called from `BindComponentState`, i.e. once per session bind. With
  `--sessions 1` that is once; the multi-session behaviour of the
  one-owner-at-a-time rule is not measured.
- The 30-minute retention is a constant, not a measured optimum; no experiment
  varied it.
- The failure path (prepare at load fails → retry on first long prompt) is
  code-reviewed only.
- If the load-time `prepare_wide` succeeds but a later `ReleaseLocked` runs, the
  next acquire re-pays the map at whatever pressure exists then. No measurement
  of a post-release re-map in V0.2 exists, because no run reached the idle path.
- The unmap saving (23–120 ms) is small next to the map saving; it is reported
  because it was measured, not because it dominates.

## 14. Remaining opportunities

- Make the retention adaptive: release on a host-pressure signal
  (`/proc/meminfo` `MemAvailable` below a threshold) instead of a fixed timer.
- Prewarm a second wide set so two sessions can hold one each, if `--sessions`
  is ever raised above 1.
- Reuse `prepare_wide`'s page handles across process restarts via the ROCm
  model cache that already exists for tensor spans (`ROCm startup model cache
  prepared 5.17 GiB of tensor spans in 2.117s`); whether `hipMemCreate` handles
  are cacheable across processes is not measured.
- Measure whether the retained wide rows change expert-cache growth over a long
  agent session; the current logs do not isolate it.

## 15. Related commit and patch

- Commit `9c22fdb52640eaff9db7912cab23414d6960f1af`
  (`Persist and prewarm the wide prefill workspace`).
- Patch `patches/0003-wide-prefill-persistent-mapping.patch`.
- Upstream base: Gufo `adb90a3618869d27ec94d10908324d899527f7b2`.
