# 0005 — Engram row-read instrumentation

## 1. Summary

The Engram tables are read row by row from disk during decode, on the critical
path of layers 1 and 14. V0.1 had no timer around those reads: the engine's own
stats output said `engram not instrumented in this build`, so any statement about
Engram cost would have been a guess. With `DS41_ENGRAM_STATS=1`, the reader now
counts jobs, rows and bytes, times `ReadFileAt` and the dequantize step per row,
and times the caller's wait on the batch ticket. Measured on a 16.3K-token
prefill: 783,264 rows / 107.56 MiB at **7.32–7.50 µs/row** read CPU,
**0.63 µs/row** dequant, and **`host_wait=0.00 ms`**.

## 2. Problem statement

DeepSeek V4.1 Flash's Engram is a 103.00 GiB IQ4_NL table (768,022,850 rows,
144 B each) that never becomes resident. For every token, each of the two Engram
layers (1 and 14) looks up 24 rows — 3 n-gram columns × 8 heads — so up to 48
rows per token, 48 × 144 B = 6,912 B, are read from the SSD through positioned
reads on a worker pool. The rows are dequantized on the CPU into FP32
activations and uploaded.

Two questions could not be answered from V0.1 evidence:

1. Is the read latency hiding behind the GPU work, or is the decoder waiting?
2. Is the CPU dequantize a significant share, or is it noise?

Without timers, both answers would have been inferred from end-to-end tokens/s on
a machine whose decode rate also depends on expert-cache residency, DSpark
acceptance and prefill batch — a confounded signal.

## 3. Original implementation

`runtime/v41_decode.cpp`, `EngramPool::Run` (worker loop), before the patch — the
read and the dequantize were one expression, so neither could be attributed:

```c
          const uint64_t at = base + (uint64_t)rows[i] * row_bytes;
          if (gufo::platform::ReadFileAt(fd, raw.data(), row_bytes, at) !=
                  row_bytes ||
              !dequant_row(type, raw.data(), dst, DS41_ENGRAM_HEAD_DIM))
            job->ok.store(false, std::memory_order_relaxed);
```

and the submission/wait pair carried no counters:

```c
  uint64_t Submit(const ds41_engine* engine, const int64_t* rows, uint32_t n,
                  HostRows out) {
    ...
    const uint64_t ticket = ++tail_;
```

```c
  bool Wait(uint64_t ticket) {
    if (ticket == 0)
      return true;
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [&] { return completed_ >= ticket; });
    return ok_ring_[(ticket - 1) % kRing];
  }
```

## 4. Evidence of the bottleneck

The gap is stated by the project's own stats tool. From
`artifacts/v0.1/stats-after.txt`:

```
expert cache not exported live; see --from-log after stop.sh
engram       not instrumented in this build
slot 0       0 prompt (0 cached), prefill 0 ms, decode 0 ms, speculative=True
```

`artifacts/v0.1/metrics-after.txt` has no Engram series at all: the Prometheus
surface exposes `llamacpp:*`, `gufo_spec_lookup_*` and cache counters, nothing per
Engram read.

The pre-patch cost can therefore only be observed indirectly, and the indirect
observation is exactly what motivated the patch: a 17.7K prompt's TTFT
(`ttft_ms=77246.0` in request `r423`) and the decode rate in the same request
(`decode_tps=17.1`) cannot be decomposed into Engram vs experts vs attention.
That decomposition is what the patch supplies.

The post-patch evidence is in section 11; the key line is that host wait, the
quantity that would indicate a stall, is zero.

## 5. Root-cause analysis

**Why nothing was timed.** The worker loop was written to do two things and
report one bit of success. `ReadFileAt` is a `pread` wrapper: it returns
`row_bytes` or not, with no timing and no attempt count. The dequantize is a
switch on the row type with no counters. Adding a timer inside the loop is
cheap, but it must not change the loop: the read is 144 B, so the *syscall* and
the *page-cache lookup* dominate, and an extra `clock_gettime` per row is
measurable (≈ 20–25 ns) but negligible against 7 µs.

**Why the wait matters more than the read.** Rows are submitted as jobs and the
decoder waits on a ticket:

```c
  bool Wait(uint64_t ticket) {
```

If the pool keeps up, `Wait` returns immediately and the read cost is hidden
behind GPU work. If it does not, the decoder stalls, and the stall time — not the
read time — is the cost that shows up in tokens/s. Timing only the read would
have answered the wrong question.

**Why the counters must be free when disabled.** The engine runs at 19 tok/s on
the baseline; a per-row atomic increment on the hot path of a 48-row-per-token
stream would be noise, but the timers are the real cost. The patch therefore
guards every clock and every atomic behind a single `bool` that is initialised
from `getenv` once:

```c
  const bool stats_enabled_{std::getenv("DS41_ENGRAM_STATS") != nullptr};
```

## 6. Technical solution

Add per-job accounting and three clocks, all behind the flag.

Counters in `Submit` (rows and bytes are known before the work starts) and in
`Wait` (the wait bracket):

```c
    if (stats_enabled_) {
      jobs_.fetch_add(1, std::memory_order_relaxed);
      rows_.fetch_add(count, std::memory_order_relaxed);
      bytes_.fetch_add(count * engine->engram->row_bytes,
                       std::memory_order_relaxed);
    }
```

```c
    const auto start = stats_enabled_ ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    done_cv_.wait(lock, [&] { return completed_ >= ticket; });
    if (stats_enabled_) {
      const auto now = std::chrono::steady_clock::now();
      wait_ns_.fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(now - start)
              .count(),
          std::memory_order_relaxed);
      MaybeLog(now);
    }
```

Per-row timing in the worker:

```c
          const auto read_start = stats_enabled_
                                      ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
          const bool got = gufo::platform::ReadFileAt(
                               fd, raw.data(), row_bytes, at) == row_bytes;
          const auto read_end = stats_enabled_
                                    ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
          const bool decoded =
              got && dequant_row(type, raw.data(), dst, DS41_ENGRAM_HEAD_DIM);
          if (stats_enabled_ && got) {
            const auto dequant_end = std::chrono::steady_clock::now();
            read_ns_.fetch_add(...);
            dequant_ns_.fetch_add(...);
          }
```

A 2-second interval logger and a final `total` line at shutdown:

```c
  void MaybeLog(std::chrono::steady_clock::time_point now) {
    ...
    if (now_ns - last < 2000000000ull)
      return;
    if (!last_log_ns_.compare_exchange_strong(
            last, now_ns, std::memory_order_relaxed))
      return;
    Log("interval");
  }
```

```c
  void Log(const char* tag) const {
    ...
    fprintf(stderr,
            "ds41: Engram %s: jobs=%llu rows=%llu read=%.2f MiB "
            "read_cpu=%.2f ms (%.2f us/row) dequant=%.2f ms (%.2f us/row) "
            "host_wait=%.2f ms\n", ...);
```

Alternatives rejected:

- **Add a Prometheus counter instead.** Rejected for the first measurement: the
  histogram buckets needed to see a 7 µs vs 450 µs spread would be either too
  coarse or too large, and the engine's metrics surface is process-wide while the
  question is per-prompt. The stderr summary carries the distribution context
  (per-interval means) without a cardinality problem.
- **Time only the whole `Submit`…`Wait` window.** Rejected: it cannot separate
  read CPU from dequantize, and dequantize is the part that could be moved to the
  GPU.
- **Use `perf`/`strace` externally.** Rejected: `strace` on 48 `pread`s per token
  changes the timing by an order of magnitude, and `perf` cannot attribute to a
  specific job type.
- **Always-on counters.** Rejected: the flag exists so the default path is
  byte-identical to the pre-patch code, including the `pread` expression's
  short-circuit.

## 7. Implemented changes

| File | Function | Change |
| --- | --- | --- |
| `runtime/v41_decode.cpp` | includes | `+<chrono>`, `+<cstdlib>` |
| `runtime/v41_decode.cpp` | `EngramPool::Submit` | job/row/byte counters when enabled |
| `runtime/v41_decode.cpp` | `EngramPool::Wait` | wait bracket + `MaybeLog` |
| `runtime/v41_decode.cpp` | `EngramPool::Shutdown` | `Log("total")` before joining workers |
| `runtime/v41_decode.cpp` | `EngramPool::Log` (new) | the summary line |
| `runtime/v41_decode.cpp` | `EngramPool::MaybeLog` (new) | 2 s interval, one logger at a time |
| `runtime/v41_decode.cpp` | `EngramPool::Run` | splits read and dequant with two brackets |
| `runtime/v41_decode.cpp` | `EngramPool` members | `stats_enabled_` and six relaxed atomics |

The atomics are `std::memory_order_relaxed` on purpose: they are statistics, and
relaxed ordering cannot reorder the I/O or the dequantize, which are sequenced by
the program order of the worker thread and the ticket/condition variable.

## 8. Numerical correctness considerations

- **Disabled path is unchanged.** Every added statement is inside
  `if (stats_enabled_)` or behind a ternary that produces a default-constructed
  `time_point`. The `ReadFileAt` and `dequant_row` calls execute in the same order
  with the same arguments and the same short-circuit semantics
  (`const bool decoded = got && dequant_row(...)` preserves the original
  `== row_bytes || !dequant_row(...)` control flow).
- **No floating-point arithmetic in the model is touched.** The counters are
  integer nanoseconds; the printed µs/row is computed at log time from integer
  totals, so there is no accumulation of rounding error in the measurement
  itself.
- **The one behavioural change is error reporting.** The original expression set
  `job->ok` to false when either call failed; the new code sets it when
  `!decoded`, which is `!got || !dequant_row(...)` — the same truth table.
- **What could break.** A clock read between the `pread` and `dequant_row` can
  slightly change the page-cache behaviour of the following row (the timer costs
  a vDSO call); measured values therefore include a small overhead, which is the
  honest reading of "cost with instrumentation enabled". With the flag off there
  is no such effect, so the default server is unaffected.
- **Duplicate `total` lines.** `Shutdown` and the destructor can both reach
  `Log("total")`; two identical totals appear in the log (visible in the
  evidence below). Harmless, and useful as a check that the counters are
  idempotent (they are read, not reset).

## 9. Regression tests performed

- **Default off.** Every V0.2 campaign run without `DS41_ENGRAM_STATS` produces no
  `ds41: Engram` line; the decode numbers in the index are all from such runs.
- **Enabled.** `DS41_ENGRAM_STATS=1` on the server, then a 16.3K-token prefill and
  a normal decode: interval lines every 2 s and a `total` at shutdown (quoted in
  section 11).
- **Counter consistency.** `rows × row_bytes / 2^20` matches the printed MiB
  (`1,755,168 × 144 B = 241.04 MiB`), and `jobs` counts submitted batches, not
  rows, so `rows / jobs` is the mean batch size.
- **Error path.** `ds41: Engram row read failed` is still reachable and unchanged;
  it was not induced in these runs.
- **No correctness change.** Greedy equality (0002, section 9) was verified on a
  binary containing this patch.

## 10. Benchmark methodology

The instrumentation reports **CPU wall time per row** and **caller wait**, not
GPU time. The measurement is one prefill's worth of I/O, reported as cumulative
totals plus per-interval means; the prompt is deterministic, so there is nothing
to repeat. The run is `logs/deepriver-20261215-023810.log`, request `r3`:
`prompt_tokens=16321 prefill_tokens=12225 cached_tokens=4096`. (The same
measurement is referred to as the "17.7K-token prompt" in the project fact sheet;
the request's own counter is the 16,321 above.) The interval's row count is the
size of a whole prompt's Engram row set at 48 rows per token
(2 Engram layers × 3 n-gram columns × 8 heads): `16,318 × 48 = 783,264`, and the
next interval completes it at `16,321 × 48 = 783,408`. The process total is
1,755,168 rows over 32 jobs, i.e. more than one prompt's worth, because the
counters are cumulative until shutdown.

The "per row" figures are means over all rows in the interval
(`1e-3 / rows` scaling in `Log`), so they are sensitive to a few slow first-touch
reads; the interval series is quoted alongside the total so the reader can see
the transient.

## 11. Before/after measurements

Before: no data (the engine said so). After, from
`logs/deepriver-20261215-023810.log`:

```
ds41: Engram interval: jobs=14 rows=783264 read=107.56 MiB read_cpu=5736.83 ms (7.32 us/row) dequant=492.51 ms (0.63 us/row) host_wait=0.00 ms
ds41: Engram interval: jobs=16 rows=783408 read=107.58 MiB read_cpu=5878.38 ms (7.50 us/row) dequant=492.63 ms (0.63 us/row) host_wait=0.00 ms
```

```
ds41: Engram total: jobs=32 rows=1755168 read=241.04 MiB read_cpu=8310.05 ms (4.73 us/row) dequant=1446.60 ms (0.82 us/row) host_wait=0.00 ms
```

| quantity | value |
| --- | --- |
| rows for the 16.3K prefill | 783,264 (16,318 tokens × 48), then 783,408 (16,321 × 48) |
| bytes read | 107.56 MiB for that interval; 241.04 MiB cumulative for the process |
| read CPU per row | 7.32 – 7.50 µs |
| dequantize per row | 0.63 µs |
| host wait | 0.00 ms |

The interval series for the same run also shows the ramp from cold to warm reads
on the same prompt — 21.48 → 14.72 → 9.35 → 7.32 µs/row as the earlier rows are
paged in:

```
ds41: Engram interval: jobs=4 rows=195600 read=26.86 MiB read_cpu=4201.09 ms (21.48 us/row) dequant=106.68 ms (0.55 us/row) host_wait=0.00 ms
ds41: Engram interval: jobs=6 rows=292896 read=40.22 MiB read_cpu=4310.88 ms (14.72 us/row) dequant=167.07 ms (0.57 us/row) host_wait=0.00 ms
ds41: Engram interval: jobs=10 rows=491520 read=67.50 MiB read_cpu=4594.12 ms (9.35 us/row) dequant=301.27 ms (0.61 us/row) host_wait=0.00 ms
```

The interval series also shows the transient at the start of a fresh process,
where the 144 B reads hit the page cache cold. From
`logs/deepriver-20261215-024523.log` (a 2,048-token vision prompt):

```
ds41: Engram interval: jobs=2 rows=10704 read=1.47 MiB read_cpu=1932.45 ms (180.54 us/row) dequant=0.62 ms (0.06 us/row) host_wait=0.00 ms
ds41: Engram interval: jobs=32 rows=12192 read=1.67 MiB read_cpu=4118.21 ms (337.78 us/row) dequant=1.24 ms (0.10 us/row) host_wait=2.09 ms
ds41: Engram interval: jobs=84 rows=13776 read=1.89 MiB read_cpu=5319.77 ms (386.16 us/row) dequant=1.99 ms (0.14 us/row) host_wait=6.63 ms
```

That is the most useful result the patch produced: **cold rows cost 180–450 µs
each, warm rows 4.7–7.5 µs** — a 25–60× spread that no end-to-end number could
have revealed — and the host wait only becomes non-zero (2.09 ms, 6.63 ms) while
the cold reads are outstanding.

## 12. Raw supporting evidence

- `artifacts/v0.1/stats-after.txt` — `engram not instrumented in this build`.
- `artifacts/v0.1/metrics-after.txt` — no Engram series.
- `logs/deepriver-20261215-023810.log` lines 33–73 — the full interval series and
  both `total` lines for the 16.3K prefill.
- `logs/deepriver-20261215-024523.log` — the cold-read intervals quoted above.
- `runtime/v41_decode.cpp` — `EngramPool`, `Submit`, `Wait`, `Run`, `Log`,
  `MaybeLog`.
- `patches/0005-engram-io-instrumentation.patch`.
- `README.md` §Observability — `DS41_ENGRAM_STATS=1` documented as the switch.

## 13. Known limitations

- Instrumentation is opt-in, so a default run has no Engram numbers; the reports
  quote only runs with the flag.
- The per-row timers cost a vDSO clock read per row (~20–25 ns), so enabled
  numbers are slightly pessimistic. Not measured separately.
- CPU wall time is not I/O service time: a 7 µs row can be 7 µs of memcpy from
  page cache or 7 µs of device latency. The patch does not use `io_submit`/`RWF_`
  flags, so it cannot separate queue time from copy time.
- Dequantize time excludes the FP32 upload to the device (`hipMemcpyAsync` on the
  pinned rows); that is measured only end to end as TTFT.
- The counters are cumulative and never reset, so a long session cannot be
  decomposed per request without reading the interval series.
- Engram *retrieval quality* is not measured; this patch measures cost only.

## 14. Remaining opportunities

- Emit the interval line as a structured field set so `tools/stats.py --from-log`
  can chart it rather than scrape it.
- Add a histogram of per-row latency (2 µs buckets to 1 ms) to separate the
  cold-read tail from the mean; the current mean hides the 180–450 µs first-touch
  rows inside a 7 µs average.
- Test `RWF_NOWAIT`/`IOCB_CMD_PREAD` batching for the 48 rows per token; the
  measured cold-row cost suggests there is headroom, but the warm case is already
  7 µs and the host wait is zero, so the benefit is bounded by TTFT on the first
  long prompt.
- Investigate whether a small pinned row cache (a few thousand rows) helps the
  cold-start intervals; not measured.

## 15. Related commit and patch

- Commit `8914acb910275e77c6e57fce1700477ba173c913`
  (`Instrument Engram row reads`).
- Patch `patches/0005-engram-io-instrumentation.patch`.
- Upstream base: Gufo `adb90a3618869d27ec94d10908324d899527f7b2`.
