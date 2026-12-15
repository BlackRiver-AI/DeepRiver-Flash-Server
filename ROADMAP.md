# Roadmap

This document lists engineering priorities, not commitments. Nothing here is
promised, scheduled or guaranteed. An item moves only when its acceptance
evidence exists in this repository. Priorities can change when measurements
contradict the expected benefit.

The reference machine, measurement protocol and known limitations are in
`PROJECT_STATUS.md`, `docs/BENCHMARKS.md` and `docs/VALIDATION.md`.

## Status summary

| Priority | Item | Status |
| --- | --- | --- |
| P0 | DSpark BF16 grouped projection | Done, measured |
| P1 | Persistent wide prefill workspace | Done, measured |
| P2 | Expert read synchronisation and double buffering | Re-scoped by measurement: host wait overlaps GPU work; the lever is prefetch coverage and the 89 GiB cache margin |
| P3 | Engram AIO / `O_DIRECT` | Deprioritised: 7.3-7.5 us/row, 0.00 ms exposed wait |
| P4 | 256-token prompt checkpoints | Proposed, not started |
| P5 | Startup mapping and expert-seed overlap | Open: 92-102 s load, first requests at 55-75% of steady state |
| P6 | Adaptive draft gating | Already implemented upstream (acceptance EMA, cost model, probing, learned confidence); the cost is in multi-row verification |
| L | Native DeepSeek GGUF LoRA | Probe + validation landed on `feature/deepseek-native-lora`; execution not implemented |
| P7 | Multi-row expert verification efficiency | Harness landed; IQ1_M gate/up moved to task-major (kernel-level 1.06-1.78x, end-to-end neutral). Remaining limit is IQ1_M decode throughput: 165 GB/s against 203 for IQ2_XXS |

The measurements behind this table are in
[`reports/v03-investigation.md`](reports/v03-investigation.md).

---

## P0. DSpark BF16 grouped attention output projection

**Status:** done. Patch `patches/0002-dspark-bf16-grouped-projection.patch`.

**Problem.** The DSpark drafter uses a BF16 grouped attention output
projection. The upstream single-token BF16 matmul does not cover the grouped
layout, so the drafter could not run on this checkpoint without a separate
launch per token group.

**Approach.** One kernel reads each BF16 weight row once for the drafted token
batch and keeps one accumulator per token. The per-token summation order and
lane reduction are identical to the single-token kernel, so a token's result
does not depend on which other tokens share the launch.

**Expected benefit, as measured.** Warm decode, median of six, 128 generated
tokens, greedy: code 34.06 tok/s with DSpark versus 19.75 without; prose 21.62
versus 19.69; reasoning 31.65 versus 19.42. Greedy output with DSpark is
byte-identical to the same binary with speculation disabled. Draft acceptance
is 89-96% on code, 79-87% on reasoning and 44-61% on prose.

**Risk.** Sampled decoding under speculation is not proven distributionally
equivalent; the RNG streams differ. This is recorded as a known limitation.

**Evidence that justified acceptance.** `artifacts/v0.2/dspark-greedy-correct.json`
against `artifacts/v0.2/nodspark-greedy.json`, and the campaign records in
`benchmarks/data/`.

---

## P1. Persistent wide prefill workspace

**Status:** done. Patch
`patches/0003-wide-prefill-persistent-mapping.patch`.

**Problem.** The wide prefill rows are a large GPU mapping. On unified memory
the first mapping after the expert cache has filled can take minutes; 0.1.0
also unmapped the rows after every long prefill and paid the cost again on the
next one.

**Approach.** Map the workspace during `make_activations`, before the expert
cache is seeded, and retain the mapping across consecutive turns of the same
conversation and slot. Release it on idle expiry or when a later acquire needs
the memory.

**Expected benefit, as measured.** First-acquire map time 124,731.021964 ms in
0.1.0 versus 0.055 ms in 0.2.0. The 0.1.0 engine unmapped after every prefill
(23-120 ms per unmap). No end-to-end prefill improvement is claimed for this
patch in isolation.

**Risk.** Retaining the mapping reduces what is available to the expert cache
between long prompts. The retention is bounded by idle expiry and memory
pressure.

**Evidence that justified acceptance.** Fresh prefill campaign records at
8,171, 16,314 and 32,596 prompt tokens, plus the `map_ms` and `unmap_ms`
figures in the server log.

---

## P7. Multi-row expert verification efficiency

**Status:** harness landed, one schedule change accepted, real limit
identified. Report: [`reports/v03-p7-verification.md`](reports/v03-p7-verification.md).

**What was measured.** A bit-exact harness
(`deepseek41flash_expert_verify_bench_test`) times the grouped expert GEMV
against the single-slot reference for IQ1_M and IQ2_XXS, widths 1-8, three
routing patterns.

**What was accepted.** IQ1_M gate/up now uses the task-major schedule at the
widths verification uses: 1.78x faster when rows share experts, 1.40x at
partial overlap, 1.06x at the routing the model actually produces. Bit-exact,
never slower. End to end it is inside noise, and is not claimed as a speedup.

**What was refuted.** Five drafted rows route to about 30 distinct experts, so
"one weight tile serves several rows" has almost nothing to exploit on this
workload.

**What remains.** IQ1_M dequantisation throughput: 165 GB/s gate/up and
117 GB/s down, against 203 GB/s for IQ2_XXS on identical code paths. Reaching
IQ2_XXS's rate would cut verification from 104 to ~86 ms and take code decode
from ~39 to ~45 tok/s.

---

## P2. Expert read synchronisation and double buffering

**Status:** re-scoped. See [`reports/v03-investigation.md`](reports/v03-investigation.md).

**Correction.** The premise of this item was that the 1.0-19.6 ms "host wait
per token" is time the GPU is not fed. It is not: sampling `rocm-smi` during a
decode burst shows 97.5% median GPU utilisation while the engine reports
17.5 ms/token of host wait. The host blocks on the route copy, which is queued
behind GPU work, so the wait is a latency and not an idle GPU.

**What the measurements do support.** Expert I/O is hidden at the production
cache size but with almost no margin: at 89.1 GiB the workload runs at 99.5%
route hits, 4.2 MiB/token and 31-39 tok/s; at 40 GiB the same workload drops to
87-91% hits, 270 MiB/token and 11.5 tok/s. The useful work here is prefetch
coverage (63-72% today) and graceful behaviour when the working set stops
fitting, not the route copy.

**Problem.** Warm decode still reads 1.45-6.35 MiB of SSD per token and 25-46%
of reads are not prefetched. Raising coverage widens the cache margin.

**Proposed approach.** Separate read completion from layer compute. Use two or
more cache slots per expert read so the next layer's transfers can be in
flight while the current layer's math runs. Keep the existing class-LRU
eviction and router-predicted prefetch; bound the number of in-flight reads so
the NVMe queue and the GTT ceiling stay controlled. A slot returned to the
cache must not be reused before its read completes and the compute that
consumes it has finished.

**Expected benefit.** Lower host wait per token at the same route-hit rate.
No target number is promised; the acceptance test is a measured reduction in
host wait and a measured decode improvement at unchanged output.

**Risk.** Extra in-flight slots take memory from the expert cache, which can
reduce the hit rate and cancel the gain. Incorrect buffer lifetime would
produce wrong experts or corrupted output. Deeper I/O queues can increase
latency variance.

**Evidence needed to accept.** Warm-decode medians at 128 generated tokens and
at a longer generation run for code, prose and reasoning; host wait per token,
read MiB per token, route-hit percentage and prefetch percentage from the
server log; byte-identical greedy output against the current build; no increase
in swap or OOM during a 32K prefill.

---

## P3. Engram AIO / `O_DIRECT`

**Status:** proposed. Not started.

**Problem.** The 103 GiB Engram table is read row by row from a mapped file.
For a 17.7K-token prompt with `DS41_ENGRAM_STATS=1`, 783,264 rows (107.6 MiB)
were read at 7.32-7.50 us/row of read CPU and 0.63 us/row of dequantization,
with 0.00 ms host wait. The CPU cost per row remains even when the host is not
waiting, and the page cache competes with the expert cache for the same
unified memory.

**Proposed approach.** Submit batched asynchronous reads into aligned pinned
buffers, optionally with `O_DIRECT`, and complete them on the existing worker
ring. Keep the positioned-read path as a fallback for filesystems or layouts
where direct I/O is unsuitable. Validate alignment, row size and partial-read
handling at load time.

**Expected benefit.** Lower CPU time per Engram row and less page-cache
pressure during long prompts. No throughput target is promised.

**Risk.** `O_DIRECT` alignment and filesystem behaviour vary; a short or
misaligned read must fail loudly rather than return wrong rows. Direct I/O can
be slower for small random reads on some devices. The fallback must remain
correct and testable.

**Evidence needed to accept.** Per-row read and dequant timings at the same
17.7K prompt, prefill tok/s, host wait, peak page cache and MemAvailable;
correct output on prompts that exercise both Engram layers; a forced-fallback
run proving the old path still works.

---

## P4. 256-token prompt checkpoints

**Status:** proposed. Not started.

**Problem.** Long agent sessions reuse a prefix, but divergence forces
recomputation from an earlier point. In the measured four-turn growing chat,
the per-turn cached/total prompt tokens were 32/35, 105/124, 211/230 and
313/332, and the run ended at 16.33 tok/s end to end (324 generated tokens in
19.84 s). A warm 4,132-token prompt restored from the RAM cache in 0.6 ms with
0 prefilled tokens, so restoration itself is cheap when the prefix matches.

**Proposed approach.** Capture prompt/component state every 256 prompt tokens,
bound the number of retained checkpoints, and restore the newest checkpoint at
or before the requested prefix. Invalidate checkpoints on model, context or
template changes. Treat a checkpoint as valid only if its token prefix is an
exact match.

**Expected benefit.** Less recomputation after a divergent turn in long
sessions. No target number is promised; the acceptance test is a measured
end-to-end improvement in the growing-chat workload with identical output.

**Risk.** Checkpoints consume memory and disk. A stale or mis-keyed checkpoint
would silently change output. Snapshot and restore must preserve KV, indexer
and Engram state exactly, not just token counts.

**Evidence needed to accept.** The four-turn growing-chat workload before and
after, per-turn cached/total tokens, end-to-end tok/s, byte-identical greedy
output, and a negative test proving that a changed prompt prefix is not
restored.

---

## P5. Startup mapping and expert-seed overlap

**Status:** proposed. Not started.

**Problem.** Startup is serialized. Load completed in 91,687 ms and 101,981 ms
in two measured runs. The expert seed cached 11,124 of 11,161 experts (99.7%)
from 88.96 GiB in 79.51 s, of which 61.64 s was mapping and 17.87 s reading.
The seed is the largest visible startup component in the recorded logs.

**Proposed approach.** Overlap the expert-seed map phase with independent
startup work such as wide-workspace mapping and dense-weight upload, under an
explicit memory ceiling. Do not start reads before the destination pages are
ready, and keep the same headroom guarantees used by the `maximum` profile.

**Expected benefit.** Shorter time to `/ready` at the same final memory state.
No target number is promised.

**Risk.** Overlapping allocations can spike GTT and host memory and turn a
slow start into an OOM. Reordering can change which cache slots are seeded
first and therefore the first-request hit rate.

**Evidence needed to accept.** `load_completed` elapsed, the map/read split,
peak GTT and minimum MemAvailable during load, first-request hit rate after
load, and a no-overlap control run on the same binary.

---

## P6. Adaptive draft gating

**Status:** proposed. Not started. This is the most concrete design in this
document; the threshold is deliberately not fixed here.

**Problem.** Draft acceptance is workload-dependent: 89-96% on code, 79-87% on
reasoning and 44-61% on prose. On prose the measured warm decode is 21.62
tok/s with DSpark versus 19.69 without, so drafting still helps but by much
less than on code. Verification and drafter work on low-acceptance text can
cost more than it returns, and this build exposes no documented per-request
gating based on measured acceptance.

**Proposed approach.** Track, per request, an exponential moving average
(EMA) of accepted tokens divided by proposed tokens. After a minimum number of
draft rounds, if the EMA falls below a configurable threshold, stop drafting
for the remainder of that request and continue with plain autoregressive
decode. Plain decode is exact for greedy decoding: it does not accept or
reject draft tokens, so it cannot change the token sequence that greedy
decoding would produce. The EMA
window, minimum sample count and threshold are configuration values to be
chosen by measurement; no value is asserted here.

A recovery condition may be considered later (for example, re-enable drafting
after a long accepted run), but it is not part of the initial design. Keeping
the first version one-way is simpler to validate and to explain.

**Expected benefit.** Avoid spending drafter and verification work on requests
where acceptance is low, while preserving the code and reasoning gains. No
speedup is promised; the acceptance test must show that prose does not regress
and that code and reasoning do not lose their measured advantage.

**Risk.** A threshold set too high disables drafting on workloads where it
still helps; too low fails to gate. Early rounds are noisy, so gating too soon
can misclassify a request. Because sampled decoding already differs with and
without speculation, gating changes when the RNG stream is consumed; this must
be documented, not hidden. Greedy output must remain byte-identical.

**Evidence needed to accept.** Per-workload warm decode with gating on and off,
EMA and acceptance traces, byte-identical greedy output, a documented statement
about sampled decoding, and a sensitivity table for at least three threshold
values showing that the chosen one is not a knife edge.

---

## Explicit non-goals for now

- Expert pruning, merging, skipping or requantization. All 384 experts stay.
- Lowering the Engram table precision to fit more of it in memory.
- Multi-session batching. The server is single-session by configuration.
- Claims of retrieval quality at 1,048,576 tokens before it is measured.
