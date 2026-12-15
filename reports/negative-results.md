# Negative results — experiments rejected, and why

This document records the experiments that did not become part of the build, the
two that produced plausible-looking numbers before being rejected, and the
imported techniques that do not transfer to this checkpoint. Each entry states
the hypothesis, what was actually tried or measured, the verdict, and what would
be needed to revisit it.

The engine is upstream Gufo 0.42.0 (`adb90a3`, MIT). "Rejected" below means
"rejected for the BlackRiver patch series", not "wrong for every project".

---

## N1 — Widen the BF16 drafter weights to FP32

**Hypothesis.** If the drafter's BF16 tensors were widened to FP32 at load, the
existing FP32 readers could compute the grouped projection without a new kernel,
and the FP32 GEMV could serve the Markov stage directly. The engine already does
this for F16 sources (`widen`), so it looks like the consistent choice.

**What was tried.** Nothing was benchmarked: the arithmetic rules it out before a
build. The relevant quantities:

| tensor | bytes as stored | bytes as FP32 |
| --- | --- | --- |
| `o_a` (8 groups × 1,024 rows × 4,096 K = 33,554,432 weights) | 67,108,864 BF16 | 134,217,728 |
| `markov_w2` (129,280 × 256 = 33,095,680 weights) | 66,191,360 BF16 | 132,382,720 |
| the two together | 133,300,224 | 266,600,448 |

**Why it was rejected.**

1. **Bandwidth.** `o_a` is read once per verification step. In BF16 the batch
   kernel reads 64 MiB per step; in FP32 it would read 128 MiB per step, doubling
   the bytes for the one projection that the batched kernel exists to read once.
2. **The Markov working set leaves MALL.** `markov_w2` at 18.6 MB (Q4) fits inside
   gfx1151's 32 MiB MALL; at 132.4 MB (FP32) it does not, which removes the reason
   the Q4 screen is cheap. The "keep it exact" variant is worse still: 66.2 MB
   BF16 already does not fit.
3. **It solves the wrong problem.** The grouped projection's problem was that the
   *dispatcher had no BF16 case*, not that BF16 arithmetic was slow. A kernel that
   reads each BF16 weight row once for eight tokens is strictly better than an
   FP32 kernel that reads twice as many bytes for the same result.
4. **Memory in the extreme case.** The two tensors above cost ~133 MiB extra as
   FP32, which comes out of the expert cache (sized to the last byte), not out of
   spare device memory. Taking the idea to its logical end — every drafter tensor
   in FP32 — would roughly double the 8.05 GiB drafter against
   `gpu_device_used_mib=107494` of `114688` (7,194 MiB unused), which cannot fit
   at all.

**Verdict.** Rejected. The implemented alternatives are 0002 (batched BF16 reader
with per-token accumulation order preserved) and 0004 (Q4 quantization of
`markov_w2` into MALL).

**To revisit.** Only if a future device has enough memory that the drafter can be
resident in FP32 *and* the expert cache keeps its size, and a measurement shows
the FP32 arithmetic order is worth the bytes. No such measurement exists here.

---

## N2 — The first single-stride BF16 batch kernel

**Hypothesis.** A BF16 batch kernel only needs to know the K extent of a group;
the token stride can be expressed with the same `k`.

**What was tried.** The first version of `matmul_bf16_vec8_batch_kernel` indexed
the per-token input slice with the kernel's `k` argument, which for this
projection is `kGroupDim = 4,096`:

```c
      /* first version */
      const float4* xt = reinterpret_cast<const float4*>(x + (uint64_t)t * k);
```

**Why it is wrong.** The input layout is `[token][group][kGroupDim]`, so the
distance between token `t` and token `t+1` is `groups × kGroupDim = 32,768`
floats (`kQDim`), not `k`. With `k = 4,096`, token 1 reads floats
`[4096, 8192)` of the base pointer — group 1 of token 0, not group `g` of token
1. For an eight-row verification batch, seven of the eight rows were computed from
the anchor token's attention output, and for `group > 0` from the wrong group as
well.

**Why it is dangerous.** It is silent. The kernel launches, the drafter produces
tokens, the acceptance percentage is computed, and the number is simply a score
of the wrong rows. A throughput benchmark would not have flagged it, and a
plausible acceptance rate (say 60 %) would not have looked wrong.

**How it was caught.** By the correctness gate that precedes any campaign: greedy
output with speculation must be byte-identical to the same binary with
`--speculative off`. The wrong-token drafts break that equality. Report 0002 §8
describes the property the final kernel preserves (per-token reduction order
identical to a single-token launch) and §9 the end-to-end check.

**Verdict.** Rejected and replaced by the `((uint64_t)t * groups + group) * k`
indexing, which is algebraically `t * kQDim + group * kGroupDim`.

**Measurements from the buggy revision.** None exist. The defect was found before
the benchmark campaigns in `benchmarks/data/` were recorded, and the build was not
kept. This is stated explicitly because a report that quoted a number for it
would be inventing one.

**To revisit.** The lesson is the permanent one: any kernel whose correctness
depends on a stride must be checked against the single-token reference, not only
against end-to-end speed.

---

## N3 — `PREFILL_BATCH=4096` as a "faster prefill" result

**Hypothesis.** Doubling the prefill batch from the configured 2,048 to 4,096
should raise long-prompt prefill throughput, because the wide row set already
exists and the batch loop does fewer passes.

**What was measured.** Two single-run artifacts, `artifacts/v0.2-prefill4096-16k.json`
and `artifacts/v0.2-prefill4096-32k.json`:

```json
{ "prompt_tokens": 16321, "prefill_tok_s": 25160.85635610942, "total_s": 0.6524811290000798 }
{ "prompt_tokens": 32603, "prefill_tok_s": 34770.99508364373, "total_s": 0.9418674869957613 }
```

25,160 and 34,771 tokens/s against a measured fresh-prefill rate of ~930 tok/s.
That is a 27–37× improvement, which should have been the first warning: the
machine cannot prefill an IQ2_XXS 1.2T-class model at 34K tokens/s.

**What actually happened.** The server log for the same two requests
(`logs/deepriver-20261215-024104.log`) shows they were **disk-cache restores**:

```
2026-12-15 02:42:59 [INFO] [cache] schema=component-cache-v1 event=disk_restore tokens=16318 bytes=26406304 pieces=37 stream_acquire_ms=0.006041 stream_wait_ms=1.018603 filesystem_ms=55.719881 checksum_ms=1.537571 staging_wait_ms=0.001673
2026-12-15 02:42:59 [INFO] [cache] schema=component-cache-v1 event=acquire reuse=disk selected_tokens=16318 restored_bytes=26406304 remapped_bytes=0
2026-12-15 02:42:59 [INFO] [http] request=r3 event=completed ... duration_ms=651.8 ... prompt_tokens=16321 prefill_tokens=3 generated_tokens=1 finish=length cache=disk cached_tokens=16318 cache_restore_ms=22.4 ... prefill_tps=6.0 decode_tps=764.6 ...
```

```
2026-12-15 02:43:00 [INFO] [http] request=r5 event=completed ... duration_ms=940.6 ... prompt_tokens=32603 prefill_tokens=3 generated_tokens=1 finish=length cache=disk cached_tokens=32600 cache_restore_ms=32.0 ... prefill_tps=3.4 decode_tps=4125.6 ...
```

`prefill_tokens=3`: three tokens were actually prefilled. 16,318 and 32,600 came
from the disk prompt cache. The harness computed `prompt_tokens / total_s`, which
counts restored tokens as prefilled, so it reported the restore bandwidth
(≈ 26.4 MB and ≈ 41.0 MB of cached state) as prefill throughput.

The same session contains two genuine fresh prefills with `reuse=none`:

```
2026-12-15 02:43:27 [INFO] [http] request=r6 event=completed ... prompt_tokens=16345 prefill_tokens=16345 ... cache=miss cached_tokens=0 ... prefill_tps=982.8 ...
2026-12-15 02:43:58 [INFO] [http] request=r7 event=completed ... prompt_tokens=32622 prefill_tokens=32622 ... cache=miss cached_tokens=0 ... prefill_tps=1037.3 ...
```

**Verdict.** Rejected as a prefill result. The 25,160/34,771 figures are real
measurements of *cache restore*, not of prefill, and no claim about
`PREFILL_BATCH=4096` is made. Even the two genuine fresh prefills (982.8 and
1037.3 tok/s) are not attributable to the batch size: there is no controlled
2,048-vs-4,096 A/B with cache busting in this repository.

**What changed because of it.** The campaign protocol now busts the cache:

- `benchmarks/campaign.py` sets `cache_prompt: false` for prefill and prefixes
  each prompt with a unique UUID;
- every prefill record carries `cached_tokens` and a `cache_busting` note in its
  `measurement` block, so a restore cannot be mistaken for a prefill again;
- the reported prefill figures (863.7 / 917.4 / 930.9 tok/s with DSpark,
  885.1 / 943.9 / 950.7 without) come from campaigns where `cached_tokens=0`.

**To revisit.** A controlled experiment: two server starts, identical except
`PREFILL_BATCH`, each with `cache_prompt: false`, a unique prompt per request, 6
measured runs per size. That experiment has not been run.

---

## N4 — Direct I/O (`O_DIRECT` / AIO) for Engram rows

**Hypothesis.** The Engram table is read from disk on every token; bypassing the
page cache should reduce latency and stop the page cache from being polluted.

**Why it was rejected before building it.** A row is 144 B (IQ4_NL: eight 18-byte
blocks of 256 values). `O_DIRECT` requires the buffer address, offset and length
to be aligned to the logical block size (typically 512 B or 4 KiB). A 144-byte row
at an arbitrary offset cannot satisfy that; the only correct implementation is
per-row staging with read-modify-write, which turns one 144-byte read into one
4 KiB read plus a memcpy. The row format is fixed by the checkpoint.

**What was measured instead.** Buffered positioned reads with a random-access
advice, instrumented by 0005:

```
ds41: Engram interval: jobs=14 rows=783264 read=107.56 MiB read_cpu=5736.83 ms (7.32 us/row) dequant=492.51 ms (0.63 us/row) host_wait=0.00 ms
```

7.32–7.50 µs/row read CPU, zero host wait, at a 16.3K prefill. There is no stall
to remove at this size.

**Verdict.** Rejected. The buffered read is already in the microseconds, and the
aligned-read cost would be paid on every row.

**To revisit.** If `host_wait` ever becomes non-zero at steady state (it reads
0.00 ms in the recorded run, and 2.09/6.63 ms only during cold first-touch
intervals), the read path is worth revisiting — but with batched
`io_submit`/`IOCB_CMD_PREAD` on a 512-B-aligned staging buffer, not per-row
`O_DIRECT`.

---

## N5 — Keep `markov_w2` exact (no Q4) and use the FP32 GEMV

**Hypothesis.** Accuracy first: leave `markov_w2` unquantized and score the whole
vocabulary exactly. The Q4 screen is an approximation; removing it removes a
quality risk.

**Why it was rejected.**

1. **It is what the bug already did.** With the F16-only predicate, the BF16 table
   was copied raw — no Q4, no widening — and the result was that `fast_head` and
   the Q4 rerank were both disabled. That is the "exact" configuration, and it
   puts the Markov stage on the fallback path (a full-vocabulary GEMV per draft
   row) and the draft head on `ds41_decoder_output_head` instead of the
   pre-quantized Q2S64 head.
2. **Memory.** An exact table is 66.2 MB, twice the 18.6 MB Q4 set, and does not
   fit the 32 MiB MALL working-set argument that makes the screen cheap.
3. **The exact path still exists where it matters.** The rerank re-scores the top
   128 candidates with the exact weights, so the final ordering of the surviving
   candidates is exact; only the screening of the remaining 129,152 rows is
   approximate.

**Verdict.** Rejected. 0004 quantizes and keeps the exact rerank.

**To revisit.** With an acceptance A/B (prose is the weak workload at 44–61 %),
or with a wider candidate set than 128.

---

## N6 — Treat the 1M-token context as a validated capability

**Hypothesis.** The engine advertises `context_tokens=1048576` and accepts
prompts of that size; therefore the model can be said to "do 1M context".

**Why it was rejected.** Allocation and acceptance are not retrieval quality. The
baseline session did reach a 512,596-token transcript (`llamacpp:n_tokens_max
512596`), but no retrieval benchmark beyond 32K tokens was run, and the documented
limitation stands: *retrieval quality beyond 32K tokens has not been validated*.
The headline "One laptop. One million tokens." describes the allocation, and the
reports do not claim more than that.

**Verdict.** Not a claim this project makes.

**To revisit.** A needle-in-a-haystack or long-document QA campaign at 64K, 128K,
256K and 1M, with the same prompt at each size. Not run.

---

## N7 — Assume the Engram table is the last shard

**Hypothesis.** Upstream's rule (`shards.back()`) is right for every build; this
checkpoint must be an outlier that a retry or a flag can handle.

**Why it was rejected.** The table is in shard 3 of 7. The two failure modes (a
26 GB backbone shard rejected as a table, or a 103 GiB table left inside the
resolved backbone) are both unacceptable, and the second is silent. A command-line
override would move an artifact property into operator configuration.

**Verdict.** Rejected in favour of content discovery (0001), with 11 synthetic
cases covering both layouts and every inconsistency the loader can detect.

---

## N8 — Imported techniques that do not transfer

These are the StrixFold/TensorFold-adjacent ideas that were considered and not
adopted. The comparison document discusses them at length; here is the rejection
record.

| Technique | Verdict | Reason |
| --- | --- | --- |
| `O_DIRECT`/AIO for the side table | rejected | 144-byte rows (see N4) |
| 256-token prompt checkpoints | not adopted | the engine's continuation cache publishes on a 2,048-token cadence in the recorded logs (`tokens=6144`, `10240`, `14336` in `logs/deepriver-20261215-023810.log`), and the 4-turn agent benchmark already restores 32/35, 105/124, 211/230, 313/332 tokens per turn. No 256-token cadence was measured, so neither benefit nor harm is claimed. |
| L2/MALL prefetch | not adopted, not measured | no experiment. The 32 MiB MALL is used by the Q4 Markov set (0004); whether prefetching would help expert reads was never tested. |
| Adaptive draft switching | not adopted, not measured | DSpark's acceptance head and Markov rerank already rank drafts; switching draft source or depth was not tried. `draft_limit=7` is fixed. Prose acceptance (44–61 %) is where it would matter. |
| Prefill splitting by token count | adopted in a different form | 0003 keeps narrow/wide row sets instead; the measured problem was the 124.7 s mapping stall, not the number of passes. |
| Expert pruning / merging / skipping | rejected | changes model quality; all 384 experts preserved. |
| Engram requantization | rejected | changes model quality; IQ4_NL preserved. |
| Treating sampled speculation as distributionally equivalent | rejected | the RNG streams differ under speculation; sampled outputs differ from the non-speculative run (`artifacts/v0.2/dspark-sampled.json` vs `nodspark-sampled.json`) and equivalence is not proven. Greedy output *is* byte-identical. |

---

## N9 — Measurement traps found while doing the above

Recorded because they are the reason several of these entries exist.

1. **Prompt tokens divided by wall time is not prefill throughput** unless
   `cached_tokens == 0`. N3.
2. **A single run is not a rate.** The first `v0.2-prefill4096` artifacts are
   single runs (`"runs": 1`); the campaign protocol uses 2 warm-ups plus 6
   measured runs for exactly this reason.
3. **A warm page cache changes load time by 4×.** The same baseline binary loads
   in 383,728 ms cold and 87,031 ms warm; neither number is a property of the
   code.
4. **`map_ms` is not noise.** The wide-workspace mapping ranges from 91.6 ms to
   189,424.8 ms within one session because it is a memory-pressure operation.
   Averaging it would hide the two events that matter.
5. **"Route hits 99 %" is not "the read is free".** The remaining 1 % still costs
   1.45–6.35 MiB per token in warm decode, and 45–72 ms of host wait per token
   after a long prefill.
6. **A drafter that runs is not a drafter that helps.** Drafts were proposed and
   accepted at 44–61 % on prose, which is a 1.1× win there against 1.7× on code.

---

## Summary of verdicts

| # | Experiment | Verdict | Evidence |
| --- | --- | --- | --- |
| N1 | FP32 widening of the drafter | rejected: memory + bandwidth | 133,300,224 B → 266,600,448 B; `o_a` 64 → 128 MiB per step; Markov set leaves MALL |
| N2 | single-stride BF16 batch kernel | rejected: wrong token | stride `k=4096` vs `kQDim=32768`; caught by greedy equality |
| N3 | `PREFILL_BATCH=4096` "25,160 tok/s" | rejected: cache restore | `prefill_tokens=3`, `cached_tokens=16318`, `reuse=disk` |
| N4 | `O_DIRECT` for Engram rows | rejected: 144 B rows | 7.32–7.50 µs/row buffered, `host_wait=0.00 ms` |
| N5 | exact `markov_w2`, no Q4 | rejected: slower and larger | `fast_head` requires `markov_w2_qs` |
| N6 | 1M context as validated | rejected: not measured | retrieval beyond 32K unmeasured |
| N7 | Engram table last | rejected: wrong layout | table is shard 3 of 7 |
| N8 | four imported techniques | not adopted | see table |
