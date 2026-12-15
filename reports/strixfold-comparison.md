# StrixFold / TensorFold comparison

This document compares the DeepRiver patch series with the technique families
that this project recorded as StrixFold/TensorFold-inspired, and separates two
questions that are usually mixed together:

1. **What transferred** — ideas that describe a property of the *machine*
   (gfx1151, unified memory, one SSD) and therefore apply to any model served on
   it.
2. **What is checkpoint-specific** — ideas that only make sense because this
   particular 1214 GGUF has a 103 GiB table in shard 3, a BF16 drafter
   projection, a `[256, 129280]` Markov table and 144-byte Engram rows.

**Method and limits.** The comparison is technique-level. It uses the project's
own record of which techniques were inspired by those projects (`README.md`,
§"What is whose") and the measurements in this repository. **No StrixFold or
TensorFold source code was read, vendored or copied for this work**, and no
source-level claim about their implementations is made here. Where a technique
is described below, it is described as a family of designs, not as a specific
implementation.

The engine is **upstream Gufo 0.42.0** (`adb90a3`, MIT). The BlackRiver
contribution is the patch series `0001..0006` and the launcher/benchmark tooling.
Several techniques attributed to StrixFold in the wider ecosystem were already
present in Gufo before this project started; they are counted as "already in the
engine", not as BlackRiver work.

## 1. Why a wholesale comparison is not meaningful

| | StrixFold-style projects | This build |
| --- | --- | --- |
| Model | small dense / MoE models that fit a design budget | DeepSeek V4.1 Flash 1214: 40 layers, 384 routed experts/layer, 103 GiB Engram table, IQ2_XXS |
| Weights on device | the whole model is expected to fit | 5.31 GiB dense + 89.3 GiB streamed expert cache + 103 GiB table on disk |
| Runtime | typically a purpose-built engine | upstream Gufo, patched |
| Speculation | optional | DSpark three-stage drafter that did not work at all on this checkpoint |
| Target | throughput on a 128 GB APU | same APU, but with a 232 GiB checkpoint |

A technique that assumes "the model is resident and the kernel is the bottleneck"
does not transfer to a build where the bottleneck is 87.78 GiB of expert page
mapping (`expert seed … map=177.25s read=87.23s`). Conversely, a technique that
assumes "the SSD is the bottleneck" is wasted on a model that fits.

## 2. Verdict table

| Technique family | Verdict here | Evidence |
| --- | --- | --- |
| BF16/FP16 dense weights with FP32 accumulation | **already in the engine** (used by the drafter); not introduced by this project | the BF16 readers in `kernels/rocm/ds41_v41.hip.cpp`; patch 0002 extends the family, it does not invent it |
| Positioned/asynchronous I/O for a side table | **transferred, in buffered form** | 0001 + 0005: `POSIX_FADV_RANDOM`, positioned `pread` worker pool, 7.32–7.50 µs/row warm |
| `O_DIRECT` / AIO for the side table | **rejected** | 144-byte rows defeat direct I/O; measured buffered reads are already fast (0005) |
| Prefill splitting | **adopted in a different form** | 0003 keeps narrow (2,048) and wide (4,096) row sets and prewarms the wide one; it does not split a prompt by token count |
| 256-token prompt checkpoints | **not adopted**; the engine uses its own continuation cache | observed publish cadence in the logs is 2,048-token steps |
| L2 prefetch | **not adopted, not measured** | no experiment; the 32 MiB MALL is used by the Q4 Markov set in 0004 |
| Adaptive draft switching | **not adopted, not measured** | DSpark's acceptance head and Markov rerank already rank drafts; switching between draft sources was never tested |
| Expert pruning / merging / skipping | **rejected** | changes model quality; all 384 experts preserved |
| Engram requantization | **rejected** | would change model quality; the original IQ4_NL table is used |
| Assuming the side table is the last shard | **rejected** | fails on this checkpoint (0001) |

## 3. The transfer that mattered: residency-aware placement

The one genuinely transferable idea is the framing, not the code: **a technique's
value on this machine is a function of what it removes from the residency
budget, and residency is the throughput knob.**

Three of the six patches are residency changes, and each has a measured residency
number rather than a throughput number:

| patch | residency effect | measurement |
| --- | --- | --- |
| 0003 | the 1.37 GiB wide workspace is created while the host is empty and kept | `map_ms` 124,731.021964 → 0.055415 |
| 0004 | the Markov table becomes 18.6 MB instead of 66.2 MB | drafter `8.09 GiB` → `8.05 GiB resident` |
| 0006 | 927 MiB of vision tower is not held by a text-only process | `resident_bytes=970985472` gone from the load |

That is the same argument a StrixFold-style project makes when it argues for
keeping a working set inside a cache (MALL, L2, or a unified-memory budget), and
it is the part of the thinking that survived contact with a 232 GiB checkpoint:
**the unit of optimisation here is bytes of residency and milliseconds of
allocation, not FLOPs.**

## 4. BF16 weights with FP32 accumulation

**Status: already in the engine.**

The drafter is BF16 and the engine's BF16 readers accumulate in FP32:

```c
static __device__ __forceinline__ float bf16_dot8_fma(float acc,
                                                      const float wv[8],
                                                      float4 a, float4 b) {
  acc = fmaf(wv[0], a.x, acc);
  ...
```

Patch 0002 adds a batch variant of that reader so the weights are read once for
up to eight rows. This is an extension of an existing technique, not a transfer;
attributing the idea to this project would be wrong. What *is* BlackRiver work is
the observation that the grouped MMQ dispatcher cannot serve BF16 and that the
batch reader preserves per-token reduction order (report 0002).

## 5. Positioned I/O for the Engram table

**Status: transferred, in a form the checkpoint forced.**

The design that transferred is "do not make the side table resident; read rows on
demand with an access-pattern hint and overlap the reads". In this build that is:

- `model_open` maps only the backbone shards (0001), so the 103 GiB table is never
  part of the resident mapping;
- the table is opened on its own and read with positioned reads through a
  32-worker pool;
- the access pattern is told to the kernel so read-ahead does not fill memory.

The measurement that justifies it is from 0005: 783,264 rows / 107.56 MiB at
7.32–7.50 µs/row read CPU with `host_wait=0.00 ms`. The engine is not waiting on
the SSD at this prompt size, which means the on-demand design is not a
compromise — it is free at this scale.

**Why `O_DIRECT` did not transfer.** The row is 144 B (IQ4_NL, 256 values in
eight 18-byte blocks). Direct I/O requires offset and length alignment to the
logical block size; 144 B rows at arbitrary offsets cannot satisfy it without
per-row staging and read-modify-write. The engine reads through the page cache
with a random-access hint instead, and the measured cost is already in the
microseconds. This is a case where a technique that is correct for large
sequential reads is wrong for a 144-byte random row, and the checkpoint's row
format is what decides it.

**Cold vs warm is the real finding.** The same instrumentation shows first-touch
rows at 180–450 µs (24,523 log) against 4.7–7.5 µs warm. A direct-I/O design
would not have changed that ratio; the cost is device/service time on a cold
page, not syscall overhead.

## 6. Prefill splitting vs wide rows

**Status: adopted in a different form, and the difference matters.**

The transferable idea is "a long prompt needs a wider batch than a short one, and
the transition should not be paid at request time". Two designs implement it:

- **Split the prompt** into chunks sized to the narrow batch, so no wider buffer
  is ever needed. Cost: more passes, more weight reads per prompt.
- **Keep a wide row set** and switch to it for long prompts. Cost: 1.37 GiB of
  extra rows that must be mapped.

This build took the second, because the first was already implicitly available
(`PREFILL_BATCH=2048` chunks the prompt) and the measured problem was not the
number of passes but the *mapping stall*: 124,731.021964 ms on the first long
prompt, 7,446.854806 ms and 5,319.380693 ms on the next two, 101–245 ms in steady
state. Splitting the prompt would have avoided the stall by never mapping — at
the cost of running every long prompt at half the batch.

So the transfer is not "use their prefill design"; it is "the wide/narrow
transition is a residency event and must be scheduled like one". Patch 0003
schedules it at session bind and keeps it.

## 7. 256-token prompt checkpoints

**Status: not adopted.**

The idea is a fine-grained continuation cache so that an agent turn re-uses most
of the previous turn's state. Gufo already has a component continuation cache
with its own cadence, and the recorded logs show what that cadence actually is:

```
2026-12-15 02:40:07 [INFO] [cache] schema=component-cache-v1 event=retention action=0 reason=0 tokens=6144 purpose=1 rank=3 unique_bytes_freed=0 ledger_bytes=3888019940
2026-12-15 02:40:12 [INFO] [cache] schema=component-cache-v1 event=retention action=0 reason=0 tokens=10240 purpose=1 rank=3 unique_bytes_freed=0 ledger_bytes=3888166504
2026-12-15 02:40:16 [INFO] [cache] schema=component-cache-v1 event=retention action=0 reason=0 tokens=14336 purpose=1 rank=3 unique_bytes_freed=0 ledger_bytes=3888276938
```

The publish cadence is 2,048-token steps, not 256. Measuring the agent workload
shows the cache already delivers what the fine-grained checkpoints would be for:
the 4-turn growing chat restores `32/35`, `105/124`, `211/230`, `313/332` tokens
per turn (`benchmarks/data/20261215-032115-v0.2-dspark-on-agent.json`) and
finishes 324 generated tokens in 19.84 s. **No 256-token cadence was measured**,
so no claim is made that a finer cadence would or would not help. What can be
said is that the observed cache hit rate (97.5 % of 17,256,021 queries in the
baseline session) leaves little room for a better cadence on this workload.

## 8. L2 prefetch

**Status: not adopted, not measured.**

The idea is to prefetch the next expert or table rows into L2 before the kernel
asks for them. On gfx1151 the relevant cache is the 32 MiB MALL, and this build
already uses it for a specific purpose: the Q4 Markov working set is sized to fit
inside it (18.6 MB of 129,280 rows, `128 B qs + 16 B scales` per row), which is
why patch 0004 exists in that shape.

There is no L2/MALL prefetch experiment in this repository, so the honest verdict
is "not measured", not "ineffective". The engine's existing prefetch machinery
(`25–46 % of reads prefetched`, `1.0–19.6 ms host wait/token` warm) is the
closest analogue, and it already hides most of the expert read latency.

## 9. Adaptive draft switching

**Status: not adopted, not measured.**

The idea is to choose between draft sources (or draft depth) based on the
observed acceptance. DSpark already ranks its drafts with a learned acceptance
head and the Markov rerank, and the engine verifies greedily; what it does not do
is switch source or depth.

The measurements show where such a mechanism would have to help: acceptance is
89–96 % on code, 79–87 % on reasoning, but **44–61 % on prose**, and prose decode
is only 19.69 → 21.62 tok/s with DSpark. A depth policy conditioned on the
acceptance head is the obvious experiment, and it was not run. `draft_limit=7` is
fixed in this build.

## 10. Expert pruning, merging, skipping, requantization

**Status: rejected on quality grounds.**

These are the techniques that would change the model to fit the machine. The
premise of this deployment is the opposite: serve the checkpoint with all 384
experts and the original quantization. Every report in this directory measures a
build in which:

- 384 routed experts per layer, 6 routed + 1 shared per token, are preserved;
- the Engram table is IQ4_NL, unmodified;
- the backbone is IQ2_XXS, unmodified.

The residency problem is solved by streaming and caching, not by removing
weights. That is a deliberate limit on what this project can claim: the 34 tok/s
code decode is a *same-model* number.

## 11. What is checkpoint-specific

These properties of the pinned artifact decided most of the patch series. A
different GGUF would need different patches, and a StrixFold-style transplant
would have to re-derive them.

| Property | Value here | Patch it forced |
| --- | --- | --- |
| Engram table position | shard 3 of 7, table-only | 0001 |
| Engram row format | IQ4_NL, 144 B, 768,022,850 rows, 103.00 GiB | 0001 (type allow-list), 0005 (row-size I/O) |
| Drafter `o_a` dtype | BF16, `[8 groups][1024 lora][4096 K]` | 0002 |
| Markov `w2` dtype/shape | BF16, `[256][129,280]` | 0004 |
| Vision sidecar | BF16, 972,208,064 B | 0006 |
| Prefill widths | 2,048 narrow / 4,096 wide, 1.37 GiB extra | 0003 |
| MALL | 32 MiB | 0004 (18.6 MB working set) |
| Unified memory | 128 GB, 114,688 MiB reported usable | every residency decision |
| Experts | 384/layer, 6+1 per token, 2304 FFN | the 89.3 GiB cache arithmetic |

Conversely, these are *not* checkpoint-specific and would transfer to another
model on the same APU: the "map pages while the host is empty" rule, the
"retain the wide mapping across turns" rule, the "instrument the side table
before optimising it" rule, and the "measure residency and allocation latency,
not only tokens/s" method.

## 12. What the engine already had

To keep attribution honest, these were in Gufo before this project and are not
transfers in either direction:

- the 40-layer decoder, MoE routing, hyper-connections, attention and the Engram
  kernels;
- the DSpark three-stage drafter algorithm, verification and Markov rerank;
- the prompt cache and continuation machinery;
- the streaming expert store with prefetch and a ranked seed;
- the vision encoder and its prompt expansion;
- the OpenAI/Anthropic HTTP surface, tokenizer and sampler.

The BlackRiver contribution is the six patches and the measurement/tooling layer.
A reader comparing this build against a StrixFold-style engine should compare
*engine to engine* first and patches second.

## 13. How a transplant should be evaluated

The method this project used, and the one it recommends for any imported
technique:

1. **Measure the local bottleneck first.** Here: 264.48 s of expert seeding,
   124.7 s of wide mapping, 0 speculative tokens, 927 MiB of unused tower. None
   of those is a kernel-throughput problem.
2. **State the unit of the claim.** A residency change is claimed in bytes and
   milliseconds; a throughput change in tokens/s with a 6-run median and a
   min/max. Never mix the two.
3. **Verify correctness before speed.** The BF16 batch kernel was accepted only
   after greedy output was byte-identical with and without speculation; the
   first version of that kernel failed exactly this test (report 0002, §6).
4. **Reject measurements that are not the thing.** The `PREFILL_BATCH=4096`
   result that looked like 25,160 tok/s was a disk-cache restore
   (`negative-results.md`).
5. **Keep the artifact pin.** Every number here is tied to a binary SHA-256, a
   model revision and a campaign JSON with provenance.

## 14. Conclusion

Of the technique families compared, four transferred in a modified form or were
already present (BF16 with FP32 accumulation, positioned/asynchronous side-table
I/O, the wide-prefill idea, residency-aware placement), one was adopted in a
different shape than proposed (prefill splitting → wide row sets), and four did
not transfer (direct I/O for 144-byte rows, 256-token checkpoints, L2 prefetch,
adaptive drafting) — two of those because they were never measured here, and two
because the checkpoint's shape makes them wrong.

The largest wins in this project came from defects that are specific to this
artifact: a shard position, a BF16 projection with no dispatcher case, a
1.37 GiB allocation scheduled at the worst possible moment, a Markov table that
missed its quantizer, and a 927 MiB tower nobody asked for. A StrixFold-style
"better kernels" transplant would not have found any of them.

## 15. References

- `README.md` §"Engineering improvements" and §"What is whose" — the project's own
  record of provenance and of which techniques were considered.
- `reports/0001-engram-shard-discovery.md` … `reports/0006-lazy-vision.md`.
- `reports/negative-results.md` — the rejected transplants in detail.
- `docs/THIRD_PARTY.md` — licences and upstream pins.
- `artifacts/v0.1/BUILD-INFO`, `artifacts/v0.1/UPSTREAM`, `vendor/UPSTREAM` —
  engine provenance (`gufo-org/gufo` `adb90a3`, MIT).
