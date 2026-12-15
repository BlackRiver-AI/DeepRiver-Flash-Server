# P7 — multi-row verification: harness, schedule experiment, and what actually limits it

**Status:** harness landed, one kernel change accepted (kernel-level win,
end-to-end neutral), one hypothesis about row-to-row weight reuse refuted on
real routing.

**Commit:** `patches/0007-iq1m-verification-schedule-and-harness.patch`
**Baseline:** v0.2.0 + `ab4860b`; engine `adb90a3` + patches 0001-0007
**Issue:** #9

---

## 1. What this was supposed to be

`reports/v03-investigation.md` measured a speculative cycle as ~25 ms of
drafting plus ~101 ms of five-row verification, and named multi-row
verification the largest inefficiency in the system. The plan was to exploit
row-to-row expert reuse: five drafted rows should be able to share the weight
tiles of the experts they have in common.

## 2. The harness (Phase A)

`tests/expert_verify_bench_test.cpp`, registered as
`deepseek41flash_expert_verify_bench_test`:

- Runs the grouped expert GEMV against the per-slot ungrouped launch for the
  **real** expert type of this checkpoint, IQ1_M (1.75 bpw), and for IQ2_XXS as
  a reference for other builds of the same architecture.
- Widths 1-8 (columns 1-8), both shapes the model uses: gate/up
  (2304×5120, two matrices, fused SwiGLU) and down (5120×2304).
- Three routing patterns per width: all rows share one expert set, two sets, or
  every row distinct (up to 30 and 36 distinct experts).
- **Refuses to time a case that is not bit-identical** to the single-slot
  launch. 84 cases, 0 mismatches.
- Emits one JSON object per case with `ms` and effective GB/s over the distinct
  expert bytes actually read.

```sh
ninja -C build/out deepseek41flash_expert_verify_bench_test
./build/out/extensions/build/deepseek41flash/build/deepseek41flash_expert_verify_bench_test
# {"type":"IQ1_M","shape":"gate_up","rows":5,"distinct":30,"exact":true,"ms":0.941,"gbps":164.5}
```

It also caught a defect in its own first version: the multi-row reference read
the wrong input rows and reported every width above 1 as a mismatch. That is
the harness doing its job.

---

## 3. The measurement that changed the plan

Per layer, IQ1_M gate/up (two matrices, 6 experts per row):

| rows | distinct experts | lane-major (old) | task-major (new) | speedup |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 6 | 0.579 ms | **0.325 ms** | 1.78× |
| 5 | 12 | 0.660 ms | **0.449 ms** | 1.47× |
| 5 | 30 | 0.996 ms | **0.941 ms** | 1.06× |
| 3 | 6 | 0.342 ms | **0.303 ms** | 1.13× |
| 3 | 12 | 0.481 ms | **0.344 ms** | 1.40× |
| 3 | 18 | 0.606 ms | **0.541 ms** | 1.12× |

Two things fall out of that table.

**When rows do share experts, reuse is worth a lot.** Five rows over six
experts costs almost the same as one row (0.325 versus 0.254 ms) in the
task-major schedule: the weight read is genuinely amortised. The lane-major
schedule, which streams `F::Acc` without holding a decoded block, scales with
columns instead (0.579 ms).

**The real workload does not share experts.** The production path's gate/up
time is 0.93 ms per layer (37 ms of the 104 ms verification over 40 layers),
which matches the 30-distinct row of the table, not the 6- or 12-distinct rows.
Five drafted rows really do route to ~30 different experts. The premise that
"the same expert selected by several verification rows" is common enough to
optimise was wrong for this model at this draft width.

So the accepted change buys 1.06× in the case that actually occurs, and the
1.8× case exists only in synthetic patterns. Measured end to end, it is
invisible:

| workload | before (lane) | after (task) |
| --- | ---: | ---: |
| code | 38.80 tok/s | 38.94 |
| prose | 22.40 | 21.91 |
| reasoning | 33.73 | 32.15 |
| verify w=4 (median) | 101.3 ms | 103.7 ms |

All within the ±8% session-to-session variance established in the v0.3
investigation. The change is kept because it is bit-exact, never slower in the
harness at any width 2-6, and it is the right schedule when a workload does
share experts; it is **not** claimed as a throughput improvement.

---

## 4. What actually limits verification

The harness gives the answer directly. At 30 distinct experts (the real
pattern):

| path | ms/layer | GB/s |
| --- | ---: | ---: |
| gate/up, IQ1_M | 0.941 | 165 |
| down, IQ1_M | 0.659 | 117 |
| gate/up, IQ2_XXS (same bytes ×1.18) | 0.899 | 203 |
| down, IQ2_XXS | 0.568 | 159 |

IQ2_XXS reads **more** bytes per expert and finishes **faster**. The limit is
not bandwidth and not the schedule: it is the cost of decoding IQ1_M, whose
1.75-bit blocks (2-bit indices plus a 1-bit plane plus four sub-scales) need
more ALU per byte than IQ2_XXS's.

A five-row verification reads 30 distinct experts × 3 matrices × 2.58 MB =
232 MB per layer, 9.3 GB over 40 layers, in 64 ms — 145 GB/s aggregate against
a ~250 GB/s ceiling and 203 GB/s demonstrated by the IQ2_XXS path.

**Ceiling estimate.** If IQ1_M decode reached IQ2_XXS's 203 GB/s, the expert
part of verification falls from 64 ms to ~46 ms, verification from 104 to
~86 ms, and a five-token cycle from 129 to 111 ms: 22.2 ms/token, about
45 tok/s on code instead of 39. That is the honest size of the prize, and it is
a dequantisation problem, not a scheduling one.

---

## 5. Variants measured and rejected

| Variant | Result |
| --- | --- |
| Task-major for gate/up at widths 5-6 | **Accepted.** 1.06× at real routing, 1.78× at shared routing, never slower. Bit-exact. |
| Lane-major with hoisted decode (`kHoist=true`) | Rejected. Best at 3 rows/12 distinct (0.317 ms) but **18% slower** at 5 rows/30 distinct (1.195 versus 0.941). The hoisted block raises register pressure exactly where the extra columns already hurt. |
| Lane-major for the down projection at high distinct counts | Rejected. 7% better at 30 distinct in one run, 2× worse at 6; not worth an extra dispatch rule. |

---

## 6. Limitations

- The harness uses structurally valid random blocks, not the checkpoint's
  weights. Dequantisation cost does not depend on values, and bit-exactness is
  checked against the single-slot kernel over the same bytes, so this measures
  the right thing; it is not a quality test.
- Effective GB/s counts *distinct* expert bytes. A wave may read a block more
  than once when a group spans several; the number is therefore an upper bound
  on efficiency, not a roofline measurement.
- One machine, one ROCm version, one checkpoint.

## 7. Next

1. **IQ1_M decode throughput.** 165 GB/s (gate/up) and 117 (down) against 203
   demonstrated by IQ2_XXS on the same harness. That is the remaining 20% on
   verification.
2. Re-examine the down projection's 117 GB/s separately; the same decode cost
   is 30% worse there than for gate/up, which the shape difference alone may
   not explain.
3. Only then revisit reuse strategies: at 30 distinct experts there is nothing
   to reuse.

## 8. Reproduction

```sh
ninja -C build/out deepseek41flash_expert_verify_bench_test
./build/out/extensions/build/deepseek41flash/build/deepseek41flash_expert_verify_bench_test \
  | tee benchmarks/data/p7-expert-verify.jsonl
./build/out/extensions/build/deepseek41flash/build/deepseek41flash_mmq_typed_test   # PASS
GUFO_DEEPSEEK41_DSPARK_TRACE=1 ./start.sh --yes --wait
python3 benchmarks/campaign.py --tag p7-task-dispatch --phase decode
```

---

## 9. libosmos v0.30.0 evaluation (external, MIT)

`mrsirg97-rgb/libosmos` v0.30.0 (`c71a789`, kernel commit `102b5d2`) targets the
same gfx1151 part and the same V4.1 Flash architecture. Its headline figures
(45.8 tok/s greedy coding) come from **osmos-evo-1214-s**, a different
quantisation, and are not comparable with this checkpoint's numbers.

Three techniques were inspected and two were tested here.

### 9.1 Vectorised IQ1_M decode — already ahead

Their `decode_h<kIQ1_M>` + `decode_hn<N=2,4>` (`kernels/quant_f16.h`) extracts
the split f16 block scale and the 3-bit sub-scale per **8-value chunk** and
batches 2-4 chunks per call to amortise it.

Our `Format<29>::Load` lifts the whole 8-byte scale tail into `Raw` once per
32-value task and `Format<29>::Decode` derives `d`, both sub-scales and the
four grid indices from it, so the scale work is already amortised 4× better
than theirs before any vectorisation. Nothing to import here.

### 9.2 Sequenced gate/up to remove spills — refuted

Their DS4 commit replaces an interleaved gate/up body with
`group_swiglu_kernel`, which sequences the two weight matrices so only one
decoded block is live. The released note reports "0 spills". Our task-major
kernel interleaves gate and up and holds both decodes; with `UTask = 9` that
looked like the same problem.

Measured, it is not. Sequencing gate and up in `expert_group_task_kernel`
(all 84 harness cases still bit-exact) makes the gate/up path **slower**:

| case | interleaved (current) | sequenced | ratio |
| --- | ---: | ---: | ---: |
| 5 rows, 6 distinct | 0.298 ms | 0.351 ms | 0.85× |
| 5 rows, 12 distinct | 0.448 ms | 0.499 ms | 0.90× |
| 5 rows, 30 distinct | 0.945 ms | 1.089 ms | 0.87× |
| 3 rows, 18 distinct | 0.550 ms | 0.669 ms | 0.82× |

The interleaved body is not spilling; the two independent decodes give the
scheduler instruction-level parallelism that outweighs the extra live
registers. Reverted; no patch.

### 9.3 Width specialisation and group scheduling — already present

Their `gate_up_multi_32_kernel` (MAX_NT 4/8/16, `by_count` dispatch) and
`GroupPlan::kGemm`/`kGemmMid` map onto what our kernels already do:
`dispatch_group_widths` specialises compile-time columns at 2/4/6/8 and selects
lane/task per type and width, and the plan already groups slots by expert with
per-group blocks. Their extra 16-wide variants target prompt-size token counts,
not the 2-6 row verification window this issue is about.

### 9.4 Adopted from their methodology

`tools/bench/q8_verify_bench.hip` measures verification with expert-sharing
patterns rather than random routing only. Our harness already carried the three
patterns (shared, partial, disjoint); the libosmos methodology prompted the
distinct-expert count to be reported per case and compared against the
production per-layer time, which is what refuted §3's premise.
