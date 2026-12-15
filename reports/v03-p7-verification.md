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

---

# Phase II — IQ1_M decoder analysis

**Result:** the Phase I conclusion that IQ1_M lags IQ2_XXS by 23% was a units
error. Measured per weight, gate/up is at parity; only the down projection is
behind, by 15%.

## 10. GB/s was the wrong metric for gate/up

Verification reads a different number of bytes for the same number of weights
depending on the quantization (IQ1_M 56 B per 256 weights, IQ2_XXS 66 B), so
the effective GB/s of the two types is not comparable. Measuring both types in
one process, min of five batches:

| shape | type | ms | **G weights/s** | GB/s |
| --- | --- | ---: | ---: | ---: |
| gate/up | IQ1_M | 0.8842 | **800.5** | 165 |
| gate/up | IQ2_XXS | 0.8794 | **804.9** | 203 |
| down | IQ1_M | 0.6720 | **526.6** | 117 |
| down | IQ2_XXS | 0.5683 | **622.7** | 159 |

Gate/up is within 0.5% of IQ2_XXS. The 165-versus-203 GB/s "gap" that Phase I
chased does not exist; it was IQ1_M reading 15% fewer bytes for the same work.
The down projection is genuinely 15% behind and is the only real target here.

At 800 G weights/s and one FMA per weight, gate/up runs at ~8% of this GPU's
FP32 FMA peak, because the real routing gives one column per expert and the
loop is bound by the 56 B weight read plus the decode, not by arithmetic.

## 11. Instruction-level evidence: no spills

gfx1151 assembly for the IQ1_M task kernel at the width verification uses
(`expert_group_task_kernel<29, 1, true, 6, true>`, `--save-temps=obj`):

| resource | value |
| --- | ---: |
| VGPRs | 70 |
| SGPRs | 91 |
| private segment (spill) | **0 bytes** |

That kills the register-pressure hypothesis and explains §9.2: the sequenced
gate/up variant was slower because the kernel was never spilling, and
interleaving gives the scheduler two independent decodes to overlap.

## 12. Why the down projection is behind

Down reads a different activation row per slot (`slots_per_x = 1`) where
gate/up shares one row across six slots, and its reduction is shorter: K =
2304 is nine 256-value blocks against twenty for gate/up. Every block also
stages the 8 KiB IQ1 codebook into LDS, which is amortised over nine
iterations instead of twenty.

The candidate that follows is to read the codebook from global memory (L2
resident) for short-K launches instead of staging it per block. That variant
was written, but the pointer swap did not reach the inner loop before the
session ended, so **it is unmeasured** and is recorded here as the next
experiment rather than as a result.

## 13. Rejected: peeling single-slot groups at narrow widths

Verification routes to ~30 distinct experts across 30 slots, so every plan
group has exactly one slot. The engine already peels such groups onto the
ungrouped kernel above 8 columns; testing the same peel at 5-6 columns gave no
consistent direction (gate/up 30 distinct 0.978 vs 1.015 ms in one pair, down
0.596 vs 0.568 in the same pair), all inside the ±10% process-to-process
variance. Rejected.

## 14. Measurement change

The harness now reports the **minimum of five timing batches** instead of one
long mean. Process-to-process variance on this machine is ~10% (GPU clocks at
start-up), and within a process the min-of-batches is stable to ~2%. Comparisons
in this section are single-process, both types in one run.

Evidence: `benchmarks/data/p7-expert-verify-minbatch.jsonl` (84 cases, 0
mismatches).

---

# Phase III — codebook variant, occupancy, and the full cycle profile

## 15. The codebook experiment, completed: LDS staging wins

Phase II left this unfinished. It is now implemented correctly: a
`kCodebookGlobal` template parameter on the task kernel skips the 8 KiB copy
and the inner loop reads `iq1s_grid_gpu` through the selected pointer. Both
paths are bit-exact over all 84 cases.

| shape | distinct | LDS staging | global codebook | ratio |
| --- | ---: | ---: | ---: | ---: |
| gate/up | 30 | **0.972 ms** | 1.197 ms | 0.81× |
| gate/up | 12 | **0.444 ms** | 0.506 ms | 0.88× |
| down | 30 | **0.682 ms** | 0.762 ms | 0.89× |
| down | 12 | **0.254 ms** | 0.330 ms | 0.77× |

Rejected. The copy costs less than the per-lookup global latency it saves,
even for the nine-block down reduction. **Result: the staging design is
correct and is not the reason the down projection is behind.**

## 16. Occupancy: zero spills is not the whole story

From `rocprofv3` kernel records during decode (VGPR and LDS are per wave; a
SIMD's register file holds 512 VGPRs, so waves/SIMD ≈ 512 / VGPRs):

| kernel | VGPRs | LDS | waves/SIMD |
| --- | ---: | ---: | ---: |
| `expert_group_task_kernel` | 72 | 8.7 KiB | 7 |
| `expert_group_lane_kernel` | **192** | 4.6 KiB | **2** |
| `split_gemv_kernel` | 96 | 6.1 KiB | 5 |
| `router_bf16_route_kernel` | 88 | 3.5 KiB | 5 |
| `indexer_score_small_kernel` | 248 | 50.5 KiB | 2 |
| `gemv_kernel` | 136 | 8 KiB | 3 |

The task kernel is healthy at 7 waves/SIMD. The **lane kernel is not: 192
VGPRs caps it at two waves per SIMD**, and it accounts for 16.5% of decode
kernel time because the DSpark policy picks widths 1-2 often, which routes
through the lane schedule. That is now the highest-value occupancy target,
independent of the down projection.

## 17. Where the cycle actually goes

`rocprofv3 --kernel-trace` over the last 20 s of three decode requests
(71,235 dispatches, 7,570 ms of kernel time):

| kernel | time | share | dispatches |
| --- | ---: | ---: | ---: |
| `expert_group_task_kernel` | 1,822.6 ms | 24.1% | 3,552 |
| `split_gemv_kernel` (dense) | 1,754.0 ms | 23.2% | 13,919 |
| `expert_group_lane_kernel` | 1,245.8 ms | 16.5% | 2,424 |
| dense BF16 matmul | 1,071.4 ms | 14.2% | 3,136 |
| `hc_mix_small_kernel` | 338.0 ms | 4.5% | 5,206 |
| `router_bf16_route_kernel` | 294.9 ms | 3.9% | 2,964 |
| `matmul_bf16_vec8_batch_kernel` (DSpark) | 214.1 ms | 2.8% | 180 |
| `mul_mat_vec_q_moe` | 148.4 ms | 2.0% | 720 |
| `__amd_rocclr_copyBuffer` | 144.2 ms | 1.9% | 7,667 |
| `hc_expand_collapse_norm_kernel` | 84.8 ms | 1.1% | 5,026 |
| `expert_plan_kernel` | 12.4 ms | 0.2% | 2,988 |

Expert GEMMs together are 40.6%; dense and BF16 dense are 37.4%; the
hyper-connection kernels 5.6%; routing 3.9%; copies 1.9%. Planning, which the
Phase I report suspected, is 0.2% and can be ignored.

This is the whole cycle (draft plus verify), not a phase split: attributing
kernels to drafting versus verification needs a matched `--speculative off`
profile, which is the next measurement.

Raw trace: `benchmarks/data/dspark_kernel_trace.csv.gz` (31 MB CSV, 103,147
kernel dispatches, filtered to dspark/markov kernels).

## 18. What this changes

1. **Lane-kernel occupancy** (192 VGPR → 2 waves/SIMD): the clearest remaining
   kernel win, and it affects the widths DSpark chooses most.
2. **Down projection**: staging is not the cause (§15); the 15% deficit needs
   a different explanation, and 136-VGPR `gemv_kernel`-style occupancy
   pressure in the dense path suggests looking at wave-level scheduling.
3. **Drafter attribution**: one `--speculative off` profile, same window,
   subtract.

---

# Phase IV — production census and the shape effect

## 19. What production actually calls

`DS41_GEMM_STATS=1` (new, off by default) counts every routed-expert grouped
GEMM by columns, projection, weight type and expert sharing. Four decode
requests:

```
calls 13258   slots 285708   distinct-expert-share 100.0%
cols: {2: 3722, 3: 2016, 4: 4988, 5: 1018, 6: 1514}
types: {IQ1_M 7236, IQ2_XXS 4087, IQ2_XS 1935}
down 6629 / gate+up 6629
```

Three facts, all of which were previously inferred rather than measured:

1. **Every slot is a distinct expert** (100.0%). Cross-row expert reuse is not
   merely rare, it does not occur in this workload. That closes the question
   Phase I opened.

   *Scope of that figure, precisely.* Numerator: `slots` minus the number of
   slots whose plan entry is `kSkipSlot`, i.e. slots that joined a group with
   two or more members. Denominator: `slots`, summed over every grouped
   dispatch. Measured over 13,258 grouped GEMM calls issued by **four decode
   requests in one session** on this checkpoint. It does not cover the
   ungrouped single-token path (`w.n == 1`), prompt prefill, or other
   workloads, and four requests are not a general sampling of traffic.
2. **The checkpoint is not uniform IQ1_M.** Routed experts run through
   IQ1_M (55% of grouped calls), IQ2_XXS (31%) and IQ2_XS (15%). The harness
   tested only the first two; IQ2_XS is now included.
3. **Widths 2-6 all occur**, with four columns the most common, and the
   cols<=2 (lane) path taking 28% of calls — which matches the lane kernel's
   16.5% share of decode kernel time.

## 20. Down is behind for every type: it is the shape

With IQ2_XS added, 126 cases, zero mismatches:

| shape | IQ1_M | IQ2_XXS | IQ2_XS |
| --- | ---: | ---: | ---: |
| gate/up (G weights/s) | 775.4 | 757.3 | 733.4 |
| down (G weights/s) | 530.4 | 608.4 | 555.4 |

The three types land within 6% of each other on gate/up. The down deficit,
measured against each type's own gate/up figure, is:

| type | gate/up | down | deficit |
| --- | ---: | ---: | ---: |
| IQ1_M | 775.4 | 530.4 | **31.6%** |
| IQ2_XXS | 757.3 | 608.4 | **19.7%** |
| IQ2_XS | 733.4 | 555.4 | **24.3%** |

**Correction.** An earlier revision of this section said "12-15%". That
compared down against *another type's* down figure; the deficit that matters is
against the same type's gate/up, and it is 20-32%, not 12-15%.

The deficit is common to all three types, which supports a shape-dependent
cause (M=5120, K=2304, one input row per slot, nine reduction blocks), but its
magnitude varies by 12 percentage points between types, so a
quantization-dependent interaction is **not excluded**. Both facts stand: the
shape dominates, and the decoder contributes to how much.

## 21. Where this leaves the campaign

- Gate/up: at parity across types, ~775 G weights/s, near the exact-float
  limit for one column per expert. Nothing left that the harness can see.
- Down: a shape problem common to three types. The next experiments should
  change the *tiling*, not the decoder (e.g. two row tiles per block to halve
  activation re-reads, or a K-split with an LDS reduction).
- Lane kernel: 192 VGPRs and the cols<=2 path is 28% of calls; still the
  clearest occupancy target.
