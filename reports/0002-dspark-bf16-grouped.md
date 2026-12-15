# 0002 — BF16 grouped attention-output projection for the DSpark drafter

## 1. Summary

The 1214 DSpark drafter stores its grouped attention-output projection (`o_a`)
as BF16. Gufo's grouped MMQ dispatcher only has cases for quantized weight
types, so every drafter verification pass failed with
`ds41_mmq_grouped_vec_typed: unsupported type 30`. In the recorded V0.1 session
that produced 77,328 warnings and **zero** draft tokens over 1,065 speculation
rounds. A new `ds41_v41_matmul_bf16_batch` kernel plus a BF16 branch in
`layer_attention` makes the drafter usable: warm code decode rises from 19.75 to
34.06 tok/s with the whole DSpark stack in place, and greedy output is
byte-identical to the same binary with speculation disabled.

## 2. Problem statement

`ds41_dspark` runs the drafter over up to eight rows per step (one anchor plus up
to seven drafts). Its attention block ends with a grouped LoRA output
projection: eight groups of 1,024 rows, each group reading its own 4,096-float
slice of the 32,768-float attention output. The projection is per-token linear in
the drafter's checkpoint and is invoked once per verification batch.

When `o_a.type` is BF16, none of the three branches in `layer_attention`
handles it:

- the wide Q4_K dense-FP16 branch is gated on `st.o_a.type == DS41_TENSOR_Q4_K`;
- `gemv_type()` is false for BF16, so the chunked branch does not take the GEMV;
- the fallback is `ds41_mmq_grouped_vec_typed`, whose type switch has no BF16
  case, so it prints a warning and returns `-1`.

The projection therefore fails, the drafter stage returns `false`, and the
engine silently stops proposing drafts. Decode continues at the plain
autoregressive rate, which is why the symptom looked like "DSpark is enabled but
slow" rather than a hard error.

## 3. Original implementation

`runtime/v41_dspark.cpp`, `layer_attention`, before the patch:

```c
  /* Grouped LoRA output: group g maps head slice g of every row. */
  const uint32_t o_rows = DS41_N_OUT_GROUP * DS41_N_LORA_O;
  if (n > DS41_V41_GEMV_MAX_TOKENS && st.o_a.type == DS41_TENSOR_Q4_K &&
      DS41_N_LORA_O % 256 == 0 && kGroupDim % 256 == 0) {
    if (ds41_v41_dense_f16((int)st.o_a.type, st.o_a.p, s.o, s.oa, DS41_N_LORA_O,
                           n, kGroupDim, DS41_N_OUT_GROUP, 0))
      return false;
  } else {
    const bool gemv = gemv_type(st.o_a.type);
    const uint32_t chunk = gemv ? DS41_V41_GEMV_MAX_TOKENS : kRows;
    for (uint32_t r = 0; r < n; r += chunk) {
      const uint32_t m = std::min(chunk, n - r);
      const float* o = s.o + (uint64_t)r * kQDim;
      float* oa = s.oa + (uint64_t)r * o_rows;
      if (gemv ? ds41_v41_gemv((int)st.o_a.type, st.o_a.p, o, oa, o_rows,
                               kGroupDim, DS41_N_LORA_O, 0, m, kQDim, o_rows)
               : ds41_mmq_grouped_vec_typed((int)st.o_a.type, st.o_a.p, o, oa,
                                            DS41_N_LORA_O, (int)m, kGroupDim,
                                            DS41_N_OUT_GROUP, 0))
        return false;
    }
  }
```

The dispatcher it falls into, `kernels/rocm/mmq/ds41_mmq.hip.cpp`,
`ds41_mmq_grouped_vec_typed`:

```c
#define DS41_MMQ_TYPED_CASES(X) \
  X(GGML_TYPE_Q8_0)             \
  X(GGML_TYPE_Q5_K)             \
  X(GGML_TYPE_Q6_K)             \
  X(GGML_TYPE_IQ1_S)            \
  X(GGML_TYPE_IQ1_M)            \
  X(GGML_TYPE_IQ2_XXS)          \
  X(GGML_TYPE_IQ2_XS)           \
  X(GGML_TYPE_IQ2_S)            \
  X(GGML_TYPE_IQ3_XXS)          \
  X(GGML_TYPE_IQ3_S)            \
  X(GGML_TYPE_IQ4_NL)           \
  X(GGML_TYPE_Q2_K)             \
  X(GGML_TYPE_Q4_K)             \
  X(GGML_TYPE_MXFP4)

extern "C" int ds41_mmq_grouped_vec_typed(int type, const void* W, const float* X,
                                          float* out, int M, int N, int K,
                                          int groups, hipStream_t stream) {
  if (groups <= 0) return -1;
  switch ((ggml_type)type) {
#define DS41_CASE(T)                                                                     \
  case T:                                                                                \
    return ds41_mmq_dense_vec_impl<T>("ds41_mmq_grouped_vec_typed", W, X, out, M, N, K, \
                                      stream, groups);
    DS41_MMQ_TYPED_CASES(DS41_CASE)
#undef DS41_CASE
    default:
      fprintf(stderr, "ds41_mmq_grouped_vec_typed: unsupported type %d\n", type);
      return -1;
  }
}
```

## 4. Evidence of the bottleneck

### 4.1 The warnings

`artifacts/v0.1/deepriver-baseline.log` contains exactly 77,328 lines of:

```
ds41_mmq_grouped_vec_typed: unsupported type 30
```

They are interleaved with the request log and are written to stderr without a
timestamp, for example around the first measured request:

```
2026-12-15 00:03:20 [INFO] [ds41] expert cache interval: 94.6% route hits, 21.42 MiB read/token (68.3% prefetched), 6.67 ms host wait/token (1.07 routes, 5.17 reads), 87.91 GiB allocated, 468 tokens
2026-12-15 00:03:20 [INFO] [cache] schema=component-cache-v1 event=retention action=0 reason=0 tokens=468 purpose=2 rank=3 unique_bytes_freed=0 ledger_bytes=3870115742
ds41_mmq_grouped_vec_typed: unsupported type 30
ds41_mmq_grouped_vec_typed: unsupported type 30
ds41_mmq_grouped_vec_typed: unsupported type 30
ds41_mmq_grouped_vec_typed: unsupported type 30
```

`type 30` is `GGML_TYPE_BF16` in the ggml type enum; it is the type of the
checkpoint's `o_a` tensor.

### 4.2 The drafts

Every completed request in that log carries `draft_accepted=0 draft_proposed=0
draft_rounds=0`, including requests that generated hundreds of tokens:

```
2026-12-15 00:12:20 [INFO] [http] request=r302 event=completed method=POST path=/v1/chat/completions status=200 duration_ms=24785.1 outcome=completed prompt_tokens=66025 prefill_tokens=6066 generated_tokens=440 finish=stop cache=memory cached_tokens=59959 cache_restore_ms=0.0 queue_depth=1 resident_at_admission=1 queue_ms=14.6 shared_prefix_wait_ms=0.0 ttft_ms=9662.7 prefill_tps=629.3 decode_tps=29.1 batch_width=1 plan=serial-c1 draft_accepted=0 draft_proposed=0 draft_rounds=41 cache_schema=component-cache-v1 cache_reuse=live cache_captures=3 cache_captured_capacity_bytes=45613056 cache_global_ledger_bytes=3878204700 lookup_accepted=269 lookup_proposed=281 ...
```

`draft_rounds=41` with `draft_proposed=0` is the signature of a drafter that is
being *invoked* and returning nothing. The prompt-lookup counter
(`lookup_accepted=269 lookup_proposed=281`) shows that the only speculative
mechanism still working was the n-gram prompt lookup, which is not DSpark.

The server-side metrics agree. From `artifacts/v0.1/metrics-after.txt`:

```
llamacpp:spec_decode_num_drafts_total 1065
llamacpp:spec_decode_num_draft_tokens_total 0
llamacpp:spec_decode_num_accepted_tokens_total 0
```

### 4.3 The consequence

With no drafts the decode path is one forward pass per token. The same metrics
file reports:

```
llamacpp:predicted_tokens_seconds 19.023206075897654
```

and `artifacts/v0.1/stats-after.txt` summarises the session as `decode 15.4 tok/s`
with `inter-token 64.9 ms`.

## 5. Root-cause analysis

**Why the dispatcher has no BF16 case.** `ds41_mmq_dense_vec_impl<T>` is a
`mul_mat_vec_q`-style kernel: it takes a quantized weight block, dequantizes it
into registers, and multiplies by an activation that has already been quantized
to Q8_1 (`ncols_x`, `stride_row_x`, channel strides are all expressed in the
quantized block geometry, and the case list is exactly the block-quant types the
SWAR dequantizers cover). BF16 is not a block-quantized type: it has no per-block
scales and no dequantizer, so adding it to that switch would mean writing a
second kernel body behind the same signature. The existing BF16
readers in `ds41_v41.hip.cpp` (`ds41_v41_matmul_bf16`) are a different family:
one wave per weight row, eight BF16 values decoded per 16-byte load, FP32
accumulation, warp-shuffle reduction.

**Why not call the BF16 reader once per token.** That is what the generic
fallback still does for any type without a dedicated kernel, and it is correct.
But the grouped projection is `8 groups × 1,024 rows × 4,096 K` = 33.6 M BF16
weights = 64 MiB, so one call per drafted row re-reads those 64 MiB eight times
per verification step. The projection is exactly the shape where one weight read
should serve all rows of the batch.

**Why it was not simply a missing `else if`.** Both the shape and the layout
differ from the single-token reader:

- weights are `[group][lora][kGroupDim]` — row `r` belongs to group `r / 1024`;
- the input is `[token][group][kGroupDim]` — the slice for row `r` of token `t`
  starts at `(t * groups + group) * kGroupDim` floats, i.e. the token stride is
  `kQDim = 32,768` floats, not `kGroupDim = 4,096`;
- the output is `[token][group][lora]`, so the token stride is
  `o_rows = 8 × 1,024 = 8,192` floats.

## 6. Technical solution

A batched kernel in the existing BF16 family, plus a dispatch branch:

```c
template <int kTokens>
__global__ void matmul_bf16_vec8_batch_kernel(const uint16_t* w,
                                              const float* x, float* out,
                                              uint32_t rows, uint32_t k,
                                              uint32_t n, uint32_t groups,
                                              uint32_t m) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t group = row / m;  // weight rows [group][m][k]
  const uint4* r = reinterpret_cast<const uint4*>(w + (uint64_t)row * k);
  float acc[kTokens] = {};
#pragma unroll 4
  for (uint32_t i = lane; i < k / 8; i += warpSize) {
    const uint4 packed = r[i];
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float wv[8];
#pragma unroll
    for (uint32_t e = 0; e < 4; e++) {
      wv[2 * e] = __uint_as_float(words[e] << 16);
      wv[2 * e + 1] = __uint_as_float(words[e] & 0xffff0000u);
    }
#pragma unroll
    for (int t = 0; t < kTokens; t++) {
      if (t >= (int)n)
        continue;
      const float4* xt = reinterpret_cast<const float4*>(
          x + ((uint64_t)t * groups + group) * k);
      acc[t] = bf16_dot8_fma(acc[t], wv, xt[2 * i], xt[2 * i + 1]);
    }
  }
  ...
```

and the entry point, which repeats the single-token reader's guards:

```c
extern "C" int ds41_v41_matmul_bf16_batch(const uint16_t* w, const float* x,
                                          float* out, uint32_t rows,
                                          uint32_t k, uint32_t n,
                                          uint32_t groups, uint32_t m) {
  if (!w || !x || !out || rows == 0 || k == 0 || k % 256 != 0 || n == 0 ||
      n > 8 || groups == 0 || m == 0 || rows != groups * m ||
      (uintptr_t)w % 16 != 0 || (uintptr_t)x % 16 != 0)
    return 1;
  const uint32_t rows_per_block = kThreads / 32;
  const dim3 grid((rows + rows_per_block - 1) / rows_per_block);
  matmul_bf16_vec8_batch_kernel<8>
      <<<grid, kThreads>>>(w, x, out, rows, k, n, groups, m);
  return launch_ok("bf16 batch matmul");
}
```

The dispatch becomes:

```c
  const uint32_t o_rows = DS41_N_OUT_GROUP * DS41_N_LORA_O;
  if (st.o_a.type == DS41_TENSOR_BF16) {
    /* x is [token][group][kGroupDim] and out is [token][group][lora]; the
     * drafter's o_a weight rows are [group][lora][kGroupDim]. Keep the
     * group's slice of each token's input, not one 4096-float stride. */
    const auto* w = static_cast<const uint16_t*>(st.o_a.p);
    constexpr uint32_t kBatchRows = 8;
    for (uint32_t r = 0; r < n; r += kBatchRows) {
      const uint32_t chunk = std::min(kBatchRows, n - r);
      if (ds41_v41_matmul_bf16_batch(
              w, s.o + (uint64_t)r * kQDim,
              s.oa + (uint64_t)r * o_rows, o_rows, kGroupDim, chunk,
              DS41_N_OUT_GROUP, DS41_N_LORA_O) != 0)
        return false;
    }
  } else if (n > DS41_V41_GEMV_MAX_TOKENS && ...
```

### The group-stride bug in the first version

The first attempt passed the base pointer for the chunk and let the kernel index
the token slice with the *K* stride it already had:

```c
      /* WRONG: kGroupDim is the K extent of one group, not the token stride. */
      const float4* xt = reinterpret_cast<const float4*>(x + (uint64_t)t * k);
```

With `k == kGroupDim == 4,096` this makes token `t` read floats
`[t*4096, t*4096+4096)` of the base pointer — group `t` of the chunk's first
token (group `t` of token 0 for the first chunk), not group `g` of token `t`.
For the eight-row verification batch, rows 1..7 of the projection were computed
from one token's attention output and from the wrong group, so every drafted row
after the anchor was scored against another row's activations. It is not a crash
and not a small numeric difference — it is a plausible-but-wrong verification
signal, which is exactly the failure mode a speed benchmark cannot detect: the
drafter still produced tokens, and acceptance would simply have been measured
against the wrong rows.

The fix is the `((uint64_t)t * groups + group) * k` stride in the listing above,
i.e. `t * kQDim` (32,768 floats) between tokens and `group * kGroupDim` between
groups. The defect was found by the end-to-end greedy-equality check described
in section 8 before any campaign was recorded; **no measurement from the buggy
revision exists** in `benchmarks/` or `artifacts/`.

Alternatives rejected:

- **Add BF16 to `DS41_MMQ_TYPED_CASES`.** The `ds41_mmq_dense_vec_impl`
  template cannot be instantiated for a non-block-quant type without a second
  body; the name would then lie about what it does.
- **Widen the BF16 weights to FP32 at load.** See `negative-results.md`.
- **Split the batch into per-token single-token launches.** Correct, but reads
  the 64 MiB projection once per token; that was the design this kernel exists
  to avoid.
- **Use the FP16 matrix-core path (`ds41_v41_dense_f16`) via a BF16→FP16
  conversion.** It would need an extra 64 MiB conversion buffer, would change
  the per-token summation order (tensor-core K-blocking), and would break the
  byte-equality argument in section 8.

## 7. Implemented changes

| File | Change |
| --- | --- |
| `kernels/rocm/ds41_v41.h` | declares `ds41_v41_matmul_bf16_batch` with the row-invariance contract in the comment |
| `kernels/rocm/ds41_v41.hip.cpp` | adds `matmul_bf16_vec8_batch_kernel<kTokens>` and `ds41_v41_matmul_bf16_batch`; reuses `bf16_dot8_fma` unchanged |
| `runtime/v41_dspark.cpp` | `layer_attention`: BF16 branch before the Q4_K dense branch; comment records why the MMQ path cannot serve BF16 |

The kernel keeps the single-token reader's structure exactly: same 16-byte
weight loads, same `wv[8]` reconstruction (`words[e] << 16` and
`words[e] & 0xffff0000u`), same `bf16_dot8_fma` order, same `#pragma unroll 4`
over `k/8` tiles with `lane` stride, same `__shfl_xor` reduction from
`warpSize/2` down to 1, same `lane == 0` write. Only the number of accumulators
changes.

## 8. Numerical correctness considerations

- **One accumulator per token, same order per token.** Token `t`'s sum is
  accumulated over the same K tiles in the same sequence as a single-token
  launch, because the loop over `i` and the eight `fmaf` calls inside
  `bf16_dot8_fma` are identical. The batch kernel therefore produces the same
  bits as eight single-token launches, which is what makes batched verification
  equivalent to per-token verification.
- **No FP32 expansion anywhere.** Weights stay BF16 in memory and are widened
  per element with `__uint_as_float(x << 16)`, an exact operation (BF16 → FP32
  is lossless). Activations are FP32 throughout. There is no FP16 intermediate.
- **BF16 vs FP16 in the Q4 path is not involved here**, but note the two patches
  are often described together: 0004 changes how `markov_w2` is quantized, 0002
  changes which kernel computes `o_a`. Neither changes arithmetic of the other.
- **What could break.** A different `groups`/`m` combination is rejected by the
  `rows != groups * m` guard rather than mis-indexed. `k % 256 != 0` is rejected
  because the entry point keeps the family's 256-float contract (the loop itself
  needs only `k % 8 == 0`). `n > 8` is rejected and the caller chunks. An
  unaligned `x` or `w` is rejected, so the `float4`/`uint4` loads cannot fault.
- **End-to-end verification.** With speculation on, greedy output for the code,
  prose and reasoning prompts is byte-identical to the same binary with
  `--speculative off` (section 9). That is the property that would have failed
  under the stride bug.

## 9. Regression tests performed

Correctness (recorded under `artifacts/v0.2/`):

```sh
# speculation on, greedy
curl -sS http://127.0.0.1:8091/v1/chat/completions -d @code.json   > artifacts/v0.2/dspark-greedy-correct.json
# same binary, speculation off, greedy
curl -sS http://127.0.0.1:8091/v1/chat/completions -d @code-nodspark.json > artifacts/v0.2/nodspark-greedy.json
python3 - <<'EOF'
import json
a=json.load(open("artifacts/v0.2/dspark-greedy-correct.json"))
b=json.load(open("artifacts/v0.2/nodspark-greedy.json"))
for k in a:
    print(k, a[k]["content"] == b[k]["content"])
EOF
```

Observed: `code True`, `prose True`, `reasoning True` — 524, 705 and 24
characters respectively, identical strings.

The same comparison with sampling (temperature 0.8, seed 42) produces different
text (`sample_code False`, `sample_prose False`, `sample_reasoning False`), which
is expected: the RNG streams differ under speculation. That is a documented
limitation, not a correctness claim.

Kernel-level guard: `kernels/rocm/mmq/ds41_mmq.hip.cpp` is untouched, so no
quantized type lost a case. The type-30 warning path still exists for a genuinely
unsupported type; it is simply no longer reached for `o_a`.

## 10. Benchmark methodology

`benchmarks/campaign.py --tag … --phase decode`: three fixed greedy prompts
(code, prose, reasoning), 2 warm-up runs discarded, 6 measured runs of 128
generated tokens each, temperature 0, thinking disabled. DSpark on and off are
separate server starts with the same binary and the same `--expert-cache-bytes`
policy; only `--speculative` changes. Medians are computed by the campaign
script from the measured records, never hand-entered.

## 11. Before/after measurements

Warm decode, tokens/s (median of 6, min–max in parentheses):

| workload | V0.1 baseline | V0.2 no DSpark | V0.2 DSpark |
| --- | --- | --- | --- |
| code | 19.07 (16.997–19.157) | 19.75 (19.559–20.062) | 34.06 (28.115–34.146) |
| prose | 18.96 (18.858–19.198) | 19.69 (19.481–19.779) | 21.62 (21.077–21.765) |
| reasoning | 18.58 (18.516–18.669) | 19.42 (19.347–19.538) | 31.65 (30.916–31.823) |

Draft acceptance (greedy): code 89–96 %, reasoning 79–87 %, prose 44–61 %.

Drafts per 128-token answer, from `benchmarks/data/index.csv`
(`v0.2-dspark-on-warm`): code 97–115 proposed / 93–100 accepted; prose 99–109 /
60–67; reasoning 107–118 / 92–94.

The V0.1 column is not a measurement of this patch's absence with a working
drafter — it is the baseline with the drafter failing. The 19.07 → 19.75 step
between V0.1 and "V0.2 no DSpark" is not attributable to 0002: those are separate
builds with different expert-cache states. **The split between 0002 and 0004 is
not isolated**; both are required for the DSpark column, and no per-patch share
is claimed. A campaign with 0002 and without 0004, or the reverse, was **not
measured**.

## 12. Raw supporting evidence

- `artifacts/v0.1/deepriver-baseline.log` — 77,328 `unsupported type 30` lines
  (first at line 33, last at line 79,577) and `draft_proposed=0` on every request.
- `artifacts/v0.1/metrics-after.txt` — `spec_decode_num_drafts_total 1065`,
  `spec_decode_num_draft_tokens_total 0`,
  `spec_decode_num_accepted_tokens_total 0`.
- `artifacts/v0.1/stats-after.txt` — `decode 15.4 tok/s`, `inter-token 64.9 ms`.
- `artifacts/v0.2/dspark-greedy-correct.json`, `artifacts/v0.2/nodspark-greedy.json`
  — byte-equal `content`.
- `artifacts/v0.2/dspark-sampled.json`, `artifacts/v0.2/nodspark-sampled.json` —
  the sampled counterparts that differ.
- `benchmarks/data/20261215-032046-v0.2-dspark-on-warm.json` and
  `20261215-031146-v0.2-dspark-off-warm.json` — the raw campaigns behind the
  table; `benchmarks/data/index.csv` flattens them.
- `artifacts/v0.2/dspark-server.log` — a post-patch request with
  `draft_proposed=56 draft_accepted=46 acceptance_pct=82.1` (the same lines are
  in `logs/deepriver-20261215-022312.log`, the run the copy was taken from):

```
2026-12-15 02:25:10 [INFO] [http] request=r2 event=completed method=POST path=/v1/chat/completions status=200 duration_ms=3769.6 outcome=completed prompt_tokens=41 prefill_tokens=3 generated_tokens=64 finish=length cache=disk cached_tokens=38 cache_restore_ms=14.3 queue_depth=1 resident_at_admission=1 queue_ms=17.4 shared_prefix_wait_ms=0.0 ttft_ms=175.9 prefill_tps=19.0 decode_tps=17.8 batch_width=1 plan=serial-c1 draft_accepted=46 draft_proposed=56 draft_rounds=13 cache_schema=component-cache-v1 cache_reuse=disk cache_captures=2 cache_captured_capacity_bytes=26214400 cache_global_ledger_bytes=3887543322 acceptance_pct=82.1 cache_snapshot_bytes=23706116 rss_mib=95778 host_available_mib=3563
```

## 13. Known limitations

- The kernel is limited to `n <= 8` and to `k % 256 == 0`; larger batches are
  chunked by the caller at a cost of one extra weight read per chunk.
- `kTokens` is fixed at 8, so a 1–7 row batch still allocates eight
  accumulators per thread and executes the `t >= n` branch; the wasted
  arithmetic is one predicate per token per K tile.
- The acceptance numbers are greedy-only and text-dependent: prose acceptance
  (44–61 %) makes DSpark a 1.1× win there, not a 1.7× win. The engine does not
  adapt draft depth to acceptance (`draft_limit=7` is fixed).
- Sampled decoding under speculation is not proven distributionally equivalent.
- Only the grouped `o_a` needed a new kernel; `q_b`, `kv` and `o_b` are dense
  row-major projections served by `lin()`/`lin_rows()`, which already handle
  BF16 through `ds41_v41_linear`.

## 14. Remaining opportunities

- Template `kTokens` on the actual batch size (specialise 1/2/4/8) so small
  batches do not carry eight accumulators.
- Consider a `groups * m` rows-per-block variant that loads the group slice once
  into shared memory and serves all 1,024 rows of the group from it; the current
  kernel re-reads the token slice per row, which is the remaining redundancy.
- Measure acceptance-sensitive draft depth (`draft_limit`) on prose, where
  acceptance is lowest.
- An A/B of 0002 alone would isolate its share of the DSpark gain; that campaign
  was not run.

## 15. Related commit and patch

- Commit `4429a13cd68892afa4302b617d25d35fe503657d`
  (`Support BF16 DSpark grouped attention output projection`).
- Patch `patches/0002-dspark-bf16-grouped-projection.patch`.
- Upstream base: Gufo `adb90a3618869d27ec94d10908324d899527f7b2`.
