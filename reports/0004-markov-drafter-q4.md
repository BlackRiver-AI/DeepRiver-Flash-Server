# 0004 — Markov drafter W2 from BF16 source

## 1. Summary

The DSpark drafter's Markov table `markov_w2` is `[256, 129280]` in the 1214
checkpoint and is stored in BF16. The loader's Q4 quantizer accepted only F16
sources, and its kernel reinterpreted a `uint16_t*` as `_Float16*`. The tensor
therefore never entered the Q4 path: it was copied raw (66.2 MB of BF16) and both
`fast_head` and the Q4 Markov rerank were disabled. Patching the predicate and
templating the quantizer on the source type gives an 18.6 MB MALL-resident table
from the BF16 bytes, and the drafter's resident figure drops from 8.09 GiB to
8.05 GiB in the load log.

## 2. Problem statement

The Markov rerank is the drafter's scoring stage. It needs, for each proposed
row, an approximate score over the entire 129,280-token vocabulary and then an
exact re-score of the top 128 candidates. The approximation is a symmetric 4-bit
quantization of `markov_w2`, held in `markov_w2_qs` / `markov_w2_scales`.

`ds41_dspark_upload` decides which tensors take that path with a predicate that
names F16 explicitly:

```c
  const auto q4_w2 = [m](const ds41_dspark_source& src) {
    return src.dst == &m->markov_w2 && src.src->type == DS41_TENSOR_F16 &&
           src.dst->k == DS41_DSPARK_MARKOV_RANK &&
           src.dst->rows == DS41_N_VOCAB;
  };
```

For a BF16 source the predicate is false, and the second predicate (`widen`,
which turns F16 into F32) is *also* false because it too tests
`src.src->type == DS41_TENSOR_F16`. The tensor falls through to the raw-copy
branch:

```c
    } else {
      for (uint64_t done = 0; ok && done < t->bytes; done += kChunk) {
        const uint64_t bytes = std::min(kChunk, t->bytes - done);
        ok = gufo::platform::ReadFileAt(fd, staging, bytes, at + done) ==
                 bytes &&
             hipMemcpy(out + done, staging, bytes, hipMemcpyHostToDevice) ==
                 hipSuccess;
      }
    }
```

so `markov_w2_qs` stays `nullptr`. Three consumers then change behaviour:

```c
  const bool fast_head = m->draft_head != nullptr && m->markov_w2_qs != nullptr;
```

```c
  const bool q4_markov =
      m->markov_w2_qs != nullptr && m->markov_w2_scales != nullptr;
  const bool fused = !q4_markov && m->markov_w2.type == DS41_TENSOR_F16 && ...
```

With `markov_w2_qs == nullptr`:

- the draft head falls back from the pre-quantized Q2S64 head
  (`ds41_v41_gemv_q2s64` / `ds41_v41_dense_f16_q2s64`) to
  `ds41_decoder_output_head` in 8-row chunks;
- the Q4 screen (`ds41_v41_markov_q4_screen_batch`) and rerank
  (`ds41_v41_markov_q4_rerank`) are skipped;
- even the fused FP16 Markov path is skipped, because `markov_w2.type` is BF16,
  not F16.

The fallback for the last two is the generic branch at the end of the loop:

```c
        else
          ok = lin(m->markov_w2, sc.markov_x, sc.bias, 1) &&
               (j.stochastic
                    ? ds41_v41_propose_top8(
                          row, sc.bias, DS41_N_VOCAB, sc.candidate_ids,
                          sc.candidate_logits, sc.draws + at, j.temperature,
                          sc.proposals + at, job_tokens + i + 1)
                    : ds41_v41_argmax_bias(row, sc.bias, DS41_N_VOCAB,
                                           job_tokens, i + 1)) == 0;
```

i.e. a full-vocabulary GEMV over the 66.2 MB BF16 table plus a full-vocabulary
argmax, per draft row, instead of an 18.6 MB Q4 screen followed by an exact
re-score of 128 candidates.

The drafter still produces drafts (once 0002 is applied); it produces them with
the slow head and a non-vectorized Markov stage, and it holds 66.2 MB instead of
18.6 MB.

## 3. Original implementation

`kernels/rocm/ds41_gemv.hip.cpp`, `quantize_markov_q4_kernel`, before the patch:

```c
__global__ void __launch_bounds__(256)
    quantize_markov_q4_kernel(const _Float16* __restrict__ w2,
                              uint32_t* __restrict__ dst_qs,
                              uint16_t* __restrict__ dst_scales,
                              uint32_t vocab) {
  ...
  const uint4 packed =
      reinterpret_cast<const uint4*>(w2 + (uint64_t)row * 256)[lane];
  const _Float16* h = reinterpret_cast<const _Float16*>(&packed);
  float v[8];
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    v[e] = (float)h[e];
    amax = fmaxf(amax, fabsf(v[e]));
  }
```

and the entry point:

```c
extern "C" int ds41_v41_quantize_markov_q4(const uint16_t* w2_f16,
                                           uint32_t* dst_qs,
                                           uint16_t* dst_scales,
                                           uint32_t vocab) {
  if (!w2_f16 || !dst_qs || !dst_scales || vocab == 0)
    return 1;
  quantize_markov_q4_kernel<<<(vocab + 7) / 8, 256>>>(
      reinterpret_cast<const _Float16*>(w2_f16), dst_qs, dst_scales, vocab);
```

## 4. Evidence of the bottleneck

**Residency.** The drafter load line changes with the patch. Before
(`logs/deepriver-20261215-022312.log` line 11):

```
2026-12-15 02:23:24 [INFO] [ds41] DSpark drafter /opt/deepriver/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1214-DSpark.gguf: 8.09 GiB resident
```

After (`logs/deepriver-20261215-023407.log` line 11):

```
2026-12-15 02:34:18 [INFO] [ds41] DSpark drafter /opt/deepriver/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1214-DSpark.gguf: 8.05 GiB resident
```

The log prints two decimals, so 8.09 → 8.05 GiB is a rounded 0.04 GiB ≈ 43 MB
reduction; the arithmetic in the source says the table goes from
`129,280 × 256 × 2 B = 66,191,360 B` (66.2 MB) to
`129,280 × 144 B = 18,616,320 B` (18.6 MB), a 47.6 MB difference. The two agree
within the log's rounding.

**The missing paths are visible in the code, not in a counter.** The engine does
not log which of `fast_head`, `q4_markov` or `fused` was taken, so the *effect on
decode rate of 0004 alone* is **not measured**. What is measurable is that the
predicate change is the only way `markov_w2_qs` can be non-null for a BF16
checkpoint: `ds41_dspark_upload` sets it in exactly one place, inside the
`q4_w2` branch.

**The quantizer's own arithmetic was already correct for what it was given.**
For an F16 source the pre-patch kernel is exact: `(float)h[e]` is the same
conversion the rest of the F16 path uses. The defect is the type predicate, not
the dequantization.

**What the pre-0004 build already did.** The same log that shows `8.09 GiB
resident` also shows drafts being produced and accepted — so 0002 alone is enough
for speculation to work, and 0004 changes *which path* the Markov stage and the
draft head take, not whether drafts exist:

```
2026-12-15 02:25:10 [INFO] [http] request=r2 event=completed ... draft_accepted=46 draft_proposed=56 draft_rounds=13 ... acceptance_pct=82.1 ...
```

That request is one sample, not a campaign, and the acceptance is in the same
range as the post-0004 numbers (89–96 % on code). The records therefore cannot
show a 0004 acceptance delta, and this report does not claim one.

## 5. Root-cause analysis

**Why the quantizer was F16-only.** It was written for a drafter whose Markov
tables are F16 (the same drafter family stores `markov_w1` as F16). The public
entry point even takes `uint16_t*` and casts to `_Float16*` — a signature that
*lost* the type rather than carrying it, so a caller with BF16 bits could compile
and would silently pass garbage.

**Why the loader predicate was F16-only.** It duplicates the shape guard
(`k == DS41_DSPARK_MARKOV_RANK`, `rows == DS41_N_VOCAB`) and adds a source-type
test. The type test is not a shape property: the destination layout
(4-bit codes + per-4-lane FP16 scales) is independent of whether the source was
F16 or BF16. Coupling them meant the 1214 checkpoint's BF16 source disabled the
Q4 path entirely, which in turn disabled the fast head — a chain of silent
fallbacks from one wrong predicate.

**What BF16 → FP32 conversion costs and why it is exact.** BF16 has the same
8-bit exponent as FP32 and a 7-bit significand. Widening is
`__uint_as_float((uint32_t)h << 16)`: the exponent and high significand bits land
in place and the low 16 significand bits are zero. It is lossless, which is why
the quantizer's `amax` and the per-lane scale are computed from exactly the same
values a hypothetical FP32 table would produce.

## 6. Technical solution

Template the kernel on the source type, convert accordingly, and carry the type
through the API:

```c
template <bool kBF16>
__global__ void __launch_bounds__(256)
    quantize_markov_q4_kernel(const uint16_t* __restrict__ w2,
                              uint32_t* __restrict__ dst_qs,
                              uint16_t* __restrict__ dst_scales,
                              uint32_t vocab) {
  ...
  const uint4 packed =
      reinterpret_cast<const uint4*>(w2 + (uint64_t)row * 256)[lane];
  const uint16_t* h = reinterpret_cast<const uint16_t*>(&packed);
  float v[8];
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    v[e] = kBF16 ? __uint_as_float((uint32_t)h[e] << 16)
                 : (float)reinterpret_cast<const _Float16*>(&packed)[e];
    amax = fmaxf(amax, fabsf(v[e]));
  }
```

```c
extern "C" int ds41_v41_quantize_markov_q4(const uint16_t* w2,
                                           uint32_t* dst_qs,
                                           uint16_t* dst_scales,
                                           uint32_t vocab, int bf16) {
  if (!w2 || !dst_qs || !dst_scales || vocab == 0)
    return 1;
  if (bf16)
    quantize_markov_q4_kernel<true><<<(vocab + 7) / 8, 256>>>(
        w2, dst_qs, dst_scales, vocab);
  else
    quantize_markov_q4_kernel<false><<<(vocab + 7) / 8, 256>>>(
        w2, dst_qs, dst_scales, vocab);
```

and widen both predicates:

```c
  const auto q4_w2 = [m](const ds41_dspark_source& src) {
    return src.dst == &m->markov_w2 &&
           (src.src->type == DS41_TENSOR_F16 ||
            src.src->type == DS41_TENSOR_BF16) &&
           src.dst->k == DS41_DSPARK_MARKOV_RANK &&
           src.dst->rows == DS41_N_VOCAB;
  };
```

`model_data.cpp`'s `dspark_resident_bytes` mirrors the same predicate so the
placement plan and the actual allocation agree; without that, the budget would
reserve 66.2 MB while the uploader needed 18.6 MB (or the reverse after a partial
edit). The call site passes the type:

```c
             ds41_v41_quantize_markov_q4(
                 static_cast<const uint16_t*>(tmp_dev), qs + (uint64_t)r0 * 32,
                 sc_out + (uint64_t)r0 * 8, rows,
                 t->type == DS41_TENSOR_BF16) == 0 &&
```

Alternatives rejected:

- **Widen the BF16 table to FP32 at load and keep an FP32 Markov path.**
  Rejected on memory and bandwidth; see `negative-results.md`.
- **Keep the tensor F16 and requantize the checkpoint.** Rejected: the checkpoint
  is pinned and immutable; the loader may not rewrite model bytes.
- **Detect the type from the value range.** Rejected: BF16 and F16 bit patterns
  overlap; a heuristic would silently corrupt some rows.
- **Quantize to Q8 instead of Q4 to avoid the rerank.** Rejected: 18.6 MB fits
  gfx1151's 32 MiB MALL, which is the property that makes the screen cheap; Q8
  would be 37 MB and would not stay resident.

## 7. Implemented changes

| File | Change |
| --- | --- |
| `kernels/rocm/ds41_gemv.hip.cpp` | `quantize_markov_q4_kernel` templated on `kBF16`, takes `const uint16_t*`; `ds41_v41_quantize_markov_q4` gains an `int bf16` parameter and dispatches two instantiations |
| `kernels/rocm/ds41_v41.h` | declaration updated (`w2_f16` → `w2`, `int bf16`) |
| `runtime/model_data.cpp` | `dspark_resident_bytes`: `q4_w2` accepts `DS41_TENSOR_BF16` |
| `runtime/v41_dspark.cpp` | `ds41_dspark_upload`: `q4_w2` accepts `DS41_TENSOR_BF16`; the quantizer call passes `t->type == DS41_TENSOR_BF16` |
| `tests/mmq_typed_test.cpp` | the existing call is updated to the new signature (`…, M, 0`) |

The row-chunked upload is unchanged: 32,768 rows (16.8 MB of BF16) staged into
pinned memory, copied to a temporary device buffer, quantized in place into
`qs + r0*32` and `sc_out + r0*8`:

```c
      constexpr uint32_t kRowChunk = 32768;
      constexpr uint64_t kRowBytes = DS41_DSPARK_MARKOV_RANK * sizeof(uint16_t);
```

## 8. Numerical correctness considerations

- **The quantizer arithmetic is unchanged for F16.** `kBF16 == false` uses the
  same `_Float16` load and `(float)` conversion as before; only the declaration
  of the parameter changed. Existing F16 drafters produce bit-identical Q4 bytes.
- **BF16 conversion is exact.** `__uint_as_float(h << 16)` cannot round. The
  values fed to `amax`, to `rintf(v * inv)` and to the clamp are the exact FP32
  values of the BF16 source.
- **Rounding and clamping are untouched**: one FP16 scale per 4 lanes
  (`amax * (1/7)`), `rintf`, clamp to `[-7, 7]`, code `qi + 8` in `[1, 15]`, two
  nibbles per byte. The 4-bit codes are a *different* approximation than before
  (before, there was no approximation at all — the table stayed BF16), so this is
  a deliberate quality/bandwidth trade, not a bit-identical change.
- **What the trade costs.** The rerank's approximate scores now come from a 4-bit
  quantization instead of exact BF16. The design compensates by re-scoring the
  top 128 candidates with the exact weights
  (`ds41_v41_markov_q4_rerank(... exact_w)`), so the final ordering of the
  surviving candidates is exact; only the screening of the other 129,152 rows is
  approximate. This is the same contract the F16 path already had.
- **What could break.** A BF16 tensor of a different shape is still rejected by
  the `k`/`rows` guard. A caller that passes `bf16=1` for F16 data would produce
  wrong scales, but the only caller derives the flag from `t->type`. The
  `mmq_typed_test` covers the F16 instantiation; there is **no unit test for the
  BF16 instantiation** — it is covered only end to end by the greedy campaign.
- **Greedy equality** with speculation disabled holds after this patch
  (`artifacts/v0.2/dspark-greedy-correct.json` vs `nodspark-greedy.json`,
  identical `content` for all three prompts), which is the strongest available
  check that the rerank is at least self-consistent.

## 9. Regression tests performed

- `tests/mmq_typed_test.cpp` (updated): builds a synthetic drafter, quantizes
  W2 to Q4, and checks the screen/rerank contract against an exact GEMV. Runs as
  part of the extension's GPU test target; the call is now
  `ds41_v41_quantize_markov_q4(dw2, d_qs, d_sc, M, 0)`.
- Load-time residency: the `DSpark drafter … GiB resident` line is the
  regression signal for the Q4 path being taken (8.05 GiB with the patch,
  8.09 GiB without, on the same checkpoint).
- End-to-end: DSpark acceptance measured in the same campaigns as 0002 (code
  89–96 %, reasoning 79–87 %, prose 44–61 %) and greedy equality against
  no-speculation. **No campaign with 0002 but without 0004 exists**, so the
  acceptance delta attributable to 0004 is not isolated.
- The BF16 kernel instantiation is exercised by every load (the 1214 drafter is
  BF16), so a compile or launch failure would surface immediately; a numerical
  mismatch would not.

## 10. Benchmark methodology

Same protocol as 0002 (`benchmarks/campaign.py`, 2 warm-ups, 6 measured runs,
128 tokens, greedy). The 0004-specific measurements are (a) the drafter's
resident bytes printed once at load, and (b) acceptance percentage from
`usage.draft_tokens` / `usage.draft_tokens_accepted`. Both are direct engine
outputs, not derived.

## 11. Before/after measurements

| quantity | before 0004 (F16-only predicate) | after 0004 | source |
| --- | --- | --- | --- |
| `markov_w2` residency | 66,191,360 B (66.2 MB) BF16 | 18,616,320 B (18.6 MB) Q4 | code arithmetic |
| drafter `…resident` log | 8.09 GiB | 8.05 GiB | load lines quoted above |
| `fast_head` (Q2S64 head) | disabled (`markov_w2_qs == nullptr`) | enabled | code path |
| Q4 screen + top-128 rerank | skipped | used | code path |
| acceptance | not measured | code 89–96 %, reasoning 79–87 %, prose 44–61 % | campaigns |
| decode rate attributable to 0004 | not measured | not measured | no A/B |

The absence of a 0004-only A/B is a real gap: the DSpark column in the index is
produced by the pair 0002 + 0004 and the reports do not attribute a share.

## 12. Raw supporting evidence

- `patches/0004-markov-drafter-bf16-q4.patch`.
- `logs/deepriver-20261215-022312.log` line 11 — `8.09 GiB resident`.
- `logs/deepriver-20261215-023407.log` line 11 — `8.05 GiB resident`.
- `logs/deepriver-20261215-032242.log` — a V0.1 binary run, `8.09 GiB resident`.
- `logs/deepriver-20261215-031714.log` — a V0.2 run, `8.05 GiB resident`.
- `kernels/rocm/ds41_gemv.hip.cpp` — `quantize_markov_q4_kernel`,
  `ds41_v41_quantize_markov_q4`, and the 18.6 MB / 32 MiB MALL comment.
- `runtime/v41_dspark.cpp` lines ~1089–1124 — `fast_head`, `q4_markov`, `fused`.
- `benchmarks/data/index.csv` — acceptance per run (`draft_acceptance_pct`).

## 13. Known limitations

- The Q4 quantization is a quality trade for the screen only; the exact rerank
  bounds the damage but the top-128 selection itself can still miss a candidate
  that an exact full-vocabulary score would have ranked into the top 128.
- No BF16-specific unit test; the type-flag plumbing is covered end to end only.
- The row-chunk staging buffer is 16.8 MB of pinned host memory plus a 16.8 MB
  temporary device buffer during load; it is freed after the tensor, but it is a
  transient load-time cost that the budget estimate does not show.
- `markov_w1` remains BF16 and is read by the Markov body through
  `DS41_V41_ROW_BF16`; only W2 is quantized.
- Acceptance is text-dependent and greedy-only; prose remains at 44–61 %.

## 14. Remaining opportunities

- Extend the same Q4_M256 treatment to `markov_w1` if its row count makes it
  worthwhile; the current split (W1 exact, W2 quantized) was chosen because W2
  dominates the vocabulary-sized traffic.
- Run the missing 0002-only / 0004-only A/B to attribute the DSpark gain.
- Add a `markov_w2` BF16 case to `mmq_typed_test.cpp` so a regression in the
  template dispatch is caught without a model load.
- Consider a Q4 screen with a wider candidate set than 128 if acceptance on prose
  can be improved without leaving MALL.

## 15. Related commit and patch

- Commit `48d6aecfbec2ed23759e5b8a76f08f818389e4ab`
  (`Quantize the BF16 Markov drafter W2 to Q4 at load`).
- Patch `patches/0004-markov-drafter-bf16-q4.patch`.
- Upstream base: Gufo `adb90a3618869d27ec94d10908324d899527f7b2`.
