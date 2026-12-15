# Native DeepSeek GGUF LoRA — status

**Branch:** `feature/deepseek-native-lora`
**State:** inspection and compatibility validation implemented and tested.
Execution is **not** implemented; the adapter is never applied.

This branch exists so the feature is real, reviewable and unblocked rather than
a task list. Nothing here changes behaviour on `main`.

## 1. The adapter

`DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf` (459,721,984 B, MIT-licensed
distribution from AtomicChat) is not a conventional multi-rank LoRA. It is a
**rank-1 abliteration adapter** written by a direction-extraction pass:

```
general.type = adapter      adapter.type = lora      adapter.lora_alpha = 1.0
atomic.abliterate.rank = 1  sites = 122  writers = noembd
roles: attn 40, experts 40, shexp 40, engram 2
```

244 F32 tensors = 122 `lora_a`/`lora_b` pairs:

| site | a shape | b shape | base tensor |
| --- | --- | --- | --- |
| `attn_output_b` | [8192, 1] | [1, 5120] | [8192, 5120] |
| `ffn_down_exps` | [2304, 1, 384] | [1, 5120, 384] | [2304, 5120, 384] |
| `ffn_down_shexp` | [2304, 1] | [1, 5120] | [2304, 5120] |
| `engram_kv` (layers 1, 14) | [6144, 1] | [1, 25600] | [6144, 25600] |

It targets exactly the projections this campaign has been profiling: the
attention output projection and both down projections, per expert and shared,
plus the two Engram layers.

## 2. What is implemented (patch 0008)

`runtime/lora_adapter.{h,cpp}` — `ds41_lora_probe()`:

- parses `general.type`, `adapter.type`, `adapter.lora_alpha` and
  `general.name` from any GGUF;
- walks every `blk.<L>.<target>.weight.lora_a|.lora_b` tensor, groups the
  halves, and resolves each site to the **base tensor of this checkpoint by
  name** — not by a table of expected adapters;
- validates rank agreement between halves, `a.dim[0] == base.dim[0]`,
  `b.dim[1] == base.dim[1]`, and the per-expert third dimension against the
  base expert count;
- classifies sites into attention / routed down / shared down / Engram, and
  reports unpaired halves, unknown targets and missing base tensors instead of
  guessing;
- computes the conventional `alpha / rank` scale.

`tests/lora_adapter_test.cpp` runs against the real adapter when
`DS41_TEST_MODEL_ROOT` and `DS41_LORA_GGUF` are set, and skips (exit 77)
otherwise so hosted CI stays green. It also checks that the **base checkpoint
is rejected** as an adapter, which is the failure mode a naive reader would
miss.

Result on the real files:

```
ds41: lora .../Uncensored-LoRA.gguf: compatible rank=1 alpha=1.000 scale=1.000
      pairs=122 experts=384 targets{attn=40 exps=40 shexp=40 engram=2}
PASS
```

## 2b. Engram targets are dense projections, not the table

`v41_decode.cpp` applies `engram_kv` as `linear(d, l->engram_kv, d->engram_in,
d->engram_kv, n)` followed by `ds41_v41_engram_gate`. The adapter's two
`engram_kv` sites therefore target a **dense 6144 x 25600 projection**, on the
same execution path as the attention output and shared down projections. They
are not the SSD-backed IQ4_NL lookup table, which this work never touches. That
removes the largest suspected blocker: three of the four target classes are
dense, and only `ffn_down_exps` is streamed.

## 2c. Low-rank execution kernel (patch 0009)

`kernels/rocm/ds41_lora.{h,hip.cpp}` — `ds41_lora_apply()`:

```
t[i]  = sum_j a[i*k + j] * x[j]          (one thread per i, sequential j)
y[m] += scale * sum_i b[m*r + i] * t[i]  (one thread per m, sequential i)
```

Layout is the adapter's own: GGUF `lora_a` [k, r] and `lora_b` [r, n] are r rows
of k and n rows of r, which is the conventional `delta = B @ A` for a base
weight [k, n]. Both loops carry `#pragma clang fp reassociate(off)` and use
`__builtin_fmaf`, so the device result is bit-identical to a single-threaded
reference written in the same order. Caller-owned device scratch of `rank`
floats is reused across sites; no synchronization and no allocation in the
kernel.

`tests/lora_apply_test.cpp` compares against an independent CPU reference at
**0 ULP** (memcmp), not a tolerance:

| case | n | k | ranks |
| --- | ---: | ---: | --- |
| attention output | 5120 | 8192 | 1, 2, 4 |
| shared down | 5120 | 2304 | 1, 2, 4 |
| Engram KV | 25600 | 6144 | 1, 2, 4 |
| odd sizes | 37 | 19 | 1, 2, 4 |

All exact. It also checks that scale 0 leaves `y` untouched and that rank 0 is
rejected. The first version failed every case because the reference omitted the
initial `y` the delta is added to — the harness caught it immediately, which is
what it is for.

## 2d. Validator hardening

- The per-site table is now invocation-local (it was `static`, which carried one
  adapter's sites into the next probe and was not safe for concurrent loads).
- Duplicate halves, non-F32 adapter tensors, non-finite alpha or scale, and
  **heterogeneous ranks across sites** are rejected with a message. The
  adapter's rank is taken once and every site must agree; per-target ranks are
  not supported yet and are refused rather than silently mis-scaled.
- Tensors that look like adapter halves but bind to nothing are counted as
  unknown targets (fatal); tensors that are not halves at all are counted as
  ignored and reported.
- The real-model test still passes, and the base checkpoint is still rejected.

## 3. What remains before execution

1. ~~Rank-1 delta execution~~ — **done** for dense shapes by patch 0009
   (`ds41_lora_apply`), including general rank. Still missing: the per-expert
   variant for `ffn_down_exps`, and wiring the kernel into the decoder at each
   site.
2. **Expert streaming.** `ffn_down_exps` weights are streamed, never resident,
   so the delta must be applied in the expert kernel (before the output is
   written) or folded into the staged row on admission. Folding into the row
   would modify a cache-resident copy of the weights — that is a design
   decision with memory and cache-key consequences and must not be done
   casually.
3. **Engram.** The two Engram sites edit a table that lives on NVMe and is read
   row by row; applying an adapter there means per-row correction at read time,
   with its own cost.
4. **Cache identity.** Adapter identity plus scale must join the prompt-cache
   key, and a change of adapter must invalidate KV and DSpark state.
5. **Profiles.** `DeepRiver-V4.1-Flash` and `DeepRiver-V4.1-Flash-Uncensored`
   as two model ids over one resident backbone, with the existing
   `blackriver-deepriver-flash-1214` kept for compatibility.
6. **Measurement.** DSpark acceptance with the adapter active is expected to
   change; it must be measured, not assumed.

## 4. Why it stops here

The remaining steps are not bookkeeping: (1) and (2) are kernel work on the
streamed expert path, (3) touches the Engram read path, and (4) touches cache
identity — each with its own correctness harness. Starting them without the
budget to validate would leave a branch that looks further along than it is.

What is here is a tested, reusable component with a real adapter proven
compatible, plus an explicit list of what execution still requires.
