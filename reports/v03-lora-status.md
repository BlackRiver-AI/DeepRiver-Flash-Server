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

## 2e. Per-expert execution (patch 0010)

`ds41_lora_apply_slots()` applies the same projection per routed slot: a slot
`s` has expert `ids[s]`, input `x + s*k` (its SwiGLU output) and output
`y + s*m` (its down projection); `a` is [expert][rank][k] and `b` is
[expert][m][rank]. Negative ids are skipped. Each slot's result is exactly
`ds41_lora_apply` on that expert's pair, so the accumulation order is the same
and the same 0-ULP contract holds.

Injection point: `v41_decode.cpp` writes `d->down6[slot]`, and the routing
weight is applied later by `ds41_v41_hc_expand_sum`, so adding the delta to
`down6[slot]` gives it the route weight exactly once — no double-weighting.

Tested against the scalar reference at the production geometry: 384 experts,
6 slots, 5120x2304, ranks 1/2/4, with and without a dropped slot, plus a
30-slot grouped-verification case and duplicate experts across slots. All
bit-exact.

## 2f. Runtime ownership (patch 0010)

`runtime/lora_runtime.{h,cpp}` — `ds41_lora_load()`:

- validates before it allocates, so an incompatible file costs only the parse;
- uploads every site's halves to owned device buffers, and accounts the bytes;
- derives an identity from the adapter's own tensor bytes plus rank and alpha;
- owns scratch for a full routed batch (128 slots x rank), so no call site
  allocates;
- exposes per-(layer, kind) device pointers and geometry;
- keeps the adapter loaded but inactive at strength 0;
- frees everything on one path, safe on null.

Measured against the real adapter:

```
sites=122 device_bytes=459702784 identity=69a54ef2780b8b5c
layer 0 attention  rank=1 k=8192 m=5120, layer 0 experts per-expert 384,
Engram only on layers 1 and 14, identity stable across loads
freed 438 MiB, base checkpoint refused as an adapter
```

**Memory consequence.** The adapter is 459.7 MB of device memory. The launcher's
expert-cache budget does not know about it yet: loading the adapter without
changing the budget would take that memory from the expert cache. Accounting
for it in `tools/preflight.py` and the resolved cache size is required before
the adapter is enabled in production, and is not done.

## 2g. Integrated inference (patch 0011)

The four projection classes are wired into the decoder through two helpers,
`lora_dense()` and `lora_experts()`, which every path funnels through:

| site | call site | input | output |
| --- | --- | --- | --- |
| `attn_output_b` | the three attention-output variants (wide, narrow, tail) | `oa` | `attn_out` |
| `ffn_down_shexp` | shared expert | `sm` | `sd` |
| `engram_kv` | Engram term (layers 1, 14) | `engram_in` | `engram_kv` |
| `ffn_down_exps` | after the routed down GEMM, before the hc expand | `mid6[slot]` | `down6[slot]` |

A path that cannot apply an active adapter's contribution returns false and
fails the evaluation rather than producing different output silently. Calls are
chunked to the kernel's 128-slot batch width, so prefill sizes need no larger
scratch. At strength 0 the helpers return before any arithmetic.

Configuration is startup-time: `DS41_LORA=<path>` and `DS41_LORA_SCALE=<n>`
(default 1). Validation happens during load, so an incompatible adapter stops
the load with the probe's message instead of serving different output.
`DS41_LORA_TRACE=1` logs the first application of each site class.

### Acceptance evidence

| case | setup | result |
| --- | --- | --- |
| A | no adapter | baseline greedy output |
| C | adapter loaded, strength 0 | **byte-identical to A** on both prompts |
| D | adapter loaded, strength 1 | reasoning output differs; code prompt unchanged |

Strength 0 being byte-identical is the contract that matters: the adapter is
resident but the original arithmetic runs.

That the contribution *executes* is shown by instrumentation rather than by
changed text:

```
ds41: lora first attn_output_b  layer=0 rows=3  scale=1.00000
ds41: lora first ffn_down_shexp layer=0 rows=3  scale=1.00000
ds41: lora first ffn_down_exps  layer=0 rows=18 scale=1.00000
ds41: lora first engram_kv      layer=1 rows=3  scale=1.00000
```

All four classes ran, and the routed path shows 18 slots for a 3-token prompt
(3 tokens x 6 experts), which is the routing-aware geometry the design expects.

The synthetic adapter is produced by `tools/lora/make_synthetic_adapter.py`
(layers 0, 1, 14; rank 1; 34.7 MB), so the test is reproducible without any
third-party file.

## 2h. Real adapter: memory, identity, validation (patches 0012)

**Memory accounting.** `start.sh` now reserves the adapter's file size plus
8 MiB of scratch from the expert cache when `DS41_LORA` is set, and refuses to
start if the adapter does not fit. Measured: 446 MiB reserved, cache printed as
97.31 GiB for the run below. The adapter itself reports 459,703,296 B resident.

**Cache identity.** The identity string already carried `adapters=none`; it now
carries a content-derived key: FNV-1a over the adapter file, its byte count and
the exact strength. Two copies of one file share a cache, two strengths never
do, and a base-model checkpoint can never be restored into an adapter session.

**Real adapter, non-speculative.** Loaded 244 tensors into 122 sites,
459,703,296 B, identity `69a54ef2780b8b5c`. All four projection classes fired
during ordinary inference:

```
lora first attn_output_b  layer=0 rows=3
lora first ffn_down_shexp layer=0 rows=3
lora first ffn_down_exps  layer=0 rows=18
lora first engram_kv      layer=1 rows=3
```

Coding, arithmetic and instruction-following prompts produced coherent output
with no NaN, Inf or unknown tokens; a tool call returned one call with valid
JSON arguments.

**DSpark under the adapter: greedy equivalence fails.** Same adapter, same
prompts, greedy, 128 tokens: code identical, but reasoning and prose differ
(327 vs 325 and 586 vs 580 characters). Without an adapter the same three
prompts were byte-identical in earlier sessions.

## 2i. The DSpark divergence, measured

The first report above guessed at the cause, and the first measurement campaign
got the method wrong. This section replaces both.

### Correction: the first campaign was not cache-free

The first runs set `CACHE_DISK=off` intending to disable the prompt cache.
`--cache-disk` takes a *directory*, so that created a cache directory named
`off` with the default 34 GiB budget and it worked normally: a 3.1 GiB cache
accumulated in the working tree during those runs. Every conclusion drawn from
"cache off" in that campaign is withdrawn. The disk tier is disabled by a zero
byte budget (`CACHE_DISK_BYTES=0` is rejected by the scheduler, so 1 MiB, which
retains nothing), and the runs below use that.

A second correction: the per-class scratch change (patch 0013) was described as
what fixed the divergence. With the cache genuinely disabled it does not fix it.
It stands on its own as the removal of a shared temporary between classes whose
launches can reach the stream from different threads, but it is not the cause of
this defect, and the claim that prose became byte-identical because of it is
withdrawn.

### Clean measurements

Matched binary, adapter and greedy settings; disk and RAM prompt tiers disabled;
`max_tokens` 96-128; six prompts spanning code, arithmetic reasoning, prose,
calculus, structured output and constrained instruction following.

| configuration | spec vs serial |
| --- | --- |
| no adapter | identical on all six |
| adapter resident, every site class disabled | identical on all six |
| adapter active | identical on code, reasoning, structured; **differs on prose, calculus, constrained list** |

Two facts follow. Adapter *residency* changes nothing: with all four classes
disabled the output is byte-identical to no adapter, so the strength-0 contract
holds and the adapter's device allocations do not perturb the engine. And the
divergence is in the low-rank contribution itself, not in the drafter.

### Bisect by site class

`DS41_LORA_SITES` is a diagnostic bit mask (bit 0 attention, 1 routed down,
2 shared down, 3 Engram); unset means every class runs. It exists to isolate a
defect, never as a model profile.

| mask | classes active | spec vs serial |
| --- | --- | --- |
| 14 | shared down, routed down, Engram | code, structured |
| 13 | attention, shared down, Engram | **all six identical** |
| 11 | attention, routed down, Engram | code, structured |
| 7 | attention, routed down, shared down | code, structured |

Mask 13 — everything except the routed-expert down projection — is exact on all
six prompts. Disabling the routed site removes the divergence; disabling any
other single site does not. The defect is therefore in the application of
`ffn_down_exps`, the one site whose slot count is `tokens x 6` and whose input
rows are produced by whichever routed kernel the batch shape selects.

The site is not wrong in the serial path: masked 13 and unmasked 15 agree on the
prompts where they can be compared, and the low-rank kernel is bit-exact
against its reference for every shape tested. What is unresolved is why the same
slot receives a different contribution when the verification pass evaluates
several rows per forward than when serial decode evaluates one.

### Root cause and fix (patch 0015)

The routed site is the only one whose slot count is `tokens x 6` and whose input
rows come from a kernel the batch shape selects. For this checkpoint the
expert projections are mixed - `ffn_gate_exps` and `ffn_up_exps` are IQ1_M in 16
layers, IQ2_XXS in 17 and IQ2_XS in 7; `ffn_down_exps` is IQ1_M in 28, IQ2_XXS
in 8 and IQ2_XS in 4 - and **all three types are routed through the FP16
kernel**, so every one of the 40 expert layers takes that path. A batch wider
than `decode_rows` therefore runs:
`ds41_v41_routed_f16` reads and writes FP16 rows, the SwiGLU output goes to
`mid16`, and **`mid6` is never written**.

The adapter call read `mid6`:

```c
lora_experts(d, il, d->route_ids, n * DS41_N_EXPERT_USED, d->mid6, d->down6)
```

So during every prefill wider than 16 tokens the routed contribution was
computed from device memory that nothing had written. Two consequences, both
observed:

1. the contribution was arbitrary, so the same prompt produced different text
   in different processes and the same text within one; and
2. because speculative and serial decoding ran in different processes, their
   prompts were prefilled with different garbage, which is what made
   speculative and serial output disagree on prose, calculus and the
   constrained list while agreeing on the prompts whose continuation was not
   sensitive to it.

The fix widens the FP16 rows the down projection actually read into `mid6`
before the adapter runs, and only when a routed contribution is pending:

```c
if (f16_down && lora_wants_experts(d, il) &&
    ds41_v41_from_half(mid16, d->mid6, (uint64_t)rows * DS41_N_FF_EXP))
  return false;
```

`ds41_v41_from_half` is the exact inverse of the existing `ds41_v41_to_half`, so
the adapter sees the values the projection consumed, not a second float
computation of them. No adapter configured means no widening pass.

### Evidence after the fix

Same setup, disk and RAM prompt tiers disabled, six prompts:

| check | result |
| --- | --- |
| three separate speculative processes | byte-identical to each other |
| speculative vs serial | byte-identical on all six |
| serial, repeated in one process | byte-identical |
| adapter vs no adapter | differs on four of six (the adapter is applied) |

The DSpark-plus-adapter combination is therefore enabled by default now, and
`DS41_LORA_REQUIRE_SERIAL=1` refuses it for an operator who wants the serial
path regardless. The earlier refusal, and its `DS41_LORA_ALLOW_SPECULATIVE`
opt-in, are gone: the opt-in existed to reproduce a bug that no longer exists.

The latent attention limitation is closed rather than documented: when an
attention site is pending, the FP16 output branch is no longer taken, so a
backbone with FP16 attention output projections gets the path that applies the
delta instead of silently skipping it. This checkpoint's `attn_output_a`/`_b`
are Q5_K, so its behaviour is unchanged; the guard exists so the class can
never be skipped on a future backbone.

### Identity and isolation (hardening)

The cache key now carries a **full SHA-256** of the selected Engram table and
the adapter's SHA-256 and **exact strength**, the latter as its IEEE-754 bit
pattern so no decimal rounding can merge two configurations:

```
adapters=sha256=ad8274808cbe…;bytes=459721984;scale=1;scale_bits=0x3f800000 engram=external;sha256=74c016d8…bb80;bytes=202758032592
```

Hashing 188 GiB per start is not viable, so the Engram digest is cached in a
sidecar record beside the table that also carries the file's size and
modification time: a start reuses the digest when both match and rehashes
otherwise. Measured on the reference machine: first start 426 s (hash + load),
second 106 s (digest reused). The digest the engine computed is the publisher's
LFS SHA-256, so the mechanism agrees with an independent verifier.

Isolation was tested across all four profiles with the disk tier enabled: a
checkpoint written by `flash` is restored by `flash` (`disk_hit=true`,
11.8 MB) and missed by `high`, `flash-uncensored` and `high-uncensored`
(`disk_hit=false`). Adapter strengths are separate key material, so two
strengths cannot share a checkpoint either.

## 3. What remains before execution

1. ~~Rank-1 delta execution~~ — **done** for dense shapes (patch 0009) and for
   routed experts (patch 0010), general rank, both bit-exact against the
   reference. Both are wired (patch 0011).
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
