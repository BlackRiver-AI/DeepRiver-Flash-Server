# 0001 — Content-based Engram shard discovery

## 1. Summary

The pinned 1214 checkpoint puts its 103.00 GiB Engram table in shard 3 of 7.
Upstream Gufo takes the Engram table to be the *last* shard of a split build, so
the checkpoint does not load. `runtime/shard_layout.cpp` replaces the position
rule with content discovery: each shard's GGUF header is probed, and the single
shard holding only `per_layer_token_embd.weight` becomes the table. With the
patch the engine logs `Engram table in shard 3 of 7, 6 backbone shard(s)` and
completes load in 91,687 ms and 101,981 ms in two recorded runs.

## 2. Problem statement

`ds41_engine_open` (in `src/models/deepseek41flash/runtime/model_data.cpp`)
opened every shard of the split as backbone and handed the last one to the Engram
reader. That is only correct for a build whose publisher appended a table-only
shard at the end. This checkpoint does not do that, and the consequences are not
a clean error but two different failures depending on which way the assumption
is applied:

- If the seven shards are split by the position rule, the backbone mapping is
  shards 1–6 (222,951,897,024 B, 207.6 GiB) — which **includes the 103.00 GiB
  table in shard 3** — and `engram_open` receives shard 7
  (26,039,645,760 B), which does not hold `per_layer_token_embd.weight`, so the
  loader aborts.
- If the position rule is "fixed" by dropping the table from the backbone list
  without finding it, the 103.00 GiB table stays inside the backbone mapping on a
  128 GB unified-memory part, and any resident/tensor enumeration that walks the
  table would try to place it in device-visible memory.

The checkpoint is not modifiable and must not be re-sharded: `artifacts/v0.1/model-manifest.json`
pins each file by SHA-256 and marks the checkpoint `"immutable": true`.

## 3. Original implementation

`runtime/model_data.cpp`, before the patch (this is the code the patch replaces,
quoted from `patches/0001-loader-content-based-engram-discovery.patch`):

```c
    /* The last shard of a build is the Engram file all builds share. */
    std::vector<std::string> shards = model_shard_paths(opt->model_path);
    const std::string engram_path = shards.back();
    if (shards.size() > 1)
      shards.pop_back();
    model_open(e->model, shards);
    ...
    if (shards.size() == 1 && engram_path == shards[0])
      ds41_die("the model path must be the first shard of a split build");
```

and the Engram reader's own assumption:

```c
static void engram_open(ds41_engram_tables* e, const ds41_weights* w,
                        const ds41_model* backbone, const std::string& path) {
  model_open(&e->file, {path});
```

The header repeated the rule as a comment:

```c
/* The Engram GGUF, the last shard of a build: one table of every Engram
 * layer's rows, kept on disk and read row by row. */
struct ds41_engram_tables {
```

`engram_open` also carried the assumption that the table's position follows the
backbone count (`engram_no + 1 != backbone_count`), which is what its warning
path used to decide that a table had been "shared with another build".

## 4. Evidence of the bottleneck

The evidence is the file set itself, recorded before any patch was built. From
`artifacts/v0.1/model-manifest.json` (the `role` field is the project's
post-discovery classification of the same bytes the loader has to classify):

| shard | size (B) | role |
| --- | --- | --- |
| `…-00001-of-00007.gguf` | 5,779,232 | `backbone-metadata` |
| `…-00002-of-00007.gguf` | 455,086,304 | `backbone` |
| `…-00003-of-00007.gguf` | 110,595,290,592 | `engram` |
| `…-00004-of-00007.gguf` | 37,857,465,952 | `backbone` |
| `…-00005-of-00007.gguf` | 37,282,531,776 | `backbone` |
| `…-00006-of-00007.gguf` | 36,755,743,168 | `backbone` |
| `…-00007-of-00007.gguf` | 26,039,645,760 | `backbone` |

With `shards.back()` the loader therefore treats the 26.04 GB shard 7 as the
table and 110.60 GB shard 3 as backbone. The two quantities are not near each
other, so this is not a tolerance problem. The seven shards sum to
248,991,542,784 B (232 GiB), which is the size the model files occupy on disk.

The corrected discovery is visible in every post-patch log. From
`logs/deepriver-20261215-024523.log`:

```
2026-12-15 02:45:23 [INFO] [ds41] GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)
2026-12-15 02:45:23 [INFO] [ds41] DeepSeek V4.1 Flash: 6 backbone shard(s), 128.46 GiB device-eligible weights; Engram /opt/deepriver/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf (shard 3 of 7, 103.00 GiB, 144 B rows, read from disk)
```

No pre-patch log exists for the failure itself: the baseline binary in
`artifacts/v0.1/gufo` was already built with 0001 applied, so the exact upstream
error string for this checkpoint is *not measured*. The failure is established
from the shard table and from the upstream code path, not from a captured log.

## 5. Root-cause analysis

Three mechanisms combine.

1. **The assumption is positional, but the layout is publisher-chosen.** GGUF
   split builds carry `split.no` / `split.count` / `split.tensors.count`
   metadata per shard; nothing in the format says the table is last. AtomicChat's
   1214 build writes a metadata-only shard 1, a shard 2 with the output head, the
   table in shard 3, and four backbone shards after it. `shards.back()` is a
   llama.cpp convention ("the extra shard is appended"), not a property of the
   container.

2. **The failure mode is asymmetric.** Rejecting the wrong shard as a table is
   loud (`engram_open` checks `n_tensors == 1` and the tensor's shape). Keeping
   the table in the backbone is silent: `model_open` maps files, and a 207.6 GiB
   mapping on a 128 GB machine only shows up later as pressure, a failed
   `hipMemCreate`, or an absurd tensor walk. The patch therefore makes the
   classification total — either exactly one table-only shard exists or the
   loader aborts — instead of removing the assumption in the permissive
   direction.

3. **The reader's own validation is circular.** `engram_open` compared the
   table's `split.no` against `backbone->n_shards + 1`, i.e. it validated the
   table's position using the count that the position rule itself produced. Any
   layout decision made earlier was therefore unfalsifiable at this point, which
   is why the pre-patch code could only *warn* about a shared table rather than
   detect a wrong one.

## 6. Technical solution

A new dependency-free unit, `runtime/shard_layout.{h,cpp}`, decides the layout
from file content and returns a `LayoutPlan`:

```c
struct LayoutPlan {
  /* Backbone shards in split order, Engram shard excluded. */
  std::vector<std::string> backbone;
  /* Path of the shard holding kEngramTableTensor. */
  std::string engram;
  /* 0-based position of that shard in the split. */
  uint32_t engram_index = 0;
  uint32_t shard_count = 0;
  /* True when the table happens to be the last shard (upstream layout). */
  bool engram_is_last = false;
};
```

`ScanShard` reads only the GGUF header — never tensor data — and records the
architecture, the split bookkeeping, the tensor count, and whether a tensor named
`per_layer_token_embd.weight` is present with its type and dimensions.
`DiscoverLayout` then applies a fixed set of rules, each of which either accepts
the structure or aborts with a message naming the shard.

Alternatives considered and rejected:

- **Try each shard as the table until `engram_open` succeeds.** Rejected: it
  mutates loader state per attempt, hides the real error, and can succeed on a
  backbone shard that happens to have one tensor.
- **Read the publisher's README / hard-code `00003-of-00007`.** Rejected: a
  filename rule is the same positional assumption with a different constant, and
  the repository already pins the checkpoint by SHA-256, so nothing is gained.
- **A `--engram-shard` command-line flag.** Rejected as the primary mechanism:
  it moves a property of the artifact into operator configuration, and a wrong
  value reintroduces the silent 103 GiB-resident failure. Discovery is still
  overridable by the layout, but the default is content.
- **Trusting `split.no` alone.** Rejected: `split.no` labels the shard, it does
  not say which shard is a table. The patch keeps the label as a cross-check
  and logs a warning when a table from a differently-split build is linked in.

## 7. Implemented changes

### `runtime/shard_layout.h` (new, 81 lines)

Public surface: `kEngramTableTensor`, `ShardHeader`, `LayoutPlan`, `ScanShard`,
`DiscoverLayout`, `EngramTypeSupported`. No HIP, Gufo, ICU or engine include, so
the unit builds and its tests run on a CPU-only host.

### `runtime/shard_layout.cpp` (new, 461 lines)

- `Reader`: bounds-checked GGUF v2/v3 primitives (`U16`, `U32`, `U64`,
  `String`, `SkipValue`, `ScalarAsU64`). Strings are capped at 65,536 B, arrays
  at 2^40 elements, nesting at 4 levels; every skip is range-checked against
  `LONG_MAX` before `fseek`.
- `ScalarAsU64`: accepts every 8/16/32/64-bit signed or unsigned integer type for
  `split.*` and rejects negatives, because llama.cpp writers do not agree on the
  integer width.
- `EngramTypeSupported`: an explicit allow-list (Q8_0, Q2_K, Q4_K, Q5_K, Q6_K,
  IQ4_NL, MXFP4, MXFP8). A silent "any block quant" fallback would accept a table
  whose rows `dequant_row` cannot decode.
- `ScanShard`: parses the header, records `has_engram_table`, `engram_type` and
  `engram_dims` for the named tensor, and rejects a second table tensor in the
  same file.
- `DiscoverLayout`: rejects an empty or over-64-shard split; requires
  `split.count` to equal the number of resolved paths and `split.no` to equal the
  path index; requires `split.tensors.count` to agree across shards and with the
  sum of per-shard tensor counts; requires exactly one shard with the table
  tensor, that shard to hold exactly one tensor, a 2-D non-zero table, and a
  supported row type; requires at least one backbone shard.

### `runtime/model_data.cpp`

`engram_open` gains the discovered position for its warning and for the log line:

```c
static void engram_open(ds41_engram_tables* e, const ds41_weights* w,
                        const ds41_model* backbone, const std::string& path,
                        uint32_t shard_no, uint32_t shard_count) {
```

```c
  uint32_t engram_no = 0, engram_count = 0;
  if (model_get_u32(m, "split.no", &engram_no) &&
      model_get_u32(m, "split.count", &engram_count) &&
      engram_no + 1 != shard_no + 1)
    gufo::server::Logger::LogFormatted(
        gufo::server::LogLevel::kWarn, "ds41",
        "Engram table %s is labelled shard %u but was discovered as shard %u "
        "of %u (a table shared with another build)",
        path.c_str(), engram_no + 1, shard_no + 1, shard_count);
```

`ds41_engine_open` replaces the position rule:

```c
    std::vector<std::string> shards = model_shard_paths(opt->model_path);
    deepriver::LayoutPlan layout;
    std::string layout_error;
    if (!deepriver::DiscoverLayout(shards, &layout, &layout_error))
      ds41_die(layout_error.c_str());
    gufo::server::Logger::LogFormatted(
        gufo::server::LogLevel::kInfo, "ds41",
        "GGUF layout: %u shards, Engram table in shard %u of %u%s, "
        "%u backbone shard(s)",
        layout.shard_count, layout.engram_index + 1, layout.shard_count,
        layout.engram_is_last ? " (last)" : "",
        (uint32_t)layout.backbone.size());
    model_open(e->model, layout.backbone);
```

The old single-shard guard (`if (shards.size() == 1 && engram_path == shards[0])`)
is removed: `DiscoverLayout` already fails when the only shard holds the table.

### `runtime/model_data_internal.h`

The comment on `ds41_engram_tables` now states that the position is discovered
and names the 1214 layout, so a future reader does not restore the assumption.

### `extension.cmake`, `extension.json`

Register `deepseek41flash_shard_layout_test` (`_deepseek41flash_test(shard_layout …)`)
and compile `runtime/shard_layout.cpp` into the extension.

### `tests/shard_layout_test.cpp` (new, 326 lines)

Eleven cases build synthetic GGUF files in `/tmp` and assert the plan or the
error text: `EngramLast`, `EngramThird`, `MissingEngram`, `AmbiguousEngram`,
`EngramWithExtraTensor`, `SplitNumberMismatch`, `SplitCountMismatch`,
`TensorCountMismatch`, `BadEngramType`, `OnlyEngram`, `NotGguf`.

## 8. Numerical correctness considerations

The patch changes no arithmetic. What it must not change is *which bytes are
interpreted as the Engram table*, and the correctness argument is structural:

- The table's row count is still derived from the model metadata
  (`sum(w->engram_head_vocab)`) and checked against the tensor's second
  dimension in `engram_open`; discovery only chooses the file.
- The table's row type is checked twice: `EngramTypeSupported` in discovery and
  the existing `DS41_TENSOR_IQ4_NL … DS41_TENSOR_Q5_K …` test in `engram_open`.
- `split.tensors.count` is cross-checked against the sum of the shards' own
  tensor counts, so a mixed build (some shards from another revision) is
  rejected rather than half-loaded.
- Backbone shard order is preserved (`plan.backbone[i] == shards[i]` minus the
  table), so tensor offsets and `shard_offset[]` bookkeeping are unchanged. A
  reordering would silently mis-map every tensor; the `EngramThird` test asserts
  the order explicitly.

What could break: a future build that names its table differently, ships the
table alongside another tensor in one shard, or omits `split.tensors.count`
entirely. The first two abort by design; the third is accepted (the check is
skipped when no shard declares it), which is the same permissiveness upstream
had.

## 9. Regression tests performed

`scripts/test-loader.sh` is the CPU-only gate. It copies `vendor/gufo`, applies
`patches/*.patch` in order with `patch --batch --forward`, fails on any `.rej`,
checks that `shard_layout_test` is registered in `extension.cmake`, compiles
`shard_layout.cpp` + `tests/shard_layout_test.cpp` with
`g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic`, runs it, and then runs
`tools/layout_check` against the real shards when `MODEL_ROOT` is set:

```sh
scripts/test-loader.sh
```

Observed result of the unit: `shard_layout: all tests passed` (11 cases, 0
failures). The real-file check prints the same plan the server logs:
`Engram table in shard 3 of 7, 6 backbone shard(s)`.

The GPU-side gate is an actual load. The build with 0001 is what
`artifacts/v0.1/BUILD-INFO` records (`targets=293`, `binary_sha256=8adcfc77…`),
and the load lines above come from that binary.

## 10. Benchmark methodology

This is a load-path patch; there is no throughput claim. The measurement is
`event=load_completed … elapsed_ms=…` from the server log, which spans shard
mapping, weight binding, GPU init, DSpark load, expert seeding and session
creation. Because the expert seed reads 88 GB from the SSD, `elapsed_ms` depends
on page-cache state; the two recorded post-patch values are reported as-is and
the cold/warm difference is attributed to the seed, not to this patch.

## 11. Before/after measurements

| quantity | before | after | source |
| --- | --- | --- | --- |
| checkpoint loads | no (position rule selects shard 7) | yes | shard table + upstream code path; pre-patch log *not measured* |
| layout decision | `shards.back()` | `DiscoverLayout` | code |
| backbone shards | 6 of 7 (if the last is dropped) | 6 of 7 | `GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)` |
| load wall time | n/a | 91,687 ms; 101,981 ms | `event=load_completed`, `logs/` |
| cold first load (same binary, cold page cache) | n/a | 383,728 ms | `artifacts/v0.1/deepriver-baseline.log` |

The 383,728 ms figure is included because it is the run that produced the
baseline benchmark data; its `expert seed … in 264.48 s (map=177.25s read=87.23s)`
accounts for 69 % of it and is disk-cache dependent, not discovery dependent.

## 12. Raw supporting evidence

- `patches/0001-loader-content-based-engram-discovery.patch` — the full diff
  (also copied to `artifacts/v0.1/0001-loader-content-based-engram-discovery.patch`).
- `artifacts/v0.1/model-manifest.json` — per-file sizes, roles and SHA-256.
- `artifacts/v0.1/BUILD-INFO`, `artifacts/v0.1/.deepriver-source.json` — the
  binary and the single applied patch (`sha256 e6d25b03…`).
- `artifacts/v0.1/deepriver-baseline.log` lines 2–5 — layout and shard line for
  the baseline binary.
- `logs/deepriver-20261215-024523.log` lines 2–5 — the same lines in a V0.2 run.

Exact lines:

```
2026-12-14 23:55:54 [INFO] [ds41] GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)
2026-12-14 23:55:54 [INFO] [ds41] DeepSeek V4.1 Flash: 6 backbone shard(s), 128.46 GiB device-eligible weights; Engram /opt/deepriver/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf (shard 3 of 7, 103.00 GiB, 144 B rows, read from disk)
```

```
2026-12-15 00:02:17 [INFO] [loader] event=load_completed kind=text elapsed_ms=383728 monotonic_us=68565079114 model=blackriver-deepriver-flash-1214 sessions=1 context_tokens=1048576 speculative=dspark draft_limit=7 disk_cache=enabled rss_mib=94672 host_available_mib=5156 gpu_device_used_mib=105738 gpu_device_total_mib=114688
```

## 13. Known limitations

- The discovery knows exactly one table tensor name
  (`per_layer_token_embd.weight`). A build that renames it is rejected with
  "no shard holds the Engram table tensor", which is the intended behaviour but
  is a maintenance point.
- The parser accepts GGUF v2 and v3 only; a v4 header would be rejected.
- Discovery reads each shard's header, not its data, so it cannot detect a
  corrupt table body. That is still caught at first row read, per row.
- The check that a table shard holds exactly one tensor is a property of this
  checkpoint; a publisher that co-locates the table with another tensor would be
  refused rather than supported.
- The real-file `tools/layout_check` path of `scripts/test-loader.sh` prints the
  plan but is not an assertion harness for the real model; only the synthetic
  cases assert.

## 14. Remaining opportunities

- Fold the row-count derivation into discovery so that an inconsistent
  `engram_head_vocab` fails before any mapping occurs.
- Expose the plan through `/props` so an operator can see the file roles without
  reading the log.
- Generalise `kEngramTableTensor` to a small list if a second checkpoint family
  is ever supported; the current single constant is deliberate.

## 15. Related commit and patch

- Commit `7f9f3015d353a446627fb24590bae7841e66f191`
  (`Explain the coexistence refusal with live numbers and next steps`), the
  commit tagged `v0.1-baseline`; 0001 is the loader change carried by that
  baseline.
- Patch `patches/0001-loader-content-based-engram-discovery.patch`.
- Upstream base: Gufo `adb90a3618869d27ec94d10908324d899527f7b2`.
