# Compatibility report: DeepSeek V4.1 Flash 1214 vs the engine

Scope: everything that can be established without loading weights. Every value
below was read from the local GGUF headers by `tools/gguf_inspect.py` and checked
against the engine's validated constants by `tools/model_compat_check.py`
(0.7 s, ~70 MB RSS, no tensor data touched).

Result: **the 1214 backbone, DSpark drafter and vision projector match the
engine's validated architecture on every checked key and every bound tensor
shape.** The only structural difference that broke the loader was the Engram
shard position, which is now discovered from tensor names.

Nothing here is evidence of inference correctness. That requires the runtime
validation in [VALIDATION.md](VALIDATION.md), which has since been performed for
load, decode, prefill, greedy equality, prompt cache and tool calling, and only
partially for long-context retrieval, sampled decoding and vision. The status of
each item is stated in section 8 below.

---

## 1. Source layout

### Files (pinned revision `253fc5128d161f8824a2f3a52f7335dfdf71685f`)

| File | Size (B) | SHA-256 (pinned) | Role |
| --- | ---: | --- | --- |
| `…-00001-of-00007.gguf` | 5,779,232 | `6dc8ea53…f8fff` | metadata + tokenizer, 0 tensors |
| `…-00002-of-00007.gguf` | 455,086,304 | `88b0e2a3…d0c84` | `output.weight` Q5_K, `output_norm` |
| `…-00003-of-00007.gguf` | 110,595,290,592 | `b3540b57…30b93` | **Engram table**, IQ4_NL |
| `…-00004-of-00007.gguf` | 37,857,465,952 | `fe767d95…2fc09` | backbone 309 tensors |
| `…-00005-of-00007.gguf` | 37,282,531,776 | `fedaafc9…1f9417` | backbone 290 tensors |
| `…-00006-of-00007.gguf` | 36,755,743,168 | `94fe94bf…33a0e3` | backbone 275 tensors |
| `…-00007-of-00007.gguf` | 26,039,645,760 | `5b00bbff…45f50e` | backbone 166 tensors |
| `DeepSeek-V4.1-Flash-1214-DSpark.gguf` | 8,506,279,680 | `d469e2c3…22cb6c` | drafter, 78 tensors |
| `mmproj-…-BF16.gguf` | 972,208,064 | `f64f5513…d1437` | vision, 298 tensors |

The local `SHA256SUMS` values are identical to the LFS object IDs the Hugging
Face API reports for the pinned revision, and every local size matches. Full
file hashing is **deferred** (250 GB of SSD reads while ComfyUI is active); run
`tools/preflight.py --hash-mode full` only when the machine is idle.

`split.tensors.count = 1043` and the seven shards hold exactly 1043 tensors:
0 + 2 + 1 + 309 + 290 + 275 + 166.

### Engram position — the one thing that had to change

```
shard 3 of 7: per_layer_token_embd.weight   IQ4_NL   [256, 768022850]
```

Both upstream and the reference extension assumed `shards.back()`. The fix
(`runtime/shard_layout.cpp`) probes headers, requires **exactly one** table-only
shard holding that tensor, excludes it from the backbone, and fails on:

* no table, or more than one table (ambiguous);
* a table shard that also carries other tensors;
* `split.no` / `split.count` inconsistent with the resolved paths;
* `split.tensors.count` different from the sum over shards;
* an unsupported table row type or a non-2-D table;
* a split whose only shard is the table.

The upstream layout (table last) still works; ten synthetic cases are covered
by `tests/shard_layout_test.cpp`.

---

## 2. Backbone metadata

Engine constants are the ones the `gfx1151` runtime was built and tested with
(the 1017 builds). The table shows the 1214 metadata value and the verdict.

| Key | Engine | 1214 | |
| --- | --- | --- | --- |
| `general.architecture` | `deepseek41` | `deepseek41` | ok |
| `block_count` | 40 | 40 | ok |
| `embedding_length` | 5120 | 5120 | ok |
| `context_length` | — | 1,048,576 | native 1M |
| `attention.head_count` | 64 | 64 | ok |
| `attention.head_count_kv` | 1 | 1 | ok |
| `attention.key_length` / `value_length` | 512 / 512 | 512 / 512 | ok |
| `rope.dimension_count` | 64 | 64 | ok |
| `attention.q_lora_rank` | 1280 | 1280 | ok |
| `attention.output_lora_rank` | 1024 | 1024 | ok |
| `attention.output_group_count` | 8 | 8 | ok |
| `attention.sliding_window` | 128 | 128 | ok |
| `attention.layer_norm_rms_epsilon` | 1e-20 | 9.99999968e-21 | ok |
| `expert_count` | 384 | 384 | ok |
| `expert_used_count` | 6 | 6 | ok |
| `expert_shared_count` | 1 | 1 | ok |
| `expert_feed_forward_length` | 2304 | 2304 | ok |
| `expert_gating_func` | 4 (sqrt-softplus) | 4 | ok |
| `expert_weights_scale` | 1.5 | 1.5 | ok |
| `expert_weights_norm` | true | true | ok |
| `expert_group_count` | absent → 0 | absent → 0 | ok |
| `hyper_connection.count` | 4 | 4 | ok |
| `hyper_connection.sinkhorn_iterations` | 20 | 20 | ok |
| `hyper_connection.epsilon` | 1e-6 | 1e-6 | ok |
| `hash_layer_count` | 0 | 0 | ok |
| `attention.indexer.head_count` | 32 | 32 | ok |
| `attention.indexer.key_length` | 128 | 128 | ok |
| `attention.indexer.top_k` | 512 | 512 | ok |
| `attention.indexer.candidate_block_size` | 8 | 8 | ok |
| `attention.indexer.candidate_top_k_blocks` | 2048 | 2048 | ok |
| `attention.indexer.candidate_source_layer` | 20 | 20 | ok |
| `attention.kv_source_layers` | `[2,8,14,20]` | `[2,8,14,20]` | ok |
| `attention.indexer.source_layers` | `[2,8,14,20,24,28,32,36]` | same | ok |
| `attention.compress_ratios` | 40 entries + zero tail | 43 entries, first 40 match, tail zero | ok |
| `rope.freq_base` | 10000 | 10000 | ok |
| `rope.scaling.type` | yarn | yarn | ok |
| `rope.scaling.factor` | 16 | 16 | ok |
| `rope.scaling.original_context_length` | 65536 | 65536 | ok |
| `rope.scaling.yarn_beta_fast/slow` | 32 / 1 | 32 / 1 | ok |
| `attention.compress_rope_freq_base` | 160000 | 160000 | ok |
| `swiglu_clamp_exp`, `swiglu_clamp_shexp` | 10.0 each | 10.0 × 40 each | ok |
| `ple.layers` | `[1,14]` | `[1,14]` | ok |
| `ple.ngram_size` | 4 | 4 | ok |
| `ple.heads_per_ngram` | 8 | 8 | ok |
| `embedding_length_per_layer_input` | 256 | 256 | ok |
| `engram.pad_token_id` | 2 | 2 | ok |

`compress_ratios` is 43 entries long; the loader intentionally accepts a zero
tail (`zero_tail = true`), and all 40 real entries match the expected
`0,0,2…2,1…1` pattern. This is not an approximation: layers 40–42 do not exist.

### Tensors

The engine binds a fixed name/shape schema. Checked for all 40 layers:
hyper-connection projections `[20480, 24]`, `[3]`, `[24]`; attention
`q_a [5120,1280]`, `q_b [1280,32768]`, `kv [5120,512]`, `sinks [64]`,
`output_a [4096,8192]`, `output_b [8192,5120]`; compressor/indexer tensors on
layers 2/8/14/20 and 2/8/14/20/24/28/32/36; Engram `gate [5120,4]`,
`kv [6144,25600]` on layers 1 and 14; experts `[5120,2304,384]` gate/up and
`[2304,5120,384]` down; shared experts `[5120,2304]`/`[2304,5120]`; routers
`[5120,384]`. `output.weight` and `token_embd.weight` are `[5120,129280]`
Q5_K. **No mismatch.**

Router type is BF16 or F32 in the engine; this build uses F32 routers, which
are narrowed to BF16 at upload by the existing `narrow_f32_routers` path.

### Quantization mix (the build's own, untouched)

Routed expert tensors use per-layer mixes: 60 tensors IQ1_M, 42 IQ2_XXS,
18 IQ2_XS (the GSQ-RCO imatrix allocation). Dense tensors are Q5_K/Q8_0/F32/BF16.
DeepRiver performs **no** additional quantization, pruning, merging or expert
skipping; all 384 experts are present in all 40 layers.

---

## 3. Engram

```
deepseek41.engram.token_map          int32[129280]   values 0..99091, all distinct
deepseek41.ple.head_vocab_sizes      int32[48]       sums to 768,022,850
deepseek41.ple.head_offsets          int32[48]       contiguous, last+size = 768,022,850
deepseek41.ple.layer_multipliers     uint64[8]       n-gram hash multipliers
table                                IQ4_NL [256, 768022850]  103.00 GiB
```

48 heads = 2 Engram layers × (4-gram − 1) × 8 heads, exactly the engine's
`DS41_N_ENGRAM_LAYER * DS41_ENGRAM_COLS`. The compressed vocabulary (99,092) and
the per-head bucket ranges match the engine's hash contract. The table is read
row by row from the NVMe; nothing is uploaded.

The table's shard header (`split.no = 2`) is consistent with its filename
(shard 3 of 7), and discovery verifies that rather than trusting it.

---

## 4. DSpark drafter

| Key / tensor | Engine | 1214 | |
| --- | --- | --- | --- |
| `general.architecture` | `dflash` | `dflash` | ok |
| `block_count` | 3 | 3 | ok |
| `block_size` | 5 | 5 | ok |
| `expert_count` / `used` | 128 / 3 | 128 / 3 | ok |
| `target_layers` | `[37,38,39]` | `[37,38,39]` | ok |
| `mask_token_id` (drafter or tokenizer) | 128799 | 128799 | ok |
| `sliding_window` | 128 | 128 | ok |
| `rope.freq_base` | 10000 | 10000 | ok |
| `expert_weights_scale` | 1.5 | 1.5 | ok |
| `fc.weight` | `[15360,5120]` | `[15360,5120]` | ok |
| `enc.output_norm` | `[5120]` | `[5120]` | ok |
| `markov_w1/w2` | `[256,129280]` | `[256,129280]` | ok |
| `conf_proj.weight` | `[5376,1]` | `[5376,1]` | acceptance head |
| per-stage experts | `[5120,2304,128]` ×3 | same | ok (MXFP4) |

`dflash.hyper_connection.single_pass` and `dflash.sample_from_anchor` are
declarative; the runtime implements the corresponding three-stage,
anchor-conditioned algorithm. They are not a different architecture.

Size: 7.92 GiB of tensors, MXFP4 experts, BF16 dense. DSpark is **enabled by
default** in `config/deepriver.env` (`DSPARK_ENABLED=1`) since acceptance and
greedy correctness were measured: 89–96% on code, 79–87% on reasoning, 44–61%
on prose, with greedy output byte-identical to the same binary with speculation
disabled. `config/deepriver.validation.env` keeps it off for the conservative
first run.

---

## 5. Vision

| Key / tensor | Engine | 1214 | |
| --- | --- | --- | --- |
| `general.architecture` | `clip` | `clip` | ok |
| `clip.projector_type` | `deepseek41v` | `deepseek41v` | ok |
| `projection_dim` | 5120 | 5120 | ok |
| `patch_size` | 14 | 14 | ok |
| `embedding_length` | 1024 | 1024 | ok |
| `feed_forward_length` | 2816 | 2816 | ok |
| `block_count` | 32 | 32 | ok |
| `attention.head_count` | 16 | 16 | ok |
| `projector.scale_factor` | 3 | 3 | ok |
| `image_min_pixels` | 544² = 295936 | 295936 | ok |
| `image_mean/std` | 0.5,0.5,0.5 | 0.5,0.5,0.5 | ok |
| `layer_norm_epsilon` | 1e-6 | 1e-6 | ok |
| tensor count | 298 | 298 | ok |
| `mm.1.weight` | `[9216,5120]` | `[9216,5120]` | ok |
| `mm.2.weight` | `[5120,5120]` | `[5120,5120]` | ok |
| `v.patch_embd.weight` | `[14,14,3,1024]` F32 | same | ok |

`clip.vision.image_size = 672` is informational (training resolution); the
runtime caps an image at 1024 language-model tokens. 927 MiB, uploaded lazily on
the first image request (patch 0006), so a text-only session never pays for it.
`VISION_ENABLED=1` is the default in `config/deepriver.env`.

---

## 6. Tokenizer, chat template, reasoning and tools

* 129,280 tokens, GPT-2 BPE with the `joyai-llm` pre-tokenizer, BOS 0, EOS 1,
  `add_bos = false`, `clean_spaces = false`.
* The chat template embedded in the 1214 GGUF is the same template shipped as
  `chat_template.jinja`; the engine carries its own equivalent and golden tests.
* Reasoning uses `</think>`; thinking is on by default with effort `high`, and
  the runtime supports `--think` / `--reasoning-effort` per the model's own
  `effort_map` (none/minimal/low/medium/high/xhigh/max).
* Tool calls use DeepSeek's native DSML envelope
  (`｜DSML｜`, `<|invoke name="…"|>`, `<|parameter name="…" string="true|false"|>`).
  The tool dialect parser in the engine scans exactly that syntax, including
  partial/streamed calls and JSON-typed parameters. No text substitution is
  used.
* Image placeholder: `<｜end_of_query｜>` (id 129264), matching the engine's
  `kImageToken`.

---

## 7. Context and KV

Native context is 1,048,576 tokens. The runtime stores compressed KV only at
source layers:

| Storage | Layers | Row bytes | Rows per token | Bytes/token |
| --- | --- | ---: | ---: | ---: |
| compressed KV (ratio 2) | 2, 8, 14 | 288 | 1/2 | 432 |
| compressed KV (ratio 1) | 20 | 288 | 1 | 288 |
| index-K (ratio 2) | 2, 8, 14 | 68 | 1/2 | 102 |
| index-K (ratio 1) | 20, 24, 28, 32, 36 | 68 | 1 | 340 |

≈ **1,162 bytes per token** (FP4-compressed rows), i.e. 38 MB at 32K, 1.11 GiB
at 1M. The 128-row sliding window ring is per decoder, not per token.

---

## 8. What is still a risk

The static analysis below was written before the model was loaded. Each item now
carries its runtime status; the evidence is in
[VALIDATION.md](VALIDATION.md).

1. **Runtime only.** Metadata and tensor shapes are necessary, not sufficient.
   **Status:** resolved for load, decode, prefill and greedy equality. The
   checkpoint loads, generates coherent text, and greedy output is
   byte-identical with and without DSpark.
2. **DSpark acceptance.** The drafter's architecture matches, but its
   acceptance rate and the exact target-verification behaviour on 1214 were
   unmeasured. **Status:** measured. Greedy acceptance is 89–96% on code,
   79–87% on reasoning, 44–61% on prose. Sampled equivalence under speculation
   is **not** proven and is not claimed.
3. **Vision.** Projector and runtime shapes match; image quality was unmeasured.
   **Status:** partially resolved. One synthetic 64x64 image was accepted and
   encoded. No real photograph, OCR or chart was tested.
4. **Long context.** The KV accounting is derived from the engine's constants;
   functional behaviour at 128K/1M was unmeasured. **Status:** allocation at
   1,048,576 tokens is verified; retrieval beyond 32K tokens is **not**
   validated. The largest prompt actually prefilled is 32,596 tokens.
5. **Tool calling.** Template and parser agree on syntax; multi-turn agentic
   reliability was unmeasured. **Status:** partially resolved. A single
   `get_weather` call returned valid JSON arguments with
   `finish_reason: "tool_calls"` on the V0.1 binary; no V0.2 tool record and no
   multi-turn reliability campaign exist.
6. **Build.** CMake configured for gfx1151 but the binary had not been compiled
   in that session. **Status:** resolved. The binary builds, installs and runs;
   `build/BUILD-INFO` records version, ROCm path and commit.

None of these risks is hidden behind a placeholder: the affected features are
documented with their limits, and the two unvalidated claims (1M retrieval and
sampled equivalence) are called out explicitly rather than implied.
