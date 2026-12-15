# Native MXFP8 Engram: verification and selection

Status: the external table is selectable, validated, and measured. It is a
**different, finer table** than the IQ4_NL one inside the checkpoint, and it
costs about twice the cold prefill time. Nothing here has been merged to `main`.

Branch: `feature/native-mxfp8-engram` (work also lands on
`feature/deepseek-native-lora`, from which this branch is cut).

## 1. What the file is

| property | value |
| --- | --- |
| path | `…/DeepSeek-V4.1-Flash-1214-engram-MXFP8/…-engram-MXFP8.gguf_file` |
| bytes | 202,758,032,592 (188.83 GiB) |
| SHA-256 | `74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80` |
| publisher's LFS SHA-256 | `74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80` |

The local digest was computed over the whole file and **matches the publisher's
LFS object id exactly**, so the download is complete and untampered. The length
is also exact: 192 B of GGUF header plus 196,613,849,600 values at 33/32 bytes
per value is 202,758,032,592 B, with no slack.

Header: GGUF v3, one tensor, three metadata keys.

```
split.no               0
split.count            1
split.tensors.count    1043
per_layer_token_embd.weight   dims [256, 768022850]   type 43   offset 0
```

The checkpoint's own Engram shard (shard 3 of 7) carries the **same tensor name
and the same dimensions**, with `type 20` (IQ4_NL), `split.no = 2`,
`split.count = 7`, `split.tensors.count = 1043`. Because the tensor count
matches the backbone's, `engram_open`'s build check accepts the file, and its
geometry check (`[head_dim, sum(bucket_counts)]` = `[256, 768022850]`) passes.

Type 43 is MXFP8: an E8M0 block exponent and 32 E4M3FN codes per 32 values,
33 bytes per block, 264 B per 256-value row (IQ4_NL needs 144 B).

## 2. Does it recover precision?

This is the question the campaign asked and it deserves a measurement rather
than an assumption. The publisher also ships BF16 (393.2 GB), IQ4_NL (110.6 GB),
Q5_K (135.2 GB), Q6_K (161.3 GB) and Q8_0 (208.9 GB) tables of the same tensor,
so the family is a set of quantisations of one source, most likely the BF16
table.

If MXFP8 had been produced by re-encoding the *IQ4_NL* table, every value would
sit on the IQ4_NL lattice: each block is `d * k` with `d` an FP16 scale and `k`
one of sixteen integers, and no code is zero. Measured over the first 100,000
blocks (3.2 M values) of both files at the same offset:

| measurement | result | reading |
| --- | --- | --- |
| MXFP8 value within 10% of an IQ4_NL lattice point | 54.2% | not a re-encode |
| within 25% | 82.1% | |
| inside the codebook's 1→13 gap (no code exists there) | 14.6% | impossible for a re-encode |
| sign agreement where both are nonzero | 96.7% | 3.3% of signs differ |
| exact zeros in MXFP8 / in IQ4_NL | 28 / 0 | IQ4_NL has no zero code |
| relative RMS difference between the two | 7.6% | |

Fourteen percent of MXFP8 values fall in the interval where IQ4_NL has no code
at all, and three percent disagree in sign. A re-encode cannot do that. The
MXFP8 table therefore carries information the IQ4_NL table lost, which is what
one expects if both were quantised from a common higher-precision source and
MXFP8 kept more of it.

That is a statement about the *table*, not about model quality. See §5.

## 3. Selection

`DS41_ENGRAM_PATH` names an external table:

```sh
DS41_ENGRAM_PATH=/path/to/…-engram-MXFP8.gguf_file ./start.sh
```

Unset means the checkpoint's own table, which stays the default. The backbone
files are untouched: no copy, no conversion, no rebuild, and both tables remain
usable independently. Validation happens before inference and fails with a
reason rather than a wrong answer:

- the file must be a GGUF shard holding exactly the Engram table tensor;
- its `[head_dim, rows]` geometry must be identical to the checkpoint's table,
  so the hash bucket indices keep pointing at the same rows;
- the row type must be one the row reader decodes (Q8_0, Q2_K, Q4_K, Q5_K,
  Q6_K, IQ4_NL, MXFP4, MXFP8);
- `engram_open` then re-checks `split.tensors.count` against the backbone and
  the second dimension against the metadata's bucket counts.

Startup log:

```
ds41: Engram table overridden: …-engram-MXFP8.gguf_file (type 43, 188.83 GiB) replaces shard 3 of 7
ds41: … Engram …-engram-MXFP8.gguf_file (shard 3 of 7, 188.83 GiB, 264 B rows, read from disk)
```

## 4. Cache isolation

The Engram table changes the tokens the model emits, so it belongs in the
effective model identity. It is now a component of the prompt-cache key:

```
adapters=none engram=embedded
adapters=lora-fnv1a=431fbd8382884527;bytes=459721984;scale=1.0000 engram=external;bytes=202758032592;head=65536;fnv1a=46b08b24ba129477
```

Hashing 188 GiB at every start is not an option, so the key is the table's byte
size, the length and FNV-1a digest of its 64 KiB header block (which carries the
tensor type, geometry and split metadata). The two tables published for this
checkpoint differ in row type and size, so they cannot share a checkpoint; a
third table that matched all of size, header and geometry would have to be a
byte-identical rewrite of the same layout. The assumption is deliberate and
documented because the alternative — a full digest per start — costs minutes.

This line is also logged at startup (`ds41: cache identity …`), so the effective
configuration is visible instead of inferred from a miss.

## 5. Measured cost

**Correction.** The first measurement in this report claimed a 2.0x cold-prefill
cost (220 ms vs 443 ms for 2173 tokens). That measurement was wrong: it read
`prefill_ms` on a request whose prompt was already in the process's component
cache, so it timed part of a prefill and reported it as the whole. The figures
below replace it, and the method is stated so it can be checked.

Method: one fresh process per profile, disk tier disabled, a **previously unseen
prompt** for every measurement (`cached_tokens = 0`, `cache_hit = false`),
`max_tokens = 8`, and the engine's own `prefill_ms` cross-checked against
`ttft_ms` and wall clock. Two sizes, because throughput rises with batch size as
the expert reads amortise.

| table | prompt | chunks | `prefill_ms` | tok/s (prefill_ms / ttft / wall) |
| --- | ---: | ---: | ---: | --- |
| IQ4_NL | 1,762 | 2 | 3,019 | 584 / 582 / 498 |
| IQ4_NL | 7,012 | 5 | 8,285 | 846 / 846 / 810 |
| MXFP8 | 1,762 | 2 | 2,975 | 592 / 591 / 502 |
| MXFP8 | 7,012 | 5 | 8,071 | 869 / 868 / 831 |

**Caveat, added after the fact.** Those figures are for prompts whose expert set
was already resident. A long prompt that the expert cache has not seen is I/O
bound: a 1,485-token prompt measured **49 s** to first token, and the same prompt
repeated measured 0.7 s. See `docs/KNOWN_ISSUES.md` DR-16. Both regimes are real;
only the cached one is a throughput figure.

Cold prefill on resident experts is therefore **500-870 tok/s**, not 10,000, and the two tables are
**within 1-3% of each other at both sizes** - not a 2x difference. That is what
one expects: prefill is dominated by routed expert weights, and the Engram rows
it adds are 7 KB (IQ4_NL) or 12.7 KB (MXFP8) per token against gigabytes of
expert reads.

Decode, five measured generations of the same 256-token request after a warm-up:

| profile | median | range | accepted/drafted |
| --- | ---: | --- | --- |
| DeepRiver-V4.1-Flash (IQ4_NL) | 17.70 t/s | 13.51-19.54 | 214/358 |
| DeepRiver-V4.1-Flash-High (MXFP8) | 18.88 t/s | 13.59-19.66 | 135/280 |

The ranges overlap almost completely, so there is **no measurable decode
difference** either. Run-to-run variance on this machine is about +-3 t/s and
tracks draft acceptance, not the table.

Nothing is resident from either table, so the GPU memory difference is zero: the
earlier assumption that a higher-precision table would consume GPU memory is
wrong for this engine.

## 6. What is not done

- No quality claim. Establishing whether MXFP8 is *better* needs a scored
  comparison (perplexity on held-out text, or reference-logit agreement), which
  needs the reference logits the campaign does not have locally. The honest
  statement today is: the table carries more information; whether that shows up
  in answers is unmeasured.
- No long-context retrieval comparison between the tables.
- No DSpark acceptance campaign at scale (the numbers above are one request).
- The 2× prefill cost may be reducible: the row reader currently dequantises
  every row on the host, and an MXFP8 row is larger. That is the next
  optimisation candidate if the High profile is adopted.
