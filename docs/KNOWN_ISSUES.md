# Known issues and limitations

Every item here is a real property of this build, measured or directly
observed. Nothing in this list is a placeholder, and nothing is listed as fixed
unless it was. "Tracking" is the local identifier used across this doc set; it
is not a bug number in an external tracker.

Severity: **high** = changes what the server is usable for; **medium** = affects
a workflow or a number; **low** = cosmetic or bounded.

| ID | Issue | Severity | Status |
| --- | --- | --- | --- |
| DR-01 | Expert cache does not settle immediately after a long prefill | high | open, measured |
| DR-02 | Sampled decoding under speculation is not proven distributionally equivalent | high | open, by design |
| DR-03 | Vision verified on one synthetic image only | medium | open, measured |
| DR-04 | One session; no batching | high | open, by design |
| DR-05 | Disk prompt cache writes about 12 MB per short request | low | open, measured |
| DR-06 | Host RAM headroom depends on the memory profile (4 GiB maximum, 12% of RAM workspace) | medium | open, by profile |
| DR-07 | DSpark is useless, and can be slower, on low-acceptance prose | medium | open, measured |
| DR-08 | Long-context retrieval is single-fact only (validated 32K–1M, depth 0.5 at 1M in v0.5) | medium | validated-with-limits |
| DR-09 | First load takes 92–102 s and is SSD-bound | low | open, measured |
| DR-10 | Wide prefill maps up to 9.5 GiB (partial, prompt-sized) while a long prompt runs | low | open, budgeted 9.5 GiB |
| DR-11 | No thermal or power data | low | open, not measured |
| DR-12 | A second GPU workload collapses the expert cache | medium | open, gated by preflight |
| DR-13 | Custom v0.4 LoRA attention guard | low | **superseded** in v0.5 by upstream request-scoped LoRA |
| DR-14 | Adapter and MXFP8 validation covers a fixed task battery, not a corpus | medium | open, measured |
| DR-15 | Decode throughput varies with cache warmth and draft acceptance | high | open, measured |
| DR-16 | Prefill of a long new prompt is SSD-bound at about 15 MiB of expert reads per token | high | open, measured |
| DR-17 | The launcher must provide the ROCm library path, or session creation fails | high | **fixed** in 0.3.2 |

---

## DR-01 — The first requests of a session run below steady state

**Symptom.** The first decode requests after a process start decode at about
55–75% of the warm figures: measured 27.8 tok/s code, 13.7 tok/s prose and
21.3 tok/s reasoning on the first request of a session, against 36.0 / 21.2 /
30.3 warm (`benchmarks/data/20261215-053434-v0.3-baseline.json`). Throughput
recovers within a few requests as the cache settles on the workload.

**Correction.** Earlier revisions of this page, and of the README, blamed a
long prefill. That was wrong. `benchmarks/regression_probe.py` runs ten decodes
immediately after a fresh 32K prefill and measures 35.7–38.4 tok/s with no
recovery ramp; see `reports/v03-investigation.md` §3. The effect is the process
start, not the prefill.

**Impact.** The first agent turn of a session is 25–45% slower than the rest.
A benchmark that starts measuring immediately after a load reports a number
well below steady state, and two runs can differ by more than the effect being
tested.

**Why.** The cache is seeded at load from the built-in global expert ranking
(11,124 of 15,360 experts, 72%), not from this workload's routing. The first
requests admit the experts the workload actually uses; until that converges,
some routes miss and each miss reads a full expert (≈8.2 MB). At the production
cache size the steady state is 99.5% route hits and 4.2 MiB read per token;
shrinking the cache to 40 GiB takes the same workload to 87–91% hits and
270 MiB per token (`reports/v03-investigation.md` §5).

**Workaround.** Discard the first two requests after a process start before
measuring, which is what `benchmarks/campaign.py` does (`--warmup 2`). This is what `benchmarks/campaign.py` does
(`--warmup 2`). For interactive use, accept the slow first turn; nothing is
misconfigured.

**Tracking.** DR-01. A per-request residency reset (re-seeding after a large
prefill) would change eviction policy and needs its own measurement; it is not
implemented.

---

## DR-02 — Sampled decoding under speculation is not proven distributionally equivalent

**Symptom.** With `temperature > 0`, the same prompt and seed produce different
text with DSpark enabled and disabled. Coherence looks normal in both.

**Impact.** There is no evidence that the sampled distribution under
speculation matches the non-speculative distribution. Greedy output is
byte-identical (that is measured and recorded), but greedy is not sampling.

**Workaround.** For any result that must be reproducible, use `temperature: 0`.
For sampled use, treat the output as sampled from an unverified sampler.

**Status.** Open by design. The RNG streams differ between the two paths, so a
difference is expected and is not itself evidence of a defect; equally, no test
was run that could detect one. Do not describe sampled speculation in this
project as exact or equivalent. A real test needs many seeds plus a divergence
metric, or logit-level comparison.

**Tracking.** DR-02.

---

## DR-03 — Vision verified on one synthetic image only

**Symptom.** The image path accepts a base64 data URL, expands the placeholder
span, uploads the tower on first use (patch 0006) and returns HTTP 200. It was
exercised with one synthetic 64x64 image.

**Impact.** Image understanding quality is unknown. No photograph, no OCR, no
chart, no multi-image request, no comparison against another engine was run.

**Workaround.** None needed to use the feature; treat the output as unvalidated.
Set `VISION_ENABLED=0` if you only need text, which also returns 927 MiB
(1.41 GiB with scratch) to the expert cache.

**Tracking.** DR-03.

---

## DR-04 — One session; no batching

**Symptom.** `--sessions 1`. A second request waits until the first finishes.
`/metrics` shows `llamacpp:requests_deferred` climb; `/slots` shows one slot.

**Impact.** No concurrent users, no parallel agent subagents, no request
interleaving. The engine supports batched multi-token decode internally
(`batched_multi_token_decode_max_width = 8`) but that is draft verification, not
multi-client batching.

**Workaround.** Serialise clients through a queue in front of the server. Do not
raise `--sessions` without re-running the memory planner: KV is charged per
session, and a second 1M session costs another 1.14 GiB plus its own state.

**Tracking.** DR-04.

---

## DR-05 — Disk prompt cache writes about 12 MB per short request

**Symptom.** Each short request queues roughly 12 MB of prompt-cache writes
(the server log records `cache_disk_queued_bytes`, e.g. 12236404 on a 471-token
request).

**Impact.** A few thousand short requests write tens of GiB. On a shared drive
this competes with expert streaming, which is the throughput-critical path.

**Workaround.** The retained budget is capped at 32 GiB (`CACHE_DISK_BYTES`).
Set `CACHE_DISK=` (empty) in `config/deepriver.env` to disable persistence
entirely; sessions then only restore from RAM. There is no "write on idle only"
switch.

**Tracking.** DR-05.

---

## DR-06 — Host RAM headroom is set by the memory profile

**Symptom (historical v0.2 maximum profile).** After load: RSS 96,678 MiB and
`MemAvailable` 4,872 MiB. Log lines during operation record
`host_available_mib` around 4,500–5,100. In v0.5 the planner also reserves
256 MiB `EngramRowCache`, up to 9.5 GiB 16K wide-prefill scratch and LoRA
factors; the workspace profile keeps 12% of RAM (at least 12 GiB).

**Impact.** The desktop, a browser or a build can push the machine into
reclaim, which slows prefill and can make the wide-prefill acquire fail (the
session then falls back to the narrow batch). It is not a crash, but a
different performance regime.

**Why.** The `maximum` profile deliberately leaves 4 GiB of host headroom and
2 GiB of GTT reserve, and the expert cache takes the rest. That is the design,
not an oversight.

**Workaround.** `MEMORY_PROFILE=performance` (6 GiB headroom, 85 GiB cap),
`balanced` (8 GiB, 64 GiB) or `safe` (16 GiB or 12% of RAM, 32 GiB). All are
one config line, and none changes the model. Close other heavy processes before
a long prefill.

**Tracking.** DR-06.

---

## DR-07 — DSpark is useless, and can be slower, on low-acceptance prose

**Symptom.** Prose acceptance is 44–61%, against 89–96% for code and 79–87% for
reasoning. Warm prose decode with DSpark is 21.62 tok/s versus 19.69 without —
a small gain. The cold prose first request was *slower* with DSpark: 15.26
tok/s against 19.43 without.

**Impact.** On prose-heavy work the drafter spends target cycles verifying
drafts that are rejected. On a cold cache the overhead is not recovered.

**Workaround.** Disable DSpark (`DSPARK_ENABLED=0`) for prose-only workloads;
it also returns 7.92 GiB of drafter weights to the expert cache. Keep it on for
code and reasoning.

**Tracking.** DR-07. v0.4/v0.5 add adaptive DSpark depth (learned confidence,
top1–top2 logit margin and target cache residency), which reduces but does not
eliminate low-acceptance prose cost; per-request acceptance is reported in
`usage.draft_tokens` and `usage.draft_tokens_accepted`.

---

## DR-08 — Long-context retrieval is single-fact only (v0.5 validated through 1M)

**Status.** v0.5 Native passed single-fact needle retrieval at 32K (3/3 depths
0.1/0.5/0.9), 64K (3/3), 128K (1/1), 256K (1/1) and 1M (1/1 at depth 0.5;
1,042,076 tokens, TTFT 1,653.9 s = 630.1 tok/s), plus disk cache restore
(5.65 s for 31,830/31,833 tokens) and a 4-turn 32K-document agent workload.
Raw records: `benchmarks/data/20261218-v05-needle-native-*.json`,
`20261218-v05-cache-restore-native.json`,
`20261218-v05-long-agent-native.json`.

**Limit.** This is single-fact retrieval at tested depths, not general
long-context quality; multi-fact synthesis, ordering, position sensitivity and
other 1M depths remain unmeasured. The 1M prefill also took ~27.6 min and
read ~2.5 TB through the 64 GiB expert cache on Native.

**Tracking.** DR-08.

---

## DR-09 — First load takes 92–102 s and is SSD-bound

**Symptom.** `load_completed` elapsed 91,687 ms and 101,981 ms in two runs.
The seed phase alone is 79.51 s (61.64 s mapping, 17.87 s reading 88.96 GiB).

**Impact.** A restart costs over a minute before `/ready`. `start.sh --wait`
waits up to `LOAD_TIMEOUT` (900 s); a client that assumes fast startup will time
out.

**Workaround.** Use `--wait`, or poll `/ready`. Keep the model files on NVMe;
on a slower device the seed grows proportionally.

**Tracking.** DR-09.

---

## DR-10 — Wide prefill maps up to 9.5 GiB transiently (v0.5: partial, released per prompt)

**Symptom.** While a long prompt runs, upstream's partial mapping maps the extra
rows up to 16,384 rows (about 2.1 GiB for a 4K prompt, up to ~9.5 GiB for a
>=16K prompt; measured 9358–9574 MiB at 32K–1M context). The mapping is
released when the prompt ends; the v0.4 30-minute persistent retention is
superseded.

**Impact.** A long prompt needs wide-row memory; BlackRiver's always-on wide
policy maps it even on cache-heavy models. `tools/memory_budget.py` reserves
the 9.5 GiB worst case in the cache calculation so RuntimeAdmission headroom is
not consumed; if host memory is tight the store gives memory back.

**Workaround.** None exposed. Lower context/prefill batch or restart to drop
the mapping; this is a deliberate performance choice.

**Tracking.** DR-10.

---

## DR-11 — No thermal or power data

**Symptom.** No temperature, package power or clock measurement exists for this
machine in this repository.

**Impact.** Sustained-load throttling is unquantified. A 10-minute prefill loop
may behave differently from a 30-second benchmark, and no run here went long
enough to find out.

**Workaround.** None. Treat all published figures as short-run figures.

**Tracking.** DR-11.

---

## DR-12 — A second GPU workload collapses the expert cache

**Symptom.** With ComfyUI resident, the preflight computes a much smaller cache
and, without `--allow-coexist`, refuses to start (exit 6). With coexistence
forced, the resolved cache can fall to a few GiB and decode drops toward
SSD-bound rates.

**Impact.** The machine is effectively single-workload at the `maximum`
profile.

**Workaround.** Stop the other workload yourself, or start with
`--allow-coexist` and a smaller profile and accept the throughput loss. The
launcher never stops or reconfigures the other process.

**Tracking.** DR-12.

---

## Not issues, but often mistaken for them

| Observation | Explanation |
| --- | --- |
| `usage.draft_tokens` is 0 | DSpark is off, or the prompt is too short to draft |
| Disk cache is not reused after a config change | Intentional: incompatible state is invalidated, not restored |
| `expert cache total` only appears at shutdown | The summary is written when the store closes; `/metrics` has no live family for it |
| Load prints `expert seed …` before `load_completed` | The seed runs before the loader finishes; it is part of load time |
| `stop.sh` refuses to kill a pid | The identity check failed; the printed command line belongs to another process |

---

## DR-13 — Historical v0.4 custom-LoRA wide-batch attention guard (superseded)

**Was.** The v0.4 custom LoRA runtime had an FP16 attention output projection
branch that could skip a dense adapter delta on wide batches; v0.4 guarded it
with `lora_wants_attn`.

**v0.5 status.** The custom LoRA runtime (`DS41_LORA`, patches 0008–0013/0015)
is retired. Upstream Gufo 0.43.0 request-scoped LoRA supplies its own fused
attention/dense paths and cache identity; the shipped rank-1 adapter was
validated on native prefill/decode at scales 0/0.5/1 and subsets/combined with
no nonfinite logits.

## DR-14 — Adapter and MXFP8 validation coverage

**Property.** Native-adapter inference is validated on six prompts (coding,
reasoning, prose, calculus, structured output, constrained instruction) with
byte-identical speculative and serial output across three processes, and the
MXFP8 Engram table on the same six. Neither has been run through the benchmark
corpus or a scored quality comparison.

**Consequence.** The features are usable and the arithmetic is verified, but
"validated" here means "no divergence on a fixed task battery", not "qualified on
a representative workload". `docs/VALIDATION.md` lists every task and
`reports/v03-lora-status.md` and `reports/v03-mxfp8-engram.md` state which prompts
were used.

## DR-15 — Decode throughput moves run to run

**Property.** Five consecutive 256-token generations on one prompt give 13.5 to
19.7 tok/s on an otherwise idle machine. The spread tracks speculative
acceptance (214/358 against 135/280 between two profiles) rather than the Engram
table or the adapter.

**Consequence.** Single-request decode figures are not comparable. Report
medians with ranges, as `docs/BENCHMARKS.md` now does, and do not read a 2 t/s
difference between two runs as an effect.

## DR-16 — A long new prompt is I/O bound, not compute bound

**Symptom.** A 1,485-token prompt that the expert cache has not seen took **49 s** to
its first token while the engine's own `prefill_ms` reported 4.2 s: the rest was
time spent waiting for expert reads. The same prompt sent again was answered in
0.7 s with `cached_tokens = 1485`.

**Cause.** Prefill reads the routed experts each new token needs, and this build
reads about **15 MiB per token** (99.3% route hits, 24 routes and 9.6 reads per
token). A 1.5k-token prompt therefore pulls roughly 22 GB through the SSD. Short
prompts do not show it: a 15-26 token prompt returns its first token in 0.5-0.8 s,
which is why a footer can read "7 tok/s prefill" for seven new tokens.

**Consequence.** Earlier figures of 584-869 tok/s prefill in these reports were
measured on prompts whose expert set was already resident; they describe the
cached regime, not a cold long prompt. Both numbers are real, and quoting only
the first was misleading. Treat first-token latency as a function of prompt
length and cache residency, not as a single throughput figure.

**Next.** The lever is the read volume per token: fewer bytes per expert
(cheaper quantisation of the routed experts is excluded by policy), better reuse
across tokens in a batch, or prefetch that actually overlaps the reads. Nothing in
this release changes it.

## DR-17 — A launcher without the ROCm library path cannot create a session

**Symptom.** Starting the engine from an application that does not inherit a
login shell's `LD_LIBRARY_PATH` fails during session creation with
`ds41: decoder allocation failed`, roughly 13 s after the model begins loading,
while the identical command typed into a terminal succeeds. The log stops one
line earlier than a successful start: the `batch scratch … 1400 MiB` allocation
never happens.

**Cause.** The 1.4 GiB batch scratch is a shared allocation that only succeeds
when the process resolves the ROCm runtime libraries through the search path a
login shell provides. The binary links ROCm by rpath, so it starts either way;
without the path, the large allocation fails.

**Fixed.** `start.sh` now prepends the discovered ROCm library directories
(`$ROCM_PATH/lib`, `/opt/rocm/core-*/lib`, `/opt/rocm/core-*/lib/llvm/lib`, or
`ROCM_LIB_PATHS`) to `LD_LIBRARY_PATH` when they are missing, so the launcher no
longer depends on who started it. Verified by starting with `env -i` and a
minimal environment: the scratch allocation now happens and the model loads.
