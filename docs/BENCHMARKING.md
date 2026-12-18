# Benchmarking

> **v0.5 note.** The v0.5 migration used the same `benchmarks/profile_bench.py` workload set as the v0.4.1 comparison runs (code/prose/reasoning/ocean/agent/prefill at 32K context, greedy, thinking disabled, 85 GiB explicit expert cache) plus the long-context needle, multi-turn agent and cache-restoration probes recorded in `benchmarks/data/20261218-v05-*.json` and `reports/0028-v05-gufo-043-migration.md`. The v0.2/v0.3 protocol below remains the historical baseline protocol.

How the published numbers were produced, how to reproduce each one, and the
rules that keep them honest.

The harness is `benchmarks/campaign.py` (campaign records) and
`bench/bench.py` (single-mode checks). Neither starts, stops or reconfigures
the server; both refuse to run if it is not answering `/health`. Neither
invents a number: every figure is either timed with `time.perf_counter` around
the HTTP exchange or copied from the server's own `usage` counters.

---

## 1. Protocol

| Item | Value |
| --- | --- |
| Sampling | `temperature: 0` (greedy), `top_p: 1.0` |
| Thinking | disabled (`"thinking": {"type": "disabled"}`) |
| Output length | 128 generated tokens per decode measurement |
| Warm-up | 2 runs discarded before 6 measured runs |
| Repeats | 6 measured runs per decode workload |
| Workloads | code, prose, reasoning (fixed prompts, in the script) |
| Prefill sizes | 8,192 / 16,384 / 32,768 requested tokens |
| Cache busting | a unique UUID prefix per prefill request, plus `cache_prompt: false` |
| Report | median, plus min and max; never a single best run |
| Machine | as recorded in `provenance` (see [HARDWARE.md](HARDWARE.md)) |

Why each choice:

* **Greedy.** Decode throughput depends on draft acceptance, which depends on
  the text. Sampling would add variance that is not the thing being measured.
  Greedy also makes two runs comparable byte for byte.
* **Thinking disabled.** Reasoning tokens are generated tokens; leaving
  thinking on makes the effective workload different per prompt.
* **Fixed output length.** A run that stops early has a different amount of
  per-token work in its average.
* **Fixed prompts.** "code", "prose" and "reasoning" are the three constants at
  the top of `campaign.py`. Changing them changes the acceptance rate and
  therefore the throughput.
* **Unique prompt per prefill request.** Without it, a repeat is a cache restore
  and the number is a restore latency, not prefill.

---

## 2. Why warm-up matters

Decode throughput here is dominated by whether the routed experts for the
current text are resident. The cache holds 89.3 GiB of a 123.00 GiB expert set.
The first requests after a load, or after a long prefill, run while the cache
is settling.

Measured, same prompt, same binary:

| Workload | Cold first request | Warm median |
| --- | ---: | ---: |
| code, V0.2 with DSpark | 22.45 | 34.06 |
| prose, V0.2 with DSpark | 15.26 | 21.62 |
| reasoning, V0.2 with DSpark | 23.52 | 31.65 |
| code, V0.2 without DSpark | 18.99 | 19.75 |
| code, V0.1 | 14.90 | 19.07 |

The cold figures are not noise and they are not a bug: they are the same
machine doing more I/O. Reporting them as "decode throughput" without saying
which one it is would misrepresent the system by up to 2x.

Consequences for any measurement:

1. Discard warm-up runs unless you are explicitly measuring cold behaviour.
2. Do not compare a warm number from one build with a cold number from another.
3. Do not start measuring immediately after a 32K prefill; the next several
   requests run at 55–75% of steady state until the cache settles (a process-start effect; a long prefill alone does not cause it).
4. Record the phase (`warmup` or `measured`) with every record. The campaign
   does this per record, and the summary separates `cold_first_tok_s` from the
   warm median.

---

## 3. Reproducing every published number

All commands assume the server is already running with the configuration being
measured, and `cd /opt/deepriver`.

### 3.1 Warm decode (the main table)

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase decode
```

Produces `benchmarks/data/<stamp>-v0.2-dspark-on.json` and appends to
`index.csv`. The `summary` block holds `warm_median_tok_s`, `warm_min_tok_s`,
`warm_max_tok_s`, `warm_n` and `cold_first_tok_s` per workload.

To reproduce the "no DSpark" column, restart with `DSPARK_ENABLED=0` and use a
different tag:

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-off --phase decode
```

To reproduce the V0.1 column, run the V0.1 binary
(`artifacts/v0.1/gufo`), which is the same engine with only patch 0001:

```sh
python3 benchmarks/campaign.py --tag v0.1-baseline-warm --phase decode
```

### 3.2 Cold first request

The `warmup` records are kept precisely so the cold number is reproducible
without a separate mode:

```sh
python3 - <<'PY'
import json, glob
for path in sorted(glob.glob("benchmarks/data/*-v0.2-dspark-on.json")):
    d = json.load(open(path))
    for name, s in d.get("summary", {}).items():
        if isinstance(s, dict) and "cold_first_tok_s" in s:
            print(name, "cold", round(s["cold_first_tok_s"] or 0, 2),
                  "warm", round(s["warm_median_tok_s"], 2))
PY
```

### 3.3 Fresh prefill

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase prefill \
  --prompt-tokens 8192,16384,32768
```

Each record reports `requested_tokens`, the actual `prompt_tokens` and
`prefill_tok_s = prompt_tokens / ttft_s`, with `cached_tokens` expected to be 0.

V0.1 has no campaign prefill record. Its only prefill evidence is
`artifacts/v0.1/deepriver-baseline.log` and the aggregate line in
`artifacts/v0.1/stats-after.txt`, which uses a different protocol and is not
comparable with the table in section 4.

### 3.4 Prompt cache

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase cache
```

Sends a 4,132-token prompt twice (`cache_record`) and reports
`cold_prefill_tokens`, `warm_cached_tokens` and `warm_prefill_tokens`.

### 3.5 Agentic transcript

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase agent --agent-turns 4
```

A system prompt plus a growing transcript, 96 generated tokens per turn. The
record carries `per_turn` entries with `prompt_tokens`, `cached_tokens`,
`generated_tokens`, `turn_s` and `decode_tok_s`, plus `agent_tok_s` for the
whole loop.

### 3.6 Greedy equality between DSpark and non-DSpark

Not a property the summary reports, and it needs two launches of the same
binary. Run the decode phase twice with different tags:

```sh
python3 benchmarks/campaign.py --tag greedy-dspark --phase decode      # DSPARK_ENABLED=1
# restart with DSPARK_ENABLED=0, then:
python3 benchmarks/campaign.py --tag greedy-nodspark --phase decode
```

Each measured record carries `text_sha256`; identical per workload name means
identical text. The comparison script is in
[VALIDATION.md](VALIDATION.md) section 6.

The published evidence is the pair
`artifacts/v0.2/dspark-greedy-correct.json` and
`artifacts/v0.2/nodspark-greedy.json`: ad-hoc captures keyed by workload with
`prompt`, `content`, `usage` and `wall_s`, taken outside the campaign harness.
Their `content` fields match per workload.

### 3.7 Sampled behaviour

`bench/bench.py` always sends `temperature: 0`, so it cannot reproduce this. Send
the request yourself with sampling enabled:

```python
import json, urllib.request
body = {"model": "blackriver-deepriver-flash-1214",
        "messages": [{"role": "user", "content": "Describe the sea at dawn in one paragraph."}],
        "temperature": 0.8, "seed": 42, "max_tokens": 128}
req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
```

Run it once with `DSPARK_ENABLED=1` and once with `DSPARK_ENABLED=0`, same seed
and temperature. The recorded artifacts (`artifacts/v0.2/dspark-sampled.json`,
`artifacts/v0.2/nodspark-sampled.json`) are ad-hoc
`prompt`/`content`/`usage`/`wall_s` records of exactly that comparison at
temperature 0.8 with seed 42, captured outside the campaign harness.

Observed: the text differs between the two configurations. That is **not**
evidence of distributional equivalence and must not be reported as such. See
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) DR-02.

### 3.8 Load, seed and expert-cache behaviour

Not measured by the campaign; read the server log.

```sh
grep 'load_completed'  logs/deepriver.log
grep 'expert seed'     logs/deepriver.log
grep 'Engram table in shard' logs/deepriver.log
grep 'wide_prefill'    logs/deepriver.log
grep 'expert cache total' logs/deepriver.log
tools/stats.py --from-log logs/deepriver.log
```

These produce the load elapsed time, the seed line, the wide-prefill
`map_ms`, and the only expert-cache summary the engine writes (at close).

### 3.9 Engram I/O

```sh
DS41_ENGRAM_STATS=1 ./start.sh --yes --wait
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase prefill \
  --prompt-tokens 16384
grep 'Engram' logs/deepriver.log
```

### 3.10 Live rates

```sh
tools/stats.py
tools/stats.py --watch 10
```

Aggregate prefill/decode rates, TTFT, inter-token latency, prefix-cache hit
rate, and GTT/host memory. These are windowed counters, not a benchmark: do not
mix a `stats.py` rate with a campaign median in the same table.

---

### 3.11 Profile benchmark and Turbo quality comparison (v0.4)

`benchmarks/profile_bench.py` runs one identical workload set against a
running profile: warm-up, three greedy 128-token decode prompts (code, prose,
reasoning, one warm-up plus three measured runs each), the ocean-128 prompt
used for the legacy Turbo evaluation, a four-turn growing agent chat (96 tokens
per turn), and a cold 4,096-token unique prefill. It records the server's own
`usage` counters (including draft tokens/accepted), text hashes and timings.

```sh
./start.sh --yes --wait --profile flash --context 32768
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash --name flash \
  --out benchmarks/data/campaign-v-flash.json
./stop.sh
./start.sh --yes --wait --profile native --context 32768
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash-Native --name native \
  --out benchmarks/data/campaign-v-native.json
./stop.sh
./start.sh --yes --wait --profile turbo --context 32768
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash-Turbo --name turbo \
  --out benchmarks/data/campaign-v-turbo.json
./stop.sh
```

Teacher-forced quality uses `ds41_load_probe --decode IDS --batch --out DIR`
followed by `build/src/tools/models/deepseek41flash/compare_logits.py IDS
REF_DIR RUN_DIR...`; the v0.4 comparison uses the 320-token held-out set
`artifacts/v0.4-turbo/logits-compare-campaign-v.txt` with Native as reference
and Flash/High/Turbo as runs. Greedy executed coding tasks use
`benchmarks/turbo_eval.py --model <served-name> --out <json>`.

## 4. Published numbers and their source

| Claim | Source file |
| --- | --- |
| V0.2 warm decode (DSpark, no DSpark) | `benchmarks/data/*-v0.2-dspark-on.json`, `*-v0.2-dspark-off.json` |
| V0.1 warm decode | `benchmarks/data/20261215-031633-v0.1-baseline-warm.json` |
| Cold first request | the same files, `warmup` records |
| Fresh prefill | `benchmarks/data/20261215-032222-v0.2-dspark-on-prefill.json`, `*-v0.2-dspark-off.json` |
| Prompt-cache restore | `benchmarks/data/*-v0.2-dspark-on*.json` (`prompt-cache` record) |
| Agentic transcript | `benchmarks/data/20261215-032115-v0.2-dspark-on-agent.json` |
| Greedy equality | `artifacts/v0.2/dspark-greedy-correct.json`, `artifacts/v0.2/nodspark-greedy.json` |
| Sampled behaviour | `artifacts/v0.2/dspark-sampled.json`, `artifacts/v0.2/nodspark-sampled.json` |
| Engram I/O | server log of the instrumented run; `artifacts/v0.2-prefill32k-engram.json` for the request |
| Wide-prefill map latency | server log lines `event=wide_prefill_acquire` |
| Load and seed | server log lines `load_completed`, `expert seed` |
| Vision | `artifacts/v0.2-vision.json` |

Values as published:

| Workload | V0.1 | V0.2 no DSpark | V0.2 DSpark |
| --- | --- | --- | --- |
| code | 19.07 (16.997–19.157) | 19.75 (19.559–20.062) | 34.06 (28.115–34.146) |
| prose | 18.96 (18.858–19.198) | 19.69 (19.481–19.779) | 21.62 (21.077–21.765) |
| reasoning | 18.58 (18.516–18.669) | 19.42 (19.347–19.538) | 31.65 (30.916–31.823) |

(tokens/s, median of 6 measured runs, minimum–maximum in parentheses.)

Acceptance, greedy: code 89–96%, reasoning 79–87%, prose 44–61%.

---

## 5. Record schema

One JSON file per campaign run:

```jsonc
{
  "provenance": {
    "tag": "v0.2-dspark-on",
    "timestamp": "2026-12-15T03:02:22+0000",
    "git_commit": "<40 hex>",
    "git_describe": "<tag>-<n>-g<sha>[-dirty]",
    "engine_version": ["gufo version 0.43.0-deepriver (b4ffa66…)"],
    "engine_binary_sha256": "<64 hex>",
    "model_manifest_sha256": "<64 hex of config/model-manifest.json>",
    "server_cmdline": "<the running server's /proc/<pid>/cmdline>",
    "hostname": "<platform.node()>",
    "kernel": "<uname -r>",
    "distribution": "<platform string>",
    "machine": "<uname -m>",
    "cpu": "<model name from /proc/cpuinfo>",
    "hip_version": "<hipconfig --version>"
  },
  "measurement": {
    "phase": "all|prefill|decode|agent|cache",
    "decode_tokens": 128,
    "repeats": 6,
    "warmup": 2,
    "agent_turns": 4,
    "sampling": {"temperature": 0.0, "top_p": 1.0},
    "thinking": "disabled",
    "cache_busting": "unique UUID prefix per prefill request"
  },
  "records": [ ... ],
  "summary": { ... }
}
```

`server_cmdline` and `hostname` are recorded for provenance and must be
sanitized before publishing. This documentation uses `/opt/deepriver` and
`<host>` for that reason.

### 5.1 Record types

**decode**

| Field | Meaning |
| --- | --- |
| `workload` | `"decode"` |
| `name` | `code-greedy` / `prose-greedy` / `reasoning-greedy` |
| `prompt_tokens` | from `usage.prompt_tokens` |
| `generated_tokens` | from `usage.completion_tokens` |
| `ttft_s` | wall time to the first content or reasoning delta |
| `total_s` | wall time for the whole exchange |
| `decode_tok_s` | `generated_tokens / (total_s - ttft_s)` |
| `reported_tok_s` | `usage.completion_tokens_per_second` (engine-side) |
| `cached_tokens` | `usage.cached_tokens` |
| `draft_tokens`, `draft_tokens_accepted` | DSpark counters |
| `draft_acceptance_pct` | `100 * accepted / drafted`, null when no drafts |
| `effective_tokens_per_round` | `generated / (drafted / 6)`, a rough rounds estimate |
| `sampling` | `{temperature, max_tokens}` |
| `text_sha256`, `text_excerpt` | output identity and a 160-character excerpt |
| `repeat`, `phase` | run index and `warmup` / `measured` |

**prefill**

`workload`, `name` (`fresh-<n>`), `requested_tokens`, `prompt_tokens`,
`ttft_s`, `total_s`, `prefill_tok_s`, `cached_tokens`.

**agent**

`workload`, `name`, `turns`, `prompt_tokens`, `generated_tokens`, `total_s`,
`agent_tok_s`, `per_turn[]` (each `turn`, `prompt_tokens`, `cached_tokens`,
`generated_tokens`, `turn_s`, `decode_tok_s`).

**prompt-cache**

`workload`, `name` (`repeat-4k`), `prompt_tokens`, `cold_prefill_tokens`,
`warm_cached_tokens`, `warm_prefill_tokens`.

### 5.2 CSV index

`benchmarks/data/index.csv` is append-only, one row per record:

```
tag,timestamp,git_commit,workload,name,prompt_tokens,generated_tokens,ttft_s,
total_s,decode_tok_s,prefill_tok_s,cached_tokens,draft_tokens,
draft_tokens_accepted,draft_acceptance_pct,source
```

`source` is the JSON file name, which is how a CSV row is traced back to its
provenance. Do not edit rows; add a new campaign instead.

---

## 6. Adding a new record

1. Run the campaign against the server you actually want to describe.
2. Choose a tag that states the configuration, not the result: `v0.2-dspark-on`
   is useful, `v0.2-fast` is not.
3. Let the script write the file. Do not hand-edit numbers into it.
4. Sanitize before publishing: the `server_cmdline` and `hostname` fields
   contain machine-specific strings.
5. Append a row to your reporting table with the source file name next to it.
6. If you add a new workload or phase, add it to `campaign.py` and to section
   5.1 here in the same change.

Minimal example of a one-off measurement that is still traceable:

```sh
python3 bench/bench.py --mode decode --max-tokens 256 --runs 3 \
  --label my-config --json-out artifacts/my-config-decode.json
```

`bench/bench.py` writes `config`, `results`, `summary` and `measured_at`, but
not provenance. It is suitable for a smoke test or an A/B check; publish
campaign records when you want a number other people can reproduce.

---

## 7. Rules for reporting results honestly

1. **State the warm or cold state.** A number without it is ambiguous.
2. **Report the median and the range**, with `n`. Never the best run.
3. **Never compare across cache states.** Cold versus warm is up to a 2x
   difference.
4. **Never compare across protocols.** `stats.py` windowed rates, a
   `bench.py` run and a campaign median are three different measurements.
5. **Record the configuration with the number**: context, sessions, profile,
   expert-cache GiB, DSpark on/off, vision on/off, acceptance, engine binary
   sha256, model manifest digest.
6. **Do not extrapolate.** A 128-token code run is not "coding throughput" in
   general, and a repetitive prompt that triggers prompt lookup inflates decode
   through copied n-grams. Prompt-lookup acceptance is counted separately
   (`gufo_spec_lookup_*`) for exactly this reason.
7. **Do not attribute a combined effect to one patch.** DSpark's gain is
   0002 + 0004 together; no per-patch share was isolated.
8. **An empty cell is unmeasured, not zero.** V0.1 prefill, thermal behaviour,
   1M retrieval and sampled equivalence are unmeasured; say so.
9. **Do not publish a hostname, username or absolute home path.** Sanitize
   `provenance` first.
10. **Do not describe sampled speculative decoding as exact.** Greedy equality
    is measured; sampled equivalence is not.

---

## 8. Reporting template

```
build:         gufo 0.43.0-deepriver (b4ffa66…) + patches 0001-0004
binary sha256: <64 hex>
profile/cache: maximum, <n> GiB (<n> % of the 123.00 GiB routed experts)
context:       1048576, sessions 1
DSpark:        on, acceptance <xx.x>% (code/prose/reasoning: <a>/<b>/<c>)
prefill:       <n> tok/s (32,596-token prompt, single fresh pass)
decode warm:   <n> tok/s (median of 6, 128 tokens, TTFT <n> s)
decode cold:   <n> tok/s (first request after load)
cache:         <n> of <n> prompt tokens restored, <n> ms
expert cache:  <n>% route hits, <n> MiB read/token at warm decode
source:        benchmarks/data/<file>.json
```
