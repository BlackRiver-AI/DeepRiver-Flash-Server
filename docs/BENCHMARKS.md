# Benchmarks

Aspirational targets for a validated 1214 run: **20–30 tok/s decode with
DSpark**, **900–1,200 tok/s prefill**, all 384 experts, 1M context, reliable
long agent sessions. They are targets, not claims.

No benchmark has been run on this checkpoint. `bench/` records real server
counters and refuses to run against a server that is not up.

---

## 1. What must be measured, and how

| Workload | Mode | Shape | Notes |
| --- | --- | --- | --- |
| Prefill | `bench/bench.sh prefill` | 2K/8K/32K prompt, 1 output token | prompt tokens/s from `usage.prompt_tokens` |
| Decode (AR) | `decode` | short prompt, 128–512 output | TTFT + decode tokens/s |
| Decode (DSpark) | `decode` (default now has DSpark on) | same | compare same prompts; `bench.py` records `draft_acceptance_pct` from `usage.draft_tokens_accepted` |
| Expert cache cold | first request after restart | 2K prompt | hit/miss counters from `/metrics` |
| Expert cache warm | repeat after 10 requests | 2K | same request, compare |
| Prompt-cache hit | `cache` | identical prompt twice | `cached_tokens` in usage |
| Long agent turn | `agent --turns 6` | 6 tool turns | prompt growth, total tokens/s |
| Tool call correctness | `tools` | one function | `valid_json_arguments` must be true |
| Vision overhead | `vision --image` | 672–1344 px | compare TTFT with text-only |
| SSD throughput | `fio`/`dd` read-only on a spare region, or server counters | 1 MiB random | never run while ComfyUI is streaming its own files |

## 2. Protocol

1. One change at a time: profile, context, sessions, DSpark, vision.
2. Fix `temperature: 0`; decode rate depends on acceptance, which depends on
   text, so use the same prompts when comparing.
3. Discard the first run after a restart (cold expert cache) unless measuring
   cold.
4. Report median of 3 runs, plus min/max; never a single best run.
5. Record alongside every number: context, sessions, profile, expert cache
   GiB, DSpark on/off, acceptance rate, cache hit rate, prompt/completion
   tokens, server build (`build/BUILD-INFO`).
6. Separate **prompt lookup** from general generation: repetitive prompts
   inflate decode through copied n-grams, and that is not coding throughput.
7. Do not extrapolate a repetitive 100-token run into a general performance
   claim.

## 3. Example session

```sh
# server started with EXPERT_CACHE_BYTES chosen and DSPARK_ENABLED=1
bench/bench.sh prefill --prompt-tokens 2048 --runs 3
bench/bench.sh decode  --max-tokens 256  --runs 3
bench/bench.sh cache   --prompt-tokens 4096
bench/bench.sh tools
bench/bench.sh agent   --turns 6
curl -sS http://127.0.0.1:8091/metrics | head -40
```

Results land in `bench/results/*.json` with the full request configuration.
`tools/stats.py --watch 10` adds live prefill/decode rates, TTFT, ITL, lookup
acceptance, prefix-cache hit rate and GTT/host memory; `docs/METRICS.md` lists
which counters exist and which are shutdown-only.

## 4. Reporting template

```
build:        <upstream commit> + patches, BUILD-INFO
profile/cache: safe, 32.0 GiB (26.0 % of experts)
context:      32768, sessions 1
DSpark:       off | on, acceptance xx.x %
prefill:      xxxx tok/s (median of 3, 2048-token prompt)
decode AR:    xx.x tok/s (median of 3, 256 tokens, TTFT x.xx s)
decode DSpark:xx.x tok/s (median of 3, acceptance xx.x %)
expert cache: hit xx.x %, reads xx GiB, SSD xx MiB/s
```

An empty slot is an unmeasured capability, not a zero.
