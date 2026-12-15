# Benchmark data

Every file here is a raw record produced by `benchmarks/campaign.py` or
`benchmarks/verify_features.py` on the development machine. Nothing is edited
by hand. Each JSON carries a `provenance` block (git commit, engine version,
engine binary SHA-256, model manifest digest, the exact server command line,
kernel, CPU, HIP version) and a `measurement` block (phase, warm-up count,
repeats, sampling, thinking mode).

`index.csv` is an append-only index of every record ever written; the JSON
files are the source of truth.

## Which file answers which question

| file | tag | phase | authoritative for |
| --- | --- | --- | --- |
| `20261215-031633-v0.1-baseline-warm.json` | `v0.1-baseline-warm` | decode | V0.1 warm greedy decode |
| `20261215-031146-v0.2-dspark-off-warm.json` | `v0.2-dspark-off-warm` | decode | V0.2 without DSpark, warm greedy decode |
| `20261215-032046-v0.2-dspark-on-warm.json` | `v0.2-dspark-on-warm` | decode | V0.2 with DSpark, warm greedy decode |
| `20261215-032222-v0.2-dspark-on-prefill.json` | `v0.2-dspark-on-prefill` | prefill | V0.2 fresh prefill at 8K/16K/32K |
| `20261215-032516-v0.1-baseline-prefill.json` | `v0.1-baseline-prefill` | prefill | V0.1 fresh prefill at 8K/16K/32K |
| `20261215-030900-v0.2-dspark-off.json` | `v0.2-dspark-off` | all | V0.2 without DSpark: prefill records only (its decode records were taken after a 32K prefill and are superseded by the `-warm` file) |
| `20261215-032115-v0.2-dspark-on-agent.json` | `v0.2-dspark-on-agent` | agent | 4-turn growing-chat agent workload |
| `20261215-032542-v0.1-baseline-agent.json` | `v0.1-baseline-agent` | agent | same agent workload on V0.1 |
| `20261215-032054-v0.2-dspark-on-session.json` | `v0.2-dspark-on-session` | cache | prompt-cache cold/warm restore |
| `features.json` | - | features | the capability verification matrix |
| `20261215-025726-v0.2-dspark-on.json`, `20261215-030013-v0.2-dspark-on.json` | `v0.2-dspark-on` | calibration | nothing: superseded calibration runs from before the phase split. They interleaved prefill and decode in one session, so their decode figures are cold. Kept for completeness, never cited. |

## Protocol

- Decode: 2 warm-up runs discarded, then 6 measured runs, 128 generated
  tokens, `temperature: 0`, `thinking: {"type": "disabled"}`, one prompt per
  workload (code, prose, arithmetic reasoning).
- Prefill: one request per size, a unique UUID prefix in the prompt so the
  request is a guaranteed cache miss, `cache_prompt: false`, one output token.
- Agent: four turns of a growing transcript, 96 tokens per turn, greedy.
- Warm decode figures are medians of the six measured runs; the cold first
  request of each workload is reported separately.

Why the warm-up exists: the expert cache starts empty on every process start
and converges on the workload's routing distribution over the first several
requests. Reporting the first request as "the" decode rate would understate
steady state by 20-35% depending on the workload; reporting only the warm
median would hide the cold cost a user actually sees. Both are published.

## Reproducing

```sh
./start.sh --yes --wait          # or --config config/deepriver.local.env
python3 benchmarks/campaign.py --tag my-run --phase decode --repeats 6 --warmup 2
python3 benchmarks/verify_features.py --json-out benchmarks/data/features.json
```

The machine is otherwise idle: no ComfyUI, no other GPU workload. Within one
session the spread across the six measured runs is small (see `warm_min_tok_s`
and `warm_max_tok_s` in each record). Across sessions it is larger, because
expert-cache residency and host memory pressure differ; compare only records
taken with this protocol and treat cross-session differences under about 10%
as noise.
