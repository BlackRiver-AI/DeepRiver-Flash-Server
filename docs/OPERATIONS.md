# Operations

Everything is driven from the project directory. Nothing outside it is
modified, tuned or killed.

---

## 1. Configuration

`config/deepriver.env` is read by `start.sh` (exported) and by
`tools/preflight.py`. Paths containing spaces must stay quoted.

| Key | Default | Meaning |
| --- | --- | --- |
| `MODEL_ROOT` | IQ2_XXS dir | backbone shards |
| `MODEL_HOME` | model root | documents/other files |
| `FIRST_SHARD` | auto | first shard; empty finds `*-00001-of-*.gguf` |
| `DSPARK_MODEL` | 1214 DSpark | drafter path |
| `DSPARK_ENABLED` | `1` | enable `--speculative dspark` |
| `MMPROJ_MODEL` | 1214 BF16 mmproj | vision projector |
| `VISION_ENABLED` | `1` | enable `--mmproj` |
| `HOST` / `PORT` | `127.0.0.1` / `8091` | bind address |
| `SERVED_MODEL_NAME` | `blackriver-deepriver-flash-1214` | API model id |
| `CONTEXT` | `1048576` | tokens per request (native maximum) |
| `SESSIONS` | `1` | concurrent requests |
| `PREFILL_BATCH` | `2048` | memory planning only (engine default) |
| `MEMORY_PROFILE` | `maximum` | `safe`/`balanced`/`performance`/`maximum`; caps are ceilings resolved against live memory |
| `EXPERT_CACHE_BYTES` | empty | explicit cache size (checked) |
| `STREAM_EXPERTS` | `1` | stream routed experts |
| `ALLOW_COEXIST` | `0` | allow starting beside other GPU work |
| `COEXIST_GTT_LIMIT_GIB` | `4` | foreign GTT that triggers the gate |
| `CACHE_DISK` | `cache/` | persistent prompt cache; empty disables |
| `CACHE_DISK_BYTES` | `34359738368` | retained disk-cache budget |
| `CACHE_RAM_BYTES` | `4294967296` | RAM prompt-cache cap (explicit, so it cannot steal the expert cache) |
| `THINK` | `auto` | `on`/`off`/`auto` |
| `REASONING_EFFORT` | `auto` | `minimal`…`max` |
| `SERVER_BINARY` | `bin/gufo` | engine binary |
| `LOG_DIR` / `RUN_DIR` | `logs/` / `run/` | logs, PID and identity |
| `LOG_LEVEL` | `info` | `error`/`warn`/`info`/`debug` |
| `STOP_TIMEOUT` | `120` | seconds before SIGKILL in `stop.sh` |
| `LOAD_TIMEOUT` | `900` | `--wait` readiness timeout |
| `EXTRA_ARGS` | empty | appended verbatim to the server command |

Overrides can also come from the environment (it wins over the file).

---

## 2. Default and fallback configurations

`config/deepriver.env` is the default and the full stack: 1,048,576-token
context, one session, DSpark, BF16 vision, streamed experts, `maximum` cache,
disk + RAM prompt caching, loopback only. `start.sh` prints the resolved
allocations and the actual cache size before asking for confirmation.

```sh
./start.sh --dry-run          # full report, nothing loaded
./start.sh --wait             # launch (asks you to type "start")
```

If the full run shows pressure, isolate the cause without touching the model:
`config/deepriver.validation.env` (32K, safe 32 GiB, DSpark/vision off) is the
conservative fallback, and `MEMORY_PROFILE=safe|balanced|performance` keeps the
full stack with a smaller cache.

Change one axis per diagnosis (see `docs/VALIDATION.md`).

## 3. start.sh

```
./start.sh --dry-run      # all checks + effective config, nothing loaded
./start.sh --print-config # same, shorter
./start.sh                # asks you to type "start"
./start.sh --yes          # non-interactive
./start.sh --yes --wait   # wait for GET /ready (first load is SSD-bound)
./start.sh --yes --allow-coexist
./start.sh --config other.env
```

Preflight checks, in order, and their exit codes:

| Code | Gate |
| ---: | --- |
| 0 | all good |
| 3 | model files / layout / architecture mismatch |
| 4 | not enough memory for the profile |
| 5 | host:port already in use |
| 6 | ComfyUI or > `COEXIST_GTT_LIMIT_GIB` foreign GPU memory, no `--allow-coexist` |
| 7 | binary missing or unresolved shared libraries |

The script never starts a second instance: an existing live PID is refused. It
writes `logs/deepriver-<stamp>.log` (symlinked as `logs/deepriver.log`),
`run/deepriver.pid` and `run/deepriver.process.json` (pid, `/proc` start time,
binary, host/port, log). If the process dies within 5 s the tail of the log is
printed and the start fails.

## 4. stop.sh

```
./stop.sh --status        # is the tracked instance running?
./stop.sh                 # SIGTERM, wait, SIGKILL only if verified
./stop.sh --timeout 300
```

Identity is checked before any signal: the PID must exist, the recorded start
time must match `/proc/<pid>/stat`, and the command line must contain the
recorded binary and `serve`. If anything differs, stop.sh refuses and prints
the process it found. It never uses `killall`, `pkill` or a group kill.

Graceful shutdown lets prompt-cache writes finish and releases GPU memory and
model mappings before the process exits.

## 5. API

With the defaults:

| Route | Purpose |
| --- | --- |
| `GET /v1/models` | served ids, context, image support |
| `POST /v1/chat/completions` | chat, streaming, reasoning, tools, images |
| `POST /v1/responses` | Responses API |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/completions` | plain completion |
| `POST /v1/chat/completions/input_tokens` | token counting |
| `GET /health`, `/ready` | liveness / readiness |
| `GET /metrics`, `/slots`, `/props` | Prometheus and llama-server status |

Example:

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"blackriver-deepriver-flash-1214",
       "messages":[{"role":"user","content":"What is the capital of France? Give only the city name."}],
       "temperature":0,"max_tokens":64}'
```

`examples/` has ready-to-run variants (streaming, tools, image, Anthropic).

## 6. OpenCode

`examples/opencode.json` is an **example only**; it does not touch your current
OpenCode configuration. Copy it into your own config (or merge the provider)
when the server is validated. It uses an OpenAI-compatible provider pointing at
`http://127.0.0.1:8091/v1`, model `blackriver-deepriver-flash-1214`.

## 7. Logs and metrics

* Server log: `logs/deepriver.log`. Startup prints the discovered shard layout
  (`GGUF layout: 7 shards, Engram table in shard 3 of 7`), backbone size, Engram
  size, expert-cache capacity and hit/miss counters during use.
* `/metrics` exposes token/time counters, prompt-cache and lookup statistics;
  `tools/stats.py` turns them into prefill/decode tok/s, TTFT, ITL, lookup
  acceptance and prefix-cache hit rate, and adds GTT/host memory. DSpark
  acceptance is per response (`usage.draft_tokens*`); expert-cache and SSD
  summaries are written at shutdown. See `docs/METRICS.md`.
* `run/preflight.json` keeps the last preflight report (files, layout,
  compatibility, memory plan, workloads).

## 8. Coexistence and safety

* Default bind is loopback. Do not expose the port without reading
  upstream's exposure guidance: anyone who can reach it can use the model.
* ComfyUI running or more than 4 GiB of foreign GTT blocks startup unless you
  pass `--allow-coexist`. DeepRiver never stops, restarts or reconfigures the
  other workload.
* The `safe` profile leaves at least 16 GiB (or 12 % of RAM) free.
* `performance` proposes 85 GiB of cache and 6 GiB headroom; `maximum` has no
  cap and computes from live memory with 4 GiB headroom. Neither is permission
  to allocate: the resolved value is printed before launch and checked again by
  the engine.
* No profile prunes experts or lowers Engram precision; they only change how
  much of the 123 GiB expert set is resident.

## 9. Troubleshooting

| Symptom | Check |
| --- | --- |
| preflight exit 3 | `python3 tools/model_compat_check.py --model-root "$MODEL_ROOT"` |
| preflight exit 4 | `python3 tools/memory_budget.py --model-root "$MODEL_ROOT" --context N --profile P` |
| preflight exit 6 | stop or finish the other GPU job, or authorise coexistence |
| server exits with "Engram shard ..." | a shard is missing or mixed; re-check sizes against `config/model-manifest.json` |
| `no shard holds the Engram table` | wrong directory or an incomplete download |
| load is very slow | expert cache cold; the SSD is streaming 8.2 MiB experts |
| `stop.sh` refuses | the PID was reused; inspect the printed command line |
