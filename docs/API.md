# API

The server exposes an OpenAI-compatible chat surface plus llama-server and
Anthropic compatibility routes. This page documents only what the pinned
engine's route table actually registers, verified against
`build/src/src/serving/api/api_routes.cpp` and the response encoders in
`build/src/src/protocol/chat_response/`.

Base URL: `http://127.0.0.1:8091`. Served model id:
`blackriver-deepriver-flash-1214`. No authentication; the server binds loopback
by default.

---

## 1. Endpoint inventory

### 1.1 Always present on this server (text provider)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/`, `/health`, `/v1/health`, `/healthz` | liveness: `{"status":"ok"}` |
| GET | `/ready`, `/v1/ready`, `/readyz` | readiness: model id or 503 |
| GET | `/v1/models`, `/models` | model list |
| GET | `/metrics`, `/v1/metrics` | Prometheus text exposition |
| GET | `/props` | llama-server props: context, slots, sampling defaults |
| GET | `/slots`, `/v1/slots` | llama-server slot array |
| GET | `/lora-adapters` | registered text adapters with default scales |
| POST | `/lora-adapters` | set adapter scales |
| POST | `/v1/chat/completions` | chat, streaming or not, tools, images |
| POST | `/v1/chat/completions/input_tokens` | token count for a chat body |
| POST | `/v1/completions` | OpenAI legacy completion |
| POST | `/completion` | llama-server completion |
| POST | `/v1/responses` | OpenAI Responses API |
| POST | `/v1/responses/input_tokens` | token count for a Responses body |
| POST | `/v1/messages` | Anthropic Messages |
| POST | `/v1/messages/count_tokens` | Anthropic token count |
| POST | `/tokenize` | text to token ids |
| POST | `/apply-template` | render the chat template without generating |

### 1.2 Registered but answering 501 on this build

These exist in the route table (`NotImplemented`) because the text provider has
no such capability:

| Method | Paths |
| --- | --- |
| POST | `/v1/embeddings` |
| POST | `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` |
| POST | `/infill` |
| POST | `/sdapi/v1/txt2img`, `/sdapi/v1/img2img` (GET `/sdapi/v1/loras`) |

Body: `{"error":{"message":"endpoint not implemented on this text model","type":"server_error","code":"not_implemented"}}`, status 501.

### 1.3 Registered but answering 503

Routes for services this process did not start (image, video, TTS, ASR,
embeddings, rerank, media, decision). They return 503
`{"error":{...,"code":"<service>_unavailable"}}`. Examples:
`/v1/images/generations`, `/v1/images/edits`, `/v1/videos*`, `/v1/audio/*`,
`/v1/systemone`, `/v1/realtime`, `/v1/audio/speech/stream`.

### 1.4 Anything else

`404` with `{"error":{"message":"no route for this path","type":"invalid_request_error","code":"not_found"}}`.

`OPTIONS` on any path answers 204 for CORS preflight.

---

## 2. Error shape

All non-streaming errors use one object:

```json
{
  "error": {
    "message": "human-readable, safe to log",
    "type": "invalid_request_error",
    "code": "invalid_request"
  }
}
```

`type` is one of `invalid_request_error`, `server_error`.

| Status | Typical `code` | When |
| ---: | --- | --- |
| 400 | `invalid_request` | malformed body, unsupported field, bad sampling value |
| 400 | `context_length_exceeded` | prompt plus output exceeds `--context` |
| 400 | `invalid_prompt` | tokenisation or template failure |
| 404 | `model_not_found` | `model` names something not served |
| 404 | `not_found` | unknown path |
| 405 | `method_not_allowed` | wrong verb on a fixed-verb path |
| 501 | `not_implemented` | capability absent from this provider |
| 503 | `not_ready` | `/ready` before the model is loaded |
| 503 | `device_lost` | GPU context lost; health and generation share this body |
| 503 | `<service>_unavailable` | a service this process did not start |

Field-specific codes exist as well, e.g. `unsupported_sampling`,
`invalid_sampling`, `invalid_response_format`, `invalid_json`,
`context_length_exceeded`.

### 2.1 Streaming errors

An error after the stream has started is delivered as an SSE frame and then a
terminator:

```
data: {"error":{"message":"generation failed","type":"server_error","code":"generation_failed"}}

data: [DONE]

```

---

## 3. `POST /v1/chat/completions`

### 3.1 Request fields

| Field | Type | Notes |
| --- | --- | --- |
| `model` | string | empty or absent selects the served model; an unknown name is 404 |
| `messages` | array | `system`, `user`, `assistant`, `tool`; content is a string or an array of parts |
| `max_tokens` | integer | output cap; `max_completion_tokens` is rejected with a message naming `max_tokens` |
| `temperature` | number | 0–2 |
| `top_p` | number | 0–1 |
| `top_k` | integer | >= 0 (0 = disabled) |
| `min_p` | number | 0–1 |
| `min_keep` | integer | sampler floor |
| `seed` | integer | -1 = unseeded |
| `repeat_penalty` | number | |
| `repeat_last_n` | integer | window |
| `frequency_penalty` | number | -2 to 2 |
| `presence_penalty` | number | -2 to 2 |
| `stop` | string or array | stop sequences |
| `stream` | boolean | SSE |
| `stream_options.include_usage` | boolean | adds a final usage chunk |
| `tools` | array | OpenAI function tools |
| `tool_choice` | string or object | `none` / `auto` / `required` / specific |
| `thinking` | object | `{"type":"enabled"}` or `{"type":"disabled"}` |
| `reasoning_effort` | string | `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max` |
| `chat_template_kwargs` | object | passed to the template; `reasoning_effort` must agree with the top level |
| `cache_prompt` | boolean | allow prefix restore for this request |
| `cache_persist` | boolean | allow writing the resulting state to the disk cache |
| `lora` | array | request-scoped adapter selection `[{"id":0,"scale":0.5}]`; omitted/null/empty inherits `/lora-adapters` defaults, non-empty replaces them; scale 0 selects stock; invalid IDs/duplicates/missing scale return 400 |

On `/v1/completions`, `/v1/responses` and `/v1/messages`, `n` and `best_of` must
be exactly 1 and `echo`, `store`, `background` must be false. Fields the
compatibility validator knows but the endpoint does not support are rejected
with a 400 that names them, rather than being ignored; unknown field names are
not validated.

Rejected explicitly, with a 400 that names the field: `draft_*`, `*_draft`,
`draft`, `speculative`, `samplers`, non-empty `logit_bias`, and `xtc_*` /
`dry_*` spellings that the native sampler does not define. The sampler fields
that would change proposal or target probabilities are refused rather than
silently ignored.

Accepted by the chat decoder but **not validated by this project**:
`response_format` (JSON/schema or grammar), `logprobs` / `top_logprobs`,
`ignore_eos`, `return_progress`, `cache_capture`. They are implemented
upstream; no test in this repository exercises them. `lora` is validated in
v0.5 on the Native checkpoint (see README "Text adapters" and
`docs/VALIDATION.md` section 18).

Message parts:

```json
{"role":"user","content":[
  {"type":"text","text":"Describe this."},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail":"auto"}}
]}
```

`detail` accepts `auto`, `low`, `high`, `original`. Assistant turns may carry
`reasoning_content` (string) and `tool_calls`; a `tool` message carries
`tool_call_id`.

### 3.2 Non-streaming response

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1765000000,
  "model": "blackriver-deepriver-flash-1214",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Paris",
      "reasoning_content": "...",
      "tool_calls": []
    },
    "finish_reason": "stop"
  }],
  "usage": { "...": "see section 7" },
  "timings": { "...": "engine timing object" },
  "cache_persist": false
}
```

`finish_reason` is `stop`, `length` or `tool_calls`. `cache_persist` reports
whether the state was queued for the disk cache.

### 3.3 Streaming response

SSE frames, each `data: <json>` followed by a blank line. Shapes in order:

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{"reasoning_content":"..."},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_...","type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}]},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"timings":{...},"cache_persist":false}

data: {"id":"...","object":"chat.completion.chunk","created":...,"model":"...","choices":[],"usage":{...},"timings":{...}}

data: [DONE]

```

Rules:

* The role frame comes first, then reasoning and/or content deltas.
* Tool calls stream as `delta.tool_calls`: the first fragment for a call carries
  `id`, `type` and `function.name`; later fragments carry only
  `function.arguments` text.
* The terminal choice frame carries `finish_reason` and `timings`.
  `finish_reason` is `tool_calls` when at least one call completed.
* The usage frame exists only with `stream_options.include_usage: true`; its
  `choices` array is empty.
* `data: [DONE]` always terminates a successful stream.

### 3.4 Response headers

Every generated response carries:

```
Server-Timing: ttft;dur=<ms>, inter_token;dur=<ms>, max_inter_token;dur=<ms>
```

---

## 4. `POST /v1/completions` and `POST /completion`

Text-in, text-out; no chat template.

Request: `prompt` (string), `max_tokens` (or `n_predict` on `/completion`),
sampling fields as above, `stream`, `stream_options.include_usage`,
`echo: false`, `stop`, `cache_prompt`, `cache_persist`.

`/v1/completions` uses `max_tokens`; `/completion` uses `n_predict`, and each
rejects the other's spelling with a message naming the right one.

Response:

```json
{
  "id": "...", "object": "text_completion", "created": 1765000000,
  "model": "blackriver-deepriver-flash-1214",
  "choices": [{"text": "...", "index": 0, "logprobs": null, "finish_reason": "stop"}],
  "usage": {...}, "timings": {...}, "cache_persist": false
}
```

### 4.1 `POST /tokenize`

Request `{"content": "text"}`. Response `{"tokens": [ids]}`. Options that would
change tokenisation are refused rather than ignored; control-token spellings
are parsed as `/completion` would.

### 4.2 `POST /apply-template`

Request `{"messages": [...], "tools": [...]}`. Response `{"prompt": "<rendered>"}`
with the checkpoint's own chat template. No generation.

When `DEEPRIVER_CONSTRUCT` points to a readable, non-empty text file, the
rendered prompt prepends that text to the initial system block (after the
`Reasoning Effort` line when thinking is enabled, or as the initial system
block when thinking is off); unset renders the stock prompt. A set but
unreadable or empty file returns HTTP 400 `invalid_prompt`. `/apply-template`
shows the exact prompt that chat requests will use.

---

## 5. `POST /v1/messages` (Anthropic)

Request: `model`, `max_tokens`, `messages`, `system`, `tools`, `tool_choice`,
`stop_sequences`, `stream`, `temperature`, `top_p`, `top_k`, `thinking`,
`output_config`.

Response uses Anthropic shapes: `{"id","type":"message","role":"assistant",
"content":[{"type":"text","text":...}],"stop_reason","usage"}`.

Streaming uses named SSE events
(`event: message_start`, `content_block_delta`, ..., `message_stop`), not the
OpenAI `data:`-only shape. `POST /v1/messages/count_tokens` returns
`{"input_tokens": n}`.

The OpenAI-compatible chat endpoint is the validated one; see
[VALIDATION.md](VALIDATION.md).

---

## 6. `POST /v1/responses`

Responses API: `input` (string or item array), `instructions`, `max_output_tokens`,
`tools`, `tool_choice`, `reasoning`, `text`, `stream`, `store: false`,
`include`, `top_logprobs`. Streaming uses named events
(`event: response.created` … `event: response.completed`).

---

## 7. Usage counters

`usage` is identical in shape across chat, completions and streamed endings:

| Field | Meaning |
| --- | --- |
| `prompt_tokens` | prompt tokens for this request, including cached ones |
| `completion_tokens` | generated tokens, including reasoning tokens |
| `total_tokens` | sum |
| `prompt_tokens_details.cached_tokens` | prompt tokens restored from cache |
| `completion_tokens_details.reasoning_tokens` | generated tokens that were thinking |
| `cached_tokens` | duplicate of the detail field, for older clients |
| `prompt_tokens_per_second` | prefill rate |
| `completion_tokens_per_second` | decode rate |
| `draft_tokens` | draft tokens proposed by speculation |
| `draft_tokens_accepted` | draft tokens accepted by the target |

The four counters this project's tooling depends on:

* `cached_tokens` — prompt-cache effectiveness. `benchmarks/campaign.py` and
  `bench/bench.py --mode cache` compare it across two identical requests.
* `draft_tokens`, `draft_tokens_accepted` — DSpark acceptance. Reported per
  response only; there is no global acceptance counter in `/metrics`.
* `completion_tokens_per_second` — the decode rate used by the campaign's
  agent records. It is computed from the engine's decode time, not wall time.

Example (excerpt of a real response; only the fields shown were measured):

```json
"usage": {
  "prompt_tokens": 41, "completion_tokens": 128,
  "prompt_tokens_details": {"cached_tokens": 41},
  "cached_tokens": 41,
  "completion_tokens_per_second": 30.61125907827138,
  "draft_tokens": 117, "draft_tokens_accepted": 100
}
```

`100 / 117 = 85.5%` acceptance for that request. `total_tokens` and
`prompt_tokens_per_second` are present in every response but are omitted from
this excerpt.

---

## 8. Status endpoints

### 8.1 `/health`

```json
{"status":"ok"}
```

Also answers on `/`, `/v1/health` and `/healthz`. During a device loss it
returns 503 with `{"status":"device_lost","error":{...}}`.

### 8.2 `/ready`

```json
{"status":"ready","model":"blackriver-deepriver-flash-1214"}
```

Before load: 503 `{"error":{"message":"model service is not ready",
"type":"server_error","code":"not_ready"}}`.

### 8.3 `/v1/models`

```json
{
  "object": "list",
  "data": [{
    "id": "blackriver-deepriver-flash-1214",
    "object": "model",
    "created": 1765000000,
    "owned_by": "gufo",
    "context_length": 1048576,
    "architecture": {"input_modalities": ["text", "image"]}
  }]
}
```

`input_modalities` contains `image` only when the server was started with
vision enabled.

### 8.4 `/props`

Reports what answered: `model`, `model_alias`, `build_info`, `total_slots`,
`default_generation_settings.n_ctx` and `.params`
(`temperature`, `top_k`, `top_p`, `min_p`, `seed`, `repeat_penalty`,
`repeat_last_n`, `frequency_penalty`, `presence_penalty`, `max_tokens`,
`n_predict`), and `modalities.vision` / `.video` / `.audio`.

### 8.5 `/slots`

An array with one entry per session. Fields: `id`, `n_ctx`, `speculative`,
`is_processing`, `id_task`, `task_id`, `state`, `n_prompt_tokens`,
`n_prompt_tokens_cache`, `n_prompt_tokens_processed`, `prompt_ms`,
`predicted_ms`, `prompt` (always empty), `next_token[]`, `model`.

### 8.6 `/metrics`

Prometheus text. Families used by this project (see
[METRICS.md](METRICS.md) for the full list):

```
llamacpp:prompt_tokens_total
llamacpp:prompt_tokens_cached_total
llamacpp:tokens_predicted_total
llamacpp:prompt_tokens_seconds
llamacpp:predicted_tokens_seconds
llamacpp:spec_decode_num_drafts_total
llamacpp:spec_decode_num_draft_tokens_total
llamacpp:spec_decode_num_accepted_tokens_total
gufo_spec_lookup_tokens_total
gufo_spec_lookup_accepted_tokens_total
gufo_time_to_first_token_seconds_*
gufo_inter_token_latency_seconds_*
gufo_prefix_cache_queries_total
gufo_prefix_cache_hits_total
gufo_slot_*{slot="0"}
gufo_device_lost_total
```

Metric names retain the upstream `llamacpp:` prefix for llama-server
compatibility; that is not a claim about the backend.

---

## 9. Tested examples

### 9.1 curl: non-streaming chat

```sh
examples/curl-chat.sh
# equivalent:
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "blackriver-deepriver-flash-1214",
    "messages": [{"role": "user",
                  "content": "What is the capital of France? Give only the city name."}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

### 9.2 curl: streaming with usage

```sh
examples/curl-stream.sh
```

Adds `"stream": true, "stream_options": {"include_usage": true}` and prints the
raw SSE stream.

### 9.3 curl: tool call

```sh
examples/curl-tools.sh | python3 -m json.tool
```

### 9.4 curl: image

```sh
examples/curl-vision.sh ./picture.png "Describe this image in one sentence."
```

### 9.5 curl: Anthropic Messages

```sh
examples/curl-anthropic.sh
```

### 9.6 curl: readiness and metrics

```sh
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/ready
curl -sS  http://127.0.0.1:8091/v1/models | python3 -m json.tool
curl -sS  http://127.0.0.1:8091/metrics | grep -E 'spec_decode|prompt_tokens_cached'
```

### 9.7 Python: streaming with acceptance and cache accounting

Standard library only; this is the shape `bench/bench.py` uses.

```python
import json, time, urllib.request

URL = "http://127.0.0.1:8091/v1/chat/completions"
payload = {
    "model": "blackriver-deepriver-flash-1214",
    "messages": [{"role": "user", "content": "Write a haiku about SSDs."}],
    "temperature": 0,
    "max_tokens": 128,
    "stream": True,
    "stream_options": {"include_usage": True},
}

req = urllib.request.Request(
    URL, data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"})

start = time.perf_counter()
first = None
text, usage = [], {}
with urllib.request.urlopen(req, timeout=1200) as resp:
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        event = json.loads(body)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                first = first or time.perf_counter()
                text.append(delta.get("content") or "")
total = time.perf_counter() - start

drafted = usage.get("draft_tokens", 0)
accepted = usage.get("draft_tokens_accepted", 0)
print("".join(text))
print("ttft_s", round((first or start) - start, 3))
print("tok/s (engine)", round(usage.get("completion_tokens_per_second", 0), 2))
print("cached", usage.get("cached_tokens"))
print("acceptance", f"{100 * accepted / drafted:.1f}%" if drafted else "n/a")
```

### 9.8 Python: non-streaming with timing headers

```python
import json, urllib.request

req = urllib.request.Request(
    "http://127.0.0.1:8091/v1/chat/completions",
    data=json.dumps({
        "model": "blackriver-deepriver-flash-1214",
        "messages": [{"role": "user", "content": "Say OK."}],
        "temperature": 0, "max_tokens": 8,
    }).encode(),
    headers={"Content-Type": "application/json"})

with urllib.request.urlopen(req) as resp:
    print(resp.headers["Server-Timing"])
    body = json.load(resp)
print(body["choices"][0]["message"]["content"])
print(body["usage"])
```

### 9.9 Error handling

```sh
# 400: wrong token field
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"blackriver-deepriver-flash-1214","messages":[],"max_completion_tokens":8}'
# {"error":{"message":"use 'max_tokens' on this endpoint", ...}}

# 404: unknown model
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nope","messages":[{"role":"user","content":"hi"}]}'

# 501: embeddings on a text model
curl -sS -X POST http://127.0.0.1:8091/v1/embeddings \
  -H 'Content-Type: application/json' -d '{}'
```

---

## 10. Behaviour worth knowing

* One session. A second request waits; it is not rejected and it is not batched.
  Watch `llamacpp:requests_deferred`.
* `usage` is per request. There is no global acceptance counter, so aggregate
  DSpark acceptance yourself if you need it.
* `timings`, `cache_persist`, `Server-Timing` and the per-slot counters are
  extensions to the OpenAI shape; a strict client can ignore them.
* The prompt cache is keyed on model identity, tokenizer and runtime settings.
  A changed `--context` or binary invalidates it rather than restoring stale
  state.
* `detail` on an image is accepted but the runtime caps each image at 1,024
  language-model tokens.
