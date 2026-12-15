# OpenCode

How to point OpenCode V2 at this server. Nothing here changes your existing
configuration unless you merge it yourself; the repository's
`examples/opencode.json` is an example, not an active config.

---

## 1. Endpoint and identifiers

| Item | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8091/v1` |
| Model id | `blackriver-deepriver-flash-1214` |
| Provider id (suggested) | `deepriver` |
| Model reference | `deepriver/blackriver-deepriver-flash-1214` |
| API key | none; the server binds loopback and ignores `Authorization` |
| Wire protocol | OpenAI-compatible chat completions, SSE streaming |
| Reported context | 1,048,576 tokens |
| Reported output cap | 32,768 tokens (the example's `limit.output`) |

The server also exposes `/v1/messages` (Anthropic). OpenCode should use the
OpenAI-compatible path: the chat handler is the one this project validates.

---

## 2. V2 provider configuration

OpenCode V2 uses `providers` with a `package` and `settings`. This is the
configuration to use:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "deepriver/blackriver-deepriver-flash-1214",
  "providers": {
    "deepriver": {
      "name": "BlackRiver DeepRiver Flash 1214",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8091/v1"
      },
      "models": {
        "blackriver-deepriver-flash-1214": {
          "name": "DeepSeek V4.1 Flash 1214 (local, gfx1151)",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],
            "output": ["text"],
            "reasoning": {
              "supported": true
            }
          },
          "compatibility": {
            "reasoningField": "reasoning_content",
            "requireReasoning": true,
            "maxTokensField": "max_tokens",
            "streamUsage": true
          },
          "limit": {
            "context": 1048576,
            "output": 32768
          }
        }
      }
    }
  }
}
```

Put it in `~/.config/opencode/opencode.json` (global) or
`opencode.json`/`.opencode/opencode.json` in a project. Config changes are
picked up live; `/reload` forces a full reload. Do not restart the background
service for a config edit.

### 2.1 About the repository's example file

`examples/opencode.json` is the same configuration in a copyable form and uses
the V2 native keys shown above: `providers`, `package`, `settings`,
`capabilities` and `compatibility`. Copy it to `opencode.json` or
`.opencode/opencode.json` in the project you are working in, or merge the
`providers` block into `~/.config/opencode/opencode.json`. Do not overwrite an
existing global config without keeping its other fields.

### 2.2 Why each field is needed

| Field | Reason |
| --- | --- |
| `package: @opencode/ai/providers/openai-compatible` | The server implements the OpenAI chat format, not a vendor-specific format |
| `settings.baseURL` | Must include `/v1`; the server has no path prefix beyond that |
| `compatibility.reasoningField: "reasoning_content"` | The server streams thinking in `delta.reasoning_content`, not `reasoning` |
| `compatibility.requireReasoning: true` | Prior assistant turns are sent back with a `reasoning_content` field (empty when there was none). The server accepts that field only on assistant messages |
| `compatibility.maxTokensField: "max_tokens"` | The server reads `max_tokens`; the OpenAI-compatible default of `max_completion_tokens` would be ignored |
| `compatibility.streamUsage: true` | Enables `stream_options.include_usage`, which is how the server emits the final `usage` object |
| `capabilities.tools: true` | The server parses DeepSeek's native DSML tool envelope into OpenAI `tool_calls` |
| `capabilities.input: ["text","image"]` | Image input works when the server runs with `VISION_ENABLED=1` |
| `limit.context: 1048576` | Matches `--context 1048576`; OpenCode's compaction uses it |

If vision is disabled on the server (`VISION_ENABLED=0`), set
`capabilities.input` to `["text"]` so OpenCode does not offer image attachment
that the server will reject.

---

## 3. Reasoning

* The server streams reasoning deltas as `choices[0].delta.reasoning_content`
  and the final answer as `choices[0].delta.content`. OpenCode displays them as
  thinking and text respectively.
* Thinking is controlled per request with `thinking: {"type": "enabled" |
  "disabled"}` and `reasoning_effort: "minimal" | "low" | "medium" | "high" |
  "xhigh" | "max"`, or `"none"`. The server's defaults are `--think auto
  --reasoning-effort auto`, which follow the checkpoint's own `effort_map`.
* Because `reasoning_content` is part of the assistant turn, a long reasoning
  trace consumes context on the next turn. This is expected: the server renders
  it back into the prompt.
* Reasoning tokens are counted in `usage.completion_tokens_details.reasoning_tokens`
  and included in `completion_tokens`. They are generated tokens and they cost
  decode time.

---

## 4. Tool calling

* Declare tools with the normal OpenAI `tools` array. The server renders them
  into the checkpoint's chat template and parses the model's native DSML output
  into `tool_calls`, including streamed partial arguments.
* Tool call ids are stable within a response and are what you send back on the
  `role: "tool"` message.
* Greedy tool calls were validated on the V0.1 binary
  (`artifacts/v0.1/bench/tools.json`: valid JSON arguments,
  `finish_reason: "tool_calls"`). Multi-turn agentic reliability has no recorded
  campaign; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md).
* Two practical consequences of `--sessions 1`: a subagent's request waits for
  the parent's request to finish, and a long tool loop is serial. Expect agent
  turns to queue, not to interleave.

---

## 5. Image input

With `VISION_ENABLED=1`, send an image as a data URL in a user message:

```json
{"role": "user", "content": [
  {"type": "text", "text": "What is in this image?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
]}
```

The first image request uploads the BF16 tower (927 MiB) once; subsequent
requests reuse it. Images are capped at 1,024 language-model tokens each.

Vision has only been verified with one synthetic 64x64 image. Do not treat
image understanding as validated.

---

## 6. Context window accounting

OpenCode's accounting and the server's differ slightly, and the difference
matters for long sessions:

| Quantity | Where it comes from |
| --- | --- |
| `limit.context` | OpenCode's configured maximum; here 1,048,576 |
| Server per-request cap | `--context 1048576`; a longer prompt is refused with 400 `context_length_exceeded` |
| Prompt tokens | `usage.prompt_tokens`, including cached tokens |
| Restored tokens | `usage.cached_tokens` (a subset of `prompt_tokens`) |
| Generated tokens | `usage.completion_tokens`, including reasoning tokens |
| Output cap | `max_tokens` per request; the server also caps at the model's limit |

What to expect in a real session:

* Each turn re-sends the whole transcript. The server restores the unchanged
  prefix from its component cache and prefills only the new tail. A 4-turn
  agent transcript measured per-turn cached/total of 32/35, 105/124, 211/230,
  313/332.
* Restoring is fast (0.6 ms for 4,132 tokens), so a growing transcript is cheap
  as long as the prefix is unchanged.
* Because the server runs one session, the restored prefix survives between
  turns but not across a second concurrent conversation.
* Automatic compaction in OpenCode uses `limit.input` capped at
  `limit.context`. If you want to keep a long-lived session inside the
  validated range (32K is the largest prefill actually measured), set
  `limit.context` lower rather than relying on the model at 1M.

---

## 7. Worked example

Start the server and confirm readiness first:

```sh
cd /opt/deepriver
./start.sh --yes --wait
curl -fsS http://127.0.0.1:8091/ready
```

Then, in a scratch project, create `opencode.json` with the block from
section 2 and select the model:

```sh
cd ~/src/scratch
opencode run --model deepriver/blackriver-deepriver-flash-1214 \
  "Summarise the repository layout and name the build script."
```

What happens on the wire:

1. OpenCode `POST http://127.0.0.1:8091/v1/chat/completions` with
   `stream: true`, `stream_options.include_usage: true`, `max_tokens`, and the
   system prompt plus user message.
2. The server prefills (a first, cold request may take seconds), then streams
   `delta.role`, then `delta.reasoning_content` if thinking is on, then
   `delta.content` chunks.
3. If the model decides to call a tool, the stream carries
   `delta.tool_calls` with a stable `id`, a function name and argument
   fragments; the terminal chunk carries `finish_reason: "tool_calls"`.
4. The final chunk before `data: [DONE]` carries `usage` with
   `prompt_tokens`, `completion_tokens`, `cached_tokens`,
   `completion_tokens_per_second`, `draft_tokens`,
   `draft_tokens_accepted`.
5. OpenCode sends the assistant turn back, including `reasoning_content`, and
   the next request restores the prefix from cache.

To see the same exchange without OpenCode:

```sh
examples/curl-stream.sh
examples/curl-tools.sh
examples/curl-vision.sh ./image.png
```

---

## 8. Troubleshooting

| Symptom | Check |
| --- | --- |
| `Model unavailable: deepriver/...` | the provider id or model key does not match the `providers` block |
| 404 from the endpoint | `baseURL` must end in `/v1` |
| Thinking is not shown | `compatibility.reasoningField` must be `reasoning_content` |
| Output is cut short at a small limit | `compatibility.maxTokensField: "max_tokens"` |
| No usage numbers in the stream | `compatibility.streamUsage: true` |
| 400 on a later turn | a prior assistant message carried `reasoning_content` in a non-string form, or was not an assistant message |
| 400 `context_length_exceeded` | the transcript exceeds `--context`; compact or lower `limit.context` |
| Image attachment rejected | the server was started with `VISION_ENABLED=0` |
| First request of a session is very slow | expert cache settling after a long prefill; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md) |
| Everything queues behind one request | `--sessions 1`; there is no batching in this provider |
