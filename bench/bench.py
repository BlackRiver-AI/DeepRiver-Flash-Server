#!/usr/bin/env python3
"""DeepRiver benchmark harness (OpenAI-compatible endpoint, stdlib only).

Measures what the server actually reports; it never invents a number. Results
go to bench/results/*.json and a summary line on stdout.

Modes
  prefill   long prompt, one output token, prompt tokens/s
  decode    short prompt, N output tokens, time-to-first-token and decode tok/s
  endtoend  non-streaming request, wall time and server usage counters
  cache     identical prompt twice; reports the second request's cached tokens
  tools     one function tool; reports whether a valid tool call came back
  vision    one image + question (requires VISION_ENABLED=1 on the server)
  agent     scripted multi-turn tool loop

The server must already be running. This tool does not start, stop or
reconfigure anything.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid

DEFAULT_MODEL = "blackriver-deepriver-flash-1214"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

FILLER = (
    "The quick brown fox jumps over the lazy dog. Pack my box with five dozen "
    "liquor jugs. How vexingly quick daft zebras jump! Sphinx of black quartz, "
    "judge my vow. "
)


def make_text(tokens: int) -> str:
    # Roughly four characters per token for English; the server's own usage
    # counters are authoritative for the real prompt size.
    return (FILLER * (tokens // 20 + 1))[: tokens * 4]


def post(url: str, payload: dict, timeout: float = 1200) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def stream(url: str, payload: dict, timeout: float = 1200) -> dict:
    payload = dict(payload)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = None
    chunks = 0
    usage = {}
    text = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                event = json.loads(body)
            except json.JSONDecodeError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
                    text.append(delta.get("content") or "")
    end = time.perf_counter()
    return {
        "first_token_s": None if first is None else first - start,
        "total_s": end - start,
        "chunks": chunks,
        "usage": usage,
        "text": "".join(text),
    }


def one(base: str, model: str, mode: str, args) -> dict:
    url = base.rstrip("/") + "/v1/chat/completions"
    if mode == "prefill":
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": make_text(args.prompt_tokens) + "\nReply with OK."}],
            "temperature": 0,
            "max_tokens": 1,
        }
        r = stream(url, payload)
        prompt = r["usage"].get("prompt_tokens", 0)
        return {"mode": mode, "prompt_tokens": prompt,
                "prefill_tok_s": prompt / r["first_token_s"] if r["first_token_s"] else None,
                "total_s": r["total_s"]}
    if mode == "decode":
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Write a numbered list of facts about the ocean."}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
        }
        r = stream(url, payload)
        usage = r["usage"]
        completion = usage.get("completion_tokens", r["chunks"])
        decode_s = r["total_s"] - (r["first_token_s"] or 0)
        drafted = usage.get("draft_tokens", 0)
        accepted = usage.get("draft_tokens_accepted", 0)
        return {"mode": mode, "completion_tokens": completion,
                "ttft_s": r["first_token_s"],
                "decode_tok_s": completion / decode_s if decode_s > 0 else None,
                "total_s": r["total_s"],
                "draft_tokens": drafted, "draft_tokens_accepted": accepted,
                "draft_acceptance_pct": (100.0 * accepted / drafted) if drafted else None,
                "usage": usage}
    if mode == "endtoend":
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": make_text(args.prompt_tokens) + "\nSummarize in one sentence."}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
        }
        start = time.perf_counter()
        r = post(url, payload)
        total = time.perf_counter() - start
        usage = r.get("usage", {})
        return {"mode": mode, "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_s": total,
                "end_to_end_tok_s": (usage.get("completion_tokens", 0) / total) if total else None,
                "usage": usage}
    if mode == "cache":
        text = "Summarize this passage exactly once:\n" + make_text(args.prompt_tokens)
        payload = {"model": model, "messages": [{"role": "user", "content": text}],
                   "temperature": 0, "max_tokens": 16}
        first = post(url, payload)
        second = post(url, payload)
        return {"mode": mode,
                "first": first.get("usage", {}),
                "second": second.get("usage", {})}
    if mode == "tools":
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
            "temperature": 0,
            "max_tokens": 256,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
        }
        r = post(url, payload)
        choice = (r.get("choices") or [{}])[0]
        calls = (choice.get("message") or {}).get("tool_calls") or []
        ok = False
        if calls:
            try:
                json.loads(calls[0]["function"]["arguments"])
                ok = True
            except Exception:
                ok = False
        return {"mode": mode, "tool_calls": calls, "valid_json_arguments": ok,
                "finish_reason": choice.get("finish_reason")}
    if mode == "vision":
        with open(args.image, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe this image in one sentence."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
            ]}],
            "temperature": 0,
            "max_tokens": 128,
        }
        start = time.perf_counter()
        r = post(url, payload)
        total = time.perf_counter() - start
        return {"mode": mode, "total_s": total,
                "text": (r.get("choices") or [{}])[0].get("message", {}).get("content")}
    if mode == "agent":
        messages = [{"role": "user", "content": "Find the population of Lyon, step by step, using tools."}]
        tools = [{"type": "function", "function": {
            "name": "lookup", "description": "Look up a fact",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]
        total_prompt = total_completion = 0
        turns = 0
        start = time.perf_counter()
        while turns < args.turns:
            r = post(url, {"model": model, "messages": messages, "tools": tools,
                           "temperature": 0, "max_tokens": 256})
            usage = r.get("usage", {})
            total_prompt += usage.get("prompt_tokens", 0)
            total_completion += usage.get("completion_tokens", 0)
            msg = (r.get("choices") or [{}])[0].get("message") or {}
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                break
            for call in calls:
                messages.append({"role": "tool", "tool_call_id": call.get("id"),
                                 "content": "{\"ok\": true, \"result\": \"approx. 520000\"}"})
            turns += 1
        total = time.perf_counter() - start
        return {"mode": mode, "turns": turns, "prompt_tokens": total_prompt,
                "completion_tokens": total_completion, "total_s": total,
                "end_to_end_tok_s": (total_completion / total) if total else None}
    raise SystemExit(f"unknown mode {mode}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", required=True,
                    choices=("prefill", "decode", "endtoend", "cache", "tools", "vision", "agent"))
    ap.add_argument("--prompt-tokens", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--image", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    if args.mode == "vision" and not args.image:
        raise SystemExit("--image is required for vision mode")

    try:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/health", timeout=5):
            pass
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"server not reachable at {args.base_url}: {exc}")

    results = []
    for i in range(args.runs):
        if i:
            time.sleep(0.5)
        results.append(one(args.base_url, args.model, args.mode, args))

    key = {"prefill": "prefill_tok_s", "decode": "decode_tok_s",
           "endtoend": "end_to_end_tok_s", "agent": "end_to_end_tok_s"}.get(args.mode)
    summary = {}
    if key:
        values = [r[key] for r in results if r.get(key)]
        if values:
            summary = {"metric": key, "median": statistics.median(values),
                       "min": min(values), "max": max(values), "runs": len(values)}
    acceptance = [r["draft_acceptance_pct"] for r in results
                  if r.get("draft_acceptance_pct") is not None]
    if acceptance:
        summary["draft_acceptance_pct_median"] = statistics.median(acceptance)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = args.json_out or os.path.join(RESULTS_DIR, f"{stamp}-{args.mode}{('-'+args.label) if args.label else ''}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "label": args.label, "config": vars(args),
                   "results": results, "summary": summary,
                   "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)

    if summary:
        print(f"{args.mode:9s} {summary['metric']:16s} "
              f"median {summary['median']:.2f}  (min {summary['min']:.2f}, max {summary['max']:.2f}, n={summary['runs']})")
    else:
        for r in results:
            print(json.dumps(r, indent=2)[:2000])
    print(f"results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
