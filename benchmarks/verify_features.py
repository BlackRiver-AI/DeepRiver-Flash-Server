#!/usr/bin/env python3
"""Feature verification against a running DeepRiver server.

Checks the capabilities the README claims, one at a time, and prints a PASS /
FAIL / SKIP line per check plus a JSON summary. It never starts or stops the
server and never writes to the model cache on purpose beyond the prompt cache
the server manages itself.

    python3 benchmarks/verify_features.py --json-out benchmarks/data/features.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

BASE = "http://127.0.0.1:8091"
MODEL = "blackriver-deepriver-flash-1214"


def get(path: str, timeout: float = 30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def post(payload: dict, timeout: float = 600):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream(payload: dict, timeout: float = 600) -> dict:
    payload = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    events = []
    usage = {}
    first = None
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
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
            events.append(event)
            if event.get("usage"):
                usage = event["usage"]
            if first is None and event.get("choices"):
                delta = event["choices"][0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    first = time.perf_counter()
    return {
        "events": len(events),
        "usage": usage,
        "first_delta_s": None if first is None else first - start,
        "total_s": time.perf_counter() - start,
    }


def tiny_png(width: int = 32, height: int = 32, rgb=(20, 90, 200)) -> bytes:
    """A solid-colour PNG, built without Pillow."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="")
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()
    results = []

    def record(name, status, detail):
        results.append({"check": name, "status": status, "detail": detail})
        print(f"{status:4s} {name}: {detail}")

    for path, label in (("/health", "health"), ("/ready", "ready")):
        try:
            status, body = get(path)
            record(label, "PASS" if status == 200 else "FAIL", f"HTTP {status} {body}")
        except Exception as exc:  # noqa: BLE001
            record(label, "FAIL", repr(exc))

    try:
        status, body = get("/v1/models")
        ids = [m.get("id") for m in body.get("data", [])]
        record("models", "PASS" if MODEL in ids else "FAIL", f"ids={ids}")
    except Exception as exc:  # noqa: BLE001
        record("models", "FAIL", repr(exc))

    # Plain completion with usage counters.
    try:
        body = post({"model": MODEL, "messages": [{"role": "user", "content": "Say OK."}],
                     "max_tokens": 16, "temperature": 0,
                     "thinking": {"type": "disabled"}})
        usage = body.get("usage", {})
        ok = body["choices"][0]["message"]["content"].strip() != "" and usage.get("completion_tokens")
        record("chat.completion", "PASS" if ok else "FAIL",
               f"text={body['choices'][0]['message']['content'][:40]!r} usage={usage.get('completion_tokens')}")
    except Exception as exc:  # noqa: BLE001
        record("chat.completion", "FAIL", repr(exc))

    # Streaming with a usage chunk.
    try:
        r = stream({"model": MODEL, "messages": [{"role": "user", "content": "Count to three."}],
                    "max_tokens": 24, "temperature": 0})
        ok = r["first_delta_s"] is not None and r["usage"].get("completion_tokens")
        record("chat.stream", "PASS" if ok else "FAIL",
               f"events={r['events']} ttft={r['first_delta_s']:.3f}s usage={r['usage'].get('completion_tokens')}")
    except Exception as exc:  # noqa: BLE001
        record("chat.stream", "FAIL", repr(exc))

    # Native reasoning: thinking enabled must produce reasoning_content.
    try:
        body = post({"model": MODEL,
                     "messages": [{"role": "user", "content": "What is 17*23? Think first."}],
                     "max_tokens": 400, "temperature": 0,
                     "thinking": {"type": "enabled"}})
        msg = body["choices"][0]["message"]
        reasoning = msg.get("reasoning_content") or ""
        record("reasoning.native", "PASS" if len(reasoning) > 20 else "FAIL",
               f"reasoning_chars={len(reasoning)} answer={ (msg.get('content') or '')[:40]!r}")
    except Exception as exc:  # noqa: BLE001
        record("reasoning.native", "FAIL", repr(exc))

    # Tool call with valid JSON arguments.
    try:
        body = post({
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
            "max_tokens": 256, "temperature": 0,
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "description": "Current weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                               "required": ["city"]}}}],
        })
        msg = body["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        ok = False
        if calls:
            json.loads(calls[0]["function"]["arguments"])
            ok = True
        record("tools.call", "PASS" if ok else "FAIL", f"calls={len(calls)} {calls[:1]}")
    except Exception as exc:  # noqa: BLE001
        record("tools.call", "FAIL", repr(exc))

    # Vision.
    if args.skip_vision:
        record("vision", "SKIP", "--skip-vision")
    else:
        try:
            png = base64.b64encode(tiny_png()).decode()
            body = post({
                "model": MODEL,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Name the single colour in this image."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
                ]}],
                "max_tokens": 64, "temperature": 0,
                "thinking": {"type": "disabled"},
            })
            text = (body["choices"][0]["message"].get("content") or "").strip()
            ok = any(w in text.lower() for w in ("blue", "azure", "navy", "cyan"))
            record("vision", "PASS" if ok else "FAIL", f"answer={text[:80]!r}")
        except Exception as exc:  # noqa: BLE001
            record("vision", "FAIL", repr(exc))

    # Anthropic-compatible endpoint.
    try:
        req = urllib.request.Request(
            BASE + "/v1/messages",
            data=json.dumps({
                "model": MODEL, "max_tokens": 128,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "Say OK."}],
            }).encode(),
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            body = json.loads(r.read())
        text = "".join(
            b.get("text", "") for b in body.get("content", []) if b.get("type") == "text"
        )
        record("messages.anthropic", "PASS" if text.strip() else "FAIL", f"text={text[:40]!r}")
    except Exception as exc:  # noqa: BLE001
        record("messages.anthropic", "FAIL", repr(exc))

    # Prompt cache reuse on a long identical prompt.
    try:
        text = "Summarize this passage once:\n" + ("The quick brown fox. " * 900)
        payload = {"model": MODEL, "messages": [{"role": "user", "content": text}],
                   "max_tokens": 8, "temperature": 0}
        first = post(payload).get("usage", {})
        second = post(payload).get("usage", {})
        ok = second.get("cached_tokens", 0) > 0
        record("cache.reuse", "PASS" if ok else "FAIL",
               f"cold_cached={first.get('cached_tokens')} warm_cached={second.get('cached_tokens')} of {second.get('prompt_tokens')}")
    except Exception as exc:  # noqa: BLE001
        record("cache.reuse", "FAIL", repr(exc))

    failures = [r for r in results if r["status"] == "FAIL"]
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "base_url": BASE, "model": MODEL, "results": results}, f, indent=2)
        print(f"results: {args.json_out}")
    print(f"{len(results) - len(failures)}/{len(results)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
