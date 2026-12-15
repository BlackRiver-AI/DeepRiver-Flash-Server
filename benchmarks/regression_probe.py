#!/usr/bin/env python3
"""Probe the post-prefill decode regression.

V0.2.0 decodes at ~20 tok/s (no speculation) when the expert cache is settled,
but the first requests after a long prefill run slower, recovering over several
requests. This script drives that sequence deliberately and correlates each
request with the server's own counters, so the cause can be argued from data
instead of from the cache-hit rate.

Sequence per cycle:

    decode x W          warm reference for this session
    prefill <tokens>    one fresh long prompt
    decode x N          the recovery sequence

Every decode uses the same short prompt so the only variable is server state.

    python3 benchmarks/regression_probe.py --log logs/deepriver.log --json-out ...

The server must already be running. Nothing here changes its configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import bench  # noqa: E402

URL = "http://127.0.0.1:8091/v1/chat/completions"
MODEL = "blackriver-deepriver-flash-1214"
CODE_PROMPT = (
    "Write a Python function `merge_intervals(intervals)` that merges "
    "overlapping intervals and returns the sorted result. Include type hints "
    "and a short docstring. Output only the code."
)

COMPLETED = re.compile(r"request=(r\d+) event=completed .*?")
INTERVAL = re.compile(r"expert cache interval: (.*)")


def decode(max_tokens: int = 128) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": CODE_PROMPT}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
    }
    r = bench.stream(URL, payload)
    usage = r["usage"]
    gen = usage.get("completion_tokens", 0)
    decode_s = r["total_s"] - (r["first_token_s"] or 0.0)
    return {
        "kind": "decode",
        "started": time.time(),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "generated": gen,
        "cached_tokens": usage.get("cached_tokens", 0),
        "ttft_s": r["first_token_s"],
        "total_s": r["total_s"],
        "decode_tok_s": gen / decode_s if decode_s > 0 else None,
        "draft_tokens": usage.get("draft_tokens", 0),
        "draft_accepted": usage.get("draft_tokens_accepted", 0),
    }


def prefill(tokens: int) -> dict:
    text = f"[probe {uuid.uuid4().hex}]\n" + bench.make_text(tokens) + "\nReply with OK."
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 1,
        "cache_prompt": False,
        "thinking": {"type": "disabled"},
    }
    r = bench.stream(URL, payload)
    usage = r["usage"]
    prompt = usage.get("prompt_tokens", 0)
    ttft = r["first_token_s"] or r["total_s"]
    return {
        "kind": "prefill",
        "started": time.time(),
        "requested": tokens,
        "prompt_tokens": prompt,
        "ttft_s": ttft,
        "prefill_tok_s": prompt / ttft if ttft else None,
    }


def server_log(path: str, since: float, requests_seen: int, intervals_seen: int):
    """Return the completed-request and interval lines written since `since`."""
    requests, intervals = [], []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = re.search(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
                if not m:
                    continue
                if INTERVAL.search(line):
                    intervals.append(line.strip())
                elif "event=completed" in line:
                    requests.append(line.strip())
    except OSError as exc:
        print(f"probe: cannot read {path}: {exc}", file=sys.stderr)
    return requests[requests_seen:], intervals[intervals_seen:]


def parse_completed(line: str) -> dict:
    out = {}
    for key in ("prompt_tokens", "cached_tokens", "prefill_tokens",
                "generated_tokens", "ttft_ms", "decode_tps", "prefill_tps",
                "draft_accepted", "draft_proposed", "cache"):
        m = re.search(rf"\b{key}=([0-9.]+|[a-z]+)", line)
        if m:
            value = m.group(1)
            try:
                out[key] = float(value) if "." in value else int(value)
            except ValueError:
                out[key] = value
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(ROOT, "logs", "deepriver.log"))
    ap.add_argument("--prefill-tokens", type=int, default=32768)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--recover", type=int, default=10)
    ap.add_argument("--decoded-tokens", type=int, default=128)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=5):
        pass

    log_path = os.path.realpath(args.log)
    seen_requests = 0
    seen_intervals = 0
    if os.path.exists(log_path):
        body = open(log_path, errors="replace").read()
        seen_requests = body.count("event=completed")
        seen_intervals = len(INTERVAL.findall(body))

    records = []
    for cycle in range(args.cycles):
        for _ in range(args.warm):
            rec = decode(args.decoded_tokens)
            rec.update(cycle=cycle, phase="warm")
            records.append(rec)
            print(f"cycle {cycle} warm    {rec['decode_tok_s']:.2f} tok/s", flush=True)

        rec = prefill(args.prefill_tokens)
        rec.update(cycle=cycle, phase="prefill")
        records.append(rec)
        print(f"cycle {cycle} prefill {rec['prompt_tokens']} tok at "
              f"{rec['prefill_tok_s']:.1f} tok/s", flush=True)

        for i in range(args.recover):
            rec = decode(args.decoded_tokens)
            rec.update(cycle=cycle, phase="recover", index=i)
            records.append(rec)
            print(f"cycle {cycle} recov {i:2d} {rec['decode_tok_s']:6.2f} tok/s "
                  f"cached={rec['cached_tokens']}/{rec['prompt_tokens']}", flush=True)

    requests, intervals = server_log(log_path, 0, seen_requests, seen_intervals)
    for rec, line in zip([r for r in records if r["kind"] == "decode"], requests):
        rec["server"] = parse_completed(line)
        rec["server_line"] = line

    cycles = []
    for cycle in range(args.cycles):
        warm = [r["decode_tok_s"] for r in records
                if r.get("cycle") == cycle and r.get("phase") == "warm"]
        recov = [r["decode_tok_s"] for r in records
                 if r.get("cycle") == cycle and r.get("phase") == "recover"]
        pre = [r for r in records
               if r.get("cycle") == cycle and r.get("phase") == "prefill"]
        cycles.append({
            "cycle": cycle,
            "warm_median_tok_s": statistics.median(warm) if warm else None,
            "recover": recov,
            "recover_median_tok_s": statistics.median(recov) if recov else None,
            "prefill_tok_s": pre[0]["prefill_tok_s"] if pre else None,
            "prefill_tokens": pre[0]["prompt_tokens"] if pre else None,
        })

    payload = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prefill_tokens": args.prefill_tokens,
        "decoded_tokens": args.decoded_tokens,
        "cycles": cycles,
        "records": records,
        "expert_cache_intervals": intervals,
    }
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"probe: {args.json_out}")

    print()
    for c in cycles:
        print(f"cycle {c['cycle']}: warm {c['warm_median_tok_s']:.2f} -> "
              f"recovery median {c['recover_median_tok_s']:.2f} tok/s")
        print("  " + "  ".join(f"{v:.1f}" for v in c["recover"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
