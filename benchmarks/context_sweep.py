#!/usr/bin/env python3
"""Decode and prefill throughput as a function of context occupancy.

Published decode figures are measured on a short prompt. An agent spends most
of its life at 8K-32K of context, so the interesting question is what a token
costs once the cache is full. This script answers it directly: each size sends
one fresh prompt of that length and generates from it, so the decode runs at
exactly that context occupancy.

    python3 benchmarks/context_sweep.py --sizes 1024,4096,8192,16384,32768 --gen 64

Every prompt carries a unique prefix, so prefill is real work and not a
restore. One request per size, in ascending order, so the KV allocation grows
monotonically like a real session.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import bench  # noqa: E402

URL = "http://127.0.0.1:8091/v1/chat/completions"
MODEL = "blackriver-deepriver-flash-1214"

# The generation workload is the same code question used by the campaign, so
# decode throughput at context can be compared with the short-prompt figures.
# It must produce a comparable stream of tokens; a one-word answer would time
# two tokens and report noise.
QUESTION = (
    "\n\nThe passage above is filler; ignore it. Now answer this separate "
    "question. Write a Python function `merge_intervals(intervals)` that "
    "merges overlapping intervals and returns the sorted result. Include type "
    "hints and a short docstring. Output only the code."
)


def one(size: int, gen_tokens: int) -> dict:
    body = f"[ctx {uuid.uuid4().hex}] " + bench.make_text(size) + QUESTION
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": body}],
        "temperature": 0,
        "max_tokens": gen_tokens,
        "thinking": {"type": "disabled"},
    }
    start = time.perf_counter()
    r = bench.stream(URL, payload)
    usage = r["usage"]
    prompt = usage.get("prompt_tokens", 0)
    gen = usage.get("completion_tokens", 0)
    ttft = r["first_token_s"]
    decode_s = r["total_s"] - (ttft or 0.0)
    drafted = usage.get("draft_tokens", 0)
    accepted = usage.get("draft_tokens_accepted", 0)
    return {
        "requested_context": size,
        "prompt_tokens": prompt,
        "generated_tokens": gen,
        "ttft_s": ttft,
        "prefill_tok_s": (prompt / ttft) if ttft else None,
        "decode_tok_s": (gen / decode_s) if decode_s > 0 else None,
        "total_s": r["total_s"],
        "cached_tokens": usage.get("cached_tokens", 0),
        "draft_tokens": drafted,
        "draft_acceptance_pct": (100.0 * accepted / drafted) if drafted else None,
        "text": r["text"][:40],
        "wall_s": time.perf_counter() - start,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1024,4096,8192,16384,32768")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=5):
        pass

    results = []
    for size in (int(x) for x in args.sizes.split(",")):
        rec = one(size, args.gen)
        results.append(rec)
        print(f"ctx {rec['prompt_tokens']:6d}  prefill {rec['prefill_tok_s']:7.1f} tok/s"
              f"  ttft {rec['ttft_s']:7.2f}s  decode {rec['decode_tok_s']:6.2f} tok/s"
              f"  acc {rec['draft_acceptance_pct'] or 0:5.1f}%", flush=True)

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({
                "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "protocol": {
                    "prompt": "unique UUID prefix + filler + fixed question",
                    "gen_tokens": args.gen,
                    "temperature": 0,
                    "thinking": "disabled",
                    "order": "ascending, one request per size",
                },
                "results": results,
            }, f, indent=2)
        print(f"sweep: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
