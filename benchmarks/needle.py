#!/usr/bin/env python3
"""Needle-in-context retrieval check.

The project says 1M context is allocated but retrieval is not validated. This
is the smallest honest test: place one unique fact at a known depth in a long
filler passage, ask for it, and check the answer. It measures retrieval at the
depths tested, not general long-context quality.

    python3 benchmarks/needle.py --sizes 16384,65536 --depths 0.1,0.5,0.9

Each request carries a unique prefix so nothing is restored from the prompt
cache. A miss is reported as a miss; there is no retry and no cherry-picking.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import bench  # noqa: E402

URL = "http://127.0.0.1:8091/v1/chat/completions"
MODEL = "blackriver-deepriver-flash-1214"

NEEDLE = "The maintenance access code is {code}. "
QUESTION = (
    "\n\nWhat is the maintenance access code stated in the passage? "
    "Answer with the code only."
)


def build(size: int, depth: float, code: str) -> str:
    """Filler with the needle at `depth` of the way through."""
    filler_tokens = max(size - 40, 64)
    head = int(filler_tokens * depth)
    parts = [
        f"[doc {uuid.uuid4().hex}] ",
        bench.make_text(max(head, 1)),
        NEEDLE.format(code=code),
        bench.make_text(max(filler_tokens - head, 1)),
        QUESTION,
    ]
    return "".join(parts)


def ask(text: str) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 32,
        "thinking": {"type": "disabled"},
    }
    start = time.perf_counter()
    r = bench.stream(URL, payload)
    return {
        "text": r["text"].strip(),
        "prompt_tokens": r["usage"].get("prompt_tokens", 0),
        "ttft_s": r["first_token_s"],
        "total_s": r["total_s"],
        "wall_s": time.perf_counter() - start,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="16384,65536")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=5):
        pass

    results = []
    ok = 0
    total = 0
    for size in (int(x) for x in args.sizes.split(",")):
        for depth in (float(x) for x in args.depths.split(",")):
            # A fresh random code per probe: the model cannot guess it.
            code = "QX-" + uuid.uuid4().hex[:6].upper()
            rec = ask(build(size, depth, code))
            found = bool(re.search(re.escape(code), rec["text"], re.IGNORECASE))
            total += 1
            ok += found
            results.append({
                "requested_tokens": size,
                "depth": depth,
                "code": code,
                "answer": rec["text"][:120],
                "found": found,
                "prompt_tokens": rec["prompt_tokens"],
                "ttft_s": rec["ttft_s"],
                "total_s": rec["total_s"],
            })
            print(f"size {rec['prompt_tokens']:6d} depth {depth:.1f} "
                  f"{'FOUND' if found else 'MISS '} answer={rec['text'][:40]!r}",
                  flush=True)

    print(f"\nretrieval: {ok}/{total}")
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({
                "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "protocol": "one unique code per probe, greedy, thinking disabled",
                "found": ok,
                "total": total,
                "results": results,
            }, f, indent=2)
        print(f"needle: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
