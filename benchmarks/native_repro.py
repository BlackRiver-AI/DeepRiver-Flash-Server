#!/usr/bin/env python3
"""Reproduce the libosmos v0.31.0 lossless benchmark shape against a running
DeepRiver native server.

  python3 benchmarks/native_repro.py --out artifacts/v0.4-native/libosmos-repro.json \
      [--base http://127.0.0.1:8091] [--model DeepRiver-V4.1-Flash-Native] \
      [--turns 8] [--tokens 256] [--context-tokens 6117] [--log logs/latest.log]

The libosmos reference is an 8-turn x 256-token rig-resume replay with the
4.68 GB IQ2_XS DSpark drafter, `guess=ON`, default sampling settings, on a
128 GB Strix Halo. Its reported 528.9 tok/s "prefill" is the median of
incremental turn prefill (162.3 tok/s cold T1 for 6,117 tokens), not a cold
full-prompt rate. This script records both a cold first-turn read and the
incremental turns, greedy, with the server's own usage counters and the
process's /proc/<pid>/io read_bytes so physical SSD traffic is explicit.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import urllib.request

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
         "lima mike november oscar papa quebec romeo sierra tango").split()


def build_context(target_words: int, seed: int = 7) -> str:
    """Deterministic technical-looking context of roughly target_words words."""
    import random
    rng = random.Random(seed)
    lines = []
    i = 0
    while i < target_words:
        n = min(9, target_words - i)
        lines.append(f"entry {len(lines):04d}: " + " ".join(rng.choice(WORDS) for _ in range(n)))
        i += n
    return "\n".join(lines)


def post(base: str, body: dict, timeout: float = 1800.0):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data, time.monotonic() - t0


def io_read_bytes(pid: int) -> int:
    try:
        for line in open(f"/proc/{pid}/io"):
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="DeepRiver-V4.1-Flash-Native")
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--context-tokens", type=int, default=6117)
    ap.add_argument("--log", default="")
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--greedy", action="store_true")
    args = ap.parse_args()

    if not args.pid:
        try:
            args.pid = int(open(os.path.join(os.path.dirname(__file__), "..", "run", "deepriver.pid")).read().strip())
        except OSError:
            args.pid = 0

    # ~1.3 words/token for technical prose; use words -> measured prompt_tokens.
    context = build_context(int(args.context_tokens / 1.25))
    messages = [{"role": "user", "content":
                 "The following log is context for a long coding session.\n" + context +
                 "\n\nTask: List 40 short numbered facts about the ocean, one per line."}]
    rows = []
    io0 = io_read_bytes(args.pid) if args.pid else 0
    t_all = time.monotonic()
    for turn in range(args.turns):
        body = {"model": args.model, "messages": messages,
                "max_tokens": args.tokens, "temperature": 0,
                "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        before_io = io_read_bytes(args.pid) if args.pid else 0
        data, wall = post(args.base, body)
        after_io = io_read_bytes(args.pid) if args.pid else 0
        c = data["choices"][0]
        u = data.get("usage", {})
        g = u.get("gufo", {})
        answer = c.get("message", {}).get("content") or ""
        rows.append({
            "turn": turn + 1,
            "wall_s": wall,
            "prompt_tokens": u.get("prompt_tokens"),
            "cached_tokens": u.get("cached_tokens"),
            "prefill_tokens": g.get("prefill_tokens", u.get("prompt_tokens", 0) - u.get("cached_tokens", 0)),
            "generated_tokens": u.get("completion_tokens"),
            "finish": c.get("finish_reason"),
            "prefill_ms": g.get("prefill_ms"),
            "decode_ms": g.get("decode_ms"),
            "prefill_tps": g.get("prefill_tps"),
            "decode_tps": (u.get("completion_tokens", 0) * 1000.0 / g["decode_ms"]) if g.get("decode_ms") else None,
            "draft_accepted": u.get("draft_tokens_accepted"),
            "draft_proposed": u.get("draft_tokens"),
            "read_bytes": after_io - before_io,
            "answer_head": answer[:120],
        })
        print(f"turn {turn+1}: prompt={rows[-1]['prompt_tokens']} cached={rows[-1]['cached_tokens']} "
              f"gen={rows[-1]['generated_tokens']} prefill_ms={rows[-1]['prefill_ms']} "
              f"decode_ms={rows[-1]['decode_ms']} read={rows[-1]['read_bytes']/1e9:.2f} GB", flush=True)
        # Continue the conversation so the next turn is an incremental prefill.
        messages = messages + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": f"Turn {turn + 2}: briefly continue the list with 4 more facts."},
        ]

    def median(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return statistics.median(vals) if vals else None

    prefill_vals = [r["prefill_tps"] for r in rows if r.get("prefill_tps")]
    decode_vals = [r["decode_tps"] for r in rows if r.get("decode_tps")]
    summary = {
        "turns": args.turns,
        "tokens_per_turn": args.tokens,
        "median_prefill_tps": statistics.median(prefill_vals) if prefill_vals else None,
        "cold_t1_prefill_tps": rows[0]["prefill_tps"] if rows else None,
        "median_decode_tps": statistics.median(decode_vals) if decode_vals else None,
        "read_bytes_total": sum(r["read_bytes"] for r in rows),
        "generated_total": sum(r["generated_tokens"] or 0 for r in rows),
        "wall_s": time.monotonic() - t_all,
    }
    summary["read_mib_per_generated_token"] = (
        summary["read_bytes_total"] / (1 << 20) / summary["generated_total"]
        if summary["generated_total"] else None)
    out = {"schema": "deepriver-native-repro-v1", "settings": vars(args),
           "summary": summary, "turns": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
