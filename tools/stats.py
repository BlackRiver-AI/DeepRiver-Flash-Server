#!/usr/bin/env python3
"""DeepRiver runtime statistics (read-only HTTP + /proc + /sys).

Talks to a *running* server; it never starts one. Reports what the upstream
engine actually exposes and marks the rest explicitly.

Live sources
  GET /metrics   Prometheus counters (tokens, times, prefix cache, lookup)
  GET /slots     per-session prompt/decode ms and cached prompt tokens
  GET /props     context, slot count, sampling defaults
  /proc/meminfo, /proc/pressure/memory
  /sys/class/drm/card*/device/mem_info_gtt_*

Not exported by this build (documented, not invented)
  expert-cache hit rate and SSD read volume : internal store stats, logged at
      shutdown; --from-log parses that line after `stop.sh`
  Engram lookup latency                     : no counter in the engine
  DSpark acceptance                          : per response, not aggregated;
      read usage.draft_tokens/draft_tokens_accepted in any chat completion

Usage
  tools/stats.py                       # one snapshot
  tools/stats.py --watch 10            # every 10 s, interval rates
  tools/stats.py --from-log logs/deepriver.log
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request

GIB = 1024 ** 3


def http_json(url: str):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def http_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read().decode("utf-8", "replace")


def parse_metrics(text: str) -> dict:
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, value = line.rpartition(" ")
        if not name:
            continue
        base = name.split("{", 1)[0]
        try:
            v = float(value)
        except ValueError:
            continue
        values[base] = values.get(base, 0.0) + v
    return values


def meminfo() -> dict:
    out = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                out[key] = int(parts[0]) * 1024
    return out


def pressure() -> dict:
    out = {}
    try:
        with open("/proc/pressure/memory", encoding="ascii") as f:
            for line in f:
                kind, *fields = line.split()
                out[kind] = {k: float(v) for k, v in (x.split("=") for x in fields)}
    except OSError:
        pass
    return out


def gpu_mem():
    for total_path in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_total"):
        device = os.path.dirname(total_path)
        try:
            read = lambda name: int(open(os.path.join(device, name)).read().strip())
            return read("mem_info_gtt_total"), read("mem_info_gtt_used"), read("mem_info_vram_used")
        except OSError:
            continue
    return None


def snapshot(base: str) -> dict:
    metrics = parse_metrics(http_text(base + "/metrics"))
    slots = http_json(base + "/slots")
    props = http_json(base + "/props")
    return {
        "t": time.time(),
        "metrics": metrics,
        "slots": slots,
        "props": props,
        "mem": meminfo(),
        "psi": pressure(),
        "gtt": gpu_mem(),
    }


def rate(cur: float, prev: float, dt: float) -> float | None:
    if prev is None or dt <= 0:
        return None
    return (cur - prev) / dt


def report(prev: dict | None, cur: dict, json_out: bool = False) -> dict:
    m, pm = cur["metrics"], (prev or {}).get("metrics", {})
    dt = cur["t"] - prev["t"] if prev else 0.0

    def counter(name):
        return m.get(name, 0.0)

    prompt_tokens = counter("gufo_slot_prompt_tokens_total")
    prefill_s = counter("gufo_slot_prefill_seconds_total")
    gen_tokens = counter("gufo_slot_generated_tokens_total")
    decode_s = counter("gufo_slot_decode_seconds_total")
    lookup_tokens = counter("gufo_spec_lookup_tokens_total")
    lookup_ok = counter("gufo_spec_lookup_accepted_tokens_total")
    cache_hits = counter("gufo_prefix_cache_hits_total")
    cache_queries = counter("gufo_prefix_cache_queries_total")
    ttft_sum = counter("gufo_time_to_first_token_seconds_sum")
    ttft_n = counter("gufo_time_to_first_token_seconds_count")
    itl_sum = counter("gufo_inter_token_latency_seconds_sum")
    itl_n = counter("gufo_inter_token_latency_seconds_count")

    interval_prefill = rate(prompt_tokens, pm.get("gufo_slot_prompt_tokens_total"), dt)
    interval_decode = rate(gen_tokens, pm.get("gufo_slot_generated_tokens_total"), dt)

    mem = cur["mem"]
    gtt = cur["gtt"]
    psi = cur["psi"].get("some", {})

    result = {
        "prefill_tok_s_cumulative": prompt_tokens / prefill_s if prefill_s else None,
        "decode_tok_s_cumulative": gen_tokens / decode_s if decode_s else None,
        "prefill_tok_s_interval": interval_prefill,
        "decode_tok_s_interval": interval_decode,
        "ttft_ms_mean": 1000 * ttft_sum / ttft_n if ttft_n else None,
        "inter_token_ms_mean": 1000 * itl_sum / itl_n if itl_n else None,
        "lookup_acceptance_pct": 100 * lookup_ok / lookup_tokens if lookup_tokens else None,
        "lookup_tokens": lookup_tokens,
        "prefix_cache_hit_pct": 100 * cache_hits / cache_queries if cache_queries else None,
        "prefix_cache_queries": cache_queries,
        "draft_acceptance": "per response: usage.draft_tokens_accepted / usage.draft_tokens",
        "expert_cache": "not exported live; see --from-log after stop.sh",
        "engram_latency": "not instrumented in this build",
        "host": {
            "total_gib": mem.get("MemTotal", 0) / GIB,
            "available_gib": mem.get("MemAvailable", 0) / GIB,
            "free_gib": mem.get("MemFree", 0) / GIB,
            "swap_used_gib": (mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) / GIB,
            "psi_mem_avg10": psi.get("avg10"),
            "psi_mem_avg60": psi.get("avg60"),
        },
        "gpu": None if not gtt else {
            "gtt_total_gib": gtt[0] / GIB, "gtt_used_gib": gtt[1] / GIB,
            "vram_used_mib": gtt[2] / (1024 ** 2),
        },
        "slots": [
            {k: s.get(k) for k in ("id", "n_ctx", "is_processing", "speculative",
                                   "n_prompt_tokens", "n_prompt_tokens_cache",
                                   "prompt_ms", "predicted_ms")}
            for s in cur["slots"]
        ],
        "props": {k: cur["props"].get(k) for k in ("model", "total_slots", "max_prompt_tokens")},
    }
    if json_out:
        print(json.dumps(result, indent=2))
        return result

    def fmt(v, unit="", p=1):
        return "n/a" if v is None else f"{v:.{p}f}{unit}"

    print(f"prefill      {fmt(result['prefill_tok_s_cumulative'], ' tok/s')}"
          + (f"   interval {fmt(result['prefill_tok_s_interval'], ' tok/s')}" if result["prefill_tok_s_interval"] else ""))
    print(f"decode       {fmt(result['decode_tok_s_cumulative'], ' tok/s')}"
          + (f"   interval {fmt(result['decode_tok_s_interval'], ' tok/s')}" if result["decode_tok_s_interval"] else ""))
    print(f"TTFT mean    {fmt(result['ttft_ms_mean'], ' ms')}   inter-token {fmt(result['inter_token_ms_mean'], ' ms')}")
    print(f"lookup       {fmt(result['lookup_acceptance_pct'], '%')} accepted of {int(result['lookup_tokens'])} tokens (prompt lookup)")
    print(f"DSpark       {result['draft_acceptance']}")
    print(f"prefix cache {fmt(result['prefix_cache_hit_pct'], '%')} hits of {int(result['prefix_cache_queries'])} queries")
    h = result["host"]
    print(f"host         {h['available_gib']:.1f} / {h['total_gib']:.1f} GiB available, swap used {h['swap_used_gib']:.1f} GiB, "
          f"mem PSI10 {fmt(h['psi_mem_avg10'])}")
    if result["gpu"]:
        g = result["gpu"]
        print(f"gpu          GTT {g['gtt_used_gib']:.1f} / {g['gtt_total_gib']:.1f} GiB, VRAM {g['vram_used_mib']:.0f} MiB")
    print(f"expert cache {result['expert_cache']}")
    print(f"engram       {result['engram_latency']}")
    for s in result["slots"]:
        print(f"slot {s['id']}       {s['n_prompt_tokens']} prompt ({s['n_prompt_tokens_cache']} cached), "
              f"prefill {s['prompt_ms']:.0f} ms, decode {s['predicted_ms']:.0f} ms, "
              f"speculative={s['speculative']}")
    return result


LOG_RE = re.compile(
    r"expert cache total: ([\d.]+)% route hits, ([\d.]+) MiB read/token, "
    r"([\d.]+) ms host wait/token \(([\d.]+) routes, ([\d.]+) reads\), "
    r"([\d.]+) GiB allocated, ([\d.]+) GiB prefetched \(([\d.]+) GiB dropped\)")


def from_log(path: str) -> int:
    hits = read = None
    direct = buffered = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LOG_RE.search(line)
            if m:
                hits = float(m.group(1))
                read = tuple(float(m.group(i)) for i in range(2, 9))
            m2 = re.search(r"expert reads: (\d+) direct, (\d+) buffered", line)
            if m2:
                direct, buffered = int(m2.group(1)), int(m2.group(2))
    if hits is None:
        print("no expert-cache summary in this log (written when the engine closes)", file=sys.stderr)
        return 1
    print(f"expert cache  {hits:.1f}% route hits")
    print(f"SSD traffic   {read[0]:.2f} MiB read/token, {read[1]:.2f} ms host wait/token "
          f"({read[2]:.2f} routes, {read[3]:.2f} reads)")
    print(f"cache         {read[4]:.2f} GiB allocated, {read[5]:.2f} GiB prefetched, {read[6]:.2f} GiB dropped")
    if direct is not None:
        print(f"reads         {direct} direct, {buffered} buffered")
    print("note          throughput (MiB/s) and Engram latency are not logged; "
          "read/token and wait/token are the upstream proxies")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--watch", type=float, default=0, help="seconds between samples")
    ap.add_argument("--count", type=int, default=0, help="samples when watching (0 = forever)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--from-log", default="")
    args = ap.parse_args(argv)

    if args.from_log:
        return from_log(args.from_log)

    base = args.base_url.rstrip("/")
    prev = None
    n = 0
    while True:
        try:
            cur = snapshot(base)
        except Exception as exc:  # noqa: BLE001 - CLI reporting
            print(f"stats: cannot read {base}: {exc}", file=sys.stderr)
            return 2
        report(prev, cur, args.json)
        prev = cur
        n += 1
        if not args.watch or (args.count and n >= args.count):
            return 0
        print()
        time.sleep(args.watch)


if __name__ == "__main__":
    sys.exit(main())
