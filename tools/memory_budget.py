#!/usr/bin/env python3
"""DeepRiver memory budget from real model metadata and live host memory.

Computes what a DeepRiver run needs before anything is loaded:

  resident dense weights + router copy + KV cache + prefill scratch
  + optional DSpark drafter + optional vision projector + host headroom

and what is left for the streamed expert cache. The Engram table is *not*
resident: it stays on the NVMe and is read row by row.

Usage:
  tools/memory_budget.py --model-root DIR [--dspark FILE] [--mmproj FILE]
                         --context 32768 --sessions 1 --profile safe

Profiles are fixed policy, not tuning: Safe leaves the most memory to the
rest of the system, Maximum is only ever selected explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_inspect import inspect  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2

# Engine constants (mirrored from runtime/). Keep in sync with the C++ side.
N_LAYER = 40
N_EMBD = 5120
N_HEAD = 64
N_HEAD_DIM = 512
N_EXPERT = 384
N_INDEXER_HEAD = 32
N_INDEXER_HEAD_DIM = 128
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
CANDIDATE_SOURCE_LAYER = 20
N_SWA = 128

# FP4 compressed KV rows (v41_decode.cpp): kCompCodeBytes + kCompScaleBytes,
# kIndexCodeBytes + kIndexScaleBytes.
COMP_ROW_BYTES = N_HEAD_DIM // 2 + N_HEAD_DIM // 16          # 288
INDEX_ROW_BYTES = N_INDEXER_HEAD_DIM // 2 + N_INDEXER_HEAD_DIM // 32  # 68


def compress_ratio(layer: int) -> int:
    if layer < 2:
        return 0
    return 2 if layer < CANDIDATE_SOURCE_LAYER else 1


def kv_bytes_per_token() -> int:
    total = 0
    for layer in KV_SOURCE_LAYERS:
        total += COMP_ROW_BYTES // compress_ratio(layer)
    for layer in INDEX_SOURCE_LAYERS:
        total += INDEX_ROW_BYTES // compress_ratio(layer)
    # The 128-row sliding window ring is per decoder, not per token.
    return total


PROFILES = {
    # name: (minimum host headroom GiB, proposed expert cache cap GiB or None)
    # A cap is a ceiling, never an allocation: the real cache is also limited
    # by MemAvailable minus the fixed footprint (weights, KV, scratch, drafter,
    # vision) minus the headroom. "maximum" has no cap and is therefore fully
    # dynamic.
    "safe": (16.0, 32.0),
    "balanced": (8.0, 64.0),
    "performance": (6.0, 85.0),
    "maximum": (4.0, None),
}


def meminfo() -> dict:
    values = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                values[key] = int(parts[0]) * 1024  # kB -> bytes
    return values


def gtt_used() -> int | None:
    import glob
    for dev in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        try:
            with open(dev, encoding="ascii") as f:
                return int(f.read().strip())
        except OSError:
            continue
    return None


def first_shard(model_root: str) -> str:
    candidates = [f for f in sorted(os.listdir(model_root))
                  if "-00001-of-" in f and f.endswith(".gguf")]
    if len(candidates) != 1:
        raise SystemExit(f"expected one *-00001-of-*.gguf in {model_root}, "
                         f"found {len(candidates)}")
    return os.path.join(model_root, candidates[0])


def shard_paths(first: str) -> list[str]:
    count = int(first.rsplit("-of-", 1)[1].split(".")[0])
    prefix = first.rsplit("-00001-of-", 1)[0]
    return [f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]


def model_accounting(model_root: str) -> dict:
    headers = [inspect(p) for p in shard_paths(first_shard(model_root))]
    tensors = {}
    engram = None
    for header in headers:
        for t in header["tensors"]:
            if t["name"] == "per_layer_token_embd.weight":
                engram = t
            else:
                tensors[t["name"]] = t
    routed = sum(tensors[n]["nbytes"] for n in tensors
                 if n.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight",
                                "ffn_down_exps.weight")))
    token_embd = tensors["token_embd.weight"]["nbytes"]  # host-mapped
    total = sum(t["nbytes"] for t in tensors.values())
    return {
        "backbone_bytes": total,
        "routed_bytes": routed,
        "token_embd_bytes": token_embd,
        # Device-resident dense weights: everything not streamed and not
        # decoded on the host.
        "resident_dense_bytes": total - routed - token_embd,
        "engram_bytes": 0 if engram is None else engram["nbytes"],
        "experts": N_EXPERT,
        "layers": N_LAYER,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--dspark")
    ap.add_argument("--mmproj")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--sessions", type=int, default=1)
    ap.add_argument("--prefill-batch", type=int, default=2048)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="safe")
    ap.add_argument("--expert-cache-bytes", type=int, default=None,
                    help="explicit cache size; still checked against free memory")
    ap.add_argument("--available-bytes", type=int, default=None,
                    help="override MemAvailable (for planning/reporting)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    acct = model_accounting(args.model_root)
    mi = meminfo()
    total = mi["MemTotal"]
    available = args.available_bytes if args.available_bytes is not None else mi["MemAvailable"]

    # Router BF16 copy (narrow_f32_routers uploads one per layer).
    router_bytes = N_LAYER * N_EMBD * N_EXPERT * 2
    scratch = 2 * GIB + int(args.prefill_batch * 0.6 * MIB)

    kv_per_session = args.context * kv_bytes_per_token() + args.context * 8 + MIB
    kv_bytes = kv_per_session * args.sessions

    dspark_bytes = 0
    if args.dspark:
        d = inspect(args.dspark)
        dspark_bytes = d["tensor_bytes"] + (512 * MIB)  # draft head + scratch
    vision_bytes = 0
    if args.mmproj:
        vision_bytes = inspect(args.mmproj)["tensor_bytes"]

    headroom_gib, cap_gib = PROFILES[args.profile]
    headroom = int(max(headroom_gib * GIB, 0.12 * total if args.profile == "safe" else 0))
    fixed = (acct["resident_dense_bytes"] + router_bytes + scratch + kv_bytes
             + dspark_bytes + vision_bytes)
    free_for_cache = available - fixed - headroom
    cap = None if cap_gib is None else int(cap_gib * GIB)
    cache = max(0, free_for_cache)
    if cap is not None:
        cache = min(cache, cap)

    # An explicit size ignores the profile cap but must still leave at least
    # 4 GiB to the host. This is the only place a user number is accepted.
    max_cache = max(0, available - fixed - 4 * GIB)
    explicit = args.expert_cache_bytes
    if explicit is not None:
        cache = explicit
        if explicit > max_cache:
            free_for_cache = -1  # forces ok == False below
    else:
        max_cache = cap if cap is not None else max_cache

    expert_bytes = acct["routed_bytes"]
    per_expert = expert_bytes // (N_LAYER * N_EXPERT)
    cache_pct = 0.0 if expert_bytes == 0 else 100.0 * cache / expert_bytes

    ok = cache >= 4 * GIB and (explicit is None or explicit <= max_cache)
    result = {
        "ok": ok,
        "profile": args.profile,
        "context": args.context,
        "sessions": args.sessions,
        "model": {
            "backbone_gib": acct["backbone_bytes"] / GIB,
            "routed_experts_gib": expert_bytes / GIB,
            "resident_dense_gib": acct["resident_dense_bytes"] / GIB,
            "engram_on_disk_gib": acct["engram_bytes"] / GIB,
            "per_expert_bytes": per_expert,
        },
        "budget": {
            "mem_total_gib": total / GIB,
            "mem_available_gib": available / GIB,
            "gtt_used_gib": None if gtt_used() is None else gtt_used() / GIB,
            "resident_dense_gib": acct["resident_dense_bytes"] / GIB,
            "router_copy_gib": router_bytes / GIB,
            "kv_cache_gib": kv_bytes / GIB,
            "kv_bytes_per_token": kv_bytes_per_token(),
            "scratch_gib": scratch / GIB,
            "dspark_gib": dspark_bytes / GIB,
            "vision_gib": vision_bytes / GIB,
            "headroom_gib": headroom / GIB,
        },
        "expert_cache": {
            "bytes": cache,
            "gib": cache / GIB,
            "cap_gib": None if cap is None else cap / GIB,
            "max_gib": max_cache / GIB,
            "explicit": explicit is not None,
            "share_of_experts_pct": cache_pct,
            "experts_equivalent": cache // per_expert if per_expert else 0,
        },
        "warnings": [],
    }
    if explicit is not None and explicit > max_cache:
        result["warnings"].append(
            f"requested expert cache {explicit / GIB:.1f} GiB exceeds the "
            f"{max_cache / GIB:.1f} GiB that leaves 4 GiB to the host")
    if explicit is None and cache < 4 * GIB:
        result["warnings"].append(
            "less than 4 GiB would remain for the expert cache; stop other "
            "GPU workloads or choose a larger memory profile")
    gtt = gtt_used()
    if gtt and gtt > 8 * GIB:
        result["warnings"].append(
            f"another GPU workload holds {gtt / GIB:.1f} GiB of GTT; the expert "
            "cache estimate assumes MemAvailable is accurate")
    if args.profile == "maximum":
        result["warnings"].append(
            "maximum profile leaves only 4 GiB to the desktop and other apps")
    elif args.profile == "performance":
        result["warnings"].append(
            "performance profile proposes 85 GiB of cache and leaves ~6 GiB "
            "of headroom; use it when this server owns the machine")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        b = result["budget"]
        m = result["model"]
        c = result["expert_cache"]
        print(f"profile: {args.profile}  context: {args.context}  sessions: {args.sessions}")
        print(f"  model:      backbone {m['backbone_gib']:.2f} GiB, "
              f"routed experts {m['routed_experts_gib']:.2f} GiB, "
              f"resident dense {m['resident_dense_gib']:.2f} GiB")
        print(f"  on disk:    Engram {m['engram_on_disk_gib']:.2f} GiB (not resident)")
        print(f"  host:       MemTotal {b['mem_total_gib']:.1f} GiB, "
              f"MemAvailable {b['mem_available_gib']:.1f} GiB"
              + (f", GTT used {b['gtt_used_gib']:.1f} GiB" if b["gtt_used_gib"] else ""))
        print(f"  fixed:      dense {b['resident_dense_gib']:.2f} + routers "
              f"{b['router_copy_gib']:.2f} + KV {b['kv_cache_gib']:.2f} "
              f"({b['kv_bytes_per_token']} B/token) + scratch {b['scratch_gib']:.2f}"
              + (f" + drafter {b['dspark_gib']:.2f}" if b["dspark_gib"] else "")
              + (f" + vision {b['vision_gib']:.2f}" if b["vision_gib"] else ""))
        print(f"  headroom:   {b['headroom_gib']:.2f} GiB")
        print(f"  cache:      {c['gib']:.2f} GiB "
              f"({c['share_of_experts_pct']:.1f}% of routed experts, "
              f"~{c['experts_equivalent']:,} expert-layer rows)"
              + (f", cap {c['cap_gib']:.0f} GiB" if c["cap_gib"] else ""))
        for w in result["warnings"]:
            print(f"  warning:    {w}")
        print("  ok" if ok else "  NOT ENOUGH MEMORY")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
