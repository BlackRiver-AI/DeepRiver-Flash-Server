#!/usr/bin/env python3
"""Turn a DS41_EXPERT_TRACE capture into expert activation counts and a cache
ranking sidecar (DS41_EXPERT_HISTOGRAM_V1) for a Turbo checkpoint.

  python3 tools/turbo/trace_histogram.py --trace calib.trace \
      --json out/freq.json --histogram out/turbo.expert-histogram
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "vendor", "gufo", "tools", "expert_stream"))
from expert_trace import records  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--histogram", default="")
    ap.add_argument("--model-first-shard", default="")
    args = ap.parse_args(argv)

    counts = None
    layers = experts = used = 0
    prepares = 0
    token_rows = None
    for kind, body in records(args.trace):
        if kind == "S":
            layers, experts, used = body["n_layer"], body["n_expert"], body["used"]
            counts = np.zeros((layers, experts), dtype=np.uint64)
            token_rows = np.zeros(layers, dtype=np.uint64)
        elif kind == "P":
            ids = np.frombuffer(body["ids"], dtype="<i4")
            if ids.size == 0:
                continue
            rows = ids.reshape(-1, used)
            # Some trace rows can be negative for dropped routes; ignore them.
            for layer in {int(body["layer"])}:
                layer_ids = rows[:, :]
                valid = layer_ids[layer_ids >= 0]
                if valid.size:
                    counts[layer] += np.bincount(
                        valid.astype(np.int64), minlength=experts
                    ).astype(np.uint64)
                token_rows[layer] += rows.shape[0]
            prepares += 1
    if counts is None:
        raise SystemExit("no trace snapshot found")

    total = counts.sum(axis=1)
    active = total > 0
    layer_stats = []
    for layer in range(layers):
        c = counts[layer]
        nz = np.sort(c[c > 0])[::-1]
        cum = np.cumsum(nz)
        def coverage(frac):
            if total[layer] == 0 or len(nz) == 0:
                return 0.0
            k = int(np.searchsorted(cum, total[layer] * frac) + 1)
            k = min(k, len(nz))
            return float(cum[k - 1] / total[layer])
        layer_stats.append({
            "layer": layer,
            "total": int(total[layer]),
            "nonzero_experts": int((counts[layer] > 0).sum()),
            "top16_share": float(nz[:16].sum() / total[layer]) if total[layer] else 0.0,
            "top64_coverage": float(nz[:64].sum() / total[layer]) if total[layer] else 0.0,
            "top50pct_experts": int(np.searchsorted(cum, total[layer] * 0.5) + 1) if total[layer] else 0,
        })

    doc = {
        "schema": "deepriver-turbo-activation-v1",
        "trace": os.path.abspath(args.trace),
        "layers": layers,
        "experts": experts,
        "top_k": used,
        "prepares": prepares,
        "layer_token_rows": [int(x) for x in token_rows],
        "layer_stats": layer_stats,
        "counts": [[int(x) for x in row] for row in counts],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(doc, f)

    if args.histogram:
        out = args.histogram
        if args.model_first_shard:
            out = args.model_first_shard + ".expert-histogram"
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="ascii") as f:
            f.write("DS41_EXPERT_HISTOGRAM_V1\n")
            for layer in range(layers):
                order = np.argsort(-counts[layer].astype(np.int64), kind="stable")
                for expert in order:
                    if counts[layer, expert]:
                        f.write(f"{layer} {int(expert)} {int(counts[layer, expert])}\n")
        print(f"wrote histogram {out}")
    print(f"wrote {args.json}: {prepares} prepares, {int(counts.sum())} routed uses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
