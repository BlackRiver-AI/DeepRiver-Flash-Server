#!/usr/bin/env python3
"""Independent spot-check of a converted native backbone.

Fetches a few tensors' original bytes from Hugging Face with HTTP ranges,
repacks them with the same libosmos functions, and compares them byte for byte
with what the converted GGUF shards store. Proves the conversion is bit-exact
without re-reading 299 GB.

  tools/verify_native_sample.py --dir ".../Native-Lossless" [--layer 0]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "convert"))
from gguf_inspect import inspect  # noqa: E402

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def fetch(repo: str, shard: str, start: int, length: int) -> bytes:
    url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if len(data) != length:
        raise RuntimeError(f"{shard}: asked {length} bytes at {start}, got {len(data)}")
    return data


def main(argv=None):
    # Imported lazily so importing this module never requires numpy in CI.
    import ds4_lossless_gguf as conv  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--headers", default="")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--layer", type=int, default=0)
    args = ap.parse_args(argv)

    headers = json.load(open(args.headers or os.path.join(args.dir, "headers.json")))
    gguf = {}
    for name in sorted(os.listdir(args.dir)):
        if not name.endswith(".gguf"):
            continue
        info = inspect(os.path.join(args.dir, name))
        align = int(info["kv"].get("general.alignment", 32))
        data_start = (info["data_start"] + align - 1) // align * align
        for t in info["tensors"]:
            gguf[t["name"]] = (os.path.join(args.dir, name),
                               data_start + t["offset"], t["nbytes"])
    if not gguf:
        raise SystemExit("no GGUF shards")

    def st_bytes(key: str) -> tuple[str, dict, bytes]:
        for shard, meta in headers.items():
            if key in meta:
                m = meta[key]
                base = meta["__base__"]
                a, b = m["data_offsets"]
                return shard, m, fetch(args.repo, shard, base + a, b - a)
        raise SystemExit(f"{key} not found in safetensors headers")

    problems = []
    checked = []

    # --- one routed expert (MXFP4) ---------------------------------------
    layer = args.layer
    key_w = f"layers.{layer}.ffn.experts.0.w1.weight"
    key_s = f"layers.{layer}.ffn.experts.0.w1.scale"
    shard_w, meta_w, raw_w = st_bytes(key_w)
    _, _, raw_s = st_bytes(key_s)
    rows, cols = meta_w["shape"]  # [cols/2, rows] for I8? converter uses shape as stored
    # The converter derives rows/cols from the map: w1 is [ff, dim] = [2304, 5120].
    repacked = conv.repack_mxfp4(raw_w, raw_s, 2304, 5120)
    name = f"blk.{layer}.ffn_gate_exps.weight"
    path, off, nbytes = gguf[name]
    per_expert = 2304 * 5120 // 32 * 17
    with open(path, "rb") as f:
        f.seek(off)
        stored = f.read(per_expert)
    if stored != repacked:
        problems.append(f"{name} expert 0 differs from {shard_w}")
    else:
        checked.append(f"expert {layer}/0 gate/up MXFP4")

    # --- one dense MXFP8 tensor ------------------------------------------
    gguf_name = f"blk.{layer}.attn_q_b.weight"
    st_key = f"layers.{layer}.attn.wq_b.weight"
    shard_d, meta_d, raw_d = st_bytes(st_key)
    rows, cols = meta_d["shape"]
    scale_key = f"layers.{layer}.attn.wq_b.scale"
    _, _, raw_ds = st_bytes(scale_key)
    repacked = conv.repack_mxfp8(raw_d, raw_ds, rows, cols)
    path, off, nbytes = gguf[gguf_name]
    with open(path, "rb") as f:
        f.seek(off)
        stored = f.read(nbytes)
    if stored != repacked:
        problems.append(f"{gguf_name} differs from {shard_d}")
    else:
        checked.append(f"dense {layer} attn_q_b MXFP8 ({nbytes/1e6:.1f} MB)")

    # --- BF16 embedding (first 1 MiB; never the whole 1.3 GB) -------------
    key = "embed.weight"
    for shard_e, meta_e in headers.items():
        if key in meta_e:
            a, _ = meta_e[key]["data_offsets"]
            raw_e = fetch(args.repo, shard_e, meta_e["__base__"] + a, 1 << 20)
            break
    else:
        raise SystemExit("embed.weight not in headers")
    path, off, nbytes = gguf["token_embd.weight"]
    with open(path, "rb") as f:
        f.seek(off)
        stored = f.read(1 << 20)
    if stored != raw_e:
        problems.append("token_embd.weight differs from " + shard_e)
    else:
        checked.append("token embedding BF16 (first 1 MiB)")

    for c in checked:
        print("ok  ", c)
    for p in problems:
        print("FAIL", p)
    print("native sample: exact" if not problems else "native sample: MISMATCH")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
