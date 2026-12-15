#!/usr/bin/env python3
"""Write a small synthetic DeepSeek V4.1 Flash GGUF adapter for testing.

The adapter is the same format the ecosystem produces: `general.type = adapter`,
`adapter.type = lora`, `adapter.lora_alpha`, and per target `<base>.lora_a` /
`<base>.lora_b` F32 tensors. It is deliberately not a copy of any real adapter:
the values are a known constant so a test can predict the contribution.

    python3 tools/lora/make_synthetic_adapter.py --out /tmp/synth.gguf \
        --layers 0,1,14 --rank 1 --a 0.05 --b 0.05

Geometry (the 1214 checkpoint, GGUF order [ne0, ne1], per-expert adds ne2):

    attn_output_b   a [8192, r]      b [r, 5120]
    ffn_down_shexp  a [2304, r]      b [r, 5120]
    ffn_down_exps   a [2304, r, 384] b [r, 5120, 384]
    engram_kv       a [6144, r]      b [r, 25600]

Only the requested layers are written, so a test can exercise dense execution
at every layer and the routed path at a few without producing a 460 MB file.
"""

from __future__ import annotations

import argparse
import struct

# GGUF metadata value types.
STR, U32, F32 = 8, 4, 6

ALIGN = 32


def gguf_string(s: str) -> bytes:
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def kv_entry(key: str, vtype: int, value) -> bytes:
    out = gguf_string(key) + struct.pack("<I", vtype)
    if vtype == STR:
        out += gguf_string(value)
    elif vtype == U32:
        out += struct.pack("<I", value)
    elif vtype == F32:
        out += struct.pack("<f", value)
    else:
        raise ValueError(vtype)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,1,14")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--a", type=float, default=0.05)
    ap.add_argument("--b", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    r = args.rank

    tensors: list[tuple[str, tuple[int, ...], bytes]] = []

    def add(name: str, dims: tuple[int, ...], fill: float) -> None:
        n = 1
        for d in dims:
            n *= d
        tensors.append((name, dims, struct.pack("<%df" % n, *([fill] * n))))

    for layer in layers:
        add(f"blk.{layer}.attn_output_b.weight.lora_a", (8192, r), args.a)
        add(f"blk.{layer}.attn_output_b.weight.lora_b", (r, 5120), args.b)
        add(f"blk.{layer}.ffn_down_shexp.weight.lora_a", (2304, r), args.a)
        add(f"blk.{layer}.ffn_down_shexp.weight.lora_b", (r, 5120), args.b)
        add(f"blk.{layer}.ffn_down_exps.weight.lora_a", (2304, r, 384), args.a)
        add(f"blk.{layer}.ffn_down_exps.weight.lora_b", (r, 5120, 384), args.b)
        if layer in (1, 14):  # the checkpoint's Engram layers
            add(f"blk.{layer}.engram_kv.weight.lora_a", (6144, r), args.a)
            add(f"blk.{layer}.engram_kv.weight.lora_b", (r, 25600), args.b)

    meta = [
        kv_entry("general.architecture", STR, "deepseek41"),
        kv_entry("general.type", STR, "adapter"),
        kv_entry("general.name", STR, "synthetic-test-adapter"),
        kv_entry("adapter.type", STR, "lora"),
        kv_entry("adapter.lora_alpha", F32, args.alpha),
    ]

    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta))
    for entry in meta:
        header += entry

    # Tensor infos: offsets are into the data blob, aligned.
    data = bytearray()
    infos = b""
    for name, dims, payload in tensors:
        while len(data) % ALIGN:
            data.append(0)
        infos += gguf_string(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", 0)  # F32
        infos += struct.pack("<Q", len(data))
        data += payload

    out = header + infos
    while len(out) % ALIGN:
        out += b"\0"
    out += bytes(data)
    with open(args.out, "wb") as f:
        f.write(out)
    print(f"wrote {args.out}: {len(tensors)} tensors, {len(out)} bytes, "
          f"layers={layers} rank={r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
