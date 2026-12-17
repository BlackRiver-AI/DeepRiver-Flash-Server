#!/usr/bin/env python3
"""Read-only GGUF metadata inspector (stdlib only).

Reads only the header/metadata region of a GGUF file; never maps or touches
tensor data. Used by DeepRiver to discover shard layout (backbone vs Engram)
from tensor names rather than from shard position.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

GGUF_MAGIC = 0x46554747  # "GGUF" little endian

# ggml type ids
TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}
# bytes per element (for size accounting); block types counted in bytes/block
BLOCK = {  # (elements_per_block, bytes_per_block)
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 40), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66),
    17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54),
    35: (256, 66), 39: (32, 17), 43: (32, 33),
}

VALUE_NAMES = {0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32",
               5: "INT32", 6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY",
               10: "UINT64", 11: "INT64", 12: "FLOAT64"}

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
          10: "Q", 11: "q", 12: "d"}


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def read(self, n: int) -> bytes:
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError("truncated GGUF metadata")
        return b

    def unpack(self, fmt: str):
        sz = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.read(sz))[0]

    def string(self) -> str:
        n = self.unpack("Q")
        return self.read(n).decode("utf-8", "replace")


def read_value(r: Reader, vtype: int, keep=True):
    if vtype in SCALAR:
        return r.unpack(SCALAR[vtype])
    if vtype == 8:
        return r.string()
    if vtype == 9:
        atype = r.unpack("I")
        count = r.unpack("Q")
        if keep:
            vals = [read_value(r, atype, keep=True) for _ in range(count)]
            return {"__array__": True, "type": VALUE_NAMES.get(atype, atype), "len": count, "values": vals}
        # skip efficiently for scalar arrays
        if atype in SCALAR:
            r.read(struct.calcsize("<" + SCALAR[atype]) * count)
            return {"__array__": True, "type": VALUE_NAMES.get(atype, atype), "len": count, "values": None}
        if atype == 8:
            for _ in range(count):
                r.string()
            return {"__array__": True, "type": "STRING", "len": count, "values": None}
        if atype == 9:
            for _ in range(count):
                read_value(r, 9, keep=False)
            return {"__array__": True, "type": "ARRAY", "len": count, "values": None}
        raise ValueError(f"unknown array element type {atype}")
    raise ValueError(f"unknown GGUF value type {vtype}")


def inspect(path: str, keep_arrays: bool = False) -> dict:
    with open(path, "rb", buffering=1 << 20) as fh:
        r = Reader(fh)
        magic = r.unpack("I")
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (magic {magic:#x})")
        version = r.unpack("I")
        n_tensors = r.unpack("Q")
        n_kv = r.unpack("Q")
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.unpack("I")
            kv[key] = read_value(r, vtype, keep=keep_arrays)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.unpack("I")
            dims = [r.unpack("Q") for _ in range(nd)]
            ttype = r.unpack("I")
            off = r.unpack("Q")
            elems = 1
            for d in dims:
                elems *= d
            epb, bpb = BLOCK.get(ttype, (1, 0))
            size = (elems // epb) * bpb if epb else 0
            tensors.append({
                "name": name, "dims": dims, "type": TYPE_NAMES.get(ttype, str(ttype)),
                "type_id": ttype, "offset": off, "nbytes": size,
            })
        data_start = fh.tell()
    return {
        "path": os.path.abspath(path),
        "file_size": os.path.getsize(path),
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "data_start": data_start,
        "kv": kv,
        "tensors": tensors,
        "tensor_bytes": sum(t["nbytes"] for t in tensors),
    }


def summarize(info: dict) -> dict:
    kv = info["kv"]
    split = {k: kv.get(k) for k in ("split.no", "split.count", "split.tensors.count") if k in kv}
    arch = kv.get("general.architecture")
    return {
        "path": info["path"],
        "file_size": info["file_size"],
        "version": info["version"],
        "arch": arch,
        "name": kv.get("general.name"),
        "n_tensors": info["n_tensors"],
        "tensor_bytes": info["tensor_bytes"],
        "split": split,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--full", action="store_true", help="include all metadata values and tensors")
    ap.add_argument("--arrays", action="store_true", help="decode metadata arrays")
    args = ap.parse_args(argv)

    results = []
    for p in args.paths:
        info = inspect(p, keep_arrays=args.arrays)
        results.append(info)
        s = summarize(info)
        if args.json:
            if args.full:
                print(json.dumps(info, indent=2))
            else:
                print(json.dumps(s, indent=2))
            continue
        print(f"== {s['path']}")
        print(f"   gguf v{s['version']}  size={s['file_size']}  arch={s['arch']}  name={s['name']}")
        print(f"   tensors={s['n_tensors']}  tensor_bytes={s['tensor_bytes']}  split={s['split']}")
        if args.full:
            for t in info["tensors"]:
                print(f"     {t['name']:<70} {t['type']:<8} {t['dims']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
