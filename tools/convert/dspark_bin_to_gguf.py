#!/usr/bin/env python3
"""Convert libosmos' dspark.bin + dspark.json drafter to the GGUF layout
DeepRiver's DSpark loader expects.

The source is a flat binary plus a JSON tensor table (name, GGUF type, offset,
bytes, [rows, cols]). Names use the official mtp.* spelling; DeepRiver binds
blk.N.*, fc, enc.output_norm, markov_w1/w2 and conf_proj. BF16 norms and the
router are widened to F32 exactly (BF16 is a truncated F32), matching the
existing drafter's tensor types; everything else is copied byte for byte.
"""

from __future__ import annotations

import argparse
import json
import os
import struct

GGUF_MAGIC = 0x46554747
ALIGN = 32
TYPE_IDS = {"F32": 0, "F16": 1, "Q8_0": 8, "IQ2_XS": 17, "BF16": 30}


def put_u32(out, v):
    out += struct.pack("<I", v)


def put_u64(out, v):
    out += struct.pack("<Q", v)


def put_str(out, s):
    b = s.encode()
    put_u64(out, len(b))
    out += b


def put_kv_str(out, key, value):
    put_str(out, key)
    put_u32(out, 8)
    put_str(out, value)


def put_kv_u32(out, key, value):
    put_str(out, key)
    put_u32(out, 4)
    put_u32(out, value)


def put_kv_f32(out, key, value):
    put_str(out, key)
    put_u32(out, 6)
    out += struct.pack("<f", value)


def put_kv_bool(out, key, value):
    put_str(out, key)
    put_u32(out, 7)
    out += bytes([1 if value else 0])


def put_kv_i32_array(out, key, values):
    put_str(out, key)
    put_u32(out, 9)
    put_u32(out, 5)
    put_u64(out, len(values))
    out += struct.pack("<%di" % len(values), *values)


def put_kv_f32_array(out, key, values):
    put_str(out, key)
    put_u32(out, 9)
    put_u32(out, 6)
    put_u64(out, len(values))
    out += struct.pack("<%df" % len(values), *values)


def target_name(name: str) -> str:
    if not name.startswith("mtp."):
        raise ValueError(name)
    _, layer, rest = name.split(".", 2)
    p = f"blk.{layer}."
    mapping = {
        "attn.attn_sink": "attn_sinks.weight",
        "attn.kv_norm.weight": "attn_kv_a_norm.weight",
        "attn.q_norm.weight": "attn_q_a_norm.weight",
        "attn.wkv.weight": "attn_kv.weight",
        "attn.wo_a.weight": "attn_output_a.weight",
        "attn.wo_b.weight": "attn_output_b.weight",
        "attn.wq_a.weight": "attn_q_a.weight",
        "attn.wq_b.weight": "attn_q_b.weight",
        "attn_norm.weight": "attn_norm.weight",
        "ffn.gate.bias": "exp_probs_b.bias",
        "ffn.gate.bias_vl": "exp_probs_b_vl.bias",
        "ffn.gate.weight": "ffn_gate_inp.weight",
        "ffn.shared_experts.w1.weight": "ffn_gate_shexp.weight",
        "ffn.shared_experts.w2.weight": "ffn_down_shexp.weight",
        "ffn.shared_experts.w3.weight": "ffn_up_shexp.weight",
        "ffn_norm.weight": "ffn_norm.weight",
        "hc_attn_base": "hc_attn_base.weight",
        "hc_attn_fn": "hc_attn_fn.weight",
        "hc_attn_scale": "hc_attn_scale.weight",
        "hc_ffn_base": "hc_ffn_base.weight",
        "hc_ffn_fn": "hc_ffn_fn.weight",
        "hc_ffn_scale": "hc_ffn_scale.weight",
        "main_norm.weight": "enc.output_norm.weight",
        "main_proj.weight": "fc.weight",
        "norm.weight": "output_norm.weight",
        "markov_head.embed.weight": "markov_w1.weight",
        "markov_head.head.weight": "markov_w2.weight",
        "confidence_head.proj.weight": "conf_proj.weight",
    }
    if rest in mapping:
        return p + mapping[rest]
    if rest.startswith("ffn.experts."):
        # ffn.experts.E.w1.weight -> ffn_gate_exps.weight
        _, _, e, w, _ = rest.split(".")
        kind = {"w1": "ffn_gate_exps", "w2": "ffn_down_exps", "w3": "ffn_up_exps"}[w]
        return p + kind + ".weight"
    raise ValueError(name)


def widen_bf16_to_f32(data: bytes) -> bytes:
    n = len(data) // 2
    vals = struct.unpack("<%dH" % n, data)
    return struct.pack("<%dI" % n, *(v << 16 for v in vals))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    meta = json.load(open(args.json, encoding="utf-8"))
    tensors = meta["tensors"]
    src_size = os.path.getsize(args.bin)

    entries = []  # (gguf_name, type_id, dims, payload)
    with open(args.bin, "rb") as f:
        for name, dtype, offset, nbytes, shape in tensors:
            f.seek(offset)
            data = f.read(nbytes)
            if len(data) != nbytes:
                raise SystemExit(f"{name}: short read")
            gguf = target_name(name)
            gtype = TYPE_IDS[dtype]
            if dtype == "BF16" and (
                name.endswith(("_norm.weight",)) or name.endswith("attn_norm.weight")
                or name.endswith("ffn_norm.weight") or name.endswith("gate.weight")
                or name.endswith("confidence_head.proj.weight")
            ):
                data = widen_bf16_to_f32(data)
                gtype = 0
            dims = list(reversed(shape))
            entries.append((gguf, gtype, dims, data))

    kvs = []

    def kv_str(k, v):
        b = bytearray(); put_str(b, k); put_u32(b, 8); put_str(b, v); kvs.append(b)

    def kv_u32(k, v):
        b = bytearray(); put_str(b, k); put_u32(b, 4); put_u32(b, v); kvs.append(b)

    def kv_f32(k, v):
        b = bytearray(); put_str(b, k); put_u32(b, 6); b += struct.pack("<f", v); kvs.append(b)

    def kv_bool(k, v):
        b = bytearray(); put_str(b, k); put_u32(b, 7); b += bytes([1 if v else 0]); kvs.append(b)

    def kv_i32_array(k, values):
        b = bytearray(); put_str(b, k); put_u32(b, 9); put_u32(b, 5); put_u64(b, len(values))
        b += struct.pack("<%di" % len(values), *values); kvs.append(b)

    def kv_f32_array(k, values):
        b = bytearray(); put_str(b, k); put_u32(b, 9); put_u32(b, 6); put_u64(b, len(values))
        b += struct.pack("<%df" % len(values), *values); kvs.append(b)

    kv_str("general.architecture", "dflash")
    kv_str("general.name", "DeepSeek-V4.1-Flash-1214-osmos-evo-dspark-iq2xs")
    kv_str("general.license", "mit")
    kv_u32("dflash.block_count", 3)
    kv_u32("dflash.context_length", 1048576)
    kv_u32("dflash.embedding_length", 5120)
    kv_u32("dflash.feed_forward_length", 2304)
    kv_u32("dflash.attention.head_count", 64)
    kv_u32("dflash.attention.head_count_kv", 1)
    kv_u32("dflash.attention.key_length", 512)
    kv_u32("dflash.attention.value_length", 512)
    kv_u32("dflash.rope.dimension_count", 64)
    kv_f32("dflash.rope.freq_base", 10000.0)
    kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-20)
    kv_u32("dflash.attention.q_lora_rank", 1280)
    kv_u32("dflash.attention.sliding_window", 128)
    kv_u32("dflash.attention.output_group_count", 8)
    kv_u32("dflash.attention.output_lora_rank", 1024)
    kv_u32("dflash.expert_count", 128)
    kv_u32("dflash.expert_used_count", 3)
    kv_u32("dflash.expert_feed_forward_length", 2304)
    kv_u32("dflash.expert_shared_count", 1)
    kv_f32("dflash.expert_weights_scale", 1.5)
    kv_bool("dflash.expert_weights_norm", True)
    kv_u32("dflash.expert_gating_func", 4)
    kv_u32("dflash.hyper_connection.count", 4)
    kv_u32("dflash.hyper_connection.sinkhorn_iterations", 20)
    kv_f32("dflash.hyper_connection.epsilon", 1e-6)
    kv_bool("dflash.hyper_connection.single_pass", True)
    kv_u32("dflash.block_size", 5)
    kv_i32_array("dflash.target_layers", [37, 38, 39])
    kv_u32("dflash.mask_token_id", 128799)
    kv_f32_array("dflash.swiglu_clamp_exp", [10.0, 10.0, 10.0])
    kv_f32_array("dflash.swiglu_clamp_shexp", [10.0, 10.0, 10.0])

    header = bytearray()
    put_u32(header, GGUF_MAGIC)
    put_u32(header, 3)
    put_u64(header, len(entries))
    put_u64(header, len(kvs))
    for b in kvs:
        header += b

    offsets = []
    off = 0
    for _, _, _, data in entries:
        off = (off + ALIGN - 1) // ALIGN * ALIGN
        offsets.append(off)
        off += len(data)
    for (name, gtype, dims, _), toff in zip(entries, offsets):
        put_str(header, name)
        put_u32(header, len(dims))
        for d in dims:
            put_u64(header, d)
        put_u32(header, gtype)
        put_u64(header, toff)
    pad = (-len(header)) % ALIGN
    header += b"\0" * pad

    with open(args.out, "wb") as f:
        f.write(header)
        written = len(header)
        for (name, gtype, dims, data), toff in zip(entries, offsets):
            target = written + toff
            if target > written:
                f.write(b"\0" * (target - written))
                written = target
            f.write(data)
            written += len(data)

    print(f"{args.out}: {len(entries)} tensors, {os.path.getsize(args.out)/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    main()
