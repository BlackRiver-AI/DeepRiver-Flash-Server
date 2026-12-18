#!/usr/bin/env python3
"""CPU-only tests for the DeepRiver analysis tools.

No model, no GPU, no dependencies beyond the standard library.
Run: python3 tests/test_tools.py
"""

import os
import struct
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import gguf_inspect  # noqa: E402
import memory_budget  # noqa: E402
import preflight  # noqa: E402

failures = []


def check(condition, what):
    if not condition:
        failures.append(what)


def put_u32(out, v):
    out += struct.pack("<I", v)


def put_u64(out, v):
    out += struct.pack("<Q", v)


def put_str(out, s):
    b = s.encode()
    put_u64(out, len(b))
    out += b


def write_gguf(path, tensors, kv):
    """Minimal GGUF v3 writer: kv is a list of (key, type, value-bytes)."""
    out = bytearray()
    put_u32(out, 0x46554747)
    put_u32(out, 3)
    put_u64(out, len(tensors))
    put_u64(out, len(kv))
    for key, vtype, value in kv:
        put_str(out, key)
        put_u32(out, vtype)
        out += value
    offset = 0
    for name, dims, ttype in tensors:
        put_str(out, name)
        put_u32(out, len(dims))
        for d in dims:
            put_u64(out, d)
        put_u32(out, ttype)
        put_u64(out, offset)
        offset += 32
    out += b"\0" * ((-len(out)) % 32)
    out += b"\0" * offset
    with open(path, "wb") as f:
        f.write(out)


def u16_kv(v):
    return struct.pack("<H", v)


def u32_kv(v):
    return struct.pack("<I", v)


def str_kv(s):
    b = bytearray()
    put_str(b, s)
    return bytes(b)


def kv_spec(no, count, tensors):
    return [
        ("split.no", 2, u16_kv(no)),
        ("split.count", 2, u16_kv(count)),
        ("split.tensors.count", 4, u32_kv(tensors)),
    ]


def test_inspector():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.gguf")
        tensors = [
            ("per_layer_token_embd.weight", [256, 768022850], 20),
            ("output.weight", [5120, 129280], 13),
        ]
        write_gguf(path, tensors, kv_spec(0, 1, 2) + [
            ("general.architecture", 8, str_kv("deepseek41")),
        ])
        info = gguf_inspect.inspect(path)
        check(info["n_tensors"] == 2, "inspector tensor count")
        check(info["kv"]["general.architecture"] == "deepseek41", "inspector arch")
        check(info["kv"]["split.count"] == 1, "inspector split")
        check(len(info["tensors"]) == 2, "inspector tensor list")
        check(info["tensor_bytes"] > 0, "inspector tensor bytes")
        # IQ4_NL 256 values = 144 bytes per row
        engram = [t for t in info["tensors"] if t["name"].startswith("per_layer")][0]
        check(engram["nbytes"] == 768022850 * 144, "IQ4_NL row size")


def test_kv_accounting():
    check(memory_budget.compress_ratio(0) == 0, "layer 0 ratio")
    check(memory_budget.compress_ratio(2) == 2, "layer 2 ratio")
    check(memory_budget.compress_ratio(20) == 1, "layer 20 ratio")
    check(memory_budget.kv_bytes_per_token() == 1162, "KV bytes/token")


def test_profiles():
    check(set(memory_budget.PROFILES) == {"safe", "balanced", "performance", "maximum", "workspace"},
          "profile names")
    check(memory_budget.PROFILES["safe"][1] == 32.0, "safe cap 32 GiB")
    check(memory_budget.PROFILES["balanced"][1] == 64.0, "balanced cap 64 GiB")
    check(memory_budget.PROFILES["performance"][1] == 85.0, "performance cap 85 GiB")
    check(memory_budget.PROFILES["maximum"][1] is None, "maximum is uncapped")
    check(memory_budget.PROFILES["workspace"][1] is None, "workspace is uncapped")


def test_env_parser():
    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
        f.write('# comment\nHOST=127.0.0.1\nPATH_WITH_SPACE="/a b/c"\nexport PORT=9000\n')
        name = f.name
    env = preflight.parse_env(name)
    os.unlink(name)
    check(env["HOST"] == "127.0.0.1", "env scalar")
    check(env["PATH_WITH_SPACE"] == "/a b/c", "env quoted")
    check(env["PORT"] == "9000", "env export")


def test_model_accounting():
    with tempfile.TemporaryDirectory() as tmp:
        # two shards: shard 1 has dense + experts, shard 2 is the Engram table
        first = os.path.join(tmp, "x-00001-of-00002.gguf")
        second = os.path.join(tmp, "x-00002-of-00002.gguf")
        backbone = [
            ("blk.0.ffn_gate_exps.weight", [5120, 2304, 384], 16),
            ("blk.0.ffn_up_exps.weight", [5120, 2304, 384], 16),
            ("blk.0.ffn_down_exps.weight", [2304, 5120, 384], 16),
            ("token_embd.weight", [5120, 129280], 13),
            ("output.weight", [5120, 129280], 13),
        ]
        write_gguf(first, backbone, kv_spec(0, 2, 6))
        write_gguf(second, [("per_layer_token_embd.weight", [256, 768022850], 20)],
                   kv_spec(1, 2, 6))
        acct = memory_budget.model_accounting(tmp)
        check(acct["engram_bytes"] == 768022850 * 144, "engram accounting")
        check(acct["token_embd_bytes"] > 0, "token embedding accounting")
        check(acct["routed_bytes"] > acct["token_embd_bytes"], "routed accounting")
        check(acct["resident_dense_bytes"] > 0, "resident accounting")
        check(acct["resident_dense_bytes"] + acct["routed_bytes"]
              + acct["token_embd_bytes"] == acct["backbone_bytes"],
              "accounting adds up")


def test_v05_budget_constants():
    check(abs(memory_budget.ENGRAM_ROW_CACHE_GIB - 0.25) < 1e-9,
          "Engram row cache 256 MiB reserved")
    check(memory_budget.WIDE_PREFILL_SCRATCH_GIB == 9.5,
          "16K wide prefill scratch reserved")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "adapter.gguf")
        tensors = [
            ("blk.0.attn_output_b.weight.lora_a", [8192, 1], 0),
            ("blk.0.attn_output_b.weight.lora_b", [1, 5120], 0),
            ("blk.0.ffn_down_exps.weight.lora_a", [2304, 1, 384], 0),
        ]
        write_gguf(path, tensors, [("adapter.type", 8, str_kv("lora"))])
        got = memory_budget.adapter_factor_bytes([path])
        full = sum(t["nbytes"] for t in gguf_inspect.inspect(path)["tensors"])
        want = full // 2 + int(memory_budget.LORA_SCRATCH_GIB * memory_budget.GIB)
        check(got == want, "LoRA adapter F16 factor reservation")


def test_dspark_converter():
    """Converter fuses 128 per-expert tensors into the engine's 3-D layout and
    maps top-level shared tensors without prefixing blk.N."""
    import importlib.util
    import json as _json
    spec = importlib.util.spec_from_file_location(
        "dspark_conv", os.path.join(ROOT, "tools", "convert", "dspark_bin_to_gguf.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check(mod.target_name("mtp.0.main_proj.weight") == "fc.weight",
          "converter top-level main_proj -> fc")
    check(mod.target_name("mtp.2.norm.weight") == "output_norm.weight",
          "converter top-level norm -> output_norm")
    check(mod.target_name("mtp.2.markov_head.embed.weight") == "markov_w1.weight",
          "converter markov embed -> markov_w1")
    check(mod.target_name("mtp.0.ffn.gate.weight") == "blk.0.ffn_gate_inp.weight",
          "converter stage gate -> blk gate_inp")
    with tempfile.TemporaryDirectory() as tmp:
        tensors = []
        blob = bytearray()
        def add(name, dtype, data, shape):
            off = len(blob)
            blob.extend(data)
            tensors.append([name, dtype, off, len(data), shape])
        # 128 experts x 3 projections, each 74 bytes (IQ2_XS row of 256 values)
        for e in range(128):
            for k, shape in (("w1", [1, 256]), ("w2", [1, 256]), ("w3", [1, 256])):
                add(f"mtp.0.ffn.experts.{e}.{k}.weight", "IQ2_XS",
                    bytes([e & 0xff]) * 74, shape)
        add("mtp.0.attn.attn_sink", "F32", bytes(16), [4])
        add("mtp.0.main_proj.weight", "Q8_0", bytes(34), [1, 32])
        add("mtp.0.main_norm.weight", "BF16", bytes(16), [8])
        add("mtp.2.norm.weight", "BF16", bytes(16), [8])
        add("mtp.2.markov_head.embed.weight", "BF16", bytes(16), [8])
        add("mtp.2.markov_head.head.weight", "BF16", bytes(16), [8])
        add("mtp.2.confidence_head.proj.weight", "BF16", bytes(32), [1, 16])
        binp = os.path.join(tmp, "dspark.bin")
        jsonp = os.path.join(tmp, "dspark.json")
        outp = os.path.join(tmp, "out.gguf")
        open(binp, "wb").write(bytes(blob))
        _json.dump({"experts": "IQ2_XS", "dense": "Q8_0", "tensors": tensors},
                   open(jsonp, "w"))
        rc = mod.main(["--bin", binp, "--json", jsonp, "--out", outp])
        check(rc == 0, "converter exit status")
        info = gguf_inspect.inspect(outp)
        names = [t["name"] for t in info["tensors"]]
        check(len(names) == len(set(names)), "converter tensor names unique")
        check(len(names) == 10, "converter fused 3 expert tensors + 7 dense")
        gate = [t for t in info["tensors"] if t["name"] == "blk.0.ffn_gate_exps.weight"]
        check(len(gate) == 1 and gate[0]["dims"] == [256, 1, 128],
              "converter fuses experts with [cols, rows, 128] dims")
        check("fc.weight" in names and "markov_w1.weight" in names
              and "output_norm.weight" in names,
              "converter maps top-level tensors")
        check(info["file_size"] < 4096 + 128 * 3 * 74 + 4096,
              "converter writes only header + payload (no offset blowup)")


def main():
    test_inspector()
    test_dspark_converter()
    test_kv_accounting()
    test_profiles()
    test_env_parser()
    test_model_accounting()
    test_v05_budget_constants()
    if failures:
        for f in failures:
            print(f"FAIL  {f}")
        print(f"{len(failures)} failure(s)")
        return 1
    print("tools tests: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
