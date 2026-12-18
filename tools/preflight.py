#!/usr/bin/env python3
"""DeepRiver preflight: every read-only gate start.sh needs, in one place.

Checks, in order:

 1. the pinned model files exist and have the pinned sizes (and optionally
    hashes) -- no weights are read unless --hash-mode full is explicit;
 2. the GGUF shard layout and the 1214 compatibility report;
 3. host memory and the expert-cache budget for the selected profile;
 4. the listen address and port;
 5. other substantial GPU workloads (ComfyUI, Ollama, llama-server, GTT use);
 6. the server binary and its dynamic libraries.

It never loads a model, never touches the GPU and never starts anything.
Exit codes: 0 ok, 3 model, 4 memory, 5 port, 6 coexistence, 7 install.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys

GIB = 1024 ** 3
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

EXIT_MODEL = 3
EXIT_MEMORY = 4
EXIT_PORT = 5
EXIT_COEXIST = 6
EXIT_INSTALL = 7

GPU_PROCESS_PATTERNS = (
    ("comfyui", ("ComfyUI", "comfyui", "comfy-api-proxy")),
    ("ollama", ("ollama",)),
    ("llama-server", ("llama-server", "llama.cpp/build/bin/llama")),
    ("gufo", ("gufo serve",)),
    ("halogen", ("halogen-flash-server",)),
)


def parse_env(path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path or not os.path.exists(path):
        return values
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, sep, value = line.partition("=")
            if not sep:
                continue
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key] = value
    return values


def file_sha256(path: str, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def check_files(manifest: dict, root: str, hash_mode: str) -> tuple[list, list]:
    problems, notes = [], []
    for entry in manifest["files"]:
        path = os.path.join(root, entry["path"])
        if not os.path.isfile(path):
            problems.append(f"missing {entry['path']}")
            continue
        size = os.path.getsize(path)
        if size != entry["size"]:
            problems.append(
                f"{entry['path']}: size {size} != pinned {entry['size']}")
            continue
        if hash_mode == "full" and entry.get("sha256"):
            notes.append(f"hashing {entry['path']} (explicit --hash-mode full)")
            digest = file_sha256(path)
            if digest != entry["sha256"]:
                problems.append(f"{entry['path']}: sha256 {digest} != pinned {entry['sha256']}")
            else:
                notes.append(f"{entry['path']}: sha256 matches the pinned revision")
        elif hash_mode == "sample" and entry.get("sha256"):
            with open(path, "rb") as f:
                head = hashlib.sha256(f.read(8 << 20)).hexdigest()[:16]
                f.seek(max(0, size - (8 << 20)))
                tail = hashlib.sha256(f.read(8 << 20)).hexdigest()[:16]
            notes.append(f"{entry['path']}: head/tail {head}/{tail}")
    return problems, notes


def run_json(script: str, args: list[str]) -> tuple[int, dict | None, str]:
    proc = subprocess.run([sys.executable, os.path.join(HERE, script), *args, "--json"],
                          capture_output=True, text=True)
    if not proc.stdout.strip():
        return proc.returncode, None, proc.stderr.strip()
    try:
        return proc.returncode, json.loads(proc.stdout), proc.stderr.strip()
    except json.JSONDecodeError:
        return proc.returncode, None, proc.stdout[:2000]


def check_port(host: str, port: int) -> tuple[bool, str]:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as exc:
            return False, str(exc)
    return True, "free"


def gtt_total_used() -> tuple[int | None, int | None]:
    import glob
    for used_path in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        device = os.path.dirname(used_path)
        try:
            used = int(open(used_path, encoding="ascii").read().strip())
            total = int(open(os.path.join(device, "mem_info_gtt_total"),
                             encoding="ascii").read().strip())
            return total, used
        except OSError:
            continue
    return None, None


def gtt_used() -> int | None:
    return gtt_total_used()[1]


def gpu_workloads() -> list[dict]:
    found = []
    ps = subprocess.run(["ps", "-eo", "pid=,comm=,args="], capture_output=True, text=True)
    for line in ps.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        pid, _, rest = line.partition(" ")
        comm, _, args = rest.partition(" ")
        for label, patterns in GPU_PROCESS_PATTERNS:
            if label == "gufo" and "deepriver" in args.lower():
                label = "deepriver"
            if any(p in args for p in patterns):
                found.append({"kind": label, "pid": int(pid), "cmd": args[:200]})
                break
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(PROJECT, "config", "deepriver.env"))
    ap.add_argument("--model-root", default=None)
    ap.add_argument("--dspark", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--lora", action="append", default=[],
                    help="registered text LoRA adapter path; repeatable")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--sessions", type=int, default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--prefill-batch", type=int, default=None)
    ap.add_argument("--expert-cache-bytes", type=int, default=None)
    ap.add_argument("--allow-coexist", action="store_true")
    ap.add_argument("--hash-mode", choices=("none", "sample", "full"), default="none")
    ap.add_argument("--skip-compat", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    env = parse_env(args.config)
    base = env.get("DEEPRIVER_BASE_CONFIG", "")
    if base:
        if not os.path.isabs(base):
            base = os.path.join(PROJECT, base)
        # The role file wins over the base; os.environ still wins over both.
        merged = parse_env(base)
        merged.update(env)
        env = merged

    def setting(name: str, fallback=None):
        value = os.environ.get(name)
        return value if value not in (None, "") else env.get(name, fallback)

    model_root = args.model_root or setting("MODEL_ROOT")
    dspark_enabled = setting("DSPARK_ENABLED", "0") == "1"
    vision_enabled = setting("VISION_ENABLED", "0") == "1"
    dspark = args.dspark if args.dspark is not None else (
        setting("DSPARK_MODEL", "") if dspark_enabled else "")
    mmproj = args.mmproj if args.mmproj is not None else (
        setting("MMPROJ_MODEL", "") if vision_enabled else "")
    loras = [p for p in (args.lora or []) if p]
    if not loras:
        raw_lora = setting("DS41_LORA", "")
        if raw_lora and raw_lora.lower() not in ("off", "none", "0"):
            loras = [raw_lora]
    host = args.host or setting("HOST", "127.0.0.1")
    port = args.port or int(setting("PORT", "8091"))
    context = args.context or int(setting("CONTEXT", "1048576"))
    sessions = args.sessions or int(setting("SESSIONS", "1"))
    profile = args.profile or setting("MEMORY_PROFILE", "safe")
    prefill_batch = args.prefill_batch or int(setting("PREFILL_BATCH", "2048"))
    explicit_cache = args.expert_cache_bytes
    if explicit_cache is None:
        raw = setting("EXPERT_CACHE_BYTES", "")
        explicit_cache = int(raw) if raw and raw.isdigit() else None
    raw_ram = setting("CACHE_RAM_BYTES", "")
    cache_ram_bytes = int(raw_ram) if raw_ram.isdigit() else 0
    dspark = dspark if dspark and dspark.lower() not in ("off", "none", "0") else ""
    mmproj = mmproj if mmproj and mmproj.lower() not in ("off", "none", "0") else ""
    binary = setting("SERVER_BINARY", os.path.join(PROJECT, "bin", "gufo"))

    report: dict = {"ok": False, "config": {
        "model_root": model_root, "host": host, "port": port,
        "context": context, "sessions": sessions, "profile": profile,
        "dspark": dspark, "mmproj": mmproj, "lora": loras, "binary": binary,
        "cache_ram_bytes": cache_ram_bytes,
        "cache_disk": setting("CACHE_DISK", ""),
    }, "problems": [], "warnings": [], "notes": []}

    if not model_root or not os.path.isdir(model_root):
        report["problems"].append(f"model root not found: {model_root}")
        return finish(report, args, EXIT_MODEL)
    for path in loras:
        if not os.path.isfile(path) or not os.access(path, os.R_OK):
            report["problems"].append(f"LoRA adapter not found or unreadable: {path}")
            return finish(report, args, EXIT_MODEL)

    native = os.environ.get("DS41_NATIVE_BACKBONE") == "1"
    turbo_manifest = os.path.join(model_root, "turbo-manifest.json")
    turbo = (not native) and os.path.isfile(turbo_manifest)
    if native or turbo:
        # The native and Turbo backbones have their own manifests; the mixed
        # checkpoint's documents and Engram shard do not apply to them.
        manifest_file = (os.path.join(model_root, "native-manifest.json")
                         if native else turbo_manifest)
        if not os.path.isfile(manifest_file):
            report["problems"].append(f"missing manifest: {manifest_file}")
            return finish(report, args, EXIT_MODEL)
        with open(manifest_file, encoding="utf-8") as f:
            nm = json.load(f)
        if native:
            for shard in nm.get("shards", []):
                path = os.path.join(model_root, shard["name"])
                if not os.path.isfile(path) or os.path.getsize(path) != shard["bytes"]:
                    report["problems"].append(f"{shard['name']} is missing or has the wrong size")
            engram = os.environ.get("DS41_ENGRAM_PATH") or setting("ENGRAM_MXFP8_PATH", "")
            if engram and os.path.getsize(engram) != nm.get("engram", {}).get("bytes"):
                report["problems"].append("MXFP8 Engram size does not match the native manifest")
        else:
            # Turbo split: verify every shard named by the split exists.
            firsts = [f for f in sorted(os.listdir(model_root))
                      if f.endswith(".gguf") and "-00001-of-" in f]
            if len(firsts) != 1:
                report["problems"].append("Turbo candidate must have one *-00001-of-*.gguf")
            else:
                first = firsts[0]
                prefix, tail = first.rsplit("-00001-of-", 1)
                count = int(tail.split(".")[0])
                for i in range(1, count + 1):
                    shard = f"{prefix}-{i:05d}-of-{count:05d}.gguf"
                    if not os.path.isfile(os.path.join(model_root, shard)):
                        report["problems"].append(f"Turbo shard missing: {shard}")
            engram = os.environ.get("DS41_ENGRAM_PATH") or setting("ENGRAM_MXFP8_PATH", "")
            if engram and not os.path.isfile(engram):
                report["problems"].append("MXFP8 Engram table missing")
        if report["problems"]:
            return finish(report, args, EXIT_MODEL)
    else:
        manifest_path = os.path.join(PROJECT, "config", "model-manifest.json")
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        # 1. Files.
        manifest_root = setting("MODEL_HOME", "") or os.path.dirname(model_root)
        file_problems, file_notes = check_files(manifest, manifest_root, args.hash_mode)
        report["problems"].extend(file_problems)
        report["notes"].extend(file_notes)
        if file_problems:
            return finish(report, args, EXIT_MODEL)

    # 2. Layout + architecture compatibility. The native backbone has its own
    # manifest and tensor inventory (tools/native_manifest.py); the mixed
    # checkpoint's checker does not apply.
    if not args.skip_compat and not native and not turbo:
        compat_args = ["--model-root", model_root]
        if dspark:
            compat_args += ["--dspark", dspark]
        if mmproj:
            compat_args += ["--mmproj", mmproj]
        code, compat, err = run_json("model_compat_check.py", compat_args)
        report["compat"] = compat
        if compat is None:
            report["problems"].append(f"compatibility check failed to run: {err}")
            return finish(report, args, EXIT_MODEL)
        if code != 0:
            report["problems"].extend(compat.get("failures", ["compatibility check failed"]))
            return finish(report, args, EXIT_MODEL)

    # 3. Memory.
    budget_args = ["--model-root", model_root, "--context", str(context),
                   "--sessions", str(sessions), "--profile", profile,
                   "--prefill-batch", str(prefill_batch)]
    if dspark:
        budget_args += ["--dspark", dspark]
    if mmproj:
        budget_args += ["--mmproj", mmproj]
    for path in loras:
        budget_args += ["--lora", path]
    if explicit_cache:
        budget_args += ["--expert-cache-bytes", str(explicit_cache)]
    budget_args += ["--cache-ram-bytes", str(cache_ram_bytes)]
    if not cache_ram_bytes:
        report["warnings"].append(
            "CACHE_RAM_BYTES is empty or not a byte count: the engine will "
            "auto-size the RAM prompt cache (up to half of free RAM) and the "
            "expert-cache estimate assumes none")
    code, budget, err = run_json("memory_budget.py", budget_args)
    report["budget"] = budget
    if budget is None:
        report["problems"].append(f"memory budget failed to run: {err}")
        return finish(report, args, EXIT_MEMORY)
    if code != 0:
        report["problems"].extend(budget.get("warnings", ["not enough memory"]))
        return finish(report, args, EXIT_MEMORY)
    report["warnings"].extend(budget.get("warnings", []))

    # 4. Port.
    free, detail = check_port(host, port)
    report["port"] = {"host": host, "port": port, "free": free, "detail": detail}
    if not free:
        report["problems"].append(f"{host}:{port} is already in use ({detail})")
        return finish(report, args, EXIT_PORT)

    # 5. Other GPU workloads.
    workloads = gpu_workloads()
    gtt = gtt_used()
    report["workloads"] = workloads
    report["gtt_used_gib"] = None if gtt is None else gtt / GIB
    foreign = [w for w in workloads if w["kind"] not in ("deepriver",)]
    comfy = [w for w in foreign if w["kind"] == "comfyui"]
    details = []
    if gtt is not None:
        total_gtt, _ = gtt_total_used()
        if total_gtt:
            details.append(f"GPU memory in use: {gtt / GIB:.1f} of "
                           f"{total_gtt / GIB:.1f} GiB")
    share = (report.get("budget") or {}).get("expert_cache", {}).get("gib")
    if share is not None:
        details.append(f"Sharing right now would leave {share:.1f} GiB of "
                       "expert cache")
    detail = (" " + ". ".join(details) + ".") if details else ""
    if comfy and not args.allow_coexist:
        report["problems"].append(
            "ComfyUI is running (" +
            ", ".join(f"pid {w['pid']}" for w in comfy) + ")." + detail +
            " Stop it yourself, or rerun with --allow-coexist to share the "
            "machine deliberately.")
        return finish(report, args, EXIT_COEXIST)
    if gtt and gtt > int(setting("COEXIST_GTT_LIMIT_GIB", "4")) * GIB and not args.allow_coexist:
        report["problems"].append(
            "Other GPU work is active." + detail +
            " Stop it, or rerun with --allow-coexist.")
        return finish(report, args, EXIT_COEXIST)
    if foreign:
        report["warnings"].append(
            "other model/GPU processes: " +
            ", ".join(f"{w['kind']} pid {w['pid']}" for w in foreign))

    # 6. Installation.
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        report["problems"].append(f"server binary not found or not executable: {binary} "
                                  "(run scripts/build.sh)")
        return finish(report, args, EXIT_INSTALL)
    ldd = subprocess.run(["ldd", binary], capture_output=True, text=True)
    if ldd.returncode == 0 and "not found" in ldd.stdout:
        missing = [line.strip() for line in ldd.stdout.splitlines() if "not found" in line]
        report["problems"].append("missing shared libraries: " + "; ".join(missing))
        return finish(report, args, EXIT_INSTALL)
    report["binary"] = {"path": binary, "size": os.path.getsize(binary)}
    if shutil.which("rocminfo") is None:
        report["warnings"].append("rocminfo not on PATH; GPU check skipped")
    else:
        info = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=30)
        report["gpu"] = "gfx1151" if "gfx1151" in info.stdout else "no gfx1151"

    report["ok"] = True
    return finish(report, args, 0)


def finish(report: dict, args, code: int) -> int:
    if args.json:
        print(json.dumps(report, indent=2))
        return code
    cfg = report["config"]
    print(f"model root : {cfg['model_root']}")
    print(f"listen     : {cfg['host']}:{cfg['port']}")
    print(f"profile    : {cfg['profile']}  context {cfg['context']}  sessions {cfg['sessions']}")
    print(f"drafter    : {cfg['dspark'] or 'off'}")
    print(f"vision     : {cfg['mmproj'] or 'off'}")
    if cfg.get("lora"):
        print(f"lora       : {', '.join(cfg['lora'])}")
    if report.get("budget"):
        cache = report["budget"]["expert_cache"]
        print(f"expert cache: {cache['gib']:.2f} GiB "
              f"({cache['share_of_experts_pct']:.1f}% of routed experts)")
    if report.get("gtt_used_gib") is not None:
        print(f"GPU memory in use by others: {report['gtt_used_gib']:.1f} GiB")
    for note in report.get("notes", []):
        print(f"  note  {note}")
    for warning in report.get("warnings", []):
        print(f"  warn  {warning}")
    for problem in report.get("problems", []):
        print(f"  BLOCK {problem}")
    print("preflight: OK" if code == 0 else "preflight: BLOCKED")
    return code


if __name__ == "__main__":
    sys.exit(main())
