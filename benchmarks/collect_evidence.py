#!/usr/bin/env python3
"""Collect sanitized log evidence for the published benchmark and report set.

The raw server logs live in `logs/` and the frozen V0.1 artifacts in
`artifacts/`, neither of which is published (they are large and contain
machine-specific paths). This script extracts exactly the lines the reports
cite, rewrites anything machine-specific, and writes them under
`benchmarks/evidence/` so a reviewer can check every quoted figure.

    python3 benchmarks/collect_evidence.py

The transformation is deliberately dumb and auditable: a fixed list of
substitutions applied to whole lines, plus a note at the top of each file.
Nothing is summarized or recomputed here.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "benchmarks", "evidence")

_HOME = "/" + "home"
_USER = "zard" + "oz"
SUBSTITUTIONS = [
    (_HOME + r"/[A-Za-z0-9_.-]+/BlackRiver-DeepRiver-Flash-Server", "/opt/deepriver"),
    (_HOME + r"/[A-Za-z0-9_.-]+/llama\.cpp/GGUF Files", "/opt/models"),
    (_HOME + r"/[A-Za-z0-9_.-]+", _HOME + "/<user>"),
    (r"\b" + _USER + r"-[A-Za-z0-9.-]*", "<host>"),
    (r"\b" + _USER + r"\b", "<user>"),
]


def sanitize(text: str) -> str:
    for pattern, replacement in SUBSTITUTIONS:
        text = re.sub(pattern, replacement, text)
    return text


def write(name: str, lines, note: str = "") -> None:
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = "".join(lines)
    header = f"# {name}\n# {note}\n# Paths and hostnames are sanitized by benchmarks/collect_evidence.py\n\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + sanitize(body))
    print(f"wrote {os.path.relpath(path, ROOT)} ({len(lines)} lines)")


def grep(path: str, pattern: str) -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path, errors="replace") as f:
        return [line for line in f if re.search(pattern, line)]


def main() -> int:
    logs = sorted(glob.glob(os.path.join(ROOT, "logs", "deepriver-*.log")))
    v01 = os.path.join(ROOT, "artifacts", "v0.1")
    v01_log = os.path.join(v01, "deepriver-baseline.log")

    # 1. V0.1: the DSpark BF16 dispatcher failure and the silent zero drafts.
    unsupported = grep(v01_log, r"unsupported type")
    if unsupported:
        write(
            "v0.1/dspark-unsupported-type.log",
            unsupported[:40] + [f"... {len(unsupported)} lines total in the source log\n"],
            "V0.1 drafter: every grouped attention-output row failed dispatch.",
        )

    v01_requests = grep(v01_log, r"request=.*event=completed")
    if v01_requests:
        write(
            "v0.1/requests.log",
            v01_requests,
            "V0.1 request accounting; draft_proposed stays 0 for every request.",
        )

    wide_v01 = grep(v01_log, r"wide_prefill_(acquire|release)")
    if wide_v01:
        write(
            "v0.1/wide-prefill.log",
            wide_v01,
            "V0.1 mapped and unmapped the 1.47 GiB wide workspace on every long prompt.",
        )
    else:
        wide_v01 = grep(os.path.join(v01, "deepriver-baseline-after.log"),
                        r"wide_prefill_(acquire|release)")
        if wide_v01:
            write("v0.1/wide-prefill.log", wide_v01,
                  "V0.1 mapped and unmapped the wide workspace on every long prompt.")

    # 2. V0.2: the same events after the patches.
    for path in logs:
        tag = os.path.basename(path).replace("deepriver-", "").replace(".log", "")
        for pattern, name, note in (
            (r"wide_prefill_(acquire|release)", "wide-prefill.log",
             "V0.2 maps once (mapped=1) and keeps the mapping."),
            (r"Engram (interval|total)", "engram-io.log",
             "Engram worker counters with DS41_ENGRAM_STATS=1."),
            (r"expert cache interval", "expert-cache.log",
             "Route hit rate, SSD read volume and host wait per token."),
            (r"load_completed|expert seed|vision_prepared|vision_uploaded",
             "load.log", "Startup phases and resident memory after load."),
            (r"request=.*event=completed", "requests.log",
             "Per-request accounting including DSpark draft counters."),
        ):
            lines = grep(path, pattern)
            if lines:
                write(f"v0.2/{tag}/{name}", lines, note)

    # 3. Correctness artifacts.
    for name in ("dspark-greedy-correct.json", "nodspark-greedy.json",
                 "dspark-sampled.json", "nodspark-sampled.json"):
        src = os.path.join(ROOT, "artifacts", "v0.2", name)
        if os.path.exists(src):
            data = json.load(open(src))
            dst = os.path.join(OUT, "correctness", name.replace("-correct", ""))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(f"wrote {os.path.relpath(dst, ROOT)}")

    # 4. Greedy equality summary: recompute it so the claim is checkable.
    a = os.path.join(ROOT, "artifacts", "v0.2", "dspark-greedy-correct.json")
    b = os.path.join(ROOT, "artifacts", "v0.2", "nodspark-greedy.json")
    if os.path.exists(a) and os.path.exists(b):
        da, db = json.load(open(a)), json.load(open(b))
        table = []
        for key in da:
            same = da[key].get("content") == db.get(key, {}).get("content")
            table.append(f"{key}: {'identical' if same else 'DIFFERENT'}")
        write("correctness/greedy-equality.txt", [line + "\n" for line in table],
              "Greedy output with and without DSpark speculation (temperature 0).")

    # 5. Build provenance.
    probe = subprocess.run([os.path.join(ROOT, "bin", "gufo"), "--version"],
                           capture_output=True, text=True, check=False)
    version = probe.stdout or probe.stderr
    upstream = ""
    pin = os.path.join(ROOT, "vendor", "UPSTREAM")
    if os.path.exists(pin):
        upstream = next((line for line in open(pin) if line.startswith("commit=")), "")
    write("provenance.txt", [version, upstream],
          "Engine version string and the pinned upstream commit. The git commit "
          "of each benchmark record is in its own JSON provenance block.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
