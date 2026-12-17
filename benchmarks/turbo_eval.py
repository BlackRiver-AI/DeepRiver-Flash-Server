#!/usr/bin/env python3
"""Execute short coding tasks against a running DeepRiver profile.

  python3 benchmarks/turbo_eval.py --model DeepRiver-V4.1-Flash-Turbo \
      --out artifacts/v0.4-turbo/coding-eval-turbo.json

This is a small executed-task check, not a HumanEval substitute: each task
asks for one function, extracts the first ```python block, executes it in a
fresh subprocess with the listed assertions, and records pass/fail.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request


def post(base, body, timeout=900):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def extract_code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    # Fall back to the whole answer if it looks like code.
    return text if "def " in text else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="DeepRiver-V4.1-Flash-Turbo")
    ap.add_argument("--tasks", default=os.path.join(os.path.dirname(__file__), "..", "tools", "turbo", "coding_tasks.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    doc = json.load(open(args.tasks, encoding="utf-8"))
    rows = []
    for task in doc["tasks"]:
        t0 = time.monotonic()
        resp = post(args.base, {
            "model": args.model,
            "messages": [{"role": "user", "content": task["prompt"]}],
            "temperature": 0, "max_tokens": 192,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        wall = time.monotonic() - t0
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        code = extract_code(content)
        passed = total = 0
        detail = ""
        if code:
            test_lines = []
            for expr, expected in task["tests"]:
                test_lines.append(f"assert {task['entry']}({expr}) == {expected!r}, {expr!r}")
            script = code + "\n" + "\n".join(test_lines) + "\nprint('ALL_PASS')\n"
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(script)
                path = f.name
            try:
                p = subprocess.run([sys.executable, path], capture_output=True,
                                   text=True, timeout=20)
                total = len(task["tests"])
                passed = total if "ALL_PASS" in p.stdout and p.returncode == 0 else 0
                detail = (p.stderr or p.stdout)[-300:]
            finally:
                os.unlink(path)
        else:
            detail = "no python code block"
        usage = resp.get("usage", {})
        g = usage.get("gufo", {})
        rows.append({
            "id": task["id"], "passed": passed, "total": total or len(task["tests"]),
            "wall_s": wall, "completion_tokens": usage.get("completion_tokens"),
            "decode_ms": g.get("decode_ms"), "detail": detail,
        })
        print(f"{task['id']}: {passed}/{total or len(task['tests'])} wall={wall:.1f}s "
              f"tokens={usage.get('completion_tokens')}", flush=True)
    summary = {"passed": sum(r["passed"] for r in rows),
               "total": sum(r["total"] for r in rows),
               "tasks": len(rows)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"schema": "deepriver-turbo-coding-eval-v1",
               "model": args.model, "summary": summary, "tasks": rows},
              open(args.out, "w"), indent=2)
    print("summary:", summary)


if __name__ == "__main__":
    main()
