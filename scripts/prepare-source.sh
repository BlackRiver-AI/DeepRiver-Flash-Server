#!/usr/bin/env bash
# Copy the pinned Gufo tree into build/src and apply the DeepRiver patches.
# Idempotent: rerunning rebuilds build/src from vendor/gufo.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
VENDOR="$PROJECT_DIR/vendor/gufo"
PATCHES="$PROJECT_DIR/patches"
OUT="$PROJECT_DIR/build/src"
PIN_FILE="$PROJECT_DIR/vendor/UPSTREAM"

[[ -d "$VENDOR" ]] || { echo "prepare-source: vendor/gufo missing" >&2; exit 1; }
[[ -d "$PATCHES" ]] || { echo "prepare-source: patches/ missing" >&2; exit 1; }
command -v rsync >/dev/null || { echo "prepare-source: rsync is required" >&2; exit 1; }
command -v patch >/dev/null || { echo "prepare-source: patch is required" >&2; exit 1; }

actual="$(git -C "$VENDOR" rev-parse HEAD)"
expected="$(sed -n 's/^commit=//p' "$PIN_FILE" 2>/dev/null || true)"
if [[ -n "$expected" && "$actual" != "$expected" ]]; then
  echo "prepare-source: vendor/gufo is at $actual but UPSTREAM pins $expected" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$PROJECT_DIR/build"
rsync -a --exclude '.git' "$VENDOR/" "$OUT/"

applied=()
for patch_file in "$PATCHES"/*.patch; do
  [[ -e "$patch_file" ]] || continue
  name="$(basename "$patch_file")"
  echo "applying $name"
  if ! patch --batch --forward --silent -p1 -d "$OUT" <"$patch_file"; then
    echo "prepare-source: patch failed: $name" >&2
    exit 1
  fi
  if find "$OUT" -name '*.rej' -print -quit | grep -q .; then
    echo "prepare-source: rejected hunks after $name" >&2
    find "$OUT" -name '*.rej' -print >&2
    exit 1
  fi
  applied+=("$name")
done

python3 - "$OUT/.deepriver-source.json" "$actual" "${applied[@]}" <<'PY'
import hashlib, json, pathlib, sys, time
out, commit, *patches = sys.argv[1:]
root = pathlib.Path(out).resolve().parents[2]
entries = []
for name in patches:
    data = (root / "patches" / name).read_bytes()
    entries.append({"name": name, "sha256": hashlib.sha256(data).hexdigest()})
pathlib.Path(out).write_text(json.dumps({
    "upstream": "https://github.com/gufo-org/gufo",
    "commit": commit,
    "patches": entries,
    "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}, indent=2) + "\n")
PY

echo "prepared $OUT at upstream $actual with ${#applied[@]} patch(es)"
