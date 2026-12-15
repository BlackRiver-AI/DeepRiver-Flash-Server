#!/usr/bin/env bash
# Publication gate: everything that must be true before this tree is pushed
# to a public repository. Read-only except for a scratch copy of vendor/gufo
# under $TMPDIR. No model load, no GPU.
#
#   scripts/check-publication.sh
#   scripts/check-publication.sh --history    # also scan every commit's blobs
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_DIR"

WITH_HISTORY=0
[[ "${1:-}" == "--history" ]] && WITH_HISTORY=1

fail=0
# Built at run time so this script does not itself contain the pattern it
# rejects in every other file.
home_prefix="/$(printf 'home')/"
users_prefix="/$(printf 'Users')/"
note() { printf '  %s\n' "$*"; }
bad() { printf '  FAIL %s\n' "$*"; fail=1; }
ok() { printf '  ok   %s\n' "$*"; }

echo "== 1. no personal paths, hostnames or user names in tracked files"
if git grep -nE "(${home_prefix}[A-Za-z0-9_.-]+|${users_prefix}[A-Za-z0-9_.-]+|[A-Za-z]:\\\\Users\\\\)" -- . >/tmp/dp-paths.txt 2>/dev/null; then
  bad "absolute user paths found:"; cat /tmp/dp-paths.txt | head -20
else
  ok "no absolute user paths"
fi

echo "== 2. no credentials or private keys in tracked files"
# The gate script itself is excluded: its own pattern list would match.
if git grep -nEi '(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|BEGIN [A-Z ]*PRIVATE KEY|aws_secret_access_key)' -- . ':!scripts/check-publication.sh' >/tmp/dp-secrets.txt 2>/dev/null; then
  bad "possible secret:"; cat /tmp/dp-secrets.txt | head -20
else
  ok "no credential patterns"
fi

echo "== 3. no compiled artefacts tracked"
: >/tmp/dp-binary.txt
while read -r f; do
  [[ -z "$f" ]] && continue
  # ELF/Mach-O/PE magic, plus the extensions a release artefact would use.
  if head -c 4 "$f" 2>/dev/null | od -An -tx1 | grep -qE '7f 45 4c 46|ce fa ed fe|cf fa ed fe|4d 5a'; then
    printf '%s (executable image)\n' "$f" >>/tmp/dp-binary.txt
  fi
  case "$f" in
    *.so|*.so.*|*.a|*.o|*.gguf|*.bin|*.pyc) printf '%s (artefact extension)\n' "$f" >>/tmp/dp-binary.txt ;;
  esac
done < <(git ls-files)
if [[ -s /tmp/dp-binary.txt ]]; then
  bad "binary files tracked:"; cat /tmp/dp-binary.txt
else
  ok "no compiled artefacts tracked"
fi

echo "== 4. patch series applies to the pinned engine and matches its hash list"
work="$(mktemp -d "${TMPDIR:-/tmp}/deepriver-publish.XXXXXX")"
trap 'rm -rf "$work"' EXIT
rsync -a --exclude .git vendor/gufo/ "$work/"
for patch_file in patches/*.patch; do
  if ! patch --batch --forward --silent -p1 -d "$work" <"$patch_file"; then
    bad "patch failed: $patch_file"
  fi
done
if find "$work" -name '*.rej' -print -quit | grep -q .; then
  bad "rejected hunks"; find "$work" -name '*.rej'
else
  ok "all patches applied with no rejects"
fi
if [[ -f patches/patched-tree.sha256 ]]; then
  if (cd "$work" && sha256sum -c --quiet "$PROJECT_DIR/patches/patched-tree.sha256"); then
    ok "patched tree matches patches/patched-tree.sha256"
  else
    bad "patched tree does not match patches/patched-tree.sha256"
  fi
fi
if [[ -f patches/SHA256SUMS ]]; then
  if (cd patches && sha256sum -c --quiet SHA256SUMS); then
    ok "patch files match patches/SHA256SUMS"
  else
    bad "patch files do not match patches/SHA256SUMS"
  fi
fi

echo "== 5. python sources compile"
if python3 -m py_compile $(git ls-files '*.py' | tr '\n' ' ') 2>/tmp/dp-pyc.txt; then
  ok "py_compile passed"
else
  bad "py_compile failed"; cat /tmp/dp-pyc.txt | head
fi

echo "== 6. shell sources parse"
: >/tmp/dp-sh.txt
while read -r f; do bash -n "$f" 2>>/tmp/dp-sh.txt || printf '%s\n' "$f" >>/tmp/dp-sh.txt; done < <(git ls-files '*.sh')
if [[ -s /tmp/dp-sh.txt ]]; then
  bad "shell syntax errors:"; cat /tmp/dp-sh.txt
else
  ok "bash -n passed"
fi

echo "== 7. JSON documents parse"
: >/tmp/dp-json.txt
while read -r f; do python3 -m json.tool "$f" >/dev/null 2>&1 || printf '%s\n' "$f" >>/tmp/dp-json.txt; done < <(git ls-files '*.json')
if [[ -s /tmp/dp-json.txt ]]; then
  bad "invalid JSON:"; cat /tmp/dp-json.txt
else
  ok "all JSON parses"
fi

if (( WITH_HISTORY )); then
  echo "== 8. history scan (every blob in every commit)"
  if git log --all -p 2>/dev/null | grep -nE "(${home_prefix}[A-Za-z0-9_.-]+|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY)" | head -20 >/tmp/dp-hist.txt; then
    bad "history contains personal paths or credentials:"; head -5 /tmp/dp-hist.txt
  else
    ok "history is clean"
  fi
fi

echo
if (( fail )); then
  echo "publication gate: FAILED"
  exit 1
fi
echo "publication gate: OK"
