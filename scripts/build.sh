#!/usr/bin/env bash
# Build BlackRiver DeepRiver Flash Server (Gufo + DeepRiver patches) for
# gfx1151 and install it into this project.
#
#   scripts/build.sh                 # release build, -j min(nproc/2, 8)
#   JOBS=16 scripts/build.sh         # more parallelism
#   BUILD_TESTS=1 scripts/build.sh   # also build the CPU test binaries
#
# It only compiles; it never loads a model, starts a server or touches the GPU.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BUILD_DIR="$PROJECT_DIR/build/out"
SRC_DIR="$PROJECT_DIR/build/src"

JOBS="${JOBS:-$(( $(nproc) / 2 ))}"
if (( JOBS > 8 )); then JOBS=8; fi
if (( JOBS < 1 )); then JOBS=1; fi
BUILD_TESTS="${BUILD_TESTS:-0}"

# --- prerequisites ---------------------------------------------------------

[[ -f "$SRC_DIR/.deepriver-source.json" ]] || {
  echo "build.sh: run scripts/prepare-source.sh first" >&2
  exit 1
}

if [[ -f "$PROJECT_DIR/deps/env.sh" ]]; then
  # shellcheck source=/dev/null
  source "$PROJECT_DIR/deps/env.sh"
fi

if ! pkg-config --exists icu-uc 2>/dev/null || ! pkg-config --exists libwebp 2>/dev/null; then
  echo "build.sh: ICU/libwebp development files missing; run scripts/bootstrap-deps.sh" >&2
  exit 1
fi
command -v cmake >/dev/null || { echo "build.sh: cmake missing" >&2; exit 1; }
command -v ninja >/dev/null || { echo "build.sh: ninja missing" >&2; exit 1; }
command -v hipcc >/dev/null || { echo "build.sh: hipcc missing (ROCm)" >&2; exit 1; }

# rustup needs an explicit toolchain when no default is configured.
if ! cargo --version >/dev/null 2>&1; then
  if command -v rustup >/dev/null 2>&1; then
    toolchain="$(rustup toolchain list 2>/dev/null | awk '/^[0-9]/{print $1; exit}')"
    if [[ -n "$toolchain" ]]; then
      export RUSTUP_TOOLCHAIN="$toolchain"
      echo "build.sh: using rustup toolchain $toolchain"
    fi
  fi
fi
cargo --version >/dev/null 2>&1 || { echo "build.sh: no Rust toolchain (cargo)" >&2; exit 1; }

ROCM_PREFIX="${ROCM_PREFIX:-/opt/rocm}"
HIP_COMPILER="$ROCM_PREFIX/llvm/bin/clang++"
[[ -x "$HIP_COMPILER" ]] || HIP_COMPILER="$(command -v hipcc)"

TESTS_CMAKE=OFF
if [[ "$BUILD_TESTS" == 1 ]]; then TESTS_CMAKE=ON; fi

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
  -DENGINE_ENABLE_HIP=ON
  -DCMAKE_HIP_ARCHITECTURES=gfx1151
  -DCMAKE_HIP_COMPILER="$HIP_COMPILER"
  -DCMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-};$ROCM_PREFIX"
  -DGUFO_EXTENSIONS=deepseek41flash
  -DBUILD_TESTING="$TESTS_CMAKE"
  -DCMAKE_INSTALL_PREFIX="$PROJECT_DIR"
  -DGUFO_RELEASE_VERSION="$(sed -n 's/^version=//p' "$PROJECT_DIR/vendor/UPSTREAM")-deepriver"
  -DGUFO_REVISION="$(sed -n 's/^commit=//p' "$PROJECT_DIR/vendor/UPSTREAM")"
)

cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja "${CMAKE_ARGS[@]}"

echo "building with $JOBS jobs (target gufo)"
cmake --build "$BUILD_DIR" --target gufo --parallel "$JOBS"

if [[ "$BUILD_TESTS" == 1 ]]; then
  echo "building CPU tests"
  cmake --build "$BUILD_DIR" --target deepseek41flash_tests --parallel "$JOBS" || true
fi

cmake --install "$BUILD_DIR"

BIN="$PROJECT_DIR/bin/gufo"
[[ -x "$BIN" ]] || { echo "build.sh: install did not produce $BIN" >&2; exit 1; }

echo
echo "built: $("$BIN" --version 2>/dev/null || echo "$BIN")"
echo "binary: $BIN"
if command -v ldd >/dev/null; then
  missing="$(ldd "$BIN" | grep 'not found' || true)"
  if [[ -n "$missing" ]]; then
    echo "warning: unresolved shared libraries:" >&2
    echo "$missing" >&2
  fi
fi
cat >"$PROJECT_DIR/build/BUILD-INFO" <<EOF
built_at=$(date -Iseconds)
host=$(uname -srm)
rocm=$ROCM_PREFIX
hip_arch=gfx1151
jobs=$JOBS
tests=$BUILD_TESTS
upstream_commit=$(sed -n 's/^commit=//p' "$PROJECT_DIR/vendor/UPSTREAM")
EOF
echo "recorded $PROJECT_DIR/build/BUILD-INFO"
