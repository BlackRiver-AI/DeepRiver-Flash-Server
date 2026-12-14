#!/usr/bin/env bash
# Build-isolated dependencies for DeepRiver, without touching the system.
#
# Gufo's core needs ICU and libwebp headers; this host has their runtime
# libraries but not the -dev packages. This script downloads the matching
# Ubuntu packages (no sudo) and unpacks them under deps/sysroot. Nothing is
# installed system-wide; build.sh points CMake and pkg-config at the sysroot.
#
# If the system already has the headers this exits immediately.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
DEPS="$PROJECT_DIR/deps"
SYSROOT="$DEPS/sysroot"
DEBS="$DEPS/debs"

present() { [[ -f "/usr/include/$1" ]] || [[ -f "$SYSROOT/usr/include/$1" ]]; }

have_all() {
  present unicode/ucnv.h && present webp/decode.h && present opus/opus.h &&
    present xrt/xrt_bo.h
}

STAMP="$DEPS/packages.txt"
PACKAGES_LINE="libicu-dev libicu78 libwebp-dev libwebp7 libsharpyuv-dev libxrt-dev libxrt2 libopus-dev libopus0"
if have_all && [[ -f "$STAMP" && "$(cat "$STAMP")" == "$PACKAGES_LINE" ]]; then
  echo "dependencies: sysroot already holds $PACKAGES_LINE"
  "$PROJECT_DIR/scripts/write-deps-env.sh"
  exit 0
fi

command -v apt-get >/dev/null || { echo "bootstrap-deps: apt-get is required" >&2; exit 1; }
command -v dpkg-deb >/dev/null || { echo "bootstrap-deps: dpkg-deb is required" >&2; exit 1; }

mkdir -p "$DEBS" "$SYSROOT"
cd "$DEBS"

packages=(libicu-dev libicu78 libwebp-dev libwebp7 libsharpyuv-dev libxrt-dev libxrt2 libopus-dev libopus0)
if [[ "${DEEPRIVER_EXTRA_DEPS:-0}" == 1 ]]; then
  packages+=(libopus-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev)
fi

for pkg in "${packages[@]}"; do
  echo "downloading $pkg"
  if ! apt-get download "$pkg" >/dev/null 2>&1; then
    echo "bootstrap-deps: apt-get download $pkg failed (package lists stale?)" >&2
    exit 1
  fi
done

for pkg in "${packages[@]}"; do
  for deb in "${pkg}"_*.deb; do
    [[ -e "$deb" ]] || continue
    echo "unpacking $deb"
    dpkg-deb -x "$deb" "$SYSROOT"
  done
done

# Point the unpacked pkg-config files at the sysroot, not at /usr.
find "$SYSROOT" -name '*.pc' -print0 | while IFS= read -r -d '' pc; do
  sed -i -E "s|^prefix[[:space:]]*=[[:space:]]*/usr/?[[:space:]]*$|prefix=$SYSROOT/usr|" "$pc"
done

printf '%s\n' "$PACKAGES_LINE" >"$STAMP"
"$PROJECT_DIR/scripts/write-deps-env.sh"
echo "dependencies ready in $SYSROOT (build-only; the system was not modified)"
