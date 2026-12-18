# Build

DeepRiver builds upstream Gufo (pinned) patched by `patches/0001`–`0004`, for
`gfx1151`, with only the `deepseek41flash` model extension enabled. The build is
isolated in `build/`; nothing is installed system-wide.

The binary described here has been built, installed and run: see
`build/BUILD-INFO` and [VALIDATION.md](VALIDATION.md). The end-to-end procedure
from a clean system, including ROCm and the model download, is in
[INSTALLATION.md](INSTALLATION.md).

---

## 1. Host requirements

| Requirement | Reference machine |
| --- | --- |
| Ubuntu | 26.04.1 (Resolute Raccoon) |
| Kernel | 7.0.0-48-generic |
| ROCm | at `/opt/rocm`, HIP 7.15, AMD clang 23 |
| GPU | Radeon 8060S, `gfx1151`, 112 GiB GTT of 128 GB unified |
| CMake / Ninja | 4.x / present (`command -v ninja`) |
| Rust | rustup toolchain (a default is not required; `build.sh` picks one) |
| ICU / libwebp / opus / XRT headers | **not** guaranteed system-wide; prepared in `deps/` |
| OpenSSL, uuid headers | present on a standard desktop install |

`scripts/bootstrap-deps.sh` downloads the matching Ubuntu packages with
`apt-get download` (no sudo) and unpacks them under `deps/sysroot`, rewriting
their `pkg-config` prefixes:

```
libicu-dev libicu78 libwebp-dev libwebp7 libsharpyuv-dev \
libxrt-dev libxrt2 libopus-dev libopus0
```

XRT comes from Ubuntu's `libxrt-dev` / `libxrt2`; Gufo builds its NPU module
against it and only loads that module on first NPU use. This project runs on
the GPU.

`scripts/write-deps-env.sh` generates `deps/env.sh`, used **only** at build
time. The prepared sysroot is about 20 MB of packages.

System-wide alternative (not run by this project):

```sh
sudo apt install libicu-dev libwebp-dev
```

---

## 2. Build

Three scripts, in order:

```sh
cd /opt/deepriver

scripts/bootstrap-deps.sh     # project-local headers (no sudo)
scripts/prepare-source.sh     # vendor/gufo + patches -> build/src
scripts/build.sh              # configure + compile + install -> bin/gufo
```

There is a fourth, optional wrapper for a busy machine:

```sh
scripts/build-watch.sh        # guarded compile: starts at 2 jobs, low priority,
                              # raises to 4 only on low memory pressure
```

`build-watch.sh` samples `/proc/pressure`, `MemAvailable`, swap and other GPU
workloads every 10 s into `build/monitor-*.log`. It runs under `nice 19` /
`ionice idle`, raises parallelism only when `MemAvailable > 28 GiB`, memory PSI
stays below 2 % and swap stays above 15 GiB, and falls back or stops if
pressure rises. It signals only its own ninja process.

Optional knobs:

```sh
JOBS=16 scripts/build.sh             # parallelism (default min(nproc/2, 8))
BUILD_TESTS=1 scripts/build.sh       # also build CTest binaries
ROCM_PREFIX=/opt/rocm scripts/build.sh
```

What `build.sh` configures:

```
-DCMAKE_BUILD_TYPE=RelWithDebInfo
-DENGINE_ENABLE_HIP=ON
-DCMAKE_HIP_ARCHITECTURES=gfx1151
-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
-DCMAKE_PREFIX_PATH=<existing>;/opt/rocm
-DGUFO_EXTENSIONS=deepseek41flash
-DBUILD_TESTING=OFF
-DCMAKE_INSTALL_PREFIX=<project>
-DGUFO_RELEASE_VERSION=0.43.0-deepriver
-DGUFO_REVISION=b4ffa663343bc76d565d554a91a4985e8fe005e7
```

`GUFO_EXTENSIONS=deepseek41flash` keeps the build to the DeepSeek provider and
avoids the audio/image/video extension dependencies. The core still needs ICU
and libwebp.

The build finishes with `bin/gufo --version`, an `ldd` check for unresolved
libraries, and `build/BUILD-INFO` recording the host, ROCm path, HIP arch, jobs
and upstream commit.

### 2.1 Build result (reference machine)

```
version     gufo 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)
binary      bin/gufo, 455,238,424 bytes (RelWithDebInfo, not stripped)
sha256      8adcfc77f85be9f326760d9be27ba7d9c2afde33533e3b5a7f78341f49fd669d
arch        102 gfx1151 code-object strings, RUNPATH -> deps/sysroot
targets     293; compiled at 2 then 4 jobs, nice 19 / ionice idle
warnings    upstream only (-Wsign-compare, -Wmissing-field-initializers)
```

### 2.2 Two link-time traps

Worth knowing, because both fail quietly rather than loudly:

* the sysroot must contain the **runtime** libraries as well as the `-dev`
  symlinks (`libicu78`, `libwebp7`, `libopus0`, `libxrt2`), otherwise CMake's
  `find_library` stats a dangling symlink and falls back to the static `.a`,
  which then misses `icudt78_dat`;
* after adding them, CMake must be re-run with `-U 'ICU_*'` so the cached static
  paths are discarded.

`bootstrap-deps.sh` installs the full set and records it in `deps/packages.txt`.

---

## 3. Pinning and patch workflow

`vendor/gufo` is a checkout at:

```
commit  b4ffa663343bc76d565d554a91a4985e8fe005e7
version 0.43.0
```

`vendor/UPSTREAM` records this plus the reference extension
(`franzmoca/ds41-gufo-extension` @ `1475651`) and the licenses.

`prepare-source.sh` copies the vendor tree (without `.git`) to `build/src`,
applies every `patches/*.patch` with `patch -p1`, rejects any `.rej`, and writes
`build/src/.deepriver-source.json` with the commit and each patch's sha256. It is
idempotent; rerunning rebuilds `build/src` from `vendor/gufo`.

The series:

| Patch | File | Area |
| --- | --- | --- |
| 0001 | `0001-loader-content-based-engram-discovery.patch` | `runtime/shard_layout.{h,cpp}`, `model_data.cpp`, tests |
| 0002 | `0002-dspark-bf16-grouped-projection.patch` | `kernels/rocm/ds41_v41.{h,hip.cpp}`, `v41_dspark.cpp` |
| 0003 | `0003-wide-prefill-persistent-mapping.patch` | `runner.cpp`, `runtime/v41_decode.cpp` |
| 0004 | `0004-markov-drafter-bf16-q4.patch` | `kernels/rocm/ds41_gemv.hip.cpp`, `v41_dspark.cpp`, `model_data.cpp` |
| 0005 | `0005-engram-io-instrumentation.patch` | `runtime/v41_decode.cpp` |
| 0006 | `0006-lazy-vision-upload.patch` | `runner.cpp` |

Order matters: 0002 precedes 0004 because both touch the drafter path, and
0003 precedes 0006 because both edit `runner.cpp`.

Never edit `build/src` by hand; edit the patch series and rerun
`prepare-source.sh`. To update upstream:

```sh
cd vendor/gufo && git fetch --depth 1 origin main && git checkout <new-commit>
cd ../.. && # update vendor/UPSTREAM
for p in patches/*.patch; do patch -p1 -d build/src <"$p" || break; done
```

---

## 4. Tests

CPU-only, no dependencies, no model load:

```sh
scripts/test-loader.sh
```

It applies the patch series to a throwaway copy, compiles
`runtime/shard_layout.cpp` and `tests/shard_layout_test.cpp` with plain g++, runs
the ten-case suite, and then runs the same discovery against the real 1214
shards if `MODEL_ROOT` is set (from the environment or
`config/deepriver.env`).

Everything that needs no model and no GPU:

```sh
scripts/check-static.sh
```

This runs `tests/test_tools.py`, the loader suite, the compatibility check and
the memory budget.

With a full build:

```sh
cd build/out && ctest -R deepseek41flash.shard_layout --output-on-failure
```

The upstream GPU test binaries are built only with `BUILD_TESTS=1` and are not
run by this project.

---

## 5. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ICU/libwebp development files missing` | run `scripts/bootstrap-deps.sh` |
| `CMake could not find ROCm` | `ROCM_PREFIX=/opt/rocm scripts/build.sh` or add it to `CMAKE_PREFIX_PATH` |
| `hipcc` picks the system clang | `build.sh` already passes `/opt/rocm/llvm/bin/clang++`; check that path exists |
| `cargo: no default toolchain` | `rustup default stable`, or let `build.sh` select the first installed toolchain |
| `unresolved shared libraries` after install | ICU/webp runtime missing; check `ldd bin/gufo` |
| CMake silently links a static ICU | re-run configure with `-U 'ICU_*'` after installing the runtime packages |
| out of disk while building | the build tree needs roughly 10–15 GB |
| `prepare-source: patch failed` | `vendor/gufo` is not at the pinned commit, or a `.rej` was left behind |
| `build.sh: run scripts/prepare-source.sh first` | `build/src/.deepriver-source.json` is missing |

Do not run the server as part of a build fix. Compilation success is not
permission to load the model.
