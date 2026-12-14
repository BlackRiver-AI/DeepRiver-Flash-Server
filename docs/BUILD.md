# Build

DeepRiver builds upstream Gufo (pinned) patched by `patches/`, for `gfx1151`,
with only the `deepseek41flash` model extension enabled. The build is isolated
in `build/`; nothing is installed system-wide.

> CMake configuration against the pinned tree **passes** with the project-local
> dependencies (verified in this session). The full compile was **not** run:
> compiling the tree while ComfyUI holds tens of GiB of GTT was not authorised.
> Run `scripts/build.sh` when the machine is idle.

---

## 1. Host requirements

Already present on this machine:

| Requirement | Found |
| --- | --- |
| Ubuntu | 26.04.1 |
| Kernel | 7.0.0-48 |
| ROCm | 10.0 at `/opt/rocm` (HIP 7.15, clang 23) |
| GPU | Radeon 8060S, `gfx1151`, 122.8 GiB unified |
| CMake / Ninja | 4.2.3 / present |
| Rust | rustup toolchain 1.98.1 (no default set) |
| ICU / libwebp runtime | present |
| ICU / libwebp / opus / XRT **headers** | **missing** (prepared in `deps/`) |
| OpenSSL, uuid headers | present |

`scripts/bootstrap-deps.sh` downloads the matching packages with
`apt-get download` (no sudo) and unpacks them under `deps/sysroot`, rewriting
their pkg-config prefixes:

```
libicu-dev libwebp-dev libsharpyuv-dev libxrt-dev libxrt2 libopus-dev
```

XRT comes from Ubuntu's `libxrt-dev`/`libxrt2`; Gufo builds its NPU module
against it, and only loads that module on first NPU use (this project runs on
the GPU). `scripts/write-deps-env.sh`
generates `deps/env.sh`, used **only** at build time.

The prepared sysroot is ~20 MB of packages; nothing is installed system-wide.

If you prefer a system-wide install instead:

```sh
sudo apt install libicu-dev libwebp-dev
```

(Not run by this project.)

---

## 2. Build

```sh
cd /opt/deepriver

scripts/bootstrap-deps.sh       # project-local headers (no sudo)
scripts/prepare-source.sh       # vendor/gufo + patches -> build/src
scripts/build.sh                # configure + install -> bin/gufo
scripts/build-watch.sh          # guarded compile: 2 jobs, low priority,
                                # raises to 4 only on low memory pressure
```

`build-watch.sh` samples `/proc/pressure`, `MemAvailable`, swap and ComfyUI's
RSS/GTT every 10 s into `build/monitor-*.log`. It starts at two jobs under
`nice 19`/`ionice idle`, raises to four only when `MemAvailable > 28 GiB`,
memory PSI stays below 2 % and swap stays above 15 GiB, and falls back (or
stops) if pressure rises. It signals only its own ninja process.

Optional:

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
-DGUFO_EXTENSIONS=deepseek41flash
-DBUILD_TESTING=OFF
-DCMAKE_INSTALL_PREFIX=<project>
```

`GUFO_EXTENSIONS=deepseek41flash` keeps the build to the DeepSeek provider and
avoids the audio/image/video extension dependencies. The core still needs ICU
and libwebp.

The build finishes with `gufo --version`, an `ldd` check for unresolved
libraries, and `build/BUILD-INFO` recording host, ROCm path, HIP arch, jobs and
the upstream commit.

### Build result (this machine)

```
version     gufo 0.42.0-deepriver (adb90a3618869d27ec94d10908324d899527f7b2)
binary      bin/gufo, 455,238,424 bytes (RelWithDebInfo, not stripped)
sha256      8adcfc77f85be9f326760d9be27ba7d9c2afde33533e3b5a7f78341f49fd669d
arch        102 gfx1151 code-object strings, RUNPATH -> deps/sysroot
targets     293; compiled at 2 then 4 jobs, nice 19 / ionice idle
warnings    upstream only (-Wsign-compare, -Wmissing-field-initializers)
runtime     never started; no model loaded
```

Two link-time traps were fixed while getting there, and are worth knowing:

* the sysroot must contain the **runtime** libraries as well as the `-dev`
  symlinks (`libicu78`, `libwebp7`, `libopus0`, `libxrt2`), otherwise CMake's
  `find_library` stats a dangling symlink and silently falls back to the static
  `.a` (which then misses `icudt78_dat`);
* after adding them, CMake must be re-run with `-U 'ICU_*'` so the cached
  static paths are discarded.

`bootstrap-deps.sh` now installs the full set and records it in
`deps/packages.txt`.

---

## 3. Pinning and patch workflow

`vendor/gufo` is a checkout at:

```
commit adb90a3618869d27ec94d10908324d899527f7b2
version 0.42.0 (2026-12-14)
```

`vendor/UPSTREAM` records this plus the reference extension
(`franzmoca/ds41-gufo-extension` @ `1475651`) and the licenses.

`prepare-source.sh` copies the vendor tree (without `.git`) to `build/src`,
applies every `patches/*.patch` with `patch -p1`, rejects any `.rej`, and writes
`build/src/.deepriver-source.json` with the commit and patch hashes. It is
idempotent.

To update upstream:

```sh
cd vendor/gufo && git fetch --depth 1 origin main && git checkout <new-commit>
cd ../.. && # update vendor/UPSTREAM
patch -p1 -d build/src < patches/0001-....patch   # test the series
```

Never edit `build/src` by hand; edit the patch series.

---

## 4. Tests

CPU-only, no dependencies, no model load:

```sh
scripts/test-loader.sh
```

It applies the patch series to a throwaway copy, compiles
`runtime/shard_layout.cpp` and `tests/shard_layout_test.cpp` with plain g++,
runs the ten-case suite, and then runs the same discovery against the real
1214 shards if `MODEL_ROOT` is set.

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
| `CMake could not find ROCm` | `ROCM_PREFIX=/opt/rocm scripts/build.sh` or `-DCMAKE_PREFIX_PATH` |
| `hipcc` picks system clang | build.sh already passes `/opt/rocm/llvm/bin/clang++` |
| `cargo: no default toolchain` | build.sh selects the first rustup toolchain automatically |
| `unresolved shared libraries` | ICU/webp runtime missing; check `ldd bin/gufo` |
| out-of-disk while building | build tree needs roughly 10–15 GB |

Do not run the server as part of a build fix. Compilation success is not
permission to load the model.
