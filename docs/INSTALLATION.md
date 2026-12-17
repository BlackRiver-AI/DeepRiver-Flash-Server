# Installation

A reproducible procedure from a clean Ubuntu 26.04 installation to a validated
first start. Paths use `/opt/deepriver`; substitute your own location but keep
the layout, because several scripts assume it.

Assumptions: x86-64, an AMD unified-memory APU/GPU with `gfx1151`, at least
128 GB of unified memory, an NVMe drive with 300 GB free, and no other GPU
workload while validating.

---

## 1. Operating system

```sh
lsb_release -ds        # Ubuntu 26.04.1 LTS
uname -r               # 7.0.0-48-generic
```

The measured machine runs Ubuntu 26.04.1 (Resolute Raccoon) on kernel
7.0.0-48-generic. Newer kernels are not tested; the version matters mostly
because of the `amdgpu` GTT accounting files the planner reads.

---

## 2. ROCm 7.15

ROCm supplies HIP, `hipcc`, the AMD clang and the runtime the engine links.

```sh
sudo apt install -y wget gnupg ca-certificates
# packagecloud repository for the ROCm release you are installing
wget -qO- https://repo.radeon.com/rocm/rocm.gpg.key \
  | sudo gpg --dearmor -o /etc/apt/keyrings/rocm.gpg
# <codename> is this Ubuntu release's codename; check AMD's ROCm install
# page for the 7.15 repository that matches it before adding the line.
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] \
  https://repo.radeon.com/rocm/apt/7.15 <codename> main" \
  | sudo tee /etc/apt/sources.list.d/rocm.list
sudo apt update
sudo apt install -y rocm-hip-runtime rocm-hip-sdk rocm-llvm
```

Verify the versions the project was built and measured with:

```sh
/opt/rocm/bin/hipconfig --version
# HIP 7.15.26333-0000000, AMD clang 23.0.0git (rocm/llvm-project 8f497e0)
rocminfo | grep -m1 gfx
# gfx1151
```

Add yourself to the groups the runtime needs (`render`, `video`) and log out and
back in. Confirm `/opt/rocm/bin/hipcc` exists and is executable.

---

## 3. Build dependencies

```sh
sudo apt install -y \
  build-essential cmake ninja-build git curl rsync patch pkg-config \
  python3 python3-venv jq \
  libssl-dev uuid-dev zlib1g-dev \
  cargo rustup
```

Notes:

* `scripts/build.sh` needs `cmake`, `ninja`, `hipcc`, `pkg-config` and a working
  `cargo`. If no rustup default toolchain is configured, the script selects the
  first installed one and exports `RUSTUP_TOOLCHAIN`.
* ICU and libwebp headers are needed by the core. If they are missing system
  wide, `scripts/bootstrap-deps.sh` downloads the matching Ubuntu packages with
  `apt-get download` (no sudo) into `deps/sysroot` and rewrites their
  `pkg-config` prefixes. The measured host used this path.

---

## 4. Clone

```sh
sudo mkdir -p /opt/deepriver
sudo chown "$USER":"$USER" /opt/deepriver
git clone --recurse-submodules <repository-url> /opt/deepriver
cd /opt/deepriver
git submodule update --init --recursive
```

`vendor/gufo` must be at commit
`adb90a3618869d27ec94d10908324d899527f7b2` (recorded in `vendor/UPSTREAM`).
`scripts/prepare-source.sh` refuses to run if the checkout is at another
commit.

---

## 5. Model download

The checkpoint is `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` at revision
`253fc5128d161f8824a2f3a52f7335dfdf71685f`. It must be that revision: the
publisher moved the IQ2_XXS + IQ4_NL variant off the main branch, and the
replacement uses a different Engram quantization.

```sh
sudo mkdir -p /models/deepseek-v4.1-flash-1214
sudo chown "$USER":"$USER" /models/deepseek-v4.1-flash-1214

python3 -m venv ~/.venvs/hf && . ~/.venvs/hf/bin/activate
pip install -U "huggingface_hub[cli]"

hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision 253fc5128d161f8824a2f3a52f7335dfdf71685f \
  --local-dir /models/deepseek-v4.1-flash-1214
```

Expected layout after download:

```
/models/deepseek-v4.1-flash-1214/
├── IQ2_XXS/
│   ├── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf    5,779,232 B
│   ├── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00007.gguf      455,086,304 B
│   ├── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf  110,595,290,592 B
│   ├── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00007.gguf   37,857,465,952 B
│   ├── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00007.gguf   37,282,531,776 B
│   ├── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00006-of-00007.gguf   36,755,743,168 B
│   └── DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00007-of-00007.gguf   26,039,645,760 B
├── DeepSeek-V4.1-Flash-1214-DSpark.gguf                                8,506,279,680 B
├── mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf                             972,208,064 B
├── chat_template.jinja
├── metrics.json
├── examples.md
└── README.md
```

Total: the seven shards are the whole checkpoint; the pinned sizes above sum to
248,991,542,784 B (231.9 GiB).

### 5.1 Verify against the manifest

`config/model-manifest.json` is the pinned record: path, role, exact size and
SHA-256 for every GGUF. Sizes are checked on every start; hashes are checked
only when asked.

```sh
cd /opt/deepriver
python3 tools/preflight.py --model-root /models/deepseek-v4.1-flash-1214/IQ2_XXS \
  --hash-mode full --skip-compat
```

Expected: every file reports `sha256 matches the pinned revision`. This reads
every byte of the checkpoint (about 249 GB); run it on an idle machine. The fast
equivalent during normal use is the default size check plus
`--hash-mode sample`, which prints head/tail digests.

A size mismatch is a hard failure (`preflight` exit 3). Do not repack, merge or
convert the files: the loader validates the published layout, and the Engram
discovery expects a table-only shard.

---

## 6. Directory layout

```
/opt/deepriver/
├── start.sh  stop.sh
├── config/
│   ├── deepriver.env              reviewed defaults, full stack
│   ├── deepriver.validation.env   32K / safe / DSpark+vision off
│   └── model-manifest.json        pinned files, sizes, sha256
├── patches/0001..0025
├── scripts/                       bootstrap-deps, prepare-source, build,
│                                  build-watch, check-static, test-loader
├── tools/                         preflight, memory_budget, model_compat_check,
│                                  gguf_inspect, stats
├── bench/                         bench.py, bench.sh
├── benchmarks/                    campaign.py, data/
├── examples/                      curl scripts + opencode.json
├── tests/
├── vendor/gufo                    upstream checkout (submodule)
├── build/                         generated: src/, out/, BUILD-INFO
├── bin/gufo                       installed binary
├── deps/                          generated: sysroot, env.sh
├── cache/                         disk prompt cache (ignored)
├── logs/                          server logs (ignored)
├── run/                           pid + preflight report (ignored)
└── artifacts/                     recorded evidence (ignored)
```

---

## 7. Build

Three scripts, in order. Each is safe to rerun.

```sh
cd /opt/deepriver

# 1. Headers, isolated under deps/sysroot (no sudo, no system change)
scripts/bootstrap-deps.sh

# 2. vendor/gufo + patches/0001..0025 -> build/src (idempotent)
scripts/prepare-source.sh

# 3. configure, compile, install -> bin/gufo
scripts/build.sh
```

`scripts/build.sh` configures:

```
-DCMAKE_BUILD_TYPE=RelWithDebInfo
-DENGINE_ENABLE_HIP=ON
-DCMAKE_HIP_ARCHITECTURES=gfx1151
-DGUFO_EXTENSIONS=deepseek41flash
-DBUILD_TESTING=OFF
-DCMAKE_INSTALL_PREFIX=<project>
```

Optional knobs: `JOBS=16 scripts/build.sh`, `BUILD_TESTS=1 scripts/build.sh`,
`ROCM_PREFIX=/opt/rocm scripts/build.sh`.

If the machine is memory-tight or another workload is resident, use the guarded
wrapper instead of step 3:

```sh
scripts/build-watch.sh
```

It starts at two jobs under `nice 19`/`ionice idle` and raises to four only
while memory pressure stays low.

Expected result:

```
version     gufo 0.42.0-deepriver (adb90a3618869d27ec94d10908324d899527f7b2)
binary      bin/gufo, 455,238,424 bytes, 293 targets
arch        102 gfx1151 code-object strings
```

`build/BUILD-INFO` records the host, ROCm path, HIP arch, jobs and upstream
commit. Check the binary before going further:

```sh
bin/gufo --version
ldd bin/gufo | grep 'not found' || echo "no missing libraries"
strings bin/gufo | grep -c gfx1151
```

Static checks:

```sh
scripts/check-static.sh
```

---

## 8. Configure

Edit `config/deepriver.env`. The minimum set:

| Key | Set to |
| --- | --- |
| `MODEL_ROOT` | `/models/deepseek-v4.1-flash-1214/IQ2_XXS` |
| `MODEL_HOME` | `/models/deepseek-v4.1-flash-1214` |
| `DSPARK_MODEL` | `<MODEL_HOME>/DeepSeek-V4.1-Flash-1214-DSpark.gguf` |
| `MMPROJ_MODEL` | `<MODEL_HOME>/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` |
| `CACHE_DISK` | `/opt/deepriver/cache` |
| `SERVER_BINARY` | `/opt/deepriver/bin/gufo` |
| `LOG_DIR`, `RUN_DIR` | `/opt/deepriver/logs`, `/opt/deepriver/run` |

Quote values that contain spaces. The file is sourced by `start.sh` and parsed
(not executed) by the preflight, so keep paths absolute.

---

## 9. Choose a memory profile

| Profile | Host headroom | Cap | When |
| --- | ---: | ---: | --- |
| `safe` | max(16 GiB, 12% of RAM) | 32 GiB | shared machine, desktop in use |
| `balanced` | 8 GiB | 64 GiB | dedicated use, light desktop |
| `performance` | 6 GiB | 85 GiB | exclusive machine |
| `maximum` (default) | 4 GiB | none | full stack at the calculated maximum |

A cap is a ceiling, never an allocation: the resolved cache is the smaller of
the host room, the GTT room and the cap, computed from live memory at start.

Check what you will get before loading anything:

```sh
./start.sh --print-config
```

On the measured machine with the full stack (1M context, DSpark, vision) the
resolved cache is 95,907,853,231 B (89.3 GiB). On a machine with less free
memory, expect less and read the printed `limited by` field.

---

## 10. First start

```sh
./start.sh --dry-run     # every gate, nothing loaded
./start.sh --yes --wait  # load; waits for /ready up to LOAD_TIMEOUT (900 s)
```

Without `--yes` the script asks you to type `start`. The first start takes
92–102 s measured: the expert seed alone reads 88.96 GiB.

Expected log lines:

```
GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)
DeepSeek V4.1 Flash: 6 backbone shard(s), ... Engram ... (shard 3 of 7, 103.00 GiB, 144 B rows, read from disk)
expert seed (built-in V4.1 ranking): cached ... experts ... from ... GiB in ... s
event=load_completed ... context_tokens=1048576 ...
```

---

## 11. Health checks

```sh
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/ready
curl -sS  http://127.0.0.1:8091/v1/models | python3 -m json.tool
curl -sS  http://127.0.0.1:8091/props     | python3 -m json.tool
```

Expect `{"status":"ok"}`, `{"status":"ready","model":"blackriver-deepriver-flash-1214"}`,
one model entry with `context_length: 1048576`, and `/props` reporting
`default_generation_settings.n_ctx` 1048576 and `total_slots` 1.

Live metrics and host view:

```sh
tools/stats.py
tools/stats.py --watch 10
```

---

## 12. Smoke test

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"blackriver-deepriver-flash-1214",
       "messages":[{"role":"user","content":"What is the capital of France? Give only the city name."}],
       "temperature":0,"max_tokens":64}'
```

Expect a `choices[0].message.content` containing `Paris`, `finish_reason:
"stop"`, and a `usage` object with `prompt_tokens`, `completion_tokens`,
`cached_tokens`, `completion_tokens_per_second`, `draft_tokens` and
`draft_tokens_accepted`.

Then the rest of the surface:

```sh
python3 bench/bench.py --mode decode  --max-tokens 128 --runs 3
python3 bench/bench.py --mode cache   --prompt-tokens 4096
python3 bench/bench.py --mode tools
./stop.sh
```

A decode median in the high teens (no DSpark) or low thirties on code (DSpark)
means the stack is healthy. A first request much slower than the rest is the
expert cache settling; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

---

## 13. Stop

```sh
./stop.sh            # SIGTERM, waits, escalates only against the verified pid
./stop.sh --status   # is the tracked instance running?
```

Never `killall gufo` or `pkill -f gufo`: `stop.sh` validates the pid's start
time and command line before signalling and refuses anything that does not
match the recorded instance.

---

## 14. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| preflight exit 3, `missing …gguf` | wrong `MODEL_ROOT`, or the download is incomplete |
| preflight exit 3, `size … != pinned` | wrong revision, or a repacked file; re-download the pinned revision |
| preflight exit 3, `no shard holds the Engram table` | the IQ2_XXS directory is incomplete, or you pointed at the Q3_K release |
| preflight exit 3, `Engram shard … holds N tensors` | the file is a different build; discovery requires a table-only shard |
| preflight exit 4 | not enough memory for the profile: lower `CONTEXT`, use a smaller profile, or free memory |
| preflight exit 5 | `HOST:PORT` already in use |
| preflight exit 6 | ComfyUI/Ollama/llama-server or > 4 GiB foreign GTT; stop it or use `--allow-coexist` |
| preflight exit 7 | `bin/gufo` missing or unresolved libraries; rebuild, then `ldd bin/gufo` |
| `ICU/libwebp development files missing` | run `scripts/bootstrap-deps.sh` |
| CMake cannot find ROCm | `ROCM_PREFIX=/opt/rocm scripts/build.sh` |
| `cargo: no default toolchain` | run `rustup default stable`, or let `build.sh` pick one |
| build fails on `hipcc` | the ROCm clang path is wrong: check `/opt/rocm/llvm/bin/clang++` |
| server exits with a shard error | re-check sizes against `config/model-manifest.json` |
| `/ready` 503 for minutes | still loading; the seed reads 88.96 GiB |
| decode ~15 tok/s after a long prefill | the expert cache is settling; run 2 warm-up requests |
| `stop.sh` refuses to signal | the pid was reused; inspect the printed command line |

---

## 15. Rollback to V0.1

V0.1 is the same engine with only patch 0001: no BF16 drafter projection, no
wide-prefill retention, no Markov BF16 path, no Engram instrumentation and no
lazy vision upload. Its DSpark could not produce usable drafts on this
checkpoint (the baseline run recorded zero draft tokens), so the V0.1 column in
the benchmark tables is effectively autoregressive. V0.1 exists so a regression
can be isolated to the patch series rather than to the model.

The V0.1 reference material is checked in under `artifacts/v0.1/`: the binary,
`BUILD-INFO`, the runtime config, the preflight report, the server log, and
`metrics.txt` / `props.json` / `slots.json` / `stats-after.txt`.

To reproduce V0.1 from source:

```sh
cd /opt/deepriver
git checkout v0.1-baseline          # recorded commit 7f9f301; patches/ then holds 0001 only
git submodule update --init --recursive
scripts/prepare-source.sh
scripts/build.sh
bin/gufo --version                  # gufo 0.42.0-deepriver (adb90a3…)
```

The tag's own `patches/` directory contains only
`0001-loader-content-based-engram-discovery.patch`, so no files need moving.

Then run it. Its DSpark path is unusable on this checkpoint, so the honest
configuration is the conservative one:

```sh
./start.sh --yes --wait --config config/deepriver.validation.env
```

To return to the current build: check out the current branch or release tag
(`git checkout main`), then rerun `scripts/prepare-source.sh` and
`scripts/build.sh`. Nothing in `cache/`, `logs/` or `run/` needs cleaning
between the two, but the prompt cache is invalidated by the binary change, which
is the intended behaviour.
