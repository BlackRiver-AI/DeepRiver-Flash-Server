# Contributing

DeepRiver is a small product layer around a pinned upstream engine. Changes are
welcome when they are reproducible, measured and attributable. This document
describes the build, the validation ladder, the report requirements and the
patch workflow.

By contributing you agree that your work is licensed under the repository's
MIT licence (see `LICENSE`) and that you will not add code with a different
licence without recording it in `THIRD_PARTY_NOTICES.md`.

## 1. Ground rules

- The engine is upstream Gufo at the commit in `vendor/UPSTREAM`. Do not
  reimplement inference kernels in this repository.
- `vendor/gufo` is read-only. Never edit it in place.
- `build/src` is generated. `scripts/prepare-source.sh` is the only supported
  way to create it. Never edit `build/src` directly.
- Do not commit model files, build products, logs, caches, benchmark binaries
  or anything under `artifacts/`, `build/`, `bin/`, `deps/`, `logs/`, `run/` or
  `cache/`.
- Do not lower model quality to gain speed. No expert pruning, merging,
  skipping or requantization, and no lower-precision Engram table.
- Every performance claim needs a report and a benchmark record. Unmeasured is
  written as "not measured yet".

## 2. Build

Prerequisites are recorded in `docs/BUILD.md`: ROCm/HIP 7.15.26333-0000000 with
AMD clang 23.0.0git, CMake, Ninja, Rust with cargo, and the project-local
ICU/libwebp/opus sysroot prepared by `scripts/bootstrap-deps.sh`.

```sh
cd /opt/deepriver

scripts/bootstrap-deps.sh      # project-local sysroot, no sudo
scripts/prepare-source.sh      # vendor/gufo + patches -> build/src
scripts/build.sh               # gfx1151 RelWithDebInfo -> bin/gufo
```

`scripts/build.sh` runs a configure, a build and an install. It records
`build/BUILD-INFO` with the upstream commit, HIP architecture and binary
identity. It never loads a model and never touches the GPU. Set `JOBS` to
change parallelism or `BUILD_TESTS=1` to build the CPU test binaries.

Check the build before doing anything else:

```sh
bin/gufo --version
# gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)
```

## 3. Validation ladder

Run the ladder in order. A stage that fails stops the ladder; do not skip
ahead. The full stage descriptions are in `docs/VALIDATION.md`.

### Phase A: static, no model load

```sh
scripts/check-static.sh
./start.sh --dry-run
```

`scripts/check-static.sh` runs the tool tests, the loader discovery tests, the
checkpoint compatibility check and the memory-budget calculation. `--dry-run`
adds the preflight gates (files, layout, port, foreign GPU workloads, binary
and shared libraries) without launching anything.

### Phase B: runtime, one stage at a time

Use `config/deepriver.validation.env` for the first runtime pass (32K context,
safe 32 GiB cache, DSpark and vision off). The default configuration is the
full stack (1,048,576-token context, DSpark, vision, calculated maximum
cache).

1. Loader-only probe (`load_probe`, no GPU).
2. Full-stack load and `GET /ready`.
3. Ordinary autoregressive generation.
4. Determinism, reasoning and tokenizer checks.
5. Expert streaming and cache behaviour.
6. DSpark on, greedy equality with DSpark off.
7. Prompt caching.
8. Native tool calls.
9. Vision.
10. Long context at the native maximum.
11. Performance measurement.

Do not report tokens/s before stage 11, and never from a single run. Do not
claim a capability is validated because it was configured; it is validated
only when the stage passed with recorded evidence.

## 4. Reports and benchmark records

Every optimisation, including a small one, needs two artifacts:

1. A technical report under `reports/`. Recommended path:
   `reports/<version>/<short-topic>.md`. The report must state the problem, the
   change, the exact commands, the before/after measurements, the conditions
   (context, cache state, DSpark on/off, acceptance, hit rate), the known
   limitations and the evidence paths.
2. A benchmark record under `benchmarks/data/`. Use the campaign harness so
   the record carries its own provenance:

```sh
python3 benchmarks/campaign.py --tag <tag> --out benchmarks/data
```

The harness writes one JSON record per measurement plus `index.csv`. Do not
hand-edit measured values. If you need a different workload, add it to the
harness in a separate change and describe it in the report.

A report without a benchmark record, or a benchmark record without a report,
is incomplete. Both are reviewed before a performance claim enters
`CHANGELOG.md` or `PROJECT_STATUS.md`.

## 5. Patch-series workflow

The patch series is how engine changes are carried. Keep each patch focused and
ordered; the series is applied with `patch -p1` in filename order.

1. Copy the pinned tree to a scratch directory outside the repository:

   ```sh
   scratch="$(mktemp -d)"
   rsync -a --exclude .git vendor/gufo/ "$scratch/a/"
   cp -a "$scratch/a" "$scratch/b"
   ```

2. Make the change in `$scratch/b`, never in `build/src` and never in
   `vendor/gufo`.
3. Build and test the change from the scratch tree, following
   `docs/BUILD.md`. Run the relevant static and runtime stages.
4. Generate a patch with the same shape as the existing series:

   ```sh
   cd "$scratch"
   diff -ruN a b > /opt/deepriver/patches/000N-short-description.patch
   ```

   Use the next free number. Do not renumber or rewrite existing patches in the
   same change unless the change is specifically a series rebase.
5. Recreate the build tree from scratch and confirm every patch applies with
   no rejects:

   ```sh
   cd /opt/deepriver
   scripts/prepare-source.sh
   find build/src -name '*.rej' -print
   scripts/check-static.sh
   scripts/build.sh
   ```

   `prepare-source.sh` refuses to run when `vendor/gufo` is not at the commit
   recorded in `vendor/UPSTREAM`, and it writes
   `build/src/.deepriver-source.json` with the commit and patch hashes.

6. Add the patch hash to a SHA256SUMS file at the root of `patches/` if one
   exists; the `patch-series` workflow verifies it. If a patched-tree hash list
   (a patched-tree.sha256 file at the root of `patches/`) is present, update it
   as well.

A patch that does not apply cleanly to the pinned tree in a fresh checkout is
not mergeable, even if it works in your working tree.

## 6. Code style

### C++ and HIP

- C++20, four-space indentation, no tabs.
- Follow the style of the file you edit and the vendored
  `vendor/gufo/.clang-format` where it applies.
- Prefer `std::` facilities and explicit integer widths in engine code.
- Comments explain why a choice is made, especially where a summation order,
  memory bound or lifetime rule matters. Do not restate the code.
- A kernel change must preserve output. For speculation changes, prove greedy
  byte equality against the same binary with speculation disabled.

### Python

- Python 3 standard library only for `bench/`, `benchmarks/`, `tools/` and
  `tests/`. Do not add a dependency for a benchmark helper.
- Four-space indentation, type hints where they clarify an interface, no
  network calls to third parties.
- Harnesses must record provenance and must refuse to invent a number when a
  counter is absent.

### Shell

- `set -Eeuo pipefail`, quoted expansions, explicit error messages.
- No `killall`, `pkill` or process-group kills. `stop.sh` already validates
  PID, start time and binary before signalling; keep that property.
- Scripts that create state must be idempotent and must not touch anything
  outside the repository.

### Documentation

- English, precise, no marketing language, no emojis.
- Use `/opt/deepriver` in examples. Do not commit personal paths, hostnames,
  usernames, tokens or private model locations.
- Link to measured evidence instead of repeating a number in several places.

## 7. Commit messages

Use an imperative subject line of at most 72 characters, then a blank line and
a body that explains what changed, why, and what evidence supports it.

```
Support BF16 DSpark grouped attention output projection

The drafter's grouped output projection had no batched BF16 path, so each
token group launched its own matmul. Add a kernel that reads each weight row
once for the drafted token batch while preserving the single-token summation
order.

Evidence: reports/0002-dspark-bf16-grouped.md,
benchmarks/data/20261215-030013-v0.2-dspark-on.json.
Greedy output is byte-identical to the no-speculation run.
```

Rules:

- One logical change per commit. A patch and its report belong together.
- Reference the report and benchmark record in the body.
- Do not write "faster" without the measurement and its conditions.
- Do not mix a series rebase with a behavioural change.

## 8. Submitting a benchmark

1. Start the server from a clean build and record `build/BUILD-INFO`.
2. Use the protocol in `docs/BENCHMARKS.md`: temperature 0, two warm-up runs
   discarded, six measured runs, unique prompts for prefill, explicit cache
   state.
3. Run `python3 benchmarks/campaign.py --tag <tag> --out benchmarks/data`.
4. Add the JSON record and `index.csv` change to the pull request. Attach the
   same JSON to the performance report issue if you are reporting a result
   without a code change.
5. State the workload, prompt tokens, generated tokens, cache state, warm or
   cold condition, DSpark state, acceptance and median tok/s. Include min and
   max, not only the best run.

Benchmarks run on other hardware are welcome, but they must name the hardware
and the ROCm version and must not be compared directly with the reference
machine's figures without saying so.

## 9. Honesty rules for performance claims

- Every number comes from a recorded measurement, not an estimate or an
  extrapolation from a shorter run.
- Always state the conditions: context, sessions, memory profile, expert-cache
  size, cache state, DSpark on/off, acceptance rate and build.
- Warm and cold results are different results. Do not present a warm number as
  a cold one.
- Medians with min and max, never a single best run.
- Speculation changes sampled output. Greedy equality does not prove
  distributional equivalence; say so.
- A 1,048,576-token context that is accepted is not a validated 1,048,576-token
  retrieval capability.
- If a counter does not exist, write "not measured yet" and, if useful, file a
  separate change to add the counter.

## 10. Licensing and attribution

- New code in this repository is MIT, copyright BlackRiver.
- Changes to vendored Gufo code stay under Gufo's MIT licence and must preserve
  its notices.
- Do not copy code from StrixFold, TensorFold, llama.cpp forks or any other
  project without recording the source, commit and licence in
  `THIRD_PARTY_NOTICES.md`. Inspiration alone does not require attribution, but
  it must not be described as adopted code.
- Model weights are not part of this repository and are not covered by its
  licence.
