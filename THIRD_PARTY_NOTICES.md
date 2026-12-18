# Third-party notices

This file lists the third-party components that DeepRiver actually uses,
links, vendors or builds on. `LICENSE` at the repository root covers
BlackRiver's own code only; it does not relicense the engine, the model, the
toolchain or any dependency.

No third-party component is redistributed by this repository: the engine
source is a git submodule, the model is downloaded separately, and ROCm and the
build dependencies are installed by the operator or unpacked into the local,
uncommitted `deps/sysroot`.

## Components used by the build

| Component | Relationship | Licence | Pin / version | Included here? |
| --- | --- | --- | --- | --- |
| Gufo | Inference engine: decoder, HIP kernels, expert streaming, DSpark, prompt cache, scheduler, tokenizer, HTTP server | MIT | `b4ffa663343bc76d565d554a91a4985e8fe005e7`, version 0.43.0 | Yes, as the `vendor/gufo` submodule; patched at build time |
| Gufo DeepSeek V4.1 Flash extension (`src/models/deepseek41flash`) | Adapted V4.1 engine, kernels, expert store, DSpark, vision and tools, already part of upstream Gufo | MIT | Gufo credits the extension at `235c69c58511f8053d11a1f8cf68f6b5d85c7060`, version 0.7.0 | Yes, inside `vendor/gufo`; this is the tree the DeepRiver patches modify |
| libosmos (mrsirg97-rgb) | Lossless safetensors→GGUF converter, vendored byte-for-byte; reference for native MXFP4/MXFP8 streaming techniques | MIT | `560f1de`, v0.31.0 | Yes: `tools/convert/ds4_lossless_gguf.py` with `tools/convert/NOTICE.md`; no engine code copied |
| franzmoca/ds41-gufo-extension | Secondary reference for DeepSeek V4.1 experiments | MIT | `1475651c776495cb5017b7adb26a0575f303a4aa`, version 0.7.0 | **No.** Not vendored, not checked out, not built. DeepRiver copies no code from it. |
| llama.cpp quantized GEMV/MMQ kernels | Adapted quantized matvec, dot-product and Q8_1 activation kernels | MIT | `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` | Yes, inside Gufo at `src/models/deepseek41flash/kernels/rocm/mmq/`; see its `VENDOR.md` |
| DS4 (antirez/ds4) | Adapted GGUF loader, tokenizer and resident weight upload in the Gufo extension | MIT | `84cc882352757baf628a1776badf7cc54d584e28` | Yes, inside Gufo; recorded in `src/models/deepseek41flash/UPSTREAM.md` |
| Qwen hipBLASLt GEMM heuristic | Adapted heuristic wrapper used by the BF16 vision projections | Apache-2.0 | Recorded in Gufo's notices and the Qwen source pin | Yes, inside Gufo; no Qwen code is added by DeepRiver |
| IndrasMirror DeepSeek V4.1 expert ranking | Built-in expert-cache ranking table derived from `rank-1017-v4.bin` | MIT | `19b895bbb41e2d9880ed5f10a6aa3bb19852fc39` | Yes, inside Gufo (`runtime/expert_rank.inc`) |
| DeepSeek V4.1 Flash model | Architecture, weights, tokenizer, chat template, DSpark drafter and DSML tool syntax | MIT according to the model repository's `LICENSE` and GGUF `general.license=mit` | `deepseek41`, 40 layers, 1,048,576-token native context | **No.** Not distributed in this repository; not covered by its licence |
| AtomicChat GGUF quantization | IQ2_XXS backbone plus IQ4_NL Engram, 7 shards, 232 GiB (249 GB) on disk | Same model-repository terms; AtomicChat publishes the quantized artifact | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, revision `253fc5128d161f8824a2f3a52f7335dfdf71685f` | **No.** Downloaded separately at the pinned revision; never modified or requantized |
| ROCm / HIP | Linked runtime (`libamdhip64`, `libhsa-runtime64`) | MIT | ROCm/HIP 7.15.26333-0000000 on the reference machine | No, system `/opt/rocm` |
| hipBLAS, hipBLASLt, rocBLAS, rocSOLVER | Linked math libraries | MIT | Supplied with ROCm 7.15 on the reference machine | No, system `/opt/rocm` |
| ROCm support libraries | ROCTx, rocprofiler-register, amd_comgr, rocroller, rocm_kpack, origami, linked transitively by the HIP runtime | MIT | Supplied with ROCm 7.15 on the reference machine | No, system `/opt/rocm` |
| hipCUB, rocPRIM, rocWMMA, Composable Kernel | Headers and adapted short-attention arithmetic compiled into kernels | BSD-3-Clause (hipCUB); MIT (rocPRIM, rocWMMA, Composable Kernel) | Supplied with the ROCm toolchain | Headers/adapted arithmetic only, via Gufo |
| AMD clang / LLVM | HIP and host build toolchain | Apache-2.0 WITH LLVM-exception | AMD clang 23.0.0git (rocm/llvm-project `8f497e0`) | No, build tool only |
| ICU | Unicode normalization and tokenization; linked as `libicuuc`, `libicui18n`, `libicudata` | Unicode-3.0 | ICU 78 (`libicu78`) | No, build sysroot and system runtime |
| libwebp | WebP decoding; statically linked (`libwebp.a`) | BSD-3-Clause | libwebp 1.6.0 (`libwebp7`) | No, build sysroot |
| libopus | Ogg Opus audio decoding; statically linked (`libopus.a`) | BSD-3-Clause | libopus 1.6.1 | No, build sysroot |
| zlib | Compression, linked transitively through ROCm's bundled sysdeps (`librocm_sysdeps_z`) | Zlib | Version supplied by ROCm; exact version not recorded here | No, inside the ROCm distribution |
| Other ROCm sysdeps | zstd, liblzma, bzip2, libelf, libdrm, libnuma, linked transitively by ROCm | Per component; see the ROCm distribution notices | Supplied with ROCm 7.15 | No |
| Rust crates | Statically linked HTTP, TLS, image, audio, hashing and CLI support | MIT OR Apache-2.0, with Apache-2.0 OR ISC OR MIT for rustls; MPL-2.0 for Symphonia; see the inventory | `vendor/gufo/Cargo.lock` | Compiled into the binary; texts in `vendor/gufo/licenses/rust.txt` |
| GNU C/C++ runtime | System runtime libraries (`libstdc++`, `libgcc`) | GPL-3.0-or-later WITH GCC-exception-3.1; LGPL-2.1-or-later | Host distribution | No |
| LLVM OpenMP runtime | `libgomp` as supplied by the ROCm LLVM toolchain | Apache-2.0 WITH LLVM-exception, per the ROCm distribution | ROCm 7.15 | No, inside the ROCm distribution |

The complete Gufo inventory, including crates and components not used by the
`deepseek41flash` build, is `vendor/gufo/THIRD_PARTY_NOTICES.md`, with licence
texts in `vendor/gufo/licenses/` and an installed copy under
`share/licenses/gufo/`. That inventory is authoritative for the engine's own
attribution; this file records what the DeepRiver build actually selects and
links.

`ldd bin/gufo` on the reference machine resolves `libhipblas`, `librocblas`,
`libhipblaslt`, `librocsolver`, `libamdhip64`, `libicuuc`, `libicui18n`,
`libicudata`, `libgomp` and ROCm's bundled sysdeps. libwebp and libopus are
statically linked and therefore do not appear in `ldd`.

## Components present in Gufo but not built here

`scripts/build.sh` configures `-DGUFO_EXTENSIONS=deepseek41flash`. The
following Gufo extensions and optional components are not part of this build:
Loom / hrx-system, Inkling 2, the NPU (mlir-aie) path, H3, Qwen Image and the
other model families. FFmpeg is not linked: `scripts/bootstrap-deps.sh` only
adds the FFmpeg development packages when `DEEPRIVER_EXTRA_DEPS=1` is set, and
the measured binary has no `libav*` dependency. Do not infer a licence
obligation for a component that this build does not compile or link.

## Inspiration only: StrixFold and TensorFold

StrixFold and TensorFold are credited as inspiration for systems techniques
considered in this project: BF16/FP16 dense weights with FP32 accumulation,
prompt checkpoints, direct or asynchronous I/O, prefill splitting, L2 prefetch
and adaptive drafting.

**No code was copied from StrixFold or TensorFold.** A repository-wide search
finds them only in the credits section of `README.md`; no source file, patch,
build file or script references them. Techniques that were not adopted are not
described as adopted. If a future change does copy code, it must record the
source, commit and licence here before merge.

## BlackRiver's own code

`LICENSE` (MIT, copyright 2026 BlackRiver) covers the patch series in
`patches/`, the launcher and preflight tooling, the benchmark harness, the
validation scripts and the documentation in this repository. It does not cover
the vendored engine, the model, the quantization, ROCm, the build toolchain or
any dependency listed above.

The files added by patch 0002, `runtime/shard_layout.h` and
`runtime/shard_layout.cpp`, plus `tests/shard_layout_test.cpp`, are BlackRiver
work and contain no copied third-party code. The new tests/probes registered in
patch 0001/0003 (`tests/native_gemv_test.cpp`, `tests/expert_verify_bench_test.cpp`,
`tests/mmq_typed_test.cpp`, `tools/probe/gemv_bench.cpp`) are also BlackRiver
work.

## MIT licence text: Gufo

Gufo's root licence is the MIT licence, reproduced here for reference. The
authoritative copy is `vendor/gufo/LICENSE`.

```
MIT License

Copyright (c) 2026 gufo contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Model licence

The model files are not in this repository and are not covered by its MIT
licence. The model repository includes its own `LICENSE`, and the GGUF metadata
records `general.license=mit`. Read that licence before redistributing the
weights, the drafter or the vision projector. DeepRiver claims no authorship
of the model architecture, the weights, the HIP kernels or the DSpark
algorithm.
