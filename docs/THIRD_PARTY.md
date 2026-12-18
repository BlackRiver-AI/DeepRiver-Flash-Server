# Third-party notices

DeepRiver is MIT-licensed (see `LICENSE`). It vendors and links other work; the
licenses below are those of the respective projects and are preserved in the
vendored trees.

| Component | Where | License | Notes |
| --- | --- | --- | --- |
| Gufo | `vendor/gufo` | MIT (`vendor/gufo/LICENSE`) | pinned at `b4ffa66`, version 0.43.0 |
| ds41-gufo-extension | reference only, not vendored | MIT | `franzmoca/ds41-gufo-extension` @ `1475651`, version 0.7.0 |
| libosmos converter | `tools/convert` | MIT (`tools/convert/NOTICE.md`) | v0.31.0, commit `560f1de`; converter only |
| llama.cpp quantized GEMV/MMQ | `vendor/gufo/src/models/deepseek41flash/kernels/rocm/mmq` | MIT | vendored inside Gufo, see its `VENDOR.md` |
| DeepSeek V4.1 Flash 1214 weights | local model directory | MIT (`LICENSE` in the model root, `general.license=mit`) | AtomicChat `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, revision `253fc512…` |
| ICU | system / build sysroot | Unicode License | not redistributed |
| libwebp | system / build sysroot | BSD-3-Clause | not redistributed |
| ROCm / HIP / hipBLAS / rocBLAS | system `/opt/rocm` | MIT / NCSA | not redistributed |
| Rust crates | built into the binary | per-crate | see `vendor/gufo/Cargo.lock` and `THIRD_PARTY_NOTICES.md` |

The DeepRiver patches add files derived from no third-party code:
`runtime/shard_layout.{h,cpp}`, `tests/shard_layout_test.cpp`,
`tests/native_gemv_test.cpp`, `tests/expert_verify_bench_test.cpp` and
`tools/probe/gemv_bench.cpp`.

No upstream project, model repository or package has been published, mirrored or
modified outside this directory. The model files are used in place and are
treated as immutable.
