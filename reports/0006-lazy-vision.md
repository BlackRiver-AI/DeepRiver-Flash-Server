# 0006 — Lazy vision upload

## 1. Summary

The DeepSeek V4.1 Flash vision sidecar is a 972,208,064 B BF16 tower that becomes
970,985,472 B resident. V0.1 hashed and uploaded it at load, so every text-only
session paid 1,854–2,045 ms of identity hashing, ~110 ms of upload and **927 MiB
of device memory** that the expert cache could not use. The patch removes the
load-time upload and performs it under `std::call_once` from the first image
prompt. Text-only loads no longer print `event=vision_prepared`; the measured
gain is the residency, not a throughput number.

## 2. Problem statement

Vision is optional and rarely used on this deployment: the serving contract is a
1M-token text context with tool calling, and image prompts are the exception. The
engine nevertheless treated the vision tower as part of every load:

- `PrepareVision` called `encoder.identity()` (a SHA-256 over 927 MiB) and
  `encoder.Upload()` unconditionally when `--mmproj` was passed;
- the upload allocated 970,985,472 B of device memory that then stayed resident
  for the life of the process;
- the expert cache is sized from the memory left after the dense weights, the
  drafter, the KV cache, the prefill workspaces and the tower, so the tower's
  927 MiB was permanently subtracted from the streamed expert cache.

On a machine where the expert cache is 89.3 GiB out of 128 GB of unified memory,
927 MiB is ~1 % of the cache, but it is 927 MiB that a text-only workload never
touches.

## 3. Original implementation

`runner.cpp`, before the patch:

```c
// Hashes and uploads the sidecar at load, so the first image request pays
// neither.
void PrepareVision(vision::Encoder& encoder) {
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;
  const auto started = Clock::now();
  (void)encoder.identity();
  const auto hashed = Clock::now();
  try {
    encoder.Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the DeepSeek V4.1 vision sidecar: ") +
        e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0;
  std::size_t heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  server::Logger::Info(
      "loader", "event=vision_prepared resident_bytes=" +
                    std::to_string(encoder.ResidentBytes()) + " identity_ms=" +
                    std::to_string(Milliseconds(hashed - started).count()) +
                    " upload_ms=" +
                    std::to_string(Milliseconds(uploaded - hashed).count()) +
                    " device_heap_free_bytes=" + std::to_string(heap_free) +
                    " " + server::Logger::MemoryStatus());
}
```

called from `CreateDeepSeekTextRunner`:

```c
      PrepareVision(*vision);
```

## 4. Evidence of the bottleneck

Every pre-patch load prints the line. From `artifacts/v0.1/deepriver-baseline.log`
line 12:

```
2026-12-14 23:57:52 [INFO] [loader] event=vision_prepared resident_bytes=970985472 identity_ms=1854.253800 upload_ms=109.735119 device_heap_free_bytes=103840382976 rss_mib=1777 host_available_mib=102645
```

The same line appears in every V0.2 log before this patch:

| log | `identity_ms` | `upload_ms` | `device_heap_free_bytes` |
| --- | --- | --- | --- |
| `logs/deepriver-20261215-020741.log` | 2044.990836 | 110.451313 | 103840382976 |
| `logs/deepriver-20261215-021722.log` | 1995.888708 | 110.599626 | 103840382976 |
| `logs/deepriver-20261215-022312.log` | 1982.829091 | 110.481604 | 103840382976 |
| `logs/deepriver-20261215-022705.log` | 2035.240953 | 112.009074 | 112606457856 |
| `logs/deepriver-20261215-023407.log` | 1986.626775 | 112.006139 | 103888617472 |
| `logs/deepriver-20261215-023810.log` | 1971.245062 | 111.282975 | 103888617472 |
| `logs/deepriver-20261215-024104.log` | 1997.029661 | 110.651225 | 103888617472 |

`resident_bytes=970985472` in every one. The preflight budget records the same
allocation as `"label": "vision projector + scratch", "gib": 1.4054222106933594`
in `artifacts/v0.1/preflight.json`.

After the patch the line is gone. `logs/deepriver-20261215-024523.log` is a load
of the same binary with `--mmproj` (the image prompts in it could not be served
otherwise), followed by image prompts, and the log contains no
`vision_prepared` line at all:

```
2026-12-15 02:45:23 [INFO] [ds41] GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)
...
2026-12-15 02:45:34 [INFO] [ds41] DSpark drafter ...: 8.05 GiB resident
2026-12-15 02:45:34 [INFO] [cache] deepseek41 prompt-cache share per session: 1192738594 bytes ...
2026-12-15 02:45:35 [INFO] [cache] schema=component-cache-v1 event=expert_cache_grant cached_bytes=0 available_bytes=101373218816 headroom_bytes=2147483648 prompt_cache_budget_bytes=4294967296 prompt_cache_committed_bytes=3802267648 prompt_cache_pending_bytes=0 grant_bytes=99225735168
```

The image prompts in that run succeed without a load-time upload. Request `r3` is
the first vision-harness request (a 64×64 image expanded to 225 prompt tokens):

```
2026-12-15 02:47:33 [INFO] [http] request=r3 event=completed method=POST path=/v1/chat/completions status=200 duration_ms=18584.6 outcome=completed prompt_tokens=225 prefill_tokens=225 generated_tokens=128 finish=length cache=miss cached_tokens=0 cache_restore_ms=0.0 queue_depth=1 resident_at_admission=1 queue_ms=7399.0 shared_prefix_wait_ms=0.0 ttft_ms=10011.4 prefill_tps=86.5 decode_tps=15.0 batch_width=1 plan=serial-c1 draft_accepted=40 draft_proposed=62 draft_rounds=28 ... acceptance_pct=64.5 ...
```

`r4` and `r5` repeat it from the RAM prompt cache (`duration_ms=6795.7`,
`6142.7`); those three durations match the three `total_s` values in
`artifacts/v0.2-vision.json` (18.585923621008988, 6.797647868996137,
6.14401929100859).

## 5. Root-cause analysis

**Why it was at load.** The comment stated the intent: "so the first image request
pays neither". That is a latency argument, and it is true — the first image
request would otherwise pay 1.85 s of hashing plus 0.11 s of upload. It is also
the wrong trade for this deployment: the cost is paid *once per process* by
either choice, while the 927 MiB is given up *for the whole process* by the
eager choice. With a 1M-token text workload and occasional images, eager upload
trades a permanent residency cost for a one-time latency saving that affects at
most one request.

**Why the hash is expensive.** `Encoder::identity()` is a SHA-256 over the entire
972 MB file, computed once per process under its own `std::call_once`. The patch
does not make hashing cheaper, it defers it: after the patch the first explicit
call is the one inside `ExpandImages`, on the first image prompt.

**The encoder was already partially lazy.** `Encoder::Encode` calls
`impl_->Upload()`, and `Impl::Upload` starts with `if (uploaded) return;`. So even
without this patch the first image would eventually have uploaded the tower. What
the patch changes is (a) the load no longer uploads it at all, and (b)
`EnsureVisionUploaded` runs *before* prompt expansion rather than at the first
`Encode`, so the upload is never on the expansion path's critical section. The
memory is reclaimed by (a); (b) is an ordering guarantee.

**Why deferral is safe.** `PrepareImagePrompt` is the only entry point that needs
the encoder, and it runs before prompt expansion:

```c
  [[nodiscard]] std::optional<TextPreparedPrompt> PrepareImagePrompt(
      const ChatRequest& request) const {
    EnsureVisionUploaded();
```

so the tower is always fully uploaded before any image token is expanded. A
text-only request never reaches this function, which is precisely the path that
no longer allocates.

**Why `std::call_once` rather than a `bool`.** The server currently runs
`--sessions 1`, but the runner object is shared and the const method is callable
from any request; `std::once_flag` gives the guarantee without relying on the
scheduler. It also propagates an exception from `Upload()` to the first caller
and allows a retry on a later request, which a plain bool would not.

## 6. Technical solution

```c
  // Vision is opt-in and paid for only by an image request. Keeping the
  // 0.93 GiB tower out of the load (and out of the expert-cache budget) is
  // worth one upload the first time a picture arrives.
  void EnsureVisionUploaded() const {
    if (vision_)
      std::call_once(vision_upload_, [this] { vision_->Upload(); });
  }
```

```c
  [[nodiscard]] std::optional<TextPreparedPrompt> PrepareImagePrompt(
      const ChatRequest& request) const {
    EnsureVisionUploaded();
```

The member:

```c
  mutable std::once_flag vision_upload_;
```

and the load path loses the call:

```c
-      PrepareVision(*vision);
+      // The BF16 tower is uploaded on the first image prompt, not here:
+      // text-only sessions keep its 0.93 GiB available to the expert cache.
```

`PrepareVision` itself is deleted. Its explicit `encoder.identity()` call goes
with it; the identity is still computed, lazily, from `ExpandImages`. Its
`event=vision_prepared` log line goes too, which is why section 13 lists the loss
of observability as a limitation.

Alternatives rejected:

- **Keep the eager upload but give the tower back to the cache when idle.**
  Rejected: the tower would have to be re-uploaded after every eviction, and the
  eviction policy is the expert cache's, not the vision path's. The observed
  upload is only ~110 ms, but the hash is 1.85 s and would repeat.
- **Upload on the first request that *could* contain an image (content sniffing
  of the request body).** Rejected: it reintroduces a heuristic in the request
  path for a 110 ms saving, and the request body is already parsed by the time
  the runner sees it.
- **Map the tower from disk on demand instead of uploading.** Rejected: it is
  BF16 weights consumed by HIP kernels on the device; a host mapping would mean
  per-tensor uploads on every image.
- **Drop the identity hash.** Rejected: it is the cache/identity key, and
  silently accepting a mismatched sidecar is worse than a slower first image.

## 7. Implemented changes

| File | Function | Change |
| --- | --- | --- |
| `runner.cpp` | `DeepSeekTextRunner` | adds `void EnsureVisionUploaded() const` and `mutable std::once_flag vision_upload_` |
| `runner.cpp` | `DeepSeekTextRunner::PrepareImagePrompt` | calls `EnsureVisionUploaded()` before expansion |
| `runner.cpp` | `PrepareVision` | removed (and its forward declaration with it) |
| `runner.cpp` | `CreateDeepSeekTextRunner` | no longer calls `PrepareVision(*vision)`; comment records why |

No other file changes: the encoder, its `Upload()`, `identity()` and
`ResidentBytes()` are untouched upstream code.

## 8. Numerical correctness considerations

- The tower's contents do not change; only *when* they are uploaded. Weights are
  uploaded once, before the first use, by `std::call_once`.
- The ordering guarantee is the important one: `EnsureVisionUploaded()` is the
  first statement of `PrepareImagePrompt`, before `ExpandImages`, so the
  expansion never observes a partially uploaded tower. There is no path that
  expands an image with `vision_` non-null and an upload not yet performed.
- A failed upload throws from inside `call_once`; the `once_flag` is left
  un-triggered so a later request may retry, and the caller sees the exception
  rather than an empty encoder. The previous code threw at load instead.
- `vision_` may be null (no `--mmproj`); `EnsureVisionUploaded` returns without
  touching the flag, and `PrepareImagePrompt` then fails on expansion exactly as
  before.
- What could break: a concurrent first-image race is handled by `call_once`, but
  a *timeout* on the first image now includes the upload (measured ~110 ms) and
  the hash (measured 1.85–2.05 s). A client with a very short first-token
  deadline could now fail where it previously succeeded. No such client was
  tested.

## 9. Regression tests performed

- **Text-only load.** V0.2 loads without `--mmproj`-specific work: no
  `vision_prepared` line, `load_completed` unchanged, and the subsequent
  campaigns (all text) produce the numbers in the index.
- **Image prompt.** Three requests against a synthetic 64×64 image
  (`artifacts/v0.2-vision.json`) complete with `status=200`, 225 prompt tokens
  expanded from the image and 128 generated tokens. Because
  `EnsureVisionUploaded` is the only caller of `Upload()` in the tree, a
  successful image prompt implies the upload ran; the engine no longer logs it,
  so the upload's duration in this configuration is **not measured**.
- **Correctness of the text path.** Greedy equality against no-speculation on a
  binary containing this patch (0002, section 9).
- **Not tested.** An image request that arrives while another request is being
  served (`--sessions 1` prevents it), and a failing upload followed by a retry.

## 10. Benchmark methodology

This patch is measured by (a) presence/absence of a log line with three numbers
in it, and (b) the vision harness's wall-clock per request. There is no
throughput campaign attached: the expected effect on text throughput is the
927 MiB of additional expert-cache residency, which is *not* isolable from these
runs because the grant is computed from live `hipMemGetInfo` and varies by
several GiB between consecutive starts (`grant_bytes` spans 97.9–99.2 GB across
the DSpark runs around this patch). Claiming a decode-rate gain from 0006 would
therefore be unfounded.

## 11. Before/after measurements

| quantity | before | after | source |
| --- | --- | --- | --- |
| `event=vision_prepared` at load | present | absent | logs quoted above |
| resident tower at load | 970,985,472 B | 0 B | `resident_bytes=` field |
| identity hash at load | 1,854–2,045 ms | 0 | `identity_ms=` |
| upload at load | 109.7–112.4 ms | 0 | `upload_ms=` |
| device memory held by the tower after a text-only load | 927 MiB | 0 | `resident_bytes` |
| first image request | no extra cost | + hash + upload (not measured in this configuration) | — |
| text decode rate attributable to 0006 | not measured | not measured | grant variance |

## 12. Raw supporting evidence

- `artifacts/v0.1/deepriver-baseline.log` line 12 — the baseline `vision_prepared`
  line.
- `logs/deepriver-20261215-02*.log` lines 11–12 — seven more, tabulated above.
- `logs/deepriver-20261215-024523.log` — a post-patch load with `--mmproj` and no
  `vision_prepared`, followed by three image requests (`r3`, `r4`, `r5`).
- `artifacts/v0.2-vision.json` — the three runs, `total_s` 18.585923621008988,
  6.797647868996137, 6.14401929100859, each with an empty `text` field.
- `artifacts/v0.1/preflight.json` — `"vision projector + scratch"`,
  `"gib": 1.4054222106933594`.
- `runner.cpp` — `EnsureVisionUploaded`, `PrepareImagePrompt`,
  `CreateDeepSeekTextRunner`.
- `patches/0006-lazy-vision-upload.patch`.

## 13. Known limitations

- The patch removes the only log line that reported the upload. There is now no
  direct evidence in a log that the lazy upload happened or how long it took;
  this report infers it from a successful image prompt. Adding a log inside the
  `call_once` would restore observability and is listed as an opportunity.
- The launcher's budget still reserves the tower: `tools/memory_budget.py`
  counts `vision_gib = 1.4054222106933594` whenever `--mmproj` is passed, so the
  *estimate* printed before launch is unchanged even though the runtime no longer
  allocates it at load. Only the live `expert_cache_grant` sees the difference.
- Vision is verified only with a synthetic 64×64 image; the `text` field of all
  three runs is empty, so the response content was not asserted by the harness.
- The first image request now carries the hash and upload on its critical path.
  That latency is not measured with the patch in place.
- Image quality, multi-image prompts and large images are not measured.

## 14. Remaining opportunities

- Log `event=vision_uploaded resident_bytes=… identity_ms=… upload_ms=…` from
  inside the `call_once` so the deferred cost is measurable.
- Teach `memory_budget.py` that vision is deferred, so the preflight estimate and
  the runtime grant agree; today the estimate is 1.41 GiB pessimistic for a
  text-only run.
- Consider deferring the *hash* separately: upload could happen on the first
  image and the identity hash only when a cache key is needed.
- Measure text decode with and without `--mmproj` on an otherwise identical
  configuration (several starts each) to see whether the 927 MiB is worth a
  measurable fraction of a token per second.

## 15. Related commit and patch

- Commit `c642c4f016276c75f7a111957f6e8db0b3fee218`
  (`Upload the vision tower on first image request`).
- Patch `patches/0006-lazy-vision-upload.patch`.
- Upstream base: Gufo `adb90a3618869d27ec94d10908324d899527f7b2`.
