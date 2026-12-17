# Patch 0027 handoff: sub-expert wave readiness race

Date: 2026-12-17. Release: v0.4.1.

## Symptom

Intermittent requests across Flash, High, Native and Turbo aborted with
`failed to stage experts or run overlapped work`, followed by
`DeepSeek DSpark decode failed: DSpark verification failed` or
`DeepSeek prefill failed: ROCm evaluation failed`. The same requests succeeded
on retry; the checkpoint and cache state were not corrupted.

## Root cause

Patch 0025's sub-expert wave loop in
`src/models/deepseek41flash/runtime/v41_decode.cpp` polled each missing
expert's piece readiness, then checked `ds41_expert_store_demand_done()`
(which reads the phase's remaining-task counter). If no piece was ready in the
scan but the last read task finished before the `DemandDone()` load, the loop
saw `done && !progressed` and returned false even though the phase was complete
and the readiness bit had been published. `Store::RunPhase` then reported the
staging failure and aborted the evaluation. This was a check/complete ordering
race, not a disk or HIP error: no buffered reads or HIP failures were recorded.

## Fix

Patch `0027-fix-wave-readiness-race.patch` rescans the unlaunched experts'
piece readiness after `DemandDone()` returns true. If any gate+up or down piece
became ready, the loop continues and launches it; it returns false only when
the phase is complete and a post-completion rescan finds no ready work.

## Reproduction and validation

- Pre-fix binary, Flash profile, 32K context, 60 GB expert cache: request 2
  failed at layer 8 during speculative decode (`miss_done=0 miss=1 rows=36
  n=6`, expert 191, `ready=0x7` at failure, `tasks=9`).
- Fixed binary: the same request seed passed; a 24-request varied-prompt stress
  run at the same 60 GB cache (~87% route hits, frequent wave misses) passed
  24/24.
- Clean `scripts/prepare-source.sh` applies patches 0001–0027;
  `BUILD_TESTS=1 scripts/build.sh` builds; engine tests pass; publication gate
  (including `patches/SHA256SUMS` and `patches/patched-tree.sha256`) passes.
- No checkpoint, profile, cache format or model output was changed. Turbo
  remains experimental and Workspace 6.13.135 shows the repaired server release
  as 0.4.1 read from `CHANGELOG.md`.
