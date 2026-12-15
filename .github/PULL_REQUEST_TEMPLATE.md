## Summary

What changes, and why. One logical change per pull request.

## Type of change

- [ ] Bug fix
- [ ] Engine patch in `patches/`
- [ ] Build or dependency change
- [ ] Launcher, preflight or tooling change
- [ ] Benchmark harness change
- [ ] Documentation only

## Validation performed

List the stages that actually ran. Delete the ones that did not.

- [ ] `scripts/check-static.sh`
- [ ] `./start.sh --dry-run`
- [ ] `scripts/prepare-source.sh` from a clean tree, no `.rej`
- [ ] `scripts/build.sh`, and `bin/gufo --version` checked
- [ ] Runtime load and `/ready`
- [ ] Greedy decode
- [ ] DSpark on, with greedy equality against DSpark off
- [ ] Vision
- [ ] Long context
- [ ] Not applicable (documentation only)

Evidence paths or commands:

```text
<report path, benchmark JSON path, log path>
```

## Performance claims

If this pull request claims a performance change, answer all of these. If it
does not, write "none".

- Report under `reports/`:
- Benchmark record under `benchmarks/data/`:
- Workload and prompt/generated tokens:
- Warm or cold, cache state:
- Median with min and max:
- DSpark state and acceptance:
- Byte-identical greedy output checked:

Unmeasured effects must be written as "not measured yet", not estimated.

## Patch series

If `patches/` changed:

- [ ] The patch applies cleanly to the pinned `vendor/gufo` tree with `patch -p1`.
- [ ] No `.rej` files are produced.
- [ ] `build/src` was recreated with `scripts/prepare-source.sh`; it was not edited directly.
- [ ] Existing patches were not renumbered or rewritten without a series rebase.
- [ ] `vendor/UPSTREAM` is unchanged (or the pin change is explained).

## Checklist

- [ ] I did not edit `vendor/gufo` or `build/src` in place.
- [ ] I did not add model files, build products, logs, caches or artifacts.
- [ ] I removed personal paths, hostnames, usernames, tokens and prompt content.
- [ ] I updated `CHANGELOG.md` for a user-visible change.
- [ ] I updated `PROJECT_STATUS.md` if the verified results or priorities changed.
- [ ] I recorded any new third-party code or licence in `THIRD_PARTY_NOTICES.md`.
- [ ] Every number in the description comes from a recorded measurement.
- [ ] I did not lower model quality (no expert pruning, merging, skipping or requantization).
