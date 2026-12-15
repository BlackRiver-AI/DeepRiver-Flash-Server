# Benchmarks

This page has moved. There are no numbers here, because duplicating them in two
places is how they drift apart.

* Protocol, warm-up rules, published results and their source files:
  [BENCHMARKING.md](BENCHMARKING.md).
* Raw campaign records and the append-only CSV index: `benchmarks/data/`.
* Single-mode harness for smoke tests and A/B runs: `bench/bench.py`
  (driver: `bench/bench.sh`), records in `bench/results/`.
* Recorded evidence for specific claims, including binary hashes and logs:
  `artifacts/`.

Summary of where each kind of number lives:

| What | Where |
| --- | --- |
| Warm/cold decode, fresh prefill, prompt cache, agent transcript | `benchmarks/data/*.json`, indexed by `benchmarks/data/index.csv` |
| Greedy equality and sampled behaviour artifacts | `artifacts/v0.2/` |
| V0.1 baseline binary, log, stats and props | `artifacts/v0.1/` |
| Live and shutdown-only runtime counters | [METRICS.md](METRICS.md) |
| Memory arithmetic behind a configuration | [MEMORY-BUDGET.md](MEMORY-BUDGET.md) |
| What is measured versus not measured | [VALIDATION.md](VALIDATION.md) |
