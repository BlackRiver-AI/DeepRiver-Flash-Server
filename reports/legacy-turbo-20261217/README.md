# Preserved legacy Turbo candidate (deleted 2026-12-17)

The first experimental `DeepSeek-V4.1-Flash-1214-Turbo` checkpoint was deleted
with explicit authorization to make room for the zero-1-bit rebuild. This
directory preserves its manifest, quantization recipe, calibration/evaluation
results and the hardlink check of its dense shard before deletion.

- `turbo-manifest.json` — complete old checkpoint manifest (tensor sources and layer plan).
- `plan-delta.json`, `plan-120.json`, `recipe-report-120.json` — old quantization recipe.
- `eval-turbo-92gib.json`, `eval-dspark.json`, `coding-eval-turbo-final.json`,
  `logits-compare.txt` — old evaluation results.
- `hardlink-before.txt`, `hardlink-after-delete.txt` — native dense shard inode,
  link count and sha256 before deletion and after deleting only the Turbo dir.
