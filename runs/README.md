# `runs/` — gitignored training runs

This directory is **intentionally not tracked** in git (see `.gitignore`).
Each `runs/<name>/` contains `config.json`, `meta.json` (sha256 of the data),
`summary.json` (steps / tokens / val ppl / NaN counters) and `ckpt/` weights.

Published checkpoints are released on the Hugging Face Hub, not in git.

- Completed runs and how to reproduce them:
  [`docs/reproducibility.md`](../docs/reproducibility.md)
- Run scripts: `rust/scripts/fresh1.sh`, `rust/scripts/fresh2.sh`,
  `rust/scripts/supervise-*.sh`
