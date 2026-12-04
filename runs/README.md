# `runs/` — gitignored training runs

**Russian mirror:** [README.ru.md](README.ru.md)

This directory is **intentionally not tracked** in git (see `.gitignore`).
A finished run is expected to contain `config.json`, `meta.json` (sha256 of
the data), `summary.json` (steps / tokens / val ppl / NaN counters) and
`ckpt/` weights. None of those files are in this commit.

An earlier version of this page said published checkpoints are released on
the Hugging Face Hub. No model-card URL is recorded in the repository.

- The run record, including numbers that are not files in git:
  [`docs/reproducibility.md`](../docs/reproducibility.md)
- Run scripts: `rust/scripts/fresh1.sh`, `rust/scripts/fresh2.sh`,
  `rust/scripts/supervise-*.sh`
