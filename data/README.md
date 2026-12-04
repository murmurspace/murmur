# `data/` — gitignored training corpora

This directory is **intentionally not tracked** in git (see `.gitignore`):
it holds downloaded datasets and prepared `tokens.bin` / `tokenizer.json` /
`meta.json` artifacts produced by `si prepare-data`.

- Source registry, licenses, access status and decontamination policy:
  [`docs/datasets.md`](../docs/datasets.md)
- How to rebuild corpora and reproduce training runs:
  [`docs/reproducibility.md`](../docs/reproducibility.md)
- Local corpora: `corpus/` (fresh1), `corpus-fresh2/` (fresh2),
  `scenes-pilot/` (validated synthetic 3D scenes with ground truth).

Nothing in this directory is redistributed. Per-source licenses apply; NC/ND
sources are never stored here (research/eval use only, see the registry).
