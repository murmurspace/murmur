# `data/` — gitignored training corpora

**Russian mirror:** [README.ru.md](README.ru.md)

This directory is **intentionally not tracked** in git (see `.gitignore`):
it holds downloaded datasets and prepared `tokens.bin` / `tokenizer.json` /
`meta.json` artifacts produced by `si prepare-data`.

- Source registry, licenses, access status and decontamination policy:
  [`docs/datasets.md`](../docs/datasets.md)
- How to rebuild corpora and reproduce training runs:
  [`docs/reproducibility.md`](../docs/reproducibility.md)
- Paths the scripts expect: `corpus/` (fresh1), `corpus-fresh2/` (fresh2),
  `scenes-pilot/` (synthetic scenes, if generated). Those directories are not
  in git. An earlier sentence called `scenes-pilot/` a validated set. The
  validation file is not in the repository, so that result is not checkable
  here.

Nothing in this directory is redistributed. Per-source licenses apply; NC/ND
sources are never stored here (research/eval use only, see the registry).
