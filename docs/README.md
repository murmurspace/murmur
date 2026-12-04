# Documentation index

**Version:** v1.1 · **Date:** 2026-12-04
**Russian mirror:** [README.ru.md](README.ru.md)
**Policy:** [plans/docs-style-guide.md](plans/docs-style-guide.md) — English is
primary. A Russian mirror is `<name>.ru.md` next to the file.
**What the code does:** [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Core

| Doc | What |
| --- | --- |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) ([ru](IMPLEMENTATION_STATUS.ru.md)) | spec item, status, file, why it differs |
| [SPEC.md](../SPEC.md) ([ru](../SPEC.ru.md)) | research specification, items annotated, nothing planned removed |
| [THEORY.md](../THEORY.md) ([ru](../THEORY.ru.md)) | research digest; stack section matches Cargo.toml |
| [LEAN_PLAN.md](../LEAN_PLAN.md) ([ru](../LEAN_PLAN.ru.md)) | current Lean state; original plan kept as history |
| [lean status](../lean/spatial_intel/STATUS.md) ([ru](../lean/spatial_intel/STATUS.ru.md)) | theorem list |
| [rust stack](../rust/README.md) ([ru](../rust/README.ru.md)) | crates, loop behaviour, kernels, test count |

## Operations

| Doc | What |
| --- | --- |
| [reproducibility.md](reproducibility.md) ([ru](reproducibility.ru.md)) | pins, and the run table that is **not** backed by `runs/` |
| [datasets.md](datasets.md) ([ru](datasets.ru.md)) | source registry; files are gitignored |
| [adr/](adr/) | ADR-0001 … ADR-0007, English, with `.ru.md` mirrors |
| [security-audit-2026-12-04.md](security-audit-2026-12-04.md) ([ru](security-audit-2026-12-04.ru.md)) | point-in-time secrets scan; not re-run for this edit |
| [LICENSE.md](LICENSE.md) | documentation license (CC BY-SA 4.0) |

## Plans and notes

Files under `plans/`, `nan-*.md`, and `rust/docs/` are working history or API
notes. They are not a second specification. The index above is the pointer:
where they disagree with [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md),
the status matrix wins. Several quote perplexity and tok/s figures that are
not in `runs/`. Internal plans stay in Russian, which the style guide allows.
The docs CI job does not lint these paths.

| Doc | What |
| --- | --- |
| [plans/model-data-plan-v4.md](plans/model-data-plan-v4.md) | later roadmap (not the `research()` preset; that preset's comment says about 58M trainable, including the visual adapter) |
| [plans/model-data-plan-v2.md](plans/model-data-plan-v2.md), [v3](plans/model-data-plan-v3.md) | earlier roadmaps |
| [plans/dataset-plan-fresh3.md](plans/dataset-plan-fresh3.md) | corpus plan |
| [plans/cto-checklist-v1.md](plans/cto-checklist-v1.md) | release checklist; quotes the unverifiable fresh1/fresh2 record |
| [plans/repo-restructure-plan.md](plans/repo-restructure-plan.md) | monorepo move |
| [plans/preprint-outline.md](plans/preprint-outline.md) | outline; the elevator pitch quotes ppl 12.64, which is not in git |
| [plans/code-cleanup-plan.md](plans/code-cleanup-plan.md) | cleanup notes |
| [plans/docs-style-guide.md](plans/docs-style-guide.md) | style |
| [plans/hosting-platforms.md](plans/hosting-platforms.md), [org-naming-shortlist.md](plans/org-naming-shortlist.md) | hosting notes |
| [nan-findings.md](nan-findings.md), [nan-decisions.md](nan-decisions.md) | numerical-failure log |

## Samples

[samples/](samples/) — mathgen text sample and one synthetic scene example.
