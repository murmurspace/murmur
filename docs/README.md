# Documentation index

**Version:** v1.0 · **Date:** 2026-12-04
**Policy:** [docs-style-guide.md](docs-style-guide.md) — en primary, ru mirror as `<name>.ru.md`.

## Core

| Doc | What |
|---|---|
| [spec.md](../SPEC.md) | research specification (facts `[VERIFIED]` vs `[HYPOTHESIS]`) |
| [theory notes](../THEORY.md) | research digest: stack, GDN-2, DCA, loops, budgets |
| [lean plan](../LEAN_PLAN.md) | formalization plan for the kernel equations |
| [lean status](../lean/spatial_intel/STATUS.md) | theorem ↔ Rust-code certification map (0 sorry) |
| [rust stack](../rust/README.md) | Rust workspace in depth (crates, invariants, status) |

## Engineering / operations

| Doc | What |
|---|---|
| [reproducibility.md](reproducibility.md) (+ [ru](reproducibility.ru.md)) | runs, seeds, configs, sha256, determinism, env vars |
| [datasets.md](datasets.md) | dataset registry: sources, licenses (SPDX), access, decontamination, NC/ND policy |
| [adr/](adr/) | architecture decision records (0001–0007) |
| [security-audit-2026-12-04.md](security-audit-2026-12-04.md) | secrets scan report + policy |
| [LICENSE.md](LICENSE.md) | documentation license (CC BY-SA 4.0) |

## Plans (internal, ru — history of decisions; v4 is current)

| Doc | What |
|---|---|
| [plans/model-data-plan-v4.md](plans/model-data-plan-v4.md) | **current** data/model plan: 1.75B × 35B roadmap, Text→Vision→Glue→RLVR |
| [plans/model-data-plan-v2.md](plans/model-data-plan-v2.md), [v3](plans/model-data-plan-v3.md) | earlier iterations (history) |
| [plans/dataset-plan-fresh3.md](plans/dataset-plan-fresh3.md) | fresh3 corpus plan |
| [plans/cto-checklist-v1.md](plans/cto-checklist-v1.md) | P0–P3 checklist to public release (GitHub + arXiv + HF) |
| [plans/repo-restructure-plan.md](plans/repo-restructure-plan.md) | migration plan to the public `orkrs/spatial-intelligence` monorepo |
| [plans/preprint-outline.md](plans/preprint-outline.md) | technical preprint outline (arXiv cs.LG) + experiment list E1–E12 |
| [plans/code-cleanup-plan.md](plans/code-cleanup-plan.md) | code cleanup plan (unwrap policy, rustdoc, tests, CI) |
| [plans/docs-style-guide.md](plans/docs-style-guide.md) | documentation style guide (en primary, ru mirror) |

## Samples

[samples/](samples/) — mathgen samples (`math_samples.txt`) and synthetic 3D
scene examples (`scene.json`, `scene_qa.jsonl`, `scene_sample.png`).

## NaN history (engineering log)

[nan-findings.md](nan-findings.md), [nan-decisions.md](nan-decisions.md) — what
broke numerically (TF32 solve, unclamped decay), how it was fixed and verified.
