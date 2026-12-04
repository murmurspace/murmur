# ADR-0007: workspace dependencies only when actually used

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner
**Russian mirror:** [0007-minimal-workspace-dependencies.ru.md](0007-minimal-workspace-dependencies.ru.md)

## Context

`[workspace.dependencies]` in `rust/Cargo.toml` had accumulated "reserve"
entries (arrow, parquet, polars, pyo3, candle-core, memmap2, bytemuck) for
planned but not yet wired modules, with `unused_workspace_dependencies =
"allow"` silencing the lint.

## Decision

Removed those entries on 2026-12-04 (no crate referenced them). Workspace
dependencies are added **when a crate first uses them**, not before. The lint
`unused_workspace_dependencies` is left at its default (warn) so unused entries
are visible; `cargo machete` runs in pre-commit.

## Consequences

- Pros: minimal, reviewable dependency list; smaller `Cargo.lock` diff noise;
  no silent "reserve" drift.
- Cons: when fresh3 needs parquet shards or the Blender bridge needs pyo3, the
  dependency returns in the same PR that uses it.
- Follow-up: none.
