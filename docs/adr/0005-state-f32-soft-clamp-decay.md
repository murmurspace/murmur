# ADR-0005: numerical-stability invariants of the GDN-2 core

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner
**Russian mirror:** [0005-state-f32-soft-clamp-decay.ru.md](0005-state-f32-soft-clamp-decay.ru.md)

## Context

Early runs hit NaN/Instability from TF32 triangular solves and unclamped decay
(see `docs/nan-findings.md`, `docs/nan-decisions.md`). The core needs explicit,
enforced numerical invariants.

## Decision

- **State is f32** even under bf16 compute (accumulate master state in fp32).
- **Soft-clamp on decay** with `DECAY_SIGMA_LIMIT`: `chunk_size · |decay_min| ≤ 80`
  (`si-core` config). `SmoothClamp.lean` states the softplus and soft-clamp
  lemmas. One theorem that packages that product into an f32 bound is not in
  the Lean tree (see `lean/spatial_intel/STATUS.md`).
- **`beta_guard`** on the erase operator in Rust. Lean T1.2 is the symmetric
  non-expansive case (`u = βk`). A Lean theorem for the Stable GDN-2 guard
  (historical T1.4) is not in the tree.
- Blocked 16×16 triangular solve (`SolveMode::Blocked`) instead of row-wise;
  watchdog skips and counts non-finite gradient steps (never silently trains
  on them).

## Consequences

- Pros: the invariants above are in code, and theorem-backed where STATUS says
  a theorem exists. A previous note said fresh1/fresh2 finished with 0
  non-finite steps and 0 skips. Those run logs are not in git
  (`docs/reproducibility.md`).
- Cons: some headroom lost versus a raw fp32 solve. Comments in
  `si-model` chunkwise code quote 1842 tok/s (blocked) and 908 tok/s (row).
  Those figures are comments, not a log under `runs/`.
- Follow-up: fp32 rounding itself is outside Lean scope — covered by the
  engineering contract + `verify-math` tolerances.
