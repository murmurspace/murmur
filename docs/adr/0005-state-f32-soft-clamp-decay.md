# ADR-0005: numerical-stability invariants of the GDN-2 core

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner

## Context

Early runs hit NaN/Instability from TF32 triangular solves and unclamped decay
(see `docs/nan-findings.md`, `docs/nan-decisions.md`). The core needs explicit,
enforced numerical invariants.

## Decision

- **State is f32** even under bf16 compute (accumulate master state in fp32).
- **Soft-clamp on decay** with `DECAY_SIGMA_LIMIT`: `chunk_size · |decay_min| ≤ 80`
  (smooth clamp, proven in Lean `SmoothClamp.lean`).
- **`beta_guard`** on the erase operator (erase nonexpansive, T1.2 in Lean).
- Blocked 16×16 triangular solve (`SolveMode::Blocked`) instead of row-wise;
  watchdog skips and counts non-finite gradient steps (never silently trains
  on them).

## Consequences

- Pros: fresh1/fresh2 completed with 0 non-finite steps and 0 skipped steps;
  invariants are theorem-backed where possible.
- Cons: some headroom lost vs raw fp32 solve (perf measured: Blocked 1842 vs
  row 908 tok/s — accepted).
- Follow-up: fp32 rounding itself is outside Lean scope — covered by the
  engineering contract + `verify-math` tolerances.
