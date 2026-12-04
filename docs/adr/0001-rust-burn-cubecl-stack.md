# ADR-0001: Rust + Burn/CubeCL as the project runtime stack

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner
**Russian mirror:** [0001-rust-burn-cubecl-stack.ru.md](0001-rust-burn-cubecl-stack.ru.md)

## Context

The project needs a full ML pipeline (model, training, data, synthetic-scene
generation, eval, RL orchestration) in one language, with GPU kernels under our
control, and with a math core that can be checked against formal proofs (Lean 4).
Python was allowed only as glue for external tools (e.g. Blender).

## Decision

- **Rust** workspace (`rust/`, 7 crates), **Burn 0.22** framework, **CubeCL 0.11**
  for fused GPU kernels (`si-kernels`), backend selected at runtime
  (`flex` CPU default for CI/dev, `cuda` for GPU).
- **Lean 4** (`lean/spatial_intel/`) proves the kernel equations; `si-core`
  holds an f64 reference implementation with no ML dependencies, and
  `si verify-math` is the executable gate between proof, reference and kernels.

## Consequences

- Pros: single-language pipeline, kernels inspectable/fusable, certification
  pipeline (Lean → f64 → CubeCL → numeric gate) is enforceable in CI.
- Cons: Burn/CubeCL are young (alpha APIs, e.g. CubeCL changes between minor
  versions); Rust compile times are long; ecosystem smaller than PyTorch.
- Follow-up: migration playbook in `rust/docs/burn-0.22-migration-plan.md`;
  re-evaluate stack only via a new ADR.
