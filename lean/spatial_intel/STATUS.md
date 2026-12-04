# STATUS — formal sources (Lean 4)

**Version:** v1.2 · **Date:** 2026-12-04 · **Status:** theorem list taken from the sources
**Russian mirror:** [STATUS.ru.md](STATUS.ru.md)

Project: `lean/spatial_intel` (pins: Lean v4.36.0, mathlib v4.36.0).

This page was not refreshed by a new `lake build`. "No `sorry`" means
`sorry` and `admit` do not occur in `SpatialIntel/**/*.lean`. The axiom
statement is the `#print axioms` block at the bottom of `MainTheorem.lean`.
The comment there expects a subset of `{propext, Classical.choice, Quot.sound}`.
That command was not re-run for this edit.

## Stated (no sorry in the sources)

| File | Theorems | What they are for |
| --- | --- | --- |
| `Warmup.lean` | `strictLower_nilpotent`, `nil_geom_inv`, `erase_expand`, `erase_nonexpansive_symm`, ℚ counterexamples | Nilpotency of a strictly lower-triangular factor. Erase bounds. |
| `StateBounds.lean` | `state_bound` (T1.3) | Query-wise state bound when `ρ < 1` |
| `Chunk.lean` | WY-form definitions | Equations the Rust reference follows |
| `ChunkEquiv.lean` | `chunk_grouping` (T2.A), `wy_chunk_state_len1` / `len2`, **`wy_chunk_state` (any C)**, `wy_chunk_outs_len1`, **`wy_chunk_outs` (T2.C, any C)**, **`chunked_eq_recurrent` (T2.MAIN)**, **`chunked_outs_eq_recurrent`** | Chunked form equals the recurrent specification, for state and for outputs |
| `ChunkAppend.lean` | append lemmas, block form of `T`, `chunkTransition_append_singleton` | One-step extension used by the inductions |
| `ChunkOuts.lean` | `wy_chunk_outs_len2` | A `C = 2` check that does not go through the induction |
| `Loop.lean` | `loop_bound`, `loop_bound_one`, `loop_causal`, `loopIter_causal` | Loop specification. This is not a proof that looping helps reasoning. |
| `DCA.lean` | `dca_init_identity` | Init weights reproduce the last layer |
| `MainTheorem.lean` | `gdn2_main_spec`, `gdn2_forward_spec`, `gdn2_rollout_spec`, `gdn2_dca_spec`, plus the re-exports and `#print axioms` | Aggregator |
| `SolveTril.lean` | `blockSolve_eq_chunkT` and the block form | Block back-substitution equals `chunkT` |
| `CE.lean` | cross-entropy and masking identities | The `0 · (−inf) = 0` guard and chunked CE |
| `Recompute.lean` | `surrogate_grad_eq`, `recompute_eq_grad`, `recompute_eq_grad_needs_deriv` | Segment recompute matches the differential when the two forwards are the same derivative |
| `FpBounds.lean` | `solve_bound`, `solve_bound_of_nrm_le` | Solution bounds in a `SubmultNorm` |
| `SmoothClamp.lean` | `softplus_*`, `softClamp_*`, `opNorm_chunkT_le`, related bounds | Smooth clamp. The link to `chunk_size · \|decay_min\| ≤ 80` is a pile of lemmas, not one named theorem (see below). |

## T1.1 constant

`erase_expand` proves `‖x − (x·u) k‖ ≤ (1 + ‖k‖ ‖u‖) ‖x‖`.

The plan's older constant `√(1+‖k‖²‖u‖²)` is false.
`erase_sqrt_constant_counterexample` is in `Warmup.lean`. `state_bound` uses
`1 + ‖k‖‖u‖` (`Real.exp s.g * (1 + l2 s.k * l2 s.u)`). The Rust reference is
`si_core::math::decay::erase_expand_bound`.

## Not packaged as a single theorem

No open `sorry`. These statements are simply not written as one theorem:

1. Hard clamp (`g ≡ decay_min`) as its own theorem in `SmoothClamp`.
2. One theorem that chains `chunk_size · |decay_min| ≤ 80` to
   `|σ| ≤ 80` to `e^{±σ} ≤ e^{80} < f32::MAX`. The pieces named in the
   development are `cumDecay_abs_le`, `inv_exp_cumDecay_le`, `chunkN_opNorm_le`.

`ChunkEquiv.wy_chunk_outs` for general `C` is stated (induction via
`chunkOuts_append_singleton`). `si-kernels/src/plan.rs` still says the general
case is only numeric. That string is behind the Lean file. The Rust registry
was not edited in the docs pass.

`chunked_outs_eq_recurrent` lifts the output identity to a whole run.
`gdn2_main_spec` includes it (`GDN2Spec.outs_eq_spec` in the aggregator's
structure).

## What this means for the Rust tree

The sources state: for any chunk length, the chunked state transition and the
chunked outputs match the recurrent specification; the state stays bounded
**if** the contraction hypothesis holds; the loop lemmas and the DCA init
identity are as stated. They do not state that a trained model reasons well.

The numeric checks named by the development are
`scripts/chunk_outs_sanity.py` (present; not re-run here) and
`si-core/tests/chunked_eq_recurrent.rs` (`chunk_outs_equal_per_step_readouts`,
`C = 1..=6` in that test's body). `si verify-math` is the CLI gate.
