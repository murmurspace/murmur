# LEAN PLAN v1.3 — formalisation of the SPATIAL INTELLIGENCE kernel

**Version:** v1.3 · **Date:** 2026-12-04 · **Status:** current state, with the original plan kept as history
**Russian mirror:** [LEAN_PLAN.ru.md](LEAN_PLAN.ru.md)
**Theorem list:** [lean/spatial_intel/STATUS.md](lean/spatial_intel/STATUS.md)

v1.2 of this file was a plan to prove the kernel **before the Rust port**, on
a 3.5-month schedule. The port and the proofs both exist in the tree now. This
revision records that, and it does not delete the original plan: it is section
"Historical plan" below.

This pass did not run `lake build`. "No `sorry`" means a search of
`lean/spatial_intel/**/*.lean` found no `sorry` and no `admit`. The axiom claim
is the `#print axioms` block in `MainTheorem.lean`, which was not re-run.

## Current state (2026-12-04)

Toolchain, as pinned: `lean/spatial_intel/lean-toolchain` is
`leanprover/lean4:v4.36.0`, mathlib v4.36.0 in `lakefile.toml`, with
`lake-manifest.json` committed.

| ID | What the sources state | Where |
| --- | --- | --- |
| T1.1 | `‖x − (x·u) k‖ ≤ (1 + ‖k‖ ‖u‖) ‖x‖` | `Warmup.erase_expand` |
| T1.1 (rejected form) | `√(1+‖k‖²‖u‖²)` does **not** bound the erase | `Warmup.erase_sqrt_constant_counterexample` |
| T1.2 | Symmetric erase `u = βk`, `0 ≤ β‖k‖² ≤ 2`, does not expand | `Warmup.erase_nonexpansive_symm` |
| T1.3 | State bound under `ρ < 1` using `1 + ‖k‖‖u‖` | `StateBounds.state_bound` |
| T2.A | Chunk grouping | `ChunkEquiv` (`chunk_grouping` in STATUS) |
| T2.B / T2.C / T2.MAIN | Chunked transition and outputs equal the recurrent scan, general chunk length | `wy_chunk_state`, `wy_chunk_outs`, `chunked_eq_recurrent`, `chunked_outs_eq_recurrent` |
| T3 | `loop_bound`, `loop_causal`, `loopIter_causal` | `Loop.lean` |
| T4.1 | DCA init identity | `DCA.dca_init_identity` |
| L1 | Surrogate gradient equals the loss differential; recompute needs that hypothesis | `Recompute.lean` |
| L6 | Block solve equals `chunkT` | `SolveTril.lean` |
| CE | log-sum-exp and chunked CE identities | `CE.lean` |
| Clamp | softplus / soft clamp lemmas; the f32 packaging is still not one theorem | `SmoothClamp.lean`, STATUS "still open" |

**Why T1.1 changed.** The historical plan (table below) stated
`√(1+‖k‖²‖u‖²)`. `Warmup.lean` records a counterexample: orthogonal `k`, `u`
and a chosen `x` make the left side larger than that constant, and the
antiparallel case meets `1 + ‖k‖‖u‖`. The file cites the plan's own rule
(false statement → reformulate, do not fit the numbers). The constant in
`state_bound` was updated to match. This is a correction inside the proof, not
a second theorem with the old name.

**T1.4** (Stable GDN-2 beta_guard as a Lean statement) is still the optional
item from the historical plan. It is not in the Lean sources. Rust
`beta_guard` is the engineering function.

**Files the historical plan did not list,** now present: `Basic.lean`,
`ChunkAppend.lean`, `ChunkOuts.lean`, `SolveTril.lean`, `CE.lean`,
`Recompute.lean`, `FpBounds.lean`, `SmoothClamp.lean`. The v1.3 scope note
inside the historical text below already asked for backward, CE, and an fp
contract. Those three landed as Lean developments. Full IEEE-754 semantics did
not, by that same note.

**Rust is not "before the port" anymore.** `si-core` is the f64 reference,
`si-model` is the Burn layer, `si verify-math` is the numeric gate. Lean does
not compile the Rust. Agreement is by shared equations plus the gate, within
tolerance. See [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

**Schedule.** The 16-week timeline in section 5 of the historical plan is not
a forecast. It is how the work was sequenced when the plan was written. Do not
read it as remaining effort.

## Historical plan (v1.2 text, preserved)

The rest of this file is the plan as written after the GLM 5.3 review, plus
the v1.3 scope paragraph that was added when the performance work asked for
backward and CE lemmas. It says "before the Rust/CubeCL port" because that was
the constraint at the time.

Verdict on the original draft: **REVISE**. Goal at the time: before the port,
prove in Lean 4 (v4.36.0 + Mathlib v4.36.0):

1. chunked WY form of GDN-2 equivalent to the recurrent form (a check on the
   future train kernel),
2. a state bound under explicit stability hypotheses,
3. a specification of the loop (`R = 4`) and of DCA (identity at init).

### 0. Frozen conventions (Layer 0)

- State: `S : Matrix dK dV ℝ`, orientation taken from the decode kernel:
  `h += k·v'ᵀ; o = hᵀq`.
- Decay `g_t` is a **scalar per token per head** (the mask `exp2(g_i−g_j)` in
  the KKT product only makes sense for a scalar `g`). Consequence:
  `Diag(exp(g_t)) = e^{g_t} • I`.
- Ground truth is the **recurrent form** (the specification). Chunked form is
  the implementation. The obligation is "implementation = specification".
- Channel erase: `u_t = b_t ⊙ k_t`. The naive lemma "`β‖k‖² ≤ 1` ⇒
  non-expansive" was **withdrawn** (counterexample: `k = (1/√2, 1/√2)`,
  `b = (2, 0)` gives `‖I − kuᵀ‖₂ = √2 > 1`). Stability goes through a
  contraction hypothesis `ρ < 1` (T1.3), the symmetric case (T1.2), and
  `beta_guard` from Stable GDN-2.
- Field ℝ. Chunk theorems over a `CommRing` where possible. A chunk is
  `List Step`. `C : ℕ`.
- **Not in Lean:** the 16×16 recursive-doubling schedule as a hardware model
  (it enters only as algebraic identity L6), FLOPs/MFU, IEEE-754 rounding, GRPO.
- **Scope extended (v1.3, aligned with `rust/docs/perf-plan.md` §5).** Three
  additions, without which the performance edits could not be certified:
  (a) **backward** — adjoints stated as `HasFDerivAt` / `fderiv`, so a
  gradient is a derivative, and a surrogate backward plus recompute are
  equalities of differentials; (b) **loss/CE** — `lse` identities and the CE
  gradient; (c) **fp order** — a specification contract, not a model of
  arithmetic: fixed association order and a `tolerance` in
  `si-kernels/src/plan.rs`, checked by `si verify-math` against `si-core`.
  Batch and head axes are row-wise: the theorem is one row or one head, and a
  batch is a `Finset.sum`. Still outside Lean: GRPO, FLOPs/MFU, full fp32
  rounding semantics (the guarantee is an identity in exact arithmetic over ℝ
  plus a growth bound; the tolerance is an engineering contract), and the
  16×16 tiles as hardware (L6 is an identity). Readiness criterion, unchanged:
  `lake build` green, `grep sorry` empty, `#print axioms` ⊆ {propext,
  Classical.choice, Quot.sound}. First result of the extended scope: **L1** in
  `SpatialIntel/Recompute.lean`, `surrogate_grad_eq` and `recompute_eq_grad`,
  with `recompute_eq_grad_needs_deriv` as the counterexample when the
  derivative hypothesis is dropped.
- Equation discipline: 1:1 with `fla/ops/gdn2/` and
  `NVlabs/GatedDeltaNet-2/lit_gpt/gdn2_ops/chunk_gdn2.py`, plus ℚ examples
  (`C = 2`, `d = 2`, `norm_num`) and a NumPy harness (`scripts/gdn2_sanity.py`)
  before the proofs. (THEORY.md had dimension errors in `S += (U−W·Sᵀ)ᵀK` and
  `O = Q·Sᵀ`; those were meant to die at `#check`.)

### 1. Files and layers (order = the planned implementation order)

```text
SpatialIntel/
  DeltaRule.lean    Layer 0: Step, erase, gdn2Step, recurrent (scanl)
  Warmup.lean       Layer 0.5: nilpotency, nil_geom_inv, erase_expand, erase_nonexpansive_symm, ℚ examples
  StateBounds.lean  Layer 1: T1.1–T1.3 (vector bounds, no matrix norms)
  Chunk.lean        Layer 2a: A (KKT + decay mask), N, T = Σ (−N)^l, W, U, chunkTransition, chunkOuts
  ChunkEquiv.lean   Layer 2b: T2.A / T2.B / T2.C / T2.MAIN
  Loop.lean         Layer 3: loop_bound, loop_causal
  DCA.lean          Layer 4: dca_init_identity
  MainTheorem.lean  aggregator + axiom audit
```

The tree grew past this list. See "Current state".

### 2. Theorems (success criteria, all without sorry)

The T1.1 **cell is the original, incorrect constant**. The proved statement is
in "Current state". It is kept here so the plan's mistake stays visible.

| ID | Theorem as planned | Layer |
| --- | --- | --- |
| T1.1 | `erase_expand`: `‖erase·x‖ ≤ √(1+‖k‖²‖u‖²)·‖x‖` (vector, EuclideanSpace). **Superseded:** proved constant is `1 + ‖k‖‖u‖` | 1 |
| T1.2 | `erase_nonexpansive`, symmetric case only, `u = βk`, `0 ≤ β‖k‖² ≤ 2` | 1 |
| T1.3 | `state_bound`: `ρ = sup e^g·√(1+‖k‖²‖u‖²) < 1` in the plan text. **Superseded:** the hypothesis uses `1 + ‖k‖‖u‖` | 1 |
| T2.A | `chunk_grouping` | 2 |
| T2.B | `wy_chunk_state`: milestones M1 (`C = 1`) → M2 (`C = 2`) → M3 (induction on `C`) → M4 (channel `b` + decay) | 2 |
| T2.C | `wy_chunk_outs` | 2 |
| **T2.MAIN** | **`chunked_eq_recurrent`** = A∘B∘C | 2 |
| T3.1 / T3.2 | `loop_bound`, `loop_causal` | 3 |
| T4.1 | `dca_init_identity` (`b = 1`, `w = 0` ⇒ GRN-v3 = id) | 4 |
| AUDIT | `#print axioms` inside {propext, Classical.choice, Quot.sound}, `grep sorry` empty, CI green | 4 |

Optional after that: T1.4 (Stable GDN-2 beta_guard, `r² = n·ν − a² ≥ 0`), and
a TorchLean registration. Neither is in the tree.

### 3. Technical choices from the review

- **Pins:** `lean-toolchain = leanprover/lean4:v4.36.0`, mathlib tag
  `v4.36.0`, commit `lake-manifest.json`. `lake exe cache get` is required.
- **`T` instead of `Matrix.inv`:** `T := Σ_{l<C} (−N)^l`, `N` strictly lower
  triangular; `(I+N)·T = I` by `N^C = 0`. Holds over any `CommRing`.
- **Norms are vector norms:** bounds act on a query `q` in
  `EuclideanSpace ℝ dK`. Scoped `Matrix.LinftyOp` instances are not used.
- **Tools:** Loogle, `exact?` / `apply?`, Aesop, `polyrith`, and hand
  induction. Hammers and AI provers only for lemmas of at most about 10 lines.

### 4. First week, as planned

1. `lake new spatial_intel mathlib`, pin toolchain and mathlib, `lake update`,
   `lake exe cache get`, `lake build`.
2. File skeleton; `DeltaRule.lean` with the section 0 conventions; skeleton
   theorems with `sorry` (statement freeze at the end of week 2).
3. Canonical equations from FLA/NVlabs plus `scripts/gdn2_sanity.py` (NumPy,
   recurrent ≡ chunked, tol 1e-12) green before proofs.
4. ℚ examples in `Warmup.lean`. CI (`.github/workflows/lean.yml`).

Exit criterion for week 1: `lake build` green, Layer 0 compiles, NumPy harness
green, CI running.

The `sorry` skeletons are gone from the Lean sources. The NumPy scripts are
present: `lean/spatial_intel/scripts/gdn2_sanity.py`,
`chunk_outs_sanity.py`, `ce_sanity.py`, `solve_tril_sanity.py`. They were not
re-run in this pass. The Rust tests (`si-core/tests/chunked_eq_recurrent.rs`,
`si verify-math`) are the check that CI runs.

### 5. Timeline (about 3.5 months, plus buffer) — historical

Week 1 — setup, Layer 0, harness, ℚ examples. Weeks 2–3 — warmup and statement
freeze. Weeks 3–5 — Layer 1. Weeks 5–12 — Layer 2 (A, then B through M1–M4,
then C, then MAIN). Weeks 12–13 — loop. Weeks 13–14 — DCA, `MainTheorem`,
audit. Weeks 15–16 — buffer and T1.4.

### 6. Risks and plan B — historical, and the rule that fired

- A false statement → NumPy before the proof. A counterexample means
  reformulate, not fit. **This rule is why T1.1 was rewritten.**
- If T2.B stuck, fall back milestone by milestone; last resort was equivalence
  for a lazy chunk form plus WY algebra at `C = 2`. The sources state the
  general-`C` theorems, so that fallback is not the recorded outcome.
- API drift → pins and the manifest. Matrix-norm instances → vector form.
  The vector form is what `StateBounds.lean` uses.
- Schedule slip → cut in this order: DCA statement-only, one loop lemma, a
  two-week buffer. T2.MAIN outranks T1.4. T1.4 is in fact still absent; T2.MAIN
  is present as a source statement. That matches the priority, not a claim
  about how many weeks it took.
