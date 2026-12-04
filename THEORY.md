# THEORY NOTES — research digest for SPATIAL INTELLIGENCE (v1.2, 2026-12-04)

**Version:** v1.2 · **Date:** 2026-12-04 · **Status:** research digest, corrected where it contradicted the code
**Russian mirror:** [THEORY.ru.md](THEORY.ru.md)
**Code map:** [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md)

v1.1 collected subagent surveys (rust-ml-survey, lean-formal, papers-impl,
research-gdn2-kernels, research-loop-recipes, research-dca-code,
research-spatial-data, research-lean-ml). Those notes are kept. Where they
recommend a dependency the repository does not use, the paragraph says so.
The implementation status file wins on "what the code does".

## 1. Rust stack

**What the code uses** (`rust/Cargo.toml`, `rust/Cargo.lock`):

- **Training, model, and generation:** Burn **0.22.1**. Backend chosen at
  runtime. Default feature for CI is flex (CPU). CUDA is `--features cuda` on
  `si-cli`.
- **GPU kernels:** CubeCL **0.11.4** (workspace requirement `0.11`), crate
  `si-kernels`. Four `#[cube(launch)]` functions. Not the default training
  graph (`si-model` features `fused` and `fused-kernels` default to off).
- **Data:** `tokenizers` 0.23, `serde` / `serde_json`, `sha2`, `exr` for Blender
  masks. No `polars`, `arrow`, Lance, Oxen, or Rerun dependency.
- **Orchestration:** `tokio` in the workspace. Blender is `std::process::Command`
  plus a generated Python script (`BlenderRunner`). No `pyo3`.
- **Inference:** the same Burn model. `si generate` calls
  `SpatialIntel::forward_logits_decode` unless `--no-cache` forces a full
  forward. candle and mistral.rs are not dependencies.

**Earlier recommendation, not what was built.** v1.1 said Burn 0.20, candle or
mistral.rs 0.9.1 for rollout, Lance/Oxen/Rerun/polars, pyo3, and "GRPO does
not exist in Rust yet". **(inferred)** that list was a survey before the port
settled on one Burn stack. GRPO now exists as a library (`si-train/src/grpo.rs`)
and still has no CLI. Distributed training is still absent. A reference port
`swfsql/burn-deltanet` was cited as a starting point; this tree does not vendor
it. The equations live in `si-core` and `lean/spatial_intel`.

Custom backward for the training step is the segment recompute in
`si-model/src/model.rs`, not a Fusion tutorial copied in. Chunked
cross-entropy (`si-train` feature `ce_chunked`) is off by default; the Lean
file is `SpatialIntel/CE.lean`.

## 2. Equations the code is built around

These are the formulas the Lean files and `si-core` use. Paper code paths are
the sources the plan named (`fla/ops/gated_delta_rule/`, `fla/ops/gdn2/`,
`NVlabs/GatedDeltaNet-2`). This digest does not re-audit those upstream trees.

### GDN-2

Recurrence, as in `DeltaRule` / the decode kernel comment:

`S' = (I − k uᵀ) (e^g · S) + k wvᵀ`, then `o = S'ᵀ q`, with `u = b ⊙ k` and
`wv = w ⊙ v`.

- Channel-wise erase `b` (key axis), write gate `w` (value axis).
- Decay is clamped softly into `[decay_min, decay_max]` with `decay_max ≤ 0`
  (`si-model` `soft_clamp`, f64 reference `si-core` `math/decay.rs`). A hard
  clamp is rejected because it kills the decay gradient (ADR-0005).
- Presets: L2-norm of q and k, conv kernel 4, chunk 64. `sub_chunk = 16` is
  the config field; the default solve is blocked 16×16 substitution
  (`SolveMode::Blocked` in `chunkwise.rs`), not a separate CUDA sub-chunk kernel.
- **Train:** chunked WY in `chunkwise::forward`, initial state `None` on each
  call. Triangular factor via nilpotent sum or blocked substitution. Env
  `SI_GDN2_SOLVE` selects `series`, `series64`, `row`/`substitution`, or the
  default blocked mode.
- **Decode:** `recurrent::step`, f32 state, one token, state returned to the
  caller (`Gdn2Layer::forward_decode`).
- **Stability in the proof:** T1.2 is only the symmetric erase. T1.3 assumes
  `ρ < 1` with the constant below. Rust `beta_guard` exists for the symmetric
  projection. Lean T1.4 (the Stable GDN-2 `r² = n·ν − a² ≥ 0` condition) is
  still optional and not a theorem in the tree.
- **T1.1 constant:** `‖x − (x·u) k‖ ≤ (1 + ‖k‖ ‖u‖) ‖x‖`
  (`Warmup.erase_expand`). The form `√(1+‖k‖²‖u‖²)` is false
  (`erase_sqrt_constant_counterexample`). v1.1 of the Lean plan wrote the
  square-root form. The proof replaced it. Do not cite the square root as the
  theorem.

### DCA

The implemented identity is the init case proved in `DCA.dca_init_identity`:
with the init weights, the combine step returns the last layer of the stack.
The GRN-v3 formula in v1.1 (`b = 1`, `w = 0` at init, retrofit-compatible with
a residual stack) is the story that theorem is about. FLOP overhead figures
for `d = 512, L = 24, T = 2K` in v1.1 were estimates for a model this repo
does not build (research preset is 9 layers, context 2048). They are not
measurements.

### Recurrent loop

Paper notes kept as **external** claims, not as results of this repo: an
optimum near `R = 4`, little gain after 3–4, warmup of 1000 steps, entropy
regularisation, pre-norm, bf16 compute with fp32 state, activation
checkpointing rather than truncated BPTT, history injection, depth
extrapolation, KV sharing "about −50% memory", self-speculative decoding.
Source named in v1.1: `github.com/ai-forever/OrbitLM`.

**What this repo actually does** with those ideas:

- Warmup minimum 1000 when the loop is enabled (ADR-0006, config validation).
- `exit_entropy_beta = 0.15` on the presets; the trainer adds `β · H(exit)`
  only when `exit_entropy_weight()` is positive (loop enabled and beta > 0).
- Learnable RMSNorm after each iteration (`LoopCore::post_norm`).
- AdaLN conditioning and lag-1 history on the research preset.
- Recompute policies `None`, `LoopOnly`, `EveryIteration` (`si-core` `Recompute`).
  `night_config.rs` selects `EveryIteration`.
- KV sharing across iterations is **not** implemented. The field
  `share_kv_cache` is unused. `state.rs` says a shared cache would mix keys
  from iteration `r−1` into iteration `r` and change the logits. Memory for
  the core is `O(1)` in context length because the state is per
  `(iteration, block)`, not because a cache is shared.
- The loop **does** re-run GDN layers every iteration, and it **does not**
  continue the SSM from the previous iteration. See SPEC §3.3.

### Multimodality

v1.1: frozen SigLIP-2 ViT plus a 2-layer GELU MLP is enough, and Qwen3.5's
3:1 hybrid is the pattern to copy.

The research preset follows that shape (`vision/mod.rs`, interval 4) and then
the text-run config turns vision off. No published SigLIP-2 checkpoint is
loaded. Details: SPEC §3.6.

## 3. Synthetic data and eval

v1.1 named BlenderProc (GPL-3.0), EEVEE Next timings, Kubric, Lance, Oxen,
Rerun, and an external harness (lmms-eval / lm-evaluation-harness), plus
benchmarks VSR, CLEVR+CoGenT, CLEVRER, CLEVR-ER, VSI-Bench, OmniSpatial,
MMSI-Bench, MindCube, SpatialEval.

**In the tree:** a Rust scene sampler, a generated `blender -b -P` script, an
EXR reader, and a validator (`si-data/src/blender/`). The eval crate is local
(`si-eval`), with a registry of seven SPEC §12 benchmarks, not lmms-eval.
BlenderProc, Kubric, Lance, Oxen, and Rerun are not dependencies. Scale
targets (10K–150K scenes) and benchmark files are not in git.

## 4. Lean 4

Toolchain pin in the repo: Lean v4.36.0 (`lean/spatial_intel/lean-toolchain`)
and mathlib v4.36.0 (`lakefile.toml`). This pass did not run `lake build`.

v1.1 said the chunk ≡ recurrent theorem was still unproved and was the
project's opening. That sentence is historical. The sources now state
`chunked_eq_recurrent` and `chunked_outs_eq_recurrent` with no `sorry` in the
Lean tree (search for `sorry` and `admit` is empty). Axiom audit commands are
the `#print axioms` lines in `MainTheorem.lean`; they were not re-executed
here.

Also in Lean, beyond the original four layers: block triangular solve
(`SolveTril.lean`), cross-entropy identities (`CE.lean`), recompute
(`Recompute.lean`), smooth clamp (`SmoothClamp.lean`), and norm bounds
(`FpBounds.lean`). STATUS.md lists two statements that are still not packaged
as single theorems (hard clamp; the f32 consequence of
`chunk_size · |decay_min| ≤ 80`).

Not in Lean, still: GRPO, FLOPs, a full IEEE-754 semantics. The numeric
tolerance lives in `si-kernels/src/plan.rs` `KERNELS` and in the verify-math
CLI default (`1e-10` on the f64 chunk gate; per-kernel tolerances are larger,
2e-3 or 5e-3).

TorchLean registration (arXiv:2602.22631) was optional. It is not done.

## 5. Budgets

v1.1's hardware sketch (4060 Ti 8 GB, 10–60M with checkpointing, vast.ai and
Kaggle prices) stays a planning note. Prices and "about 2–3 days" are not
re-measured in this pass. SPEC §13.3 keeps the same table and labels it as
planning.

Script defaults that mention a measured tok/s (`fresh1.sh` 1842,
`night_config.rs` 2382, comments in `chunkwise.rs`) are comments about past
local benches. `runs/` does not contain those benches.
