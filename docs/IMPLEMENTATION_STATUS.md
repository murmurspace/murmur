# Implementation status

**Version:** v1.0 · **Date:** 2026-12-04 · **Status:** source of truth for "what the tree does"
**Russian mirror:** [IMPLEMENTATION_STATUS.ru.md](IMPLEMENTATION_STATUS.ru.md)

This file is the single map from the research specification
([SPEC.md](../SPEC.md)) to the code. Other documents should agree with it.
Where an older note disagrees, this file wins.

Nothing here was measured by re-running the suite. The workspace pins Rust
1.100 (`rust/rust-toolchain.toml`, edition 2024). The machine used for this
pass had rustc 1.83, so `cargo test` and `si verify-math` were not executed,
and `lake build` was not executed. Counts below are from reading the sources.
Search commands are named. Inferred motives are marked **(inferred)**.

## Status words

| Marker | Meaning |
| --- | --- |
| Implemented | The spec item exists in code and matches the spec's description |
| Implemented differently | The item exists, but the behaviour or the stack is not what the spec text says |
| Partial | A real subset exists; the rest of the item does not |
| Not implemented (planned) | Specified or expected, and absent. Kept on purpose |

## What "certified" means here

Lean 4 checks **kernel identities over the reals**: chunked WY versus the
recurrent step, a state-growth bound under an explicit contraction hypothesis,
loop causality and a geometric loop bound, and the DCA init identity. The Rust
gate `si verify-math` checks the f64 reference in `si-core` (and, on a CUDA
build, some `#[cube]` kernels) against those equations, inside numeric
tolerances.

That is not a certificate of reasoning quality, of benchmark scores, of
training stability in IEEE-754, or of a trained checkpoint. There is no
trained checkpoint in git (`runs/` tracks only [runs/README.md](../runs/README.md)).

`sorry` / `admit`: a search of `lean/spatial_intel/**/*.lean` found none.
The axiom list is whatever `#print axioms` in
`lean/spatial_intel/SpatialIntel/MainTheorem.lean` prints at build time. This
pass did not compile Lean, so that list was not re-checked. The source's own
comment expects a subset of `{propext, Classical.choice, Quot.sound}`.

## How the test total was counted

`#[test]` attributes under `rust/`, excluding `target/`, after stripping `//`
line comments and `/* */` block comments:

| Bucket | Count | Where |
| --- | --- | --- |
| All `#[test]` attributes | 374 | `rust/**/*.rs` |
| Compiled only with `--features cuda` | 6 | `si-kernels/src/cuda/mod.rs` (5; module is `#[cfg(feature = "cuda")]` in `si-kernels/src/lib.rs`); `si-cli/src/commands/verify_gpu.rs` (1; module is `#[cfg(feature = "cuda")]` in `si-cli/src/commands/mod.rs`) |
| Compiled only with `--features ce_chunked` | 1 | `si-train/src/trainer.rs`, `recompute_hidden_head_loss_matches_dense_reference` |
| Default `cargo test --workspace` set | 367 | 374 − 6 − 1 |
| `#[ignore]` inside that set | 1 | `si-data/src/mathgen/mod.rs`, `template_uniqueness_report` (`#[ignore = "замер на полном объёме: задаётся MATHGEN_TOTAL"]`) |

A green default run would therefore report **366 passed, 0 failed, 1 ignored**
if every compiled test passes. There are no rustdoc tests: every documentation
fence is `text` or `json`. Examples contain no `#[test]`. `cargo test` does
not build examples unless asked.

The root README and the comment in `.github/workflows/rust.yml` say
**365 passed, 1 ignored**. `rust/README.md` said **299**. Neither matches this
static count. The gap of one versus 365 is not explained by a log in the
repository. This change does not edit the workflow (CI and configs stay as
they are).

## `si verify-math` row arithmetic

Not re-run. The summary is built in `si-cli/src/commands/verify_math.rs`
(`run`) plus `verify_kernels.rs` (`check_registry`).

Rows, in order:

1. One row, `T2.MAIN chunked == recurrent (state+outs)`. State and outputs are
   one gate (`chunked_gate`), not two lines.
2. Two rows per entry of `si_kernels::plan::KERNELS` (6 kernels): `[simt]` and
   `[cuda]`.
3. One row, `DCA init identity (T4.1)`.

That is 14 rows. `T1.3` is printed only with `--all` and is not a summary row.

Without the `cuda` feature, all six `[cuda]` rows are `SKIP` and the other
eight run on CPU. A fully passing CPU build therefore prints **OK=8, SKIP=6**.
With the `cuda` feature, `chunk_wu` and `chunk_out` stay `SKIP` because they
have no `#[cube]` kernel (`verify_kernels.rs` sets that skip unconditionally).
The other four `[cuda]` rows run only if the CubeCL client opens. A fully
passing CUDA run with a live device therefore prints **OK=12, SKIP=2**. If the
device does not open, those four rows skip as well. The 2026-12-04 note in the
workflow comment is a past measurement, not a log stored in this tree.

## Matrix

### Stack

| Spec item | Status | Code | Notes |
| --- | --- | --- | --- |
| Rust pipeline for model, train, data, synthetic scenes, eval, RL | Partial | workspace crates in `rust/Cargo.toml` | Seven crates. RL is a library, not a command. Distributed training is absent. |
| Python only as glue | Implemented differently | `si-data/src/blender/mod.rs` `BlenderRunner`, `render_script` | Blender is an external process (`blender -b -P`), not a `pyo3` dependency. `Cargo.toml` says a pyo3 bridge would be added in the PR that needs it. SymPy is not called (`si-data/src/lib.rs`). |
| Burn 0.18/0.19 (SPEC §13.1) or Burn 0.20 (THEORY §1) | Implemented differently | `rust/Cargo.toml` `burn = 0.22.1`; `rust/Cargo.lock` burn 0.22.1, cubecl 0.11.4 | ADR-0001 and `rust/docs/burn-0.22-migration-plan.md` record the 0.22 migration. **(inferred)** the older version numbers are leftovers from notes written before that migration. |
| CubeCL kernels, version pinned | Partial | `si-kernels/src/cuda/mod.rs`; pin in `rust/Cargo.toml` (`cubecl = 0.11`) | Four `#[cube(launch)]` kernels. Two registry entries have no CUDA kernel. See kernels. |
| Custom backward / checkpoint | Implemented | `si-model/src/model.rs` `forward_backward_recompute`; `si-train` recompute policy; Lean `Recompute.lean` | Segment recompute is the training backward used by `Trainer`. Burn's stock `Learner` is intentionally not enabled (`si-train/Cargo.toml`). |
| Checkpoint and resume | Implemented | `si-train/src/checkpoint.rs`, `si-train/src/trainer.rs` | Code exists. No checkpoint bytes are committed. |
| candle or mistral.rs for inference | Not implemented (planned) | — | THEORY §1 suggested them. Generation is Burn: `si generate` → `SpatialIntel::forward_logits_decode`. No such dependency in the workspace manifests. **(inferred)** one stack was kept so train and decode share a module. |

### GDN-2 and the proofs

| Spec item | Status | Code | Notes |
| --- | --- | --- | --- |
| GDN-2 layer: projections, short conv, L2-norm of q/k, channel-wise erase, write gate, decay | Implemented | `si-model/src/nn/gdn2/mod.rs` `prepare`, `forward_train`, `forward_decode`; config `Gdn2Config` in `si-core/src/config.rs` | Decay is `soft_clamp` into `[decay_min, decay_max]` with `decay_max = 0` on both presets. State is f32 (`chunkwise::forward`). |
| Chunked WY training form | Implemented | `si-model/src/nn/gdn2/chunkwise.rs` `forward`; reference `si-core/src/math/chunk.rs` | Default triangular solve is `SolveMode::Blocked` unless `SI_GDN2_SOLVE` is set (`solve_mode`). Comments in that file quote local tok/s figures; those benches are not in `runs/`. |
| Recurrent step | Implemented | `si-model/src/nn/gdn2/recurrent.rs`; `si-core` `gdn2_step` path via `math/step.rs` | Used by decode, and by the f64 reference. |
| Chunked ≡ recurrent for any chunk size | Implemented | Lean `ChunkEquiv.chunked_eq_recurrent`, `chunked_outs_eq_recurrent`, `wy_chunk_outs`; Rust `si-core/tests/chunked_eq_recurrent.rs` | Identity over ℝ in Lean. Numeric gate is `si verify-math`, not a proof of float rounding. |
| T1.1 erase growth bound | Implemented differently | Lean `Warmup.erase_expand` | The proved bound is `‖x − (x·u) k‖ ≤ (1 + ‖k‖ ‖u‖) ‖x‖`. The older plan statement `√(1+‖k‖²‖u‖²)` is **false**; `Warmup.erase_sqrt_constant_counterexample` is the counterexample. `StateBounds.state_bound` uses the `1 + ‖k‖‖u‖` constant. The Lean file says the plan's rule was to reformulate a false statement rather than weaken the claim. |
| T1.2 symmetric non-expansion | Implemented | `Warmup.erase_nonexpansive_symm`; `si-core` `beta_guard` | Only the symmetric case `u = βk` with `0 ≤ β‖k‖² ≤ 2`. |
| T1.3 state bound | Implemented | `StateBounds.state_bound` | Query-wise, under `ρ < 1` written with `1 + ‖k‖‖u‖`, plus a bound on `‖k‖‖wv‖`. It is a hypothesis, not something the training step enforces by itself. |
| T1.4 beta_guard of Stable GDN-2 as a Lean theorem | Not implemented (planned) | Rust `beta_guard` exists; LEAN_PLAN lists T1.4 as optional | No theorem of that name was found. `beta_guard` in Rust is the engineering projection. |
| `#[cube]` `recurrent_step`, `chunk_kkt`, `solve_tril`, `chunk_state_step` | Implemented | `si-kernels/src/cuda/mod.rs` | Same equations as `si-kernels/src/simt.rs`. Not on the default training path. |
| `#[cube]` `chunk_wu`, `chunk_out` | Not implemented (planned) | SIMT: `si-kernels/src/simt.rs` `chunk_wu`, `chunk_out`. Reference: `si-core/src/math/chunk.rs` `chunk_wu`, `chunk_outs` | `verify_kernels.rs` skips CUDA for both. Comment: `W` is not materialised in `chunk_state_step` (`E = U − W S` is). Registry string for `chunk_out` in `plan.rs` still says general `C` is only numeric; Lean `wy_chunk_outs` is stated for a general chunk. The string is stale; this PR does not edit Rust. |
| Fused CubeCL path as the training default | Not implemented (planned) | `si-model` features `fused`, `fused-kernels` default off (`si-model/Cargo.toml`) | Default train/eval graph is Burn tensor ops in `si-model`. |
| Sub-chunk scale (`SubChunkScale`) | Not implemented (planned) | Defined in `si-core/src/math/chunk.rs` | Not wired into the Burn chunked path. Comment in the old rust README matches the code. |

### Loop, history, DCA

| Spec item | Status | Code | Notes |
| --- | --- | --- | --- |
| Recurrent loop, `R` iterations of the middle blocks | Implemented | `LoopCore::forward_with_exit` in `si-model/src/nn/loop_core.rs`; presets in `ModelConfig::research` (`core_start = 4`, `core_end = 8`, `n_iter_train = 4`, choices `{2,3,4}`) | See the loop paragraph below. `R = 1` is rejected when the loop is enabled (`LoopConfig::validate`). |
| GDN state carried across loop iterations | Implemented differently | `Gdn2Layer::forward_train` passes `state: None` into `chunkwise::forward` | Each iteration **re-runs** the core blocks, including GDN, on the current hidden sequence. Each of those scans **starts at zero**. The SSM is not the continuation of iteration `r−1`. What carries is the hidden sequence, the lag-1 mix (`iteration_tail`), and the DCA history (`history.push` inside the iteration). The decode path stores state **per (iteration, block)** and writes it across **tokens**, which matches "R independent passes" (`LoopCore::forward_decode` doc comment). |
| History state (lag-1) | Implemented | `LoopCore::history_mix`, `HistoryStateMode` | `λ` is `exp` of a clamped log (`HISTORY_LAMBDA_LOG_CLAMP = 8`). Contribution to spatial reasoning is not measured. |
| Loop conditioning (AdaLN) | Implemented | `LoopCore::modulation` | `AdaLn`, `Additive`, and `None` exist. Research preset uses `AdaLn`. |
| Exit gate and entropy term `β · H(exit)` | Implemented | `LoopCore::exit_logit`; `LoopConfig::exit_entropy_weight`; `si-train/src/trainer.rs` | Research preset sets `exit_entropy_beta = 0.15` and the loop is enabled, so the trainer adds the term. Prototype sets the same beta but the loop is **off**, and `exit_entropy_weight` returns 0 (`si-core/src/config.rs`). |
| KV cache shared across loop iterations | Not implemented (planned) | Field `LoopConfig::share_kv_cache` (true on both presets) | Not read. `si-model/src/state.rs` says why a shared cache would change the logits, and that a grep of model/train/cli found no use. That explanation is a code comment, not a separate design doc. |
| LR warmup ≥ 1000 for loop models | Implemented | `MIN_LOOP_WARMUP` in `si-train/src/error.rs`, checked in `si-train/src/trainer.rs` when the loop is enabled; `night_config.rs` sets `warmup_steps: 1_000`; ADR-0006 | The check is in the trainer, not in `si-core`. |
| DCA layer | Implemented | `si-model/src/nn/dca.rs`; `TransformerBlock::new` | On when `dca.enabled` and the layer index matches `every_n_layers`. Research preset: enabled, every layer, `k_first = k_last = 2`. Prototype: **disabled**. |
| DCA init identity | Implemented | Lean `DCA.dca_init_identity`; `dca_init_weights` in `si-core`; zero `out_proj` path described in `nn/dca.rs` | Checked by `verify-math` row T4.1 against the f64 reference. Paper speed/PPL claims are not measurements of this repo. |
| Depth extrapolation at inference | Partial | `si generate --n-iter`; `ModelConfig.rec.n_iter_eval` | The CLI can override `R`. No experiment in git shows that a larger `R` helps reasoning. |

### Loop behaviour, stated once

`LoopCore::forward_with_exit` (`loop_core.rs`) loops `r in 0..n_iter`. Inside, every core `TransformerBlock::forward` runs again. A GDN block calls `forward_train` → `chunkwise::forward(..., None, chunk_size)`, so the recurrent state of that pass is a fresh scan of the sequence, not the state left by the previous iteration. After the blocks, `iteration_tail` applies a learnable RMSNorm and `h + λ·(h_prev − h_prev2)` when history mode is lag-1. `history.push` runs per block per iteration, so later iterations see earlier iterations' outputs as DCA context.

`LoopCore::forward_decode` does the same nesting, but `states[r][j]` is updated by `TransformerBlock::forward_decode` → `Gdn2Layer::forward_decode`, which returns a new `Gdn2State`. That write is **across tokens of one iteration**, not across iterations of one token. `state.rs` records the reason: one shared SSM would make iteration `r` continue iteration `r−1` for the same token, and the full forward does not do that.

### Vision, data, training stages

| Spec item | Status | Code | Notes |
| --- | --- | --- | --- |
| SigLIP-2-shaped tower + pixel-shuffle + MLP | Partial | `si-model/src/vision/mod.rs` `Siglip2Tower`, `VisionAdapter`; `ModelConfig::research` `vision: Some(...)` | Forward detaches the tower (`Siglip2Tower::forward`). Weights are whatever `new` initialises. There is no loader from `google/siglip2-base-patch16-512`. `encoder_id` is a string on the config, not a download. |
| Frozen encoder during training | Partial | `detach` in `Siglip2Tower::forward`; `ParamSummary::trainable` subtracts the tower when `freeze_encoder` | The math of "frozen" is the detach. No training run in git exercises it. |
| Text-only runs with `vision: null` | Implemented | `si-cli/examples/night_config.rs` sets `model.vision = None`; `fresh1.sh` / `fresh2.sh` build config from that example | The comment in `night_config.rs` gives the reason: `si train` reads `tokens.bin` only, and Blender QA is not yet something the trainer consumes. **The ≈58M comment on `ModelConfig::research` includes the trainable visual adapter.** Text runs drop that adapter. This pass did not execute `estimate_params`. The test `research_preset_is_in_30_60m_budget` only checks that full `research()` (vision on) lies in 30–60M trainable. |
| `si train` image path | Not implemented (planned) | `si-cli/src/commands/train.rs` has no image/vision input | Stage 2 (visual alignment) and stage 3 (spatial training) have no trainer entry. |
| Stage 1 text/math SFT loop | Partial | `si-cli` `train`; `si-train/src/trainer.rs`; `si prepare-data`; `si-data` mathgen | The loop, the data prep, and mathgen exist. Corpora and logs are gitignored (`data/README.md`, `runs/README.md`). |
| Stage 4 as a separate SFT phase | Partial | The same `si train` command | There is one supervised loop, not a distinct stage-4 binary. |
| Stage 5 GRPO | Partial | `si-train/src/grpo.rs` `GrpoTrainer`, `advantages`, `clipped_objective`, `kl_k3` | No `grpo` variant in `si-cli/src/main.rs` `Command`. `RunConfig.rl` can be `None` (`night_config.rs` sets `rl: None`). |
| SymPy / HF Math-Verify | Not implemented (planned) | Trait `SymbolicVerifier` in `grpo.rs` | Doc comment: the implementation lives in an external process. `si-data` says SymPy is not called; mathgen has its own checker (`mathgen::verify`). |
| Ablations A–I | Not implemented (planned) | `si-eval/src/lib.rs` mentions comparing configurations A–I | SPEC §4 names the set and does not list nine configs. No runner, no result files. |
| Spatial benchmarks executed | Not implemented (planned) | Registry and harness: `si-eval/src/harness.rs` `REGISTRY` (7 names); CLI `si eval` | `load_benchmark` reads local JSONL and errors if the file is missing. No benchmark JSONL is committed. No scores are committed. |
| Blender synthetic scale 10K → 150K | Partial | `si gen-data`; `si-data/src/blender/` | Code generates a manifest, a Python script, and can launch Blender and validate EXR. `data/` in git is only `data/README.md`. `docs/datasets.md` mentions `data/scenes-pilot/`; that directory is not in the tree. |
| Dataset corpora named in SPEC §7 | Partial | Registry `docs/datasets.md`; prep `si prepare-data` | The registry describes an intended local layout. Those files are not in git. License and decontamination policy in the registry and ADR-0003/0004 is documentation, not a proof the files were filtered. |
| Reproducibility numbers (ppl 12.64, token counts, sha256) | Not implemented (planned) | Scripts `rust/scripts/fresh1.sh`, `fresh2.sh` exist | The figures appear only in docs (and in plans that quote the docs). They are **not** in `runs/`, not in the scripts, and not in JSON fixtures. Treat them as an unverifiable record. See [reproducibility.md](reproducibility.md). |
| Efficiency numbers (MFU, tok/s, 165 ms/token) | Not implemented (planned) | `si bench` exists (`si-cli/src/commands/bench.rs`). `si generate` prints ms/token at runtime (`generate.rs`) | No bench log is committed. The old "≈165 ms/token" sentence is not a constant in the source. Script defaults `TOKENS_PER_SEC` (1842 in `fresh1.sh`, 2382 in `night_config.rs`) and comments in `chunkwise.rs` are claims about past local benches. |

### Decode path

| Spec item | Status | Code | Notes |
| --- | --- | --- | --- |
| Incremental decode with recurrent state and attention KV | Implemented | `SpatialIntel::forward_logits_decode` (`model.rs`); `ModelState` (`state.rs`); `si generate` default path `generate_incremental` | GDN state size does not grow with context. Attention KV does (`state.rs` table). Prompt is prefilled token by token. |
| Full forward per generated token | Implemented | `generate_full_forward`, flag `--no-cache` | Kept for comparison. It is not the default. |
| Logit equivalence of the two paths | Implemented | `si-model/tests/decode_equivalence.rs` | The test's own header states tolerance `1e-4` on a small config (prompt 64, last 32 positions, loop of 3). This pass did not run it. |
| Old claim "decode is dead code, ~165 ms/token" | Implemented differently | The claim was in `README.md` and `rust/README.md` | The code no longer matches that claim. The timing is not reproduced here, so it is not restated as a current measurement. |

### CLI

`si-cli/src/main.rs` `Command`: `prepare-data`, `train`, `bench`, `eval`, `gen-data`, `verify-math`, `generate`, `export`.

`verify-kernels` and `verify-gpu` are modules called by `verify-math`, not subcommands. `verify-gpu` is compiled only with `--features cuda`.

### Lean file map

`LEAN_PLAN.md` (historical) lists eight theorem files. The tree also has `Basic.lean`, `ChunkAppend.lean`, `ChunkOuts.lean`, `SolveTril.lean`, `CE.lean`, `Recompute.lean`, `FpBounds.lean`, `SmoothClamp.lean`. `lean/spatial_intel/STATUS.md` is the theorem list. Two statements STATUS still calls unstated: a hard-clamp limit theorem, and a single theorem packaging `chunk_size · |decay_min| ≤ 80` into an f32 bound. The ingredients are named there. This pass did not re-prove them.

## Repository visibility

The git remote is `https://github.com/murmurspace/murmur`. The owner describes the repository as private for now. Actions badge images are omitted from the README because they do not render for anonymous readers of a private repository. Links in `SUPPORT.md` point at that same GitHub URL; they assume the reader can open the private repo.
