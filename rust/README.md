# Murmur — Rust workspace

**Version:** v1.2 · **Date:** 2026-12-04 · **Status:** matches the crates
**Russian mirror:** [README.ru.md](README.ru.md)
**Spec:** [../SPEC.md](../SPEC.md) · **Status matrix:** [../docs/IMPLEMENTATION_STATUS.md](../docs/IMPLEMENTATION_STATUS.md)

The second project goal is a Rust pipeline: model, training, data, synthetic
scenes, validation, benchmarks, and an RL library. Python is the script that
Blender runs, generated from Rust (`si-data/src/blender/mod.rs`).

Versions in `Cargo.toml` / `Cargo.lock`: **Burn 0.22.1**, **CubeCL 0.11.4**.
Not Burn 0.20. The workspace Rust channel is 1.100 (`rust-toolchain.toml`).

## What a default test run contains

`#[test]` attributes were counted by scanning `rust/**/*.rs` (no `target/`),
after stripping comments. Detail and the cuda / `ce_chunked` exclusions:
[../docs/IMPLEMENTATION_STATUS.md](../docs/IMPLEMENTATION_STATUS.md).

Default `cargo test --workspace` compiles **367** tests, **1** ignored
(`template_uniqueness_report`). A green run would report **366 passed, 0
failed, 1 ignored**. This file used to say 299. The root README used to say
365. Neither matches the current sources. `cargo test` was not executed for
this edit.

`si verify-math` builds 14 summary rows (`verify_math.rs`, `verify_kernels.rs`).
Passing CPU build: OK=8, SKIP=6. Passing CUDA build with a device: OK=12,
SKIP=2, because `chunk_wu` and `chunk_out` have no `#[cube]` body. Not re-run
here. `lake build` was not re-run; the Lean tree has no `sorry` / `admit` text.

## Crate map

```text
rust/
├── crates/
│   ├── si-core     f64 reference (no Burn)
│   ├── si-model    Burn: GDN-2 chunked + recurrent, loop, DCA, vision tower
│   ├── si-kernels  SIMT references + #[cube] kernels (feature cuda)
│   ├── si-data     Blender manifests, mathgen, dataset policy, splits
│   ├── si-train    SFT step, checkpoints, GRPO library
│   ├── si-eval     harness and metrics
│   └── si-cli      binary `si`
└── Cargo.toml
```

`si-core` does not depend on Burn or on datasets. `si-model` does not depend
on the optimizer. `si-train` calls the model; it does not reimplement the
GDN step. `si-data` is the only generator of scene ground truth. `si gen-data`
calls it. Two generators would let answers drift from the picture.

`si` subcommands (`si-cli/src/main.rs`): `prepare-data`, `train`, `bench`,
`eval`, `gen-data`, `verify-math`, `generate`, `export`. `verify-kernels` and
`verify-gpu` are modules used by `verify-math`, not separate commands.
`verify-gpu` exists only in a `cuda` build.

## What the proofs line up with

| Statement | Lean | Rust |
| --- | --- | --- |
| Chunked WY ≡ recurrent step, any chunk length, state and outputs | `ChunkEquiv.chunked_eq_recurrent`, `chunked_outs_eq_recurrent`, `wy_chunk_outs` | `si_core::math` chunk/recurrent; `si_model::nn::gdn2::{chunkwise, recurrent}` |
| State bound when `ρ = e^g (1 + ‖k‖ ‖u‖) < 1` | `StateBounds.state_bound` | `si_core::math::ContractionCertificate` |
| Erase growth `1 + ‖k‖ ‖u‖`, not the square root | `Warmup.erase_expand` | `si_core::math::erase_expand_bound` |
| Symmetric erase does not expand, `u = βk`, `β‖k‖² ≤ 2` | `Warmup.erase_nonexpansive_symm` | `si_core::math::beta_guard` |
| Loop growth bound and causality | `Loop.loop_bound`, `loop_causal` | `si_core::math` loop helpers |
| DCA returns the last layer at init | `DCA.dca_init_identity` | `dca_init_weights`, `nn::dca` |
| Surrogate backward / recompute | `Recompute.lean` | `SpatialIntel::forward_backward_recompute` |

`plan.rs` still describes `chunk_out` as proved only for `C = 1, 2` with the
general case numeric. `ChunkEquiv.wy_chunk_outs` is stated for a general
chunk. The registry string is stale. This docs change does not edit Rust.

## Model

```text
tokens ──▶ Embedding ─┬─▶ pre blocks ─▶ core blocks × R ─▶ post blocks ─▶ RMSNorm ─▶ tied lm_head
image  ──▶ SigLIP-shaped ViT (detach) ─▶ pixel-shuffle ─▶ MLP ─┘   (only if config.vision is Some and an image tensor is passed)
```

- **GDN-2** (`nn::gdn2`). Training calls `forward_train` → `chunkwise::forward`
  with `state: None`. Decode calls `forward_decode` and returns a new
  `Gdn2State`.
- **Loop** (`nn::loop_core`). The middle blocks run `R` times. Each iteration
  **re-runs** GDN (and attention) on the current hidden sequence and **starts
  the GDN scan at zero**. The SSM is not continued from iteration `r−1` into
  `r`. The hidden vector, lag-1 history (`iteration_tail` / `history_mix`),
  and the DCA history (`history.push` inside the loop) do carry.
  Decode stores `states[r][j]` and writes GDN state **across tokens of that
  iteration** (`forward_decode`). The comment on that function says a single
  shared state would make iteration `r` a continuation of `r−1` for the same
  token, which the full forward does not do.
- **`share_kv_cache`** is on the config and unused (`state.rs`).
- **DCA** (`nn::dca`). Research preset enables it. Prototype does not.
- **Full attention** every `full_attention_interval` layer (4 on both presets),
  GQA + RoPE.
- **Vision** (`vision`). Research preset constructs a tower. `night_config.rs`
  then sets `vision: None` because `si train` reads `tokens.bin` only. No
  function loads `google/siglip2-base-patch16-512`. The "≈58M trainable"
  comment on `ModelConfig::research` **includes** the trainable adapter.
  Text runs are that preset minus vision. `estimate_params` was not executed
  for these docs. The unit test only checks that full `research()` is inside
  30–60M trainable.

Presets: `ModelConfig::prototype`, `ModelConfig::research` (`si-core/src/config.rs`).

## Decode

`si generate` is incremental unless `--no-cache`:

- `generate_incremental` → `SpatialIntel::forward_logits_decode` and
  `ModelState` (`si-cli/src/commands/generate.rs`, `si-model/src/model.rs`,
  `si-model/src/state.rs`).
- `generate_full_forward` is the full sequence every token.
- `si-model/tests/decode_equivalence.rs` compares them on a small config
  (tolerance stated in the test: 1e-4). Not re-run here.

GDN state does not grow with context length. Attention KV does. There is no
"165 ms/token" constant in the source. The command prints ms/token when it runs.

## Invariants

1. GDN state stays f32 (`chunkwise::forward`, `Gdn2State::zeros`).
2. `g` is soft-clamped into `[decay_min, decay_max]` with `decay_max ≤ 0`.
   Hard clamp is forbidden (ADR-0005). `Gdn2Config::validate` also requires
   `chunk_size · |decay_min| ≤ 80` (`DECAY_SIGMA_LIMIT`).
3. Chunked and recurrent forms are supposed to match. A gap past tolerance is
   a bug (ADR-0002), not an approximation. The Lean statement is exact
   arithmetic; the gate is numeric.
4. Loop models need warmup ≥ 1000 (`LoopConfig` / train validation, ADR-0006).
5. Split assignment must not leak test into train
   (`si_data::manifest::assign_split`, `si_data::datasets::check_no_leakage`).
6. GRPO rewards are for correctness, units, and constraints (`si-train/src/grpo.rs`).
   There is no `si grpo` command.

## Kernels

`si_kernels::plan::KERNELS`:

| Name | SIMT | `#[cube]` |
| --- | --- | --- |
| `recurrent_step` | yes | yes (`cuda/mod.rs`) |
| `chunk_kkt` | yes | yes |
| `solve_tril` | yes | yes |
| `chunk_state_scan` | `simt::chunk_state_step` | `chunk_state_step` |
| `chunk_wu` | yes | no |
| `chunk_out` | yes | no |

Default training does not call these. It uses Burn tensors in `si-model`.
Optional features `fused` and `fused-kernels` are off. Chunked CE
(`ce_chunked` on `si-train`) is off. Default triangular solve is
`SolveMode::Blocked` unless `SI_GDN2_SOLVE` says otherwise (`chunkwise.rs`).

## Checks

```bash
cd rust
cargo test --workspace
cargo run -p si-cli -- verify-math
```

CUDA build adds the four `#[cube]` rows inside `verify-math`. It does not add
a `verify-gpu` subcommand.

## Known gaps

| Gap | Where it shows |
| --- | --- |
| Burn / CubeCL API drift | pins in `Cargo.toml`; re-run `verify-math` after a bump |
| `SubChunkScale` | defined in `si-core` `math/chunk.rs`, not used by `chunkwise::forward` |
| `e^{±σ}` overflow if decay is not clamped | `DECAY_SIGMA_LIMIT`, soft clamp |
| SigLIP-2 published weights | not loaded |
| `si train` images | no input path in `commands/train.rs` |
| GRPO CLI and SymPy process | library and trait only |
| Ablations A–I, benchmark scores | harness only |
| Run logs and the ppl figures in older docs | not in `runs/` |
| Comments that quote tok/s (1842, 908, 246, 2152) | comments in `chunkwise.rs`, not files under `runs/` |

`rust/docs/*.md` are working notes (API extracts, perf write-ups). They are
not this status page. Several quote local bench numbers that are not committed
as artifacts.
