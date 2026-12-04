# Reproducibility

**Version:** v1.0 · **Date:** 2026-12-04 · **Status:** final
**Russian mirror:** [reproducibility.ru.md](reproducibility.ru.md)

This document describes how to reproduce the training runs and checks of this
repository: toolchains, lock files, seeds, data checksums, expected metrics.

## Toolchains and locks (all committed)

| Component | Pin | File |
|---|---|---|
| Rust | 1.100 (via rustup) | `rust/rust-toolchain.toml` |
| Rust dependencies | exact | `rust/Cargo.lock` (committed) |
| Lean | v4.36.0 + mathlib v4.36.0 | `lean/spatial_intel/lean-toolchain`, `lake-manifest.json` |

Builds:

```bash
# CPU (CI, dev machines) — flex backend is the default feature
cd rust && cargo build --release

# GPU (CUDA)
cd rust && CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda

# Lean proofs
cd lean/spatial_intel && lake exe cache get && lake build
```

## Checks (regression gates)

```bash
cd rust
cargo test --workspace                              # 365 passed, 0 failed, 1 ignored (2026-12-04)
cargo run --release -p si-cli -- verify-math        # CPU build: OK=8 FAIL=0 SKIP=6; CUDA build: OK=12 FAIL=0 SKIP=2
```

`verify-math` is the executable gate for the Lean theorem T2.MAIN
(chunked ≡ recurrent): it compares the implementation against the f64 reference
in `si-core` on random configurations. `FAIL > 0` exits non-zero.

## Training runs

`runs/` is gitignored (checkpoints are GBs). Each run directory contains
`config.json`, `data/meta.json` (sha256 of `tokens.bin`/`tokenizer.json`),
`summary.json`, `history.json`, `train.log`, `ckpt/`.

| Run | Script | Model | Data | Steps | Tokens seen | Wall time | best val ppl | skipped | nonfinite grads |
|---|---|---|---|---|---|---|---|---|---|
| `fresh1` | `rust/scripts/fresh1.sh` (+ `supervise-fresh1.sh`) | 58M research preset | `data/corpus`: 369 105 docs / 96 406 563 tok (jsonl 68.6% + mathgen 31.4%, seed 2031) | 32 378 | 66 054 404 | 470.7 min | **12.64** | 0 | 0 |
| `fresh2` | `rust/scripts/fresh2.sh` (+ `supervise-fresh2.sh`) | same, `--init-from runs/fresh1/ckpt`, lr 1e-4 | `data/corpus-fresh2`: 132 569 docs / 77 945 957 tok (jsonl 88.9% + mathgen 11.1%, seed 4242) | 8 085 | 16 530 465 | 123.9 min | 36.48 (own val split) | 0 | 0 |

Notes:

- `fresh2` val ppl is **not comparable** to `fresh1`: it is measured on fresh2's
  own validation split (different data), not on fresh1's.
- Data integrity: `runs/fresh1/data/meta.json` → `tokens.bin`
  sha256 `571d3c24cee74cb08179f417ac726c41b1af5dab9c9c6ef35bcd0432ec53740a`;
  `runs/fresh2/data/meta.json` → `69ce738bbc6f7e80d9584939385bf38c17e66b3c06ddb211b4667c7b3b3ee399`.
- peak memory both runs: 1 361 051 648 B (burn pool probe).

### Key config fields (`runs/<run>/config.json`)

- model: vocab 16384 (BPE), d_model 512, 9 layers, full attention every 4th
  layer, 8 heads / 2 KV heads; GDN-2: chunk 64 / sub-chunk 16, decay clamp
  [-0.5, 0], state f32, beta_guard on; DCA enabled (first/last 2 layers);
  recurrent loop over layers 4–8, R=4 at train (randomized ∈ {2,3,4}),
  AdaLN conditioning, lag-1 history state; `vision: null`.
- train: seq 512, micro-batch 4, AdamW lr 3e-4 (fresh1) / 1e-4 (fresh2), cosine
  with min-lr ratio 0.1, **warmup 1000 steps** (hard minimum for loop models,
  see ADR-0006), grad clip 1.0, recompute `every_iteration`, ckpt every 1000,
  keep 5; seeds 2031 (fresh1) / 4242 (fresh2).

### Run scripts and env overrides

Scripts in `rust/scripts/` accept env overrides, e.g.:

```bash
HOURS=10 TOKENS_PER_SEC=2300 MATHGEN=100000 MATHGEN_SEED=4242 SEQ_LEN=512 MICRO_BATCH=4 \
  bash rust/scripts/fresh2.sh --dry-run     # validates config without training
```

`--dry-run` runs `si train --config … --dry-run` and prints the resolved config;
it still requires the data directory to exist (build corpora first with
`si prepare-data`, see `docs/datasets.md`).

## Determinism and seeds

- **Deterministic given the seed:** mathgen/spatialgen data generation
  (`MATHGEN_SEED` / config `seed`), weight init, data order, LR schedule.
- **Not bit-deterministic:** CUDA kernel atomics and reduction order on GPU
  (TF32/fp32 accumulation differences); therefore `verify-math` uses tolerances
  and run metrics are compared with tolerance, not bit-exact.
- Every run config carries `seed`, and `data/meta.json` carries sha256 of the
  token stream — a run is reproducible from (config, seed, data hash).
