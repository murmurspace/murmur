# Reproducibility

**Version:** v1.1 · **Date:** 2026-12-04 · **Status:** what is in git, and what is only a record
**Russian mirror:** [reproducibility.ru.md](reproducibility.ru.md)

## What you can rebuild from this repository

| Component | Pin | File |
| --- | --- | --- |
| Rust | channel 1.100 | `rust/rust-toolchain.toml` |
| Rust dependencies | lockfile | `rust/Cargo.lock` |
| Burn / CubeCL | 0.22.1 / 0.11.4 | `rust/Cargo.toml`, `rust/Cargo.lock` |
| Lean | v4.36.0, mathlib v4.36.0 | `lean/spatial_intel/lean-toolchain`, `lakefile.toml`, `lake-manifest.json` |

```bash
cd rust && cargo build --release
cd rust && CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda
cd lean/spatial_intel && lake exe cache get && lake build
```

```bash
cd rust
cargo test --workspace
cargo run --release -p si-cli -- verify-math
```

`cargo test` was not executed while these docs were edited. A static count of
`#[test]` says the default workspace build compiles 367 tests, one of them
ignored. The method is in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). Older text in this file
said "365 passed".

`verify-math` compares the f64 reference to the chunked and recurrent forms
and to the kernel registry. The summary has 14 rows. A passing CPU run prints
OK=8, SKIP=6. A passing CUDA run with a device prints OK=12, SKIP=2. That
arithmetic is in `si-cli/src/commands/verify_math.rs` and `verify_kernels.rs`.
It was not re-run here. `FAIL > 0` is a non-zero exit (`gate_result`).

## What you cannot rebuild from git alone

`runs/` is gitignored. The only tracked file is [../runs/README.md](../runs/README.md).
`data/` is gitignored except [../data/README.md](../data/README.md).

The table below is a **record that earlier docs stated**. The numbers are not
in the scripts, not in a committed JSON file, and not in `runs/`. Do not treat
them as verified by this tree. They are kept so the record is not silently
deleted. sha256 strings in the same record cannot be checked either.

| Run | Script that exists | Recorded model note | Recorded data note | Recorded steps | Recorded tokens | Recorded wall time | Recorded best val ppl | Recorded skipped | Recorded non-finite grads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fresh1` | `rust/scripts/fresh1.sh` | text research preset | `data/corpus`, 369 105 docs / 96 406 563 tok, seed 2031 | 32 378 | 66 054 404 | 470.7 min | 12.64 | 0 | 0 |
| `fresh2` | `rust/scripts/fresh2.sh` | init from fresh1, lr 1e-4 | `data/corpus-fresh2`, 132 569 docs / 77 945 957 tok, seed 4242 | 8 085 | 16 530 465 | 123.9 min | 36.48 on its own split | 0 | 0 |

Recorded sha256 of `tokens.bin`, also unverifiable here:

- fresh1: `571d3c24cee74cb08179f417ac726c41b1af5dab9c9c6ef35bcd0432ec53740a`
- fresh2: `69ce738bbc6f7e80d9584939385bf38c17e66b3c06ddb211b4667c7b3b3ee399`

Recorded note that fresh2's validation split is not fresh1's: that sentence
was part of the same record. There is no `summary.json` to confirm it.

Recorded peak memory "1 361 051 648 B" is the same kind of figure.

### What the scripts actually set

`fresh1.sh` / `fresh2.sh` generate JSON by running `si-cli`'s `night_config`
example and then patching budget fields with `jq`. `night_config.rs`:

- starts from `ModelConfig::research()` and sets **`vision = None`**
- seq 512, micro-batch 4, warmup 1000, AdamW, cosine, `recompute: EveryIteration`
- `bf16: false`, `rl: None`

`fresh1.sh` then sets lr `0.0003`, seed from `MATHGEN_SEED` (default 2031),
`ckpt_every` 1000, `ckpt_keep` 5, `eval_every` 500. Default
`TOKENS_PER_SEC` in that script is 1842, and `MATHGEN` is 350000. Those
defaults are not the recorded "66 054 404 tokens" row. The token row depends
on a wall-clock budget (`HOURS`, default 8) times the tok/s default. This
pass did not execute the script.

The comment on `ModelConfig::research` says about 58M trainable **with** the
visual adapter. These scripts turn the adapter off. Calling the run "58M" is
the older docs' phrase, not `estimate_params` of the JSON the script writes.
`estimate_params` was not executed here.

`fresh1.sh` does not pass `--init-from`. `fresh2.sh` does: `TRAIN_ARGS` includes
`--init-from` pointing at `runs/fresh1/ckpt` (see the script), and the jq patch
sets `.train.lr = 0.0001`. The checkpoint directory itself is not in git, so
the flag is real and the weights it would load are not.

## Determinism

From the code, not from a bit-match experiment:

- mathgen and the scene sampler take a seed (`si-data`).
- `TrainConfig.seed` is on the run config (`night_config.rs` writes one).
- `verify-math` takes `--seed` (default `0xC0FFEE` in `VerifyMathArgs`) and a
  tolerance (default `1e-10` for the f64 chunk gate).
- GPU reduction order is not claimed to be bit-stable. The kernel tolerances
  in `si-kernels/src/plan.rs` are the contract (2e-3 or 5e-3).

A finished run would be described by its config, its seed, and a hash of
`tokens.bin`. `si prepare-data` writes `meta.json` with sha256
(`si-cli/src/commands/prepare_data/meta.rs`). No such file is committed.
