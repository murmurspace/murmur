# Murmur — certified small LM for spatial reasoning

**Version:** v0.1.0 · **Date:** 2026-12-04 · **Status:** research preview
**Russian version:** [README.ru.md](README.ru.md)

Murmur (SPATIAL INTELLIGENCE) is a Rust-first research stack for a small
multimodal language model that understands **space, mathematics and geometry**.
The working hypothesis, stated explicitly in the spec: *architectural mechanisms
— not parameter count — improve spatial reasoning in small models*
([docs/spec.md](docs/spec.md), `[HYPOTHESIS]`).

The linear-attention core (GDN-2) is **formally verified in Lean 4**
(chunked WY training form ≡ recurrent decode form for any chunk size, state
bounds, loop causality, DCA identity — 0 `sorry`), and the Rust/CubeCL
implementation is checked against an f64 reference by an executable gate
(`si verify-math`).

[![CI](https://github.com/orkrs/spatial-intelligence/actions/workflows/rust.yml/badge.svg)](https://github.com/orkrs/spatial-intelligence/actions/workflows/rust.yml)
[![Lean](https://github.com/orkrs/spatial-intelligence/actions/workflows/lean.yml/badge.svg)](https://github.com/orkrs/spatial-intelligence/actions/workflows/lean.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

## Status

| Check | Result (2026-12-04) |
|---|---|
| `cargo test --workspace` | 365 passed, 0 failed, 1 ignored |
| `si verify-math` (executable check of chunked ≡ recurrent) | CPU build: OK=8, FAIL=0, SKIP=6 · CUDA build: OK=12, FAIL=0, SKIP=2 |
| `lake build` (Lean 4, `lean/spatial_intel`) | 0 `sorry`; axioms ⊆ {propext, Classical.choice, Quot.sound} |
| Training run `fresh1` (58M model, 66.0M tokens) | best val ppl **12.64**, 0 skipped steps, 0 non-finite grad steps |
| Training run `fresh2` (+16.5M tokens, init from fresh1) | completed cleanly, see [docs/reproducibility.md](docs/reproducibility.md) |

Known limitations: inference currently runs a full forward per token (no KV-cache
decode path yet, ≈165 ms/token at 58M on RTX 4060 Ti); the vision encoder
(SigLIP-2) is wired but not yet trained; checkpoints are research checkpoints,
not production models. Details: [docs/reproducibility.md](docs/reproducibility.md),
[rust/README.md](rust/README.md).

## Quick start

```bash
git clone https://github.com/orkrs/spatial-intelligence.git
cd murmur/rust
cargo build --release                 # CPU backend (flex) by default
cargo test --workspace                # full test suite
cargo run --release -p si-cli -- verify-math   # CPU build: OK=8 FAIL=0 SKIP=6
cargo run --release -p si-cli -- train --help  # training CLI
```

GPU build (CUDA):

```bash
CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda
./target/release/si verify-math       # also checks #[cube] kernels
```

Training runs need prepared corpora (gitignored `data/`, rebuilt via
`si prepare-data`; source registry in [docs/datasets.md](docs/datasets.md)):

```bash
rust/scripts/fresh2.sh --dry-run      # validates run config without training
```

Formal proofs:

```bash
cd lean/spatial_intel && lake exe cache get && lake build   # 0 sorry
```

## Repository layout

```
murmur/
├── README.md            this file (en) · README.ru.md (ru mirror)
├── LICENSE              Apache-2.0 (all code, incl. lean/)
├── rust/                Rust workspace: 7 crates + CLI binary `si`
│   ├── crates/si-core       certified math core (f64 reference, no ML deps)
│   ├── crates/si-model      Burn model: GDN-2 + recurrent loop + DCA + SigLIP-2 adapter
│   ├── crates/si-kernels    CubeCL CUDA kernels + SIMT references
│   ├── crates/si-data       data pipeline, mathgen generator, dataset policy
│   ├── crates/si-train      SFT loop, checkpointing, GRPO
│   ├── crates/si-eval       benchmarks and metrics
│   ├── crates/si-cli        binary: prepare-data / train / bench / eval /
│   │                        gen-data / verify-math / generate / export
│   └── scripts/             run scripts (fresh1.sh, fresh2.sh, supervise-*.sh)
├── lean/spatial_intel/  Lean 4 proofs of the kernel equations (0 sorry)
├── docs/                spec, theory, dataset registry, reproducibility, ADRs, plans
├── data/  runs/         gitignored corpora and checkpoints (README stubs inside)
└── .github/workflows/   CI: rust, lean, security, docs
```

## Documentation

- [docs/spec.md](docs/spec.md) — research specification (facts vs hypotheses marked)
- [docs/reproducibility.md](docs/reproducibility.md) — runs, seeds, configs, metrics
- [docs/datasets.md](docs/datasets.md) — dataset registry: sources, licenses, decontamination
- [lean/spatial_intel/STATUS.md](lean/spatial_intel/STATUS.md) — theorem ↔ code certification map
- [rust/README.md](rust/README.md) — Rust stack in depth
- [docs/README.md](docs/README.md) — full docs index

## Citing

If you use this work, please cite it — see [CITATION.cff](CITATION.cff):

```bibtex
@software{murmur2026,
  title  = {Murmur: certified chunked≡recurrent GDN-2 and recurrent loops in a 58M spatial-reasoning LM},
  author = {{SPATIAL INTELLIGENCE project contributors}},
  year   = {2026},
  url    = {https://github.com/orkrs/spatial-intelligence}
}
```

## License

- Code (including `lean/`): **Apache-2.0** — [LICENSE](LICENSE)
- Documentation: **CC BY-SA 4.0** — [docs/LICENSE.md](docs/LICENSE.md)
- Data: per-source licenses, see [docs/datasets.md](docs/datasets.md); NC/ND
  sources are never redistributed. Model weights on HF Hub carry the license
  stated in their model card.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) (Conventional Commits, PR checklist,
ADR policy for architectural decisions) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
Security issues: see [SECURITY.md](SECURITY.md) — please do not open public issues
for vulnerabilities.
