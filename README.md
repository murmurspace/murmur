<!-- markdownlint-disable MD041 -->

<!-- Murmur Labs README header. Banner files live in .github/assets/. -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/readme-banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/readme-banner-light.png">
  <img alt="Murmur Labs: depth from iteration, not from parameters." src=".github/assets/readme-banner-dark.png" width="100%">
</picture>

<p align="center">
  <a href="https://orkrs.github.io/murmur-site-preview/">site preview</a> ·
  <a href="https://github.com/murmurspace">GitHub</a>
</p>

<!-- Animated variant (loops, under 2 MB) is at .github/assets/header.gif. Not shown. -->
<!-- <img alt="" src=".github/assets/header.gif" width="100%"> -->

**Version:** v0.1.0 · **Date:** 2026-12-04 · **Status:** research preview
**Russian version:** [README.ru.md](README.ru.md)

Murmur (SPATIAL INTELLIGENCE) is a Rust research stack for a small language
model aimed at space, mathematics, and geometry. The banner tagline, "Depth
from iteration, not from parameters.", names the hypothesis, stated as a
hypothesis in the spec: architectural mechanisms rather than parameter
count are what move spatial reasoning in a small model
([SPEC.md](SPEC.md), section 2, `[HYPOTHESIS]`). Looping-beats-scaling
remains that hypothesis, pending ablations. It is not a result.

What is formally checked is the **kernel**, not the quality of the model's
reasoning. Lean 4 states identities over the reals: chunked WY training form
versus the recurrent step (any chunk length), a state-growth bound under an
explicit contraction hypothesis, loop causality, and the DCA init identity.
A search of the Lean sources finds no `sorry`. The Rust command `si verify-math`
checks an f64 reference (`si-core`) against those equations, inside tolerances.
It does not certify a trained checkpoint or a benchmark score. The map is
[docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

The repository is private for now. GitHub Actions badge images are omitted:
they do not render for readers who cannot see a private repository. Workflow
files: [.github/workflows/rust.yml](.github/workflows/rust.yml),
[.github/workflows/lean.yml](.github/workflows/lean.yml).
License: [Apache-2.0](LICENSE).

## Status

Figures below are from reading the tree on 2026-12-04, not from a fresh
`cargo test` or `lake build` on the machine that edited these docs (the
workspace pins Rust 1.100; that toolchain was not the one installed there).

| Check | What the sources support |
| --- | --- |
| `#[test]` count for default `cargo test --workspace` | **367** functions compiled, **1** of them `#[ignore]`, so a green run would print **366 passed, 0 failed, 1 ignored**. Method: [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md). Older docs said 365 and 299. |
| `si verify-math` row logic | 14 summary rows. CPU build, all executed checks inside tolerance: **OK=8, SKIP=6**. CUDA build with a live device, same assumption: **OK=12, SKIP=2** (`chunk_wu` and `chunk_out` have no `#[cube]` kernel). Not re-run here. |
| Lean sources | No `sorry` / `admit` in `lean/spatial_intel`. Axiom audit is `#print axioms` in `MainTheorem.lean`, not re-executed here. |
| Training runs `fresh1` / `fresh2` | Scripts exist (`rust/scripts/fresh1.sh`, `fresh2.sh`). **No logs, configs, or checkpoints are committed** (`runs/` is gitignored aside from its README). Perplexity and token totals quoted in older READMEs are not verifiable from this tree. |

Limits that are visible in code:

- `si generate` defaults to an incremental decode (`forward_logits_decode`,
  `ModelState`): GDN state plus convolution caches, and an attention KV cache.
  `--no-cache` is the full forward per token. A latency such as "165 ms/token"
  is not a constant in the source and is not restated here.
- The research preset includes a SigLIP-2-shaped tower. Text-run configs set
  `vision: None` (`night_config.rs`). `si train` does not read images. No
  loader pulls published SigLIP-2 weights.
- GRPO is a library (`si-train/src/grpo.rs`) with no CLI subcommand.
- Ablations A–I and the spatial benchmarks have a harness and no committed
  results.

## Quick start

```bash
git clone https://github.com/murmurspace/murmur.git
cd murmur/rust
cargo build --release                 # CPU backend (flex) by default
cargo test --workspace                # default features; see the count above
cargo run --release -p si-cli -- verify-math
cargo run --release -p si-cli -- train --help
```

The clone URL is the git remote of this repository. While the repository is
private, the clone requires access.

GPU build (CUDA):

```bash
CUDA_PATH=/opt/cuda cargo build --release -p si-cli --no-default-features --features cuda
./target/release/si verify-math
```

Training scripts expect corpora under `data/`, which is gitignored. Rebuild
with `si prepare-data`. The registry is [docs/datasets.md](docs/datasets.md).

```bash
rust/scripts/fresh2.sh --dry-run
```

`--dry-run` still needs the data directory the script points at.

Formal sources:

```bash
cd lean/spatial_intel && lake exe cache get && lake build
```

## Repository layout

```text
murmur/
├── README.md            this file (en) · README.ru.md (ru mirror)
├── SPEC.md              research spec, annotated (en) · SPEC.ru.md
├── THEORY.md            research digest (en) · THEORY.ru.md
├── LEAN_PLAN.md         Lean status plus the original plan (en) · LEAN_PLAN.ru.md
├── LICENSE              Apache-2.0 (all code, including lean/)
├── rust/                Rust workspace: 7 crates + CLI binary `si`
│   ├── crates/si-core       f64 reference, no ML dependencies
│   ├── crates/si-model      Burn model: GDN-2, loop, DCA, SigLIP-shaped adapter
│   ├── crates/si-kernels    CubeCL kernels (4) + SIMT references (6)
│   ├── crates/si-data       data prep, mathgen, Blender scene code, dataset policy
│   ├── crates/si-train      SFT loop, checkpoints, GRPO library
│   ├── crates/si-eval       benchmark harness and metrics
│   ├── crates/si-cli        prepare-data, train, bench, eval, gen-data,
│   │                        verify-math, generate, export
│   └── scripts/             fresh1.sh, fresh2.sh, supervise-*.sh, night*.sh
├── lean/spatial_intel/  Lean 4 sources for the kernel identities
├── docs/                status matrix, reproducibility, datasets, ADRs, plans
├── data/  runs/         gitignored corpora and checkpoints (README stubs only)
├── .github/workflows/   CI: rust, lean, security, docs
└── .github/assets/      README banner and reference images
```

## Documentation

- [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) — spec item, status, code location
- [SPEC.md](SPEC.md) — research specification, hypotheses marked, items annotated
- [docs/reproducibility.md](docs/reproducibility.md) — what would reproduce a run, and which numbers are not in git
- [docs/datasets.md](docs/datasets.md) — dataset registry
- [lean/spatial_intel/STATUS.md](lean/spatial_intel/STATUS.md) — theorem list
- [rust/README.md](rust/README.md) — Rust stack
- [docs/README.md](docs/README.md) — docs index

## Citing

See [CITATION.cff](CITATION.cff):

```bibtex
@software{murmur2026,
  title  = {Murmur: Lean-checked GDN-2 kernel identities and a small Rust LM stack},
  author = {Lukyanov, Dmitry and {SPATIAL INTELLIGENCE project contributors}},
  year   = {2026},
  url    = {https://github.com/murmurspace/murmur}
}
```

## License

- Code (including `lean/`): **Apache-2.0** — [LICENSE](LICENSE)
- Documentation: **CC BY-SA 4.0** — [docs/LICENSE.md](docs/LICENSE.md)
- Data: per-source licenses, [docs/datasets.md](docs/datasets.md). NC/ND
  sources are not redistributed. Weights, if released, carry the license on
  their model card. No weights are in this repository.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
Security: [SECURITY.md](SECURITY.md). Do not open a public issue for a
vulnerability. The repository is private; "public issue" means an issue visible
to everyone who can see the repo, which is still the wrong channel.
