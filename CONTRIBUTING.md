# Contributing to Murmur

**Version:** v1.0 · **Date:** 2026-12-04
**Russian mirror:** [CONTRIBUTING.ru.md](CONTRIBUTING.ru.md)

Thanks for your interest in the project. This document defines how changes land.

## Workflow

1. **Fork → branch.** Branch names: `feat/<topic>`, `fix/<topic>`, `docs/<topic>`,
   `refactor/<topic>`, `ci/<topic>`, `exp/<topic>` (experiments).
2. **Commits** — Conventional Commits, English subject:
   `<type>(<scope>): <subject>` (types: `feat`, `fix`, `docs`, `style`,
   `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`).
   A `commit-msg` pre-commit hook enforces the format (`.pre-commit-config.yaml`).
3. **Open a PR** into `master` and fill in the PR template checklist.

## PR checklist (enforced by template + CI)

- [ ] `cargo test --workspace` green locally (run from `rust/`)
- [ ] `cargo run -p si-cli -- verify-math` → OK, FAIL=0 (if kernels/math changed)
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --check` clean
- [ ] Docs updated in the same PR: **en version and ru mirror** (or an explicit note
      why the ru mirror lags, with an issue number)
- [ ] No secrets/tokens in the diff (`gitleaks` pre-commit hook + CI scan)
- [ ] Architectural decisions have an ADR in `docs/adr/` (see below)
- [ ] Behavior changes are covered by tests; numeric changes come with `verify-math`

## Local checks before pushing

```bash
# from rust/
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -p si-cli -- verify-math

# Lean (only if you touch lean/)
cd ../lean/spatial_intel && lake build

# hooks + doc lint (optional locally, required in CI)
pre-commit run --all-files
```

## Documentation policy (summary of `docs/plans/docs-style-guide.md`)

- Public docs are **English-primary**; Russian lives in a `<name>.ru.md` mirror
  next to the en file, marked with the translated version and date.
- No CJK or mixed-language artifacts in public docs (CI greps for them).
- External claims carry a source: arXiv id + version, HF repo + license, or
  "checked via API on YYYY-MM-DD". Hypotheses are marked `[HYPOTHESIS]`,
  verified facts `[VERIFIED: source]`.
- No absolute local paths (`/home/...`) and no secrets in docs.
- File names: `kebab-case.md`; one H1 per file; fenced code blocks declare a language.

## Architecture Decision Records (ADR)

Decisions that are expensive to reverse get an ADR in `docs/adr/`:
`NNNN-title.md` with **Context → Decision → Consequences → Status**
(`proposed` / `accepted` / `deprecated` / `superseded by ADR-N`). Examples of
what qualifies: runtime stack choice, numerical invariants, data-language and
license policy, training-loop invariants. See existing ADRs for the format.

## Data and training runs

- Never commit corpora, checkpoints or logs (`data/`, `runs/`, `*.log` are gitignored).
- Dataset policy (licenses, decontamination blacklist, NC/ND handling) is in
  [docs/datasets.md](docs/datasets.md) — follow it for any new data source.
- Training corpora are English-only (ADR-0003).
- HF tokens and other secrets go to env / secret store only (`.env.example`),
  never to the repo. If a secret ever lands in a commit: rotate it immediately,
  then purge history before any public push (see [SECURITY.md](SECURITY.md)).

## Reporting bugs and proposing features

Use the issue templates (`.github/ISSUE_TEMPLATE/`): `bug`, `feature`,
`experiment` (for training/eval results), `question`. For security issues see
[SECURITY.md](SECURITY.md) — do not open public issues.
