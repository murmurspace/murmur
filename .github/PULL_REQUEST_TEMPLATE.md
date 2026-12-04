# Pull request

## What and why

<!-- One paragraph: what changes and why. Link the issue if there is one. -->

## Checklist

- [ ] `cargo test --workspace` green locally (from `rust/`)
- [ ] `cargo run -p si-cli -- verify-math` → FAIL=0 (if kernels/math changed)
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --check` clean
- [ ] Docs updated in this PR: en version **and** ru mirror (or note + issue why ru lags)
- [ ] No secrets/tokens in the diff (gitleaks hook + CI clean)
- [ ] Commit subjects are Conventional Commits (en): `type(scope): subject`
- [ ] Architectural decision → new/updated ADR in `docs/adr/`
- [ ] Behavior changes covered by tests; numeric changes verified via `verify-math`

## Notes for reviewers

<!-- Anything non-obvious: invariants touched, perf impact, data policy impact. -->
