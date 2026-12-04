# Security Policy

**Version:** v1.0 · **Date:** 2026-12-04
**Russian mirror:** [SECURITY.ru.md](SECURITY.ru.md)

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Report via:

1. GitHub **private vulnerability reporting** ("Security" tab → "Report a
   vulnerability") on this repository, or
2. a maintainer-only channel listed in [SUPPORT.md](SUPPORT.md).

We aim to acknowledge reports within 72 hours and to provide a fix or a
mitigation plan within 90 days. Coordinated disclosure is appreciated.

## Scope

Murmur is **research code**: a training/evaluation stack and research model
checkpoints, not a production service. Reports that matter most to us:

- secrets or credentials committed to the repository or its history,
- malicious content in data-processing scripts that run on untrusted corpora,
- vulnerabilities in dependencies that affect training/inference integrity.

## Secret-handling policy

- Tokens and keys (e.g. `HF_TOKEN`, `WANDB_API_KEY`) live **only** in the
  environment or a secret store: `.env` (gitignored, see `.env.example`),
  shell exports, or CI secrets. Never in source, docs, configs or issues.
- `gitleaks` runs in pre-commit and in CI (`security.yml`) on every push/PR and
  scans the full history; a finding fails the build.
- If a secret is ever committed: **rotate it immediately** at the provider
  (e.g. revoke the HF token at https://huggingface.co/settings/tokens), then
  purge it from history (`git filter-repo` / BFG) **before** any public push or
  transfer of the repository.
- Audit trail: `docs/security-audit-2026-12-04.md` records the initial scan.

## Supported versions

Security fixes land on `master` (latest commit). We do not maintain release
branches for this research preview; pin a commit hash when reproducibility
matters (see [docs/reproducibility.md](docs/reproducibility.md)).
