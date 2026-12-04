# Security audit — secrets scan

> **Status note / пометка (2026-12-04).** Point-in-time scan record. This edit did not re-run the commands.
> Russian mirror: [security-audit-2026-12-04.ru.md](security-audit-2026-12-04.ru.md).
> What the code implements is [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).
>
> Запись разового скана. Эта правка команды заново не запускала.
> Что делает код: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

**Date:** 2026-12-04 · **Scope:** full git history + working tree of this repository
**Performed by:** agent (read-only scans); enforced continuously in CI (`security.yml`, gitleaks) and pre-commit.

## Methods and results

| Scan | Command | Result |
| --- | --- | --- |
| HF token value in tracked files | `git grep -n 'hf_<TOKEN>'` | **clean** (no matches) |
| HF token value anywhere in history | `git log --all -S 'hf_<TOKEN>'` | **clean** |
| Any `hf_<36 alnum>`-style token in history | `git log --all -G 'hf_[A-Za-z0-9]{30,}'` | **clean** |
| `HF_TOKEN` mentions in tracked files | `git grep -n 'HF_TOKEN'` | 2 matches in `docs/datasets.md` — **variable name only**, no value; phrasing scrubbed to "export via env / secret store" (P0-1) |
| High-entropy strings in tree | manual review of `git grep` for key/token patterns | none |
| gitleaks / trufflehog binaries | not installed locally | **delegated to CI**: `gitleaks detect --redact --log-opts=--all` on full history + pre-commit hook (`.pre-commit-config.yaml`) |

## Findings and actions taken

1. **No secret values in the repository or its history.** The HF token lives
   only in the user's shell rc files (`~/.zshrc`/`~/.bashrc`) outside the repo —
   this is documented nowhere in the repo anymore; docs now say "export
   `HF_TOKEN` in the environment / secret store" (see `.env.example`).
2. `.gitignore` extended: `.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`.
3. `.env.example` added with empty placeholders.
4. `SECURITY.md` defines the rotation procedure if a secret ever lands in a
   commit: rotate at the provider first, then purge history
   (`git filter-repo`/BFG) before any public push/transfer.
5. CI `security.yml` fails on any gitleaks finding, runs `cargo audit` and
   `cargo deny check` (see `rust/deny.toml`).

## CI gitleaks finding (2026-12-04, run 47394584188)

Full-history scan flagged 1 hit: rule `generic-api-key` in
`rust/docs/burn-0.22-train-api.md:843` (commit `0812435`) — **false positive** on
prose "key remapping" in vendored Burn API docs. Allowlisted in `.gitleaks.toml`
(path `rust/docs/`, rule `generic-api-key`); no real secret involved.

## Residual risk / owner actions

- If the HF token is ever pasted into a file that gets committed, the CI scan
  will catch it **after** the push — rotate immediately per SECURITY.md.
- Recommended (owner): move the token out of shell rc files into a secret
  store (e.g. `pass`, 1Password CLI, or CI secrets) so it never touches disk
  in plaintext outside the store.
