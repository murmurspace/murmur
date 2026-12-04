#!/usr/bin/env bash
# Conventional Commits (en) for the commit subject — see CONTRIBUTING.md.
# Used by .pre-commit-config.yaml (stages: [commit-msg]); receives the commit
# message file as $1.
set -euo pipefail
head -n1 "$1" | grep -qE '^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9._/-]+\))?!?: .{1,100}$' || {
  echo "ERROR: commit subject must be Conventional Commits, en: <type>(<scope>): <subject>"
  exit 1
}
