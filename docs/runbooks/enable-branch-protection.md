# Runbook: enable branch protection on `master`

**Russian mirror:** [enable-branch-protection.ru.md](enable-branch-protection.ru.md)

**When:** the repo becomes public (free plan protects only public repos; private
needs Pro/Team), or the org has a paid plan. **Payload:**
`docs/ci/branch-protection-master.json` (9 always-on CI contexts; lean/docs
workflows are path-filtered, so they are intentionally not required).

## Steps

```bash
# 1. make the repo public first (if on a free plan): Settings → Danger Zone → Change visibility
#    (history is secret-scan clean: docs/security-audit-2026-12-04.md)

# 2. apply protection
gh api -X PUT /repos/<owner>/<repo>/branches/master/protection \
  --input docs/ci/branch-protection-master.json

# 3. verify
gh api /repos/<owner>/<repo>/branches/master/protection \
  --jq '{contexts: .required_status_checks.contexts, force: .allow_force_pushes, deletions: .allow_deletions}'

# 4. native secret scanning + push protection (free for public repos)
printf '{"security_and_analysis":{"secret_scanning":{"status":"enabled"},"secret_scanning_push_protection":{"status":"enabled"}}}' \
  | gh api -X PATCH /repos/<owner>/<repo> --input -

# 5. repo hygiene settings (already applied on murmurspace/murmur)
gh api -X PATCH /repos/<owner>/<repo> \
  -F delete_branch_on_merge=true -F allow_squash_merge=true \
  -F allow_merge_commit=false -F allow_rebase_merge=true
```

## Notes

- `required_pull_request_reviews` is intentionally `null`: with a single
  maintainer, requiring 1 approving review deadlocks (an author cannot approve
  their own PR). Enable `required_approving_review_count: 1` when a second
  maintainer joins.
- `enforce_admins: false` for the same solo-dev reason; flip to `true` at
  publication if desired.
- Direct pushes to `master` remain possible for the owner until PR-requirement
  is enabled; CI gates every PR regardless.
