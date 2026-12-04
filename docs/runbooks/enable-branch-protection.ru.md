# Runbook: включить защиту ветки `master`

**Это перевод** [enable-branch-protection.md](enable-branch-protection.md) от
2026-12-04. При расхождении верить английской версии.

**Когда:** репозиторий станет публичным (бесплатный план защищает только
публичные репозитории; приватным нужен Pro или Team) или у организации есть
платный план. **Тело запроса:** `docs/ci/branch-protection-master.json` (9
всегда включённых контекстов CI; workflow lean и docs фильтруются по путям,
поэтому в обязательные их сознательно не ставят).

Репозиторий сейчас приватный. Шаги ниже — процедура на момент, когда защита
станет доступна. Этот перевод команды не выполнял.

## Шаги

```bash
# 1. сначала сделать репозиторий публичным (если план бесплатный): Settings → Danger Zone → Change visibility
#    (история чистая по скану секретов: docs/security-audit-2026-12-04.md)

# 2. применить защиту
gh api -X PUT /repos/<owner>/<repo>/branches/master/protection \
  --input docs/ci/branch-protection-master.json

# 3. проверить
gh api /repos/<owner>/<repo>/branches/master/protection \
  --jq '{contexts: .required_status_checks.contexts, force: .allow_force_pushes, deletions: .allow_deletions}'

# 4. нативный secret scanning и push protection (бесплатно для публичных репозиториев)
printf '{"security_and_analysis":{"secret_scanning":{"status":"enabled"},"secret_scanning_push_protection":{"status":"enabled"}}}' \
  | gh api -X PATCH /repos/<owner>/<repo> --input -

# 5. гигиена репозитория (на murmurspace/murmur уже применена)
gh api -X PATCH /repos/<owner>/<repo> \
  -F delete_branch_on_merge=true -F allow_squash_merge=true \
  -F allow_merge_commit=false -F allow_rebase_merge=true
```

## Заметки

- `required_pull_request_reviews` сознательно `null`: при одном мейнтейнере
  требование одного approving review заводит в тупик (автор не может одобрить
  свой PR). Включайте `required_approving_review_count: 1`, когда появится
  второй мейнтейнер.
- `enforce_admins: false` по той же причине одного разработчика. При публикации
  можно переключить в `true`, если так решите.
- Прямые push в `master` остаются возможны для владельца, пока не включено
  требование PR. CI всё равно проверяет каждый PR.
