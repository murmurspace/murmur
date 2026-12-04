# Как вносить изменения в Murmur

**Версия:** v1.0 · **Дата:** 2026-12-04
**Это перевод** [CONTRIBUTING.md](CONTRIBUTING.md) от 2026-12-04. При
расхождении верить английской версии.

Спасибо за интерес к проекту. Здесь — как изменения попадают в дерево.

## Процесс

1. **Форк → ветка.** Имена: `feat/<topic>`, `fix/<topic>`, `docs/<topic>`,
   `refactor/<topic>`, `ci/<topic>`, `exp/<topic>` (эксперименты).
2. **Коммиты** — Conventional Commits, тема по-английски:
   `<type>(<scope>): <subject>` (типы: `feat`, `fix`, `docs`, `style`,
   `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`).
   Хук `commit-msg` проверяет формат (`.pre-commit-config.yaml`).
3. **PR** в `master` и чеклист шаблона PR.

## Чеклист PR (шаблон и CI)

- [ ] `cargo test --workspace` локально зелёный (из `rust/`)
- [ ] `cargo run -p si-cli -- verify-math` → OK, FAIL=0 (если менялись ядра или математика)
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` и `cargo fmt --check` чистые
- [ ] Документы в том же PR: **английская версия и русское зеркало** (или явная
      пометка, почему зеркало отстаёт, с номером issue)
- [ ] В диффе нет секретов и токенов (хук `gitleaks` и скан CI)
- [ ] Архитектурные решения — ADR в `docs/adr/` (ниже)
- [ ] Смена поведения покрыта тестами; числовые изменения идут с `verify-math`

## Локальные проверки перед push

```bash
# из rust/
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run --release -p si-cli -- verify-math

# Lean (только если трогаете lean/)
cd ../lean/spatial_intel && lake build

# хуки и линт документов (локально по желанию, в CI обязательны)
pre-commit run --all-files
```

## Политика документов (кратко из `docs/plans/docs-style-guide.md`)

- Публичные документы — **сначала по-английски**. Русский текст — зеркало
  `<name>.ru.md` рядом, с указанием версии и даты перевода.
- В публичных документах нет CJK и смешанных языковых артефактов (CI это ищет).
- Внешние утверждения несут источник: arXiv id и версия, репозиторий HF и
  лицензия, или «проверено через API YYYY-MM-DD». Гипотезы помечены
  `[HYPOTHESIS]`, проверенные факты — `[VERIFIED: source]`.
- Нет абсолютных локальных путей (`/home/...`) и секретов в документах.
- Имена файлов: `kebab-case.md`; один H1; у fenced-блоков указан язык.

Что код реально делает, записано в
[docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

## Architecture Decision Records (ADR)

Решения, которые дорого отменять, получают ADR в `docs/adr/`: `NNNN-title.md`
со схемой **Context → Decision → Consequences → Status** (`proposed` /
`accepted` / `deprecated` / `superseded by ADR-N`). Сюда относятся выбор стека,
численные инварианты, язык и лицензии данных, инварианты цикла обучения.
Формат — у существующих ADR.

## Данные и прогоны

- Корпуса, чекпоинты и логи не коммитить (`data/`, `runs/`, `*.log` в gitignore).
- Политика датасетов (лицензии, чёрный список, NC/ND) —
  [docs/datasets.md](docs/datasets.md). Новый источник сначала туда.
- Обучающие корпуса только на английском (ADR-0003).
- Токены HF и прочие секреты — только в окружение или хранилище секретов
  (`.env.example`), никогда в репозиторий. Если секрет попал в коммит: сразу
  отозвать его, затем вычистить историю до любого публичного push
  (см. [SECURITY.md](SECURITY.md)).

## Баги и идеи

Шаблоны issue (`.github/ISSUE_TEMPLATE/`): `bug`, `feature`, `experiment`
(результаты обучения и eval), `question`. По безопасности см.
[SECURITY.md](SECURITY.md): публичные issue не открывать.
