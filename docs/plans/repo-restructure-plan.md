# План реструктуризации: новый публичный репозиторий `murmur`

**Дата:** 2026-12-04. **Статус:** v1, план (ничего не выполнено, только чтение текущего репо).
**Цель:** вынести проект из приватного `/home/besyak/murmur/murmur-science` в отдельный публичный репозиторий (предлагаю `github.com/orkrs/spatial-intelligence`) в чистой, «говорящей» структуре — и при этом **не сломать текущий прогон fresh3** и воспроизводимость fresh1/fresh2.

---

## 1. Решение: монорепо (рекомендую) vs polyrepo

| Вариант | Плюсы | Минусы | Вердикт |
|---|---|---|---|
| **Монорепо** (один git, подпроекты `rust/`, `lean/`, `docs/`, `papers/`) | единая история коммитов, атомарные PR «код+доки+Lean», один CI, один README/лицензия верхнего уровня; Rust workspace и Lean project уже так устроены внутри | Больший clone (но `target/`, `.lake/`, `data/`, `runs/` gitignored — clone маленький) | ✅ **Берём монорепо** |
| Polyrepo (rust / lean / docs отдельно) | Мелкие clone, независимые релизы | Рассинхронизация версий (какой Lean-коммит соответствует какому Rust-коммиту), CI разъезжается, cross-reference боль | ❌ |

Итог: **один репозиторий `orkrs/spatial-intelligence`**, внутри — подпроекты. Версионирование: общий `v0.x.y` тег на релизы (код+Lean+веса вместе), потому что Lean-доказательства и Rust-реализация связаны 1:1 (см. таблицу сертификации в `rust/README.md` §2).

---

## 2. Целевая структура нового репо

```
murmur/                          ← корень репо = бывший murmur-science/
├── README.md                    ← en, главный (быстрый старт, бейджи, ссылки)
├── README.ru.md                 ← ru-зеркало
├── LICENSE                      ← Apache-2.0 (код, включая Lean)
├── CITATION.cff                 ← как цитировать
├── CODE_OF_CONDUCT.md           ← Contributor Covenant 2.1
├── CONTRIBUTING.md              ← PR-чеклист, conventional commits, локальный запуск
├── SECURITY.md                  ← secret policy, куда репортить
├── .gitignore                   ← расширенный (см. cto-checklist P0-5)
├── .env.example                 ← HF_TOKEN= и пр., пустые
├── .github/
│   ├── workflows/
│   │   ├── rust.yml             ← fmt, clippy -D warnings, test, verify-math, build
│   │   ├── lean.yml             ← lake exe cache get, lake build, sorry-grep, axioms audit
│   │   ├── docs.yml             ← markdownlint + mkdocs build → Pages
│   │   ├── security.yml         ← gitleaks + cargo audit + cargo deny
│   │   └── release.yml          ← по тегу v*: сборка бинарников, checksums, HF upload
│   ├── ISSUE_TEMPLATE/          ← bug.md, feature.md, experiment.md, question.md
│   └── PULL_REQUEST_TEMPLATE.md
├── rust/                        ← воркспейс, крейты переименованы (см. §4)
│   ├── Cargo.toml               ← workspace, repository = orkrs/spatial-intelligence
│   ├── Cargo.lock               ← коммитится
│   ├── rust-toolchain.toml      ← как сейчас (1.100)
│   ├── crates/
│   │   ├── murmur-core/         ← бывший si-core
│   │   ├── murmur-model/        ← si-model
│   │   ├── murmur-kernels/      ← si-kernels
│   │   ├── murmur-data/         ← si-data
│   │   ├── murmur-train/        ← si-train
│   │   ├── murmur-eval/         ← si-eval
│   │   └── murmur-cli/          ← si-cli, бинарь `murmur` (был `si`)
│   ├── scripts/                 ← fresh3.sh, supervise-*.sh, lib/ (пути обновить под `murmur`)
│   ├── docs/                    ← инженерные доки по стеку (burn-0.22-*, perf-*) → часть в docs/
│   └── README.md                ← док по Rust-стеку (бывший si-README)
├── lean/
│   └── spatial_intel/          ← как есть (lakefile, SpatialIntel/*.lean, STATUS.md, CI → в корень)
│       └── (package можно переименовать в `murmur_formal`, но это ломает импорты — опционально, P2)
├── docs/                        ← публичная документация (en primary, ru рядом .ru.md)
│   ├── README.md                ← index/навигация
│   ├── spec.md  + spec.ru.md    ← бывший SPEC.md
│   ├── theory.md + theory.ru.md ← THEORY.md
│   ├── lean-plan.md             ← LEAN_PLAN.md
│   ├── datasets.md + .ru.md     ← реестр данных + license_spdx + «публикуем?»
│   ├── reproducibility.md       ← таблица прогонов, seed, sha256, как воспроизвести
│   ├── glossary.md + .ru.md
│   ├── adr/                     ← архитектурные решения (0001-burn-cubecl.md, …)
│   ├── runbooks/                ← run-fresh3.md, resume.md, bench.md, verify-math.md, blender.md
│   ├── plans/                   ← model-data-plan-v4.md, dataset-plan-fresh3.md, cto-checklist-v1.md, …
│   └── samples/                 ← как сейчас (math_samples.txt, scene*.json*)
├── papers/                      ← препринт (появится на P2)
│   ├── main.tex, refs.bib, main.bbl (генерируется), figures/, tables/, build.sh, README.md
│   └── results/                 ← сырые метрики экспериментов (json/csv), скрипты построения figs
├── scripts/                     ← кросс-проектные: setup.sh, devcontainer?, run-fresh3.sh (тонкий враппер над rust/scripts)
├── data/                        ← gitignored + README.md-заглушка
├── runs/                        ← gitignored + README.md-заглушка
└── mkdocs.yml (или docs/mkdocs.yml)  ← сайт документации
```

Что **не** кладём в публичный репо никогда: `data/` corpora (скачанные датасеты), `runs/` чекпоинты (веса — только на HF Hub в release), `.env`, секреты, `/tmp-review/`.

---

## 3. Что переносить как есть, что рефакторить

### Перенос как есть (verbatim)
- `lean/spatial_intel/` — целиком (lakefile, toolchain, manifest, SpatialIntel/, STATUS.md, scripts). CI-файлы отсюда **вливаем** в корневой `.github/workflows/lean.yml`.
- `rust/Cargo.lock`, `rust/rust-toolchain.toml` — как есть.
- `docs/samples/`, `docs/nan-findings.md`, `docs/nan-decisions.md` — как есть (потом перевести).
- Все скрипты `rust/scripts/` — с обновлением путей и имени бинаря (см. §4).
- `SPEC.md`, `THEORY.md`, `LEAN_PLAN.md`, `docs/*.md` — переносятся в `docs/` с переименованием (см. §2) и переводом на en (P1 из чеклиста).

### Рефакторить при переносе
| Что | Было | Станет | Примечание |
|---|---|---|---|
| Имена крейтов | `si-core`, `si-model`, … | `murmur-core`, `murmur-model`, `murmur-kernels`, `murmur-data`, `murmur-train`, `murmur-eval`, `murmur-cli` | `sed` по `Cargo.toml` + `use si_…` → `use murmur_…`; cargo сам подхватит. Риск низкий, проверяется `cargo test --workspace` |
| Бинарь | `si` (`target/release/si`) | `murmur` | Обновить `[[bin]] name` в `murmur-cli/Cargo.toml` и все `scripts/*.sh` (`BIN=…/target/release/murmur`) |
| Пути в скриптах | `ROOT="$RUST_DIR/.."`, `RUN_DIR=$ROOT/runs/…` | Не меняются по сути (структура верхнего уровня та же), но проверить `cd` и `BIN` | `fresh3.sh --dry-run` — главный smoke-тест |
| `rust/docs/` (burn-0.22-*, perf-*) | 9 доков | Часть (burn migration, perf-plan) → `docs/engineering/`; устаревшие (post-migration) → `docs/adr/` как «решение принято» или архив `docs/archive/` | Не тащить морально устаревшее в публичный репо |
| `repository` в Cargo.toml | placeholder `https://github.com/…/murmur-science` | `https://github.com/orkrs/spatial-intelligence` | — |
| `authors` | `"SPATIAL INTELLIGENCE"` | Реальные имена/handles | — |
| Lean package name | `spatial_intel` | Можно оставить (внутреннее имя), публично — «formal verification of murmur kernels». Переименование `SpatialIntel` → `Murmur` трогает все импорты; делать только если бренд важен, и отдельным PR | Опционально |
| Комментарии в коде | mostly ru | Новые/рефакторимые — en; массовый перевод — отдельный PR после стабилизации API | См. naming policy §5 |
| `docs/model-data-plan-v2/v3/v4` + `dataset-plan-fresh3` | 4 файла, пересекаются | Оставить как есть в `docs/plans/` (это история решений), v4 — как актуальный; добавить `docs/plans/README.md` «v4 — актуальный» | История ценности не теряет |

### Модули/тесты/benches — что трогать
- Тесты: `si-core/tests/chunked_eq_recurrent.rs`, `si-model/tests/decode_equivalence.rs`, `si-train/tests/` — переносятся вместе с крейтами, пути в `Cargo.toml` не абсолютные — ок.
- `examples/` в si-cli, si-data, si-model — ок, но добавить в CI `cargo build --workspace --examples` (сейчас не проверяется!).
- Benches: отдельных `benches/` нет; есть команда `si bench` (domain-level harness). Решение: либо завести `murmur-kernels/benches/` на criterion (рекомендую для публикации цифр производительности), либо оставить `murmur bench` и задокументировать. Для статьи — criterion + `papers/results/`.

---

## 4. План миграции (ветки, без боли для fresh3)

Текущий прогон fresh3 ещё не запущен (fresh1/fresh2 завершены), так что «не сломать fresh3» = «скрипты и конфиги fresh3 должны продолжать работать после мержа restructure-ветки».

| Шаг | Действие | Проверка (DoD) |
|---|---|---|
| 0 | Создать организацию `murmur-ai` (или аналог), приватный репо `murmur` для staging. Перенести историю: `git clone --mirror` старого → push в новый (сохраняем всю историю, потом secret-scan по всей истории!). Если история грязная (секреты) — `git filter-repo` до push. | `git log` в новом репо = старая история; gitleaks чист |
| 1 | Ветка `restructure/v1` от master. Переместить файлы по §2 (git mv, чтобы история читалась): `SPEC.md` → `docs/spec.md`, `THEORY.md` → `docs/theory.md`, `LEAN_PLAN.md` → `docs/lean-plan.md`, `docs/*.md` → `docs/plans/` (планы) или `docs/` (реестр), `rust/README.md` остаётся. | `git log --follow` на ключевых файлах сохраняется |
| 2 | Переименование крейтов `si-*` → `murmur-*`: `Cargo.toml` workspace members, `[workspace.dependencies]`, `[[bin]]`, все `use si_…`, `extern crate`, пути в `scripts/*.sh` (`BIN=.../murmur`). Механически: `grep -rl 'si-' rust/crates --include=Cargo.toml` + sed; `grep -rn 'si_' rust/crates/*/src` для `use`. | `cargo metadata` резолвится; `cargo check --workspace` зелёный |
| 3 | Обновить скрипты: `BIN="$RUST_DIR/target/release/murmur"`, все упоминания `si ` в help/логах. Добавить `scripts/fresh3.sh` (новый, по плану v4) — в старом репо его ещё нет, создать в restructure-ветке. | `bash -n` на всех скриптах; `scripts/fresh3.sh --dry-run` печатает конфиг без ошибок |
| 4 | CI: создать корневой `.github/workflows/{rust,lean,docs,security}.yml` (Lean job дублирует `lean/spatial_intel/.github/workflows/lean_action_ci.yml` — потом внутренний можно убрать). | PR в `restructure/v1` зелёный по всем job |
| 5 | Community-файлы: LICENSE, CITATION.cff, CoC, CONTRIBUTING, SECURITY, issue/PR templates, .env.example, расширенный .gitignore, data/README.md, runs/README.md. | Все файлы на месте; `cffconvert` валиден |
| 6 | Проверка «ничего не сломалось»: `cargo test --workspace` (ожидать 365 passed), `cargo run -p murmur-cli -- verify-math` (OK=12 FAIL=0 SKIP=2), `cd lean/spatial_intel && lake build` (exit 0, 0 sorry), `murmur bench --help`, `scripts/fresh3.sh --dry-run`. | Все 4 команды зелёные; результаты записаны в PR description |
| 7 | Мерж `restructure/v1` → master. Сделать репо публичным (или transfer в org). Включить branch protection + required checks. | Репо публичный, PR-gates работают |
| 8 | Релиз v0.1.0: теги, release.yml собирает linux-бинарник, HF upload чекпоинтов fresh1/fresh2 (safetensors export — проверить, что `murmur export` это умеет; если нет — задача P3-6). | `git tag v0.1.0`; релиз с артефактами; HF model card создана |

**Откат:** если что-то пошло не так — revert merge commit (структура аддитивна, rename крейтов — механический). fresh1/fresh2 зависимости от структуры нет (они уже завершены), fresh3 стартует после restructure.

---

## 5. Naming policy (единые правила)

| Слой | Правило | Пример |
|---|---|---|
| Имена в коде (крейты, модули, функции, переменные) | **en**, snake_case (Rust), говорящие | `murmur-core`, `chunked_eq_recurrent`, `SolveMode::Blocked` |
| Бинарь CLI | `murmur` | `murmur train --config …`, `murmur verify-math` |
| Коммиты | en, Conventional Commits | `feat(model): add KV-cache decode path` |
| Комментарии/docstrings в коде | en (новые и при рефакторинге); legacy ru — ок до ближайшего toucher | — |
| Публичные доки (README, docs/*.md primary) | **en primary**; ru — зеркало `.ru.md` рядом, с пометкой «перевод версии X от YYYY-MM-DD» | `docs/spec.md` + `docs/spec.ru.md` |
| Внутренние план-доки (cto-checklist, plans) | ru допустим, но en preferred для цитируемости | этот файл — ru, т.к. внутренний |
| Имена датасетов/р contraintes | как у источника (HF repo id) | `open-web-math/open-web-math` |
| Лицензии | SPDX-идентификаторы везде, где можно | `Apache-2.0`, `CC-BY-4.0`, `ODC-BY-1.0`, `MIT` |
| arXiv id в доках | всегда с версией, если заголовок менялся | `arXiv:2611.35712 [v1]` |

---

## 6. Чек-лист «после миграции» (smoke)

```
□ git clone <новый репо> в чистую директорию
□ rustup show (toolchain подтянулся из rust-toolchain.toml)
□ cd rust && cargo build --release            # ок
□ cargo test --workspace                      # 365 passed, 0 failed
□ cargo run -p murmur-cli -- verify-math      # OK=12 FAIL=0 SKIP=2
□ cargo clippy --workspace --all-targets -- -D warnings   # чисто
□ cargo fmt --check                           # чисто
□ cd lean/spatial_intel && lake exe cache get && lake build   # exit 0, sorry=0
□ bash rust/scripts/fresh3.sh --dry-run       # печатает конфиг
□ grep -ri "hf_token" --include="*.rs" --include="*.sh" .  # только env-имена, не значения
□ gitleaks detect --source . --redact         # чисто
```

Все 9 пунктов зелёные → restructure считаем успешным.
