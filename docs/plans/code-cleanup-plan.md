# План очистки кода — rust/ (+ lean/ hygiene)

**Дата:** 2026-12-04. **Статус:** v1, план на основе read-only аудита. **Ничего не меняем этим документом** — это план для отдельной ветки `cleanup/v1`.
**База аудита:** ~47K строк `src/` в 7 крейтах; 365 тестов зелёные; `si verify-math` OK=12 FAIL=0 SKIP=2; 61 файл с `#[cfg(test)]`; интеграционные тесты в `si-core/tests/`, `si-model/tests/`, `si-train/tests/`; `examples/` есть у si-cli, si-data, si-model; отдельных `benches/` нет.

---

## 0. Принципы очистки (зафиксировать перед началом)

1. **Не смешивать с фичами.** Cleanup — отдельные PRы, маленькие, с понятным diff. После каждого PR: `cargo test --workspace` + `si verify-math` зелёные.
2. **Поведение наружу не меняется.** Cleanup не должен менять результаты прогонов (ppl, verify-math). Если меняется численный результат — это не cleanup, это фикс, отдельным PR с объяснением.
3. **Паника в библиотеке = баг.** В `si-core/si-model/si-kernels/si-data/si-train/si-eval` — только `Result` (thiserror, `error.rs` уже есть в 5 крейтах). `unwrap/expect/panic!` допустимы: в `#[cfg(test)]`, в `main`/CLI-обвязке (где ошибка = exit code), и в инвариантах за `debug_assert!`.
4. **Мёртвый код удаляем, а не комментируем.** Если код не используется и не планируется — удалить. Если планируется (KV-cache decode) — `#[allow(dead_code)]` + issue-ссылка + comment «запланировано в #N».
5. **API Burn/CubeCL не трогаем** без плана миграции (есть `rust/docs/burn-0.22-migration-plan.md`).

---

## 1. Аудит: что нашли (цифры на 2026-12-04)

| Метрика | Значение | Где | Вердикт |
|---|---|---|---|
| `unwrap()/expect()/panic!/todo!/unimplemented!` в `src/` | **563** | по всем крейтам | разобрать по категориям (см. §2) |
| — из них в `si-kernels/src/simt.rs` | 18 | SIMT-эталоны раскладки | ок для эталонов, но пометить `#[cfg(test)]`-подобное или allow с пояснением |
| — `si-core/src/math/step.rs`, `matrix.rs`, `loop_dca.rs` | 12 | f64-эталон математики | mostly ок (инварианты), часть → `Result` или `debug_assert` |
| — `si-cli/src/commands/*` | ~15+ | CLI | ок (main → anyhow), но проверить, что ошибки человекочитаемые |
| — `si-train/src/history.rs`, `skip_trend.rs` | 6 | train loop | разобрать: watchdog/meta — могут быть ок, но лучше Result |
| `#[cfg(test)]` модулей | 61 | все крейты | хорошо; пробелы — см. §5 |
| Мёртвый код | `ModelState` / `forward_decode` (пошаговый инференс с KV) | `si-model/src/state.rs`, `model.rs` | задокументирован в README как «мёртвый»; либо удалить, либо пометить «запланировано: KV-decode, issue #N» + `#[allow(dead_code)]` |
| Неиспользуемые зависимости-«задел» | `arrow`, `parquet`, `polars`, `pyo3`, `candle-core`, `memmap2`, `bytemuck` в `[workspace.dependencies]`, крейты их не юзают | `rust/Cargo.toml` | либо подключить по планам, либо убрать до востребованности (шум для ревьюеров и `cargo udeps`) |
| Лицензия в манифесте | `license = "Apache-2.0"` есть, файла LICENSE нет | корень | P0-2 чеклиста |
| `repository` | placeholder `https://github.com/…/murmur-science` | `Cargo.toml` | заменить при создании публичного репо |
| `panic = "abort"` в release | есть | `[profile.release]` | **осознанно**: с ним `unwrap` в проде = падение процесса. Значит политика §0.3 критична. Для CLI ок; для train-loop watchdog должен ловить non-finite grads до паники (уже есть — см. git log «watchdog нефинитных градиентов») |
| Логирование | `tracing` в зависимостях; покрытие неизвестно | все крейты | нужен мини-стандарт (см. §6) |
| Ошибки | `thiserror` в библиотеках (`error.rs`), `anyhow` в CLI — проверить консистентность | si-core/si-data/si-model/si-train/si-eval + si-cli | mostly ок; проверить, что публичные функции не бросают anyhow вниз по стеку |
| Документация публичного API | нет `#![warn(missing_docs)]` | lib.rs крейтов | добавить (см. §4) |
| benches | нет отдельных `benches/`; есть команда `si bench` | si-cli/src/commands/bench.rs | решить: criterion-benches для статьи или оставить `si bench` (см. §7) |
| CI | нет в корне репо | `.github/` | P0-6/P0-7 чеклиста |
| pre-commit | нет | — | §8 |
| CJK-артефакт в доках | `<CJK-artifact> вопрос` в `SPEC.md` §1 | SPEC.md | убрать при переводе на en (P1) |

---

## 2. Unwrap/panic — политика и разбор (P0 для библиотек)

**Цель:** в `src/` библиотек вне `#[cfg(test)]` — **0** `unwrap/expect/panic!` (кроме инвариантов за `debug_assert`). Сейчас 563 — оценочно 60–70% в тестах/эталонах (ок), остальное — разобрать.

| Шаг | Действие | DoD |
|---|---|---|
| 2.1 | Включить линт: в каждом lib.rs библиотек `#![warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)]` (или `deny` сразу в библиотеках, `allow` в тестах через `#[cfg(test)]` модуль или `#![allow]` в tests/). В CI: `cargo clippy --workspace --all-targets -- -D warnings` — тогда regression не пройдёт. | clippy зелёный с `-D warnings`; список оставшихся allow — задокументирован |
| 2.2 | Разбор по файлам (топ): `si-kernels/src/simt.rs` (18) — эталоны; либо `#[cfg(test)]`, либо `expect("invariant: …")`. `si-core/src/math/*` — инварианты (norm, matrix) → `debug_assert!` + `expect` только в test-путях. `si-train/src/history.rs`, `skip_trend.rs` — watchdog/метрики → `Result` или лог+skip. `si-cli/src/commands/*` — ок, но заменить «голые» unwrap на `?` с контекстом (`anyhow::Context`). | после PR: счётчик unwrap вне тестов = 0 в библиотеках; в CLI — только с `.context(...)` |
| 2.3 | `todo!/unimplemented!` в src — найти и либо реализовать, либо удалить ветку. | `grep -rn "todo!\|unimplemented!" crates/*/src` = 0 (вне тестов) |

## 3. Мёртвый код и зависимости

| Шаг | Действие | DoD |
|---|---|---|
| 3.1 | `cargo machete` (или `cargo udeps` в CI) — список неиспользуемых зависимостей. Задел (arrow/parquet/polars/pyo3/candle/memmap2/bytemuck): решение — **убрать из `[workspace.dependencies]` сейчас**, вернуть по задаче, когда реально нужны (есть планы v4: parquet-ш valorar, pyo3 для Blender). Исключение: если крейт уже в графе транзитивно и comment об этом — ок. | `cargo machete` чистый; Cargo.toml минимален |
| 3.2 | Мёртвый код: `cargo dead_code` (встроенный) или `cargo +nightly udeps`. `ModelState`/`forward_decode` — либо удалить, либо `#[allow(dead_code)]` + issue «KV-cache decode path (E9 в preprint-outline)». | отчёт dead_code: 0 «настоящего» мусора; запланированное — с issue-ссылкой |
| 3.3 | Дубли: проверить, нет ли двух реализаций одного (генератор задач — README говорит «дублирования в CLI нет намеренно» — проверить, что так и есть); `si bench` vs `examples/decode_bench.rs` — если дубль, один оставить. | список дублей пуст или с резолюцией |

## 4. Документация публичного API (rustdoc)

| Шаг | Действие | DoD |
|---|---|---|
| 4.1 | `#![warn(missing_docs)]` в lib.rs: si-core, si-model, si-kernels, si-data, si-train, si-eval. (si-cli — бинарь, можно мягче.) | `cargo doc --no-deps --workspace` без warning |
| 4.2 | Доки на все `pub`: что делает, аргументы, возвращаемое, ошибки (`# Errors`), паники (`# Panics` — после cleanup их не должно быть в библиотеках), пример (` ``` ` — компилируется как doctest!). | `cargo test --doc --workspace` зелёный |
| 4.3 | Инварианты (из `rust/README.md` §4) — продублировать в модулях: state f32; soft-clamp decay + `DECAY_SIGMA_LIMIT` (chunk·|decay_min|≤80); chunked≡recurrent = теорема (расхождение = баг); warmup≥1000 для loop; no leakage сплитов; RL не награждает длину. | каждый инвариант задокументирован в месте enforcement |
| 4.4 | CI: `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace` в `rust.yml`. | job зелёный |

## 5. Тестовое покрытие — где пробелы

Текущее: 365 passed; `#[cfg(test)]` в 61 файле; интеграционные: `si-core/tests/chunked_eq_recurrent.rs`, `si-model/tests/decode_equivalence.rs`, `si-train/tests/fixtures/`.

| Пробел | Действие | DoD |
|---|---|---|
| `si-eval` (2 165 строк) — нет tests/ | юнит-тесты метрик (accuracy, exact-match, ppl) на toy-входах | `cargo test -p si-eval` зелёный, ≥10 тестов |
| `si-kernels` — только simt-эталоны? | добавить property-тесты: SIMT-эталон ≡ si_core для случайных входов (proptest или rand+seed) | `cargo test -p si-kernels` покрывает op.rs/plan.rs |
| `si-data` (14 910 строк — самый большой!) | тесты: сплиты без leakage (`check_no_leakage`), mathgen верификация (answer check), манифесты сцен | покрытие si-data ≥ si-core |
| `si-train` | тесты checkpoint/resume round-trip (save→load→тот же loss на 1 шаге), GRPO reward shaping | интеграционный тест в `si-train/tests/` |
| `si-cli` | smoke: `si verify-math` на маленьком конфиге в CI (уже планируется), `si generate` 5 токенов | CI job проходит |
| Покрытие как метрика | `cargo llvm-cov --workspace --lcov` в CI (informational, не gate) или tarpaulin; цель: библиотеки ≥70%, si-core ≥90% | отчёт в CI артефакт |

## 6. Логирование и ошибки — мини-стандарт

- `tracing` везде вместо `println!` в библиотеках; в CLI — `tracing_subscriber` с `env-filter` (RUST_LOG), формат compact в CI, pretty локально.
- Уровни: `ERROR` — падение с контекстом; `WARN` — watchdog сработал, skip, NaN-guard; `INFO` — шаг/метрики (каждые N шагов); `DEBUG`/`TRACE` — детали.
- Ошибки: библиотеки — `thiserror` типы (`CoreError`, `ModelError`, … уже есть), CLI — `anyhow` + `.context()`. Никаких «голых» `String` ошибок в pub API.
- DoD: `grep -rn "println!" crates/*/src | grep -v test` = только в Beispiel/CLI-helps; error.rs есть во всех 6 библиотеках и покрывает pub fn.

## 7. Benches и examples

- **Benches:** завести `murmur-kernels/benches/` (после rename) на **criterion**: chunked vs recurrent, solve Blocked vs row, decode tok/s. Плюс оставить `si bench` (domain-level, seq 512/mb 4) — он даёт «боевые» цифры для статьи. CI: benches не гоняем (долго), но `cargo bench --no-run` компилируем.
- **Examples:** `cargo build --workspace --examples` в CI (сейчас не проверяется!). Каждый example — с шапкой «запуск: `cargo run --example …`».

## 8. Pre-commit hooks и CI

| Hook (pre-commit framework) | Что делает |
|---|---|
| `trailing-whitespace`, `end-of-file-fixer`, `check-merge-conflict`, `check-added-large-files` (>500 КБ — кроме docs/samples png) | базовая higiene |
| `gitleaks` | secret scan (P0-1) |
| `cargo fmt --check` | формат |
| `cargo clippy --workspace --all-targets -- -D warnings` (быстрый профиль) | линт |
| `cargo machete` | неиспользуемые зависимости |
| `markdownlint` (docs) | доки |
| commit-msg | conventional commits |

`.pre-commit-config.yaml` в корне нового репо; CI дублирует (для PR от форков без хуков).

**CI jobs (итог):** `rust.yml` (fmt, clippy, test, doc, verify-math, build, examples), `lean.yml` (lake build, sorry-grep, axioms), `security.yml` (gitleaks, cargo audit, cargo deny), `docs.yml` (markdownlint, mkdocs), `release.yml` (по тегу). GPU job — self-hosted runner, `verify-gpu`, `verify-kernels`, nightly bench.

## 9. Зависимости: audit и license policy

- `cargo audit` — в CI, fail on ≥ high.
- `cargo deny`: `licenses` allow-list (Apache-2.0, MIT, BSD-2/3, ISC, Zlib, Unicode-3.0, CC0-1.0, MPL-2.0 weak ok — обсудить), `bans.multiple-versions = "deny"` с whitelist, `sources` = crates.io only.
- `Cargo.lock` коммитится (уже), `cargo update` — только осознанно, с прогоном verify-math.

## 10. Lean hygiene (коротко)

- Уже хорошо: 0 sorry, axiom audit, CI (внутри проекта), STATUS.md, lake-manifest закоммичен.
- Сделать: перенести CI в корень монорепо (P0-7); добавить в CI `lake exe cache get` (ускорение); `lean/spatial_intel/README.md` — en версия; STATUS.md → en (или bilingual). Не трогать доказательства.

## 11. Порядок работ (ветка cleanup/v1, оценка)

| Порядок | Задача | ETA | DoD |
|---|---|---|---|
| 1 | §2.1 линты + CI clippy -D warnings (с allow-list) | 1 дн | CI зелёный |
| 2 | §2.2 разбор unwrap (топ-файлы), §2.3 todo! | 3–5 дн | 0 unwrap вне тестов в библиотеках |
| 3 | §3.1 machete + задел-зависимости, §3.2 dead_code (ModelState решение), §3.3 дубли | 2–3 дн | machete/dead_code чистые |
| 4 | §4 rustdoc: missing_docs + доки + doctests | 5–7 дн | `cargo doc -D warnings` + `cargo test --doc` зелёные |
| 5 | §5 тесты пробелов (si-eval, si-kernels, si-data, si-train round-trip) | 5–7 дн | новые тесты зелёные, общее число растёт |
| 6 | §6 логирование/ошибки стандарт | 2–3 дн | стандарт задокументирован в CONTRIBUTING |
| 7 | §7 benches (criterion) + examples в CI | 2–3 дн | `cargo bench --no-run` ок |
| 8 | §8 pre-commit конфиг + CI jobs | 1–2 дн | хуки работают локально и в CI |
| 9 | §9 cargo audit/deny в CI | 1 дн | security.yml зелёный |
| 10 | §10 lean CI в корень, README en | 1 дн | lean.yml в корневом CI зелёный |

**Итого: ~4–5 недель** (1 инженер, параллелью с P0/P1 чеклиста). После каждого шага: `cargo test --workspace` + `si verify-math` зелёные — это главный регрессионный гейт.
