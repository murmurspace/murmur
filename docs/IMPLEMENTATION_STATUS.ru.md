# Статус реализации

**Версия:** v1.0 · **Дата:** 2026-12-04 · **Статус:** источник истины о том, что делает дерево
**Это перевод** [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) от 2026-12-04.
При расхождении верить английской версии.

Другие документы должны совпадать с этим файлом. Если старая заметка
расходится с ним, верен этот файл.

Ничего здесь не измерено повторным прогоном тестов. Воркспейс фиксирует Rust
1.100 (`rust/rust-toolchain.toml`, edition 2024). На машине, где правились
документы, стоял rustc 1.83, поэтому `cargo test` и `si verify-math` не
запускались, и `lake build` тоже. Числа ниже — из чтения исходников. Поиск
назван. Мотивы, которые выведены, а не написаны в коде, помечены **(вывод)**.

## Слова статуса

| Маркер | Смысл |
| --- | --- |
| Implemented | Пункт спецификации есть в коде и совпадает с её формулировкой |
| Implemented differently | Пункт есть, но поведение или стек не те, что написаны в спецификации |
| Partial | В дереве есть настоящая часть пункта, остального нет |
| Not implemented (planned) | Задумано и отсутствует. Оставлено намеренно |

В русском зеркале спецификации те же английские маркеры, чтобы статус не
разъехался при переводе.

## Что здесь значит «сертифицировано»

Lean 4 проверяет **тождества ядра над ℝ**: chunked WY против рекуррентного
шага, границу роста состояния при явной гипотезе сжатия, причинность цикла и
тождество DCA при инициализации. Команда `si verify-math` сверяет f64-эталон
`si-core` (а в CUDA-сборке — часть `#[cube]`-ядер) с этими уравнениями, в
числовых допусках.

Это не сертификат качества рассуждения, баллов на бенчмарках, устойчивости
обучения в IEEE-754 и не сертификат чекпоинта. Обученного чекпоинта в git нет
(`runs/` хранит только [runs/README.md](../runs/README.md)).

`sorry` / `admit`: поиск по `lean/spatial_intel/**/*.lean` ничего не нашёл.
Список аксиом — это то, что печатает `#print axioms` в
`lean/spatial_intel/SpatialIntel/MainTheorem.lean` при сборке. Эта правка
Lean не собирала, список заново не проверялся. Комментарий в исходнике ждёт
подмножество `{propext, Classical.choice, Quot.sound}`.

## Как посчитаны тесты

Атрибуты `#[test]` под `rust/`, без `target/`, после удаления комментариев
`//` и `/* */`:

| Корзина | Число | Где |
| --- | --- | --- |
| Все атрибуты `#[test]` | 374 | `rust/**/*.rs` |
| Только с `--features cuda` | 6 | `si-kernels/src/cuda/mod.rs` (5; модуль под `#[cfg(feature = "cuda")]` в `si-kernels/src/lib.rs`); `si-cli/src/commands/verify_gpu.rs` (1; модуль под `#[cfg(feature = "cuda")]` в `si-cli/src/commands/mod.rs`) |
| Только с `--features ce_chunked` | 1 | `si-train/src/trainer.rs`, `recompute_hidden_head_loss_matches_dense_reference` |
| Набор по умолчанию `cargo test --workspace` | 367 | 374 − 6 − 1 |
| `#[ignore]` внутри этого набора | 1 | `si-data/src/mathgen/mod.rs`, `template_uniqueness_report` |

Зелёный прогон по умолчанию поэтому напечатал бы **366 passed, 0 failed,
1 ignored**, если каждый собранный тест проходит. Rustdoc-тестов нет: все
ограждения в документации — `text` или `json`. В `examples/` атрибутов
`#[test]` нет.

Корневой README и комментарий в `.github/workflows/rust.yml` говорили
**365 passed, 1 ignored**. `rust/README.md` говорил **299**. Ни то ни другое
не совпадает с этим статическим счётом. Разница в единицу против 365 логом в
репозитории не объяснена. Этот изменение CI не трогает.

## Арифметика строк `si verify-math`

Не перезапускалось. Сводка собирается в `si-cli/src/commands/verify_math.rs`
(`run`) и `verify_kernels.rs` (`check_registry`).

Строки по порядку:

1. Одна строка `T2.MAIN chunked == recurrent (state+outs)`. Состояние и выходы
   — одни ворота (`chunked_gate`), не две строки.
2. По две строки на каждую запись `si_kernels::plan::KERNELS` (6 ядер):
   `[simt]` и `[cuda]`.
3. Одна строка `DCA init identity (T4.1)`.

Итого 14 строк. `T1.3` печатается только с `--all` и в сводку не входит.

Без фичи `cuda` все шесть строк `[cuda]` — это `SKIP`, остальные восемь
считаются на CPU. Полностью прошедшая CPU-сборка печатает **OK=8, SKIP=6**.
С фичей `cuda` строки `chunk_wu` и `chunk_out` остаются `SKIP`: у них нет
`#[cube]`-ядра (`verify_kernels.rs` ставит этот пропуск безусловно). Остальные
четыре строки `[cuda]` считаются, только если клиент CubeCL поднялся.
Полностью прошедший CUDA-прогон с живым устройством печатает **OK=12, SKIP=2**.
Если устройство не открылось, пропускаются и эти четыре. Пометка 2026-12-04
в комментарии workflow — прошлое измерение, лога в дереве нет.

## Матрица

### Стек

| Пункт спецификации | Статус | Код | Заметки |
| --- | --- | --- | --- |
| Rust-пайплайн: модель, обучение, данные, синтетика, eval, RL | Partial | крейты в `rust/Cargo.toml` | Семь крейтов. RL — библиотека, не команда. Распределённого обучения нет. |
| Python только как glue | Implemented differently | `si-data/src/blender/mod.rs` `BlenderRunner`, `render_script` | Blender — внешний процесс (`blender -b -P`), зависимости `pyo3` нет. В `Cargo.toml` сказано, что мост pyo3 добавят в том PR, которому он нужен. SymPy не вызывается (`si-data/src/lib.rs`). |
| Burn 0.18/0.19 (SPEC §13.1) или Burn 0.20 (THEORY §1) | Implemented differently | `rust/Cargo.toml` `burn = 0.22.1`; в lock — burn 0.22.1, cubecl 0.11.4 | ADR-0001 и `rust/docs/burn-0.22-migration-plan.md` фиксируют переход на 0.22. **(вывод)** старые номера — остаток заметок до миграции. |
| Ядра CubeCL, версия запинена | Partial | `si-kernels/src/cuda/mod.rs`; пин в `rust/Cargo.toml` (`cubecl = 0.11`) | Четыре функции `#[cube(launch)]`. Две записи реестра без CUDA-ядра. |
| Свой backward / checkpoint | Implemented | `si-model/src/model.rs` `forward_backward_recompute`; политика recompute в `si-train`; Lean `Recompute.lean` | Сегментный рекомпьют — тот backward, которым пользуется `Trainer`. Штатный `Learner` Burn намеренно не включён (`si-train/Cargo.toml`). |
| Checkpoint и resume | Implemented | `si-train/src/checkpoint.rs`, `si-train/src/trainer.rs` | Код есть. Байт чекпоинта в репозитории нет. |
| candle или mistral.rs для инференса | Not implemented (planned) | — | THEORY §1 их предлагала. Генерация — Burn: `si generate` → `SpatialIntel::forward_logits_decode`. Такой зависимости в манифестах нет. **(вывод)** стек оставили один, чтобы обучение и декод жили в одном модуле. |

### GDN-2 и доказательства

| Пункт | Статус | Код | Заметки |
| --- | --- | --- | --- |
| Слой GDN-2: проекции, короткая свёртка, L2-norm q/k, канальный erase, write gate, decay | Implemented | `si-model/src/nn/gdn2/mod.rs` `prepare`, `forward_train`, `forward_decode`; `Gdn2Config` в `si-core/src/config.rs` | Decay мягко зажат в `[decay_min, decay_max]`, на обоих пресетах `decay_max = 0`. State — f32 (`chunkwise::forward`). |
| Chunked WY для обучения | Implemented | `si-model/src/nn/gdn2/chunkwise.rs` `forward`; эталон `si-core/src/math/chunk.rs` | Solve по умолчанию — `SolveMode::Blocked`, если не задан `SI_GDN2_SOLVE` (`solve_mode`). Комментарии в файле цитируют локальные ток/с; этих замеров в `runs/` нет. |
| Рекуррентный шаг | Implemented | `si-model/src/nn/gdn2/recurrent.rs`; эталон в `si-core` `math/step.rs` | Им пользуется декод и f64-эталон. |
| Chunked ≡ recurrent при любой длине чанка | Implemented | Lean `ChunkEquiv.chunked_eq_recurrent`, `chunked_outs_eq_recurrent`, `wy_chunk_outs`; Rust `si-core/tests/chunked_eq_recurrent.rs` | Тождество над ℝ. Числовые ворота — `si verify-math`, не доказательство округления. |
| Граница T1.1 | Implemented differently | Lean `Warmup.erase_expand` | Доказанная граница: `‖x − (x·u) k‖ ≤ (1 + ‖k‖ ‖u‖) ‖x‖`. Старая формула плана `√(1+‖k‖²‖u‖²)` **неверна**; контрпример — `Warmup.erase_sqrt_constant_counterexample`. `StateBounds.state_bound` использует `1 + ‖k‖‖u‖`. Файл Lean ссылается на правило плана: ложную формулировку переписывают, а не подгоняют. |
| T1.2, симметричный случай не растягивает | Implemented | `Warmup.erase_nonexpansive_symm`; `si-core` `beta_guard` | Только `u = βk` при `0 ≤ β‖k‖² ≤ 2`. |
| T1.3, граница state | Implemented | `StateBounds.state_bound` | По запросу, при `ρ < 1` с константой `1 + ‖k‖‖u‖` и границей на `‖k‖‖wv‖`. Это гипотеза, шаг обучения сам по себе её не обеспечивает. |
| T1.4, beta_guard Stable GDN-2 как теорема Lean | Not implemented (planned) | В Rust `beta_guard` есть; в LEAN_PLAN T1.4 необязателен | Теоремы с таким именем нет. |
| `#[cube]` `recurrent_step`, `chunk_kkt`, `solve_tril`, `chunk_state_step` | Implemented | `si-kernels/src/cuda/mod.rs` | Те же уравнения, что `si-kernels/src/simt.rs`. Не на пути обучения по умолчанию. |
| `#[cube]` `chunk_wu`, `chunk_out` | Not implemented (planned) | SIMT: `simt.rs`. Эталон: `si-core/src/math/chunk.rs` `chunk_wu`, `chunk_outs` | `verify_kernels.rs` пропускает CUDA для обоих. Комментарий: `W` не материализуется в `chunk_state_step`. Строка реестра `chunk_out` в `plan.rs` всё ещё говорит, что общий `C` только численный; Lean `wy_chunk_outs` сформулирована для общего чанка. Строка устарела; Rust этот PR не меняет. |
| Fused-путь CubeCL как обучение по умолчанию | Not implemented (planned) | Фичи `si-model` `fused`, `fused-kernels` выключены (`si-model/Cargo.toml`) | Граф обучения по умолчанию — тензорные операции Burn в `si-model`. |
| `SubChunkScale` | Not implemented (planned) | Определение в `si-core/src/math/chunk.rs` | В chunked-путь Burn не подключён. |

### Цикл, история, DCA

| Пункт | Статус | Код | Заметки |
| --- | --- | --- | --- |
| Recurrent loop, `R` проходов средних блоков | Implemented | `LoopCore::forward_with_exit` в `si-model/src/nn/loop_core.rs`; пресет `ModelConfig::research` (`core_start = 4`, `core_end = 8`, `n_iter_train = 4`, выбор `{2,3,4}`) | Поведение — абзац ниже. `LoopConfig::validate` отвергает `n_iter_train < 2`, когда цикл включён. |
| Состояние GDN переносится между итерациями цикла | Implemented differently | `Gdn2Layer::forward_train` передаёт `state: None` в `chunkwise::forward` | Каждая итерация **заново прогоняет** блоки ядра, включая GDN, по текущей скрытой последовательности. Каждый такой проход **начинается с нуля**. SSM не продолжение итерации `r−1`. Переносятся скрытая последовательность, смесь lag-1 (`iteration_tail`) и история DCA (`history.push` внутри итерации). Декод хранит состояние **на пару (итерация, блок)** и пишет его **между токенами** (комментарий `LoopCore::forward_decode`). |
| History state (lag-1) | Implemented | `LoopCore::history_mix`, `HistoryStateMode` | `λ` — это `exp` от зажатого логарифма (`HISTORY_LAMBDA_LOG_CLAMP = 8`). Вклад в пространственное рассуждение не измерен. |
| Loop conditioning (AdaLN) | Implemented | `LoopCore::modulation` | Есть `AdaLn`, `Additive` и `None`. Пресет research использует `AdaLn`. |
| Exit-гейт и член `β · H(exit)` | Implemented | `LoopCore::exit_logit`; `LoopConfig::exit_entropy_weight`; `si-train/src/trainer.rs` | У research `exit_entropy_beta = 0.15` и цикл включён, тренер добавляет член. У prototype тот же beta, но цикл **выключен**, и `exit_entropy_weight` возвращает 0 (`si-core/src/config.rs`). |
| Общий KV-кэш между итерациями | Not implemented (planned) | Поле `LoopConfig::share_kv_cache` (true на обоих пресетах) | Никем не читается. `si-model/src/state.rs` объясняет, почему общий кэш изменил бы логиты, и что поиск по model/train/cli использования не нашёл. Это комментарий в коде, не отдельный дизайн-док. |
| LR warmup ≥ 1000 для loop-моделей | Implemented | `MIN_LOOP_WARMUP` в `si-train/src/error.rs`, проверка в `si-train/src/trainer.rs`, когда цикл включён; `night_config.rs` ставит `warmup_steps: 1_000`; ADR-0006 | Проверка в тренере, не в `si-core`. |
| Слой DCA | Implemented | `si-model/src/nn/dca.rs`; `TransformerBlock::new` | Включается, если `dca.enabled` и индекс слоя попадает в `every_n_layers`. Research: включено, каждый слой, `k_first = k_last = 2`. Prototype: **выключено**. |
| DCA = identity при init | Implemented | Lean `DCA.dca_init_identity`; `dca_init_weights` в `si-core`; путь нулевого `out_proj` в `nn/dca.rs` | Строка T4.1 в `verify-math` сверяет f64-эталон. Скорости и PPL из статей — не измерения этого репозитория. |
| Экстраполяция глубины на инференсе | Partial | `si generate --n-iter`; `ModelConfig.rec.n_iter_eval` | CLI может подменить `R`. Эксперимента в git, что больший `R` помогает рассуждению, нет. |

### Поведение цикла, один раз

`LoopCore::forward_with_exit` (`loop_core.rs`) идёт по `r in 0..n_iter`. Внутри
каждый `TransformerBlock::forward` ядра выполняется снова. GDN-блок вызывает
`forward_train` → `chunkwise::forward(..., None, chunk_size)`, поэтому
рекуррентное состояние этого прохода — свежий скан последовательности, а не
состояние прошлой итерации. После блоков `iteration_tail` делает обучаемый
RMSNorm и `h + λ·(h_prev − h_prev2)`, если режим истории — lag-1.
`history.push` вызывается на каждый блок каждой итерации, так что поздние
итерации видят выходы ранних как контекст DCA.

`LoopCore::forward_decode` устроен так же, но `states[r][j]` обновляет
`TransformerBlock::forward_decode` → `Gdn2Layer::forward_decode`, который
возвращает новый `Gdn2State`. Эта запись — **между токенами одной итерации**,
не между итерациями одного токена. `state.rs` пишет причину: одно общее SSM
сделало бы итерацию `r` продолжением `r−1` для того же токена, а полный
forward так не делает.

### Зрение, данные, этапы обучения

| Пункт | Статус | Код | Заметки |
| --- | --- | --- | --- |
| Башня формы SigLIP-2 + pixel-shuffle + MLP | Partial | `si-model/src/vision/mod.rs` `Siglip2Tower`, `VisionAdapter`; `ModelConfig::research` с `vision: Some(...)` | Forward башни делает `detach` (`Siglip2Tower::forward`). Веса — те, что даёт `new`. Загрузчика `google/siglip2-base-patch16-512` нет. `encoder_id` — строка конфига, не скачивание. |
| Замороженный энкодер при обучении | Partial | `detach` в `Siglip2Tower::forward`; `ParamSummary::trainable` вычитает башню при `freeze_encoder` | «Замороженность» — это detach. Прогона в git, который это проверяет, нет. |
| Текстовые прогоны с `vision: null` | Implemented | `si-cli/examples/night_config.rs` ставит `model.vision = None`; `fresh1.sh` / `fresh2.sh` берут конфиг из этого примера | Комментарий в `night_config.rs`: `si train` читает только `tokens.bin`, а QA сцен Blender тренер ещё не потребляет. **Комментарий «≈58M» у `ModelConfig::research` включает обучаемый визуальный адаптер.** Текстовые прогоны адаптер выкидывают. `estimate_params` здесь не вызывался. Тест `research_preset_is_in_30_60m_budget` проверяет только полный `research()` (зрение включено): 30–60M обучаемых. |
| Картинки в `si train` | Not implemented (planned) | в `si-cli/src/commands/train.rs` нет входа image/vision | Этап 2 (выравнивание) и этап 3 (пространственное обучение) входа в тренер не имеют. |
| Этап 1, SFT текста и математики | Partial | `si train`; `si-train/src/trainer.rs`; `si prepare-data`; mathgen в `si-data` | Цикл, подготовка данных и mathgen есть. Корпуса и логи в gitignore (`data/README.md`, `runs/README.md`). |
| Этап 4 как отдельная фаза SFT | Partial | та же команда `si train` | Один supervised-цикл, не отдельный бинарь этапа 4. |
| Этап 5, GRPO | Partial | `si-train/src/grpo.rs` `GrpoTrainer`, `advantages`, `clipped_objective`, `kl_k3` | Варианта `grpo` в `Command` (`si-cli/src/main.rs`) нет. `night_config.rs` ставит `rl: None`. |
| SymPy / HF Math-Verify | Not implemented (planned) | Трейт `SymbolicVerifier` в `grpo.rs` | Комментарий: реализация живёт во внешнем процессе. `si-data` пишет, что SymPy не вызывается; у mathgen свой проверяльщик (`mathgen::verify`). |
| Абляции A–I | Not implemented (planned) | `si-eval/src/lib.rs` упоминает сравнение конфигураций A–I | SPEC §4 называет набор и не перечисляет девять конфигов. Раннера и файлов результатов нет. |
| Пространственные бенчмарки прогнаны | Not implemented (planned) | Реестр и harness: `si-eval/src/harness.rs` `REGISTRY` (7 имён); CLI `si eval` | `load_benchmark` читает локальный JSONL и падает, если файла нет. JSONL и баллов в репозитории нет. |
| Синтетика Blender 10K → 150K | Partial | `si gen-data`; `si-data/src/blender/` | Код строит манифест, Python-скрипт, умеет запустить Blender и сверить EXR. В git у `data/` только `data/README.md`. `docs/datasets.md` упоминает `data/scenes-pilot/`; каталога в дереве нет. |
| Корпуса из SPEC §7 | Partial | Реестр `docs/datasets.md`; подготовка `si prepare-data` | Реестр описывает задуманную раскладку. Этих файлов в git нет. Политика лицензий и деконтаминации (реестр, ADR-0003/0004) — текст, не доказательство, что файлы отфильтрованы. |
| Числа воспроизводимости (ppl 12.64, токены, sha256) | Not implemented (planned) | Скрипты `rust/scripts/fresh1.sh`, `fresh2.sh` есть | Цифры есть только в документах (и в планах, которые их цитируют). Их нет в `runs/`, нет в скриптах и нет в JSON-фикстурах. Это непроверяемая запись. См. [reproducibility.md](reproducibility.md). |
| Эффективность (MFU, ток/с, 165 мс/токен) | Not implemented (planned) | `si bench` есть. `si generate` печатает мс/токен в рантайме (`generate.rs`) | Лога бенча в репозитории нет. Старое «≈165 мс/токен» — не константа в исходнике. Умолчания `TOKENS_PER_SEC` (1842 в `fresh1.sh`, 2382 в `night_config.rs`) и комментарии в `chunkwise.rs` — заявления о прошлых локальных замерах. |

### Путь декода

| Пункт | Статус | Код | Заметки |
| --- | --- | --- | --- |
| Пошаговый декод с рекуррентным состоянием и KV attention | Implemented | `SpatialIntel::forward_logits_decode` (`model.rs`); `ModelState` (`state.rs`); путь по умолчанию `generate_incremental` | Размер состояния GDN от длины контекста не растёт. KV attention растёт (таблица в `state.rs`). Промпт прогоняется по токену. |
| Полный forward на каждый новый токен | Implemented | `generate_full_forward`, флаг `--no-cache` | Оставлен для сравнения. Это не путь по умолчанию. |
| Совпадение логитов двух путей | Implemented | `si-model/tests/decode_equivalence.rs` | Заголовок теста называет допуск `1e-4` на маленьком конфиге (промпт 64, последние 32 позиции, цикл из 3). Здесь тест не запускался. |
| Старое утверждение «декод — мёртвый код, ~165 мс/токен» | Implemented differently | Утверждение было в `README.md` и `rust/README.md` | Код с ним больше не совпадает. Время здесь не воспроизведено и как текущее измерение не повторяется. |

### CLI

`Command` в `si-cli/src/main.rs`: `prepare-data`, `train`, `bench`, `eval`,
`gen-data`, `verify-math`, `generate`, `export`.

`verify-kernels` и `verify-gpu` — модули, которые зовёт `verify-math`, не
подкоманды. `verify-gpu` собирается только с `--features cuda`.

### Карта файлов Lean

Исторический `LEAN_PLAN.md` перечисляет восемь файлов теорем. В дереве ещё
есть `Basic.lean`, `ChunkAppend.lean`, `ChunkOuts.lean`, `SolveTril.lean`,
`CE.lean`, `Recompute.lean`, `FpBounds.lean`, `SmoothClamp.lean`. Список
теорем — `lean/spatial_intel/STATUS.md`. Два утверждения STATUS по-прежнему
называет не собранными в одну теорему: предел жёсткого clamp и одна теорема,
которая пакует `chunk_size · |decay_min| ≤ 80` в границу f32. Ингредиенты там
названы. Эта правка их заново не доказывала.

## Видимость репозитория

Git remote — `https://github.com/murmurspace/murmur`. Владелец описывает
репозиторий как пока закрытый. Бейджи Actions в README не стоят: анонимный
читатель закрытого репозитория их не увидит. Ссылки в `SUPPORT.md` ведут на
тот же URL и предполагают, что читатель может открыть закрытый репозиторий.
