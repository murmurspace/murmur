# THEORY NOTES — обзор исследований SPATIAL INTELLIGENCE (v1.2, 2026-12-04)

**Версия:** v1.2 · **Дата:** 2026-12-04 · **Статус:** обзор, поправленный там, где он противоречил коду
**Это перевод** [THEORY.md](THEORY.md) от 2026-12-04. При расхождении верить
английской версии.
**Карта кода:** [docs/IMPLEMENTATION_STATUS.ru.md](docs/IMPLEMENTATION_STATUS.ru.md)

v1.1 собрала обзоры субагентов (rust-ml-survey, lean-formal, papers-impl,
research-gdn2-kernels, research-loop-recipes, research-dca-code,
research-spatial-data, research-lean-ml). Эти заметки сохранены. Где они
рекомендуют зависимость, которой в репозитории нет, абзац об этом говорит.
О том, что делает код, верен файл статуса реализации.

## 1. Стек Rust

**Что использует код** (`rust/Cargo.toml`, `rust/Cargo.lock`):

- **Обучение, модель и генерация:** Burn **0.22.1**. Бэкенд выбирается в
  рантайме. Фича по умолчанию для CI — flex (CPU). CUDA — `--features cuda` у
  `si-cli`.
- **GPU-ядра:** CubeCL **0.11.4** (требование воркспейса `0.11`), крейт
  `si-kernels`. Четыре функции `#[cube(launch)]`. Это не граф обучения по
  умолчанию (фичи `si-model` `fused` и `fused-kernels` выключены).
- **Данные:** `tokenizers` 0.23, `serde` / `serde_json`, `sha2`, `exr` для
  масок Blender. Зависимостей `polars`, `arrow`, Lance, Oxen, Rerun нет.
- **Оркестрация:** `tokio` в воркспейсе. Blender — `std::process::Command` и
  сгенерированный Python-скрипт (`BlenderRunner`). `pyo3` нет.
- **Инференс:** та же модель Burn. `si generate` зовёт
  `SpatialIntel::forward_logits_decode`, если `--no-cache` не заставляет
  полный forward. candle и mistral.rs зависимостями не являются.

**Прежняя рекомендация, не то, что собрано.** v1.1 говорила Burn 0.20, candle
или mistral.rs 0.9.1 для rollout, Lance/Oxen/Rerun/polars, pyo3 и «GRPO в Rust
ещё нет». **(вывод)** это был обзор до того, как порт осел на одном стеке
Burn. GRPO теперь есть как библиотека (`si-train/src/grpo.rs`) и по-прежнему
без CLI. Распределённого обучения по-прежнему нет. Референс-порт
`swfsql/burn-deltanet` цитировался как точка старта; дерево его не вендорит.
Уравнения живут в `si-core` и `lean/spatial_intel`.

Свой backward шага обучения — сегментный рекомпьют в
`si-model/src/model.rs`, а не скопированный туториал Fusion. Chunked
cross-entropy (фича `si-train` `ce_chunked`) по умолчанию выключена; файл
Lean — `SpatialIntel/CE.lean`.

## 2. Уравнения, вокруг которых собран код

Это формулы, которыми пользуются файлы Lean и `si-core`. Пути кода статей —
источники, которые называл план (`fla/ops/gated_delta_rule/`, `fla/ops/gdn2/`,
`NVlabs/GatedDeltaNet-2`). Этот обзор те деревья заново не сверял.

### GDN-2

Рекурренция, как в `DeltaRule` и в комментарии decode-ядра:

`S' = (I − k uᵀ) (e^g · S) + k wvᵀ`, затем `o = S'ᵀ q`, где `u = b ⊙ k` и
`wv = w ⊙ v`.

- Канальный erase `b` (ось ключа), write gate `w` (ось значения).
- Decay мягко зажат в `[decay_min, decay_max]` при `decay_max ≤ 0`
  (`soft_clamp` в `si-model`, f64-эталон `si-core` `math/decay.rs`). Жёсткий
  clamp отвергнут: он убивает градиент decay (ADR-0005).
- Пресеты: L2-norm q и k, ядро свёртки 4, чанк 64. `sub_chunk = 16` — поле
  конфига; solve по умолчанию — блочная подстановка 16×16
  (`SolveMode::Blocked` в `chunkwise.rs`), а не отдельное CUDA-ядро подчанка.
- **Train:** chunked WY в `chunkwise::forward`, начальное состояние `None` на
  каждый вызов. Треугольный множитель — нильпотентная сумма или блочная
  подстановка. `SI_GDN2_SOLVE` выбирает `series`, `series64`,
  `row`/`substitution` или режим по умолчанию.
- **Decode:** `recurrent::step`, state f32, один токен, состояние возвращается
  вызывающему (`Gdn2Layer::forward_decode`).
- **Устойчивость в доказательстве:** T1.2 — только симметричный erase. T1.3
  предполагает `ρ < 1` с константой ниже. В Rust есть `beta_guard` для
  симметричной проекции. Lean T1.4 (условие Stable GDN-2 `r² = n·ν − a² ≥ 0`)
  по-прежнему необязательный пункт и не теорема в дереве.
- **Константа T1.1:** `‖x − (x·u) k‖ ≤ (1 + ‖k‖ ‖u‖) ‖x‖`
  (`Warmup.erase_expand`). Форма `√(1+‖k‖²‖u‖²)` ложна
  (`erase_sqrt_constant_counterexample`). v1.1 плана Lean писала форму с
  корнем. Доказательство её заменило. Не цитируйте корень как теорему.

### DCA

Реализованное тождество — случай init, доказанный в `DCA.dca_init_identity`:
при init-весах шаг combine возвращает последний слой стека. Формула GRN-v3 из
v1.1 (`b = 1`, `w = 0` при init, совместимость с остаточным стеком) — это
история, про которую теорема. Оценки FLOP для `d = 512, L = 24, T = 2K` в
v1.1 считались для модели, которую этот репозиторий не строит (пресет research
— 9 слоёв, контекст 2048). Это не измерения.

### Recurrent loop

Заметки статей сохранены как **внешние** утверждения, не как результаты этого
репозитория: оптимум около `R = 4`, мало выигрыша после 3–4, warmup 1000
шагов, энтропийная регуляризация, pre-norm, вычисления bf16 при state fp32,
activation checkpointing, а не усечённый BPTT, инъекция истории,
экстраполяция глубины, разделение KV «около −50% памяти», self-speculative
decoding. Источник, названный в v1.1: `github.com/ai-forever/OrbitLM`.

**Что репозиторий делает** с этими идеями:

- Минимум warmup 1000, когда цикл включён (ADR-0006, валидация конфига).
- `exit_entropy_beta = 0.15` на пресетах; тренер добавляет `β · H(exit)`,
  только если `exit_entropy_weight()` положителен (цикл включён и beta > 0).
- Обучаемый RMSNorm после каждой итерации (`LoopCore::post_norm`).
- AdaLN и история lag-1 на пресете research.
- Политики рекомпьюта `None`, `LoopOnly`, `EveryIteration` (`Recompute` в
  `si-core`). `night_config.rs` выбирает `EveryIteration`.
- Разделение KV между итерациями **не** реализовано. Поле `share_kv_cache` не
  используется. `state.rs` говорит, что общий кэш подмешал бы ключи итерации
  `r−1` в итерацию `r` и изменил логиты. Память ядра — `O(1)` по длине
  контекста, потому что состояние хранится на `(итерация, блок)`, а не потому
  что кэш общий.
- Цикл **перезапускает** слои GDN на каждой итерации и **не** продолжает SSM
  с предыдущей итерации. См. SPEC §3.3.

### Мультимодальность

v1.1: замороженного ViT SigLIP-2 и двухслойного MLP с GELU достаточно, а
гибрид 3:1 у Qwen3.5 — образец.

Пресет research следует этой форме (`vision/mod.rs`, интервал 4), а конфиг
текстового прогона зрение выключает. Опубликованный чекпоинт SigLIP-2 не
загружается. Подробности: SPEC §3.6.

## 3. Синтетика и eval

v1.1 называла BlenderProc (GPL-3.0), тайминги EEVEE Next, Kubric, Lance, Oxen,
Rerun и внешний harness (lmms-eval / lm-evaluation-harness), плюс бенчмарки
VSR, CLEVR+CoGenT, CLEVRER, CLEVR-ER, VSI-Bench, OmniSpatial, MMSI-Bench,
MindCube, SpatialEval.

**В дереве:** сэмплер сцен на Rust, генерируемый скрипт `blender -b -P`,
читатель EXR и валидатор (`si-data/src/blender/`). Крейт оценки локальный
(`si-eval`), с реестром семи бенчмарков SPEC §12, не lmms-eval. BlenderProc,
Kubric, Lance, Oxen и Rerun зависимостями не являются. Цели масштаба
(10K–150K сцен) и файлы бенчмарков в git не лежат.

## 4. Lean 4

Пин в репозитории: Lean v4.36.0 (`lean/spatial_intel/lean-toolchain`) и mathlib
v4.36.0 (`lakefile.toml`). Эта правка `lake build` не запускала.

v1.1 говорила, что теорема chunk ≡ recurrent ещё не доказана и это открытие
проекта. Это предложение историческое. Исходники теперь формулируют
`chunked_eq_recurrent` и `chunked_outs_eq_recurrent`; поиск `sorry` и `admit`
по дереву Lean пуст. Команды аудита аксиом — строки `#print axioms` в
`MainTheorem.lean`; здесь они заново не исполнялись.

В Lean, сверх исходных четырёх слоёв: блочный треугольный solve
(`SolveTril.lean`), тождества cross-entropy (`CE.lean`), рекомпьют
(`Recompute.lean`), гладкий clamp (`SmoothClamp.lean`) и границы норм
(`FpBounds.lean`). STATUS.md перечисляет два утверждения, которые всё ещё не
упакованы в одну теорему (жёсткий clamp; следствие для f32 из
`chunk_size · |decay_min| ≤ 80`).

В Lean по-прежнему нет: GRPO, FLOPs, полной семантики IEEE-754. Числовой
допуск живёт в `KERNELS` (`si-kernels/src/plan.rs`) и в умолчании CLI
verify-math (`1e-10` на f64-воротах чанка; допуски ядер больше, 2e-3 или
5e-3).

Регистрация в TorchLean (arXiv:2602.22631) была необязательной. Её нет.

## 5. Бюджеты

Набросок железа из v1.1 (4060 Ti 8 GB, 10–60M с checkpointing, цены vast.ai и
Kaggle) остаётся плановой заметкой. Цены и «около 2–3 дней» здесь не
перемерялись. SPEC §13.3 держит ту же таблицу и помечает её как план.

Умолчания скриптов, которые упоминают измеренные ток/с (`fresh1.sh` 1842,
`night_config.rs` 2382, комментарии в `chunkwise.rs`), — комментарии о прошлых
локальных замерах. Этих замеров в `runs/` нет.
