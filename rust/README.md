# SPATIAL INTELLIGENCE — Rust-стек

Реализация исследовательской архитектуры из [`../SPEC.md`](../SPEC.md) на Rust.
Это **вторая цель проекта**: не только получить работающую модель, но и собрать
весь пайплайн (архитектура, обучение, данные, генерация синтетики, валидация,
бенчмарк, RL) на Rust.

> **Статус: работает.** Стек собирается, тесты зелёные, на нём проведены
> четыре прогона обучения (текст + математика) и полный набор проверок ядер.
>
> | Проверка | Результат |
> |---|---|
> | `cargo test --workspace` | 299 passed, 0 failed, 1 ignored |
> | `cargo build --release --features cuda` | 2м21с |
> | `si verify-math` | OK=12, FAIL=0, SKIP=2 (нет `#[cube]`-ядер: `chunk_wu`, `chunk_out`) |
> | `lake build` (`../lean/spatial_intel`) | 18282 jobs, exit 0, `sorry`/`admit` нет |
>
> Версии: **Burn 0.22.1, CubeCL 0.11.4** (не 0.20 — README отставал от кода).
> Уравнения ядер доказаны в Lean 4 и сверены численно; `verify-math` —
> исполняемая сверка реализации с f64-эталоном `si-core`.
>
> Чего в стеке ещё НЕТ: визуального энкодера (`vision: null`), пошагового
> инференса с KV-кэшем (`ModelState`/`forward_decode` — мёртвый код, поэтому
> `si generate` делает полный forward на токен ≈165 мс/токен), замкнутой
> валидации QA против реального рендера 3D-сцен, CLI-команды для GRPO.

---

## 1. Карта крейтов

```text
rust/
├── crates/
│   ├── si-core     эталон математики (f64, без ML-зависимостей)   ← сертифицировано
│   ├── si-model    Burn: GDN-2 (chunked + recurrent), Loop, DCA, SigLIP-2
│   ├── si-kernels  CubeCL-ядра + SIMT-эталоны их раскладки
│   ├── si-data     манифесты Blender-сцен, генератор задач, датасеты, сплиты
│   ├── si-train    цикл обучения, checkpoint/resume, GRPO
│   ├── si-eval     бенчмарки и метрики
│   └── si-cli      бинарь: train / eval / gen-data / generate / prepare-data /
│                   bench / export / verify-math / verify-gpu / verify-kernels
└── Cargo.toml      workspace, зависимости запинены
```

Правило зависимостей: `si-core` не знает ни о Burn, ни о данных. `si-model`
не знает о датасетах и оптимизаторах. `si-train` не содержит математики модели.
Такое разделение позволяет сверять слои по отдельности.

Единственный источник истины по данным — `si-data`. CLI (`si gen-data`) только
оркестрирует: сэмплирование сцен, ground truth, отношения, QA и Python-скрипт
рендера берутся из `si-data`. Дублирования генератора в CLI нет намеренно:
два источника истины для ground truth означают, что ответы модели перестанут
соответствовать картинке, и это не будет заметно.

## 2. Что именно сертифицировано

| Утверждение | Lean | Rust-реализация |
|---|---|---|
| Chunked WY ≡ рекуррентный шаг, **любой** размер чанка | `ChunkEquiv.chunked_eq_recurrent` (T2.MAIN) | `si_core::math::chunk_equiv`, `si_model::nn::gdn2::{chunkwise, recurrent}` |
| State ограничен при `ρ = e^g(1+‖k‖‖u‖) < 1` | `StateBounds.state_bound` (T1.3) | `si_core::math::ContractionCertificate` |
| Growth-граница loop-а `κ^R‖h₀‖ + C(1−κ^R)/(1−κ)` | `Loop.loop_bound` (T3.1) | `si_core::math::loop_bound` |
| Причинность итераций loop-а | `Loop.loop_causal`, `loopIter_causal` (T3.2) | `si_core::math::loop_iter` |
| DCA = identity при init | `DCA.dca_init_identity` (T4.1) | `dca_init_weights` + нулевой `out_proj` в `nn::dca` |
| Erase не растягивает при `u = βk`, `β‖k‖² ≤ 2` | `Warmup.erase_nonexpansive_symm` (T1.2) | `si_core::math::beta_guard` |
| Граница роста erase `1 + ‖k‖‖u‖` (а не `√(1+‖k‖²‖u‖²)`) | `Warmup.erase_expand` (T1.1) | `si_core::math::erase_expand_bound` |

Полный список и статус — [`../lean/spatial_intel/STATUS.md`](../lean/spatial_intel/STATUS.md).

## 3. Архитектура модели (кратко)

```text
текст ──▶ Embedding ─┬─▶ pre-блоки ─▶ recurrent core ×R ─▶ post-блоки ─▶ RMSNorm ─▶ lm_head
изображение ─▶ SigLIP-2 (frozen) ─▶ pixel-shuffle ─▶ MLP ─┘
```

* **GDN-2** (`nn::gdn2`) — основное линейное внимание. Два пути, тождественные
  по теореме: chunked WY (трейn) и рекуррентный decode (инференс).
* **Recurrent Loop** (`nn::loop_core`) — средние блоки исполняются `R` раз;
  `R ∈ {2,3,4}` при обучении, иное `R` допустимо на инференсе (экстраполяция
  глубины). Loop Conditioning — AdaLN; History State — lag-1 difference.
* **DCA** (`nn::dca`) — depth-wise attention по истории слоёв; при init
  выходной проектор нулевой, поэтому вставка не ломает baseline.
* **Full attention** (`nn::attention`) — каждый `full_attention_interval`-й слой
  (гибрид 3:1, как Qwen3.5-0.8B), GQA + RoPE.
* **Vision** (`vision`) — замороженный ViT SigLIP-2, `detach` на выходе,
  2×2 pixel-shuffle (1024 → 256 токенов), 2-слойный MLP-проектор.

Пресеты: `ModelConfig::prototype()` (10–20M) и `ModelConfig::research()`
(30–60M) — `si_core::config`. Аналитическая оценка параметров:
`si_model::model::estimate_params`.

## 4. Инварианты, которые нельзя нарушать

1. **State GDN-2 — f32**, даже при bf16-вычислениях (THEORY §2).
2. **`g` ограничен мягко** (гладкий `soft_clamp` в `[decay_min, decay_max]`,
   `si_model::nn::gdn2::soft_clamp`; f64-эталон — `si_core::math::decay::soft_clamp`),
   `decay_max ≤ 0`: `decay > 1` на шаг превращает state в источник расходимости, и
   T1.3 перестаёт работать. Жёсткий `clamp` запрещён: он обнуляет градиент по
   `a_log`/`f_proj`/`dt_bias` и убивает decay-ветку. Плюс инвариант
   `chunk_size · |decay_min| ≤ 80` (`Gdn2Config::validate`, `DECAY_SIGMA_LIMIT`).
3. **chunked и recurrent пути обязаны совпадать** — это теорема, а не
   приближение. Расхождение = баг.
4. **LR warmup ≥ 1000 шагов** для loop-моделей: иначе collapse exit-гейта,
   который не виден в LM-loss (THEORY §2).
5. **Никакой утечки test → train**: сплиты по сценам/семействам/seed
   (`si_data::manifest::assign_split`, `si_data::datasets::check_no_leakage`).
6. **Длина рассуждения не вознаграждается** в RL — только правильность,
   единицы и соблюдение ограничений (SPEC §10).

## 5. Как это будет собираться (следующий этап)

Порядок намеренно узкий: сначала математика, потом всё остальное.

```bash
cd rust
cargo test  -p si-core          # chunked ≡ recurrent на f64, сплиты, decay-гарды
cargo test  -p si-kernels       # SIMT-эталоны ≡ si_core
cargo test  -p si-model         # Burn-пути ≡ si_core (малые тензоры, feature debug-reference)
cargo run   -p si-cli -- verify-math   # исполняемая спецификация T2.MAIN
```

Дальше — по этапам SPEC §10: этап 0 (архитектура) → 1 (текст/математика) →
2 (визуальное выравнивание) → 3 (пространственное обучение) → 4 (SFT) → 5 (RL).

## 6. Известные риски (честно)

| Риск | Где | Что делаем |
|---|---|---|
| API Burn 0.22.1 / CubeCL 0.11.4 дрейфует | все крейты | версии запинены в `Cargo.toml`; после обновления прогоняются `verify-math` и `cargo test --workspace` |
| Абсолютные `e^{±σ}` переполняются при сильном decay | `si_core::math::chunk`, `si_model::nn::gdn2::chunkwise` | smooth-clamp `g` (D1) + инвариант `chunk_size·\|decay_min\| ≤ 80` (`DECAY_SIGMA_LIMIT`), state f32, сверка с f64-эталоном. **`SubChunkScale` в силиконе НЕ подключён** — существует только как определение в `si_core::math::chunk` и как тестовая конфигурация |
| Полная нильпотентная сумма `T` — `O(C)` матмулов **и усиление ошибки при TF32** | `chunkwise::solve_unit_lower` | умолчание — **блочная подстановка** 16×16 (`SolveMode::Blocked`): диагональные блоки решаются подстановкой одним проходом (15 шагов вместо 63), вне диагонали — матмулы `T_ij = −D_i Σ N_il T_lj`. Коэффициенты порядка единиц, усиления нет. Замер (`si bench --recompute every-iteration`, seq 512 / mb 4, RTX 4060 Ti): 1842 ток/с, `rel(T)` 6e-8, `\|T\|` = 1.000, пик 1298 MiB из 8188. Построчная подстановка — 908 ток/с, ряд f64 — 246 ток/с, прежний ряд f32 — 2152 ток/с но `\|T\| ≈ 10.3` и `NaN` в лоссе |
| Веса SigLIP-2 не загружены (архитектура зафиксирована, веса — позже) | `vision` | загрузка чекпоинта — отдельный шаг с проверкой карты имён |
| Чекпоинты требуют `SpatialIntel<B>: Record` | `si-train::{checkpoint, trainer}` | требование вынесено в `where`-условия; если `#[derive(Module)]` в Burn 0.20 не даёт `Record` автоматически — добавить `#[derive(Record)]` на `SpatialIntel` |
| Оптимизатор: `burn::nn::optim::{AdamW, AdamWConfig}` и `GradientsParams::from_grads` | `si-train::trainer` | сверить путь/сигнатуры при первой сборке (математика шага от этого не зависит) |
| Blender/SymPy — внешние инструменты | `si-data` | только оркестрация из Rust; Python как glue (SPEC §1) |
