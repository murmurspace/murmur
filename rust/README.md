# SPATIAL INTELLIGENCE — Rust-стек

Реализация исследовательской архитектуры из [`../SPEC.md`](../SPEC.md) на Rust.
Это **вторая цель проекта**: не только получить работающую модель, но и собрать
весь пайплайн (архитектура, обучение, данные, генерация синтетики, валидация,
бенчмарк, RL) на Rust.

> **Статус: скелет, собранный по сертифицированной математике.**
> Код написан целиком, но **намеренно ещё не компилировался и не запускался**.
> Уравнения ядер предварительно доказаны в Lean 4 (`../lean/spatial_intel`,
> аудит аксиом чистый) и сверены численно (`../scripts/gdn2_sanity.py`).
> Первый прогон `cargo build` — отдельный этап: версии Burn/CubeCL запинены, но
> API обоих крейтов меняется (CubeCL в alpha), поэтому ожидаемы правки сигнатур,
> а не математики.

---

## 1. Карта крейтов

```
rust/
├── crates/
│   ├── si-core     эталон математики (f64, без ML-зависимостей)   ← сертифицировано
│   ├── si-model    Burn: GDN-2 (chunked + recurrent), Loop, DCA, SigLIP-2
│   ├── si-kernels  CubeCL-ядра + SIMT-эталоны их раскладки
│   ├── si-data     манифесты Blender-сцен, генератор задач, датасеты, сплиты
│   ├── si-train    цикл обучения, checkpoint/resume, GRPO
│   ├── si-eval     бенчмарки и метрики
│   └── si-cli      бинарь: train / eval / gen-data / verify-math / export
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

```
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
2. **`g` клипается** в `[decay_min, decay_max]`, `decay_max ≤ 0`: `decay > 1`
   на шаг превращает state в источник расходимости, и T1.3 перестаёт работать.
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
| Burn 0.20 / CubeCL 0.20 API дрейфует | все крейты | версии запинены; правки ожидаются в сигнатурах, не в формулах |
| Абсолютные `e^{±σ}` переполняются при сильном decay | `si_core::math::chunk`, `si_model::nn::gdn2::chunkwise` | клип `g`, state f32, под-чанковая нормировка (`SubChunkScale`), сверка с эталоном |
| Полная нильпотентная сумма `T` — `O(C)` матмулов | `chunkwise::solve_unit_lower` | осознанно: это сертифицированная форма; fused-ядро использует блочный обратный ход |
| Веса SigLIP-2 не загружены (архитектура зафиксирована, веса — позже) | `vision` | загрузка чекпоинта — отдельный шаг с проверкой карты имён |
| Чекпоинты требуют `SpatialIntel<B>: Record` | `si-train::{checkpoint, trainer}` | требование вынесено в `where`-условия; если `#[derive(Module)]` в Burn 0.20 не даёт `Record` автоматически — добавить `#[derive(Record)]` на `SpatialIntel` |
| Оптимизатор: `burn::nn::optim::{AdamW, AdamWConfig}` и `GradientsParams::from_grads` | `si-train::trainer` | сверить путь/сигнатуры при первой сборке (математика шага от этого не зависит) |
| Blender/SymPy — внешние инструменты | `si-data` | только оркестрация из Rust; Python как glue (SPEC §1) |
