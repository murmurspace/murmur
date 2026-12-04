//! Шаг обучения SFT: forward → masked cross-entropy → backward → clip → step.
//!
//! ## Что именно делает тренер
//!
//! 1. **Бюджет шагов** — `TrainConfig::steps_from_budget` (`max_steps`, иначе
//!    `tokens_budget / токенов-за-шаг`), SPEC §9.
//! 2. **LR** — `TrainConfig::lr_at` (warmup + cosine/constant/inv-sqrt).
//! 3. **Микро-батчи и backward на каждом** — `TrainConfig::grad_accum`
//!    микро-батчей на один оптимизационный шаг. `backward()` вызывается
//!    **внутри** цикла по микро-батчам, градиенты складываются в
//!    [`GradientsParams`], `optimizer.step` — один раз в конце шага. Математика
//!    та же, что у «суммы лоссов с весом `1/grad_accum`» (grad = ∂/∂θ Σ L_i / k),
//!    но память — **один** граф, а не `accum` графов сразу (perf-plan §2.1 c;
//!    в 0.22 нет `retain_graph`, поэтому старый вариант держал все графы до
//!    единственного `backward`, см. P5 в perf-brief §4).
//! 4. **Clip по норме** — `grad_clip` из конфигурации (SPEC §13.1). Реализован
//!    своим проходом по `GradientsParams` (см. `clip_gradients`): в Burn 0.22
//!    `GradientsParams::clip_by_norm` больше нет, а встроенный
//!    `GradientClipping::Norm` оптимизатора режет **каждый тензор** отдельно —
//!    это другая математика (глобальная норма ≠ набор тензорных норм), поэтому
//!    выбран собственный глобальный клип.
//! 5. **Логирование/валидация/чекпоинты** — по `log_every` / `eval_every` /
//!    `ckpt_every`.
//!
//! ## Память шага (perf-plan §2.1 d–e)
//!
//! Правила, которые держат пик VRAM предсказуемым на 8 GB (SPEC §13.2):
//!
//! * **Ни одного forward под автодиффом без `backward`/`detach`.** Граф растёт
//!   в глобальном `STATE` автодиффа, и «сиротские» подграфы живут там до
//!   следующего `backward` (perf-mem-ce §2.3). Отсюда три конкретных правила:
//!   обучающий forward — ровно один микро-батч до `backward` (п. 3 выше);
//!   валидация идёт через [`Trainer::evaluate`] (`Module::valid()` плюс
//!   `without_autodiff()` на входах — граф не строится вовсе); визуальный
//!   энкодер заморожен и детачится внутри `si-model` (`vision/mod.rs`:
//!   `x.detach()`), поэтому его активации в граф не попадают — на это
//!   опирается оценка памяти мультимодального батча.
//! * **`memory_cleanup()` в конце каждого шага** (после `optimizer.step`):
//!   «детерминированное освобождение» в CubeCL 0.11.4 — это явная очистка
//!   (`Cleanup::Explicit` + drain drop-queue + `clear_unpinned`), а не `sync()`
//!   (perf-mem-ce §1.2). В середине backward её звать нельзя: она отдаёт
//!   страницы, которые тут же понадобятся.
//! * **Предохранитель перед шагом**: если свободной по бюджету VRAM меньше
//!   [`MIN_FREE_BYTES_BEFORE_STEP`] — очистка и повторная проверка; если места
//!   всё ещё нет, шаг пропускается с `WARN` и счётчиком (см.
//!   [`StepStats::skipped`]), а не падением. Прогон останавливается только
//!   после [`MAX_CONSECUTIVE_SKIPS`] пропусков подряд.
//! * **Детектор утечки**: раз в [`LEAK_CHECK_EVERY`] шагов `bytes_reserved`
//!   сравнивается с базой после прогрева; рост больше [`LEAK_GROWTH_RATIO`]
//!   при неизменных формах — `WARN` с числами.
//!
//! ## Recurrent loop (THEORY §2)
//!
//! * `warmup_steps >= 1000` обязателен: иначе exit-gate схлопывается, и это не
//!   видно по LM-loss. Нарушение — [`TrainError::LoopWarmup`], а не warning.
//! * Лосс шага — `CE + β · H(exit)` (SPEC, Loop Conditioning): `H` — энтропия
//!   распределения выхода по итерациям (`softmax` по оси итераций), `β` —
//!   `rec.exit_entropy_beta` (0.15). Считает [`exit_entropy_penalty`], `β`
//!   берётся из [`si_core::config::LoopConfig::exit_entropy_weight`]. При
//!   `β = 0` (или `rec.enabled = false`) терм не считается вовсе: модель не
//!   строит узлов под гейт, тренер не делает лишнего `backward`, а лосс
//!   **побитово** равен прежнему CE.
//! * Число итераций на шаге: при `randomize_iterations` — равномерно из
//!   `iter_choices` (`R = 1` исключён конфигурацией), иначе `n_iter_train`.
//! * На валидации — `n_iter_eval` (проверка экстраполяции по глубине).
//!
//! ## Детерминизм
//!
//! Случайность счётная: номер итерации на шаге `s` — функция
//! `derive_seed(seed, КАНАЛ_ИТЕРАЦИЙ, s)`. Поэтому `resume` не зависит от того,
//! успел ли ГПСЧ продвинуться внутри шага, и совпадает при повторном запуске
//! с того же шага.

use std::path::PathBuf;
use std::time::Instant;

use crate::history::HISTORY_MEMORY_TAIL;
use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Int, Tensor};
use si_core::config::{ModelConfig, Recompute, RunConfig};
use si_core::rng::{SplitMix64, derive_seed};
use si_eval::metrics::{
    DEFAULT_MEMORY_BUDGET_BYTES, LEAK_GROWTH_RATIO, MIN_FREE_BYTES_BEFORE_STEP, MemoryProbe,
    MemorySnapshot, PoolMemoryProbe, headroom_bytes, pool_snapshot, reserved_growth_exceeds,
};
use si_model::SpatialIntel;
use tracing::{info, warn};

use crate::checkpoint::{Checkpoint, CheckpointManager, CheckpointMeta, OptimizerState, cfg_hash};
use crate::data_loader::{Batch, BatchPosition, BatchProvider};
use crate::error::{MIN_LOOP_WARMUP, Result, TrainError};
use crate::recompute::RecomputePlan;
use crate::skip_trend::{SkipLevel, SkipTrend};

/// Канал `derive_seed` для числа итераций цикла.
const CHANNEL_ITERATIONS: u64 = 0x1D;

/// Сколько первых шагов считать «прогревом» аллокатора для детектора утечки.
///
/// Пул нарезает страницы под реальные формы аллокаций и перестаёт расти после
/// 2–3 шагов (perf-plan §2.1 d3), поэтому база `bytes_reserved` берётся на
/// последнем шаге прогрева, а не на нулевом: на нулевом пул ещё пуст.
const MEMORY_BASELINE_STEPS: usize = 3;

/// Период сравнения `bytes_reserved` с базой в детекторе утечки (perf-plan §2.1 d6).
pub const LEAK_CHECK_EVERY: usize = 100;

/// Сколько пропусков подряд по предохранителю считать аварийной ситуацией.
///
/// perf-plan §2.1(e): «>10 пропусков подряд → checkpoint-save и останов с
/// отчётом». Ошибку возвращает [`Trainer::train_step`], цикл
/// [`Trainer::run`] её пробрасывает: прогон завершается с сообщением, а не
/// паникой и не бесконечным пропуском.
pub const MAX_CONSECUTIVE_SKIPS: usize = 10;

/// Верхняя граница числа батчей на одну валидацию по умолчанию.
///
/// Валидация — не обучение: 32 батча по `micro_batch × seq_len` дают статистику
/// лосса лучше, чем полный проход, при 8 GB VRAM (SPEC §13.2).
pub const DEFAULT_EVAL_BATCHES: usize = 32;

/// Прочитать `f64`, который мог быть записан как `null`.
///
/// `serde_json` не умеет `NaN`/`∞` и пишет их как `null`, а [`StepStats`] честно
/// кладёт `NaN` в лосс шага, который не считался. Без этого десериализатора
/// журнал истории ([`crate::history`]) не смог бы прочитать собственную запись.
fn de_float_or_nan<'de, D>(deserializer: D) -> std::result::Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value: Option<f64> = serde::Deserialize::deserialize(deserializer)?;
    Ok(value.unwrap_or(f64::NAN))
}

/// Статистика одного оптимизационного шага.
///
/// `Deserialize` (в дополнение к `Serialize`) нужен журналу истории
/// ([`crate::history::HistoryLog`]): при старте он читает последнюю запись
/// файла, чтобы продолжить историю, а не обнулить её.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StepStats {
    /// Номер шага (0-based).
    pub step: usize,
    /// Средний masked cross-entropy лосс по микро-батчам шага.
    ///
    /// На пропущенном предохранителем шаге — `NaN` («не измерено», в JSON это
    /// `null`): выдумывать число для шага, который не считался, нельзя.
    #[serde(deserialize_with = "de_float_or_nan")]
    pub loss: f64,
    /// Perplexity (`exp(loss)`).
    #[serde(deserialize_with = "de_float_or_nan")]
    pub perplexity: f64,
    /// Learning rate, применённый на этом шаге.
    pub lr: f64,
    /// Участвовавших в лоссе токенов (`0` на пропущенном шаге: данных не было).
    pub tokens: u64,
    /// Число батчей на эпоху, из которой пришли данные (`0` на пропущенном шаге).
    pub epoch: u64,
    /// Число итераций цикла на шаге (`None` — loop выключен).
    pub n_iter: Option<usize>,
    /// Длительность шага, мс.
    pub elapsed_ms: u64,
    /// Пропускная способность шага, токенов/с.
    #[serde(deserialize_with = "de_float_or_nan")]
    pub tokens_per_sec: f64,
    /// Снимок памяти пула после шага (`None` — бэкенд не отчитывается, например `flex`).
    pub memory: Option<MemorySnapshot>,
    /// Шаг пропущен предохранителем памяти: ни данных, ни весов он не тронул.
    pub skipped: bool,
}

/// Итог валидации.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct EvalStats {
    /// Средний masked cross-entropy лосс.
    pub loss: f64,
    /// Perplexity (`exp(loss)`).
    pub perplexity: f64,
    /// Токенов в валидации.
    pub n_tokens: u64,
    /// Батчей в валидации.
    pub n_batches: usize,
}

/// Итог прогона обучения.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct TrainSummary {
    /// Сделано оптимизационных шагов.
    pub steps: usize,
    /// Токенов просмотрено.
    pub tokens_seen: u64,
    /// Лосс последнего шага.
    pub last_loss: f64,
    /// Лучшая валидационная perplexity (если валидация шла).
    pub best_eval_ppl: Option<f64>,
    /// Время прогона, мс.
    pub wall_ms: u64,
    /// Шагов пропущено предохранителем памяти (perf-plan §2.1 e).
    pub skipped_steps: u64,
    /// Сколько раз за прогон вызывался `memory_cleanup()`.
    pub memory_cleanups: u64,
    /// Шагов пропущено из-за нефинитных градиентов (watchdog).
    pub nonfinite_grad_steps: u64,
    /// Доля пропусков в последнем завершившемся окне (тренд, не накопительно).
    pub skip_window_fraction: f64,
    /// Длина окна тренда, шагов.
    pub skip_window: usize,
    /// Худший уровень тренда за прогон (`quiet|warn|alarm`).
    pub skip_trend_worst: &'static str,
    /// Сколько окон тренда дали `warn`/`alarm` или ухудшение.
    pub skip_trend_alarms: u64,
    /// Пик памяти пула за прогон, байт (`None` — бэкенд не отчитывается).
    pub peak_bytes: Option<u64>,
    /// Источник измерения памяти (`None`-значения `peak_bytes` тоже надо подписывать).
    pub memory_probe: &'static str,
}

/// Проверить конфигурацию запуска до инициализации модели.
///
/// Отдельная функция, потому что все эти правила — про конфигурацию, а не про
/// железо: их нужно уметь проверять в CI и в `si-cli train --dry-run` без GPU.
///
/// Ловятся:
/// * нарушение [`RunConfig::validate`] / `TrainConfig::validate`;
/// * `warmup_steps < 1000` при включённом loop (THEORY §2);
/// * `Recompute::LoopOnly` при выключенном loop;
/// * `bf16` при `state_f32 = false` (THEORY §2);
/// * `grad_accum == 0`, `micro_batch == 0`, пустой бюджет.
pub fn validate_run(cfg: &RunConfig) -> Result<()> {
    cfg.validate()?;
    cfg.train.validate()?;

    let rec = &cfg.model.rec;
    if rec.enabled && cfg.train.warmup_steps < MIN_LOOP_WARMUP {
        return Err(TrainError::LoopWarmup {
            got: cfg.train.warmup_steps,
        });
    }
    if cfg.train.grad_accum == 0 {
        return Err(TrainError::Config(
            "grad_accum = 0: оптимизационный шаг нечем накопить".into(),
        ));
    }
    if cfg.train.micro_batch == 0 {
        return Err(TrainError::Config("micro_batch = 0".into()));
    }
    if matches!(cfg.train.recompute, Recompute::LoopOnly) && !rec.enabled {
        return Err(TrainError::Config(
            "recompute = LoopOnly при rec.enabled = false: пересчитывать нечего; \
             выберите None или Full"
                .into(),
        ));
    }
    if cfg.train.bf16 && !cfg.model.gdn.state_f32 {
        return Err(TrainError::Config(
            "bf16 = true требует gdn.state_f32 = true (THEORY §2): \
             state линейного внимания не должен накапливаться в bf16"
                .into(),
        ));
    }
    if cfg.train.grad_clip.is_finite() && cfg.train.grad_clip < 0.0 {
        return Err(TrainError::Config(format!(
            "grad_clip = {} отрицателен",
            cfg.train.grad_clip
        )));
    }
    if cfg.train.steps_from_budget() == 0 {
        return Err(TrainError::Config(
            "бюджет токенов даёт 0 шагов: проверьте tokens_budget/max_steps".into(),
        ));
    }
    // План рекомпьюта тоже проверяется здесь: он зависит только от конфигурации.
    let _ = RecomputePlan::with_policy(&cfg.model, cfg.train.recompute)?;
    Ok(())
}

/// Вердикт предохранителя памяти перед шагом (perf-plan §2.1 e).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuardVerdict {
    /// Места достаточно — либо бэкенд не отчитывается о пуле (`flex`).
    Proceed,
    /// После `memory_cleanup()` свободного всё ещё меньше порога: шаг не начинаем.
    Skip {
        /// Свободно по меркам бюджета после очистки, байт.
        free_bytes: u64,
    },
}

/// Гигиена памяти шага: очистка, предохранитель, счётчики, детектор утечки.
///
/// Отдельная структура, а не поля [`Trainer`]: правила не зависят ни от модели,
/// ни от оптимизатора, и их можно менять (бюджет, порог) без пересборки шага.
/// Все правила — из perf-plan §2.1 (d2, d3, d6, e).
#[derive(Debug, Clone, Copy)]
struct MemoryWatch {
    /// Бюджет VRAM процесса, байт: «свободно» = бюджет − `bytes_reserved`.
    budget_bytes: u64,
    /// Сколько раз вызван `memory_cleanup()` (гигиена + предохранитель).
    cleanups: u64,
    /// Сколько шагов пропущено предохранителем за прогон.
    skipped: u64,
    /// Пропусков подряд — для порога [`MAX_CONSECUTIVE_SKIPS`].
    consecutive_skips: usize,
    /// `bytes_reserved` после прогрева — база детектора утечки.
    baseline_reserved: Option<u64>,
}

impl MemoryWatch {
    /// Гигиена памяти с бюджетом по умолчанию (6.5 GiB, perf-plan §0).
    fn new() -> Self {
        Self {
            budget_bytes: DEFAULT_MEMORY_BUDGET_BYTES,
            cleanups: 0,
            skipped: 0,
            consecutive_skips: 0,
            baseline_reserved: None,
        }
    }

    /// Явная очистка пула со счётчиком (perf-plan §2.1 d4).
    ///
    /// На бэкенде без пулов (`flex`) это no-op трейта, но счётчик всё равно
    /// растёт: он меряет **вызовы** правила «очистка в конце шага», а не
    /// освобождённые байты.
    fn cleanup(&mut self, device: &Device) {
        device.memory_cleanup();
        self.cleanups = self.cleanups.saturating_add(1);
    }

    /// Предохранитель перед шагом (perf-plan §2.1 e).
    ///
    /// Порядок ровно как в плане: снимок пула → если запаса меньше
    /// [`MIN_FREE_BYTES_BEFORE_STEP`] → `memory_cleanup()` → повторный снимок →
    /// если места всё ещё нет, шаг пропускается.
    ///
    /// Запас считается по [`headroom_bytes`], то есть по `max(bytes_reserved,
    /// pages_peak)`, а не по «свободно сейчас»: очистка в конце каждого шага
    /// сбрасывает `bytes_reserved` до веса параметров, и проверка «сейчас
    /// свободно» пропускала бы шаг, который снова дойдёт до пика.
    fn guard(&mut self, device: &Device) -> GuardVerdict {
        // Бэкенд не отчитывается о пуле (flex): измерять нечего — не мешаем шагу.
        let Some(snapshot) = pool_snapshot(device) else {
            return GuardVerdict::Proceed;
        };
        if headroom_bytes(&snapshot, self.budget_bytes) >= MIN_FREE_BYTES_BEFORE_STEP {
            return GuardVerdict::Proceed;
        }
        // Первая мера — детерминированное освобождение (perf-mem-ce §1.2):
        // drain drop-queue, release пустых страниц, `clear_unpinned`.
        self.cleanup(device);
        let Some(after) = pool_snapshot(device) else {
            return GuardVerdict::Proceed;
        };
        let free = headroom_bytes(&after, self.budget_bytes);
        if free >= MIN_FREE_BYTES_BEFORE_STEP {
            GuardVerdict::Proceed
        } else {
            GuardVerdict::Skip { free_bytes: free }
        }
    }

    /// Шаг применился: серия пропусков прервана.
    fn note_applied_step(&mut self) {
        self.consecutive_skips = 0;
    }

    /// База после прогрева и детектор утечки (perf-plan §2.1 d3, d6).
    ///
    /// Формы батча в прогоне постоянны (`seq_len`/`micro_batch` из конфигурации),
    /// поэтому рост зарезервированного объёма — это утечка, а не новая форма
    /// аллокации. Единственная законная причина роста — смена `n_iter` при
    /// `randomize_iterations`; она даёт колебания в один-два тензора, а не 5 %.
    fn observe(&mut self, step: usize, snapshot: Option<MemorySnapshot>) {
        let Some(snapshot) = snapshot else {
            return;
        };
        if step < MEMORY_BASELINE_STEPS {
            self.baseline_reserved = Some(snapshot.bytes_reserved);
            return;
        }
        if step == 0 || !step.is_multiple_of(LEAK_CHECK_EVERY) {
            return;
        }
        let Some(baseline) = self.baseline_reserved else {
            return;
        };
        if reserved_growth_exceeds(baseline, snapshot.bytes_reserved, LEAK_GROWTH_RATIO) {
            let growth = (snapshot.bytes_reserved as f64 - baseline as f64)
                / (baseline.max(1) as f64)
                * 100.0;
            warn!(
                step,
                baseline_bytes = baseline,
                current_bytes = snapshot.bytes_reserved,
                growth_percent = growth,
                "рост bytes_reserved при неизменных формах: похоже на утечку памяти \
                 (perf-plan §2.1 d6)"
            );
        }
    }
}

/// Тренер SFT.
///
/// Не-generic: в Burn 0.22 бэкенда в типах нет, autodiff включается на
/// устройстве ([`Device::autodiff`]), и тренер держит это устройство полем
/// (решение D4 плана миграции). Поэтому модель, тензоры и шаги оптимизатора —
/// без параметров типа.
///
/// Модель хранится в `Option`, потому что `ModuleOptimizer::step` и
/// `Module::into_record` потребляют модуль по значению (так устроен Burn);
/// изъятие модели зафиксировано отдельной ошибкой [`TrainError::Model`], чтобы
/// паника была невозможна.
pub struct Trainer {
    cfg: RunConfig,
    cfg_hash: String,
    total_steps: usize,
    step: usize,
    tokens_seen: u64,
    model: Option<SpatialIntel>,
    optimizer: ModuleOptimizer,
    recompute: RecomputePlan,
    /// Счётное состояние ГПСЧ: `derive_seed(seed, КАНАЛ_ИТЕРАЦИЙ, step)`.
    rng_state: u64,
    device: Device,
    ckpt_dir: Option<PathBuf>,
    best_eval_ppl: Option<f64>,
    /// Хвост истории шагов в памяти (последние [`HISTORY_MEMORY_TAIL`] записей).
    ///
    /// Полная история живёт в файле ([`crate::history::HistoryLog`]): держать
    /// 39 332 записи в памяти незачем, а файл нужен для кривых обучения.
    history: Vec<StepStats>,
    /// Журнал истории на диске: дописывается на каждом шаге.
    history_log: Option<crate::history::HistoryLog>,
    /// Сколько записей истории записано в файл за этот сеанс.
    history_records: u64,
    /// Запись истории сломалась: `WARN` один раз, дальше файл не трогаем.
    history_broken: bool,
    /// Гигиена памяти шага: очистка, предохранитель, детектор утечки.
    memory: MemoryWatch,
    /// Скользящее окно пропущенных шагов: тренд вместо поштучных `WARN`.
    ///
    /// Живёт в [`Trainer`], а не в [`MemoryWatch`]: пропуски бывают и не из-за
    /// памяти (нефинитные веса, нефинитный лосс), а `MemoryWatch` — `Copy`.
    skip_trend: SkipTrend,
    /// Сколько раз применён `optimizer.step` (критерий «шаг = один step»).
    optimizer_steps: u64,
    /// Шагов пропущено из-за нефинитных градиентов (watchdog, perf-plan §2.1 e).
    nonfinite_grad_steps: u64,
    /// Сколько шагов подряд пропущено из-за нефинитного loss.
    ///
    /// Считается отдельно от [`Self::nonfinite_grad_steps`]: там шаг
    /// пропускается после нормального лосса (градиенты испорчены), здесь —
    /// сам лосс не вычислился.
    nonfinite_loss_streak: usize,
    /// Позиция в потоке данных (эпоха + курсор окон) после последнего шага.
    ///
    /// Пишется в мету чекпоинта и восстанавливается на resume: без неё
    /// продолжение молча шло бы по другим окнам (см.
    /// [`crate::data_loader::BatchPosition`]).
    position: BatchPosition,
}

impl std::fmt::Debug for Trainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trainer")
            .field("run", &self.cfg.name)
            .field("step", &self.step)
            .field("total_steps", &self.total_steps)
            .field("tokens_seen", &self.tokens_seen)
            .field("cfg_hash", &self.cfg_hash)
            .field("recompute", &self.recompute.describe())
            .field("best_eval_ppl", &self.best_eval_ppl)
            .field("memory_budget_bytes", &self.memory.budget_bytes)
            .field("memory_cleanups", &self.memory.cleanups)
            .field("skipped_steps", &self.memory.skipped)
            .field("optimizer_steps", &self.optimizer_steps)
            .field("data_position", &self.position)
            .field("history_records", &self.history_records)
            .field("history_file", &self.history_log.as_ref().map(|l| l.path()))
            .finish_non_exhaustive()
    }
}

impl Trainer {
    /// Создать тренер: проверить конфигурацию, инициализировать модель и AdamW.
    ///
    /// Все проверки вынесены в [`validate_run`], чтобы их можно было
    /// протестировать без GPU и без создания тензоров.
    ///
    /// `device` обязан быть устройством с включённым autodiff
    /// ([`Device::autodiff`], `TRAIN` §4.2): иначе `backward()` паникует на
    /// untracked-тензоре. Проверка стоит здесь, на единственной границе
    /// создания тренера, и превращает панику в понятную ошибку.
    pub fn new(cfg: RunConfig, device: Device) -> Result<Self> {
        validate_run(&cfg)?;
        if !device.is_autodiff() {
            return Err(TrainError::Config(
                "тренеру нужно устройство с autodiff: передайте device.autodiff() \
                 (иначе backward() упадёт на untracked-тензоре)"
                    .into(),
            ));
        }
        debug_assert!(
            device.is_autodiff(),
            "Trainer::new требует device.autodiff() (Burn 0.22, `TRAIN` §4.2)"
        );

        let rec = &cfg.model.rec;
        let total_steps = cfg.train.steps_from_budget();
        let recompute = RecomputePlan::with_policy(&cfg.model, cfg.train.recompute)?;
        let hash = cfg_hash(&cfg)?;

        // Гиперпараметры в `TrainConfig` — f64 (они же в мете и в отчётах),
        // а `AdamWConfig` 0.22 принимает f32: сужаем на границе, как и раньше.
        let optimizer = AdamWConfig::new()
            .with_beta_1(cfg.train.beta1 as f32)
            .with_beta_2(cfg.train.beta2 as f32)
            .with_epsilon(cfg.train.eps as f32)
            .with_weight_decay(cfg.train.weight_decay as f32)
            .init();

        let model = SpatialIntel::init(&cfg.model, &device);
        let ckpt_dir = Some(PathBuf::from(&cfg.out_dir).join("ckpt"));
        let rng_state = derive_seed(cfg.train.seed, CHANNEL_ITERATIONS, 0);
        // Проверка «бэкенд умеет отчитываться о пуле» — до цикла обучения:
        // от неё зависит, работает ли предохранитель памяти (perf-plan §2.1 e).
        let snapshot_usage = pool_snapshot(&device);

        // История шагов — append-only журнал: существующий файл читается и
        // продолжается (дефект гигиены: `--resume` перезаписывал его своими
        // шагами). Ошибка открытия не должна останавливать обучение: история —
        // диагностика, а не критерий корректности шага.
        let history_path = PathBuf::from(&cfg.out_dir).join(crate::history::HISTORY_FILE_NAME);
        let (history_log, history_records) = match crate::history::HistoryLog::open(&history_path) {
            Ok(log) => {
                info!(
                    path = %log.path().display(),
                    resumed_from_step = log.last_step().map(|s| s as u64),
                    "история шагов: продолжаем существующий журнал (не перезаписываем)"
                );
                (Some(log), 0)
            }
            Err(e) => {
                warn!(
                    path = %history_path.display(),
                    error = %e,
                    "история шагов недоступна: шаги в файл не пишутся"
                );
                (None, 0)
            }
        };

        info!(
            run = %cfg.name,
            total_steps,
            tokens_budget = cfg.train.tokens_budget,
            tokens_per_step = cfg.train.tokens_per_step(),
            grad_accum = cfg.train.grad_accum,
            warmup = cfg.train.warmup_steps,
            loop = rec.enabled,
            n_iter_train = rec.n_iter_train,
            cfg_hash = %hash,
            "тренер инициализирован"
        );
        if cfg.train.bf16 {
            info!("bf16-вычисления: master-веса fp32 (SPEC §13.1)");
        }
        if let Some(usage) = &snapshot_usage {
            info!(
                memory_budget_bytes = DEFAULT_MEMORY_BUDGET_BYTES,
                bytes_reserved = usage.bytes_reserved,
                bytes_in_use = usage.bytes_in_use,
                "аллокатор отчитывается о пуле: включены предохранитель шага и детектор утечки"
            );
        } else {
            info!(
                "бэкенд не отчитывается о пуле памяти: предохранитель шага выключен \
                 (ожидаемо для flex)"
            );
        }
        if let Some(v) = &cfg.model.vision {
            let total = cfg.train.seq_len.saturating_add(v.n_visual_tokens());
            if total > cfg.model.max_seq_len {
                warn!(
                    seq_len = cfg.train.seq_len,
                    n_visual = v.n_visual_tokens(),
                    max_seq_len = cfg.model.max_seq_len,
                    "мультимодальный батч не поместится в контекст: уменьшите train.seq_len                      (текстовые батчи при этом работают)"
                );
            }
        }

        Ok(Self {
            cfg,
            cfg_hash: hash,
            total_steps,
            step: 0,
            tokens_seen: 0,
            model: Some(model),
            optimizer,
            recompute,
            rng_state,
            device,
            ckpt_dir,
            best_eval_ppl: None,
            history: Vec::new(),
            history_log,
            history_records,
            history_broken: false,
            memory: MemoryWatch::new(),
            optimizer_steps: 0,
            nonfinite_grad_steps: 0,
            skip_trend: SkipTrend::default(),
            nonfinite_loss_streak: 0,
            position: BatchPosition::START,
        })
    }

    /// Конфигурация запуска.
    pub fn config(&self) -> &RunConfig {
        &self.cfg
    }

    /// Конфигурация модели.
    pub fn model_config(&self) -> &ModelConfig {
        &self.cfg.model
    }

    /// Хэш конфигурации (см. [`crate::checkpoint::cfg_hash`]).
    pub fn cfg_hash(&self) -> &str {
        &self.cfg_hash
    }

    /// Текущий шаг.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Всего шагов по бюджету.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Просмотрено токенов.
    pub fn tokens_seen(&self) -> u64 {
        self.tokens_seen
    }

    /// Позиция в потоке данных: эпоха и курсор окон после последнего шага.
    ///
    /// Её пишет [`Self::save_checkpoint`] в мету и восстанавливает
    /// [`Self::resume_from_latest`]; CLI обязан после resume вызвать
    /// `BatchProvider::seek(epoch, cursor)`, иначе провайдер останется на
    /// нулевом окне и продолжение пойдёт по другим данным.
    pub fn data_position(&self) -> BatchPosition {
        self.position
    }

    /// План рекомпьюта (для логов и отчёта об абляции).
    pub fn recompute_plan(&self) -> &RecomputePlan {
        &self.recompute
    }

    /// Хвост истории шагов в памяти (последние [`HISTORY_MEMORY_TAIL`] записей).
    ///
    /// Полная история — в файле [`Self::history_path`]: [`Self::run`] дописывает
    /// туда каждую запись сразу после шага, поэтому обрыв прогона её не теряет.
    pub fn history(&self) -> &[StepStats] {
        &self.history
    }

    /// Путь журнала истории (`None` — файл недоступен).
    pub fn history_path(&self) -> Option<&std::path::Path> {
        self.history_log.as_ref().map(|log| log.path())
    }

    /// Сколько записей истории записано в файл за этот сеанс.
    pub fn history_records(&self) -> u64 {
        self.history_records
    }

    /// Шаг последней записи в файле истории на момент старта тренера
    /// (`None` — файла не было или он пуст).
    pub fn history_last_step(&self) -> Option<usize> {
        self.history_log.as_ref().and_then(|log| log.last_step())
    }

    /// Записать статистику шага в память (хвост) и в журнал на диске.
    ///
    /// Запись в файл — best-effort: сбой диагностики не должен убивать ночной
    /// прогон, но и молчать о нём нельзя (`WARN` один раз, дальше не пытаемся).
    fn note_stats(&mut self, stats: StepStats) {
        self.history.push(stats);
        if self.history.len() > HISTORY_MEMORY_TAIL {
            // Держим ровно хвост: полная история уже в файле.
            let excess = self.history.len() - HISTORY_MEMORY_TAIL;
            self.history.drain(..excess);
        }

        let mut written = None;
        if !self.history_broken
            && let Some(log) = self.history_log.as_mut()
        {
            written = Some(log.append(&stats));
        }
        match written {
            None => {}
            Some(Ok(outcome)) => {
                self.history_records = self.history_records.saturating_add(1);
                if let crate::history::AppendOutcome::ReplacedTail { dropped } = outcome {
                    info!(
                        step = stats.step,
                        dropped, "история шагов: записи с этим и большим шагом перезаписаны"
                    );
                }
            }
            Some(Err(e)) => {
                self.history_broken = true;
                warn!(
                    step = stats.step,
                    error = %e,
                    "история шагов: запись не удалась — дальнейшие шаги в файл не пишутся"
                );
            }
        }
    }

    /// Лучшая валидационная perplexity.
    pub fn best_eval_ppl(&self) -> Option<f64> {
        self.best_eval_ppl
    }

    /// Модель (для экспорта/оценки).
    pub fn model(&self) -> Result<&SpatialIntel> {
        self.model
            .as_ref()
            .ok_or_else(|| TrainError::Model("модель изъята из тренера".into()))
    }

    /// Переопределить каталог чекпоинтов (по умолчанию `out_dir/ckpt`).
    ///
    /// Каталог создаётся сразу, а не при первой записи: иначе аварийное
    /// сохранение (`save_before_abort`) на раннем шаге падало с «нет меты …:
    /// No such file or directory» — ровно это случилось на шаге 683 ночи #1,
    /// когда прогон остановился, не сохранив ничего.
    pub fn set_checkpoint_dir(&mut self, dir: impl Into<PathBuf>) {
        let dir = dir.into();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            warn!(
                dir = %dir.display(),
                error = %e,
                "каталог чекпоинтов не создался — сохранение может не сработать"
            );
        }
        self.ckpt_dir = Some(dir);
    }

    /// Задать бюджет VRAM процесса, байт (по умолчанию [`DEFAULT_MEMORY_BUDGET_BYTES`]).
    ///
    /// Бюджет нужен предохранителю памяти: Burn 0.22 не отдаёт свободный объём
    /// карты (perf-mem-ce §1.1), поэтому «свободно» считается как
    /// `бюджет − bytes_reserved`. Для карты другого размера бюджет задаётся
    /// здесь — до первого [`Trainer::train_step`].
    pub fn set_memory_budget_bytes(&mut self, bytes: u64) {
        self.memory.budget_bytes = bytes;
    }

    /// Текущий бюджет VRAM процесса, байт.
    pub fn memory_budget_bytes(&self) -> u64 {
        self.memory.budget_bytes
    }

    /// Сколько раз за прогон вызывался `memory_cleanup()`.
    ///
    /// Правило «одна очистка на шаг» проверяется этим счётчиком: предохранитель
    /// может добавить очистку сверху, но только когда бэкенд сообщает о нехватке
    /// памяти (на `flex` отчёта нет, поэтому там ровно один вызов на шаг).
    /// Сколько шагов пропущено из-за нефинитных градиентов.
    pub fn nonfinite_grad_steps(&self) -> u64 {
        self.nonfinite_grad_steps
    }

    pub fn memory_cleanups(&self) -> u64 {
        self.memory.cleanups
    }

    /// Сколько шагов пропущено предохранителем памяти.
    pub fn skipped_steps(&self) -> u64 {
        self.memory.skipped
    }

    /// Сколько раз применён `optimizer.step` (должен совпадать с числом шагов).
    pub fn optimizer_steps(&self) -> u64 {
        self.optimizer_steps
    }

    /// Снимок памяти пула прямо сейчас (`None` — бэкенд не отчитывается).
    pub fn memory_snapshot(&self) -> Option<MemorySnapshot> {
        pool_snapshot(&self.device)
    }

    /// LR текущего шага.
    fn lr_at(&self, step: usize) -> f64 {
        self.cfg.train.lr_at(step, self.total_steps)
    }

    /// Число итераций цикла для текущего шага (`None` — loop выключен).
    fn n_iter_for_step(&mut self) -> Option<usize> {
        let rec = &self.cfg.model.rec;
        if !rec.enabled {
            return None;
        }
        self.rng_state = derive_seed(self.cfg.train.seed, CHANNEL_ITERATIONS, self.step as u64);
        if rec.randomize_iterations {
            let mut rng = SplitMix64::new(self.rng_state);
            Some(rng.pick_iterations(&rec.iter_choices))
        } else {
            Some(rec.n_iter_train)
        }
    }

    /// Один оптимизационный шаг: микро-батчи, backward на каждом, один `step`.
    ///
    /// ## Математика (не меняется)
    ///
    /// Лосс шага — среднее по микро-батчам: `L = Σ_i L_i / accum`, где `L_i` —
    /// masked cross-entropy `i`-го микро-батча (деление на маску — внутри
    /// [`masked_cross_entropy`]). Градиент шага — `∂L/∂θ = Σ_i ∂L_i/∂θ / accum`,
    /// то есть то же, что давал один `backward()` по сумме лоссов: сложение
    /// линейно и ассоциативно, порядок суммирования — по возрастанию `i`
    /// (как и раньше).
    ///
    /// ## Память (perf-plan §2.1 c, e)
    ///
    /// * `backward()` — **внутри** цикла: живёт ровно один граф микро-батча.
    ///   Старый вариант держал `accum` графов (P5 в perf-brief §4), потому что
    ///   в 0.22 нет `retain_graph`.
    /// * Градиенты складываются в [`GradientsParams`] через `accumulate_grads`
    ///   (в 0.22 `register` **заменяет** тензор, а не складывает).
    /// * `optimizer.step` — один раз, после цикла: число шагов оптимизатора
    ///   равно числу вызовов этого метода (счётчик [`Trainer::optimizer_steps`]).
    /// * `memory_cleanup()` — в конце шага, после `optimizer.step`.
    /// * предохранитель памяти — до первого `forward`.
    pub fn train_step(&mut self, provider: &mut dyn BatchProvider) -> Result<StepStats> {
        if self.step >= self.total_steps {
            return Err(TrainError::Config(format!(
                "бюджет исчерпан: шаг {} из {}",
                self.step, self.total_steps
            )));
        }
        let started = Instant::now();
        let n_iter = self.n_iter_for_step();
        let accum = self.cfg.train.grad_accum.max(1);

        // Предохранитель (perf-plan §2.1 e) — до первого forward: иначе первая
        // же крупная аллокация активаций упирается в `device allocation failed`.
        if let GuardVerdict::Skip { free_bytes } = self.memory.guard(&self.device) {
            self.memory.skipped = self.memory.skipped.saturating_add(1);
            self.memory.consecutive_skips += 1;
            let consecutive = self.memory.consecutive_skips;
            warn!(
                step = self.step,
                free_bytes,
                budget_bytes = self.memory.budget_bytes,
                skipped_total = self.memory.skipped,
                consecutive,
                "шаг пропущен: свободной VRAM меньше порога предохранителя \
                 (perf-plan §2.1 e)"
            );
            if consecutive > MAX_CONSECUTIVE_SKIPS {
                return Err(TrainError::Config(format!(
                    "предохранитель памяти: {consecutive} пропущенных шагов подряд \
                     (свободно {free_bytes} Б из бюджета {} Б); сохраните чекпоинт и \
                     остановите прогон — уменьшите micro_batch/seq_len или включите \
                     recompute (perf-plan §2.1 e)",
                    self.memory.budget_bytes
                )));
            }
            let stats = StepStats {
                step: self.step,
                loss: f64::NAN,
                perplexity: f64::NAN,
                lr: self.lr_at(self.step),
                tokens: 0,
                epoch: 0,
                n_iter,
                elapsed_ms: elapsed_ms(started),
                tokens_per_sec: 0.0,
                memory: pool_snapshot(&self.device),
                skipped: true,
            };
            self.advance_step(0, true);
            return Ok(stats);
        }

        let mut accumulated = GradientsParams::new();
        let mut loss_sum = 0.0f64;
        let mut tokens: u64 = 0;
        let mut epoch: u64 = 0;
        let mut n_micro = 0usize;

        for _ in 0..accum {
            let batch = provider
                .next_batch()?
                .ok_or_else(|| TrainError::Data("провайдер не выдал батч".into()))?;
            tokens = tokens.saturating_add(batch.n_tokens as u64);
            epoch = batch.epoch;
            // Позиция снимается сразу после выдачи батча: она относится к
            // СЛЕДУЮЩЕМУ окну и обязана быть верной на любом пути выхода из
            // шага (в том числе на пропуске по нефинитному лоссу), иначе
            // чекпоинт укажет не туда.
            self.position = BatchPosition {
                epoch: provider.epoch(),
                cursor: provider.cursor(),
            };

            let value = self.micro_batch_step(&batch, n_iter, accum, &mut accumulated)?;
            if !value.is_finite() {
                // Одиночный нефинитный лосс — это, как правило, выброс в батче
                // или редкая численная аномалия на одной партии, а не признак
                // того, что обучение испорчено (на шаге 683 ночи #1 loss был
                // 6.74, а следующий батч дал inf). Поэтому шаг пропускается:
                // градиенты этой партии отбрасываются, веса не меняются.
                //
                // Останавливаемся только на серии подряд: если inf идёт батч за
                // батчем, это уже нестабильность архитектуры или расписания, и
                // продолжать бессмысленно.
                self.nonfinite_loss_streak = self.nonfinite_loss_streak.saturating_add(1);
                // Эпоха и курсор в логе — не украшение: по ним видно, на каком
                // именно участке потока лосс вылетел (данные или архитектура), и
                // с какой позиции продолжать после рестарта.
                //
                // Само значение тоже обязательно: `inf` и `NaN` — разные диагнозы
                // (`inf` — переполнение лосса/активаций, `NaN` — `0·inf` или
                // `inf − inf` внутри шага), и без числа в логе их не различить.
                // Пишется как поле `f64`, поэтому в выводе видно `NaN`, `inf`
                // или `-inf` — именно то, что нужно для диагноза.
                warn!(
                    step = self.step,
                    epoch = self.position.epoch,
                    cursor = self.position.cursor,
                    loss = value,
                    n_iter = n_iter.unwrap_or(0),
                    streak = self.nonfinite_loss_streak,
                    limit = MAX_CONSECUTIVE_SKIPS,
                    "нефинитный loss: шаг пропущен, градиенты отброшены"
                );
                if self.nonfinite_loss_streak >= MAX_CONSECUTIVE_SKIPS {
                    // Перед остановом сохраняем прогресс (best-effort): при
                    // устойчивом NaN прогон дальше бессмыслен, но часы работы
                    // терять незачем.
                    self.save_before_abort(&format!("nonfinite-loss-{}", self.step));
                    return Err(TrainError::NonFinite {
                        step: self.step,
                        what: "loss",
                    });
                }
                self.memory.cleanup(&self.device);
                let memory = pool_snapshot(&self.device);
                self.memory.observe(self.step, memory);
                let stats = StepStats {
                    step: self.step,
                    loss: f64::NAN,
                    perplexity: f64::NAN,
                    lr: self.lr_at(self.step),
                    tokens,
                    epoch,
                    n_iter,
                    elapsed_ms: elapsed_ms(started),
                    tokens_per_sec: 0.0,
                    memory,
                    skipped: true,
                };
                self.advance_step(0, true);
                return Ok(stats);
            }
            self.nonfinite_loss_streak = 0;
            loss_sum += value;
            n_micro += 1;
        }

        if n_micro == 0 {
            return Err(TrainError::Config(
                "ни один микро-батч не участвовал в шаге".into(),
            ));
        }
        let loss_value = loss_sum;

        let model = self
            .model
            .take()
            .ok_or_else(|| TrainError::Model("модель изъята перед шагом оптимизатора".into()))?;
        let (params, grads_finite) =
            clip_gradients(&model, accumulated, self.cfg.train.grad_clip as f32);
        let lr = self.lr_at(self.step);
        if !grads_finite {
            // Watchdog: нефинитные градиенты не пускаем в оптимизатор.
            // Шаг пропускается (веса целы), модель возвращается на место.
            self.nonfinite_grad_steps = self.nonfinite_grad_steps.saturating_add(1);
            warn!(
                step = self.step,
                epoch = self.position.epoch,
                cursor = self.position.cursor,
                skipped_total = self.nonfinite_grad_steps,
                "нефинитные градиенты: шаг пропущен, веса не изменены"
            );
            self.model = Some(model);
            self.memory.cleanup(&self.device);
            let memory = pool_snapshot(&self.device);
            self.memory.observe(self.step, memory);
            let secs = started.elapsed().as_secs_f64().max(f64::MIN_POSITIVE);
            let stats = StepStats {
                step: self.step,
                loss: loss_value,
                perplexity: loss_value.exp(),
                lr,
                tokens,
                epoch,
                n_iter,
                elapsed_ms: elapsed_ms(started),
                tokens_per_sec: tokens as f64 / secs,
                memory,
                skipped: true,
            };
            self.advance_step(0, true);
            return Ok(stats);
        }
        let updated = self.optimizer.step(lr, model, params);
        self.model = Some(updated);
        self.optimizer_steps = self.optimizer_steps.saturating_add(1);

        // Конец шага: детерминированное освобождение (perf-plan §2.1 d4).
        // Только здесь — в середине backward очистка отдала бы страницы,
        // которые понадобятся на этом же backward (perf-mem-ce §2.2).
        self.memory.cleanup(&self.device);
        let memory = pool_snapshot(&self.device);
        self.memory.observe(self.step, memory);

        let secs = started.elapsed().as_secs_f64().max(f64::MIN_POSITIVE);
        let stats = StepStats {
            step: self.step,
            loss: loss_value,
            perplexity: loss_value.exp(),
            lr,
            tokens,
            epoch,
            n_iter,
            elapsed_ms: elapsed_ms(started),
            tokens_per_sec: tokens as f64 / secs,
            memory,
            skipped: false,
        };

        self.memory.note_applied_step();
        self.advance_step(tokens, false);
        Ok(stats)
    }

    /// Сдвинуть счётчики прогона после шага (в том числе пропущенного).
    ///
    /// Номер итерации для следующего шага выводится из его номера
    /// (`derive_seed`), поэтому повторный вывод после инкремента — не «двойной
    /// расход» ГПСЧ, а восстановление того же счётного состояния.
    fn advance_step(&mut self, tokens: u64, skipped: bool) {
        self.step += 1;
        self.tokens_seen = self.tokens_seen.saturating_add(tokens);
        self.rng_state = derive_seed(self.cfg.train.seed, CHANNEL_ITERATIONS, self.step as u64);
        self.note_skip_trend(skipped);
    }

    /// Учесть шаг в скользящем окне и, если окно завершилось, отчитаться.
    ///
    /// Поштучные `WARN` о пропуске отвечают на вопрос «что случилось с этим
    /// шагом», но не на вопрос «мы вообще учимся?». Окно из
    /// [`crate::skip_trend::DEFAULT_WINDOW`] шагов даёт второе: долю `k/W` и её
    /// изменение относительно предыдущего окна. Пишется один раз на окно —
    /// иначе лог ночи вырастет ровно от того, от чего уходим.
    fn note_skip_trend(&mut self, skipped: bool) {
        let Some(verdict) = self.skip_trend.observe(self.step as u64, skipped) else {
            return;
        };
        if !verdict.is_notable() {
            return;
        }
        match verdict.level {
            SkipLevel::Alarm => warn!(
                step = verdict.last_step,
                skipped = verdict.skipped,
                window = verdict.window,
                fraction = verdict.fraction,
                previous_fraction = verdict.previous_fraction,
                worsening = verdict.worsening,
                "тренд пропусков: {}",
                verdict.summary_line()
            ),
            _ => info!(
                step = verdict.last_step,
                skipped = verdict.skipped,
                window = verdict.window,
                fraction = verdict.fraction,
                previous_fraction = verdict.previous_fraction,
                worsening = verdict.worsening,
                "тренд пропусков: {}",
                verdict.summary_line()
            ),
        }
    }

    /// Скользящее окно пропусков (для тестов и отчётов).
    pub fn skip_trend(&self) -> &SkipTrend {
        &self.skip_trend
    }

    /// Основной цикл обучения до исчерпания бюджета.
    ///
    /// `eval` — валидационный источник (обычно отдельный корпус); при `None`
    /// валидация не выполняется, и `eval_every` игнорируется.
    ///
    /// Оба провайдера строятся на том же устройстве, что и тренер: в 0.22
    /// устройство — рантайм-значение, а не тип, поэтому «eval на inner-бэкенде»
    /// выражается не типом, а `model.valid()` плюс `without_autodiff()` на
    /// входах внутри [`Trainer::evaluate`] (правило orphan-графов, см. док
    /// модуля).
    pub fn run(
        &mut self,
        train: &mut dyn BatchProvider,
        mut eval: Option<&mut dyn BatchProvider>,
    ) -> Result<TrainSummary> {
        let wall_start = Instant::now();
        let mut last_loss = f64::NAN;
        // Пик памяти пула за прогон: `None`, пока бэкенд не отчитается ни разу.
        let mut peak_bytes: Option<u64> = None;

        while self.step < self.total_steps {
            let stats = self.train_step(train)?;
            last_loss = stats.loss;
            // История пишется сразу после шага: обрыв прогона её не теряет, а
            // `--resume` продолжает файл, а не перезаписывает (см. `note_stats`).
            self.note_stats(stats);
            // Проба создаётся на шаг: она держит `&self.device`, а `train_step`
            // выше берёт `&mut self` (долгоживущая ссылка запретила бы вызов).
            if let Some(peak) = PoolMemoryProbe::new(&self.device).peak_bytes() {
                peak_bytes = Some(peak_bytes.map_or(peak, |prev| prev.max(peak)));
            }

            // Периоды копируются, а не берутся ссылкой: ниже нужен `&mut self`
            // (сохранение чекпоинта лучшего шага), а долгоживущая ссылка на
            // конфигурацию его запретила бы.
            let (log_every, eval_every, ckpt_every) = (
                self.cfg.train.log_every,
                self.cfg.train.eval_every,
                self.cfg.train.ckpt_every,
            );
            let finished = self.step >= self.total_steps;
            if log_every > 0 && (self.step.is_multiple_of(log_every) || finished) {
                info!(
                    step = stats.step,
                    total = self.total_steps,
                    loss = stats.loss,
                    ppl = stats.perplexity,
                    lr = stats.lr,
                    tokens_seen = self.tokens_seen,
                    tokens_per_s = stats.tokens_per_sec,
                    epoch = stats.epoch,
                    n_iter = stats.n_iter,
                    step_ms = stats.elapsed_ms,
                    skipped = stats.skipped,
                    bytes_reserved = stats.memory.map(|m| m.bytes_reserved),
                    bytes_in_use = stats.memory.map(|m| m.bytes_in_use),
                    bytes_padding = stats.memory.map(|m| m.bytes_padding),
                    pages_peak_bytes = stats.memory.map(|m| m.pages_peak_bytes),
                    "шаг обучения"
                );
            }

            if eval_every > 0
                && self.step.is_multiple_of(eval_every)
                && let Some(provider) = eval.as_mut()
            {
                let e = self.evaluate(*provider, DEFAULT_EVAL_BATCHES)?;
                let improved = self.best_eval_ppl.map(|b| e.perplexity < b).unwrap_or(true);
                if improved {
                    self.best_eval_ppl = Some(e.perplexity);
                    // Лучший по валидации чекпоинт обязан существовать на диске:
                    // retention не удаляет только то, что помечено маркером
                    // `best.json` (см. `save_best_checkpoint`).
                    let _ = self.save_best_checkpoint(e.perplexity)?;
                }
                info!(
                    step = self.step,
                    val_loss = e.loss,
                    val_ppl = e.perplexity,
                    val_tokens = e.n_tokens,
                    val_batches = e.n_batches,
                    best = ?self.best_eval_ppl,
                    "валидация"
                );
            }

            if ckpt_every > 0 && self.step.is_multiple_of(ckpt_every) {
                let meta = self.save_checkpoint(None)?;
                info!(
                    step = meta.step,
                    file = %meta.model_file,
                    "чекпоинт сохранён"
                );
            }
        }

        Ok(TrainSummary {
            steps: self.step,
            tokens_seen: self.tokens_seen,
            last_loss,
            best_eval_ppl: self.best_eval_ppl,
            wall_ms: wall_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
            skipped_steps: self.memory.skipped,
            skip_window_fraction: self.skip_trend.current_fraction(),
            skip_window: self.skip_trend.capacity(),
            skip_trend_worst: self.skip_trend.worst_level().name(),
            skip_trend_alarms: self.skip_trend.alarmed_windows(),
            memory_cleanups: self.memory.cleanups,
            nonfinite_grad_steps: self.nonfinite_grad_steps,
            peak_bytes,
            memory_probe: PoolMemoryProbe::new(&self.device).name(),
        })
    }

    /// Валидация на отдельном корпусе (без графа, fp32-арифметика бэкенда).
    ///
    /// `Module::valid()` в 0.22 заменяет трейт автодиффа модуля (`TRAIN` §4.4):
    /// возвращается та же модель с выключенным требованием градиентов. Одного
    /// `valid()` мало: входы приходят из батчера, построенного на autodiff-
    /// устройстве, поэтому они дополнительно переносятся `without_autodiff()` —
    /// иначе операция «константа с autodiff-устройства × параметр без графа» всё
    /// равно прошла бы через диспетчер автодиффа. Правило: **ни одного forward
    /// под автодиффом без `backward`** (см. док модуля, perf-mem-ce §2.3).
    pub fn evaluate(
        &self,
        provider: &mut dyn BatchProvider,
        max_batches: usize,
    ) -> Result<EvalStats> {
        if max_batches == 0 {
            return Err(TrainError::Eval("max_batches = 0".into()));
        }
        let model = self.model()?.valid();
        let rec = &self.cfg.model.rec;
        let n_iter = if rec.enabled {
            Some(rec.n_iter_eval)
        } else {
            None
        };

        let mut nll_sum = 0.0f64;
        let mut n_tokens: u64 = 0;
        let mut n_batches = 0usize;
        let mut attempts = 0usize;
        // Валидация — измерение, а не обучение: один нефинитный батч не должен
        // останавливать ночной прогон. Ограничение попыток не даёт зациклиться,
        // если нефинитны все батчи валидации.
        let attempt_limit = max_batches.saturating_mul(2);

        while n_batches < max_batches && attempts < attempt_limit {
            attempts += 1;
            let Some(batch) = provider.next_batch()? else {
                break;
            };
            // Префикс считаем ДО передачи `batch.images` в модель: поле
            // перемещается, и после вызова `batch.images` уже не прочитать.
            let visual_prefix = self.visual_prefix(&batch)?;
            // Входы — вне автодиффа: валидация не строит граф вовсе.
            let input = batch.input.clone().without_autodiff();
            let images = batch.images.map(|images| images.without_autodiff());
            let logits = model.forward_logits(input, images, n_iter, &self.cfg.model);
            let (targets, loss_mask) =
                align_targets(batch.targets, batch.loss_mask, visual_prefix, &batch.input)?;
            let loss = masked_cross_entropy(logits, targets, loss_mask)?;
            let value = read_scalar(loss, "val_loss")?;
            if !value.is_finite() {
                // Пропуск батча, а не остановка: на шаге 1500 ночи #1 именно
                // inf в валидации убил стабильно учившийся прогон (loss на
                // трейне был 6.46). Если нефинитны все батчи, ниже сработает
                // проверка `n_batches == 0` — тогда это уже не выброс.
                warn!(
                    step = self.step,
                    attempt = attempts,
                    epoch = provider.epoch(),
                    cursor = provider.cursor(),
                    val_loss = value,
                    "нефинитный val_loss: батч пропущен"
                );
                continue;
            }
            let weight = batch.n_tokens.max(1) as f64;
            nll_sum += value * weight;
            n_tokens = n_tokens.saturating_add(batch.n_tokens as u64);
            n_batches += 1;
        }

        if n_batches == 0 {
            return Err(TrainError::Eval(
                "валидационный провайдер не выдал ни одного батча".into(),
            ));
        }
        let mean = nll_sum / (n_tokens.max(1) as f64);
        Ok(EvalStats {
            loss: mean,
            perplexity: mean.exp(),
            n_tokens,
            n_batches,
        })
    }

    /// Число визуальных токенов-префикса в батче (`0` для текстового).
    ///
    /// `si-model::forward_logits` добавляет визуальные токены **в начало**
    /// последовательности: выход имеет длину `n_visual + n_text`. Поэтому цели и
    /// маска лосса дополняются нулями на `n_visual` позиций (см. [`align_targets`]).
    fn visual_prefix(&self, batch: &Batch) -> Result<usize> {
        if batch.images.is_none() {
            return Ok(0);
        }
        let vision = self.cfg.model.vision.as_ref().ok_or_else(|| {
            TrainError::Model(
                "батч содержит изображения, но model.vision = None (текстовая абляция)".into(),
            )
        })?;
        let n_visual = vision.n_visual_tokens();
        let total = self.cfg.train.seq_len.saturating_add(n_visual);
        if total > self.cfg.model.max_seq_len {
            // `si-model` содержит assert на `s_total <= max_seq_len`: лучше
            // вернуть ошибку здесь, чем упасть в недрах forward.
            return Err(TrainError::Model(format!(
                "визуальный префикс: train.seq_len {} + {n_visual} визуальных токенов =                  {total} > model.max_seq_len {}",
                self.cfg.train.seq_len, self.cfg.model.max_seq_len
            )));
        }
        Ok(n_visual)
    }

    /// Forward обучающей модели с проверкой контракта `forward_logits`.
    ///
    /// Возвращает логиты и число визуальных токенов-префикса.
    /// Один микро-батч: лосс, backward и накопление градиентов.
    ///
    /// Возвращает значение лосса микро-батча (уже с делением на `accum`).
    /// Две ветки:
    ///
    /// * **обычная** — forward логитов целиком, `loss.backward()`, накопление
    ///   (память — один граф микро-батча, perf-plan §2.1 c);
    /// * **сегментный рекомпьют** (`Recompute::{LoopOnly, EveryIteration, EveryLayer}`)
    ///   — [`SpatialIntel::forward_backward_recompute`]: forward без графа, затем
    ///   пересчёт по сегментам и суррогатный backward по лемме
    ///   `Recompute.surrogate_grad_eq`. Пик памяти определяется ОДНИМ сегментом,
    ///   а не всей глубиной модели (perf-plan §2.1 a, замер: 3547 → 899 MiB на
    ///   `research` при mb1).
    ///
    /// Масштаб: в обычной ветке деление на `accum` внутри лосса; в сегментной
    /// ветке лосс считается один раз без деления (иначе `1/accum` попало бы и в
    /// возвращаемое значение, и в градиент дважды), поэтому градиенты
    /// домножаются на `1/accum` при накоплении.
    ///
    /// В обеих ветках лосс — `CE + β · H(exit)`: в обычной это одна сумма на
    /// одном графе, в сегментной — два независимых `backward` (CE и терм),
    /// которые складываются в один [`GradientsParams`] (в 0.22 нет
    /// `retain_graph`). При `β = 0` терм не считается ни там, ни там.
    fn micro_batch_step(
        &self,
        batch: &Batch,
        n_iter: Option<usize>,
        accum: usize,
        accumulated: &mut GradientsParams,
    ) -> Result<f64> {
        let policy = self.cfg.train.recompute;
        // `β` терма `β·H(exit)`: `0`, если loop выключен или β не задан
        // (`si_core::config::LoopConfig::exit_entropy_weight`). Один и тот же
        // `f32` идёт и в модель, и в замыкание энтропии — расхождение невозможно.
        let beta = self.exit_entropy_weight();
        if self.recompute.granularity().is_none() {
            let loss = self.micro_batch_loss(batch, n_iter, accum)?;
            let value = read_scalar(loss.clone(), "loss")?;
            // Один граф — один backward: `retain_graph` в 0.22 нет.
            let grads = loss.backward();
            let model = self.model()?;
            let fresh = GradientsParams::from_grads(grads, model);
            accumulate_grads(accumulated, fresh, model, 1.0);
            return Ok(value);
        }

        // Сегментный путь: лосс-замыкание получает логиты сегмента головы.
        let visual_prefix = self.visual_prefix(batch)?;
        let (targets, loss_mask) = align_targets(
            batch.targets.clone(),
            batch.loss_mask.clone(),
            visual_prefix,
            &batch.input,
        )?;
        let model = self.model()?;
        // Голова сегмента отдаёт логиты (плотный CE) либо скрытое состояние
        // (chunked CE): второй вариант не материализует `[B·S, vocab]` даже на
        // последнем сегменте, поэтому рекомпьют и chunked CE совместимы.
        //
        // Терм `β · H(exit)` (SPEC, Loop Conditioning) идёт **вторым замыканием**:
        // `si-model` отдаёт логиты гейта `[B,S,R]` на графе, энтропию считает
        // [`exit_entropy_penalty`] здесь. При `β = 0` вызывается вариант без
        // терма — тогда в плане сегментов нет ни одного `Exit`, и градиент
        // `exit_gate` в этом шаге не считается вовсе (нулевые накладные расходы).
        #[cfg(feature = "ce_chunked")]
        let (loss, grads) = {
            let ce = |hidden: Tensor<3>, weight: Tensor<2>| {
                crate::masked_cross_entropy_chunked(
                    hidden,
                    weight,
                    targets,
                    loss_mask,
                    crate::CE_CHUNK_TOKENS,
                )
                .expect("chunked cross-entropy по проверенным формам батча")
            };
            if beta > 0.0 {
                model.forward_backward_recompute_hidden_with_exit(
                    batch.input.clone(),
                    batch.images.clone(),
                    n_iter,
                    &self.cfg.model,
                    policy,
                    ce,
                    |exit_logits| exit_entropy_penalty(exit_logits, beta),
                )
            } else {
                model.forward_backward_recompute_hidden(
                    batch.input.clone(),
                    batch.images.clone(),
                    n_iter,
                    &self.cfg.model,
                    policy,
                    ce,
                )
            }
        };
        #[cfg(not(feature = "ce_chunked"))]
        let (loss, grads) = {
            // Формы уже проверены `align_targets`; ошибка в замыкании означала бы
            // рассогласование батча с конфигурацией, то есть баг, а не данные.
            let ce = |logits: Tensor<3>| {
                masked_cross_entropy(logits, targets, loss_mask)
                    .expect("cross-entropy по проверенным формам батча")
            };
            if beta > 0.0 {
                model.forward_backward_recompute_with_exit(
                    batch.input.clone(),
                    batch.images.clone(),
                    n_iter,
                    &self.cfg.model,
                    policy,
                    ce,
                    |exit_logits| exit_entropy_penalty(exit_logits, beta),
                )
            } else {
                model.forward_backward_recompute(
                    batch.input.clone(),
                    batch.images.clone(),
                    n_iter,
                    &self.cfg.model,
                    policy,
                    ce,
                )
            }
        };
        let scale = 1.0 / accum as f32;
        accumulate_grads(accumulated, grads, model, scale);
        Ok(loss as f64 * f64::from(scale))
    }

    /// Лосс одного микро-батча (с делением на `grad_accum`).
    ///
    /// Два варианта, выбираемых фичей `ce_chunked`:
    ///
    /// * **по умолчанию** — проекция в словарь целиком (`forward_logits`) плюс
    ///   [`masked_cross_entropy`]: просто и предсказуемо, но материаллизует
    ///   `[B·S, vocab]` под автодиффом (P1 в `perf-brief` §4);
    /// * **`ce_chunked`** — [`masked_cross_entropy_chunked`] (`loss_ce`): та же
    ///   математика (`CE.chunked_ce_eq`, `CE.ce_grad`, `Recompute.surrogate_grad_eq`),
    ///   но лосс и градиенты считаются чанками по токенам, поэтому пик памяти
    ///   не зависит от `vocab`. Включается только осознанно: на коротких
    ///   последовательностях выигрыш мал, а лишний проход головы стоит времени.
    #[cfg(not(feature = "ce_chunked"))]
    fn micro_batch_loss(
        &self,
        batch: &Batch,
        n_iter: Option<usize>,
        accum: usize,
    ) -> Result<Tensor<1>> {
        // `β = 0` — exit-гейт не спрашивается у модели вовсе: ни логитов, ни
        // узлов графа под них (см. `exit_entropy_weight`).
        let beta = self.exit_entropy_weight();
        let (logits, exit_logits, visual_prefix) = self.forward_train(batch, n_iter, beta > 0.0)?;
        let (targets, loss_mask) = align_targets(
            batch.targets.clone(),
            batch.loss_mask.clone(),
            visual_prefix,
            &batch.input,
        )?;
        let ce = masked_cross_entropy(logits, targets, loss_mask)?;
        Ok(combined_loss(ce, exit_logits, beta).div_scalar(accum as f32))
    }

    /// Вариант с chunked cross-entropy (фича `ce_chunked`).
    #[cfg(feature = "ce_chunked")]
    fn micro_batch_loss(
        &self,
        batch: &Batch,
        n_iter: Option<usize>,
        accum: usize,
    ) -> Result<Tensor<1>> {
        let beta = self.exit_entropy_weight();
        let (hidden, weight, exit_logits, visual_prefix) =
            self.forward_hidden_train(batch, n_iter, beta > 0.0)?;
        let (targets, loss_mask) = align_targets(
            batch.targets.clone(),
            batch.loss_mask.clone(),
            visual_prefix,
            &batch.input,
        )?;
        let ce = crate::masked_cross_entropy_chunked(
            hidden,
            weight,
            targets,
            loss_mask,
            crate::CE_CHUNK_TOKENS,
        )?;
        Ok(combined_loss(ce, exit_logits, beta).div_scalar(accum as f32))
    }

    /// Скрытые состояния плюс матрица эмбеддинга (путь chunked-CE).
    ///
    /// `want_exit` — нужны ли логиты exit-гейта `[B,S,R]` (только при `β > 0`).
    #[cfg(feature = "ce_chunked")]
    fn forward_hidden_train(
        &self,
        batch: &Batch,
        n_iter: Option<usize>,
        want_exit: bool,
    ) -> Result<(Tensor<3>, Tensor<2>, Option<Tensor<3>>, usize)> {
        let visual_prefix = self.visual_prefix(batch)?;
        let model = self.model()?;
        let (hidden, weight, exit_logits) = model.forward_hidden_with_exit(
            batch.input.clone(),
            batch.images.clone(),
            n_iter,
            &self.cfg.model,
            want_exit,
        );
        let [_, seq, dim] = hidden.dims();
        let expected = self.cfg.train.seq_len + visual_prefix;
        if seq != expected {
            return Err(TrainError::Model(format!(
                "seq скрытых состояний {seq} != train.seq_len {} + visual {visual_prefix}",
                self.cfg.train.seq_len
            )));
        }
        if dim != self.cfg.model.d_model {
            return Err(TrainError::Model(format!(
                "d_model скрытых состояний {dim} != {}",
                self.cfg.model.d_model
            )));
        }
        let [vocab, weight_dim] = weight.dims();
        if vocab != self.cfg.model.vocab_size || weight_dim != dim {
            return Err(TrainError::Model(format!(
                "матрица эмбеддинга [{vocab}, {weight_dim}] не согласована с моделью"
            )));
        }
        Ok((hidden, weight, exit_logits, visual_prefix))
    }

    /// Логиты целиком (путь по умолчанию); при фиче `ce_chunked` не используется.
    ///
    /// `want_exit` — нужны ли логиты exit-гейта `[B,S,R]` (только при `β > 0`).
    #[cfg_attr(feature = "ce_chunked", allow(dead_code))]
    fn forward_train(
        &self,
        batch: &Batch,
        n_iter: Option<usize>,
        want_exit: bool,
    ) -> Result<(Tensor<3>, Option<Tensor<3>>, usize)> {
        let visual_prefix = self.visual_prefix(batch)?;
        let model = self.model()?;
        let (logits, exit_logits) = model.forward_logits_with_exit(
            batch.input.clone(),
            batch.images.clone(),
            n_iter,
            &self.cfg.model,
            want_exit,
        );
        let [_, seq, vocab] = logits.dims();
        let expected = self.cfg.train.seq_len + visual_prefix;
        if seq != expected {
            return Err(TrainError::Model(format!(
                "seq логитов {seq} != train.seq_len {} + visual {visual_prefix}",
                self.cfg.train.seq_len
            )));
        }
        if vocab != self.cfg.model.vocab_size {
            return Err(TrainError::Model(format!(
                "vocab логитов {vocab} != model.vocab_size {}",
                self.cfg.model.vocab_size
            )));
        }
        Ok((logits, exit_logits, visual_prefix))
    }

    /// Действующий `β` терма `β · H(exit)` (`0` — терм выключен).
    ///
    /// Источник истины — [`si_core::config::LoopConfig::exit_entropy_weight`]:
    /// `0`, если loop выключен (`rec.enabled = false`) или `β` не положителен /
    /// не конечен. Один и тот же `β` уходит и в модель (строить ли `Exit`-сегменты),
    /// и в [`exit_entropy_penalty`] — расхождение невозможно.
    fn exit_entropy_weight(&self) -> f32 {
        self.cfg.model.rec.exit_entropy_weight()
    }

    /// Сохранить чекпоинт текущего состояния (веса + полное состояние AdamW).
    ///
    /// После записи модель читается обратно из файла: это проверка, что
    /// чекпоинт действительно загружается (а не только пишется), ценой одного
    /// чтения на `ckpt_every` шагов.
    /// Сохранить чекпоинт перед аварийной остановкой (best-effort).
    ///
    /// Ошибку сохранения не пробрасываем: она не должна подменять исходную
    /// причину останова (NaN-лосс или нефинитные градиенты). Если каталог
    /// чекпоинтов не задан, просто пишем WARN.
    fn save_before_abort(&mut self, tag: &str) {
        if self.ckpt_dir.is_none() {
            warn!(
                tag,
                "чекпоинт перед остановом не сохранён: каталог не задан"
            );
            return;
        }
        match self.save_checkpoint(Some(tag)) {
            Ok(meta) => info!(tag, step = meta.step, "чекпоинт перед остановом сохранён"),
            Err(e) => warn!(tag, "не удалось сохранить чекпоинт перед остановом: {e}"),
        }
    }

    pub fn save_checkpoint(&mut self, name: Option<&str>) -> Result<CheckpointMeta> {
        let dir = self
            .ckpt_dir
            .clone()
            .ok_or_else(|| TrainError::Checkpoint("каталог чекпоинтов не задан".into()))?;
        let manager = CheckpointManager::new(dir)?;

        let lr = self.lr_at(self.step);
        let opt_state = OptimizerState::full(&self.cfg.train, self.step, lr);

        let model = self
            .model
            .take()
            .ok_or_else(|| TrainError::Model("модель изъята перед чекпоинтом".into()))?;
        let ckpt = Checkpoint {
            step: self.step,
            tokens_seen: self.tokens_seen,
            position: Some(self.position),
            model,
            optimizer: Some(&self.optimizer),
            optimizer_state: Some(opt_state),
            rng_state: self.rng_state,
            cfg_hash: self.cfg_hash.clone(),
            model_config: self.cfg.model.clone(),
        };
        let step = self.step;
        let meta = manager.save(ckpt)?;

        let load_name = name
            .map(str::to_string)
            .unwrap_or_else(|| CheckpointMeta::name_for_step(step));
        let (model, _) = manager.load(&load_name, &self.device, Some(&self.cfg_hash))?;
        self.model = Some(model);

        // Retention — строго ПОСЛЕ успешной записи нового чекпоинта и проверки,
        // что он читается: иначе каталог на мгновение остался бы без самого
        // свежего шага (а при ошибке записи — вообще без чекпоинта).
        // `ckpt_keep = None/0` выключает чистку (прежнее поведение).
        manager.prune(self.cfg.train.ckpt_keep_effective())?;
        Ok(meta)
    }

    /// Сохранить чекпоинт текущего шага и пометить его лучшим по валидации.
    ///
    /// Маркер `best.json` защищает от retention только то, что есть на диске.
    /// Если шаг кратен `ckpt_every`, его чекпоинт запишет обычный цикл (сразу
    /// после валидации), и здесь остаётся лишь маркер. Если нет — чекпоинт
    /// пишется принудительно, **но только при включённой чистке**
    /// (`ckpt_keep`): без неё ничего не удаляется, ближайший периодический
    /// чекпоинт и так цел, а лишние ~550 МБ на каждое улучшение валидации были
    /// бы чистой тратой I/O.
    fn save_best_checkpoint(&mut self, val_ppl: f64) -> Result<Option<usize>> {
        if self.ckpt_dir.is_none() {
            warn!(
                step = self.step,
                "лучший по валидации шаг не сохранён: каталог чекпоинтов не задан"
            );
            return Ok(None);
        }
        let keep = self.cfg.train.ckpt_keep_effective();
        let ckpt_every = self.cfg.train.ckpt_every;
        let periodic = ckpt_every > 0 && self.step.is_multiple_of(ckpt_every);
        let forced = !periodic && keep.is_some();
        if forced {
            self.save_checkpoint(None)?;
        }
        let dir = self
            .ckpt_dir
            .clone()
            .ok_or_else(|| TrainError::Checkpoint("каталог чекпоинтов не задан".into()))?;
        let manager = CheckpointManager::new(dir)?;
        manager.write_best(self.step, val_ppl)?;
        info!(
            step = self.step,
            val_ppl,
            forced,
            keep = ?keep,
            "лучший по валидации чекпоинт помечен: retention его не удалит"
        );
        Ok(Some(self.step))
    }

    /// Продолжить с последнего чекпоинта каталога.
    ///
    /// Проверяется `cfg_hash`: resume на другой конфигурации запрещён.
    /// Моменты AdamW восстанавливаются из `.opt.bpk` (формат v2, решение D5b):
    /// resume продолжает оптимизацию, а не перезапускает её. Состояние
    /// ключёвано по `ParamId`, а загрузка весов их сохраняет, поэтому моменты
    /// попадают на те же параметры (`TRAIN` §10.6).
    pub fn resume_from_latest(&mut self) -> Result<Option<CheckpointMeta>> {
        let dir = self
            .ckpt_dir
            .clone()
            .ok_or_else(|| TrainError::Checkpoint("каталог чекпоинтов не задан".into()))?;
        let manager = CheckpointManager::new(dir)?;
        let Some(latest) = manager.latest()? else {
            return Ok(None);
        };
        let name = CheckpointMeta::name_for_step(latest.step);
        let (model, meta) = manager.load(&name, &self.device, Some(&self.cfg_hash))?;
        // Клон дешёвый (Arc + состояния по ParamId), а `from_bytes` потребляет
        // оптимизатор — поэтому клонируем текущий и заменяем восстановленным.
        let optimizer = manager.load_optimizer(&name, self.optimizer.clone())?;

        self.model = Some(model);
        self.optimizer = optimizer;
        self.step = meta.step;
        self.tokens_seen = meta.tokens_seen;
        self.rng_state = meta.rng_state;
        // Позиция потока данных: без неё продолжение молча идёт по другим окнам.
        match meta.position {
            Some(position) => {
                self.position = position;
                info!(
                    step = meta.step,
                    epoch = position.epoch,
                    cursor = position.cursor,
                    "resume: позиция потока данных восстановлена (нужен seek у провайдера)"
                );
            }
            None => {
                self.position = BatchPosition::START;
                warn!(
                    step = meta.step,
                    "resume: в чекпоинте нет позиции потока данных (старый формат) — \
                     провайдер начнёт эпоху 0 с нулевого окна, порядок данных после \
                     рестарта НЕ совпадёт с прямым прогоном"
                );
            }
        }
        // Лучший по валидации: без этого после рестарта `best_eval_ppl` снова
        // `None`, и первый же eval объявлялся бы улучшением — retention защищал
        // бы случайный шаг, а отчёты показывали бы лучший ppl только последнего
        // сеанса.
        if let Some(best) = manager.read_best() {
            self.best_eval_ppl = Some(best.val_ppl);
            info!(
                best_step = best.step,
                best_val_ppl = best.val_ppl,
                "resume: лучший по валидации восстановлен из маркера"
            );
        }
        if meta.has_optimizer_state() {
            info!(
                step = meta.step,
                tokens_seen = meta.tokens_seen,
                optimizer_file = %meta.optimizer_file,
                "resume: веса и моменты AdamW восстановлены из чекпоинта"
            );
        } else {
            warn!(
                step = meta.step,
                tokens_seen = meta.tokens_seen,
                "resume: в чекпоинте нет состояния AdamW — моменты начинаются с нуля"
            );
        }
        Ok(Some(meta))
    }

    /// Взять веса из чекпоинта **другого** прогона (warm start).
    ///
    /// Отличие от [`Self::resume_from_latest`] принципиальное: продолжение
    /// требует совпадения `cfg_hash`, то есть тех же шагов, расписания и
    /// бюджета. Warm start нужен как раз тогда, когда прогон меняется — другой
    /// корпус, другое число шагов, другая фаза (например, переход от текста к
    /// визуальному выравниванию). Поэтому `cfg_hash` здесь **не** сверяется.
    ///
    /// Переносится только модель. Моменты AdamW, `step`, `tokens_seen` и
    /// `rng_state` начинаются заново: моменты относятся к прежней траектории
    /// оптимизации, и продолжать ими новый ряд — значит смешивать две разные
    /// задачи. Архитектура при этом обязана совпадать: `model_config` из меты
    /// сравнивается с конфигурацией тренера, иначе веса просто не встанут.
    pub fn warm_start_from(&mut self, dir: impl Into<PathBuf>) -> Result<CheckpointMeta> {
        let manager = CheckpointManager::new(dir)?;
        let latest = manager.latest()?.ok_or_else(|| {
            TrainError::Checkpoint("warm start: в каталоге нет чекпоинтов".into())
        })?;
        let name = CheckpointMeta::name_for_step(latest.step);
        let (model, meta) = manager.load(&name, &self.device, None)?;
        let ckpt_model = meta.model_config()?;
        if ckpt_model != self.cfg.model {
            return Err(TrainError::Checkpoint(format!(
                "warm start: архитектура чекпоинта не совпадает с конфигурацией \
                 (d_model={} слоёв={} против d_model={} слоёв={})",
                ckpt_model.d_model,
                ckpt_model.n_layers,
                self.cfg.model.d_model,
                self.cfg.model.n_layers
            )));
        }
        self.model = Some(model);
        // Warm start — новый прогон: поток данных тоже начинается с начала,
        // иначе первый же чекпоинт унаследует чужую позицию.
        self.position = BatchPosition::START;
        info!(
            from_step = meta.step,
            "warm start: веса перенесены, оптимизатор и счётчики начинаются заново"
        );
        Ok(meta)
    }
}

/// Маскированный cross-entropy по предсказываемым позициям.
///
/// Эквивалент `burn::tensor::loss::cross_entropy` (log-softmax + выбор цели),
/// но с маской: паддинг и нецелевые позиции вклада в лосс не дают. Реализован
/// здесь, а не взят из лосс-модуля, потому что маска применяется до
/// нормировки — иначе дешёвые паддинг-позиции занижали бы лосс.
///
/// `logits: [batch, seq, vocab]`, `targets: [batch, seq]`, `loss_mask: [batch, seq]`.
/// Возвращает средний лосс по позициям с `mask > 0`.
pub fn masked_cross_entropy(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
) -> Result<Tensor<1>> {
    let [batch, seq, vocab] = logits.dims();
    let [target_batch, target_seq] = targets.dims();
    let [mask_batch, mask_seq] = loss_mask.dims();
    if (target_batch, target_seq) != (batch, seq) {
        return Err(TrainError::Model(format!(
            "targets [{target_batch}, {target_seq}] не совпадают с логитами [{batch}, {seq}]"
        )));
    }
    if (mask_batch, mask_seq) != (batch, seq) {
        return Err(TrainError::Model(format!(
            "loss_mask [{mask_batch}, {mask_seq}] не совпадает с логитами [{batch}, {seq}]"
        )));
    }
    if vocab == 0 {
        return Err(TrainError::Model("vocab_size = 0".into()));
    }
    let flat = batch.saturating_mul(seq);
    if flat == 0 {
        return Err(TrainError::Model("пустой батч в лоссе".into()));
    }

    let logits = logits.reshape([flat, vocab]);
    // В 0.22 активации — функции в `burn::tensor::activation`, методов больше нет.
    let log_probs = log_softmax(logits, 1);
    // Защита от выхода за словарь: паддинг-индекс может быть больше vocab-1 при
    // рассинхронизации конфигурации — тогда позиция всё равно обнулена маской.
    // `gather` требует индекс той же формы, что и результат: `[flat, 1]`,
    // а не `[1, flat]` (unsqueeze добавляет ось в начало).
    let safe_targets = targets.reshape([flat, 1]).clamp(0, vocab as i32 - 1);
    let picked = log_probs.gather(1, safe_targets).squeeze::<1>();
    let mask = loss_mask.reshape([flat]);
    // Замаскированные позиции **обнуляются до умножения** (`mask_fill`), а не
    // гасятся умножением на ноль после.
    //
    // Почему это не косметика: `log_softmax` на позиции с `-inf` (или с мусорным
    // логитом, ушедшим в `-inf` после subtractions) даёт `-inf`; при `mask = 0`
    // наивное `picked * mask` считало бы `0 · (-inf) = NaN`, и один мусорный
    // логит в ЗАМАСКИРОВАННОЙ позиции обнулял бы весь шаг (NaN распространяется
    // по сумме на все позиции батча, лосс становится NaN, шаг пропускается).
    // `mask_fill` заменяет значение на тождественный ноль, поэтому `0 · 0 = 0`.
    //
    // Нормировка (`denominator`) по-прежнему считается по самой маске: веса
    // позиций могут быть дробными, и `picked · mask` остаётся нужен — но уже
    // после обнуления замаскированных позиций.
    let zero_mask = mask.clone().equal_elem(0.0);
    let picked = picked.mask_fill(zero_mask, 0.0f32);
    let nll = picked.mul(mask.clone()).sum().mul_scalar(-1.0);
    let denominator = mask.sum().clamp_min(1.0);
    Ok(nll / denominator)
}

// ===========================================================================
// Терм `β · H(exit)` — Loop Conditioning (SPEC, THEORY §2)
// ===========================================================================
//
// Лосс шага: `L = CE + β · H(exit)`.
//
// `exit_logits[b, s, r]` — логит «выйти после итерации `r`»; распределение выхода
// строится `softmax`-ом **по оси итераций** (`r`), энтропия — по нему же:
//
// ```text
// p_{b,s,r} = softmax_r(exit_logits)[b,s,r]        (Σ_r p = 1)
// H_{b,s}   = −Σ_r p_{b,s,r} · ln p_{b,s,r}        ∈ [0, ln R]
// H(exit)   = mean_{b,s} H_{b,s}
// ```
//
// ## Почему `0 · ln 0` здесь — не мелочь
//
// Поляризованный гейт (`p = 1` на одной итерации, `p = 0` на остальных) — это не
// вырожденный случай, а **цель** регуляризации: `β · H` должна как раз позволить
// гейту дойти до почти детерминированного выбора. Если считать наивно,
// `p · ln p` при `p = 0` даёт `0 · (−inf) = NaN`, и первый же удачный шаг гейта
// обнуляет весь прогон. Отсюда два уровня защиты:
//
// 1. `log_softmax` вместо `ln(softmax)` — стабильно по построению (вычитается
//    максимум), `p = exp(log p)` не переполняется;
// 2. позиции с `p = 0` (там `log p = −inf`) **маскируются нулём** перед
//    умножением: `xlogx(p) = p · ln(p)` при `p > 0`, `0` при `p = 0`. Это
//    `xlogx`-эквивалент предела `lim_{p→0+} p ln p = 0`, а не `p·ln(p+eps)`:
//    вариант с `eps` даёт ненулевой сдвиг и «грязный» градиент на тех самых
//    позициях, где гейт честно выбрал другую итерацию.
//
// Градиент при этом остаётся точным: `∂H/∂z_j = p_j · (ln p_j + H)`, в пределе
// `p_j → 0` он равен нулю, то есть маскирование совпадает с пределом, а не
// подменяет его.

/// `xlogx(p) = p · ln p` с пределом `p = 0 ⇒ 0` (защита от `0 · (−inf) = NaN`).
///
/// Вход — **логарифмы** вероятностей (`[.., R]`, обычно из `log_softmax`) и сами
/// вероятности того же вида. Позиции с `p = 0` (в том числе `p = −0` и
/// денормали) заменяются нулём: `−inf · 0` не вычисляется вовсе.
pub fn xlogx(log_p: Tensor<3>, p: Tensor<3>) -> Tensor<3> {
    // `p > 0` — точное условие «вклад ненулевой»: при `p = 0` предел равен нулю,
    // при `p = 1` — тоже нулю (ln 1 = 0), и это остаётся точным.
    let dead = p.clone().greater_elem(0.0).bool_not();
    // `mask_fill` вместо `mask_where(0)`: заменяем именно `−inf` (и `NaN`, если
    // он пришёл извне испорченного логита) на `0`, поэтому умножение ниже —
    // `0 · 0`, а не `0 · (−inf)`.
    let log_p_safe = log_p.mask_fill(dead, 0.0f32);
    p.mul(log_p_safe)
}

/// Энтропия распределения выхода `H(exit)` — среднее по `[B, S]`.
///
/// * `exit_logits : [B, S, R]` — логиты гейта по итерациям (ось `2`);
/// * возвращает скаляр в `[0, ln R]`; `R = 1` даёт ровно `0` (распределение
///   вырождено, энтропии нет).
///
/// Всё считается в `f32` (так же, как остальной лосс), `0 · ln 0` защищён
/// [`xlogx`]. Пустой батч (`B·S = 0`) даёт `0`, а не `NaN` от деления на ноль.
pub fn exit_entropy(exit_logits: Tensor<3>) -> Tensor<1> {
    let [batch, seq, iters] = exit_logits.dims();
    let positions = batch.saturating_mul(seq);
    if positions == 0 || iters == 0 {
        return Tensor::zeros([1], &exit_logits.device());
    }
    // `log_softmax` стабилен: максимум вычитается внутри, `−inf` возможен только
    // при `−inf` во входе — и тогда `p = 0`, что и обрабатывает `xlogx`.
    let log_p = log_softmax(exit_logits, 2);
    let p = log_p.clone().exp();
    // `−Σ_r p ln p`, затем среднее по позициям: `[B,S,1] → [1]`.
    xlogx(log_p, p).sum_dim(2).mul_scalar(-1.0).mean()
}

/// Терм `β · H(exit)` — ровно то, что прибавляется к CE.
///
/// `β = 0` возвращает ноль **без графа** (константа): вызывающему не нужен
/// лишний узел, а `backward` по константе не даёт ни одного градиента.
/// Нефинитный/отрицательный `β` трактуется как «терм выключен»
/// (`si_core::config::LoopConfig::exit_entropy_weight` уже сводит это к нулю,
/// здесь — второй рубеж: `NaN · H` не должен попасть в лосс).
pub fn exit_entropy_penalty(exit_logits: Tensor<3>, beta: f32) -> Tensor<1> {
    if !(beta.is_finite() && beta > 0.0) {
        return Tensor::zeros([1], &exit_logits.device());
    }
    exit_entropy(exit_logits).mul_scalar(beta)
}

/// Полный лосс микро-батча: `CE + β · H(exit)` (SPEC, Loop Conditioning).
///
/// `exit_logits = None` (или `β = 0`) возвращает ровно `ce` — это и есть
/// регрессия «при `β = 0` лосс совпадает с прежним CE»: ни одного узла графа,
/// бит в бит то же значение.
pub fn combined_loss(ce: Tensor<1>, exit_logits: Option<Tensor<3>>, beta: f32) -> Tensor<1> {
    match exit_logits {
        Some(exit_logits) if beta > 0.0 => ce + exit_entropy_penalty(exit_logits, beta),
        _ => ce,
    }
}

/// Дополнить цели и маску нулями на `prefix` визуальных позиций.
///
/// Позиции визуальных токенов в логитах не предсказывают текст: их цели
/// не определены, а маска обязана быть нулевой. Без этого выравнивания лосс
/// сдвинулся бы на `n_visual` позиций и обучал бы модель предсказывать
/// визуальный токен по предыдущему визуальному — классический тихий баг
/// мультимодального SFT.
pub fn align_targets(
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
    prefix: usize,
    like: &Tensor<2, Int>,
) -> Result<(Tensor<2, Int>, Tensor<2>)> {
    if prefix == 0 {
        return Ok((targets, loss_mask));
    }
    let [batch, _] = targets.dims();
    let device = like.device();
    let pad_targets = Tensor::<2, Int>::zeros([batch, prefix], &device);
    let pad_mask = Tensor::<2>::zeros([batch, prefix], &device);
    Ok((
        Tensor::cat(vec![pad_targets, targets], 1),
        Tensor::cat(vec![pad_mask, loss_mask], 1),
    ))
}

/// Длительность в миллисекундах, насыщающая `u64` (для `StepStats`).
fn elapsed_ms(started: Instant) -> u64 {
    started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64
}

/// Прибавить градиенты одного микро-батча к накопителю шага (perf-plan §2.1 c).
///
/// `GradientsParams::register` в burn 0.22 **заменяет** тензор по `ParamId`, а не
/// складывает (документация метода это и говорит: «If a tensor is already
/// registered [...] it will be replaced»), поэтому сложение делается здесь явно:
/// `acc[id] = acc[id] + fresh[id]`. Порядок сложения — порядок обхода параметров
/// модели, один и тот же на каждом шаге (детерминизм fp32).
///
/// Обходятся параметры **модели**, а не `fresh`: градиент, для которого в модели
/// нет параметра, смысла не имеет (такого не бывает, но порядок обхода тогда
/// тоже был бы неопределён).
pub(crate) fn accumulate_grads(
    acc: &mut GradientsParams,
    mut fresh: GradientsParams,
    model: &SpatialIntel,
    scale: f32,
) {
    /// Сложение двух наборов градиентов по одному параметру.
    struct Adder<'a> {
        fresh: &'a mut GradientsParams,
        acc: &'a mut GradientsParams,
        scale: f32,
    }

    impl ModuleVisitor for Adder<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let Some(new) = self.fresh.remove::<D>(param.id) else {
                return;
            };
            let new = if (self.scale - 1.0).abs() < f32::EPSILON {
                new
            } else {
                new.mul_scalar(self.scale)
            };
            let sum = match self.acc.remove::<D>(param.id) {
                Some(prev) => prev + new,
                None => new,
            };
            self.acc.register(param.id, sum);
        }
    }

    let mut adder = Adder {
        fresh: &mut fresh,
        acc,
        scale,
    };
    model.visit(&mut adder);
}

/// Сумма квадратов норм всех градиентов модуля — как `Tensor<1>`.
///
/// Обход идёт по `ParamId` модели: `GradientsParams` в 0.22 не даёт итератора
/// (только `get/remove/register` по id, `TRAIN` §3.7), поэтому список
/// параметров берётся у модуля через [`ModuleVisitor`]. Сумма накапливается
/// **тензором**, без синхронизации с хостом на каждый тензор.
struct GradSqSum<'a> {
    grads: &'a GradientsParams,
    total: Option<Tensor<1>>,
}

impl ModuleVisitor for GradSqSum<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(grad) = self.grads.get::<D>(param.id) else {
            return;
        };
        let sq = grad.clone().mul(grad).sum();
        self.total = Some(match self.total.take() {
            Some(acc) => acc + sq,
            None => sq,
        });
    }
}

/// Умножить все градиенты модуля на общий коэффициент `scale`.
struct GradScaler<'a> {
    grads: &'a mut GradientsParams,
    scale: f32,
}

impl ModuleVisitor for GradScaler<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(grad) = self.grads.remove::<D>(param.id) {
            self.grads.register(param.id, grad.mul_scalar(self.scale));
        }
    }
}

/// Clip градиентов по **общей** L2-норме всех параметров шага.
///
/// В Burn 0.22 у `GradientsParams` нет `clip_by_norm`, а встроенный
/// `GradientClipping::Norm` оптимизатора режет каждый тензор отдельно — это
/// другая математика, поэтому клип считается здесь: глобальная норма, как
/// требует SPEC §13.1 (`grad_clip` — один порог на шаг, а не на параметр).
///
/// Нефинитный или неположительный порог трактуется как «клип выключен»: это
/// значение приходит из конфигурации и уже проверено
/// [`si_core::config::TrainConfig::validate`].
pub(crate) fn clip_gradients(
    model: &SpatialIntel,
    mut grads: GradientsParams,
    max_norm: f32,
) -> (GradientsParams, bool) {
    if !(max_norm.is_finite() && max_norm > 0.0) {
        return (grads, true);
    }
    let mut collector = GradSqSum {
        grads: &grads,
        total: None,
    };
    model.visit(&mut collector);
    let Some(total_sq) = collector.total else {
        // Градиентов нет вовсе (все параметры заморожены) — клип нечего делать.
        return (grads, true);
    };
    let norm: f32 = total_sq.sqrt().into_scalar::<f32>();
    // Нефинитная норма означает NaN/Inf в самих градиентах: клип её не «исправит»
    // (NaN не сравнивается), а `optimizer.step` записал бы NaN в веса — тихая
    // порча, которая на 8.5 ч ночного прогона дороже пропущенного шага.
    if !norm.is_finite() {
        return (grads, false);
    }
    if norm <= max_norm {
        return (grads, true);
    }
    let scale = max_norm / norm;
    let mut scaler = GradScaler {
        grads: &mut grads,
        scale,
    };
    model.visit(&mut scaler);
    (grads, true)
}

/// Прочитать скаляр `[1]` тензора на хост (f64).
///
/// ## Почему `Result`, а не `NaN`
///
/// Раньше здесь возвращался `f64::NAN` при ошибке `try_into_scalar`, и это было
/// **неотличимо** от математического `inf`/`NaN` в лоссе: шаг пропускался с
/// `WARN «нефинитный loss»`, а настоящая причина (не собрался JIT-кернел, OOM при
/// чтении буфера, потеря контекста устройства) не попадала ни в лог, ни в
/// `TrainError`. То есть отказ железа выглядел как «нестабильная математика» и
/// лечился бы не тем. Теперь ошибка исполнения — [`TrainError::Kernel`] с полем
/// `what` (`loss`, `val_loss`, `exit_entropy`), и она **пробрасывается**, а не
/// подменяется на NaN-лосс.
///
/// `NaN`/`inf` **в значении** остаётся делом вызывающего: он обязан проверить
/// `is_finite()` и решить (пропуск шага или [`TrainError::NonFinite`]).
fn read_scalar(tensor: Tensor<1>, what: &'static str) -> Result<f64> {
    // `try_into_scalar` вместо `into_scalar`: при ошибке исполнения паника Burn
    // прячет исходную причину, а нам нужен текст ошибки устройства.
    match tensor.try_into_scalar::<f32>() {
        Ok(value) => Ok(f64::from(value)),
        Err(err) => {
            tracing::error!(error = %err, what, "чтение скаляра не удалось");
            Err(TrainError::Kernel {
                what,
                details: err.to_string(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use si_core::config::{LrSchedule, TrainConfig};

    /// Конфигурация с бюджетом ровно на 10 шагов.
    ///
    /// `Prototype`-модель имеет `max_seq_len = 1024`, а `TrainConfig::default()`
    /// просит `seq_len = 2048`: такая пара не проходит `RunConfig::validate`
    /// (это не связано с Burn — фикстура была несогласованной). Поэтому
    /// `seq_len` приводится к контексту модели.
    fn run_cfg(rec: bool, warmup: usize) -> RunConfig {
        let mut model = ModelConfig::prototype();
        model.rec.enabled = rec;
        let mut train = TrainConfig::default();
        train.seq_len = model.max_seq_len;
        train.warmup_steps = warmup;
        train.grad_accum = 2;
        train.recompute = if rec {
            Recompute::LoopOnly
        } else {
            Recompute::None
        };
        train.schedule = LrSchedule::Cosine;
        // 10 шагов × (seq_len × micro_batch × grad_accum) токенов.
        train.tokens_budget = train.tokens_per_step() * 10;
        RunConfig {
            name: "t".into(),
            model,
            train,
            rl: None,
            out_dir: "/tmp/si-train-test".into(),
        }
    }

    #[test]
    fn loop_without_warmup_is_rejected() {
        let cfg = run_cfg(true, 999);
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err, Some("loop_warmup"));
    }

    #[test]
    fn loop_with_required_warmup_passes() {
        let cfg = run_cfg(true, MIN_LOOP_WARMUP);
        assert!(validate_run(&cfg).is_ok());
    }

    #[test]
    fn text_only_model_has_no_warmup_requirement() {
        let cfg = run_cfg(false, 10);
        assert!(validate_run(&cfg).is_ok());
    }

    #[test]
    fn loop_only_recompute_without_loop_is_rejected() {
        let mut cfg = run_cfg(false, 0);
        cfg.train.recompute = Recompute::LoopOnly;
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err, Some("config"));
    }

    #[test]
    fn bf16_requires_f32_state() {
        let mut cfg = run_cfg(false, 0);
        cfg.model.gdn.state_f32 = false;
        cfg.train.bf16 = true;
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err, Some("config"));
    }

    #[test]
    fn budget_defines_step_count() {
        let cfg = run_cfg(false, 0);
        assert_eq!(cfg.train.steps_from_budget(), 10);
        assert_eq!(
            cfg.train.tokens_per_step(),
            (cfg.train.seq_len * cfg.train.micro_batch * cfg.train.grad_accum) as u64
        );
    }

    /// Минимальная модель для сквозного теста шага: 4 токена контекста,
    /// словарь 64 — считается на CPU за миллисекунды.
    fn tiny_model() -> ModelConfig {
        let mut model = ModelConfig::prototype();
        model.vocab_size = 64;
        model.d_model = 32;
        model.max_seq_len = 64;
        model.n_layers = 2;
        model.full_attention_interval = 2;
        model.n_heads = 2;
        model.n_kv_heads = 1;
        model.head_dim = 16;
        model.mlp.hidden = 64;
        model.dca.enabled = false;
        model.dca.k_first = 0;
        model.dca.k_last = 0;
        model.rec.enabled = false;
        model.rec.core_start = 1;
        model.rec.core_end = 2;
        model.vision = None;
        model.gdn.n_heads = 2;
        model.gdn.head_k_dim = 16;
        model.gdn.head_v_dim = 16;
        model
    }

    /// Фикстура сквозных тестов шага: конфигурация, устройство и батчер.
    ///
    /// `seq_len = 4`, `micro_batch = 1`, `grad_accum = 2` — два микро-батча на
    /// шаг ловят правило «один backward на микро-батч, один `optimizer.step` на
    /// шаг». Бюджет — 2 шага. Шаг 0 при `warmup = 1000` имеет lr ≈ 0: веса
    /// законно не меняются, и тест становится плавающим, поэтому `warmup = 1`
    /// и `lr = 1e-2`.
    fn step_fixture() -> (RunConfig, Device, crate::data_loader::Batcher) {
        use crate::data_loader::{BatchSpec, Batcher, Document, PackingMode};

        let mut model = tiny_model();
        model.max_seq_len = 64;
        let train = TrainConfig {
            seq_len: 4,
            micro_batch: 1,
            grad_accum: 2,
            ckpt_every: 0,
            eval_every: 0,
            log_every: 0,
            recompute: Recompute::None,
            warmup_steps: 1,
            lr: 1e-2,
            ..TrainConfig::default()
        };
        let mut cfg = RunConfig {
            name: "tiny".into(),
            model,
            train,
            rl: None,
            out_dir: "/tmp/si-train-test-step".into(),
        };
        cfg.train.tokens_budget = cfg.train.tokens_per_step() * 2;

        let device = Device::flex().autodiff();
        let spec = BatchSpec {
            seq_len: cfg.train.seq_len,
            batch: cfg.train.micro_batch,
            pad_token: Some(0),
            eos_token: 1,
            drop_last: false,
            mode: PackingMode::DocumentAligned,
        };
        let docs: Vec<Document> = (0..8)
            .map(|i| Document::text(vec![i as u32 + 2, i as u32 + 3, i as u32 + 4]))
            .collect();
        let batcher = Batcher::new(spec, docs, 7, device.clone()).unwrap_or_else(|e| panic!("{e}"));
        (cfg, device, batcher)
    }

    /// Сквозной шаг на реальных тензорах: forward → masked CE → backward →
    /// глобальный clip → `ModuleOptimizer::step`. Проверяет, что клип по общей
    /// норме (`clip_gradients`) и шаг оптимизатора работают на живом графе.
    /// Критерий приёмки R-T3 (интеграция в тренер): шаг по сегментному
    /// рекомпьюту исполняется, даёт финитный лосс и обновляет веса.
    ///
    /// Сравнить два независимых тренера с `None` и `EveryIteration` нельзя:
    /// инициализация модели в burn 0.22 берёт рандом из устройства, а
    /// `Device::seed` на `flex` его не фиксирует (проверено: два прогона одной
    /// и той же конфигурации дают разные стартовые лоссы). Эквивалентность
    /// математики проверяется там, где она достижима на ОДНОЙ модели:
    /// `recompute::tests::every_iteration_matches_none_on_real_loss`
    /// (`compare_gradients` на общих весах) и лемма
    /// `Recompute.surrogate_grad_eq`.
    #[test]
    fn trainer_recompute_step_is_finite_and_updates_weights() {
        let (mut cfg, device, mut batcher) = step_fixture();
        cfg.model.rec.enabled = true;
        cfg.model.rec.n_iter_train = 2;
        cfg.model.rec.n_iter_eval = 2;
        cfg.model.rec.randomize_iterations = false;
        cfg.train.recompute = Recompute::EveryIteration;
        cfg.train.warmup_steps = MIN_LOOP_WARMUP;
        cfg.train.grad_accum = 2;
        cfg.train.tokens_budget = cfg.train.tokens_per_step() * 2;

        let mut trainer = Trainer::new(cfg, device).unwrap_or_else(|e| panic!("{e}"));
        let before = collect_scalar_fingerprint(&trainer);
        let stats = trainer
            .train_step(&mut batcher)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(stats.loss.is_finite(), "лосс нефинитен: {}", stats.loss);
        assert!(!stats.skipped, "шаг пропущен предохранителем");
        assert_eq!(trainer.optimizer_steps(), 1);
        let after = collect_scalar_fingerprint(&trainer);
        assert_ne!(before, after, "шаг по рекомпьюту не изменил веса");
    }

    /// Деление градиентов на `grad_accum` в сегментной ветке.
    ///
    /// В обычной ветке `1/accum` входит в лосс (градиент масштабируется сам);
    /// в сегментной лосс считается один раз без деления, поэтому масштаб
    /// накладывается на градиенты при накоплении. Проверяем ровно это: сумма
    /// модулей градиентов при `accum = 2` вдвое меньше, чем при `accum = 1`.
    #[test]
    fn recompute_scales_gradients_by_accum() {
        let (mut cfg, device, mut batcher) = step_fixture();
        cfg.model.rec.enabled = true;
        cfg.model.rec.n_iter_train = 2;
        cfg.model.rec.n_iter_eval = 2;
        cfg.model.rec.randomize_iterations = false;
        cfg.train.recompute = Recompute::EveryIteration;
        cfg.train.warmup_steps = MIN_LOOP_WARMUP;
        cfg.train.grad_accum = 1;
        cfg.train.tokens_budget = cfg.train.tokens_per_step();

        let trainer = Trainer::new(cfg, device).unwrap_or_else(|e| panic!("{e}"));
        let batch = batcher
            .next_batch()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("провайдер не выдал батч"));

        let mut acc1 = GradientsParams::new();
        let loss1 = trainer
            .micro_batch_step(&batch, Some(2), 1, &mut acc1)
            .unwrap_or_else(|e| panic!("{e}"));
        let mut acc2 = GradientsParams::new();
        let loss2 = trainer
            .micro_batch_step(&batch, Some(2), 2, &mut acc2)
            .unwrap_or_else(|e| panic!("{e}"));

        assert!(loss1.is_finite() && loss2.is_finite());
        let expected = loss1 / 2.0;
        assert!(
            (loss2 - expected).abs() <= 1e-4 * loss1.abs().max(1.0),
            "лосс не поделён на accum: {loss2} против {expected}"
        );

        let model = trainer.model().unwrap_or_else(|e| panic!("{e}"));
        let sum1 = grad_abs_sum(&mut acc1, model);
        let sum2 = grad_abs_sum(&mut acc2, model);
        assert!(sum1 > 0.0, "градиенты нулевые — проверка бессмысленна");
        let expected = sum1 / 2.0;
        assert!(
            (sum2 - expected).abs() <= 1e-4 * sum1,
            "градиенты не поделены на accum: |g| = {sum2}, ожидалось {expected}"
        );
    }

    /// Провайдер-обёртка: запоминает выданные батчи, чтобы сравнивать их
    /// побитово между прогонами (прямым и после рестарта).
    struct Recording {
        inner: crate::data_loader::Batcher,
        seen: Vec<(Vec<i32>, Vec<i32>, Vec<f32>)>,
    }

    impl Recording {
        fn new(inner: crate::data_loader::Batcher) -> Self {
            Self {
                inner,
                seen: Vec::new(),
            }
        }

        /// Значения `[batch, seq]` целочисленного тензора на хосте.
        fn ints(t: Tensor<2, Int>) -> Vec<i32> {
            t.into_data()
                .try_to_vec_as::<i32>()
                .unwrap_or_else(|e| panic!("чтение целочисленного тензора: {e}"))
        }

        /// Значения `[batch, seq]` float-тензора на хосте.
        fn floats(t: Tensor<2>) -> Vec<f32> {
            t.into_data()
                .try_to_vec_as::<f32>()
                .unwrap_or_else(|e| panic!("чтение float-тензора: {e}"))
        }
    }

    impl BatchProvider for Recording {
        fn next_batch(&mut self) -> Result<Option<Batch>> {
            let Some(batch) = self.inner.next_batch()? else {
                return Ok(None);
            };
            let input = Self::ints(batch.input.clone());
            let targets = Self::ints(batch.targets.clone());
            let mask = Self::floats(batch.loss_mask.clone());
            self.seen.push((input, targets, mask));
            Ok(Some(batch))
        }

        fn epoch(&self) -> u64 {
            self.inner.epoch()
        }

        fn cursor(&self) -> usize {
            self.inner.cursor()
        }

        fn seek(&mut self, epoch: u64, cursor: usize) -> Result<()> {
            self.seen.clear();
            self.inner.seek(epoch, cursor)
        }

        fn tokens_emitted(&self) -> u64 {
            self.inner.tokens_emitted()
        }
    }

    /// Фикстура resume-теста: шесть шагов вместо двух.
    fn resume_fixture() -> (RunConfig, Device, crate::data_loader::Batcher) {
        let (mut cfg, device, batcher) = step_fixture();
        cfg.train.tokens_budget = cfg.train.tokens_per_step() * 6;
        // Свой каталог чекпоинтов на процесс: тесты идут параллельно.
        cfg.out_dir = format!("/tmp/si-train-test-resume-{}", std::process::id());
        (cfg, device, batcher)
    }

    /// Фикстура истории: десять шагов, чекпоинт каждые пять шагов, без eval/логов.
    fn history_fixture() -> (RunConfig, Device, crate::data_loader::Batcher) {
        let (mut cfg, device, batcher) = step_fixture();
        cfg.train.tokens_budget = cfg.train.tokens_per_step() * 10;
        cfg.train.ckpt_every = 5;
        cfg.train.eval_every = 0;
        cfg.train.log_every = 0;
        // Свой каталог на процесс: тесты идут параллельно.
        cfg.out_dir = format!("/tmp/si-train-test-history-{}", std::process::id());
        (cfg, device, batcher)
    }

    /// Шаги записей журнала истории (по порядку строк в файле).
    fn history_steps(path: &std::path::Path) -> Vec<usize> {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{e}"));
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                serde_json::from_str::<StepStats>(l)
                    .unwrap_or_else(|e| panic!("строка истории не читается: {e}: {l}"))
                    .step
            })
            .collect()
    }

    /// Два сеанса по пять шагов (resume) → в `history.json` десять записей по
    /// порядку и без дублей.
    ///
    /// Ровно этот сценарий и был дефектом: прежний `write_json(history(), ...)`
    /// в конце прогона перезаписывал файл записями нового сеанса, и шаги 0–4
    /// исчезали (в `runs/review-resume` остались шаги 60–90 вместо 0–90).
    #[test]
    fn history_file_continues_across_resume_without_duplicates() {
        let (cfg, device, mut batcher) = history_fixture();
        let out_dir = PathBuf::from(&cfg.out_dir);
        let _ = std::fs::remove_dir_all(&out_dir);
        let history = out_dir.join(crate::history::HISTORY_FILE_NAME);

        // Сеанс 1: пять шагов и чекпоинт — «обрыв» ночного прогона.
        let mut first = Trainer::new(cfg.clone(), device.clone()).unwrap_or_else(|e| panic!("{e}"));
        for _ in 0..5 {
            let stats = first
                .train_step(&mut batcher)
                .unwrap_or_else(|e| panic!("{e}"));
            // Тот же путь записи, что и в `Trainer::run`.
            first.note_stats(stats);
        }
        first
            .save_checkpoint(None)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(history_steps(&history), (0..5).collect::<Vec<_>>());
        drop(first);

        // Сеанс 2: resume и остальные пять шагов (`run`, как в CLI).
        let mut second =
            Trainer::new(cfg.clone(), device.clone()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            second.history_last_step(),
            Some(4),
            "тренер не увидел прежнюю историю"
        );
        let meta = second
            .resume_from_latest()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("чекпоинт первого сеанса не найден"));
        assert_eq!(meta.step, 5);

        let position = second.data_position();
        let mut rest_batcher = history_fixture().2;
        rest_batcher
            .seek(position.epoch, position.cursor)
            .unwrap_or_else(|e| panic!("{e}"));
        second
            .run(&mut rest_batcher, None)
            .unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(
            history_steps(&history),
            (0..10).collect::<Vec<_>>(),
            "история после resume потеряла прежние шаги или задвоила их"
        );
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    /// Недописанный хвост `history.json` не мешает старту тренера.
    #[test]
    fn broken_history_tail_does_not_block_trainer_startup() {
        use crate::history::{AppendOutcome, HistoryLog};

        let (cfg, device, _batcher) = history_fixture();
        let out_dir = PathBuf::from(&cfg.out_dir);
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| panic!("{e}"));
        let history = out_dir.join(crate::history::HISTORY_FILE_NAME);

        // Три целые записи и оборванная четвёртая (процесс убили посреди записи).
        {
            let mut log = HistoryLog::open(&history).unwrap_or_else(|e| panic!("{e}"));
            for step in 0..3 {
                let stats = StepStats {
                    step,
                    loss: 1.0,
                    perplexity: 1.0f64.exp(),
                    lr: 1e-3,
                    tokens: 8,
                    epoch: 0,
                    n_iter: None,
                    elapsed_ms: 1,
                    tokens_per_sec: 1.0,
                    memory: None,
                    skipped: false,
                };
                assert_eq!(
                    log.append(&stats).unwrap_or_else(|e| panic!("{e}")),
                    AppendOutcome::Appended
                );
            }
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(&history)
                .unwrap_or_else(|e| panic!("{e}"));
            use std::io::Write as _;
            file.write_all(b"{\"step\": 3, \"loss\": 2.")
                .unwrap_or_else(|e| panic!("{e}"));
        }

        // Старт тренера обязан пройти: битая последняя строка — WARN, а не отказ.
        let trainer = Trainer::new(cfg, device)
            .unwrap_or_else(|e| panic!("битый хвост истории сломал старт: {e}"));
        assert_eq!(trainer.history_last_step(), Some(2));
        assert_eq!(history_steps(&history), vec![0, 1, 2]);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    /// B2: resume обязан продолжить **тот же** поток окон.
    ///
    /// Сценарий: шесть шагов прямым прогоном → отдельный прогон из трёх шагов с
    /// сохранением чекпоинта → «рестарт»: свежий тренер (resume) и **свежий**
    /// батчер, позиционированный через `seek` из меты. Окна шагов 4..6 обязаны
    /// побитово совпасть с прямым прогоном. Без `seek` свежий батчер начал бы с
    /// нулевого окна и подал бы другие данные — именно этот дефект и проверяется.
    #[test]
    fn resume_replays_the_same_data_windows() {
        let steps = 6usize;
        let stop_at = 3usize;

        // 1. Прямой прогон: запоминаем все окна шести шагов.
        let (cfg, device, batcher) = resume_fixture();
        let ckpt_dir = PathBuf::from(&cfg.out_dir).join("ckpt");
        let _ = std::fs::remove_dir_all(&cfg.out_dir);
        let mut direct = Recording::new(batcher);
        let mut trainer =
            Trainer::new(cfg.clone(), device.clone()).unwrap_or_else(|e| panic!("{e}"));
        for _ in 0..steps {
            trainer
                .train_step(&mut direct)
                .unwrap_or_else(|e| panic!("{e}"));
        }
        let batches_per_step = direct.seen.len() / steps;
        assert_eq!(
            direct.seen.len(),
            steps * batches_per_step,
            "провайдер выдал неожиданное число батчей"
        );
        assert!(
            batches_per_step >= 2,
            "нужно хотя бы два микро-батча на шаг, иначе позиция курсора не проверяется"
        );
        let reference = direct.seen.clone();
        assert_ne!(
            reference[0],
            reference[batches_per_step * stop_at],
            "окна разных шагов совпали — тест ничего не проверяет"
        );

        // 2. Прогон с остановкой на шаге 3 и сохранением чекпоинта.
        let (cfg, device, batcher) = resume_fixture();
        let mut interrupted = Recording::new(batcher);
        let mut trainer =
            Trainer::new(cfg.clone(), device.clone()).unwrap_or_else(|e| panic!("{e}"));
        for _ in 0..stop_at {
            trainer
                .train_step(&mut interrupted)
                .unwrap_or_else(|e| panic!("{e}"));
        }
        assert_eq!(
            interrupted.seen,
            reference[..batches_per_step * stop_at],
            "детерминизм нарушен: прогон не совпал с прямым"
        );
        let meta = trainer
            .save_checkpoint(None)
            .unwrap_or_else(|e| panic!("{e}"));
        let position = meta
            .position()
            .unwrap_or_else(|| panic!("позиция потока данных не попала в мету"));
        assert_eq!(
            (position.epoch, position.cursor),
            (interrupted.epoch(), interrupted.cursor()),
            "мета указывает не на ту позицию, где остановился провайдер"
        );

        // 3. «Рестарт»: свежий тренер + свежий батчер (курсор 0).
        let (cfg, device, batcher) = resume_fixture();
        let out_dir = cfg.out_dir.clone();
        let mut resumed = Trainer::new(cfg, device).unwrap_or_else(|e| panic!("{e}"));
        let meta = resumed
            .resume_from_latest()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("чекпоинт не найден"));
        assert_eq!(meta.step, stop_at);
        let restored = resumed.data_position();
        let mut replay = Recording::new(batcher);
        assert_eq!(
            (replay.epoch(), replay.cursor()),
            (0, 0),
            "свежий батчер обязан начинать с нуля — иначе тест не о seek"
        );
        replay
            .seek(restored.epoch, restored.cursor)
            .unwrap_or_else(|e| panic!("seek: {e}"));
        for _ in 0..steps - stop_at {
            resumed
                .train_step(&mut replay)
                .unwrap_or_else(|e| panic!("{e}"));
        }

        assert_eq!(
            replay.seen,
            reference[batches_per_step * stop_at..],
            "окна после рестарта (эпоха {}, курсор {}) не совпали с прямым прогоном",
            restored.epoch,
            restored.cursor
        );
        let _ = std::fs::remove_dir_all(&ckpt_dir);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    /// Сумма модулей всех градиентов (для сравнения масштаба).
    fn grad_abs_sum(grads: &mut GradientsParams, model: &SpatialIntel) -> f64 {
        struct Sum<'a> {
            grads: &'a mut GradientsParams,
            total: f64,
        }

        impl ModuleVisitor for Sum<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(t) = self.grads.remove::<D>(param.id) {
                    self.total += f64::from(t.abs().sum().into_scalar::<f32>());
                }
            }
        }

        let mut sum = Sum { grads, total: 0.0 };
        model.visit(&mut sum);
        sum.total
    }

    /// Эквивалентность лосса в сегментном пути с chunked CE.
    ///
    /// Проверяет сразу две вещи, которых не покрывал ни один тест:
    /// (а) голова сегмента без проекции в словарь (`head_skip_projection`)
    /// отдаёт ровно то скрытое состояние, по которому chunked CE считает лосс;
    /// (б) лосс сегментного пути равен эталону `forward_logits` +
    /// `masked_cross_entropy` на том же батче и той же модели.
    ///
    /// Модель одна (`trainer.model()`), поэтому инициализация не мешает —
    /// в отличие от сравнения двух независимых `Trainer`.
    #[cfg(feature = "ce_chunked")]
    #[test]
    fn recompute_hidden_head_loss_matches_dense_reference() {
        let (mut cfg, device, mut batcher) = step_fixture();
        cfg.model.rec.enabled = true;
        cfg.model.rec.n_iter_train = 2;
        cfg.model.rec.n_iter_eval = 2;
        cfg.model.rec.randomize_iterations = false;
        // Терм `β·H(exit)` выключен: тест сравнивает **CE** двух реализаций
        // (chunked против плотной), а энтропия в них одна и та же и только
        // зашумила бы сравнение. Сам терм проверяют
        // `positive_beta_adds_exactly_beta_h` и `loop_only_recompute_carries_the_exit_term`.
        cfg.model.rec.exit_entropy_beta = 0.0;
        cfg.train.recompute = Recompute::EveryIteration;
        cfg.train.warmup_steps = MIN_LOOP_WARMUP;
        cfg.train.grad_accum = 1;
        cfg.train.tokens_budget = cfg.train.tokens_per_step();

        let trainer = Trainer::new(cfg, device).unwrap_or_else(|e| panic!("{e}"));
        let batch = batcher
            .next_batch()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("провайдер не выдал батч"));

        let mut acc = GradientsParams::new();
        let seg_loss = trainer
            .micro_batch_step(&batch, Some(2), 1, &mut acc)
            .unwrap_or_else(|e| panic!("{e}"));

        // Эталон: плотный путь на той же модели и том же батче.
        let visual_prefix = trainer
            .visual_prefix(&batch)
            .unwrap_or_else(|e| panic!("{e}"));
        let (targets, loss_mask) = align_targets(
            batch.targets.clone(),
            batch.loss_mask.clone(),
            visual_prefix,
            &batch.input,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let model_cfg = trainer.model_config().clone();
        let model = trainer.model().unwrap_or_else(|e| panic!("{e}"));
        let logits = model.forward_logits(
            batch.input.clone(),
            batch.images.clone(),
            Some(2),
            &model_cfg,
        );
        let dense =
            masked_cross_entropy(logits, targets, loss_mask).unwrap_or_else(|e| panic!("{e}"));
        let dense_loss = read_scalar(dense, "loss").unwrap_or_else(|e| panic!("{e}"));

        let tol = 1e-4 * dense_loss.abs().max(1.0);
        assert!(
            (seg_loss - dense_loss).abs() <= tol,
            "лосс сегментного пути с chunked CE {} расходится с плотным {} (tol {tol})",
            seg_loss,
            dense_loss
        );
    }

    /// В-1: watchdog нефинитных градиентов.
    ///
    /// Клип обязан сообщить о NaN/Inf в градиентах (`false`), иначе
    /// `optimizer.step` записал бы NaN в веса — на 8.5 ч ночного прогона это
    /// тихая порча без единого признака в логе.
    #[test]
    fn clip_gradients_flags_nonfinite_gradients() {
        let device = Device::flex().autodiff();
        let cfg = tiny_model();
        let model = SpatialIntel::init(&cfg, &device);

        // Все параметры модели получают градиент: одни конечные, другие — NaN.
        let mut fresh = GradientsParams::new();
        {
            struct Fill<'a> {
                grads: &'a mut GradientsParams,
                poisonous: bool,
            }
            impl ModuleVisitor for Fill<'_> {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    let value = if self.poisonous { f32::NAN } else { 1.0 };
                    // `zeros_like` даёт тензор той же формы и устройства, что
                    // параметр: тип `Tensor<D>` выводится без явных размеров.
                    let g = param.val().zeros_like().add_scalar(value);
                    self.grads.register(param.id, g);
                }
            }
            let mut fill = Fill {
                grads: &mut fresh,
                poisonous: true,
            };
            model.visit(&mut fill);
        }

        let (_, finite) = clip_gradients(&model, fresh, 1.0);
        assert!(!finite, "watchdog не заметил NaN в градиентах");

        // Контроль: конечные градиенты проходят и клип срабатывает (норма > 1).
        let mut fresh_ok = GradientsParams::new();
        {
            struct Fill<'a> {
                grads: &'a mut GradientsParams,
            }
            impl ModuleVisitor for Fill<'_> {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    let g = param.val().zeros_like().add_scalar(1.0);
                    self.grads.register(param.id, g);
                }
            }
            let mut fill = Fill {
                grads: &mut fresh_ok,
            };
            model.visit(&mut fill);
        }
        let (clipped, finite_ok) = clip_gradients(&model, fresh_ok, 1.0);
        assert!(
            finite_ok,
            "конечные градиенты ошибочно помечены нефинитными"
        );
        drop(clipped);
    }

    #[test]
    fn train_step_updates_weights_and_reports_finite_loss() {
        let (cfg, device, mut batcher) = step_fixture();
        let mut trainer = Trainer::new(cfg.clone(), device).unwrap_or_else(|e| panic!("{e}"));

        let before = collect_scalar_fingerprint(&trainer);
        let stats = trainer
            .train_step(&mut batcher)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(stats.step, 0);
        assert!(stats.loss.is_finite(), "лосс нефинитен: {}", stats.loss);
        assert_eq!(
            stats.lr,
            trainer.config().train.lr_at(0, trainer.total_steps())
        );
        assert!(stats.tokens > 0, "шаг не увидел токенов");
        let after = collect_scalar_fingerprint(&trainer);
        assert_ne!(before, after, "шаг не изменил веса");
        assert_eq!(trainer.step(), 1);
    }

    /// Предохранитель молчит на бэкенде без отчёта о пуле, а база детектора
    /// утечки берётся на последнем шаге прогрева (perf-plan §2.1 d3, e).
    #[test]
    fn memory_watch_is_inert_without_pool_reports_and_takes_baseline() {
        let device = Device::flex().autodiff();
        let mut watch = MemoryWatch::new();
        assert_eq!(watch.budget_bytes, DEFAULT_MEMORY_BUDGET_BYTES);
        assert_eq!(watch.guard(&device), GuardVerdict::Proceed);
        assert_eq!(
            watch.cleanups, 0,
            "предохранитель не чистит, если мерить нечего"
        );

        let snapshot = |reserved: u64| {
            Some(MemorySnapshot {
                bytes_reserved: reserved,
                ..Default::default()
            })
        };
        // Прогрев: база перезаписывается на каждом шаге прогрева…
        watch.observe(0, snapshot(100));
        watch.observe(1, snapshot(200));
        // …и фиксируется после него.
        watch.observe(MEMORY_BASELINE_STEPS, snapshot(300));
        assert_eq!(
            watch.baseline_reserved,
            Some(200),
            "база — последний шаг прогрева"
        );
        // Двукратный рост на контрольном шаге — только WARN, счётчики не меняются.
        watch.observe(LEAK_CHECK_EVERY, snapshot(600));
        assert_eq!(watch.skipped, 0);
        // `None` (flex) базу не трогает.
        watch.observe(0, None);
        assert_eq!(watch.baseline_reserved, Some(200));

        // Счётчик очисток растёт и от предохранителя, и от гигиены шага.
        watch.cleanup(&device);
        assert_eq!(watch.cleanups, 1);
    }

    /// Один «микро-батч» фиксированной формы `[1, 4]`: токены `start..start+4`.
    ///
    /// Цели равны входам (сдвиг на позицию модель делает сама — для проверки
    /// градиентов это не важно), маска — все единицы.
    fn micro_batch(device: &Device, start: i32) -> (Tensor<2, Int>, Tensor<2, Int>, Tensor<2>) {
        let input = Tensor::<2, Int>::from_ints([[start, start + 1, start + 2, start + 3]], device);
        let targets = input.clone();
        let mask = Tensor::<2>::ones([1, 4], device);
        (input, targets, mask)
    }

    /// Градиенты в порядке обхода параметров модели (по `ParamId`).
    ///
    /// `GradientsParams` не даёт итератора, поэтому порядок задаёт обход модуля;
    /// он одинаков для двух путей вычисления на одной и той же модели.
    fn grad_values(model: &SpatialIntel, grads: &GradientsParams) -> Vec<Vec<f32>> {
        struct Collect<'a> {
            grads: &'a GradientsParams,
            out: Vec<Vec<f32>>,
        }
        impl ModuleVisitor for Collect<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let values = self
                    .grads
                    .get::<D>(param.id)
                    .map(|grad| grad.into_data().try_to_vec_as::<f32>().unwrap_or_default())
                    .unwrap_or_default();
                self.out.push(values);
            }
        }
        let mut collect = Collect {
            grads,
            out: Vec::new(),
        };
        model.visit(&mut collect);
        collect.out
    }

    /// Критерий приёмки R-T2 (б): при `grad_accum = 2` градиент шага совпадает с
    /// суммой двух отдельных `backward` (rel 1e-4 на flex).
    ///
    /// Сравниваются две формы одной математики на **одной** модели (веса не
    /// меняются — `optimizer.step` здесь не вызывается):
    ///
    /// * новый путь — `backward` на каждом микро-батче и сложение в
    ///   [`GradientsParams`] через [`accumulate_grads`];
    /// * старый путь — `backward` один раз по сумме лоссов микро-батчей
    ///   (так работал `grad_accum` до R-T2, perf-brief §4 P5).
    ///
    /// Разница допустима только из-за переассоциации сложения в fp32, поэтому
    /// допуск относительный: `|a − b| ≤ 1e-4 · max(1, |b|)`.
    #[test]
    fn micro_batch_backward_equals_single_graph_backward() {
        let cfg = tiny_model();
        let device = Device::flex().autodiff();
        let model = SpatialIntel::init(&cfg, &device);
        let batches = [[2, 3, 4, 5], [6, 7, 8, 9]];
        let accum = batches.len() as f32;

        // Новый путь: backward на каждом микро-батче + аккумуляция градиентов.
        let mut accumulated = GradientsParams::new();
        for tokens in batches {
            let (input, targets, mask) = micro_batch(&device, tokens[0]);
            let logits = model.forward_logits(input, None, None, &cfg);
            let loss = masked_cross_entropy(logits, targets, mask)
                .unwrap_or_else(|e| panic!("{e}"))
                .div_scalar(accum);
            let fresh = GradientsParams::from_grads(loss.backward(), &model);
            accumulate_grads(&mut accumulated, fresh, &model, 1.0);
        }

        // Старый путь: один backward по сумме лоссов микро-батчей.
        let mut total: Option<Tensor<1>> = None;
        for tokens in batches {
            let (input, targets, mask) = micro_batch(&device, tokens[0]);
            let logits = model.forward_logits(input, None, None, &cfg);
            let loss = masked_cross_entropy(logits, targets, mask)
                .unwrap_or_else(|e| panic!("{e}"))
                .div_scalar(accum);
            total = Some(match total {
                Some(sum) => sum + loss,
                None => loss,
            });
        }
        let reference = GradientsParams::from_grads(
            total
                .unwrap_or_else(|| panic!("ни одного микро-батча"))
                .backward(),
            &model,
        );

        let left = grad_values(&model, &accumulated);
        let right = grad_values(&model, &reference);
        assert_eq!(
            left.len(),
            right.len(),
            "разное число параметров с градиентом"
        );
        assert!(!left.is_empty(), "градиентов нет вовсе");
        let mut checked = 0usize;
        for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
            assert_eq!(a.len(), b.len(), "параметр {index}: разная форма градиента");
            for (x, y) in a.iter().zip(b.iter()) {
                let diff = (x - y).abs();
                let tol = 1e-4 * y.abs().max(1.0);
                assert!(
                    diff <= tol,
                    "параметр {index}: |{x} − {y}| = {diff} > {tol} (rel 1e-4)"
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "ни одного значения градиента не сверено");
    }

    /// Критерий приёмки R-T2 (б, в): один шаг = один `optimizer.step` и ровно
    /// одна очистка памяти; на бэкенде без отчёта о пуле предохранитель молчит.
    #[test]
    fn one_step_is_one_optimizer_step_and_one_cleanup() {
        let (cfg, device, mut batcher) = step_fixture();
        let mut trainer = Trainer::new(cfg.clone(), device).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(trainer.optimizer_steps(), 0);
        assert_eq!(trainer.memory_cleanups(), 0);

        let first = trainer
            .train_step(&mut batcher)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            !first.skipped,
            "на flex предохранитель памяти срабатывать не должен"
        );
        assert_eq!(
            trainer.optimizer_steps(),
            1,
            "grad_accum = {} микро-батча обязаны дать один optimizer.step",
            cfg.train.grad_accum
        );
        assert_eq!(
            trainer.memory_cleanups(),
            1,
            "memory_cleanup должен вызываться ровно раз на шаг"
        );
        // flex не реализует отчёты о пуле: «не измерено», а не ноль.
        assert!(
            first.memory.is_none(),
            "flex не должен отчитываться о пуле: {:?}",
            first.memory
        );

        let second = trainer
            .train_step(&mut batcher)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(!second.skipped);
        assert_eq!(trainer.optimizer_steps(), 2);
        assert_eq!(trainer.memory_cleanups(), 2);
        assert_eq!(trainer.skipped_steps(), 0);
        assert_eq!(trainer.step(), 2);
    }

    /// Отпечаток весов — первые значения параметров.
    ///
    /// Сравниваем значения как `f32` без квантования: шаг AdamW с малым LR
    /// меняет веса на ~1e-5, и любое округление при суммировании сделало бы
    /// проверку ложно-отрицательной.
    fn collect_scalar_fingerprint(trainer: &Trainer) -> Vec<f32> {
        let model = trainer.model().unwrap_or_else(|e| panic!("{e}"));
        collect_first_values(model)
    }

    fn collect_first_values(model: &SpatialIntel) -> Vec<f32> {
        struct First {
            out: Vec<f32>,
        }
        impl ModuleVisitor for First {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if self.out.len() >= 16 {
                    return;
                }
                let data = param.val().into_data();
                if let Ok(values) = data.try_to_vec_as::<f32>()
                    && let Some(v) = values.first()
                {
                    self.out.push(*v);
                }
            }
        }
        let mut first = First { out: Vec::new() };
        model.visit(&mut first);
        first.out
    }

    #[test]
    fn zero_accumulation_is_rejected() {
        let mut cfg = run_cfg(false, 0);
        cfg.train.grad_accum = 0;
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err, Some("config"));
    }

    // -----------------------------------------------------------------------
    // Терм `β · H(exit)` (D2, SPEC Loop Conditioning)
    // -----------------------------------------------------------------------

    /// Фикстура с включённым loop и несимметричным exit-гейтом.
    ///
    /// Симметрия здесь — ловушка: `exit_gate` инициализирован нулями
    /// (`Initializer::Zeros`), при нулевых логитах `p = 1/R` и
    /// `∂H/∂z = p·(ln p + H) = 0` **тождественно**, то есть тест градиента
    /// проверял бы ноль. Поэтому веса гейта заполняются детерминированным LCG.
    fn exit_fixture() -> (Trainer, crate::data_loader::Batcher, Device) {
        let (mut cfg, device, mut batcher) = step_fixture();
        cfg.model.rec.enabled = true;
        cfg.model.rec.n_iter_train = 2;
        cfg.model.rec.n_iter_eval = 2;
        cfg.model.rec.randomize_iterations = false;
        cfg.model.rec.exit_entropy_beta = 0.15;
        cfg.train.warmup_steps = MIN_LOOP_WARMUP;
        cfg.train.grad_accum = 1;
        cfg.train.tokens_budget = cfg.train.tokens_per_step();

        let mut trainer = Trainer::new(cfg, device.clone()).unwrap_or_else(|e| panic!("{e}"));
        let model = trainer
            .model
            .as_mut()
            .unwrap_or_else(|| panic!("модель изъята"));
        let d = trainer.cfg.model.d_model;
        let mut gate = Vec::with_capacity(d);
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..d {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            gate.push(((state >> 40) as f32 / 16.0) - 1.0);
        }
        // Раскладка весов `Linear` в 0.22 — `[d_in, d_out]` = `[d, 1]`.
        model.core.exit_gate.weight = Param::from_tensor(Tensor::<2>::from_data(
            burn::tensor::TensorData::new(gate, [d, 1]),
            &device,
        ));
        let _ = &mut batcher;
        (trainer, batcher, device)
    }

    /// Привести логиты гейта к порядку `target` (масштаб весов).
    ///
    /// Зачем: скрытые состояния этой фикстуры крупные, и гейт с весами `±1`
    /// насыщен — логиты порядка `1e6`, `softmax` даёт точный one-hot
    /// (`p = [1, 0]`), а `H = 0` **и** `∂H/∂z = p·(ln p + H) = 0` тождественно.
    /// Это верная математика (энтропия насыщенного гейта не дифференцируема по
    /// смыслу), но проверять на ней «градиент ненулевой» бессмысленно. Логиты
    /// линейны по весам, поэтому масштаб `α = target / max|z|` переводит гейт в
    /// рабочую зону (`p ≈ 0.3…0.7`, `H ≈ 0.6…0.69`).
    fn calibrate_exit_gate(trainer: &mut Trainer, batch: &Batch, n_iter: usize, target: f32) {
        let (_, exits, _) = trainer
            .forward_train(batch, Some(n_iter), true)
            .unwrap_or_else(|e| panic!("{e}"));
        let peak: f32 = exits
            .expect("β > 0: логиты гейта обязаны быть")
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(
            peak.is_finite() && peak > 0.0,
            "логиты гейта вырождены: {peak}"
        );
        let alpha = target / peak;
        let device = trainer
            .model()
            .unwrap_or_else(|e| panic!("{e}"))
            .core
            .exit_gate
            .weight
            .val()
            .device();
        let model = trainer
            .model
            .as_mut()
            .unwrap_or_else(|| panic!("модель изъята"));
        let scaled = model.core.exit_gate.weight.val().mul_scalar(alpha);
        let scaled = Tensor::<2>::from_data(scaled.into_data(), &device);
        model.core.exit_gate.weight = Param::from_tensor(scaled);
    }

    /// Лосс микро-батча и эталонные слагаемые на ОДНОЙ модели и одном батче.
    fn split_loss(trainer: &Trainer, batch: &Batch, n_iter: usize, beta: f32) -> (f64, f64, f64) {
        // CE — отдельным путём (`forward_logits` + маска), без всякого exit-терма.
        let (logits, _, prefix) = trainer
            .forward_train(batch, Some(n_iter), beta > 0.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let (targets, loss_mask) = align_targets(
            batch.targets.clone(),
            batch.loss_mask.clone(),
            prefix,
            &batch.input,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let ce = read_scalar(
            masked_cross_entropy(logits, targets, loss_mask).unwrap_or_else(|e| panic!("{e}")),
            "loss",
        )
        .unwrap_or_else(|e| panic!("{e}"));

        // H — из тех же логитов гейта.
        let (_, exits, _) = trainer
            .forward_train(batch, Some(n_iter), true)
            .unwrap_or_else(|e| panic!("{e}"));
        let exits = exits.expect("β > 0: модель обязана вернуть логиты гейта");
        let h = read_scalar(exit_entropy(exits), "exit_entropy").unwrap_or_else(|e| panic!("{e}"));
        (ce, h, ce + f64::from(beta) * h)
    }

    /// (а) Энтропия поляризованного гейта (`p = 1`, `p = 0`) конечна: **нет NaN**.
    ///
    /// Проверяются три режима, каждый из которых ломает наивное `Σ p · ln p`:
    /// * денормализованный хвост (`exp(-100) ≈ 3.7e-44`: `ln p` конечен);
    /// * точный ноль вероятности (`-inf` логит: `0 · (−inf) = NaN`);
    /// * равномерное распределение (`H = ln R` — эталон значения).
    #[test]
    fn exit_entropy_is_finite_for_polarised_gate() {
        let device = Device::flex();

        // p ≈ [1, 3.7e-44, 3.7e-44]
        let soft = Tensor::<3>::from_floats([[[0.0f32, -100.0, -100.0]]], &device);
        let h_soft = exit_entropy(soft).into_scalar::<f32>();
        assert!(
            h_soft.is_finite() && h_soft >= 0.0,
            "энтропия денормализованного гейта нефинитна/отрицательна: {h_soft}"
        );
        assert!(
            h_soft < 1e-6,
            "H(p ≈ 1) обязана быть ≈ 0, получено {h_soft}"
        );

        // p = [1, 0, 0] ровно: `0 · ln 0` — та самая ловушка.
        let hard =
            Tensor::<3>::from_floats([[[0.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY]]], &device);
        let h_hard = exit_entropy(hard).into_scalar::<f32>();
        assert!(
            h_hard.is_finite(),
            "0 · (-inf) дал NaN/Inf в энтропии: {h_hard}"
        );
        assert!(h_hard.abs() < 1e-6, "H(p = 1) = {h_hard}, ожидалось 0");

        // Равномерный гейт: логиты нули ⇒ H = ln R (R = 4).
        let uniform = Tensor::<3>::zeros([1, 1, 4], &device);
        let h_uniform = exit_entropy(uniform).into_scalar::<f32>();
        let expected = 4.0f32.ln();
        assert!(
            (h_uniform - expected).abs() < 1e-5,
            "H(равномерного) = {h_uniform}, ожидалось ln 4 = {expected}"
        );

        // R = 1: распределение вырождено, энтропии нет.
        let single = Tensor::<3>::zeros([1, 1, 1], &device);
        assert_eq!(exit_entropy(single).into_scalar::<f32>(), 0.0);
    }

    /// (в) Регрессия: при `β = 0` лосс **побитово** равен прежнему CE.
    ///
    /// Три уровня: `combined_loss` с `β = 0`, `combined_loss` без логитов гейта и
    /// полный `micro_batch_step` на живом батче против CE, посчитанного отдельно.
    #[test]
    fn zero_beta_keeps_the_plain_ce() {
        let device = Device::flex();
        let ce = Tensor::<1>::from_floats([1.234_567_8], &device);
        let exits = Tensor::<3>::from_floats([[[0.4f32, -0.3]]], &device);
        let plain = combined_loss(ce.clone(), None, 0.15);
        assert_eq!(
            plain.into_scalar::<f32>().to_bits(),
            1.234_567_8f32.to_bits()
        );
        let beta0 = combined_loss(ce.clone(), Some(exits.clone()), 0.0);
        assert_eq!(
            beta0.into_scalar::<f32>().to_bits(),
            1.234_567_8f32.to_bits(),
            "β = 0 обязан возвращать CE без изменений"
        );
        // Испорченный β (NaN/отрицательный) — тоже ровно CE, а не NaN-лосс.
        for bad in [f32::NAN, -0.15, f32::INFINITY] {
            let v = combined_loss(ce.clone(), Some(exits.clone()), bad).into_scalar::<f32>();
            assert_eq!(v.to_bits(), 1.234_567_8f32.to_bits(), "β = {bad}");
        }

        // Сквозной шаг: β = 0 ⇒ лосс шага **побитово** равен CE этого батча,
        // посчитанному тем же путём, что и в шаге (`micro_batch_loss`).
        let (mut trainer, mut batcher, _device) = exit_fixture();
        trainer.cfg.model.rec.exit_entropy_beta = 0.0;
        let batch = batcher
            .next_batch()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("провайдер не выдал батч"));
        let ce = trainer
            .micro_batch_loss(&batch, Some(2), 1)
            .unwrap_or_else(|e| panic!("{e}"));
        let ce_value = read_scalar(ce, "loss").unwrap_or_else(|e| panic!("{e}"));
        let mut acc = GradientsParams::new();
        let loss = trainer
            .micro_batch_step(&batch, Some(2), 1, &mut acc)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            loss.to_bits(),
            ce_value.to_bits(),
            "при β = 0 лосс шага {loss} != CE {ce_value}"
        );
        // И (с точностью до порядка суммирования) — плотному CE этого батча.
        let dense = split_loss(&trainer, &batch, 2, 0.0).0;
        let tol = 1e-4 * dense.abs().max(1.0);
        assert!(
            (loss - dense).abs() <= tol,
            "лосс шага {loss} расходится с плотным CE {dense} (tol {tol})"
        );
    }

    /// (г) При `β > 0` лосс больше CE **ровно на** `β · H` (и `H` — из тех же
    /// логитов гейта, что видит `micro_batch_step`).
    #[test]
    fn positive_beta_adds_exactly_beta_h() {
        let (mut trainer, mut batcher, _device) = exit_fixture();
        let batch = batcher
            .next_batch()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("провайдер не выдал батч"));
        calibrate_exit_gate(&mut trainer, &batch, 2, 2.0);
        let beta = trainer.exit_entropy_weight();
        assert_eq!(beta, 0.15f32, "β обязан доехать из конфигурации");

        let (ce, h, expected) = split_loss(&trainer, &batch, 2, beta);
        assert!(
            h.is_finite() && h > 0.0,
            "H = {h}: терм должен быть ненулевым"
        );
        let mut acc = GradientsParams::new();
        let loss = trainer
            .micro_batch_step(&batch, Some(2), 1, &mut acc)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            loss > ce,
            "лосс с β > 0 обязан быть больше CE: {loss} против {ce}"
        );
        let tol = 1e-4 * expected.abs().max(1.0);
        assert!(
            (loss - expected).abs() <= tol,
            "лосс {loss} != CE {ce} + β·H {expected} (β = {beta}, H = {h}, tol = {tol})"
        );
    }

    /// (б) Градиент `exit_gate` в тренировочном шаге **ненулевой** (и конечный).
    ///
    /// До D2 гейт считался в forward-е и выбрасывался, поэтому его градиент был
    /// нулевым всегда. Здесь проверяется, что терм `β·H(exit)` действительно
    /// доходит до параметров гейта.
    #[test]
    fn exit_gate_receives_gradient_in_training_step() {
        let (mut trainer, mut batcher, _device) = exit_fixture();
        let batch = batcher
            .next_batch()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("провайдер не выдал батч"));
        calibrate_exit_gate(&mut trainer, &batch, 2, 2.0);
        let mut acc = GradientsParams::new();
        let loss = trainer
            .micro_batch_step(&batch, Some(2), 1, &mut acc)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(loss.is_finite(), "лосс нефинитен: {loss}");

        let model = trainer.model().unwrap_or_else(|e| panic!("{e}"));
        let weight = acc
            .get::<2>(model.core.exit_gate.weight.id)
            .expect("у exit_gate обязан быть градиент при β > 0");
        let values: Vec<f32> = weight
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            values.iter().all(|v| v.is_finite()),
            "нефинитный градиент гейта: {values:?}"
        );
        let norm: f32 = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            norm > 1e-8,
            "градиент exit_gate нулевой (норма {norm}) — терм не дошёл до параметров"
        );
    }

    /// Дефолтная политика рекомпьюта (`LoopOnly`) тоже несёт терм `β·H(exit)`.
    ///
    /// Именно эта ветка запускается ночью (`TrainConfig::default().recompute =
    /// LoopOnly`): до D2 выход гейта в рекомпьют-путь не входил вовсе, то есть
    /// регуляризация в реальном прогоне не работала бы.
    #[test]
    fn loop_only_recompute_carries_the_exit_term() {
        let (mut trainer, mut batcher, _device) = exit_fixture();
        trainer.cfg.train.recompute = Recompute::LoopOnly;
        let batch = batcher
            .next_batch()
            .unwrap_or_else(|e| panic!("{e}"))
            .unwrap_or_else(|| panic!("провайдер не выдал батч"));
        calibrate_exit_gate(&mut trainer, &batch, 2, 2.0);
        let beta = trainer.exit_entropy_weight();
        let (ce, h, expected) = split_loss(&trainer, &batch, 2, beta);

        let mut acc = GradientsParams::new();
        let loss = trainer
            .micro_batch_step(&batch, Some(2), 1, &mut acc)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            loss.is_finite(),
            "лосс сегментного пути с exit-термом нефинитен: {loss}"
        );
        let tol = 1e-4 * expected.abs().max(1.0);
        assert!(
            (loss - expected).abs() <= tol,
            "LoopOnly: лосс {loss} != CE {ce} + β·H {expected} (H = {h}, tol = {tol})"
        );

        let model = trainer.model().unwrap_or_else(|e| panic!("{e}"));
        let weight = acc
            .get::<2>(model.core.exit_gate.weight.id)
            .expect("у exit_gate обязан быть градиент и в рекомпьют-пути");
        let norm: f32 = weight
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|e| panic!("{e}"))
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(norm > 1e-8, "градиент exit_gate в рекомпьют-пути нулевой");
    }

    /// B3: мусорный `-inf` логит в **замаскированной** позиции не портит и не
    /// гасит шаг (`0 · (-inf) = NaN` до правки).
    ///
    /// Нормировка — только по позициям с `mask > 0`, поэтому лосс обязан быть
    /// ровно `ln 4` (логиты строки 0 равны нулю), а градиенты — конечными.
    #[test]
    fn masked_cross_entropy_ignores_nonfinite_masked_logits() {
        let device = Device::flex().autodiff();
        // Строка 0 — маска 1 (логиты нули ⇒ CE = ln 4), строка 1 — маска 0 и
        // `-inf` в предсказываемой позиции (мусор, который не должен влиять).
        let logits = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(
                vec![
                    0.0f32,
                    0.0,
                    0.0,
                    0.0, //
                    f32::NEG_INFINITY,
                    0.0,
                    0.0,
                    0.0,
                ],
                [1, 2, 4],
            ),
            &device,
        );
        let targets = Tensor::<2, Int>::from_ints([[0i32, 1]], &device);
        let mask = Tensor::<2>::from_floats([[1.0f32, 0.0]], &device);

        // Лист графа для чтения `∂L/∂logits`: `require_grad` на том же значении.
        let logits = logits.require_grad();
        let leaf = logits.clone();
        let loss = masked_cross_entropy(logits, targets, mask).unwrap_or_else(|e| panic!("{e}"));
        let value = read_scalar(loss.clone(), "loss").unwrap_or_else(|e| panic!("{e}"));
        let expected = f64::from(4.0f32.ln());
        assert!(
            value.is_finite(),
            "0 · (-inf) в маскированной позиции убил лосс: {value}"
        );
        assert!(
            (value - expected).abs() < 1e-6,
            "лосс {value} != ln 4 = {expected}: маскированная позиция дала вклад"
        );
        // Градиент по логитам тоже не должен содержать NaN/Inf.
        let grads = loss.backward();
        let g: Vec<f32> = leaf
            .grad(&grads)
            .expect("градиент по логитам")
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            g.iter().all(|v| v.is_finite()),
            "нефинитный градиент лосса: {g:?}"
        );
        // Позиция строки 1 полностью погашена маской.
        assert!(
            g[4..8].iter().all(|v| *v == 0.0),
            "маскированная позиция получила градиент: {:?}",
            &g[4..8]
        );
    }
}
