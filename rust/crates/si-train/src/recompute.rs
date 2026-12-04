//! Политика пересчёта активаций (gradient checkpointing).
//!
//! SPEC §13.1 требует gradient checkpointing и checkpoint/resume. На RTX 4060 Ti
//! (8 GB) именно активации, а не веса, определяют максимальный размер модели:
//! веса прототипа 10–20M занимают 16 байт/параметр на обучение (SPEC §13.2),
//! то есть ≤ 320 MB, а активации recurrent core при `R = 4` итерациях — в 4 раза
//! больше, чем у обычного слоя той же глубины.
//!
//! Здесь живёт **только политика** (какие сегменты forward-прохода терять из
//! графа и пересчитывать на backward). Реальное удержание/отпускание тензоров
//! выполняет `si-model`; тренер передаёт ему решение через [`RecomputePlan`] и
//! пишет его в лог, чтобы отчёт об абляции содержал режим памяти.
//!
//! Точки разметки:
//!
//! * [`Segment`] — что именно пересчитывается (блок, слой, итерация цикла);
//! * [`StepBoundaries`] — границы узла графа (`enter`/`exit`), которые
//!   `si-model` помечает `detach`-ом;
//! * [`RecomputePlan::checkpoint_iterations`] — итерации recurrent core,
//!   попадающие в один узел пересчёта (при `LoopOnly` — все);
//! * [`RecomputePlan::granularity`] / [`RecomputePlan::n_segments`] — как
//!   политика режет forward на сегменты и сколько их получается.
//!
//! ## Политики и гранулярность (perf-plan §2.1-a)
//!
//! | Политика | Сегмент | Пик памяти |
//! |---|---|---|
//! | [`Recompute::None`] | нет сегментов, один граф | всё дерево активаций |
//! | [`Recompute::LoopOnly`] | вся итерация loop-а (вариант (ii)) | один прогон итерации |
//! | [`Recompute::EveryIteration`] | `(блок, итерация)` (вариант (iii)) | один прогон блока |
//! | [`Recompute::Full`] | как `EveryIteration` (все блоки) | один прогон блока |
//!
//! Сам пересчёт выполняет `si-model`
//! ([`si_model::SpatialIntel::forward_backward_recompute`]): pass-1 — под
//! `without_autodiff()` (граф не строится), pass-2 — по сегментам в обратном
//! порядке. Разрешение на приём — Lean `SpatialIntel/Recompute.lean`
//! (`surrogate_grad_eq` L1, `recompute_eq_grad` с гипотезой `hderiv`).
//!
//! **`ГИПОТЕЗА`** Точная экономия памяти зависит от того, какие промежуточные
//! тензоры `si-model` держит явно (короткая свёртка `k=4`, state `dK×dV` в fp32,
//! выходы DCA-стека). Оценки ниже — верхняя граница «сколько было бы, если
//! держать всё», а не измеренное потребление; измерение — задача `MemoryProbe`
//! из `si-eval`.

use si_core::config::{ModelConfig, Recompute};
use si_model::SpatialIntel;
use si_model::model::Granularity;

use crate::error::{Result, TrainError};

/// Сегмент forward-прохода, для которого рекомпьют имеет смысл.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Segment {
    /// Embedding-таблица (число активаций `seq × d_model`, дешёвая).
    Embedding,
    /// GDN-2 linear attention: chunked-WY на трейне (THEORY §2).
    Gdn2,
    /// Full attention гибрида 3:1 (`full_attention_interval = 4`, SPEC §5).
    FullAttention,
    /// DeepCrossAttention поверх стека выходов слоёв (THEORY §2, DCA).
    Dca,
    /// SwiGLU / GELU MLP.
    Mlp,
    /// Итерация recurrent core: `index` — номер итерации (`0..n_iter`).
    CoreIteration(usize),
    /// Выходная голова + softmax-путь лосса (не пересчитывается никогда).
    Head,
}

impl Segment {
    /// Короткое имя для логов и отчётов об абляциях.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Gdn2 => "gdn2",
            Self::FullAttention => "full_attention",
            Self::Dca => "dca",
            Self::Mlp => "mlp",
            Self::CoreIteration(_) => "core_iteration",
            Self::Head => "head",
        }
    }

    /// Относится ли сегмент к recurrent loop (самый дорогой по активациям участок).
    pub fn is_loop(&self) -> bool {
        matches!(self, Self::CoreIteration(_))
    }

    /// Теряет ли сегмент активации вообще (голова — нет: её выход нужен лоссу).
    pub fn is_recomputable(&self) -> bool {
        !matches!(self, Self::Head)
    }
}

/// Границы узла пересчёта внутри одного блока/итерации.
///
/// `si-model` вызывает `detach` в точке `enter` и восстанавливает активации
/// между `enter` и `exit` на backward. Для не-цикловых сегментов обе границы
/// совпадают с границами блока.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StepBoundaries {
    /// Начало узла: активации с этого места не удерживаются.
    pub checkpoint_enter: bool,
    /// Конец узла: backward обязан пересчитать участок `[enter, exit]`.
    pub checkpoint_exit: bool,
}

impl StepBoundaries {
    /// Узел активен (есть что пересчитывать).
    pub fn is_checkpointed(&self) -> bool {
        self.checkpoint_enter && self.checkpoint_exit
    }
}

/// Диапазон слоёв recurrent core (`[start, end)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreRange {
    /// Первый переиспользуемый слой.
    pub start: usize,
    /// За первым последним (исключающая граница).
    pub end: usize,
}

impl CoreRange {
    /// Число слоёв в core.
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Пустой диапазон (loop выключен либо вырожден).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Входит ли слой в core.
    pub fn contains(&self, layer: usize) -> bool {
        layer >= self.start && layer < self.end
    }
}

/// Готовая политика рекомпьюта для конкретной модели.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecomputePlan {
    policy: Recompute,
    n_layers: usize,
    core: Option<CoreRange>,
    n_iter_train: usize,
    /// Отдельно запомненный признак: модель вообще имеет loop.
    loop_enabled: bool,
}

impl RecomputePlan {
    /// Построить план по конфигурации модели.
    ///
    /// Проверки:
    /// * `Recompute::LoopOnly` без включённого loop бессмыслен (нечего
    ///   пересчитывать) — это ошибка конфигурации, а не «тихий» `None`;
    /// * диапазон core обязан лежать внутри `n_layers`.
    pub fn new(cfg: &ModelConfig) -> Result<Self> {
        let loop_enabled = cfg.rec.enabled;
        let core = if loop_enabled {
            let range = CoreRange {
                start: cfg.rec.core_start,
                end: cfg.rec.core_end,
            };
            if range.is_empty() || range.end > cfg.n_layers {
                return Err(TrainError::Config(format!(
                    "recurrent core [{}, {}) пуст или выходит за n_layers = {}",
                    range.start, range.end, cfg.n_layers
                )));
            }
            Some(range)
        } else {
            None
        };

        // Конфигурация обучения (`TrainConfig`) сюда не входит: план строится по
        // модели. По умолчанию — `LoopOnly`, как рекомендуют SPEC §13.1 и
        // THEORY §2; конкретный режим задаётся `with_policy(..)`.
        let policy = Recompute::LoopOnly;

        Ok(Self {
            policy,
            n_layers: cfg.n_layers,
            core,
            n_iter_train: cfg.rec.n_iter_train.max(1),
            loop_enabled,
        })
    }

    /// Построить план по явно заданному режиму (значение из `TrainConfig`).
    pub fn with_policy(cfg: &ModelConfig, policy: Recompute) -> Result<Self> {
        let mut plan = Self::new(cfg)?;
        if matches!(policy, Recompute::LoopOnly | Recompute::EveryIteration) && !plan.loop_enabled {
            return Err(TrainError::Config(format!(
                "recompute = {policy:?}, но rec.enabled = false: пересчитывать нечего; \
                 используйте None или Full"
            )));
        }
        plan.policy = policy;
        Ok(plan)
    }

    /// Режим рекомпьюта.
    pub fn policy(&self) -> Recompute {
        self.policy
    }

    /// Число физических слоёв модели.
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Диапазон core-слоёв, если loop включён.
    pub fn core(&self) -> Option<CoreRange> {
        self.core
    }

    /// Число итераций на обучении (после `max(1)`).
    pub fn n_iter_train(&self) -> usize {
        self.n_iter_train
    }

    /// Нужно ли пересчитывать сегмент `seg` слоя `layer`.
    ///
    /// `Full`/`EveryIteration` — всё, кроме головы; `LoopOnly` — только то, что
    /// лежит внутри recurrent core (включая сами итерации); `None` — ничего.
    ///
    /// Различие `Full` и `EveryIteration` — не в наборе сегментов, а в их
    /// **гранулярности** (см. [`Self::granularity`]).
    pub fn checkpoints(&self, seg: Segment, layer: usize) -> bool {
        if !seg.is_recomputable() {
            return false;
        }
        let in_core = self.core.map(|c| c.contains(layer)).unwrap_or(false);
        match self.policy {
            Recompute::None => false,
            Recompute::Full => match seg {
                // Embedding дешевле пересчитать, чем хранить: `seq × d_model`.
                Segment::Embedding => true,
                Segment::CoreIteration(_) => self.loop_enabled,
                _ => true,
            },
            Recompute::LoopOnly => in_core,
            // (iii): каждый блок каждой итерации — отдельный узел пересчёта.
            Recompute::EveryIteration => match seg {
                Segment::Embedding => true,
                Segment::CoreIteration(_) => self.loop_enabled,
                _ => true,
            },
        }
    }

    /// Границы узла пересчёта для сегмента `seg` слоя `layer`.
    ///
    /// При `LoopOnly` для итерации цикла `exit` закрывается только на последней
    /// итерации: все итерации до неё живут внутри одного узла, потому что state
    /// между ними и так нужен рекуррентно (THEORY §2: activation checkpointing,
    /// не TBPTT). При `EveryIteration` каждая итерация закрывает свой узел —
    /// сегмент `(блок, итерация)` пересчитывается отдельно.
    pub fn boundaries(&self, seg: Segment, layer: usize) -> StepBoundaries {
        let cp = self.checkpoints(seg, layer);
        let exit = match (seg, self.policy) {
            (Segment::CoreIteration(_), Recompute::EveryIteration) => cp,
            (Segment::CoreIteration(index), _) => cp && index + 1 == self.n_iter_train,
            _ => cp,
        };
        StepBoundaries {
            checkpoint_enter: cp,
            checkpoint_exit: exit,
        }
    }

    /// Итерации core, попадающие в пересчёт.
    ///
    /// При `LoopOnly` все они живут в **одном** узле (граница закрывается
    /// последней итерацией), при `EveryIteration` — каждая в своём.
    pub fn checkpoint_iterations(&self) -> Vec<usize> {
        match self.policy {
            Recompute::None => Vec::new(),
            Recompute::LoopOnly | Recompute::Full | Recompute::EveryIteration => {
                if self.loop_enabled {
                    (0..self.n_iter_train).collect()
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Сколько байт активаций **не** удерживается в графе в лучшем случае.
    ///
    /// Оценка сверху и намеренно грубая: `токены × d_model × элементов-копий ×
    /// 4 байта`. Множитель `elements_per_token_allowed` — сколько копий
    /// промежуточных тензоров на токен держит реализация слоя (для GDN-2 это
    /// `q`, `k`, `v`, `b`, `w`, `g` ≈ 6). **`ГИПОТЕЗА`**
    pub fn released_activation_bytes(
        &self,
        tokens_per_micro_batch: usize,
        d_model: usize,
        elements_per_token_allowed: usize,
    ) -> u64 {
        let per_token = (d_model as u64)
            .saturating_mul(elements_per_token_allowed as u64)
            .saturating_mul(4);
        let per_segment = (tokens_per_micro_batch as u64).saturating_mul(per_token);
        let segments = match self.policy {
            Recompute::None => 0,
            // Блоков вне core — `n_layers`, внутри core — `core_len × n_iter`.
            Recompute::Full => {
                let base = self.n_layers as u64;
                let looped = self
                    .core
                    .map(|c| c.len() as u64 * self.n_iter_train as u64)
                    .unwrap_or(0);
                base.saturating_add(looped)
            }
            Recompute::LoopOnly => self
                .core
                .map(|c| (c.len() * self.n_iter_train) as u64)
                .unwrap_or(0),
            // (iii): каждый блок каждой итерации — свой сегмент.
            Recompute::EveryIteration => self
                .core
                .map(|c| (c.len() * self.n_iter_train) as u64)
                .unwrap_or(0)
                .saturating_add(
                    self.n_layers
                        .saturating_sub(self.core.map(|c| c.len()).unwrap_or(0))
                        as u64,
                ),
        };
        per_segment.saturating_mul(segments)
    }

    /// Как политика режет forward на сегменты (`None` — рекомпьюта нет).
    ///
    /// Проброс из `si-model` ([`SpatialIntel::granularity`]): одно и то же
    /// решение не должно переизобретаться в тренере и в бенче.
    pub fn granularity(&self) -> Option<Granularity> {
        SpatialIntel::granularity(self.policy)
    }

    /// Сколько сегментов даёт политика на этом плане.
    ///
    /// Считается по плану forward-а в `si-model`: вход (embedding + визуальный
    /// адаптер) + по сегменту на блок вне core + сегменты core + голова. Внутри
    /// core при `EveryIteration`/`Full` — `n_iter · (core_len блоков + хвост
    /// итерации + модуляция)`, при `LoopOnly` — `n_iter · (итерация + модуляция)`.
    pub fn n_segments(&self) -> usize {
        let Some(granularity) = self.granularity() else {
            return 0;
        };
        let core_len = self.core.map(|c| c.len()).unwrap_or(0);
        let outer = self.n_layers.saturating_sub(core_len);
        let inner = match granularity {
            Granularity::BlockIteration => self.n_iter_train * (core_len + 2),
            Granularity::Iteration => self.n_iter_train * 2,
        };
        // + вход и голова
        outer + inner + 2
    }

    /// Человекочитаемое описание для логов и отчёта об абляции.
    pub fn describe(&self) -> String {
        let core = self
            .core
            .map(|c| format!("core=[{}, {}) × {}", c.start, c.end, self.n_iter_train))
            .unwrap_or_else(|| "core=off".to_string());
        let granularity = match self.granularity() {
            None => "off",
            Some(Granularity::Iteration) => "iteration",
            Some(Granularity::BlockIteration) => "block-iteration",
        };
        format!(
            "recompute={:?} layers={} {} granularity={} segments={}",
            self.policy,
            self.n_layers,
            core,
            granularity,
            self.n_segments()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------
    // Политика `EveryIteration` (R-T3, perf-plan §2.1-a вариант (iii))
    // -----------------------------------------------------------------

    #[test]
    fn every_iteration_without_loop_is_config_error() {
        let mut cfg = cfg_research();
        cfg.rec.enabled = false;
        assert!(matches!(
            RecomputePlan::with_policy(&cfg, Recompute::EveryIteration),
            Err(TrainError::Config(_))
        ));
    }

    #[test]
    fn every_iteration_closes_each_iteration_boundary() {
        let cfg = cfg_research();
        let plan = RecomputePlan::with_policy(&cfg, Recompute::EveryIteration)
            .unwrap_or_else(|e| panic!("{e}"));
        let core = plan.core().unwrap_or(CoreRange { start: 0, end: 0 });
        // каждая итерация — свой узел: и `enter`, и `exit` у всех итераций
        for index in 0..plan.n_iter_train() {
            let b = plan.boundaries(Segment::CoreIteration(index), core.start);
            assert!(
                b.is_checkpointed(),
                "итерация {index}: при EveryIteration граница обязана закрываться"
            );
        }
    }

    #[test]
    fn every_iteration_is_finer_than_loop_only() {
        let cfg = cfg_research();
        let fine = RecomputePlan::with_policy(&cfg, Recompute::EveryIteration)
            .unwrap_or_else(|e| panic!("{e}"));
        let coarse =
            RecomputePlan::with_policy(&cfg, Recompute::LoopOnly).unwrap_or_else(|e| panic!("{e}"));
        let none =
            RecomputePlan::with_policy(&cfg, Recompute::None).unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(fine.granularity(), Some(Granularity::BlockIteration));
        assert_eq!(coarse.granularity(), Some(Granularity::Iteration));
        assert_eq!(none.granularity(), None);
        assert_eq!(none.n_segments(), 0);
        assert!(
            fine.n_segments() > coarse.n_segments(),
            "сегмент (блок, итерация) мельче итерации целиком: {} против {}",
            fine.n_segments(),
            coarse.n_segments()
        );
        // Сегментов ровно по плану forward-а: вход + голова + блоки вне core
        // + core-сегменты.
        let core_len = fine.core().map(|c| c.len()).unwrap_or(0);
        let expected = 1 + 1 + (cfg.n_layers - core_len) + cfg.rec.n_iter_train * (core_len + 2);
        assert_eq!(fine.n_segments(), expected);
        assert!(fine.describe().contains("granularity=block-iteration"));
        let _ = RecomputePlan::with_policy(&cfg, Recompute::Full).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Лосс и **все** градиенты `Recompute::None` и `Recompute::EveryIteration`
    /// совпадают на реальном лоссе (`masked_cross_entropy`), flex-бэкенд.
    ///
    /// Допуск `rel ≤ 1e-6`, а не побитовое равенство: рекомпьют меняет структуру
    /// графа (сегменты бэкаются по отдельности), поэтому вклады потребителей в
    /// градиент общей вершины складываются в другом порядке — в f32 это меняет
    /// последние биты. Значение forward-а при этом совпадает **побитово**
    /// (проверяется ниже), то есть расхождение — только переассоциация сумм
    /// (`recompute_eq_grad` даёт равенство в точной арифметике). Фактические
    /// числа печатает сообщение об ошибке; на практике rel ≈ 1e-7.
    #[test]
    fn every_iteration_matches_none_on_real_loss() {
        use burn::tensor::{Device, Int, Tensor};
        use si_model::model::compare_gradients;

        let mut cfg = ModelConfig::prototype();
        cfg.vocab_size = 96;
        cfg.d_model = 64;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.head_dim = 64;
        cfg.n_layers = 4;
        cfg.max_seq_len = 64;
        cfg.full_attention_interval = 2;
        cfg.mlp.hidden = 96;
        cfg.gdn.n_heads = 1;
        cfg.dca.enabled = true;
        cfg.dca.n_heads = 1;
        cfg.dca.k_first = 1;
        cfg.dca.k_last = 1;
        cfg.rec.enabled = true;
        cfg.rec.core_start = 1;
        cfg.rec.core_end = 3;
        cfg.rec.n_iter_train = 2;
        cfg.rec.n_iter_eval = 2;
        cfg.rec.randomize_iterations = false;
        cfg.validate()
            .expect("тестовая конфигурация обязана быть валидной");

        let device = Device::flex().autodiff();
        let model = SpatialIntel::init(&cfg, &device);
        let tokens = Tensor::<2, Int>::from_ints([[1i32, 2, 3, 4, 5, 6, 7, 8]], &device);
        // Цели и маска фиксированы: ГСЧ в шаге не участвует, поэтому два прогона
        // на одном экземпляре модели сравнимы один в один.
        let targets = Tensor::<2, Int>::from_ints([[2i32, 3, 4, 5, 6, 7, 8, 9]], &device);
        let loss_mask = Tensor::<2>::ones([1, 8], &device);

        let run = |policy: Recompute| {
            model.forward_backward_recompute(tokens.clone(), None, None, &cfg, policy, |logits| {
                crate::trainer::masked_cross_entropy(logits, targets.clone(), loss_mask.clone())
                    .expect("cross-entropy по валидным формам")
            })
        };

        let (loss_plain, grads_plain) = run(Recompute::None);
        let (loss_recompute, grads_recompute) = run(Recompute::EveryIteration);

        assert_eq!(
            loss_plain.to_bits(),
            loss_recompute.to_bits(),
            "лосс обязан совпасть побитово: {loss_plain} против {loss_recompute}"
        );
        let diff = compare_gradients(&model, &grads_plain, &grads_recompute);
        assert!(diff.compared > 0, "ни одного параметра с градиентом");
        assert_eq!(
            diff.presence_mismatch, 0,
            "набор параметров с градиентом разъехался"
        );
        assert!(
            diff.within(1e-6),
            "градиенты разошлись: rel = {:.3e}, abs = {:.3e}, побитово совпало {}/{}",
            diff.max_rel,
            diff.max_abs,
            diff.exact,
            diff.compared
        );
    }

    fn cfg_research() -> ModelConfig {
        ModelConfig::research()
    }

    #[test]
    fn full_recompute_covers_all_blocks() {
        let cfg = cfg_research();
        let plan =
            RecomputePlan::with_policy(&cfg, Recompute::Full).unwrap_or_else(|e| panic!("{e}"));
        assert!(plan.checkpoints(Segment::Gdn2, 0));
        assert!(plan.checkpoints(Segment::Mlp, cfg.n_layers - 1));
        assert!(!plan.checkpoints(Segment::Head, 0));
    }

    #[test]
    fn loop_only_limits_to_core() {
        let cfg = cfg_research();
        let plan =
            RecomputePlan::with_policy(&cfg, Recompute::LoopOnly).unwrap_or_else(|e| panic!("{e}"));
        let core = plan.core().unwrap_or(CoreRange { start: 0, end: 0 });
        assert!(plan.checkpoints(Segment::Gdn2, core.start));
        assert!(!plan.checkpoints(Segment::Gdn2, core.start.saturating_sub(1)));
    }

    #[test]
    fn loop_only_without_loop_is_config_error() {
        let mut cfg = cfg_research();
        cfg.rec.enabled = false;
        assert!(matches!(
            RecomputePlan::with_policy(&cfg, Recompute::LoopOnly),
            Err(TrainError::Config(_))
        ));
    }

    #[test]
    fn last_iteration_closes_boundary() {
        let cfg = cfg_research();
        let plan =
            RecomputePlan::with_policy(&cfg, Recompute::LoopOnly).unwrap_or_else(|e| panic!("{e}"));
        let core = plan.core().unwrap_or(CoreRange { start: 0, end: 0 });
        let n = plan.n_iter_train();
        let last = plan.boundaries(Segment::CoreIteration(n - 1), core.start);
        assert!(last.is_checkpointed());
        let first = plan.boundaries(Segment::CoreIteration(0), core.start);
        assert!(first.checkpoint_enter);
        assert!(!first.checkpoint_exit);
    }

    #[test]
    fn released_bytes_grows_with_loop() {
        let cfg = cfg_research();
        let none =
            RecomputePlan::with_policy(&cfg, Recompute::None).unwrap_or_else(|e| panic!("{e}"));
        let loop_only =
            RecomputePlan::with_policy(&cfg, Recompute::LoopOnly).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(none.released_activation_bytes(4, cfg.d_model, 6), 0);
        assert!(loop_only.released_activation_bytes(4, cfg.d_model, 6) > 0);
    }
}
