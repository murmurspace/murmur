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
//!   попадающие в один узел пересчёта (при `LoopOnly` — все).
//!
//! **[ГИПОТЕЗА]** Точная экономия памяти зависит от того, какие промежуточные
//! тензоры `si-model` держит явно (короткая свёртка `k=4`, state `dK×dV` в fp32,
//! выходы DCA-стека). Оценки ниже — верхняя граница «сколько было бы, если
//! держать всё», а не измеренное потребление; измерение — задача [`MemoryProbe`]
//! из `si-eval`.

use si_core::config::{ModelConfig, Recompute};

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
        if matches!(policy, Recompute::LoopOnly) && !plan.loop_enabled {
            return Err(TrainError::Config(
                "recompute = LoopOnly, но rec.enabled = false: пересчитывать нечего; \
                 используйте None или Full"
                    .into(),
            ));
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
    /// `Full` — всё, кроме головы; `LoopOnly` — только то, что лежит внутри
    /// recurrent core (включая сами итерации); `None` — ничего.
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
        }
    }

    /// Границы узла пересчёта для сегмента `seg` слоя `layer`.
    ///
    /// Для итерации цикла `exit` закрывается только на последней итерации:
    /// все итерации до неё живут внутри одного узла, потому что state между
    /// ними и так нужен рекуррентно (THEORY §2: activation checkpointing,
    /// не TBPTB).
    pub fn boundaries(&self, seg: Segment, layer: usize) -> StepBoundaries {
        let cp = self.checkpoints(seg, layer);
        let exit = match seg {
            Segment::CoreIteration(index) => cp && index + 1 == self.n_iter_train,
            _ => cp,
        };
        StepBoundaries {
            checkpoint_enter: cp,
            checkpoint_exit: exit,
        }
    }

    /// Итерации core, попадающие в один узел пересчёта.
    pub fn checkpoint_iterations(&self) -> Vec<usize> {
        match self.policy {
            Recompute::None => Vec::new(),
            Recompute::LoopOnly | Recompute::Full => {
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
    /// `q`, `k`, `v`, `b`, `w`, `g` ≈ 6). **[ГИПОТЕЗА]**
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
        };
        per_segment.saturating_mul(segments)
    }

    /// Человекочитаемое описание для логов и отчёта об абляции.
    pub fn describe(&self) -> String {
        let core = self
            .core
            .map(|c| format!("core=[{}, {}) × {}", c.start, c.end, self.n_iter_train))
            .unwrap_or_else(|| "core=off".to_string());
        format!("recompute={:?} layers={} {}", self.policy, self.n_layers, core)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_research() -> ModelConfig {
        ModelConfig::research()
    }

    #[test]
    fn full_recompute_covers_all_blocks() {
        let cfg = cfg_research();
        let plan = RecomputePlan::with_policy(&cfg, Recompute::Full).unwrap_or_else(|e| panic!("{e}"));
        assert!(plan.checkpoints(Segment::Gdn2, 0));
        assert!(plan.checkpoints(Segment::Mlp, cfg.n_layers - 1));
        assert!(!plan.checkpoints(Segment::Head, 0));
    }

    #[test]
    fn loop_only_limits_to_core() {
        let cfg = cfg_research();
        let plan = RecomputePlan::with_policy(&cfg, Recompute::LoopOnly).unwrap_or_else(|e| panic!("{e}"));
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
        let plan = RecomputePlan::with_policy(&cfg, Recompute::LoopOnly).unwrap_or_else(|e| panic!("{e}"));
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
        let none = RecomputePlan::with_policy(&cfg, Recompute::None).unwrap_or_else(|e| panic!("{e}"));
        let loop_only = RecomputePlan::with_policy(&cfg, Recompute::LoopOnly).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(none.released_activation_bytes(4, cfg.d_model, 6), 0);
        assert!(loop_only.released_activation_bytes(4, cfg.d_model, 6) > 0);
    }
}
