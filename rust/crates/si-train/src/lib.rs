//! # si-train — обучение SPATIAL INTELLIGENCE
//!
//! Крейт отвечает за всё, что превращает конфигурацию и данные в обновлённые
//! веса: SFT-шаг, gradient accumulation, политику recompute, чекпоинты с
//! resume, GRPO с проверяемыми наградами.
//!
//! ## Состав
//!
//! | Модуль | Ответственность |
//! |---|---|
//! | [`trainer`] | шаг обучения: forward → masked CE → backward → clip → AdamW; цикл с eval/ckpt |
//! | [`data_loader`] | упаковка токенов, детерминированные эпохи, padding-маска, батчи в тензоры |
//! | [`recompute`] | какие сегменты forward терять из графа (gradient checkpointing) |
//! | [`checkpoint`] | атомарная запись, `cfg_hash`, retention, resume |
//! | [`history`] | append-only журнал истории шагов (`history.json`) |
//! | [`grpo`] | групповой rollout, относительный advantage, clipped objective, KL, награды |
//! | [`error`] | [`TrainError`] / [`Result`] |
//!
//! ## Контракт с `si-model`
//!
//! Тренер ничего не знает о внутренностях модели и вызывает только:
//!
//! ```text
//! SpatialIntel::init(&ModelConfig, &device)
//! model.forward_logits(Tensor<2, Int>, Option<Tensor<4>>, Option<usize>, &ModelConfig) -> Tensor<3>
//! ```
//!
//! Плюс `Module` (оптимизатор и чекпоинты). Бэкенда в типах нет: в Burn 0.22
//! autodiff включается на устройстве (`Device::autodiff()`), поэтому
//! [`Trainer`], [`data_loader::Batcher`] и [`Batch`] не-generic, а
//! [`trainer::Trainer::new`] требует `device.is_autodiff()`. Всё, что тренер
//! считает о модели (форму логитов, число токенов), проверяется и превращается
//! в [`TrainError::Model`], а не в панику.
//!
//! ## Чекпоинты (Burn 0.22)
//!
//! Файловых рекордеров в 0.22 нет: веса пишутся burnpack-ом
//! (`ModuleRecord::into_bytes`), состояние AdamW — `ModuleOptimizer::into_bytes`
//! (моменты `m`/`v` теперь сериализуемы, [TRAIN] §5.5), мета — JSON. Формат — версия 2
//! ([`CHECKPOINT_FORMAT_VERSION`]), расширения `.model.bpk` / `.opt.bpk`;
//! чекпоинты v1 (`.mpk`, без моментов) несовместимы. Атомарность (`write_atomic`)
//! остаётся за [`checkpoint`].
//!
//! ## Что здесь сознательно НЕ реализовано
//!
//! * **Токенизация и декодирование изображений** — это `si-data`. Тренер
//!   принимает [`data_loader::Document`] с уже готовыми токенами и `CHW f32`
//!   пикселями; иначе он бы тянул `tokenizers`, декодеры и ресайзеры, и
//!   подготовка данных стала бы неотделима от обучения.
//! * **Кастомные ядра** — это `si-kernels`/`si-model`. Здесь только вызов
//!   `forward_logits`.
//!
//! ## Ограничение оптимизатора
//!
//! `ModuleOptimizer` хранит состояние по `ParamId` и раскрывает ранг тензора
//! через `dispatch_rank!`, который поддерживает ранг ≤ 8 ([TRAIN] §3.1). Наши
//! веса — ранг ≤ 4, запас есть; если появится параметр ранга > 8, шаг
//! оптимизатора паникует.
//!
//! ## Воспроизводимость
//!
//! Вся случайность счётная: seed + номер шага → номер итерации цикла
//! (`derive_seed`), seed + эпоха → порядок документов, seed + (шаг, номер
//! сэмпла) → rollout. Внутреннее состояние ГПСЧ в чекпоинт не попадает и не
//! должно: два прогона с одним `RunConfig` дают побитово одинаковую
//! последовательность решений (при одинаковом порядке операций на бэкенде).

#![warn(missing_debug_implementations)]
#![deny(rustdoc::broken_intra_doc_links)]

pub mod checkpoint;
pub mod data_loader;
pub mod error;
pub mod grpo;
pub mod history;
// Chunked CE с суррогатным backward — R-T1 (`rust/docs/perf-plan.md` §2.1-b).
// По умолчанию выключена: включается фичей `ce_chunked` (плюс всегда собирается
// в тестовой сборке, чтобы критерий приёмки проверялся обычным
// `cargo test -p si-train`). Откат — не включать фичу.
#[cfg(any(test, feature = "ce_chunked"))]
pub mod loss_ce;
pub mod recompute;
pub mod skip_trend;
pub mod trainer;

pub use checkpoint::{
    BEST_MARKER_FILE, CHECKPOINT_FORMAT_VERSION, BestCheckpoint, Checkpoint, CheckpointManager,
    CheckpointMeta, CheckpointReadGuard, OptimizerState, PruneReport, cfg_hash,
};
pub use data_loader::{
    Batch, BatchPosition, BatchProvider, BatchSpec, Batcher, Document, ImageTensor, PackingMode,
    PackedSample, free_pad_token, pack_documents, read_flat_tokens,
};
pub use error::{MIN_LOOP_WARMUP, Result, TrainError};
pub use history::{
    AppendOutcome, HISTORY_FILE_NAME, HISTORY_MEMORY_TAIL, HistoryLog,
};
pub use grpo::{
    Completion, GrpoReport, GrpoTrainer, NumericReward, Reference, RewardBreakdown, RlTask,
    SamplingConfig, Sampler, SymbolicReward, SymbolicVerifier, VerifiableReward, advantages,
    clipped_objective, generate, kl_k3,
};
#[cfg(any(test, feature = "ce_chunked"))]
pub use loss_ce::{
    CE_CHUNK_TOKENS, ChunkedCe, ChunkedCeStats, chunked_cross_entropy,
    masked_cross_entropy_chunked, register_embedding_grad,
};
pub use recompute::{CoreRange, RecomputePlan, Segment, StepBoundaries};
pub use skip_trend::{SkipLevel, SkipTrend, SkipVerdict};
pub use trainer::{
    DEFAULT_EVAL_BATCHES, EvalStats, StepStats, TrainSummary, Trainer, align_targets,
    masked_cross_entropy, validate_run,
};
