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
//! | [`checkpoint`] | атомарная запись, `cfg_hash`, resume |
//! | [`grpo`] | групповой rollout, относительный advantage, clipped objective, KL, награды |
//! | [`error`] | [`TrainError`] / [`Result`] |
//!
//! ## Контракт с `si-model`
//!
//! Тренер ничего не знает о внутренностях модели и вызывает только:
//!
//! ```text
//! SpatialIntel::init(&ModelConfig, &device)
//! model.forward_logits(Tensor<B,2,Int>, Option<Tensor<B,4>>, Option<usize>, &ModelConfig) -> Tensor<B,3>
//! ```
//!
//! Плюс `Module`/`AutodiffModule` (оптимизатор) и `Record` (чекпоинты).
//! Требование `SpatialIntel<B>: Record` вынесено в `where`-условия методов
//! [`checkpoint`]; если `Record` не выводится вместе с `Module`, его нужно
//! добавить в `#[derive(..)]` модели в `si-model` — это единственная точка
//! связи с крейтом модели за пределами `forward_logits`. Всё, что тренер считает о модели (форму логитов, число токенов),
//! проверяется и превращается в [`TrainError::Model`], а не в панику.
//!
//! ## Что здесь сознательно НЕ реализовано
//!
//! * **Токенизация и декодирование изображений** — это `si-data`. Тренер
//!   принимает [`data_loader::Document`] с уже готовыми токенами и `CHW f32`
//!   пикселями; иначе он бы тянул `tokenizers`, декодеры и ресайзеры, и
//!   подготовка данных стала бы неотделима от обучения.
//! * **Кастомные ядра** — это `si-kernels`/`si-model`. Здесь только вызов
//!   `forward_logits`.
//! * **Состояние AdamW** — Burn 0.20 не сериализует моменты оптимизатора;
//!   ограничение зафиксировано в [`checkpoint`] и логируется при resume.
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
pub mod recompute;
pub mod trainer;

pub use checkpoint::{
    CHECKPOINT_FORMAT_VERSION, Checkpoint, CheckpointManager, CheckpointMeta, OptimizerState,
    cfg_hash,
};
pub use data_loader::{
    Batch, BatchProvider, BatchSpec, Batcher, Document, ImageTensor, PackingMode, PackedSample,
    pack_documents, read_flat_tokens,
};
pub use error::{MIN_LOOP_WARMUP, Result, TrainError};
pub use grpo::{
    Completion, GrpoReport, GrpoTrainer, NumericReward, Reference, RewardBreakdown, RlTask,
    SamplingConfig, Sampler, SymbolicReward, SymbolicVerifier, VerifiableReward, advantages,
    clipped_objective, generate, kl_k3,
};
pub use recompute::{CoreRange, RecomputePlan, Segment, StepBoundaries};
pub use trainer::{
    DEFAULT_EVAL_BATCHES, EvalStats, StepStats, TrainSummary, Trainer, align_targets,
    masked_cross_entropy, validate_run,
};
