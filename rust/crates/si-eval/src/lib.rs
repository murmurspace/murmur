//! # si-eval — оценка SPATIAL INTELLIGENCE
//!
//! Крейт отвечает за числа, по которым сравниваются конфигурации A–I
//! (SPEC §4, §11) и конкуренты (SPEC §5): accuracy по категориям, perplexity,
//! калибровка, эффективность (токены/с, пиковая память, FLOPs, MFU), реестр
//! пространственных бенчмарков SPEC §12.
//!
//! ## Состав
//!
//! | Модуль | Ответственность |
//! |---|---|
//! | [`metrics`] | accuracy/perplexity/ECE/FLOPs/эффективность, [`metrics::MemoryProbe`] |
//! | [`harness`] | [`harness::Benchmark`], [`harness::Predictor`], реестр 7 бенчмарков, [`harness::Report`] |
//! | [`error`] | [`EvalError`] / [`Result`] |
//!
//! ## Зависимости
//!
//! `si-core` (конфигурация), `si-model` (адаптер «модель → `Predictor`»),
//! `burn`. **`si-train` здесь не подключается**: оценка не должна тянуть
//! тренер и его состояние — отчёт по чекпоинту обязан строиться независимо от
//! того, тем же бинарём его обучали или нет.
//!
//! ## Чего здесь нет
//!
//! * **Скачивания данных.** Реестр содержит метаданные (число элементов,
//!   лицензия, источник). Загрузка — ручная/`si-data`, потому что лицензии
//!   разные (CLEVR — CC BY 4.0, MathSpatial — CC BY-NC-SA 4.0, SPEC §16.9) и
//!   потому что сеть в оценке ломает воспроизводимость.
//! * **Токенизатора.** Текст ↔ токены приходит через [`harness::Tokenizer`].
//! * **Профайлера.** Пиковая память измеряется через [`metrics::MemoryProbe`];
//!   если измерения нет, в отчёте будет `null`, а не ноль.

#![warn(missing_debug_implementations)]
#![deny(rustdoc::broken_intra_doc_links)]

pub mod error;
pub mod harness;
pub mod metrics;

pub use error::{EvalError, Result};
pub use harness::{
    AnswerFormat, Benchmark, BenchmarkMeta, BenchmarkOutcome, BenchItem, ImageRef,
    LoadedBenchmark, Modality, Prediction, Predictor, REGISTRY, Report, SpatialPredictor, Tokenizer,
    build_report, evaluate_all, find, load_benchmark, registry,
};
pub use metrics::{
    Category, CategoryStats, EceBin, EceReport, Efficiency, FlopsBreakdown, MemoryProbe,
    NoMemoryProbe, ParamBreakdown, RTX_4060TI_BF16_PEAK_FLOPS, accuracy, aggregate_categories,
    estimate_flops, expected_calibration_error, overall_stats, param_count, perplexity,
    perplexity_weighted,
};
