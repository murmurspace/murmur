//! Ошибки обучения.
//!
//! Принцип: любая ситуация, в которой тренер не может гарантировать
//! воспроизводимость шага (битый чекпоинт, `NaN` в лоссе, исчерпанный источник
//! данных, нарушенный контракт модели), — это **ошибка**, а не предупреждение.
//! Молчаливое продолжение обучения делает абляции (SPEC §11) недействительными.
//!
//! `thiserror` используется намеренно: вызывающий код (`si-cli`) печатает
//! `Display`, а тесты и отладка читают вариант через `matches!`.

use si_core::CoreError;

/// Результат операций тренера.
pub type Result<T> = std::result::Result<T, TrainError>;

/// Минимальный warmup для loop-модели (THEORY §2).
///
/// При меньшем warmup exit-gate схлопывается: LM-loss этого не показывает,
/// видно только по распределению числа итераций. Поэтому нарушение —
/// конфигурационная ошибка, а не предупреждение.
pub const MIN_LOOP_WARMUP: usize = 1_000;

/// Ошибка обучения / RL / чекпоинтов.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TrainError {
    /// Некорректная или противоречивая конфигурация запуска.
    #[error("некорректная конфигурация: {0}")]
    Config(String),

    /// Loop-модель запущена без обязательного warmup (THEORY §2).
    #[error(
        "loop-модель требует warmup_steps >= 1000 (THEORY §2), получено {got}; \
         иначе exit-gate схлопывается и абляция недействительна"
    )]
    LoopWarmup {
        /// Фактическое значение `TrainConfig::warmup_steps`.
        got: usize,
    },

    /// Ошибка эталонного ядра (`si-core`) — размерности, конфигурация, NaN.
    #[error("ядро: {0}")]
    Core(#[from] CoreError),

    /// Ошибка ввода-вывода (данные, чекпоинты).
    #[error("ввод-вывод: {0}")]
    Io(#[from] std::io::Error),

    /// Ошибка сериализации метаданных (конфиг, мета чекпоинта).
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    /// Нарушение формата данных (поток токенов, изображения, паддинг).
    #[error("данные: {0}")]
    Data(String),

    /// Нарушен контракт модели `si-model` (форма логитов, `None` вместо модели).
    #[error("контракт модели нарушен: {0}")]
    Model(String),

    /// Нефинитное значение в критическом месте шага.
    #[error("нефинитное значение «{what}» на шаге {step}")]
    NonFinite {
        /// Номер шага (0-based).
        step: usize,
        /// Что именно оказалось нефинитным (`loss`, `grad_norm`, ...).
        what: &'static str,
    },

    /// Не удалось прочитать скаляр лосса с устройства (исполнение ядра).
    ///
    /// Отдельный вариант, а не `NonFinite`, намеренно: `NaN` в лоссе — это
    /// **математика** (inf/NaN в активациях, выброс в батче, схлопнувшийся гейт),
    /// её лечат данными и расписанием. Ошибка исполнения — это **железо/драйвер**
    /// (не собрался JIT-кернел, OOM при чтении буфера, потеря контекста CUDA), её
    /// лечат перезапуском и памятью. Пока оба случая выглядели как `NaN`, тренер
    /// честно пропускал шаг и шёл дальше — то есть падение устройства выглядело
    /// как «нестабильный лосс» (наблюдение ночи #1).
    #[error("чтение скаляра «{what}» не удалось (исполнение ядра): {details}")]
    Kernel {
        /// Что читали: `loss`, `val_loss`, `exit_entropy`, ...
        what: &'static str,
        /// Текст ошибки устройства/рантайма.
        details: String,
    },

    /// Ошибка работы с чекпоинтами (запись, чтение, отсутствие).
    #[error("чекпоинт: {0}")]
    Checkpoint(String),
    /// `cfg_hash` загруженного чекпоинта не совпал с текущей конфигурацией.
    #[error(
        "cfg_hash не совпал: в чекпоинте {expected}, в конфигурации {got}; \
         resume на другой архитектуре/данных запрещён"
    )]
    CfgHashMismatch {
        /// Хэш из метаданных чекпоинта.
        expected: String,
        /// Хэш текущего `RunConfig`.
        got: String,
    },

    /// Ошибка RL-цикла (GRPO): группа, награды, формат сэмплов.
    #[error("RL: {0}")]
    Rl(String),

    /// Ошибка оценки (eval-батч-провайдер, валидационный корпус).
    #[error("оценка: {0}")]
    Eval(String),
}

impl TrainError {
    /// Короткий машинный код для логов и метрик (без форматирования сообщения).
    pub fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config",
            Self::LoopWarmup { .. } => "loop_warmup",
            Self::Core(_) => "core",
            Self::Io(_) => "io",
            Self::Json(_) => "json",
            Self::Data(_) => "data",
            Self::Model(_) => "model",
            Self::NonFinite { .. } => "non_finite",
            Self::Kernel { .. } => "kernel",
            Self::Checkpoint(_) => "checkpoint",
            Self::CfgHashMismatch { .. } => "cfg_hash_mismatch",
            Self::Rl(_) => "rl",
            Self::Eval(_) => "eval",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable() {
        assert_eq!(TrainError::Config("x".into()).code(), "config");
        assert_eq!(TrainError::LoopWarmup { got: 10 }.code(), "loop_warmup");
        assert_eq!(
            TrainError::Kernel {
                what: "loss",
                details: "cuda: device lost".into()
            }
            .code(),
            "kernel"
        );
    }

    /// Ошибка исполнения ядра обязана быть **отличима** от математического `NaN`
    /// в лоссе: у них разные причины и разные действия (перезапуск/память против
    /// данных и расписания).
    #[test]
    fn kernel_error_is_distinguishable_from_nonfinite_loss() {
        let kernel = TrainError::Kernel {
            what: "loss",
            details: "JIT compile failed".into(),
        };
        let nan = TrainError::NonFinite {
            step: 7,
            what: "loss",
        };
        assert_ne!(kernel.code(), nan.code());
        let msg = kernel.to_string();
        assert!(msg.contains("loss"), "в сообщении нет what: {msg}");
        assert!(
            msg.contains("JIT compile failed"),
            "в сообщении нет причины: {msg}"
        );
        // Текст «NaN-лосс» не должен подменять причину ошибки устройства.
        assert!(
            !msg.contains("нефинитное"),
            "сообщения не должны сливаться: {msg}"
        );
    }

    #[test]
    fn warmup_message_mentions_theory() {
        let msg = TrainError::LoopWarmup { got: 10 }.to_string();
        assert!(msg.contains("1000"));
        assert!(msg.contains("THEORY"));
    }
}
