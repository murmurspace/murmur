//! Ошибки модельного слоя.
//!
//! Внутри `forward` ошибки не возвращаются (Burn-стиль: граф строится
//! безусловно, инварианты проверяются `assert!` с осмысленным сообщением).
//! `ModelError` — для операций, которые *могут* не получиться: загрузка
//! весов SigLIP-2, разбор конфигурации, несовпадение формы при resume.

/// Ошибка сборки/загрузки модели.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// Некорректный идентификатор или формат внешнего чекпоинта.
    #[error("invalid checkpoint: {0}")]
    Checkpoint(String),

    /// Не удалось загрузить визуальный энкодер.
    #[error("vision encoder load failed: {0}")]
    Vision(String),

    /// Несовпадение конфигурации при resume (нельзя продолжать обучение).
    #[error("config mismatch on resume: {0}")]
    ConfigMismatch(String),

    /// Ошибка эталонной проверки (`debug-reference`).
    #[error("reference check failed: {0}")]
    Reference(String),
}

/// Результат операций загрузки/сборки.
pub type Result<T> = std::result::Result<T, ModelError>;
