//! Ошибки оценки.
//!
//! Здесь важен один принцип: **отсутствие данных — это ошибка, а не ноль.**
//! Бенчмарк, который не загрузился, не должен попадать в отчёт как «0% accuracy»:
//! такой отчёт потом невозможно отличить от честной неудачи модели, и все
//! сравнения конфигураций (SPEC §11) становятся недействительными.

/// Результат операций оценки.
pub type Result<T> = std::result::Result<T, EvalError>;

/// Ошибка оценки.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EvalError {
    /// Нарушение контракта (формы, длины, невалидный JSON-элемент).
    #[error("контракт: {0}")]
    Contract(String),

    /// Датасет бенчмарка не подготовлен локально.
    #[error(
        "датасет «{benchmark}» недоступен по пути {path}; {hint}"
    )]
    DatasetUnavailable {
        /// Имя бенчмарка.
        benchmark: String,
        /// Ожидаемый путь.
        path: String,
        /// Что делать (какой пайплайн/лицензия).
        hint: String,
    },

    /// Ошибка ввода-вывода (отчёт, датасет).
    #[error("ввод-вывод: {0}")]
    Io(#[from] std::io::Error),

    /// Ошибка сериализации/десериализации.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    /// Модель нарушила контракт вывода.
    #[error("модель: {0}")]
    Model(String),
}

impl EvalError {
    /// Короткий машинный код для логов.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Contract(_) => "contract",
            Self::DatasetUnavailable { .. } => "dataset_unavailable",
            Self::Io(_) => "io",
            Self::Json(_) => "json",
            Self::Model(_) => "model",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_error_message_is_actionable() {
        let err = EvalError::DatasetUnavailable {
            benchmark: "clevr".into(),
            path: "/data/clevr.jsonl".into(),
            hint: "CC BY 4.0".into(),
        };
        let msg = err.to_string();
        assert!(msg.contains("clevr"));
        assert!(msg.contains("/data/clevr.jsonl"));
        assert!(msg.contains("CC BY 4.0"));
        assert_eq!(err.code(), "dataset_unavailable");
    }
}
