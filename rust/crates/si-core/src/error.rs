//! Ошибки эталонного ядра.
//!
//! В `si-core` ошибки — это почти всегда нарушение контракта размерностей
//! (в Lean такие ситуации исключены типами: `Step dK dV`, `Matrix dK dV`).
//! Поэтому сообщения должны содержать `context` — имя функции, чтобы ошибку
//! было видно сразу в трейсе.

/// Результат операций ядра.
pub type Result<T> = std::result::Result<T, CoreError>;

/// Ошибка контракта эталонного ядра.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CoreError {
    /// Несовпадение ожидаемой и фактической размерности.
    #[error("dimension mismatch in {context}: expected {expected}, got {got}")]
    Dim {
        /// Имя места, где произошла проверка (функция или её аргумент).
        context: &'static str,
        expected: usize,
        got: usize,
    },

    /// Матрица должна быть квадратной (например, для `chunkT`).
    #[error("non-square matrix in {context}: {rows}x{cols}")]
    NotSquare {
        context: &'static str,
        rows: usize,
        cols: usize,
    },

    /// Плоский буфер не соответствует объявленным размерам.
    #[error("buffer length {got} does not match {rows}x{cols} in {context}")]
    BufferLen {
        context: &'static str,
        rows: usize,
        cols: usize,
        got: usize,
    },

    /// Некорректная конфигурация (проверяется в `config::validate`).
    #[error("invalid configuration: {0}")]
    Config(String),

    /// Численная катастрофа: `inf`/`NaN` в промежуточном результате.
    #[error("non-finite value in {context}: {detail}")]
    NonFinite {
        context: &'static str,
        detail: String,
    },
}
