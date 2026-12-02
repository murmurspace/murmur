//! Feed-forward блок.
//!
//! * `SwiGlu` — `down(silu(gate(x)) ⊙ up(x))` (стандарт для компактных моделей);
//! * `Gelu` — `down(gelu(up(x)))` для сверки с простыми baseline-ами.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;

use crate::nn::mlp_sealed::Kind;

/// SwiGLU / GELU MLP.
#[derive(Module, Debug)]
pub struct SwiGlu<B: Backend> {
    /// Проекция «вверх» в ворота.
    pub gate: Option<Linear<B>>,
    /// Проекция «вверх» для значений.
    pub up: Linear<B>,
    /// Проекция «вниз».
    pub down: Linear<B>,
}

impl<B: Backend> SwiGlu<B> {
    /// Создание блока по конфигурации `si_core::config::MlpConfig`.
    pub fn new(cfg: &si_core::config::MlpConfig, d_model: usize, device: &B::Device) -> Self {
        let hidden = cfg.hidden;
        let kind = match cfg.kind {
            si_core::config::MlpKind::SwiGlu => Kind::SwiGlu,
            si_core::config::MlpKind::Gelu => Kind::Gelu,
        };
        let mk = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out)
                .with_bias(false)
                .init(device)
        };
        match kind {
            Kind::SwiGlu => Self {
                gate: Some(mk(d_model, hidden)),
                up: mk(d_model, hidden),
                down: mk(hidden, d_model),
            },
            Kind::Gelu => Self {
                gate: None,
                up: mk(d_model, hidden),
                down: mk(hidden, d_model),
            },
        }
    }

    /// Прямой проход: `[B, S, D] → [B, S, D]`.
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        match &self.gate {
            Some(gate) => {
                let g = burn::tensor::activation::silu(gate.forward(x.clone()));
                self.down.forward(g * self.up.forward(x))
            }
            None => {
                let u = burn::tensor::activation::gelu(self.up.forward(x));
                self.down.forward(u)
            }
        }
    }
}

mod mlp_sealed {
    //! Внутренний enum, чтобы явно перечислить поддерживаемые схемы
    //! (и не тащить в публичный API ничего лишнего).

    /// Схема feed-forward.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Kind {
        /// SwiGLU (три матрицы).
        SwiGlu,
        /// GELU (две матрицы).
        Gelu,
    }
}

// Примечание по инициализации: `LinearConfig::init` применяет дефолтную
// схему Burn (равномерное/нормальное по типу слоя) — достаточно для
// исследовательского прототипа. Точное совпадение с внешним чекпоинтом
// достигается загрузкой весов, а не инициализацией.
