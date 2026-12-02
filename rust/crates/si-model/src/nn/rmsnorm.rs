//! RMSNorm с поддержкой AdaLN-модуляции (Loop Conditioning).
//!
//! Зачем своя нормализация, если в Burn есть `nn::RmsNorm`: итерация recurrent
//! loop должна модулировать **каждую** нормировку блока (`scale`, `shift`),
//! иначе один и тот же блок не сможет выполнять разные функции на разных
//! итерациях (SPEC §3.5, `LoopConfig::conditioning = AdaLn`).
//!
//! Математика:
//! ```text
//! RMSNorm(x) = x / sqrt(mean(x²) + eps) · γ
//! AdaLN(x)   = RMSNorm(x) · (1 + α) + β      (α, β — из эмбеддинга итерации)
//! ```

use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::prelude::*;

/// Модуляция нормализации: `(α, β)` формы `[batch, 1, d]`.
#[derive(Debug, Clone)]
pub struct Modulation<B: Backend> {
    /// Прибавка к масштабу (инициализируется нулём ⇒ нормализация как обычно).
    pub scale: Tensor<B, 3>,
    /// Сдвиг.
    pub shift: Tensor<B, 3>,
}

impl<B: Backend> Modulation<B> {
    /// Нейтральная модуляция для `batch` примеров ширины `d`.
    pub fn zero(batch: usize, d: usize, device: &B::Device) -> Self {
        Self {
            scale: Tensor::zeros([batch, 1, d], device),
            shift: Tensor::zeros([batch, 1, d], device),
        }
    }
}

/// RMSNorm с обучаемым `γ` и опциональной AdaLN-модуляцией.
#[derive(Module, Debug)]
pub struct ModulatedRmsNorm<B: Backend> {
    /// `γ` — масштаб после нормировки.
    pub weight: Param<Tensor<B, 1>>,
    /// `eps` внутри корня.
    pub eps: f64,
}

impl<B: Backend> ModulatedRmsNorm<B> {
    /// Нормализация с единичным `γ`.
    pub fn new(d_model: usize, eps: f64, device: &B::Device) -> Self {
        Self {
            weight: Initializer::One.init([d_model], device),
            eps,
        }
    }

    /// Прямой проход.
    ///
    /// `x : [batch, seq, d]`; `modulation` (если задана) должна иметь
    /// `[batch, 1, d]` и транслируется по оси seq.
    pub fn forward(&self, x: Tensor<B, 3>, modulation: Option<Modulation<B>>) -> Tensor<B, 3> {
        let d = x.dims()[2];
        // mean(x²) по последней оси, в f32
        let ms = x.clone().float().powf_scalar(2.0).mean_dim(2); // [B, S, 1]
        let denom = (ms + self.eps).sqrt();
        let normed = x / denom;

        let gamma = self.weight.val().reshape([1, 1, d]);
        let normed = normed * gamma;

        match modulation {
            None => normed,
            Some(m) => {
                // scale — прибавка к единице (init = 0 ⇒ поведение RMSNorm)
                let one = Tensor::ones([1, 1, d], &normed.device());
                normed * (one + m.scale) + m.shift
            }
        }
    }

    /// Нормировка без `γ` — нужна GRN-v3 в DCA (`G_t` в arXiv:2502.06785).
    pub fn forward_unit_gamma(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let ms = x.clone().powf_scalar(2.0).mean_dim(2);
        x / (ms + self.eps).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type B = NdArray;

    #[test]
    fn unit_gamma_preserves_scale_invariance() {
        let device = Default::default();
        let n: ModulatedRmsNorm<B> = ModulatedRmsNorm::new(4, 1e-6, &device);
        let x = Tensor::<B, 3>::ones([1, 2, 4], &device) * 5.0;
        let y = n.forward_unit_gamma(x.clone());
        // RMS нормирует масштаб: 5·1 / sqrt(25+eps) ≈ 1
        let v: f32 = y.mean().into_scalar().elem();
        assert!((v - 1.0).abs() < 1e-3, "{v}");
    }
}
