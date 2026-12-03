//! Короткая причинная depthwise-свёртка (FLA: `k = 4`, активация SiLU).
//!
//! Зачем она вообще нужна: линейное внимание (GDN-2) не имеет локального
//! смешивания соседних токенов, а пространственные вопросы требуют
//! сопоставления «этот объект — этот объект рядом». Свёртка даёт дешёвый
//! локальный контекст до записи в state (THEORY §2).
//!
//! Реализация — явная причинная свёртка (`left pad k−1`), без `Conv1d` и его
//! padding-конфигураций: так поведение одинаково на всех бэкендах и очевидно
//! проверяемо против `si_core`.

use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::prelude::*;
use burn::tensor::activation;

/// Depthwise причинная свёртка + SiLU.
#[derive(Module, Debug)]
pub struct CausalConv {
    /// Вес `[channels, 1, kernel]`.
    pub weight: Param<Tensor<3>>,
    /// Размер ядра.
    pub kernel: usize,
}

impl CausalConv {
    /// Создание слоя.
    pub fn new(channels: usize, kernel: usize, device: &Device) -> Self {
        // Инициализация: единичный вес на последнем лаге ⇒ на старте свёртка
        // близка к тождественной (важно для стабильности первых шагов).
        let mut data = vec![0.0f32; channels * kernel];
        for c in 0..channels {
            data[c * kernel + (kernel - 1)] = 1.0;
        }
        let w = Tensor::<3>::from_data(TensorData::new(data, [channels, 1, kernel]), device);
        Self {
            weight: Param::from_tensor(w),
            kernel,
        }
    }

    /// Сколько прошлых входов нужно держать в кэше.
    pub fn cache_len(&self) -> usize {
        self.kernel.saturating_sub(1)
    }

    /// Прямой проход по всей последовательности: `[B, S, C] → [B, S, C]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, s, c] = x.dims();
        let k = self.kernel;
        assert_eq!(
            k,
            self.weight.val().dims()[2],
            "CausalConv: kernel mismatch"
        );
        let device = x.device();
        // Нули создаются в dtype входа, а не из `DeviceSettings` ([CORE] §2.2):
        // свёртка — активация, её dtype обязан совпасть с dtype входа, иначе
        // `cat`/сложение разъедутся по dtype. D7 (f32 для state/decay) касается
        // состояния, а не активаций.
        let dtype = x.dtype();

        // left pad k−1 нулями
        let pad = Tensor::zeros([b, k.saturating_sub(1), c], (&device, dtype));
        let xp = Tensor::cat(vec![pad, x], 1); // [B, S+k−1, C]

        let mut acc = Tensor::zeros([b, s, c], (&device, dtype));
        for j in 0..k {
            let wj = self.weight.val().narrow(2, j, 1).reshape([1, 1, c]);
            let window = xp.clone().narrow(1, j, s);
            acc = acc + window * wj;
        }
        activation::silu(acc)
    }

    /// Один шаг декодирования: `x : [B, 1, C]`, `cache : [B, k−1, C]`.
    pub fn step(&self, x: Tensor<3>, cache: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let [b, s, c] = x.dims();
        assert_eq!(s, 1, "CausalConv::step expects a single position");
        let k = self.kernel;
        let hist = self.cache_len();
        let device = x.device();
        let dtype = x.dtype();

        let cache = if hist == 0 {
            Tensor::zeros([b, 0, c], (&device, dtype))
        } else {
            cache
        };
        // Кэш мог быть создан в f32 (`Gdn2State::zeros`: state по THEORY §2
        // держится в f32), а активации прийти в bf16. Свёртка — активация, её
        // кэш обязан совпадать по dtype со входом, иначе `cat` развалится.
        // При совпадении dtype `cast` — no-op (не копирует).
        let cache = if cache.dtype() == dtype {
            cache
        } else {
            cache.cast(dtype)
        };
        assert_eq!(cache.dims(), [b, hist, c], "CausalConv::step cache shape");

        let window = Tensor::cat(vec![cache, x], 1); // [B, k, C]
        let mut acc = Tensor::zeros([b, 1, c], (&device, dtype));
        for j in 0..k {
            let wj = self.weight.val().narrow(2, j, 1).reshape([1, 1, c]);
            let slot = window.clone().narrow(1, j, 1);
            acc = acc + slot * wj;
        }

        // новый кэш: последние k−1 входов
        let new_cache = if hist == 0 {
            Tensor::zeros([b, 0, c], (&device, dtype))
        } else {
            window.narrow(1, 1, hist)
        };
        (activation::silu(acc), new_cache)
    }
}

/// Проверка, что `Initializer` доступен в зависимостях этого модуля
/// (используется для документации схемы инициализации весов).
#[allow(dead_code)]
fn _initializer_marker() -> Initializer {
    Initializer::Ones
}
