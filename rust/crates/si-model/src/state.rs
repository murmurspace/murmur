//! Состояние модели для инференса (декодирование токен за токеном).
//!
//! ## Почему state GDN-2 — обязательная часть архитектуры
//!
//! Рекуррентный путь хранит **сжатую** историю: `[dK × dV]` на голову вместо
//! KV-кэша длины последовательности. Это и есть причина, по которой GDN-2
//! дёшев на длинном контексте (SPEC §3.1). Но это же означает, что state — не
//! «семантическая память», а математически определённое состояние
//! обработки последовательности (см. THEORY §2 и `StateBounds.state_bound`:
//! при `ρ < 1` норма выхода ограничена).
//!
//! ## Точность
//!
//! `ssm` держится в f32 независимо от типа устройства: это требование из
//! THEORY §2. В Burn 0.22 дефолтный dtype берётся из `DeviceSettings`
//! ([CORE] §2.2), поэтому f32 задаётся **явно** — `(&device, DType::F32)`
//! (решение D7 плана миграции). Так state остаётся f32 и на bf16-устройстве.

use burn::prelude::*;
use burn::tensor::DType;

use si_core::config::{Gdn2Config, ModelConfig};

/// Состояние одного GDN-2-слоя.
#[derive(Debug, Clone)]
pub struct Gdn2State {
    /// Рекуррентное состояние `[B, H, dK, dV]` (f32).
    pub ssm: Tensor<4>,
    /// Кэш входов короткой свёртки на q: `[B, k−1, D_q]` (раскладка та же, что
    /// у последовательности в `CausalConv::step`).
    pub conv_q: Tensor<3>,
    /// Кэш входов короткой свёртки на k: `[B, k−1, D_k]`.
    pub conv_k: Tensor<3>,
    /// Кэш входов короткой свёртки на v: `[B, k−1, D_v]`.
    pub conv_v: Tensor<3>,
}

impl Gdn2State {
    /// Нулевое состояние для `batch` примеров.
    ///
    /// Все тензоры создаются с **явным** `DType::F32` (D7): state GDN-2 обязан
    /// быть f32 независимо от `DeviceSettings` (THEORY §2).
    pub fn zeros(cfg: &Gdn2Config, batch: usize, device: &Device) -> Self {
        let (h, dk, dv) = (cfg.n_heads, cfg.head_k_dim, cfg.head_v_dim);
        let hist = cfg.conv_kernel.saturating_sub(1);
        Self {
            ssm: Tensor::zeros([batch, h, dk, dv], (device, DType::F32)),
            conv_q: Tensor::zeros([batch, hist, h * dk], (device, DType::F32)),
            conv_k: Tensor::zeros([batch, hist, h * dk], (device, DType::F32)),
            conv_v: Tensor::zeros([batch, hist, h * dv], (device, DType::F32)),
        }
    }

    /// Число скалярных элементов состояния.
    pub fn n_elements(&self) -> usize {
        fn prod3(d: [usize; 3]) -> usize {
            d[0] * d[1] * d[2]
        }
        let ssm = self.ssm.dims();
        prod3([ssm[1], ssm[2], ssm[3]])
            + prod3(self.conv_q.dims())
            + prod3(self.conv_k.dims())
            + prod3(self.conv_v.dims())
    }
}

/// KV-кэш слоя full attention (гибридный слой 3:1).
#[derive(Debug, Clone)]
pub struct KvCache {
    /// Ключи `[B, H_kv, max_seq, head_dim]`.
    pub k: Tensor<4>,
    /// Значения `[B, H_kv, max_seq, head_dim]`.
    pub v: Tensor<4>,
    /// Заполнено позиций.
    pub len: usize,
}

impl KvCache {
    /// Пустой кэш на `max_seq` позиций.
    ///
    /// dtype не фиксируется: кэш должен совпадать по dtype с `k`/`v`, которые
    /// приходят из attention-слоя, иначе `slice_assign` в [`KvCache::push`]
    /// развалится в рантайме.
    pub fn empty(
        batch: usize,
        n_kv_heads: usize,
        max_seq: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        Self {
            k: Tensor::zeros([batch, n_kv_heads, max_seq, head_dim], device),
            v: Tensor::zeros([batch, n_kv_heads, max_seq, head_dim], device),
            len: 0,
        }
    }

    /// Записать позицию `len` (in-place обновление через `slice_assign`).
    pub fn push(&mut self, k: Tensor<4>, v: Tensor<4>) {
        let pos = self.len;
        self.k = self.k.clone().slice_assign(
            [
                0..self.k.dims()[0],
                0..self.k.dims()[1],
                pos..pos + 1,
                0..self.k.dims()[3],
            ],
            k,
        );
        self.v = self.v.clone().slice_assign(
            [
                0..self.v.dims()[0],
                0..self.v.dims()[1],
                pos..pos + 1,
                0..self.v.dims()[3],
            ],
            v,
        );
        self.len += 1;
    }
}

/// Состояние слоя.
///
/// Варианты различаются по размеру (GDN-2-состояние крупнее KV-кэша). Это не
/// проблема: `Tensor` — дешёвый handle, боксить его (`Box<Gdn2State>`) значило бы
/// добавить аллокацию на каждом шаге декода ради выигрыша в размере enum.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum LayerState {
    /// GDN-2-слой.
    Gdn2(Gdn2State),
    /// Full attention слой.
    Attention(KvCache),
}

/// Состояние всей модели.
#[derive(Debug, Clone)]
pub struct ModelState {
    /// По слою на физический блок.
    pub layers: Vec<LayerState>,
    /// Позиция следующего токена (для RoPE и масок).
    pub pos: usize,
    /// Общий (разделяемый между итерациями loop) KV-кэш, если
    /// `LoopConfig::share_kv_cache`.
    pub shared_kv: Option<KvCache>,
}

impl ModelState {
    /// Создание состояния под конфигурацию модели.
    ///
    /// Для гибрида 3:1 KV-кэш нужен только слоям `full_attention`, а для
    /// remainder — GDN-2-state, размер которого **не зависит** от длины
    /// контекста (это и есть выигрыш линейного внимания).
    pub fn new(cfg: &ModelConfig, batch: usize, device: &Device) -> Self {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            if cfg.is_full_attention(i) {
                layers.push(LayerState::Attention(KvCache::empty(
                    batch,
                    cfg.n_kv_heads,
                    cfg.max_seq_len,
                    cfg.head_dim,
                    device,
                )));
            } else {
                layers.push(LayerState::Gdn2(Gdn2State::zeros(&cfg.gdn, batch, device)));
            }
        }
        // KV-кэш, разделяемый между итерациями loop: нужен только если в модели
        // есть full attention и включено `share_kv_cache` (экономия ~50% памяти
        // на итерацию, THEORY §2).
        let shared_kv = if cfg.rec.share_kv_cache && cfg.full_attention_interval != 0 {
            Some(KvCache::empty(
                batch,
                cfg.n_kv_heads,
                cfg.max_seq_len,
                cfg.head_dim,
                device,
            ))
        } else {
            None
        };
        Self {
            layers,
            pos: 0,
            shared_kv,
        }
    }

    /// Суммарный объём состояния в скалярных элементах — для отчёта о памяти.
    pub fn n_elements(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Gdn2(s) => s.n_elements(),
                LayerState::Attention(c) => c.len * c.k.dims()[1] * c.k.dims()[3] * 2,
            })
            .sum()
    }
}
