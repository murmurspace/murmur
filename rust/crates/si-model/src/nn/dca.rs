//! DeepCrossAttention (DCA) — динамическая маршрутизация по глубине сети.
//!
//! Источник: arXiv:2502.06785 (ICML), блог Google Research 23.11.2026.
//! Обычное внимание работает с отношениями **между токенами**; DCA работает с
//! представлениями **между слоями**: модель сама выбирает, какие слои ей нужны
//! для текущего токена.
//!
//! ## Схема (реализация в проекте)
//!
//! 1. **GRN-v3** ([`ModulatedGrn`]) оценивает релевантность каждого слоя истории
//!    для текущего скрытого состояния → логиты маршрутизации `r_l` (скаляр на
//!    токен на слой).
//! 2. **Depth-wise cross-attention**: `Q` из текущего `h`, `K_l/V_l` — из выходов
//!    слоёв истории; логиты внимания складываются с `r_l` как prior:
//!    `attn = softmax(q·k_l/√d + r_l)`.
//! 3. Выход проходит через **нулевой** `out`-проектор, поэтому при инициализации
//!    `DCA(h) = h` — тождественная вставка (это и есть смысл Lean-теоремы
//!    `dca_init_identity`, T4.1: новый механизм не ломает обученный baseline).
//!
//! ## Ограничения (реализованы как конфигурация, не как обещание)
//!
//! * `max_history` — ограниченная история вместо полной;
//! * `k_first`/`k_last` — k-DCA (только первые/последние `k` слоёв);
//! * стоимость памяти растёт линейно по числу слоёв в истории (SPEC §3.2:
//!   Google сообщает о росте требований к пропускной способности памяти).

use burn::module::{Module, Param};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation;

use si_core::config::DcaConfig;

/// GRN-v3: гейт-нормировка, дающая скалярную релевантность слоя.
///
/// `w̄ = ReLU(W x)`, `g = Σ_i LayerNorm(x)_i · γ_i · (b_i + w̄_i)`.
/// Инициализация `b = 1`, `W = 0` даёт `g` максимально нейтральным — так
/// сохраняется ретрофит-совместимость с residual-стеком (DCA §init).
#[derive(Module, Debug)]
pub struct ModulatedGrn<B: Backend> {
    /// `W` — линейный слой гейта.
    pub w: Linear<B>,
    /// `b` — bias гейта (init = 1).
    pub b: Param<Tensor<B, 1>>,
    /// `γ` — поканальный масштаб (init = 1).
    pub gamma: Param<Tensor<B, 1>>,
}

impl<B: Backend> ModulatedGrn<B> {
    /// Создание GRN для ширины `d_model`.
    pub fn new(d_model: usize, device: &B::Device) -> Self {
        Self {
            w: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
            b: Param::from_tensor(Tensor::ones([d_model], device)),
            gamma: Param::from_tensor(Tensor::ones([d_model], device)),
        }
    }

    /// `[B, S, D] → [B, S]` — релевантность слоя на каждый токен.
    pub fn forward(&self, x: Tensor<B, 3>, eps: f64) -> Tensor<B, 2> {
        let [b, s, d] = x.dims();
        let wx = activation::relu(self.w.forward(x.clone())); // [B,S,D]
        let mean = x.clone().mean_dim(2);
        let var = (x.clone() - mean.clone()).powf_scalar(2.0).mean_dim(2);
        let normed = (x - mean) / (var + eps).sqrt(); // LayerNorm без affine
        let b_vec = self.b.val().reshape([1, 1, d]);
        let g_vec = self.gamma.val().reshape([1, 1, d]);
        let scored = normed * g_vec * (b_vec + wx);
        scored.sum_dim(2).reshape([b, s])
    }
}

/// Слой DCA.
#[derive(Module, Debug)]
pub struct DcaLayer<B: Backend> {
    /// GRN по слоям истории (по одному на слот).
    pub grns: Vec<ModulatedGrn<B>>,
    /// Проекция запроса из текущего `h`.
    pub q_proj: Linear<B>,
    /// Проекция ключей из представлений слоёв.
    pub k_proj: Linear<B>,
    /// Проекция значений из представлений слоёв.
    pub v_proj: Linear<B>,
    /// Выходная проекция — **нулевая** при init (identity, T4.1).
    pub out_proj: Linear<B>,
}

impl<B: Backend> DcaLayer<B> {
    /// Создание слоя на `history` слотов истории.
    pub fn new(d_model: usize, cfg: &DcaConfig, history: usize, device: &B::Device) -> Self {
        let head_dim = d_model / cfg.n_heads.max(1);
        let mk = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out)
                .with_bias(false)
                .init(device)
        };
        Self {
            grns: (0..history)
                .map(|_| ModulatedGrn::new(d_model, device))
                .collect(),
            q_proj: mk(d_model, cfg.n_heads * head_dim),
            k_proj: mk(d_model, cfg.n_heads * head_dim),
            v_proj: mk(d_model, cfg.n_heads * head_dim),
            out_proj: LinearConfig::new(cfg.n_heads * head_dim, d_model)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    /// Прямой проход DCA и **возврат residual-добавки**.
    ///
    /// `h : [B, S, D]` — текущее скрытое состояние;
    /// `history : [L][B, S, D]` — выходы предыдущих слоёв (самые ранние первыми).
    ///
    /// Возвращает `[B, S, D]`; при init-весах это ровно `h` (T4.1).
    pub fn forward(
        &self,
        h: Tensor<B, 3>,
        history: &[Tensor<B, 3>],
        cfg: &DcaConfig,
    ) -> Tensor<B, 3> {
        let [b, s, d_model] = h.dims();
        let n_hist = history.len().min(self.grns.len());
        if n_hist == 0 {
            return h;
        }

        // Ограничение истории: k_first первых + k_last последних слотов.
        let slots: Vec<usize> = select_slots(history.len(), cfg, n_hist);
        let n = slots.len();
        let nh = cfg.n_heads.max(1);
        let hd = d_model / nh;
        let device = h.device();

        // Логиты маршрутизации: [B, S, L] → [B, 1, S, L] (prior для attention).
        let route = Tensor::stack(
            slots
                .iter()
                .enumerate()
                .map(|(idx, &l)| self.grns[idx].forward(history[l].clone(), cfg.grn_eps))
                .collect::<Vec<_>>(),
            2,
        ); // [B,S,L]
        let route = route.reshape([b, 1, s, n]);

        // K/V по слоям истории: [B, H, S, L, D_h]
        let q = h
            .clone()
            .reshape([b, s, nh, hd])
            .swap_dims(1, 2)
            .reshape([b, nh, s, hd]);

        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        for &l in &slots {
            // K/V берутся из представления слоя истории; Q — из текущего h.
            let x = history[l].clone();
            let k_l = self
                .k_proj
                .forward(x.clone())
                .reshape([b, s, nh, hd])
                .swap_dims(1, 2);
            let v_l = self
                .v_proj
                .forward(x)
                .reshape([b, s, nh, hd])
                .swap_dims(1, 2);
            keys.push(k_l);
            vals.push(v_l);
        }
        let k = Tensor::stack(keys, 3); // [B,H,S,L,D_h]
        let v = Tensor::stack(vals, 3);

        // scores: [B,H,S,L]
        let scale = 1.0 / (hd as f64).sqrt();
        let scores = q
            .reshape([b, nh, s, 1, hd])
            .matmul(k.swap_dims(3, 4))
            .reshape([b, nh, s, n])
            * scale
            + route;

        let attn = activation::softmax(scores, 3); // [B,H,S,L]
        // ctx = Σ_l attn_l · v_l
        let ctx = attn
            .reshape([b, nh, s, n, 1])
            .mul(v)
            .sum_dim(3)
            .reshape([b, nh, s, hd])
            .swap_dims(1, 2)
            .reshape([b, s, nh * hd]);

        let delta = self.out_proj.forward(ctx);
        let _ = device;
        h + delta
    }
}

/// Выбор слотов истории по политике k-DCA.
fn select_slots(total: usize, cfg: &DcaConfig, limit: usize) -> Vec<usize> {
    let mut slots: Vec<usize> = Vec::new();
    // первые k
    for i in 0..cfg.k_first.min(total) {
        slots.push(i);
    }
    // последние k
    let last_start = total.saturating_sub(cfg.k_last);
    for i in last_start..total {
        if !slots.contains(&i) {
            slots.push(i);
        }
    }
    // если политика не дала слотов (k_first = k_last = 0) — берём последние `limit`
    if slots.is_empty() {
        slots = (total.saturating_sub(limit)..total).collect();
    }
    if let Some(max) = cfg.max_history {
        while slots.len() > max.max(1) {
            slots.remove(0);
        }
    }
    slots.truncate(limit);
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_dca_selects_first_and_last() {
        let cfg = DcaConfig {
            enabled: true,
            k_first: 2,
            k_last: 2,
            n_heads: 2,
            grn_eps: 1e-6,
            max_history: None,
            every_n_layers: 1,
        };
        assert_eq!(select_slots(10, &cfg, 10), vec![0, 1, 8, 9]);
    }

    #[test]
    fn max_history_keeps_tail() {
        let cfg = DcaConfig {
            enabled: true,
            k_first: 2,
            k_last: 2,
            n_heads: 2,
            grn_eps: 1e-6,
            max_history: Some(2),
            every_n_layers: 1,
        };
        assert_eq!(select_slots(10, &cfg, 10), vec![8, 9]);
    }
}
