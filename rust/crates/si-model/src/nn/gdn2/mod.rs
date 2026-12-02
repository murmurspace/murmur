//! Gated DeltaNet-2: слой, подготовки входов и два вычислительных пути.
//!
//! ## Уравнение (заморожено в `lean/spatial_intel/SpatialIntel/DeltaRule.lean`)
//!
//! ```text
//! S_t = (I − k_t u_tᵀ) · Diag(exp(g_t)) · S_{t−1} + k_t (w_t ⊙ v_t)ᵀ
//! o_t = S_tᵀ q_t
//! u_t = b_t ⊙ k_t     (channel-wise erase, GDN-2 arXiv:2605.22791)
//! ```
//!
//! Два пути реализации **математически тождественны** — это доказано
//! (Lean `chunked_eq_recurrent`, T2.MAIN, произвольный размер чанка):
//!
//! * [`chunkwise`] — тренировка: параллельные чанки, WY-форма, O(S·C);
//! * [`recurrent`] — инференс: шаг за шагом, state O(dK·dV).
//!
//! Поэтому расхождение путей на реальных данных — всегда баг реализации, и
//! именно это проверяет `models::reference` (feature `debug-reference`).

mod conv;
pub mod chunkwise;
pub mod recurrent;

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation;

use si_core::config::{EraseMode, Gdn2Config};

pub use conv::CausalConv;

use crate::state::Gdn2State;

/// Подготовленные входы слоя (общие для обоих путей).
#[derive(Debug)]
pub struct Prepared<B: Backend> {
    /// Запросы `[B, H, S, dK]`.
    pub q: Tensor<B, 4>,
    /// Ключи `[B, H, S, dK]`.
    pub k: Tensor<B, 4>,
    /// Erase-направление `u = b ⊙ k` `[B, H, S, dK]`.
    pub u: Tensor<B, 4>,
    /// Запись `wv = w ⊙ v` `[B, H, S, dV]`.
    pub wv: Tensor<B, 4>,
    /// Лог-decay на токен `[B, H, S]` (f32-точность, обязательна).
    pub g: Tensor<B, 3>,
    /// Выходной гейт `[B, S, D]` (если включён).
    pub gate: Option<Tensor<B, 3>>,
}

/// GDN-2-микшер одного слоя.
#[derive(Module, Debug)]
pub struct Gdn2Layer<B: Backend> {
    /// Q-проекция.
    pub q_proj: Linear<B>,
    /// K-проекция.
    pub k_proj: Linear<B>,
    /// V-проекция.
    pub v_proj: Linear<B>,
    /// Erase-гейт `b` (channel-wise, по оси ключа).
    pub b_proj: Linear<B>,
    /// Write-гейт `w` (по оси значения).
    pub w_proj: Linear<B>,
    /// Проекция decay-логитов (по одной на голову).
    pub f_proj: Linear<B>,
    /// Короткая причинная свёртка на q.
    pub conv_q: CausalConv<B>,
    /// Короткая причинная свёртка на k.
    pub conv_k: CausalConv<B>,
    /// Короткая причинная свёртка на v.
    pub conv_v: CausalConv<B>,
    /// `A_log` (per-head): `g = −exp(A_log)·softplus(·)`.
    pub a_log: Param<Tensor<B, 1>>,
    /// `dt_bias` (per-head).
    pub dt_bias: Param<Tensor<B, 1>>,
    /// Масштаб `γ` выходной нормировки по оси головы `[head_v_dim]`.
    pub o_scale: Param<Tensor<B, 1>>,
    /// Выходная проекция.
    pub o_proj: Linear<B>,
    /// Выходной гейт (опционально).
    pub o_gate: Option<Linear<B>>,
}

impl<B: Backend> Gdn2Layer<B> {
    /// Создание слоя по конфигурации.
    pub fn new(cfg: &Gdn2Config, d_model: usize, device: &B::Device) -> Self {
        let mk = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out)
                .with_bias(false)
                .init(device)
        };
        let h = cfg.n_heads;
        let dk = cfg.head_k_dim;
        let dv = cfg.head_v_dim;

        // A_log = log(A): A > 0. Инициализация константой из конфигурации
        // (в GDN A_log обучается; нулевой init даёт A = 1).
        let a_log = Param::from_tensor(Tensor::ones([h], device) * cfg.a_log_init.exp());

        Self {
            q_proj: mk(d_model, h * dk),
            k_proj: mk(d_model, h * dk),
            v_proj: mk(d_model, h * dv),
            b_proj: mk(d_model, h * dk),
            w_proj: mk(d_model, h * dv),
            f_proj: mk(d_model, h),
            conv_q: CausalConv::new(h * dk, cfg.conv_kernel, device),
            conv_k: CausalConv::new(h * dk, cfg.conv_kernel, device),
            conv_v: CausalConv::new(h * dv, cfg.conv_kernel, device),
            a_log,
            dt_bias: Param::from_tensor(Tensor::zeros([h], device)),
            o_scale: Param::from_tensor(Tensor::ones([dv], device)),
            o_proj: mk(h * dv, d_model),
            o_gate: cfg
                .output_gate
                .then(|| LinearConfig::new(d_model, d_model).with_bias(false).init(device)),
        }
    }

    /// Подготовка q/k/v + гейтов + decay. `x : [B, S, D]`.
    pub fn prepare(&self, x: Tensor<B, 3>, cfg: &Gdn2Config) -> Prepared<B> {
        let [b, s, d_model] = x.dims();
        let h = cfg.n_heads;
        let (dk, dv) = (cfg.head_k_dim, cfg.head_v_dim);
        let device = x.device();

        let heads = |t: Tensor<B, 3>, dim: usize| -> Tensor<B, 4> {
            t.reshape([b, s, h, dim]).swap_dims(1, 2)
        };

        // 1. Проекции + короткая причинная свёртка (FLA: conv на q,k,v; k=4, SiLU).
        let q = heads(self.conv_q.forward(self.q_proj.forward(x.clone())), dk);
        let k = heads(self.conv_k.forward(self.k_proj.forward(x.clone())), dk);
        let v = heads(self.conv_v.forward(self.v_proj.forward(x.clone())), dv);

        // 2. L2-нормировка q,k (в ядре, не в проекциях — как в FLA).
        let (q, k) = if cfg.normalize_qk {
            (l2_normalize(q), l2_normalize(k))
        } else {
            (q, k)
        };

        // 3. Erase-направление u.
        let b_logits = heads(self.b_proj.forward(x.clone()), dk);
        let beta = activation::sigmoid(b_logits);
        let u = match cfg.erase {
            EraseMode::ChannelWise => beta * k.clone(),
            EraseMode::Symmetric => {
                // u = β·k, β проецируется в 0 ≤ β‖k‖² ≤ 2 (`beta_guard`, T1.2).
                let beta_scalar = beta.mean_dim(3); // [B,H,S,1]
                let kk = (k.clone() * k.clone()).sum_dim(3); // [B,H,S,1]
                let beta_max = (kk + 1e-6).recip() * 2.0;
                let beta_guarded = beta_scalar.clamp_min(0.0).minimum(beta_max);
                k.clone() * beta_guarded
            }
        };

        // 4. Write-направление wv = w ⊙ v.
        let w = activation::sigmoid(heads(self.w_proj.forward(x.clone()), dv));
        let wv = w * v;

        // 5. Decay: g = −exp(A_log)·softplus(f(x) + dt_bias), клип обязателен.
        let f = self.f_proj.forward(x.clone()).swap_dims(1, 2); // [B,H,S]
        let a = self.a_log.val().reshape([1, h, 1]).exp();
        let dt = self.dt_bias.val().reshape([1, h, 1]);
        let g = (a.neg() * softplus(f + dt)).clamp(cfg.decay_min, cfg.decay_max);

        // 6. Выходной гейт.
        let gate = self
            .o_gate
            .as_ref()
            .map(|lin| activation::sigmoid(lin.forward(x)));

        let _ = device;
        Prepared { q, k, u, wv, g, gate }
    }

    /// Постобработка: нормировка по оси головы, гейт, выходная проекция.
    pub fn finish(&self, out: Tensor<B, 4>, gate: Option<Tensor<B, 3>>, cfg: &Gdn2Config) -> Tensor<B, 3> {
        let [b, h, s, dv] = out.dims();
        // [B, S, H, dV] → нормировка по последней оси (per-head RMSNormGated)
        let x = out.swap_dims(1, 2).reshape([b, s, h * dv]);
        let ms = x.clone().powf_scalar(2.0).mean_dim(2);
        let normed = x / (ms + 1e-6).sqrt();
        // γ по оси головы: тайлится на все головы
        let scale = self.o_scale.val().reshape([1, 1, dv]).repeat_dim(2, h);
        let mut y = normed * scale;
        if let Some(g) = gate {
            y = y * g;
        }
        let _ = cfg;
        self.o_proj.forward(y)
    }

    /// Тренировочный путь: chunked WY-форма по всей последовательности.
    ///
    /// Эквивалентность рекуррентному пути доказана в Lean (T2.MAIN), поэтому
    /// расхождение трактуется как ошибка реализации, а не как приближение.
    pub fn forward_train(&self, x: Tensor<B, 3>, cfg: &Gdn2Config) -> Tensor<B, 3> {
        let p = self.prepare(x, cfg);
        let (out, _state) = chunkwise::forward(
            p.q,
            p.k,
            p.u,
            p.wv,
            p.g,
            None,
            cfg.chunk_size,
        );
        self.finish(out, p.gate, cfg)
    }

    /// Инференс: один токен и обновление состояния.
    pub fn forward_decode(
        &self,
        x: Tensor<B, 2>,
        cfg: &Gdn2Config,
        state: Gdn2State<B>,
    ) -> (Tensor<B, 2>, Gdn2State<B>) {
        // [B, D] → [B, 1, D], чтобы переиспользовать prepare
        let x3 = x.clone().unsqueeze_dim::<3>(1);
        let [b, _, d_model] = x3.dims();

        // свёртки с кэшем последних k−1 входов
        let q_lin = self.q_proj.forward(x3.clone());
        let k_lin = self.k_proj.forward(x3.clone());
        let v_lin = self.v_proj.forward(x3.clone());
        let (q_c, cq) = self.conv_q.step(q_lin, state.conv_q);
        let (k_c, ck) = self.conv_k.step(k_lin, state.conv_k);
        let (v_c, cv) = self.conv_v.step(v_lin, state.conv_v);

        let h = cfg.n_heads;
        let (dk, dv) = (cfg.head_k_dim, cfg.head_v_dim);
        let to_heads = |t: Tensor<B, 3>, dim: usize| -> Tensor<B, 4> {
            t.reshape([b, 1, h, dim]).swap_dims(1, 2)
        };
        let (mut q, mut k, v) = (to_heads(q_c, dk), to_heads(k_c, dk), to_heads(v_c, dv));
        if cfg.normalize_qk {
            q = l2_normalize(q);
            k = l2_normalize(k);
        }

        let beta = activation::sigmoid(to_heads(self.b_proj.forward(x3.clone()), dk));
        let u = match cfg.erase {
            EraseMode::ChannelWise => beta * k.clone(),
            EraseMode::Symmetric => {
                let beta_scalar = beta.mean_dim(3);
                let kk = (k.clone() * k.clone()).sum_dim(3);
                let beta_max = (kk + 1e-6).recip() * 2.0;
                k.clone() * beta_scalar.clamp_min(0.0).minimum(beta_max)
            }
        };
        let w = activation::sigmoid(to_heads(self.w_proj.forward(x3.clone()), dv));
        let wv = w * v;

        let f = self.f_proj.forward(x3.clone()).swap_dims(1, 2); // [B,H,1]
        let a = self.a_log.val().reshape([1, h, 1]).exp();
        let dt = self.dt_bias.val().reshape([1, h, 1]);
        let g = (a.neg() * softplus(f + dt)).clamp(cfg.decay_min, cfg.decay_max);

        let (out, ssm) = recurrent::step(q, k, u, wv, g, state.ssm);

        let gate = self
            .o_gate
            .as_ref()
            .map(|lin| activation::sigmoid(lin.forward(x3.clone())));
        let y = self.finish(out, gate, cfg); // [B,1,D]
        let y = y.reshape([b, d_model]);
        (
            y,
            Gdn2State {
                ssm,
                conv_q: cq,
                conv_k: ck,
                conv_v: cv,
            },
        )
    }
}

/// `x / ‖x‖₂` по последней оси (с `eps`).
pub fn l2_normalize<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
    let n = (x.clone() * x.clone()).sum_dim(3).sqrt();
    x / (n + 1e-6)
}

/// `softplus(x) = ln(1 + e^x)` с клипом аргумента (защита `exp` в f16-типах).
pub fn softplus<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    (x.clamp(-30.0, 30.0).exp() + 1.0).log()
}

/// Регистрация модулей (для документации структуры).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gdn2LayerConfig {
    /// Число голов.
    pub n_heads: usize,
    /// Размерность ключа.
    pub head_k_dim: usize,
    /// Размерность значения.
    pub head_v_dim: usize,
}

impl Gdn2LayerConfig {
    /// Из общей конфигурации.
    pub fn from_gdn(cfg: &Gdn2Config) -> Self {
        Self {
            n_heads: cfg.n_heads,
            head_k_dim: cfg.head_k_dim,
            head_v_dim: cfg.head_v_dim,
        }
    }
}
