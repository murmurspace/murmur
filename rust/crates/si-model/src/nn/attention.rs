//! Full attention (GQA + RoPE) — гибридный слой 3:1.
//!
//! Зачем full attention в модели, где всё построено на GDN-2: гипотеза
//! (SPEC §16, открытый вопрос 4) состоит в том, что **точный** доступ к
//! произвольным позициям всё ещё нужен для части пространственных задач
//! (сопоставление объектов, длинные ссылки), а линейное внимание даёт дёшевую
//! основную обработку. Qwen3.5-0.8B использует ту же схему с
//! `full_attention_interval = 4`; наша конфигурация H (SPEC §4) проверяет,
//! нужен ли этот слой вовсе.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation;

use crate::state::KvCache;

/// Конфигурация голов (GQA).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvHeadConfig {
    /// Число Q-голов.
    pub n_heads: usize,
    /// Число KV-голов (делит `n_heads`).
    pub n_kv_heads: usize,
    /// Размерность головы.
    pub head_dim: usize,
    /// База RoPE.
    pub rope_theta: f64,
}

/// Grouped-query attention с RoPE и причинной маской.
#[derive(Module, Debug)]
pub struct GqaAttention {
    /// Q-проекция (`d → n_heads·head_dim`).
    pub q_proj: Linear,
    /// K-проекция (`d → n_kv_heads·head_dim`).
    pub k_proj: Linear,
    /// V-проекция (`d → n_kv_heads·head_dim`).
    pub v_proj: Linear,
    /// Выходная проекция.
    pub o_proj: Linear,
    /// Частоты RoPE: `[head_dim/2]`, вычисляются при сборке.
    pub inv_freq: Param<Tensor<1>>,
}

impl GqaAttention {
    /// Создание слоя.
    pub fn new(d_model: usize, cfg: KvHeadConfig, device: &Device) -> Self {
        let mk = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out).with_bias(false).init(device)
        };
        let half = cfg.head_dim / 2;
        // inv_freq[i] = 1 / theta^(2i/head_dim)
        let mut freqs = Vec::with_capacity(half);
        for i in 0..half {
            let exp = 2.0 * i as f64 / cfg.head_dim as f64;
            freqs.push((1.0 / cfg.rope_theta.powf(exp)) as f32);
        }
        Self {
            q_proj: mk(d_model, cfg.n_heads * cfg.head_dim),
            k_proj: mk(d_model, cfg.n_kv_heads * cfg.head_dim),
            v_proj: mk(d_model, cfg.n_kv_heads * cfg.head_dim),
            o_proj: mk(cfg.n_heads * cfg.head_dim, d_model),
            inv_freq: Param::from_tensor(Tensor::from_floats(freqs.as_slice(), device)),
        }
    }

    /// `[B,S,D] → [B,H,S,Dh]`.
    fn to_heads(x: Tensor<3>, n_heads: usize, head_dim: usize) -> Tensor<4> {
        let [b, s, _] = x.dims();
        x.reshape([b, s, n_heads, head_dim]).swap_dims(1, 2)
    }

    /// RoPE: поворот парами координат `(x_{2i}, x_{2i+1})`.
    ///
    /// Реализация без внешних таблиц: углы считаются из `inv_freq`, cos/sin
    /// строятся на каждом проходе (для seq ≤ 2048 это дешевле, чем держать
    /// состояние, и исключает расхождение позиций при resume).
    fn apply_rope(&self, x: Tensor<4>, cfg: KvHeadConfig) -> Tensor<4> {
        self.apply_rope_at(x, cfg, 0)
    }

    /// То же, что [`Self::apply_rope`], но позиции начинаются с `offset`.
    ///
    /// Нужно декод-пути: там в тензоре одна позиция, но её абсолютный номер
    /// (`offset`) обязан совпадать с номером, который она имела бы в полном
    /// forward-е по всей последовательности, иначе поворот будет другим и
    /// логиты разойдутся. Для полного forward-а `offset = 0` — ровно то же
    /// поведение, что было до появления offset-а.
    fn apply_rope_at(&self, x: Tensor<4>, cfg: KvHeadConfig, offset: usize) -> Tensor<4> {
        let [b, h, s, dh] = x.dims();
        let half = dh / 2;
        let device = x.device();

        // pos: [S,1], freq: [1,half] → angles: [S,half]
        let pos = Tensor::<1, Int>::arange(offset as i64..(offset + s) as i64, &device)
            .float()
            .reshape([s, 1]);
        let freq = self.inv_freq.val().reshape([1, half]);
        let angles = pos * freq; // [S, half]

        let cos = angles.clone().cos().reshape([1, 1, s, half, 1]);
        let sin = angles.sin().reshape([1, 1, s, half, 1]);

        // разбиение на пары: [B,H,S,half,2]
        let x_pairs = x.reshape([b, h, s, half, 2]);
        let x_even = x_pairs.clone().narrow(4, 0, 1);
        let x_odd = x_pairs.clone().narrow(4, 1, 1);
        // rot = [-x_odd, x_even]
        let rot = Tensor::cat(vec![x_odd.neg(), x_even], 4);

        let out = x_pairs * cos + rot * sin;
        let _ = cfg;
        out.reshape([b, h, s, dh])
    }

    /// Прямой проход с опциональной внешней маской `[B,1,S,S]` (bool, `true` = запрещено).
    pub fn forward(
        &self,
        x: Tensor<3>,
        cfg: KvHeadConfig,
        mask: Option<Tensor<4, Bool>>,
    ) -> Tensor<3> {
        let [b, s, _d] = x.dims();
        let (nh, nkv, dh) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        assert_eq!(cfg.n_heads % cfg.n_kv_heads, 0, "GQA: n_heads % n_kv_heads");
        let group = nh / nkv;

        let q = Self::to_heads(self.q_proj.forward(x.clone()), nh, dh);
        let k = Self::to_heads(self.k_proj.forward(x.clone()), nkv, dh);
        let v = Self::to_heads(self.v_proj.forward(x), nkv, dh);

        let q = self.apply_rope(q, cfg);
        let k = self.apply_rope(k, cfg);

        // GQA: k,v повторяются по group-осям
        let k = k
            .unsqueeze_dim::<5>(2)
            .repeat_dim(2, group)
            .reshape([b, nh, s, dh]);
        let v = v
            .unsqueeze_dim::<5>(2)
            .repeat_dim(2, group)
            .reshape([b, nh, s, dh]);

        let scale = 1.0 / (dh as f64).sqrt();
        let mut scores = q.matmul(k.swap_dims(2, 3)) * scale; // [B,H,S,S]

        // Причинная маска: позиция j > i запрещена.
        let causal = causal_mask(s, &scores.device()); // [1,1,S,S], true = -inf
        scores = scores.mask_fill(causal, f32::NEG_INFINITY);
        if let Some(m) = mask {
            scores = scores.mask_fill(m, f32::NEG_INFINITY);
        }

        let probs = activation::softmax(scores, 3);
        let ctx = probs.matmul(v); // [B,H,S,Dh]
        let ctx = ctx.swap_dims(1, 2).reshape([b, s, nh * dh]);
        self.o_proj.forward(ctx)
    }

    /// Один шаг декодирования: `x : [B, 1, D]`, `pos` — абсолютный номер
    /// позиции этого токена в последовательности.
    ///
    /// Эквивалент [`Self::forward`] по всей последовательности: K/V прошлых
    /// позиций берутся из `cache` (там ровно позиции `0 ..= pos`), маска не
    /// нужна — кэш по построению содержит только прошлое и текущую позицию.
    /// RoPE применяется со сдвигом `pos`, поэтому поворот тот же, что и в
    /// полном проходе.
    ///
    /// Формы: `q` — `[B, n_heads, 1, d_head]`, в кэш пишутся `[B, n_kv_heads, 1, d_head]`.
    pub fn forward_decode(
        &self,
        x: Tensor<3>,
        cfg: KvHeadConfig,
        cache: &mut KvCache,
        pos: usize,
    ) -> Tensor<3> {
        let [b, s, _d] = x.dims();
        assert_eq!(s, 1, "GqaAttention::forward_decode ожидает одну позицию");
        let (nh, nkv, dh) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        assert_eq!(cfg.n_heads % cfg.n_kv_heads, 0, "GQA: n_heads % n_kv_heads");
        let group = nh / nkv;

        let q = Self::to_heads(self.q_proj.forward(x.clone()), nh, dh);
        let k = Self::to_heads(self.k_proj.forward(x.clone()), nkv, dh);
        let v = Self::to_heads(self.v_proj.forward(x), nkv, dh);

        let q = self.apply_rope_at(q, cfg, pos);
        let k = self.apply_rope_at(k, cfg, pos);

        cache.push(k, v);
        let keys = cache.keys().expect("кэш только что пополнен");
        let vals = cache.values().expect("кэш только что пополнен");
        let t = keys.dims()[2];
        debug_assert_eq!(t, pos + 1, "KV-кэш обязан содержать ровно pos+1 позиций");

        // GQA: k,v повторяются по group-осям (та же раскладка, что в forward).
        let keys = keys
            .unsqueeze_dim::<5>(2)
            .repeat_dim(2, group)
            .reshape([b, nh, t, dh]);
        let vals = vals
            .unsqueeze_dim::<5>(2)
            .repeat_dim(2, group)
            .reshape([b, nh, t, dh]);

        let scale = 1.0 / (dh as f64).sqrt();
        let scores = q.matmul(keys.swap_dims(2, 3)) * scale; // [B,H,1,T]
        let probs = activation::softmax(scores, 3);
        let ctx = probs.matmul(vals); // [B,H,1,Dh]
        let ctx = ctx.swap_dims(1, 2).reshape([b, 1, nh * dh]);
        self.o_proj.forward(ctx)
    }
}

/// Причинная маска `[1,1,S,S]`: `true` там, где `j > i` (будущее).
pub fn causal_mask(s: usize, device: &Device) -> Tensor<4, Bool> {
    let mut data = Vec::with_capacity(s * s);
    for i in 0..s {
        for j in 0..s {
            data.push(j > i);
        }
    }
    Tensor::<2, Bool>::from_data(TensorData::new(data, [s, s]), device).reshape([1, 1, s, s])
}

/// Маска паддинга `[1,1,S,S]`: запрещает внимание **на** pad-позиции `j`.
///
/// `padding[j] == true` ⇒ ключ `j` маскируется.
pub fn padding_mask(padding: &[bool], device: &Device) -> Tensor<4, Bool> {
    let s = padding.len();
    let mut data = Vec::with_capacity(s * s);
    // каждая из `s` строк повторяет вектор `padding`
    for _i in 0..s {
        data.extend_from_slice(padding);
    }
    Tensor::<2, Bool>::from_data(TensorData::new(data, [s, s]), device).reshape([1, 1, s, s])
}
