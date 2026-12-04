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
//!
//! ## Decay-ветка (D1): мягкое ограничение вместо `clamp`
//!
//! ```text
//! x = −exp(A_log) · softplus(f_proj(x_t) + dt_bias)      (сырой лог-decay, x ≤ 0)
//! g = soft_clamp(x, decay_min, decay_max)                (гладкая замена clamp)
//! soft_clamp(x) = lo + range·[S(β(x−lo)) − S(β(x−hi))],  β = 1/range
//! ```
//!
//! Жёсткий `clamp` обнулял `∂g/∂a_log = ∂g/∂f_proj = ∂g/∂dt_bias` (на реальных
//! весах `x ≈ −1.6 < decay_min = −0.5`, то есть срез срабатывал у 100 %
//! токенов), поэтому decay не обучался. Гладкое ограничение держит значение
//! внутри `(decay_min, decay_max)`, но сохраняет ненулевой градиент: см.
//! [`soft_clamp`] и тесты модуля.

pub mod chunkwise;
mod conv;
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
pub struct Prepared {
    /// Запросы `[B, H, S, dK]`.
    pub q: Tensor<4>,
    /// Ключи `[B, H, S, dK]`.
    pub k: Tensor<4>,
    /// Erase-направление `u = b ⊙ k` `[B, H, S, dK]`.
    pub u: Tensor<4>,
    /// Запись `wv = w ⊙ v` `[B, H, S, dV]`.
    pub wv: Tensor<4>,
    /// Лог-decay на токен `[B, H, S]` (f32-точность, обязательна).
    ///
    /// Получен через [`log_decay`]: значение лежит в `(decay_min, decay_max)`,
    /// ограничение гладкое (градиент по `a_log`/`f_proj`/`dt_bias` живой).
    pub g: Tensor<3>,
    /// Выходной гейт `[B, S, D]` (если включён).
    pub gate: Option<Tensor<3>>,
}

/// GDN-2-микшер одного слоя.
#[derive(Module, Debug)]
pub struct Gdn2Layer {
    /// Q-проекция.
    pub q_proj: Linear,
    /// K-проекция.
    pub k_proj: Linear,
    /// V-проекция.
    pub v_proj: Linear,
    /// Erase-гейт `b` (channel-wise, по оси ключа).
    pub b_proj: Linear,
    /// Write-гейт `w` (по оси значения).
    pub w_proj: Linear,
    /// Проекция decay-логитов (по одной на голову).
    pub f_proj: Linear,
    /// Короткая причинная свёртка на q.
    pub conv_q: CausalConv,
    /// Короткая причинная свёртка на k.
    pub conv_k: CausalConv,
    /// Короткая причинная свёртка на v.
    pub conv_v: CausalConv,
    /// `A_log` (per-head): `g = −exp(A_log)·softplus(·)`.
    pub a_log: Param<Tensor<1>>,
    /// `dt_bias` (per-head).
    pub dt_bias: Param<Tensor<1>>,
    /// Масштаб `γ` выходной нормировки по оси головы `[head_v_dim]`.
    pub o_scale: Param<Tensor<1>>,
    /// Выходная проекция.
    pub o_proj: Linear,
    /// Выходной гейт (опционально).
    pub o_gate: Option<Linear>,
}

impl Gdn2Layer {
    /// Создание слоя по конфигурации.
    pub fn new(cfg: &Gdn2Config, d_model: usize, device: &Device) -> Self {
        let mk = |d_in: usize, d_out: usize| {
            LinearConfig::new(d_in, d_out).with_bias(false).init(device)
        };
        let h = cfg.n_heads;
        let dk = cfg.head_k_dim;
        let dv = cfg.head_v_dim;

        // `a_log` — это `log(A)`, то есть **сам параметр**, а не `A`: в формуле
        // decay стоит `A = exp(a_log)`. Начальное значение берётся из конфига
        // напрямую, поэтому `a_log_init = 0` даёт `A = exp(0) = 1` — ровно то,
        // что написано в описании поля.
        //
        // Раньше здесь стоял `exp(a_log_init)`: при `a_log_init = 0` параметр
        // инициализировался в `1`, а формула превращала это в `A = e ≈ 2.718`,
        // то есть кнопка конфига врала вдвое-втрое по темпу decay
        // (двойная экспонента, наследство раннего скелета).
        let a_log = Param::from_tensor(Tensor::ones([h], device) * cfg.a_log_init as f32);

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
            o_gate: cfg.output_gate.then(|| {
                LinearConfig::new(d_model, d_model)
                    .with_bias(false)
                    .init(device)
            }),
        }
    }

    /// Подготовка q/k/v + гейтов + decay. `x : [B, S, D]`.
    pub fn prepare(&self, x: Tensor<3>, cfg: &Gdn2Config) -> Prepared {
        // d_model здесь не нужен: размерности q/k/v берутся из конфига голов.
        let [b, s, _d] = x.dims();
        let h = cfg.n_heads;
        let (dk, dv) = (cfg.head_k_dim, cfg.head_v_dim);
        let device = x.device();

        let heads =
            |t: Tensor<3>, dim: usize| -> Tensor<4> { t.reshape([b, s, h, dim]).swap_dims(1, 2) };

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
                let beta_guarded = beta_scalar.clamp_min(0.0).min_pair(beta_max);
                k.clone() * beta_guarded
            }
        };

        // 4. Write-направление wv = w ⊙ v.
        let w = activation::sigmoid(heads(self.w_proj.forward(x.clone()), dv));
        let wv = w * v;

        // 5. Decay: g = soft_clamp(−exp(A_log)·softplus(f(x) + dt_bias)).
        //    Ограничение МЯГКОЕ (см. [`soft_clamp`]): жёсткий `clamp` обнулял
        //    градиент по `a_log`/`f_proj`/`dt_bias` — decay не обучался.
        let f = self.f_proj.forward(x.clone()).swap_dims(1, 2); // [B,H,S]
        let g = log_decay(f, self.a_log.val(), self.dt_bias.val(), cfg);

        // 6. Выходной гейт.
        let gate = self
            .o_gate
            .as_ref()
            .map(|lin| activation::sigmoid(lin.forward(x)));

        let _ = device;
        Prepared {
            q,
            k,
            u,
            wv,
            g,
            gate,
        }
    }

    /// Постобработка: нормировка по оси головы, гейт, выходная проекция.
    pub fn finish(&self, out: Tensor<4>, gate: Option<Tensor<3>>, cfg: &Gdn2Config) -> Tensor<3> {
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
    pub fn forward_train(&self, x: Tensor<3>, cfg: &Gdn2Config) -> Tensor<3> {
        let p = self.prepare(x, cfg);
        let (out, _state) = chunkwise::forward(p.q, p.k, p.u, p.wv, p.g, None, cfg.chunk_size);
        self.finish(out, p.gate, cfg)
    }

    /// Инференс: один токен и обновление состояния.
    ///
    /// Это второй (рекуррентный) вычислительный путь GDN-2 — тот, что
    /// исполняется в декод-пути модели ([`crate::model::SpatialIntel::forward_logits_decode`]).
    /// Он обязан давать **те же** логиты, что [`Self::forward_train`] по всей
    /// последовательности (Lean T2.MAIN, `chunked_eq_recurrent`); расхождение
    /// проверяется тестом `tests/decode_equivalence.rs`.
    ///
    /// `state` несёт `ssm [B,H,dK,dV]` и кэши свёрток `[B, k−1, ·]`, поэтому
    /// шаг стоит `O(1)` по длине контекста. `x : [B, D]` — эмбеддинг одного
    /// токена (нормировка блока сюда уже применена).
    pub fn forward_decode(
        &self,
        x: Tensor<2>,
        cfg: &Gdn2Config,
        state: Gdn2State,
    ) -> (Tensor<2>, Gdn2State) {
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
        let to_heads =
            |t: Tensor<3>, dim: usize| -> Tensor<4> { t.reshape([b, 1, h, dim]).swap_dims(1, 2) };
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
                k.clone() * beta_scalar.clamp_min(0.0).min_pair(beta_max)
            }
        };
        let w = activation::sigmoid(to_heads(self.w_proj.forward(x3.clone()), dv));
        let wv = w * v;

        let f = self.f_proj.forward(x3.clone()).swap_dims(1, 2); // [B,H,1]
        let g = log_decay(f, self.a_log.val(), self.dt_bias.val(), cfg);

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
pub fn l2_normalize(x: Tensor<4>) -> Tensor<4> {
    let n = (x.clone() * x.clone()).sum_dim(3).sqrt();
    x / (n + 1e-6)
}

/// `softplus(x) = ln(1 + e^x)` с клипом аргумента (защита `exp` в f16-типах).
pub fn softplus(x: Tensor<3>) -> Tensor<3> {
    (x.clamp(-30.0, 30.0).exp() + 1.0).log()
}

/// `softplus(y) = ln(1 + e^y)` в форме без обрезания аргумента:
/// `max(y, 0) + ln(1 + e^{−|y|})`.
///
/// Переполнения нет ни при каком `y` (второе слагаемое ≤ `ln 2`), а главное —
/// **нет мёртвой зоны по градиенту**: `d/dy = σ(y) > 0` при любом конечном `y`,
/// тогда как `clamp(-30, 30)` в [`softplus`] даёт ровно нуль вне `[-30, 30]`.
/// Именно поэтому smooth-clamp ниже построен на этой форме.
fn softplus_open(y: Tensor<3>) -> Tensor<3> {
    let head = y.clone().clamp_min(0.0);
    let tail = (y.abs().neg().exp() + 1.0).log();
    head + tail
}

/// Мягкое (гладкое) ограничение `x` интервалом `(lo, hi)` — замена жёсткого `clamp`.
///
/// ```text
/// soft_clamp(x) = lo + range · [ S(β(x − lo)) − S(β(x − hi)) ]
/// S = softplus_open,  range = hi − lo,  β = 1 / range
/// d/dx soft_clamp(x) = σ(β(x − lo)) − σ(β(x − hi)) ∈ (0, 1]
/// ```
///
/// Свойства (все нужны decay-ветке GDN-2):
///
/// 1. **Значение всегда внутри** `(lo, hi)`. Обозначим `a = β(x − lo)`,
///    `b = β(x − hi)`, `a − b = β·range = 1`. Так как `S(y) − y` строго
///    возрастает, `S(a) − S(b) < a − b = 1`, значит `g < lo + range·1 = hi`;
///    и `S(a) > S(b)` (монотонность), значит `g > lo`. Обе оценки строгие при
///    любом конечном `x`, а в пределе `x → ±∞` функция стремится к `lo` / `hi`.
/// 2. **Градиент живой всюду**: производная
///    `σ(β(x − lo)) − σ(β(x − hi))` строго положительна при любом конечном
///    `x` и максимальна в середине диапазона: при `β = 1/range` её максимум
///    равен `2σ(1/2) − 1 ≈ 0.245`. Нуль — только в пределе `x → ±∞`, то есть
///    глубоко на «полке», где значение уже прижато к границе; жёсткий `clamp`
///    давал нуль во всей области насыщения (а она у decay занимает 100 %
///    токенов при инициализации).
/// 3. **Ширина «колена» = `range`**: масштаб `β = 1/(hi − lo)` не подобран
///    руками, а выведен из ширины диапазона.
/// 4. **f32-устойчивость**: `S` не переполняется; при `x = −1e16` (что реально
///    при больших `A`) обе ветви уходят в 0 и `soft_clamp → lo` без NaN.
pub fn soft_clamp(x: Tensor<3>, lo: f64, hi: f64) -> Tensor<3> {
    let range = hi - lo;
    // β = 1/range: колено такой же ширины, как сам диапазон.
    let beta = 1.0 / range;
    let upper = softplus_open((x.clone() - lo) * beta);
    let lower = softplus_open((x - hi) * beta);
    (upper - lower) * range + lo
}

/// Лог-decay `g` по логитам decay-ветки — единственное место, где рождается `g`.
///
/// ```text
/// x = −exp(A_log) · softplus(f_proj(x_t) + dt_bias)     (сырой лог-decay, x ≤ 0)
/// g = soft_clamp(x, decay_min, decay_max)                (мягкое ограничение)
/// ```
///
/// Жёсткий `clamp` здесь стоял до D1 и убивал ветку: на реальных весах
/// `exp(A_log) ≈ 2.0–2.7`, `softplus(f + dt) ≈ 0.6`, то есть `x ≈ −1.6`, а
/// `decay_min = −0.5` ⇒ `g ≡ decay_min` у 100 % токенов и голов, и
/// `∂g/∂a_log = ∂g/∂f = ∂g/∂dt_bias = 0`. Мягкое ограничение даёт `g ≈ −0.48`
/// на старте (вместо `−0.5`) и ненулевой градиент (числа — в тестах модуля).
///
/// * `f` — выход `f_proj` на токен, `[B, H, S]` (f32);
/// * `a_log`, `dt_bias` — параметры слоя по головам, `[H]`.
pub fn log_decay(
    f: Tensor<3>,
    a_log: Tensor<1>,
    dt_bias: Tensor<1>,
    cfg: &Gdn2Config,
) -> Tensor<3> {
    let h = f.dims()[1];
    let a = a_log.reshape([1, h, 1]).exp();
    let dt = dt_bias.reshape([1, h, 1]);
    let raw = a.neg() * softplus(f + dt);
    soft_clamp(raw, cfg.decay_min, cfg.decay_max)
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::ParamId;
    use burn::optim::GradientsParams;
    use burn::tensor::TensorData;
    use si_core::config::ModelConfig;

    /// Маленькая, но валидная по [`Gdn2Config::validate`] конфигурация.
    fn test_cfg() -> Gdn2Config {
        let mut cfg = ModelConfig::prototype().gdn;
        cfg.n_heads = 2;
        cfg.head_k_dim = 8;
        cfg.head_v_dim = 8;
        cfg.chunk_size = 8;
        cfg.sub_chunk = 4;
        cfg
    }

    /// Детерминированный вход `[B, S, D]` (без ГСЧ — тест воспроизводим).
    fn input(device: &Device, b: usize, s: usize, d: usize) -> Tensor<3> {
        let data: Vec<f32> = (0..b * s * d)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) / 11.0)
            .collect();
        Tensor::from_data(TensorData::new(data, [b, s, d]), device)
    }

    /// `max |∂L/∂p|` по параметру. Паникует, если градиента нет вовсе:
    /// отсутствие градиента — тоже провал (именно так вёл себя жёсткий `clamp`).
    fn max_abs_grad<const D: usize>(grads: &GradientsParams, id: ParamId, what: &str) -> f32 {
        let g = grads
            .get::<D>(id)
            .unwrap_or_else(|| panic!("градиент {what} отсутствует в графе (ParamId {id:?})"));
        g.abs().max().into_scalar::<f32>()
    }

    fn values(t: Tensor<3>) -> Vec<f32> {
        t.into_data()
            .try_to_vec_as::<f32>()
            .expect("чтение тензора decay на хост")
    }

    /// (а) Градиент decay-ветки живой: `a_log`, `f_proj.weight`, `dt_bias`
    /// получают ненулевой градиент через `g`.
    ///
    /// До D1 здесь стоял `|>` `clamp(decay_min, decay_max)`: `x ≈ −1.884` при
    /// `decay_min = −0.5` ⇒ `g ≡ −0.5` и все три градиента были ровно нулевыми.
    #[test]
    fn decay_gradients_reach_a_log_f_proj_dt_bias() {
        let device = Device::flex().autodiff();
        let cfg = test_cfg();
        let d_model = cfg.head_dim_total();
        let layer = Gdn2Layer::new(&cfg, d_model, &device);
        let x = input(&device, 1, 6, d_model);

        let g = layer.prepare(x, &cfg).g; // [B,H,S]
        let gvals = values(g.clone());
        let gmin = gvals.iter().copied().fold(f32::INFINITY, f32::min);
        let gmax = gvals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let spread = gmax - gmin;

        // Инициализация держит decay в нижней половине диапазона и НЕ в точке
        // границы. После исправления двойной экспоненты `a_log_init = 0` даёт
        // `A = 1`, то есть сырое `g = −softplus(f) ≈ −0.69` — за границей
        // `decay_min = −0.5`, но неглубоко, поэтому мягкое ограничение даёт
        // ≈ −0.35…−0.40 вместо прежних ≈ −0.50 (там `A = e` уводило сырое
        // значение далеко за границу). Проверяем именно это: нижняя половина
        // диапазона, строго внутри, не константа.
        assert!(
            gmin <= cfg.decay_min as f32 / 2.0 && gmin > cfg.decay_min as f32,
            "на старте g = [{gmin}, {gmax}], ожидалось в нижней половине              ({}, {}) — decay слишком медленный или прижат к границе",
            cfg.decay_min,
            cfg.decay_min / 2.0
        );
        assert!(
            spread > 1e-3,
            "g вырожден в константу (spread = {spread:e}) — decay не зависит от входа"
        );
        // Контракция: g строго внутри (decay_min, decay_max ≤ 0).
        for v in &gvals {
            assert!(
                *v > cfg.decay_min as f32 && *v < cfg.decay_max as f32,
                "g = {v} вне ({}, {})",
                cfg.decay_min,
                cfg.decay_max
            );
        }

        let grads = GradientsParams::from_grads(g.sum().backward(), &layer);
        let d_a = max_abs_grad::<1>(&grads, layer.a_log.id, "a_log");
        let d_dt = max_abs_grad::<1>(&grads, layer.dt_bias.id, "dt_bias");
        let d_f = max_abs_grad::<2>(&grads, layer.f_proj.weight.id, "f_proj.weight");

        println!(
            "D1: g ∈ [{gmin:.6}, {gmax:.6}] spread {spread:.3e}; |∂L/∂a_log|max {d_a:.3e}, \
             |∂L/∂dt_bias|max {d_dt:.3e}, |∂L/∂f_proj.weight|max {d_f:.3e}"
        );
        assert!(d_a > 1e-6, "a_log не обучается: |grad| = {d_a:e}");
        assert!(d_dt > 1e-6, "dt_bias не обучается: |grad| = {d_dt:e}");
        assert!(d_f > 1e-6, "f_proj.weight не обучается: |grad| = {d_f:e}");
        for (name, v) in [("a_log", d_a), ("dt_bias", d_dt), ("f_proj.weight", d_f)] {
            assert!(v.is_finite(), "градиент {name} нефинитен: {v}");
        }
    }

    /// Диагностика дефекта D1 (формула «до»): при инициализации сырой лог-decay
    /// `x = −exp(A_log)·softplus(f + dt)` лежит НИЖЕ `decay_min`, поэтому
    /// жёсткий `clamp` срезал 100 % элементов — и градиент по `a_log`/`f_proj`/
    /// `dt_bias` был ровно нулевым.
    #[test]
    fn hard_clamp_would_freeze_the_whole_branch() {
        let device = Device::flex();
        let cfg = test_cfg();
        let d_model = cfg.head_dim_total();
        let layer = Gdn2Layer::new(&cfg, d_model, &device);
        let x = input(&device, 1, 6, d_model);
        let h = cfg.n_heads;

        let f = layer.f_proj.forward(x).swap_dims(1, 2); // [B,H,S]
        let dt = layer.dt_bias.val().reshape([1, h, 1]);

        // (1) Исторический init: `a_log` был инициализирован в
        //     `exp(a_log_init) = 1`, а формула давала `A = exp(1) = e`.
        let a_hist = Tensor::<3>::ones([1, h, 1], &device) * std::f32::consts::E;
        let raw_hist = values((a_hist.neg() * softplus(f.clone() + dt.clone())).neg());
        let frozen_hist = raw_hist
            .iter()
            .filter(|v| -(**v) < cfg.decay_min as f32)
            .count();
        let frac_hist = frozen_hist as f32 / raw_hist.len() as f32;

        // (2) Текущий init: `a_log = a_log_init = 0` ⇒ `A = 1`.
        let a_now = layer.a_log.val().reshape([1, h, 1]).exp();
        let raw_now = values((a_now.neg() * softplus(f + dt)).neg());
        let frozen_now = raw_now
            .iter()
            .filter(|v| -(**v) < cfg.decay_min as f32)
            .count();
        let frac_now = frozen_now as f32 / raw_now.len() as f32;

        let stat = |raw: &[f32]| {
            (
                raw.iter().copied().fold(f32::INFINITY, f32::min),
                raw.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            )
        };
        let (lo_h, hi_h) = stat(&raw_hist);
        let (lo_n, hi_n) = stat(&raw_now);
        println!(
            "D1 before: decay_min = {}. Исторический init (A = e): |x| ∈ [{lo_h:.4}, {hi_h:.4}], \
             жёсткий clamp срезал бы {frozen_hist}/{} = {:.0}%. Текущий init (A = 1): \
             |x| ∈ [{lo_n:.4}, {hi_n:.4}], срез {frozen_now}/{} = {:.0}%",
            cfg.decay_min,
            raw_hist.len(),
            100.0 * frac_hist,
            raw_now.len(),
            100.0 * frac_now
        );
        // Историческая часть — регрессия: тогда срез был тотальным.
        assert!(
            frac_hist > 0.99,
            "исторический init: ожидался срез почти всех элементов, получено {:.0}%",
            100.0 * frac_hist
        );
        // С исправленной инициализацией (`A = 1`) срез больше не тотальный, но
        // всё ещё массовый: жёсткий clamp по-прежнему убил бы decay-ветку у
        // заметной доли голов — мягкое ограничение нужно и сейчас.
        assert!(
            frac_now > 0.25,
            "текущий init: жёсткий clamp срезал бы всего {:.0}% — тест перестал \
             воспроизводить проблему, проверьте init decay",
            100.0 * frac_now
        );
        assert!(
            hi_n > (-cfg.decay_min) as f32,
            "текущий init: max|x| = {hi_n:.4} не выходит за decay_min = {} — \
             ограничение вообще не задействовано",
            cfg.decay_min
        );
    }

    /// (б) Значения decay остаются внутри `[decay_min, decay_max]` и конечны
    /// при экстремальных логитах: `|f|` до `10^4`, `A = e^{±30}`, `dt = ±10^3`.
    #[test]
    fn decay_stays_in_range_for_extreme_logits() {
        let device = Device::flex();
        let cfg = test_cfg();
        let (h, s) = (cfg.n_heads, 3);
        // Логиты специально «рвут» обе границы: −10^4 (глубоко за нижней) и
        // +10^4 (за верхней), плюс типичные значения.
        let f_vals = [-1e4f32, -50.0, -1.884, 0.0, 50.0, 1e4];
        assert_eq!(f_vals.len(), h * s);
        let f = Tensor::<3>::from_data(TensorData::new(f_vals.to_vec(), [1, h, s]), &device);
        let a_log = Tensor::<1>::from_data(TensorData::new(vec![-30.0f32, 30.0], [h]), &device);
        let dt_bias = Tensor::<1>::from_data(TensorData::new(vec![-1e3f32, 1e3], [h]), &device);

        let gvals = values(log_decay(f, a_log, dt_bias, &cfg));
        let (lo, hi) = (cfg.decay_min as f32, cfg.decay_max as f32);
        for v in &gvals {
            assert!(
                v.is_finite(),
                "g = {v} не конечно при экстремальных логитах"
            );
            assert!(
                *v >= lo && *v <= hi,
                "g = {v} вышло из [{lo}, {hi}] при экстремальных логитах"
            );
        }
        println!("D1 extremes: g = {gvals:?} ⊂ [{lo}, {hi}]");
    }

    /// ЭТАЛОН ≡ РЕАЛИЗАЦИЯ: f64-формула `si_core::math::decay::soft_clamp` и
    /// тензорный `si_model::nn::gdn2::soft_clamp` (f32) обязаны совпадать —
    /// на si-core опираются `verify-math`, сверка chunked ≡ recurrent и
    /// Lean-оценки, поэтому расхождение делает эти сверки недействительными.
    ///
    /// Сверяются обе ступени: чистая функция `soft_clamp` и полная цепочка
    /// `log_decay` (с `a_log`, `f`, `dt_bias`), включая крайние аргументы
    /// `x = −1e6, −1e3, −3, −1.884, 0, 3`.
    #[test]
    fn scalar_reference_matches_tensor_implementation() {
        use si_core::math::decay as reference;

        let device = Device::flex();
        let (lo, hi) = (-0.5f64, 0.0f64);
        // Крайние точки + равномерная сетка вокруг инициализации и обеих границ.
        let mut xs = vec![-1e6f64, -1e3, -88.0, -3.0, -1.884, -1.0, -0.25, -0.1, 3.0];
        xs.extend((0..=200).map(|i| -6.0 + 6.0 * i as f64 / 200.0));

        let xs32: Vec<f32> = xs.iter().map(|v| *v as f32).collect();
        let n = xs32.len();
        let t = Tensor::<3>::from_data(TensorData::new(xs32, [1, 1, n]), &device);
        let got = values(soft_clamp(t, lo, hi));

        let mut max_abs = 0.0f64;
        // Относительная сверка осмысленна там, где `g` не «пылинка»: у самой
        // верхней границы (`g ≈ −1e-3` при диапазоне 0.5) f32 теряет точность
        // на вычитании `S(β(x−lo)) − S(β(x−hi))`, оба слагаемых ~7 — это
        // обусловленность вычитания, а не расхождение формул. Там сверяем
        // абсолютную величину (она та же `≤ 1e-6`).
        let mut max_rel = 0.0f64;
        let mut worst = (0.0f64, 0.0f64, 0.0f64);
        for (i, x) in xs.iter().enumerate() {
            let want = reference::soft_clamp(*x, lo, hi);
            let diff = (got[i] as f64 - want).abs();
            if diff > max_abs {
                max_abs = diff;
                worst = (*x, want, got[i] as f64);
            }
            assert!(
                diff <= 1e-6,
                "soft_clamp({x}): эталон {want}, реализация {}, |Δ| = {diff:e}",
                got[i]
            );
            if want.abs() >= 0.05 {
                max_rel = max_rel.max(diff / want.abs());
            }
        }
        assert!(
            max_rel <= 1e-6,
            "относительное расхождение эталона и реализации {max_rel:e} > 1e-6"
        );

        // Вторая ступень: полная цепочка log_decay (a_log, f, dt_bias).
        let cfg = test_cfg();
        let h = cfg.n_heads;
        let (s, a_vals, d_vals) = (3usize, [1.0f32, -0.4], [0.0f32, 0.3]);
        let f_raw = [-1e4f32, -1.884, 0.0, 1e4, -0.5, 2.0];
        let f = Tensor::<3>::from_data(TensorData::new(f_raw.to_vec(), [1, h, s]), &device);
        let a_log = Tensor::<1>::from_data(TensorData::new(a_vals.to_vec(), [h]), &device);
        let dt_bias = Tensor::<1>::from_data(TensorData::new(d_vals.to_vec(), [h]), &device);
        let g = values(log_decay(f, a_log, dt_bias, &cfg));

        let mut max_abs_chain = 0.0f64;
        for kh in 0..h {
            for kt in 0..s {
                let want = reference::log_decay(
                    a_vals[kh] as f64,
                    f_raw[kh * s + kt] as f64,
                    d_vals[kh] as f64,
                    cfg.decay_min,
                    cfg.decay_max,
                );
                let got = g[kh * s + kt] as f64;
                max_abs_chain = max_abs_chain.max((got - want).abs());
                assert!(
                    (got - want).abs() <= 1e-6,
                    "log_decay(a_log={}, f={}, dt={}): эталон {want}, реализация {got}",
                    a_vals[kh],
                    f_raw[kh * s + kt],
                    d_vals[kh]
                );
            }
        }
        println!(
            "D1 эквивалентность: сетка {} точек, max |Δ| = {max_abs:.3e}, max rel = {max_rel:.3e} \
             (худшая точка x = {:.6}: эталон {:.9}, реализация {:.9}); цепочка log_decay: \
             max |Δ| = {max_abs_chain:.3e}",
            n, worst.0, worst.1, worst.2
        );
    }

    /// Smooth-clamp — строго возрастающая функция на всём ℝ: производная
    /// положительна везде (кроме предела x → ±∞), поэтому «мёртвой зоны» нет.
    #[test]
    fn soft_clamp_is_monotone_and_inside_range() {
        let device = Device::flex();
        let (lo, hi) = (-0.5f64, 0.0f64);
        let line = |xs: &[f32]| -> Vec<f32> {
            let t = Tensor::<3>::from_data(TensorData::new(xs.to_vec(), [1, 1, xs.len()]), &device);
            values(soft_clamp(t, lo, hi))
        };

        // Плотная сетка вокруг инициализации (x ≈ −1.884) и обеих границ.
        let xs: Vec<f32> = (0..=200).map(|i| -5.0 + 5.0 * i as f32 / 200.0).collect();
        let gs = line(&xs);
        for (i, (x, g)) in xs.iter().zip(gs.iter()).enumerate() {
            assert!(
                (*g as f64) > lo && (*g as f64) < hi,
                "soft_clamp({x}) = {g} вне ({lo}, {hi})"
            );
            if i > 0 {
                assert!(
                    *g > gs[i - 1],
                    "soft_clamp не строго возрастает при x = {x}"
                );
            }
        }

        // Локальная производная в точке инициализации не нулевая (жёсткий clamp
        // дал бы ровно 0). Шаг 1e-3 — на порядки больше f32-шума.
        let h = 1e-3f32;
        let x0 = -1.884f32;
        let (a, b) = (line(&[x0 - h])[0], line(&[x0 + h])[0]);
        let deriv = (b - a) / (2.0 * h);
        println!("D1: d soft_clamp/dx при x = {x0} ≈ {deriv:.4e} (жёсткий clamp: 0)");
        assert!(
            deriv > 1e-3,
            "производная decay-параметризации почти нулевая: {deriv:e}"
        );

        // На «полке» (у самой нижней границы) значение прижато к lo.
        let deep = line(&[-1e6])[0];
        assert!(
            (deep as f64 - lo).abs() < 1e-6,
            "при x → −∞ soft_clamp = {deep}, ожидалось ≈ {lo}"
        );
    }
}
