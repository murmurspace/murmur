//! Recurrent Loop: повторное использование общего core-блока.
//!
//! ## Что именно делает loop (и чего он не делает)
//!
//! Loop увеличивает **вычислительную глубину** при почти неизменном числе
//! параметров: один и тот же набор весов применяется `R` раз к меняющемуся
//! скрытому состоянию (SPEC §3.3). Это **не** параллельный перебор вариантов:
//! одна траектория, `R` уточнений.
//!
//! Формально это `Loop.loop Block R h₀` в Lean, с доказанными:
//! * `loop_bound` (T3.1) — геометрическая граница роста при `κ < 1`;
//! * `loop_causal` (T3.2) — выход итерации зависит только от входов до неё.
//!
//! ## Тренировочные требования (THEORY §2, реализованы здесь)
//!
//! * LR warmup ≥ 1000 шагов — без него collapse exit-гейта (проверяется в
//!   `si-train`, не здесь);
//! * learnable RMSNorm после каждой итерации — [`LoopCore::post_norm`];
//! * Loop Conditioning (AdaLN) — [`LoopModulation`];
//! * History State (lag-1 difference) — [`LoopCore::history_mix`];
//! * `R` берётся из `{2,3,4}` (`R = 1` схлопывает гейты), см. `LoopConfig`.

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation;

use si_core::config::{HistoryStateMode, LoopConditioning, ModelConfig};

use crate::nn::block::TransformerBlock;
use crate::nn::rmsnorm::{ModulatedRmsNorm, Modulation};

/// Модуляция одной итерации loop-а.
#[derive(Debug, Clone)]
pub struct LoopModulation {
    /// AdaLN-модуляция блока (`None` при `LoopConditioning::None`).
    pub block: Option<Modulation>,
    /// Скалярный embedding итерации (`None` при `LoopConditioning::None`).
    pub additive: Option<Tensor<3>>,
    /// `λ_r` для history state.
    pub history_lambda: Tensor<3>,
}

/// Ядро цикла: `R` итераций по общим блокам.
#[derive(Module, Debug)]
pub struct LoopCore {
    /// Переиспользуемые блоки (в порядке физического стека).
    pub blocks: Vec<TransformerBlock>,
    /// Эмбеддинг номера итерации.
    pub iter_emb: Embedding,
    /// MLP из эмбеддинга итерации в `2·d` (scale, shift).
    pub iter_mlp: Linear,
    /// `λ` history state (на голову/канал нет — один скаляр на итерацию).
    pub history_lambda: Param<Tensor<1>>,
    /// Нормировка после каждой итерации (learnable).
    pub post_norm: ModulatedRmsNorm,
    /// Exit-гейт: вероятность «выйти» после итерации (для entropy-регуляризации).
    pub exit_gate: Linear,
}

impl LoopCore {
    /// Создание ядра по конфигурации (`core_start..core_end` физических блоков).
    pub fn new(cfg: &ModelConfig, device: &Device) -> Self {
        let d = cfg.d_model;
        let blocks: Vec<TransformerBlock> = (cfg.rec.core_start..cfg.rec.core_end)
            .map(|i| TransformerBlock::new(cfg, i, device))
            .collect();
        // Максимальное число итераций: обучаемое + запас на экстраполяцию глубины
        // (THEORY §2: инференс за пределами тренировочной глубины — штатный режим).
        let max_iter = (cfg.rec.n_iter_train.max(cfg.rec.n_iter_eval) + 2).max(4);

        Self {
            blocks,
            iter_emb: EmbeddingConfig::new(max_iter, d).init(device),
            iter_mlp: LinearConfig::new(d, 2 * d)
                .with_bias(true)
                .with_initializer(Initializer::Zeros)
                .init(device),
            history_lambda: Param::from_tensor(Tensor::zeros([1], device)),
            post_norm: ModulatedRmsNorm::new(d, cfg.norm_eps, device),
            exit_gate: LinearConfig::new(d, 1)
                .with_bias(true)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    /// Модуляция для итерации `r` и батча `b`.
    pub fn modulation(&self, r: usize, batch: usize, cfg: &ModelConfig) -> LoopModulation {
        let d = cfg.d_model;
        let device = self.iter_emb.devices()[0].clone();
        let lambda_val = self.history_lambda.val().exp().reshape([1, 1, 1]);

        match cfg.rec.conditioning {
            LoopConditioning::None => LoopModulation {
                block: None,
                additive: None,
                history_lambda: lambda_val,
            },
            LoopConditioning::Additive => {
                // скалярный embedding итерации, прибавляемый к h
                // Embedding::forward в 0.22 принимает строго `Tensor<2, Int>`
                // ([batch, seq]) и возвращает `Tensor<3>` ([batch, seq, d]).
                let idx: Tensor<2, Int> =
                    Tensor::<1, Int>::from_ints([r as i32], &device).reshape([1, 1]);
                let e = self.iter_emb.forward(idx).reshape([1, 1, d]);
                LoopModulation {
                    block: None,
                    additive: Some(e.expand([batch, 1, d])),
                    history_lambda: lambda_val,
                }
            }
            LoopConditioning::AdaLn => {
                // Embedding::forward в 0.22 принимает строго `Tensor<2, Int>`
                // ([batch, seq]) и возвращает `Tensor<3>` ([batch, seq, d]).
                let idx: Tensor<2, Int> =
                    Tensor::<1, Int>::from_ints([r as i32], &device).reshape([1, 1]);
                let e = self.iter_emb.forward(idx).reshape([1, 1, d]);
                let ab = self.iter_mlp.forward(e); // [1,1,2d]
                let scale = ab.clone().narrow(2, 0, d).expand([batch, 1, d]);
                let shift = ab.narrow(2, d, d).expand([batch, 1, d]);
                LoopModulation {
                    block: Some(Modulation { scale, shift }),
                    additive: None,
                    history_lambda: lambda_val,
                }
            }
        }
    }

    /// History state: `h + λ·(h_prev − h_prev2)` (lag-1 difference) или
    /// `h + λ·h_prev` — по `cfg.rec.history`.
    fn history_mix(
        &self,
        h: Tensor<3>,
        prev: Option<&Tensor<3>>,
        prev2: Option<&Tensor<3>>,
        lambda: &Tensor<3>,
        mode: HistoryStateMode,
    ) -> Tensor<3> {
        match (mode, prev, prev2) {
            (HistoryStateMode::None, _, _) => h,
            (HistoryStateMode::Hidden, Some(p), _) => h + p.clone() * lambda.clone(),
            (HistoryStateMode::LagOneDifference, Some(p), Some(p2)) => {
                h + (p.clone() - p2.clone()) * lambda.clone()
            }
            // На первой итерации разность недоступна — вклад равен нулю.
            _ => h,
        }
    }

    /// Хвост одной итерации: learnable post-norm → history state.
    ///
    /// Вынесен отдельным методом, потому что его вызывают **два** пути:
    /// обычный forward ([`LoopCore::forward`]) и сегментный рекомпьют
    /// (`model.rs`, политика [`si_core::config::Recompute::EveryIteration`]).
    /// Гипотеза `hderiv` леммы `recompute_eq_grad` (`lean/…/Recompute.lean`)
    /// требует, чтобы pass-1 и pass-2 шли **одним** вычислительным путём —
    /// поэтому код хвоста живёт здесь в единственном экземпляре.
    ///
    /// * `x` — выход последнего core-блока итерации;
    /// * `prev`/`prev2` — выходы прошлой и позапрошлой итераций (для
    ///   [`HistoryStateMode::LagOneDifference`]);
    /// * `lambda` — `λ_r` history state (`[1,1,1]`, из [`LoopCore::history_lambda`]).
    pub fn iteration_tail(
        &self,
        x: Tensor<3>,
        prev: Option<&Tensor<3>>,
        prev2: Option<&Tensor<3>>,
        lambda: &Tensor<3>,
        mode: HistoryStateMode,
    ) -> Tensor<3> {
        // learnable нормировка после итерации
        let x = self.post_norm.forward(x, None);
        // history state
        self.history_mix(x, prev, prev2, lambda, mode)
    }

    /// Прямой проход `R` итераций.
    ///
    /// * `h : [B, S, D]` — вход ядра;
    /// * `history` — выходы предыдущих (внешних) слоёв для DCA;
    /// * `n_iter` — число итераций (может отличаться от тренировочного).
    ///
    /// Возвращает `(h_R, exit_logits)`; `exit_logits : [B, S, R]` нужны для
    /// entropy/KL-регуляризации выхода (THEORY §2, `β = 0.15`).
    pub fn forward(
        &self,
        h: Tensor<3>,
        cfg: &ModelConfig,
        mask: Tensor<4, Bool>,
        mut history: Vec<Tensor<3>>,
        n_iter: usize,
    ) -> (Tensor<3>, Tensor<3>) {
        let [b, _s, _d] = h.dims();
        let mut cur = h;
        let mut prev: Option<Tensor<3>> = None;
        let mut prev2: Option<Tensor<3>> = None;
        let mut exits: Vec<Tensor<3>> = Vec::with_capacity(n_iter);

        for r in 0..n_iter {
            let m = self.modulation(r, b, cfg);

            // скалярный additive conditioning
            let mut x = cur.clone();
            if let Some(add) = &m.additive {
                x = x + add.clone();
            }

            for blk in &self.blocks {
                x = blk.forward(
                    x,
                    cfg,
                    mask.clone(),
                    &history,
                    m.block.clone(),
                );
                history.push(x.clone());
            }

            // хвост итерации: post-norm + history state (общий код с рекомпьютом)
            x = self.iteration_tail(
                x,
                prev.as_ref(),
                prev2.as_ref(),
                &m.history_lambda,
                cfg.rec.history,
            );

            // exit-гейт
            exits.push(self.exit_gate.forward(x.clone())); // [B,S,1]

            prev2 = prev;
            prev = Some(x.clone());
            cur = x;
        }

        let exit_logits = if exits.is_empty() {
            Tensor::zeros([b, 0, 1], &cur.device())
        } else {
            Tensor::cat(exits, 2)
        };
        (cur, exit_logits)
    }

    /// Распределение выхода после итераций (для мониторинга collapse-а гейта).
    ///
    /// `softmax` по оси итераций; потеря — `β · H(exit)` (THEORY §2).
    pub fn exit_distribution(exit_logits: Tensor<3>) -> Tensor<3> {
        activation::softmax(exit_logits, 2)
    }
}
