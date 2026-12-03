//! # si-model — архитектура SPATIAL INTELLIGENCE на Burn
//!
//! ## Что здесь реализовано
//!
//! ```text
//! tokens ─┐                         tied lm_head (embed.weightᵀ)
//!         ├─ Embedding ─ [блок 0..core) ─┬───┴─ loop(core)^R ─ [блоки core..n) ─ RMSNorm
//! images ─┴─ SigLIP-2 (frozen) ─ adapter ─┘        ▲            ▲
//!                                                 AdaLN      DCA (история слоёв)
//! ```
//!
//! * [`nn::gdn2`] — Gated DeltaNet-2: **два** пути, математически тождественных
//!   (Lean `chunked_eq_recurrent`, T2.MAIN):
//!   - [`nn::gdn2::chunkwise`] — тренировочный, WY-форма, параллельный по чанку;
//!   - [`nn::gdn2::recurrent`] — инференс, шаг за шагом, O(1) state.
//! * [`nn::attention`] — full attention (GQA + RoPE) на каждом `full_attention_interval`
//!   слое (гибрид 3:1, как Qwen3.5-0.8B; SPEC §5).
//! * [`nn::dca`] — DeepCrossAttention: depth-wise attention по истории слоёв,
//!   identity при init (T4.1).
//! * [`nn::loop_core`] — recurrent loop: общий core-блок, `R` итераций,
//!   Loop Conditioning (AdaLN) и History State (lag-1 difference).
//! * [`vision`] — замороженный SigLIP-2 + pixel-shuffle + 2-слойный MLP-проектор.
//!
//! ## Границы ответственности
//!
//! Этот крейт **не** содержит оптимизатора, датасета и цикла обучения — они в
//! `si-train`. Здесь только вычислительный граф модели и её состояние.
//!
//! ## Точность
//!
//! * блочные вычисления — в типе бэкенда (`bf16`/`f32`);
//! * state GDN-2 и decay — **всегда f32** (THEORY §2: fp32 для state обязательно);
//! * `g` ограничен **мягко** (гладкий `soft_clamp` в `[decay_min, decay_max]`,
//!   `nn::gdn2::soft_clamp`) — обязательная защита от переполнения `exp` при
//!   переносе на f32/bf16 (см. `si_core::math::chunk`, раздел «Численная
//!   оговорка»), при этом градиент по `a_log`/`f_proj`/`dt_bias` живой;
//!   f64-эталон той же формулы — `si_core::math::decay::soft_clamp`.

#![warn(missing_debug_implementations)]

pub mod error;
pub mod model;
pub mod nn;
pub mod ops;
pub mod state;
pub mod vision;

pub use error::ModelError;
pub use model::{ModelBatch, ParamSummary, SpatialIntel, estimate_params};
pub use state::{Gdn2State, KvCache, ModelState};
