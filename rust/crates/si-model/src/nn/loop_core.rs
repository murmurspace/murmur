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
use crate::state::LayerState;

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

/// Предел показателя `λ` history state перед `exp`.
///
/// `λ_r = exp(w_r)` — единственное место loop-а с неограниченным `exp`: параметр
/// `w_r` обучаемый и при большом LR (или после resume с испорченным состоянием
/// оптимизатора) уходит в сотни, а `exp(89)` в f32 уже `inf`. Дальше `inf`
/// попадает в `history_mix` (`h + inf · (h_prev − h_prev2)`), оттуда в exit-гейт
/// и в лосс — то есть `inf · 0 = NaN` в самом дорогом месте шага.
///
/// Ограничение показателя `±8` даёт `λ ∈ [3.35e-4, 2981]`: «выключить» передачу
/// истории и «усилить» её на три порядка по-прежнему можно, а переполнения нет
/// ни при каком значении параметра (в том числе `±inf`/`NaN → clamp`).
pub const HISTORY_LAMBDA_LOG_CLAMP: f32 = 8.0;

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
        // `exp` ограничен по показателю: см. [`HISTORY_LAMBDA_LOG_CLAMP`] —
        // `inf`/`NaN` в `λ_r` невозможны ни при каком значении параметра.
        let lambda_val = self
            .history_lambda
            .val()
            .clamp(-HISTORY_LAMBDA_LOG_CLAMP, HISTORY_LAMBDA_LOG_CLAMP)
            .exp()
            .reshape([1, 1, 1]);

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

    /// Логит exit-гейта для скрытого состояния `h : [B,S,D]`.
    ///
    /// **Единственная** точка применения гейта: её используют обычный forward
    /// ([`LoopCore::forward_with_exit`]) и сегмент `Exit` рекомпьют-пути
    /// (`model.rs`). Вторая реализация недопустима: гипотеза `hderiv` леммы
    /// `recompute_eq_grad` требует одного вычислительного пути в обоих проходах.
    ///
    /// Возвращает `[B, S, 1]` — логит «выйти после этой итерации».
    pub fn exit_logit(&self, h: Tensor<3>) -> Tensor<3> {
        self.exit_gate.forward(h)
    }

    /// Распределение выхода после итераций (для мониторинга collapse-а гейта).
    ///
    /// `softmax` по оси итераций; потеря — `β · H(exit)` (THEORY §2).
    pub fn exit_distribution(exit_logits: Tensor<3>) -> Tensor<3> {
        activation::softmax(exit_logits, 2)
    }

    /// Прямой проход `R` итераций.
    ///
    /// * `h : [B, S, D]` — вход ядра;
    /// * `history` — выходы предыдущих (внешних) слоёв для DCA;
    /// * `n_iter` — число итераций (может отличаться от тренировочного).
    ///
    /// Возвращает `(h_R, exit_logits)`; `exit_logits : [B, S, R]` нужны для
    /// entropy/KL-регуляризации выхода (THEORY §2, `β = 0.15`).
    ///
    /// Это вариант «exit-гейт нужен всегда» — для инференса/диагностики. В
    /// тренировочном пути см. [`LoopCore::forward_with_exit`]: при `β = 0` он
    /// **не строит** ни одного узла под гейт.
    pub fn forward(
        &self,
        h: Tensor<3>,
        cfg: &ModelConfig,
        mask: Tensor<4, Bool>,
        history: Vec<Tensor<3>>,
        n_iter: usize,
    ) -> (Tensor<3>, Tensor<3>) {
        let (hidden, exits) = self.forward_with_exit(h, cfg, mask, history, n_iter, true);
        let exits = exits.unwrap_or_else(|| {
            // Недостижимо (`want_exit = true`), но `Option` в контракте: пустой
            // тензор `[B, 0, 1]` — корректная форма «итераций нет».
            Tensor::zeros([hidden.dims()[0], 0, 1], &hidden.device())
        });
        (hidden, exits)
    }

    /// То же, что [`LoopCore::forward`], но `want_exit = false` **не считает**
    /// exit-гейт вовсе.
    ///
    /// Зачем флаг: терм `β · H(exit)` в лоссе существует только при `β > 0`
    /// ([`si_core::config::LoopConfig::exit_entropy_weight`]). Линейный слой
    /// гейта на каждой итерации — это `R` узлов графа `[B,S,D] → [B,S,1]` и
    /// `R` активаций, которые при `β = 0` никто не прочитает; в цикле обучения
    /// такие «сиротские» узлы живут до `backward` и стоят памяти (perf-mem-ce
    /// §2.3). Поэтому модель спрашивает гейт только когда он нужен.
    pub fn forward_with_exit(
        &self,
        h: Tensor<3>,
        cfg: &ModelConfig,
        mask: Tensor<4, Bool>,
        mut history: Vec<Tensor<3>>,
        n_iter: usize,
        want_exit: bool,
    ) -> (Tensor<3>, Option<Tensor<3>>) {
        let b = h.dims()[0];
        let mut cur = h;
        let mut prev: Option<Tensor<3>> = None;
        let mut prev2: Option<Tensor<3>> = None;
        let mut exits: Vec<Tensor<3>> = Vec::with_capacity(if want_exit { n_iter } else { 0 });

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

            // exit-гейт — только если он реально нужен лоссу
            if want_exit {
                exits.push(self.exit_logit(x.clone())); // [B,S,1]
            }

            prev2 = prev;
            prev = Some(x.clone());
            cur = x;
        }

        let exit_logits = if !want_exit {
            None
        } else if exits.is_empty() {
            Some(Tensor::zeros([b, 0, 1], &cur.device()))
        } else {
            Some(Tensor::cat(exits, 2))
        };
        (cur, exit_logits)
    }

    /// Декод-путь ядра: `R` итераций над **одним** токеном.
    ///
    /// Последовательный двойник [`Self::forward_with_exit`] (без exit-гейта: на
    /// инференсе он не нужен, см. `want_exit = false`). Отличия только в том,
    /// что вместо полной последовательности приходит `[B, 1, D]`, а состояние
    /// каждого core-блока живёт **на пару (итерация, блок)**:
    /// `states[r][j]` — состояние блока `j` на итерации `r`.
    ///
    /// Почему именно так, а не «одно состояние на блок»: ядро применяет те же
    /// веса `R` раз к разным скрытым состояниям, и у GDN-2 состояние — часть
    /// функции, а не кэш. Одно общее состояние сделало бы итерацию `r`
    /// продолжением рекуррентной цепочки итерации `r−1` **того же токена**, а
    /// полный forward так не делает (у него `R` независимых проходов). Это же
    /// относится и к KV-кэшам attention-слоёв внутри ядра: итерация `r` обязана
    /// видеть только свои ключи (см. `crate::state`).
    ///
    /// `history` — выходы предыдущих слоёв для DCA: пополняется по ходу
    /// итераций ровно так же, как в [`Self::forward_with_exit`], чтобы номера
    /// слотов DCA совпадали.
    pub fn forward_decode(
        &self,
        h: Tensor<3>,
        cfg: &ModelConfig,
        mut history: Vec<Tensor<3>>,
        n_iter: usize,
        states: &mut [Vec<LayerState>],
        pos: usize,
    ) -> Tensor<3> {
        let b = h.dims()[0];
        assert!(
            states.len() >= n_iter,
            "forward_decode: состояние выделено на {} итераций, запрошено {n_iter}",
            states.len()
        );
        let mut cur = h;
        let mut prev: Option<Tensor<3>> = None;
        let mut prev2: Option<Tensor<3>> = None;

        for (r, row) in states.iter_mut().enumerate().take(n_iter) {
            let m = self.modulation(r, b, cfg);

            // скалярный additive conditioning
            let mut x = cur.clone();
            if let Some(add) = &m.additive {
                x = x + add.clone();
            }

            for (st, blk) in row.iter_mut().zip(self.blocks.iter()) {
                x = blk.forward_decode(x, cfg, &history, m.block.clone(), st, pos);
                history.push(x.clone());
            }

            // хвост итерации: общий код с полным путём (post-norm + history state)
            x = self.iteration_tail(
                x,
                prev.as_ref(),
                prev2.as_ref(),
                &m.history_lambda,
                cfg.rec.history,
            );

            prev2 = prev;
            prev = Some(x.clone());
            cur = x;
        }
        cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `λ_r = exp(w_r)` не должен давать `inf` ни при каком значении параметра.
    ///
    /// Проверка численной устойчивости: `w = ±1e30` (после неудачного шага
    /// оптимизатора или resume с испорченным состоянием). Без clamp `exp` даёт
    /// `inf`, дальше `h + inf · (h_prev − h_prev2)` — `inf`, и exit-гейт получает
    /// `inf`, а лосс — `NaN` через `0 · inf` в маскированных позициях.
    #[test]
    fn history_lambda_never_overflows() {
        let cfg = ModelConfig::prototype();
        let device = Device::flex();
        let mut core = LoopCore::new(&cfg, &device);

        for log_lambda in [0.0f32, 1e30, -1e30, f32::MAX, f32::MIN] {
            core.history_lambda =
                Param::from_tensor(Tensor::<1>::from_floats([log_lambda], &device));
            let m = core.modulation(0, 2, &cfg);
            let lambda: f32 = m
                .history_lambda
                .clone()
                .reshape([1])
                .into_scalar::<f32>();
            assert!(
                lambda.is_finite() && lambda > 0.0,
                "λ = exp({log_lambda}) = {lambda}: обязана остаться конечной и положительной"
            );
            // Верхняя граница clamp-а: exp(8) = 2980.958.
            assert!(
                lambda <= HISTORY_LAMBDA_LOG_CLAMP.exp() + 1e-3,
                "λ = {lambda} вышла за clamp exp({HISTORY_LAMBDA_LOG_CLAMP})"
            );
        }
    }

    /// Поляризованный exit-гейт (`p = 1`, `p = 0`) — штатное состояние, а не
    /// вырожденный вход: распределение обязано быть `[1, 0]` без `NaN`.
    ///
    /// Это тот же вход, на котором наивная энтропия `Σ p · ln p` даёт
    /// `0 · (−inf) = NaN`; проверка здесь фиксирует поведение `softmax`-пути
    /// (`exit_distribution`), на который опирается терм `β · H(exit)`.
    #[test]
    fn exit_distribution_handles_polarised_gate() {
        let device = Device::flex();
        // 3 итерации: 1-я доминирует, остальные — на дне f32 (`exp(-100) = 0`).
        let logits = Tensor::<3>::from_floats([[[0.0f32, -100.0, -100.0]]], &device);
        let p: Vec<f32> = LoopCore::exit_distribution(logits)
            .reshape([3])
            .into_data()
            .try_to_vec_as::<f32>()
            .expect("чтение распределения");
        assert!(
            p.iter().all(|v| v.is_finite()),
            "распределение выхода содержит нефинитные значения: {p:?}"
        );
        assert!((p[0] - 1.0).abs() < 1e-6, "p[0] = {}", p[0]);
        // Хвост — денормаль f32 (`exp(-100) ≈ 3.7e-44`), а не ноль: он не
        // должен ни переполнить `ln p`, ни дать `0 · (−inf)`.
        assert!(p[1] < 1e-30 && p[2] < 1e-30, "хвост обязан быть пренебрежим: {p:?}");
    }
}
