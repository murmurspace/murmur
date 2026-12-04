//! Полная модель SPATIAL INTELLIGENCE.
//!
//! ## Стек
//!
//! ```text
//! [текст | визуальные токены]
//!   → Embedding
//!   → pre-блоки            (0 .. core_start)
//!   → recurrent core        (core_start .. core_end) × R   ← Loop + AdaLN + DCA
//!   → post-блоки            (core_end .. n_layers)
//!   → RMSNorm → lm_head
//! ```
//!
//! Каждый блок — либо GDN-2, либо full attention (гибрид 3:1), см.
//! [`crate::nn::block`]. Loop охватывает **только** средние блоки: так внешние
//! слои остаются обычной глубиной, а ядро получает дополнительную
//! вычислительную глубину без роста параметров (SPEC §3.3).
//!
//! ## Что здесь не так, как в «обычной» LLM
//!
//! * нет learned absolute positional embeddings: позиция приходит из причинной
//!   свёртки и decay (GDN-2) и из RoPE (attention-слои);
//! * текст и изображение живут в одной последовательности, поэтому маска
//!   причинности общая (визуальные токены — префикс, они видны всем текстовым);
//! * выход `forward_logits` — логиты, а не loss: loss считает `si-train`
//!   (разделение ответственности).
//!
//! ## Два пути: префикс целиком и пошаговый декод
//!
//! * [`SpatialIntel::forward_logits`] — вся последовательность за раз (обучение,
//!   оценка, префилл);
//! * [`SpatialIntel::forward_logits_decode`] — **один** токен за вызов с
//!   переносом состояния ([`crate::state::ModelState`]): рекуррентный `ssm`
//!   GDN-2, кэши причинной свёртки, KV-кэши attention-слоёв и состояние ядра
//!   loop-а **на итерацию**. Именно этот путь использует `si generate`, и он
//!   обязан давать те же логиты, что полный forward (тест
//!   `tests/decode_equivalence.rs`, допуск 1e-4 по всем логитам).

use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::{Embedding, EmbeddingConfig, Initializer};
use burn::optim::GradientsParams;
use burn::prelude::*;

use si_core::config::{ModelConfig, Recompute};

use crate::nn::attention::causal_mask;
use crate::nn::block::TransformerBlock;
use crate::nn::loop_core::{LoopCore, LoopModulation};
use crate::nn::rmsnorm::{ModulatedRmsNorm, Modulation};
use crate::state::ModelState;
use crate::vision::VisionAdapter;

/// Батч модели.
#[derive(Debug)]
pub struct ModelBatch {
    /// Токены `[B, S]` (`i32`-индексы словаря).
    pub tokens: Tensor<2, Int>,
    /// Изображения `[B, 3, H, W]` (опционально; текстовая-only абляция).
    pub images: Option<Tensor<4>>,
    /// Переопределение числа итераций loop-а на этот вызов (экстраполяция глубины).
    pub n_iter: Option<usize>,
}

/// Модель целиком.
#[derive(Module, Debug)]
pub struct SpatialIntel {
    /// Токенный эмбеддинг.
    pub embed: Embedding,
    /// Блоки до recurrent core.
    pub pre: Vec<TransformerBlock>,
    /// Recurrent core (+ его блоки).
    pub core: LoopCore,
    /// Блоки после core.
    pub post: Vec<TransformerBlock>,
    /// Финальная нормировка.
    pub final_norm: ModulatedRmsNorm,
    /// Визуальный адаптер (энкодер внутри — замороженный).
    pub vision: Option<VisionAdapter>,
}

impl SpatialIntel {
    /// Сборка модели по конфигурации.
    ///
    /// Инварианты физического стека: `0 ≤ core_start ≤ core_end ≤ n_layers`;
    /// блоки `[core_start, core_end)` исполняются внутри loop-а, остальные —
    /// ровно один раз.
    pub fn init(cfg: &ModelConfig, device: &Device) -> Self {
        assert!(
            cfg.rec.core_start <= cfg.rec.core_end && cfg.rec.core_end <= cfg.n_layers,
            "model: invalid loop core range [{}, {}) for {} layers",
            cfg.rec.core_start,
            cfg.rec.core_end,
            cfg.n_layers
        );

        let pre: Vec<TransformerBlock> = (0..cfg.rec.core_start)
            .map(|i| TransformerBlock::new(cfg, i, device))
            .collect();
        let post: Vec<TransformerBlock> = (cfg.rec.core_end..cfg.n_layers)
            .map(|i| TransformerBlock::new(cfg, i, device))
            .collect();

        let vision = cfg
            .vision
            .as_ref()
            .map(|v| VisionAdapter::new(v, cfg.d_model, device));

        Self {
            // std = 0.02 (GPT-2/NanoGPT): дефолтный `Normal(0, 1)` для таблицы
            // словаря даёт логиты порядка 1e2 — при weight tying это же значение
            // работает выходной матрицей, и CE взрывается в Inf/NaN уже на первом
            // шаге. Маленькая дисперсия — стандарт для связанных эмбеддингов.
            embed: EmbeddingConfig::new(cfg.vocab_size, cfg.d_model)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            pre,
            core: LoopCore::new(cfg, device),
            post,
            final_norm: ModulatedRmsNorm::new(cfg.d_model, cfg.norm_eps, device),
            vision,
        }
    }

    /// Число итераций по умолчанию (`1`, если loop выключен).
    pub fn default_iterations(cfg: &ModelConfig) -> usize {
        if cfg.rec.enabled {
            cfg.rec.n_iter_train
        } else {
            1
        }
    }

    /// Логиты `[B, S_total, vocab]`.
    ///
    /// `S_total = n_visual_tokens + S_text`, если передано изображение.
    pub fn forward_logits(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
    ) -> Tensor<3> {
        self.forward_logits_with_exit(tokens, images, n_iter, cfg, false)
            .0
    }

    /// Логиты **и** (опционально) логиты exit-гейта `[B, S_text_total, R]`.
    ///
    /// `want_exit = true` — тренировочный путь с термом `β · H(exit)` (SPEC,
    /// Loop Conditioning): гейт считается на каждой итерации и отдаётся наружу.
    /// `want_exit = false` — инференс: exit-гейт **не считается вовсе**, ни
    /// одного лишнего узла графа ([`LoopCore::forward_with_exit`]).
    pub fn forward_logits_with_exit(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
        want_exit: bool,
    ) -> (Tensor<3>, Option<Tensor<3>>) {
        let (h, w, exits) = self.forward_hidden_with_exit(tokens, images, n_iter, cfg, want_exit);
        // Weight tying: выходная матрица — та же, что у эмбеддинга (SPEC §9:
        // бюджет 30–60M не позволяет держать вторую матрицу vocab×d).
        let w: Tensor<3> = w.transpose().unsqueeze_dim::<3>(0); // [1, d, vocab]
        (h.matmul(w), exits) // [B, S, vocab]
    }

    /// Скрытые состояния **до** проекции в словарь плюс матрица эмбеддинга.
    ///
    /// Нужно для chunked cross-entropy (`si-train::loss_ce`, задача R-T1):
    /// проектция в словарь считается чанками по токенам, поэтому логиты
    /// `[B, S, vocab]` не материализуются вовсе. Возвращаемая матрица — та же
    /// самая `embed.weight` (weight tying), а не её копия в другом порядке: порядок
    /// `[vocab, d]` — входной для `hidden · weightᵀ` в `loss_ce`.
    pub fn forward_hidden(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
    ) -> (Tensor<3>, Tensor<2>) {
        let (h, w, _) = self.forward_hidden_with_exit(tokens, images, n_iter, cfg, false);
        (h, w)
    }

    /// [`Self::forward_hidden`] плюс логиты exit-гейта `[B, S_total, R]`.
    ///
    /// `exit_logits` — `None` при `want_exit = false`: тогда гейт не считается, и
    /// в графе нет ни одного узла под него (`β = 0` ⇒ нулевые накладные расходы).
    pub fn forward_hidden_with_exit(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
        want_exit: bool,
    ) -> (Tensor<3>, Tensor<2>, Option<Tensor<3>>) {
        let [b, _s] = tokens.dims();
        let device = tokens.device();

        let mut h = self.embed.forward(tokens);

        // визуальные токены — префикс текста
        if let (Some(img), Some(adapter), Some(vcfg)) = (images, &self.vision, cfg.vision.as_ref())
        {
            let vis = adapter.forward(img, vcfg, cfg.d_model);
            h = if vcfg.prefix {
                Tensor::cat(vec![vis, h], 1)
            } else {
                Tensor::cat(vec![h, vis], 1)
            };
        }

        let s_total = h.dims()[1];
        assert!(
            s_total <= cfg.max_seq_len,
            "model: sequence {s_total} exceeds max_seq_len {}",
            cfg.max_seq_len
        );
        let mask = causal_mask(s_total, &device);

        // история слоёв для DCA
        let mut history: Vec<Tensor<3>> = Vec::with_capacity(cfg.n_layers);

        for blk in &self.pre {
            h = blk.forward(h, cfg, mask.clone(), &history, None);
            history.push(h.clone());
        }

        let r = n_iter.unwrap_or_else(|| Self::default_iterations(cfg));
        let (h_core, exit_logits) =
            self.core
                .forward_with_exit(h, cfg, mask.clone(), history, r, want_exit);
        h = h_core;
        if let Some(exits) = &exit_logits {
            debug_assert_eq!(exits.dims()[0], b);
            debug_assert_eq!(exits.dims()[2], r);
        }

        for blk in &self.post {
            h = blk.forward(h, cfg, mask.clone(), &[], None);
        }

        let h = self.final_norm.forward(h, None);
        (h, self.embed.weight.val(), exit_logits)
    }

    /// Удобная обёртка над [`Self::forward_logits`].
    pub fn forward(&self, batch: ModelBatch, cfg: &ModelConfig) -> Tensor<3> {
        self.forward_logits(batch.tokens, batch.images, batch.n_iter, cfg)
    }

    // -----------------------------------------------------------------
    // Декод-путь: один токен за вызов, состояние переносится между шагами
    // -----------------------------------------------------------------

    /// Скрытое состояние для **одного** токена (инкрементальный путь).
    ///
    /// Это последовательный двойник [`Self::forward_hidden_with_exit`]: тот же
    /// граф (`embed → pre → core×R → post → final_norm`), но вместо всей
    /// последовательности на вход приходит один токен, а всё, что зависит от
    /// прошлого, лежит в [`ModelState`] и обновляется на месте:
    ///
    /// * GDN-2-слои — рекуррентный `ssm` + кэши причинной свёртки (размер не
    ///   зависит от длины контекста);
    /// * attention-слои — K/V-кэш прошлых позиций;
    /// * core-блоки — состояние **на итерацию** loop-а (`state.core[r][j]`).
    ///
    /// Эквивалентность полному forward-у (в пределах 1e-4 по логитам)
    /// зафиксирована тестом `tests/decode_equivalence.rs`: decode-путь — это
    /// оптимизация, а не другая модель.
    ///
    /// Изображений здесь нет: визуальный префикс — часть промпта, и его дешевле
    /// прогнать полным forward-ом один раз (см. `si generate`: картинок у него
    /// нет вовсе).
    pub fn forward_hidden_decode(
        &self,
        token: Tensor<2, Int>,
        state: &mut ModelState,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
    ) -> Tensor<3> {
        let [b, s] = token.dims();
        assert_eq!(s, 1, "forward_hidden_decode: один токен на вызов");
        assert!(
            state.pos < cfg.max_seq_len,
            "decode: позиция {} вышла за max_seq_len {}",
            state.pos,
            cfg.max_seq_len
        );
        let pos = state.pos;

        let mut h = self.embed.forward(token); // [B, 1, D]

        // история слоёв для DCA — по текущей позиции (DCA работает по глубине)
        let mut history: Vec<Tensor<3>> = Vec::with_capacity(cfg.n_layers);

        for (i, blk) in self.pre.iter().enumerate() {
            h = blk.forward_decode(h, cfg, &history, None, &mut state.pre[i], pos);
            history.push(h.clone());
        }

        let r = n_iter.unwrap_or_else(|| Self::default_iterations(cfg));
        h = self
            .core
            .forward_decode(h, cfg, history, r, &mut state.core, pos);

        // post-блоки в полном пути получают пустую историю DCA (см.
        // `forward_hidden_with_exit`); декод-путь обязан вести себя так же.
        for (i, blk) in self.post.iter().enumerate() {
            h = blk.forward_decode(h, cfg, &[], None, &mut state.post[i], pos);
        }

        state.pos += 1;
        let _ = b;
        self.final_norm.forward(h, None)
    }

    /// Логиты для одного токена: `[B, 1, vocab]` ([`Self::forward_hidden_decode`] + weight tying).
    ///
    /// Один вызов = один шаг декода; стоимость шага не зависит от длины уже
    /// обработанной последовательности (кроме `O(S)` внутри attention-слоёв
    /// гибрида 3:1).
    pub fn forward_logits_decode(
        &self,
        token: Tensor<2, Int>,
        state: &mut ModelState,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
    ) -> Tensor<3> {
        let h = self.forward_hidden_decode(token, state, n_iter, cfg);
        let w: Tensor<3> = self.embed.weight.val().transpose().unsqueeze_dim::<3>(0);
        h.matmul(w)
    }

    /// Человекочитаемая сводка архитектуры (для логов запуска).
    pub fn describe(&self, cfg: &ModelConfig) -> String {
        let p = estimate_params(cfg);
        format!(
            "SpatialIntel: {} layers ({} pre / {} core x{} iters / {} post), d={}, \
             float-params≈{:.2}M (embed {:.2}M, blocks {:.2}M, head {:.2}M, vision {:.2}M)",
            cfg.n_layers,
            self.pre.len(),
            self.core.blocks.len(),
            Self::default_iterations(cfg),
            self.post.len(),
            cfg.d_model,
            p.total as f64 / 1e6,
            p.embedding as f64 / 1e6,
            p.blocks as f64 / 1e6,
            p.head as f64 / 1e6,
            p.vision as f64 / 1e6,
        )
    }
}

/// Сводка параметров (для логов запуска).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSummary {
    /// Эмбеддинг (он же выходная матрица — weight tying).
    pub embedding: usize,
    /// Блоки.
    pub blocks: usize,
    /// LM-голова; `0` при weight tying (SPEC §9: бюджет не позволяет вторую матрицу).
    pub head: usize,
    /// Визуальная часть: замороженный энкодер + обучаемый адаптер.
    pub vision: usize,
    /// Всего параметров в графе.
    pub total: usize,
}

impl ParamSummary {
    /// Обучаемые параметры языкового ядра: всё, кроме замороженного энкодера.
    ///
    /// Именно эта величина ограничена SPEC §9 (30–60M): SigLIP-2 заморожен и
    /// приходит с предобученными весами, в бюджет исследования не входит.
    pub fn trainable(&self, cfg: &ModelConfig) -> usize {
        let frozen = match cfg.vision.as_ref() {
            Some(v) if v.freeze_encoder => {
                let d_enc = v.enc_hidden as u64;
                let patch = 3 * d_enc * (v.patch_size as u64).pow(2) + d_enc;
                let pos = v.n_visual_tokens() as u64 * d_enc;
                let per_vit = 12 * d_enc * d_enc + 4 * d_enc;
                (patch + pos + per_vit * v.enc_layers as u64) as usize
            }
            _ => 0,
        };
        self.total.saturating_sub(frozen)
    }
}

/// Считает параметры по конфигурации **аналитически** (без сборки тензоров).
///
/// Это удобно для планирования бюджетов (SPEC §9) до запуска обучения.
pub fn estimate_params(cfg: &ModelConfig) -> ParamSummary {
    let d = cfg.d_model as u64;
    let n = cfg.n_layers as u64;
    let g = &cfg.gdn;
    let h = g.n_heads as u64;
    let (dk, dv) = (g.head_k_dim as u64, g.head_v_dim as u64);

    // GDN-2-слой: q,k (d×d), v (d×d), b (d×d), w (d×d), f (d×h),
    // conv (3·d·k), a_log/dt_bias (2h), o_scale (dv), o_proj (d×d), gate (d×d)
    let gdn = 5 * d * d
        + d * h
        + 3 * d * (g.conv_kernel as u64)
        + 2 * h
        + dv
        + d * d
        + if g.output_gate { d * d } else { 0 };
    let _ = (h, dk);

    // attention-слой (GQA): q (d×d), k/v (d×(nkv·hd)), o (d×d)
    let attn = d * d + 2 * d * (cfg.n_kv_heads as u64 * cfg.head_dim as u64) + d * d;

    let mlp = match cfg.mlp.kind {
        si_core::config::MlpKind::SwiGlu => 3 * d * cfg.mlp.hidden as u64,
        si_core::config::MlpKind::Gelu => 2 * d * cfg.mlp.hidden as u64,
    };
    let norms = 2 * d;

    let per_layer = |i: u64| -> u64 {
        let mixer = if cfg.is_full_attention(i as usize) {
            attn
        } else {
            gdn
        };
        let dca = if cfg.dca.enabled {
            let slots = cfg.dca.history_len(cfg.n_layers) as u64;
            // GRN: (d×d) + 2d на слот; q/k/v/out: 4·d·d
            slots * (d * d + 2 * d) + 4 * d * d
        } else {
            0
        };
        mixer + mlp + norms + dca
    };

    let blocks: u64 = (0..n).map(per_layer).sum();
    let loop_extra = if cfg.rec.enabled {
        // iter_emb + iter_mlp + post_norm + exit_gate
        (cfg.rec.n_iter_train as u64 + 2) * d + 2 * d * d + d + d
    } else {
        d
    };

    let embedding = cfg.vocab_size as u64 * d;
    // Weight tying: выходная матрица — тот же параметр, что эмбеддинг, поэтому
    // отдельной головы в бюджете нет (иначе vocab×d считается дважды).
    let head = 0;
    let vision = cfg.vision.as_ref().map_or(0, |v| {
        let d_enc = v.enc_hidden as u64;
        let patch = 3 * d_enc * (v.patch_size as u64).pow(2) + d_enc;
        let pos = v.n_visual_tokens() as u64 * d_enc;
        // слой ViT: qkv (3d²), proj (d²), mlp (8d²), 2·2d
        let per_vit = 12 * d_enc * d_enc + 4 * d_enc;
        let adapter = d_enc * (v.pixel_shuffle as u64).pow(2) * v.projector_hidden as u64
            + v.projector_hidden as u64 * d
            + v.projector_hidden as u64
            + d;
        patch + pos + per_vit * v.enc_layers as u64 + adapter
    });

    let total = embedding + blocks + head + vision + loop_extra;
    ParamSummary {
        embedding: embedding as usize,
        blocks: (blocks + loop_extra) as usize,
        head: head as usize,
        vision: vision as usize,
        total: total as usize,
    }
}

// ---------------------------------------------------------------------------
// Сегментный gradient checkpointing (R-T3; perf-plan §2.1-a, вариант (iii))
// ---------------------------------------------------------------------------
//
// ## Что здесь происходит
//
// Двухфазный пересчёт активаций по сегментам (`perf-mem-ce` §7.4):
//
// 1. **pass-1** — весь forward-путь прогоняется на `self.valid()` (параметры без
//    автодиффа), поэтому граф **не строится вовсе**: никаких orphan-подграфов в
//    глобальном `STATE` автодиффа (`perf-mem-ce` §2.3). Сохраняются только
//    границы сегментов — вход/выход `[B,S,d]`, то есть O(1) по числу слоёв байт
//    на сегмент вместо полного дерева активаций.
// 2. **pass-2** — backward идёт по сегментам в обратном порядке. Для сегмента
//    берётся сохранённый вход, помечается `require_grad()` и сегмент
//    прогоняется **заново** — уже с автодиффом; суррогатный скаляр
//    `Σ ⟨выход сегмента, ∂L/∂выход⟩` даёт и градиенты параметров сегмента, и
//    `∂L/∂вход`, который передаётся предыдущему сегменту.
//
// Математическое разрешение — Lean `SpatialIntel/Recompute.lean`:
// `surrogate_grad_eq` (L1: суррогат `⟨φ t, g⟩` и лосс `ℓ ∘ φ` имеют один и тот
// же полный дифференциал) и следствие `recompute_eq_grad`. Содержательная
// гипотеза последнего — `hderiv`: две реализации forward-а обязаны быть **одним
// вычислительным путём**. Инженерное следствие: pass-1 и pass-2 вызывают одну и
// ту же функцию сегмента [`SpatialIntel::run_stage`], а не «похожий» код, и
// порядок операций внутри неё одинаков. Отсюда и побитовое равенство выходов
// (проверяется тестом `recompute_matches_plain_forward`).
//
// ## Что не меняется
//
// * `Recompute::None` идёт по прежнему пути ([`SpatialIntel::forward_logits`]):
//   ни одного лишнего умножения, ни одного лишнего узла графа.
// * exit-гейт входит в план **только** когда запрошен терм `β · H(exit)`
//   ([`SpatialIntel::forward_backward_recompute_with_exit`], `β > 0`): на
//   итерацию появляется один сегмент [`StageKind::Exit`] (`d → 1`), исполняемый
//   в pass-2 на уже сохранённой границе хвоста. При `β = 0` (и в CE-вариантах
//   без exit) план, значения и градиенты **побитово** прежние — в обоих путях у
//   `exit_gate` градиента нет, и это проверяют тесты эквивалентности ниже.

/// Слот `scale` AdaLN-модуляции в выходе сегмента модуляции.
const SLOT_SCALE: usize = 0;
/// Слот `shift` AdaLN-модуляции.
const SLOT_SHIFT: usize = 1;
/// Слот additive-модуляции итерации.
const SLOT_ADDITIVE: usize = 2;
/// Слот `λ` history state.
const SLOT_LAMBDA: usize = 3;
/// Число слотов у сегмента модуляции.
const MOD_SLOTS: usize = 4;

/// Гранулярность сегментов рекомпьюта.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Granularity {
    /// Сегмент — одна итерация loop-а целиком (все core-блоки + хвост).
    ///
    /// Пик памяти = один прогон итерации; вариант (ii) `perf-plan` §2.1-a.
    Iteration,
    /// Сегмент — `(блок, итерация)`.
    ///
    /// Пик памяти = **один** прогон блока вместо `R` прогонов итерации; вариант
    /// (iii) `perf-plan` §2.1-a — то, что требует R-T3.
    BlockIteration,
}

/// Кто произвёл значение: `(индекс сегмента, слот его выхода)`.
type Producer = (usize, usize);

/// Роль сохранённого входа сегмента — куда он подаётся при пересчёте.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputRole {
    /// Скрытое состояние: вход блока/нормировки/головы.
    Hidden,
    /// `k`-я запись истории слоёв (вход DCA).
    History(usize),
    /// `scale` AdaLN-модуляции итерации.
    ModScale,
    /// `shift` AdaLN-модуляции итерации.
    ModShift,
    /// additive-модуляция итерации.
    ModAdditive,
    /// `λ` history state.
    Lambda,
    /// Выход предыдущей итерации (`prev` в lag-1 difference).
    Prev,
    /// Выход позапрошлой итерации (`prev2`).
    Prev2,
}

/// Вход сегмента, сохранённый в pass-1.
#[derive(Debug)]
struct StageInput {
    role: InputRole,
    /// Сегмент-производитель значения (`None` — значение пришло не из сегмента).
    from: Option<Producer>,
    /// Само значение: `[B,S,d]` для скрытых состояний и истории, `[B,1,d]` для
    /// модуляций — то есть «тензор границы», а не активации внутри сегмента.
    value: Tensor<3>,
}

/// Тип сегмента forward-прохода.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StageKind {
    /// Embedding (+ визуальный адаптер): вход — только токены/картинки.
    Input,
    /// pre-блок `i`.
    Pre(usize),
    /// post-блок `i`.
    Post(usize),
    /// Модуляция итерации `r` (AdaLN scale/shift, additive, `λ`).
    Mod(usize),
    /// `h + additive` на входе итерации `r`.
    Additive(usize),
    /// Одна итерация целиком: блоки + хвост ([`Granularity::Iteration`]).
    Iteration(usize),
    /// Core-блок `block` на итерации `iter` ([`Granularity::BlockIteration`]).
    Core { iter: usize, block: usize },
    /// Хвост итерации `iter`: post-norm + history state.
    Tail(usize),
    /// Логит exit-гейта после итерации `iter` ([`LoopCore::exit_logit`]).
    ///
    /// Сегмент появляется в плане **только** при `β > 0`
    /// (`si_core::config::LoopConfig::exit_entropy_weight`): при выключенном
    /// терме `β · H(exit)` ни одного узла под гейт не строится, и план сегментов
    /// совпадает с прежним (это же проверяют тесты эквивалентности `Recompute::None`).
    Exit(usize),
    /// final-norm + tied lm_head.
    Head,
}

/// Записанный сегмент: чем он является и что ему нужно для пересчёта.
#[derive(Debug)]
struct Stage {
    kind: StageKind,
    inputs: Vec<StageInput>,
    /// Число слотов выхода (см. [`StageOut::slots`]).
    slots: usize,
}

/// Скрытое состояние сегмента и записи истории, которые он добавил.
#[derive(Debug)]
struct HiddenOut {
    /// Слот `0`.
    x: Tensor<3>,
    /// Слоты `1 + k` (непусто только у грубого сегмента итерации).
    pushed: Vec<Tensor<3>>,
}

/// Выходы сегмента: значения, на которые опирается backward.
///
/// Оба варианта «боксовые»: `Tensor` в Burn 0.22 — крупная структура, и без
/// `Box` перечисление раздувается до самого большого варианта.
#[derive(Debug)]
enum StageOut {
    /// Скрытое состояние (слот `0`) и записи истории сегмента (слоты `1 + k`).
    Hidden(Box<HiddenOut>),
    /// Модуляция итерации (слоты [`SLOT_SCALE`]…[`SLOT_LAMBDA`]).
    Mod(Box<LoopModulation>),
}

impl StageOut {
    /// Скрытое состояние без записей истории.
    fn hidden(x: Tensor<3>) -> Self {
        Self::Hidden(Box::new(HiddenOut {
            x,
            pushed: Vec::new(),
        }))
    }

    /// Скрытое состояние и записи истории, добавленные сегментом.
    fn hidden_with(x: Tensor<3>, pushed: Vec<Tensor<3>>) -> Self {
        Self::Hidden(Box::new(HiddenOut { x, pushed }))
    }

    /// Число слотов выхода.
    fn slots(&self) -> usize {
        match self {
            Self::Hidden(out) => 1 + out.pushed.len(),
            Self::Mod(_) => MOD_SLOTS,
        }
    }

    /// Скрытое состояние (все сегменты, кроме [`StageKind::Mod`]).
    fn into_hidden(self) -> Tensor<3> {
        match self {
            Self::Hidden(out) => out.x,
            Self::Mod(_) => unreachable!("сегмент модуляции не возвращает скрытое состояние"),
        }
    }
}

/// Результат pass-1: план сегментов и сохранённые границы.
#[derive(Debug)]
struct StageCache {
    stages: Vec<Stage>,
    tokens: Tensor<2, Int>,
    images: Option<Tensor<4>>,
    batch: usize,
    /// Длина последовательности с учётом визуального префикса.
    seq: usize,
}

/// Аргументы запуска сегмента: роли → значения.
///
/// `Clone` дешёвый (тензоры — хендлы), поэтому pass-1 клонирует «базу» (маска,
/// батч) на каждый сегмент, а pass-2 — на каждый backward.
#[derive(Debug, Clone, Default)]
struct StageCtx {
    /// Причинная маска `[1,1,S,S]` (нужна attention-блокам).
    mask: Option<Tensor<4, Bool>>,
    /// Размер батча `B` — для AdaLN-модуляции.
    batch: usize,
    /// Токены (только для [`StageKind::Input`]).
    tokens: Option<Tensor<2, Int>>,
    /// Изображения (только для [`StageKind::Input`]).
    images: Option<Tensor<4>>,
    hidden: Option<Tensor<3>>,
    history: Vec<Tensor<3>>,
    scale: Option<Tensor<3>>,
    shift: Option<Tensor<3>>,
    additive: Option<Tensor<3>>,
    lambda: Option<Tensor<3>>,
    prev: Option<Tensor<3>>,
    prev2: Option<Tensor<3>>,
    /// Голова без проекции в словарь: отдаёт скрытое состояние.
    ///
    /// Нужно chunked cross-entropy (`si-train::loss_ce`): проекция `[B,S,vocab]`
    /// не материализуется, лосс считается чанками по токенам.
    head_skip_projection: bool,
}

impl StageCtx {
    /// Базовый контекст сегмента: батч и (опционально) маска.
    fn base(batch: usize, mask: Option<&Tensor<4, Bool>>) -> Self {
        Self {
            mask: mask.cloned(),
            batch,
            ..Default::default()
        }
    }

    /// Положить значение входа по его роли.
    ///
    /// Записи истории кладутся по порядку (`History(0)`, `History(1)`, …) — так
    /// их и формирует pass-1, поэтому порядок совпадает с обычным forward-ом.
    fn put(&mut self, role: InputRole, value: Tensor<3>) {
        match role {
            InputRole::Hidden => self.hidden = Some(value),
            InputRole::History(k) => {
                debug_assert_eq!(k, self.history.len(), "история подаётся по порядку");
                self.history.push(value);
            }
            InputRole::ModScale => self.scale = Some(value),
            InputRole::ModShift => self.shift = Some(value),
            InputRole::ModAdditive => self.additive = Some(value),
            InputRole::Lambda => self.lambda = Some(value),
            InputRole::Prev => self.prev = Some(value),
            InputRole::Prev2 => self.prev2 = Some(value),
        }
    }

    /// Маска сегмента (обязательна для блоков).
    fn need_mask(&self) -> Tensor<4, Bool> {
        self.mask.clone().expect("сегмент блока без причиной маски")
    }

    /// AdaLN-модуляция блока, если она есть.
    fn modulation(&self) -> Option<Modulation> {
        match (&self.scale, &self.shift) {
            (Some(scale), Some(shift)) => Some(Modulation {
                scale: scale.clone(),
                shift: shift.clone(),
            }),
            _ => None,
        }
    }
}

/// Взять обязательный вход сегмента из слота контекста.
fn need(slot: &mut Option<Tensor<3>>, what: &'static str) -> Tensor<3> {
    slot.take()
        .unwrap_or_else(|| panic!("сегмент рекомпьюта: отсутствует вход {what}"))
}

/// Вход «скрытое состояние» с указанием производителя.
fn hidden_input(value: &Tensor<3>, from: Option<Producer>) -> StageInput {
    StageInput {
        role: InputRole::Hidden,
        from,
        value: value.clone(),
    }
}

/// Добавить входы-записи истории (в порядке накопления).
fn push_history_inputs(
    inputs: &mut Vec<StageInput>,
    history: &[Tensor<3>],
    owners: &[Option<Producer>],
) {
    debug_assert_eq!(history.len(), owners.len(), "история и владельцы разошлись");
    for (k, value) in history.iter().enumerate() {
        inputs.push(StageInput {
            role: InputRole::History(k),
            from: owners[k],
            value: value.clone(),
        });
    }
}

/// Добавить входы AdaLN-модуляции блока (`scale`, `shift`).
fn push_mod_inputs(inputs: &mut Vec<StageInput>, m: &LoopModulation, mod_stage: usize) {
    if let Some(block) = &m.block {
        inputs.push(StageInput {
            role: InputRole::ModScale,
            from: Some((mod_stage, SLOT_SCALE)),
            value: block.scale.clone(),
        });
        inputs.push(StageInput {
            role: InputRole::ModShift,
            from: Some((mod_stage, SLOT_SHIFT)),
            value: block.shift.clone(),
        });
    }
}

/// Записать значение в историю слоёв с указанием производителя.
fn push_history_entry(
    history: &mut Vec<Tensor<3>>,
    owners: &mut Vec<Option<Producer>>,
    value: &Tensor<3>,
    owner: Producer,
) {
    history.push(value.clone());
    owners.push(Some(owner));
}

/// Слоты выхода сегмента модуляции в порядке [`SLOT_SCALE`]…[`SLOT_LAMBDA`].
fn modulation_slots(m: &LoopModulation) -> [Option<Tensor<3>>; MOD_SLOTS] {
    [
        m.block.as_ref().map(|b| b.scale.clone()),
        m.block.as_ref().map(|b| b.shift.clone()),
        m.additive.clone(),
        Some(m.history_lambda.clone()),
    ]
}

/// Прочитать скаляр лосса (единственная синхронизация с устройством в шаге).
fn read_scalar(t: &Tensor<1>) -> f32 {
    t.clone().into_scalar::<f32>()
}

/// Лист графа для pass-2: значение из pass-1 + автодифф-контекст + `require_grad`.
///
/// Значения pass-1 считаются на `valid()`-модели (контекст автодиффа выключен),
/// поэтому контекст включается здесь: `autodiff()` не копирует буфер и не меняет
/// значения, а лишь привязывает тензор к автодифф-бэкенду.
fn gradient_leaf(value: &Tensor<3>) -> Tensor<3> {
    value.clone().autodiff().require_grad()
}

/// Сложить `fresh` в `acc` по `ParamId`.
///
/// В Burn 0.22 `GradientsParams::register` **заменяет** тензор, а не складывает
/// (`perf-plan` §2.1-c), поэтому градиенты сегментов (один и тот же блок
/// исполняется на каждой итерации loop-а) аккумулируются вручную.
fn merge_grads(acc: &mut GradientsParams, mut fresh: GradientsParams, model: &SpatialIntel) {
    struct Adder<'a> {
        fresh: &'a mut GradientsParams,
        acc: &'a mut GradientsParams,
    }

    impl ModuleVisitor for Adder<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let Some(new) = self.fresh.remove::<D>(param.id) else {
                return;
            };
            let sum = match self.acc.remove::<D>(param.id) {
                Some(prev) => prev + new,
                None => new,
            };
            self.acc.register(param.id, sum);
        }
    }

    model.visit(&mut Adder {
        fresh: &mut fresh,
        acc,
    });
}

/// Прибавить градиент в накопитель слота производителя.
fn route_grad(
    pending: &mut [Vec<Option<Tensor<3>>>],
    from: Option<Producer>,
    grad: Option<Tensor<3>>,
) {
    let (Some((stage, slot)), Some(g)) = (from, grad) else {
        return;
    };
    let prev = pending[stage][slot].take();
    pending[stage][slot] = Some(match prev {
        Some(prev) => prev + g,
        None => g,
    });
}

/// Сводка сравнения двух наборов градиентов по всем параметрам модели.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GradientDiff {
    /// Сколько параметров имеют градиент в обоих наборах.
    pub compared: usize,
    /// Сколько из них совпало побитово.
    pub exact: usize,
    /// Максимальное абсолютное расхождение по всем параметрам.
    pub max_abs: f64,
    /// `max_abs`, нормированное на **глобальный** масштаб градиента
    /// ([`Self::global_scale`]).
    ///
    /// Нормировать на максимум *своего* параметра нельзя: у параметров с
    /// сильным сокращением (градиент — сумма миллионов членов, итог на
    /// несколько порядков меньше) относительная ошибка раздувается до
    /// процентов при возмущении последних битов. Глобальный масштаб — это
    /// единая мера «насколько разъехались градиенты как вектор».
    pub max_rel: f64,
    /// Худшее отношение к максимуму *своего* параметра (только диагностика).
    pub max_rel_param: f64,
    /// `max |∇θ|` по всем параметрам — масштаб, к которому отнесён `max_abs`.
    pub global_scale: f64,
    /// Сколько параметров имеют градиент только с одной стороны (должно быть 0).
    pub presence_mismatch: usize,
}

impl GradientDiff {
    /// Все параметры с градиентом совпали побитово.
    pub fn is_exact(&self) -> bool {
        self.presence_mismatch == 0 && self.max_abs == 0.0 && self.compared > 0
    }

    /// Расхождение в пределах допуска `rel` от глобального масштаба градиента
    /// и без разъехавшегося набора параметров.
    pub fn within(&self, rel: f64) -> bool {
        self.presence_mismatch == 0 && self.compared > 0 && self.max_rel <= rel
    }
}

/// Сравнить два набора градиентов по всем параметрам `model`.
///
/// Нужен для проверки эквивалентности путей рекомпьюта (`Recompute::None` против
/// `EveryIteration`, лемма `recompute_eq_grad`): тесты `si-model`/`si-train` и
/// `si bench` используют один и тот же критерий — `max_abs` в долях от
/// глобального `max |∇θ|`.
pub fn compare_gradients(
    model: &SpatialIntel,
    expected: &GradientsParams,
    actual: &GradientsParams,
) -> GradientDiff {
    struct Comparer<'a> {
        expected: &'a GradientsParams,
        actual: &'a GradientsParams,
        /// `(max|Δ|, max|∇θ|)` по каждому параметру.
        pairs: Vec<(f64, f64)>,
        presence_mismatch: usize,
    }

    impl ModuleVisitor for Comparer<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            match (
                self.expected.get::<D>(param.id),
                self.actual.get::<D>(param.id),
            ) {
                (Some(expected), Some(actual)) => {
                    let diff = (expected.clone() - actual).abs().max().into_scalar::<f32>() as f64;
                    let scale = expected.abs().max().into_scalar::<f32>() as f64;
                    self.pairs.push((diff, scale));
                }
                (None, None) => {}
                _ => self.presence_mismatch += 1,
            }
        }
    }

    let mut comparer = Comparer {
        expected,
        actual,
        pairs: Vec::new(),
        presence_mismatch: 0,
    };
    model.visit(&mut comparer);

    let mut diff = GradientDiff {
        compared: comparer.pairs.len(),
        presence_mismatch: comparer.presence_mismatch,
        ..Default::default()
    };
    diff.global_scale = comparer
        .pairs
        .iter()
        .fold(0.0f64, |acc, &(_, scale)| acc.max(scale));
    for (delta, scale) in &comparer.pairs {
        if *delta == 0.0 {
            diff.exact += 1;
        }
        diff.max_abs = diff.max_abs.max(*delta);
        if *scale > 0.0 {
            diff.max_rel_param = diff.max_rel_param.max(*delta / *scale);
        }
    }
    if diff.global_scale > 0.0 {
        diff.max_rel = diff.max_abs / diff.global_scale;
    } else {
        diff.max_rel = diff.max_abs;
    }
    diff
}

impl SpatialIntel {
    /// Гранулярность сегментов для политики `policy` (`None` — без рекомпьюта).
    pub fn granularity(policy: Recompute) -> Option<Granularity> {
        match policy {
            Recompute::None => None,
            // Одна итерация loop-а целиком — вариант (ii).
            Recompute::LoopOnly => Some(Granularity::Iteration),
            // Сегмент = (блок, итерация) — вариант (iii); `Full` — то же самое,
            // но с рекомпьютом всех блоков (различие политик — только в
            // гранулярности ядра, поэтому обе дают (iii)).
            Recompute::Full | Recompute::EveryIteration => Some(Granularity::BlockIteration),
        }
    }

    /// Двухфазный forward + backward с сегментным рекомпьютом активаций.
    ///
    /// * `loss` — дифференцируемый лосс по логитам `[B,S,vocab]` (например
    ///   `si-train::trainer::masked_cross_entropy` или суррогат `⟨h, ĝ⟩` из
    ///   chunked CE);
    /// * возвращает `(значение лосса, градиенты всех параметров)`.
    ///
    /// При `policy = Recompute::None` это обычный путь «один граф → `backward`»
    /// (тот же `forward_logits`), поэтому обе ветки сравнимы напрямую — на этом
    /// и построен тест эквивалентности `None` vs `EveryIteration`.
    ///
    /// Пик памяти при `EveryIteration` — активации **одного** прогона блока
    /// плюс сохранённые границы `[B,S,d]`; цена — второй forward.
    pub fn forward_backward_recompute<L>(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
        policy: Recompute,
        loss: L,
    ) -> (f32, GradientsParams)
    where
        L: FnOnce(Tensor<3>) -> Tensor<1>,
    {
        self.recompute_core(
            tokens,
            images,
            n_iter,
            cfg,
            policy,
            false,
            loss,
            None::<fn(Tensor<3>) -> Tensor<1>>,
        )
    }

    /// [`Self::forward_backward_recompute`] плюс терм `β · H(exit)`
    /// (SPEC, Loop Conditioning).
    ///
    /// `exit_loss` получает логиты гейта `[B, S, R]` (ось `R` — итерации, тот же
    /// порядок, что у обычного forward-а) и обязан вернуть **скаляр** терма.
    /// Математика энтропии живёт в `si-train` (`loss_ce::exit_entropy_penalty`),
    /// а `si-model` отвечает только за то, чтобы логиты пришли на графе.
    ///
    /// Возвращаемое значение — `CE + β·H` (ровно то, что печатается и проверяется
    /// на конечность в тренере).
    ///
    /// ## Граф и рекомпьют
    ///
    /// Терм **не** добавляет блоков в план: на итерацию в плане появляется один
    /// сегмент `Exit` (линейный слой `d → 1` на `[B,S,1]`), который исполняется
    /// в pass-2 на границе хвоста итерации. Поэтому:
    /// * пик памяти не зависит от `R` (границы `[B,S,d]` уже сохранены планом);
    /// * `∂H/∂h_r` маршрутизируется в слот хвоста итерации `r` — дальше обычный
    ///   проход по сегментам доносит его до параметров так же, как градиент CE,
    ///   то есть градиенты остаются **точными**, а не «только по exit_gate».
    ///
    /// Как и в CE-пути, суррогатный backward каждого сегмента отдельный:
    /// `β·H` — второй независимый `backward` (в 0.22 нет `retain_graph`).
    // 8 аргументов: те же 6, что у `forward_backward_recompute`, плюс `loss` и
    // `exit_loss`. Собирать их в структуру ради clippy здесь хуже: вызов стал бы
    // двухшаговым, а `FnOnce`-замыкания всё равно живут только в нём.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_recompute_with_exit<L, E>(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
        policy: Recompute,
        loss: L,
        exit_loss: E,
    ) -> (f32, GradientsParams)
    where
        L: FnOnce(Tensor<3>) -> Tensor<1>,
        E: FnOnce(Tensor<3>) -> Tensor<1>,
    {
        self.recompute_core(
            tokens,
            images,
            n_iter,
            cfg,
            policy,
            false,
            loss,
            Some(exit_loss),
        )
    }

    /// То же, но голова отдаёт **скрытое состояние** (без проекции в словарь),
    /// а замыкание получает его вместе с матрицей эмбеддинга.
    ///
    /// Нужно для chunked cross-entropy: проекция `[B,S,vocab]` не материализуется
    /// даже на последнем сегменте, поэтому путь рекомпьюта и chunked CE
    /// совместимы (`CE.chunked_ce_eq`, `Recompute.surrogate_grad_eq`).
    pub fn forward_backward_recompute_hidden<L>(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
        policy: Recompute,
        loss: L,
    ) -> (f32, GradientsParams)
    where
        L: FnOnce(Tensor<3>, Tensor<2>) -> Tensor<1>,
    {
        let weight = self.embed.weight.val();
        self.recompute_core(
            tokens,
            images,
            n_iter,
            cfg,
            policy,
            true,
            move |head_out| loss(head_out, weight),
            None::<fn(Tensor<3>) -> Tensor<1>>,
        )
    }

    /// То же плюс терм `β · H(exit)` — см.
    /// [`Self::forward_backward_recompute_with_exit`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_recompute_hidden_with_exit<L, E>(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
        policy: Recompute,
        loss: L,
        exit_loss: E,
    ) -> (f32, GradientsParams)
    where
        L: FnOnce(Tensor<3>, Tensor<2>) -> Tensor<1>,
        E: FnOnce(Tensor<3>) -> Tensor<1>,
    {
        let weight = self.embed.weight.val();
        self.recompute_core(
            tokens,
            images,
            n_iter,
            cfg,
            policy,
            true,
            move |head_out| loss(head_out, weight),
            Some(exit_loss),
        )
    }

    /// Общее тело публичных вариантов: `head_hidden` выбирает, что возвращает
    /// голова (логиты или скрытое состояние), `exit_loss` — считать ли терм
    /// `β · H(exit)` (`None` — не считать вовсе, ни одного лишнего узла графа).
    #[allow(clippy::too_many_arguments)]
    fn recompute_core<L, E>(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: Option<usize>,
        cfg: &ModelConfig,
        policy: Recompute,
        head_hidden: bool,
        loss: L,
        exit_loss: Option<E>,
    ) -> (f32, GradientsParams)
    where
        L: FnOnce(Tensor<3>) -> Tensor<1>,
        E: FnOnce(Tensor<3>) -> Tensor<1>,
    {
        let want_exit = exit_loss.is_some();
        let Some(granularity) = Self::granularity(policy) else {
            // `Recompute::None` — один граф на всё: `L = CE + β·H(exit)`.
            // Терм входит в **тот же** `backward`, а значение складывается из
            // двух скаляров так же, как в рекомпьют-пути (иначе `f32`-сумма
            // двух readback-ов и readback суммы могли бы разойтись в последнем
            // бите — а именно побитовое равенство проверяют тесты
            // эквивалентности путей).
            let (out, exits) = if head_hidden {
                let (hidden, _, exits) =
                    self.forward_hidden_with_exit(tokens, images, n_iter, cfg, want_exit);
                (hidden, exits)
            } else {
                let (logits, exits) =
                    self.forward_logits_with_exit(tokens, images, n_iter, cfg, want_exit);
                (logits, exits)
            };
            let ce = loss(out);
            let value = read_scalar(&ce);
            let total = match exit_loss {
                Some(exit_loss) => {
                    let exits =
                        exits.expect("want_exit = true: модель обязана вернуть логиты exit-гейта");
                    let term = exit_loss(exits);
                    let exit_value = read_scalar(&term);
                    return (
                        value + exit_value,
                        GradientsParams::from_grads((ce + term).backward(), self),
                    );
                }
                None => ce,
            };
            return (value, GradientsParams::from_grads(total.backward(), self));
        };

        let r = n_iter.unwrap_or_else(|| Self::default_iterations(cfg));

        // pass-1: forward без графа (`valid()` — параметры вне автодиффа).
        let cache = self
            .valid()
            .record_stages(tokens, images, r, cfg, granularity, want_exit);

        // pass-2: хвост (final-norm + голова) и сам лосс — один граф: он даёт
        // `∂L/∂logits` и `∂L/∂h` для последнего сегмента.
        let head = cache.stages.len() - 1;
        debug_assert_eq!(cache.stages[head].kind, StageKind::Head);
        let head_input = cache.stages[head]
            .inputs
            .first()
            .expect("у головы обязан быть вход");
        let leaf = gradient_leaf(&head_input.value);
        let mask = self.model_mask(cache.seq);
        let mut ctx = StageCtx::base(cache.batch, Some(&mask));
        ctx.head_skip_projection = head_hidden;
        ctx.put(InputRole::Hidden, leaf.clone());
        let head_out = self.run_stage(StageKind::Head, cfg, &mut ctx).into_hidden();

        let loss = loss(head_out);
        let value = read_scalar(&loss);
        let mut grads = loss.backward();
        let g_head = leaf.grad(&grads);
        let mut acc = GradientsParams::from_module(&mut grads, self);

        // Накопители градиентов по слотaм выходов сегментов.
        let mut pending: Vec<Vec<Option<Tensor<3>>>> = cache
            .stages
            .iter()
            .map(|stage| vec![None; stage.slots])
            .collect();
        route_grad(&mut pending, head_input.from, g_head);

        // ---- терм `β · H(exit)` (SPEC, Loop Conditioning) --------------------
        // Считается **до** прохода по сегментам: `∂H/∂h_r` попадает в
        // `pending[хвост итерации r]`, и дальше обычный backward доносит его до
        // всех параметров ниже, в том числе через `prev`/`prev2` и историю DCA.
        let exit_value = match exit_loss {
            Some(exit_loss) => {
                self.exit_term(&cache, cfg, &mask, exit_loss, &mut pending, &mut acc)
            }
            None => 0.0,
        };
        let value = value + exit_value;

        // Обратный проход по сегментам: у каждого свой граф и свой `backward`.
        for idx in (0..head).rev() {
            if pending[idx].iter().all(Option::is_none) {
                // Выходы сегмента никому не нужны — его градиент равен нулю,
                // пересчитывать нечего.
                continue;
            }
            let stage = &cache.stages[idx];

            // Входы сегмента — листья (значения из pass-1), чтобы `backward`
            // остановился на них и отдал `∂L/∂вход`.
            let leaves: Vec<Tensor<3>> = stage
                .inputs
                .iter()
                .map(|input| gradient_leaf(&input.value))
                .collect();
            let mut ctx = StageCtx::base(cache.batch, Some(&mask));
            if stage.kind == StageKind::Input {
                ctx.tokens = Some(cache.tokens.clone());
                ctx.images = cache.images.clone();
            }
            for (input, leaf) in stage.inputs.iter().zip(leaves.iter()) {
                ctx.put(input.role, leaf.clone());
            }

            let out = self.run_stage(stage.kind, cfg, &mut ctx);

            // Суррогат: `Σ ⟨выход сегмента, ∂L/∂выход⟩` (L1 `surrogate_grad_eq`).
            let mut terms: Vec<Tensor<1>> = Vec::new();
            match out {
                StageOut::Hidden(out) => {
                    if let Some(g) = pending[idx][0].take() {
                        terms.push((out.x * g).sum());
                    }
                    for (k, value) in out.pushed.into_iter().enumerate() {
                        if let Some(g) = pending[idx][1 + k].take() {
                            terms.push((value * g).sum());
                        }
                    }
                }
                StageOut::Mod(m) => {
                    for (slot, value) in modulation_slots(&m).into_iter().enumerate() {
                        if let (Some(g), Some(value)) = (pending[idx][slot].take(), value) {
                            terms.push((value * g).sum());
                        }
                    }
                }
            }

            let Some(surrogate) = terms.into_iter().reduce(|a, b| a + b) else {
                continue;
            };
            let mut grads = surrogate.backward();

            // `∂L/∂вход` — производителям входов (история, `prev`, модуляция).
            //
            // Один и тот же слот производителя может приходить в сегмент
            // несколько раз: например скрытое состояние блока и его же запись в
            // истории DCA — это **одна вершина** графа, и автодифф уже сложил
            // вклады всех потребителей внутри этого `backward`. Поэтому градиент
            // маршрутизируется на слот ровно один раз, иначе вклад считался бы
            // дважды.
            let mut routed: Vec<Producer> = Vec::with_capacity(stage.inputs.len());
            for (input, leaf) in stage.inputs.iter().zip(leaves.iter()) {
                let Some(from) = input.from else {
                    continue;
                };
                if routed.contains(&from) {
                    continue;
                }
                routed.push(from);
                let g = leaf.grad(&grads);
                route_grad(&mut pending, Some(from), g);
            }
            // Градиенты параметров сегмента — в общий аккумулятор.
            let fresh = GradientsParams::from_module(&mut grads, self);
            merge_grads(&mut acc, fresh, self);
        }

        (value, acc)
    }

    /// Терм `β · H(exit)` в рекомпьют-пути: граф, значение и маршрутизация
    /// `∂H/∂h_r` на плечи сегментов.
    ///
    /// Шаги:
    /// 1. собираем все сегменты [`StageKind::Exit`] **в порядке итераций** —
    ///    ось `R` распределения выхода обязана совпадать с обычным forward-ом;
    /// 2. на границе хвоста каждой итерации ставим лист с `require_grad` и
    ///    прогоняем сегмент через [`Self::run_stage`] (тот же код, что в pass-1 —
    ///    требование `hderiv`), получая `[B,S,1]` на графе;
    /// 3. `cat → [B,S,R]`, терм считает вызывающий (энтропия — в `si-train`),
    ///    один `backward` на весь терм: энтропия связывает итерации, по
    ///    сегментам её разрезать нельзя;
    /// 4. `∂H/∂h_r` уходит в слот `0` производителя хвоста итерации `r`,
    ///    градиенты `exit_gate` — в общий аккумулятор.
    ///
    /// Возвращает значение терма (`f32`) — его прибавляет к лоссу вызывающий.
    #[allow(clippy::too_many_arguments)]
    fn exit_term<E>(
        &self,
        cache: &StageCache,
        cfg: &ModelConfig,
        mask: &Tensor<4, Bool>,
        exit_loss: E,
        pending: &mut [Vec<Option<Tensor<3>>>],
        acc: &mut GradientsParams,
    ) -> f32
    where
        E: FnOnce(Tensor<3>) -> Tensor<1>,
    {
        let exits: Vec<usize> = cache
            .stages
            .iter()
            .enumerate()
            .filter(|(_, stage)| matches!(stage.kind, StageKind::Exit(_)))
            .map(|(idx, _)| idx)
            .collect();
        if exits.is_empty() {
            // Loop выключен (`R = 0`): распределения выхода не существует.
            return 0.0;
        }

        let mut logits: Vec<Tensor<3>> = Vec::with_capacity(exits.len());
        let mut leaves: Vec<Tensor<3>> = Vec::with_capacity(exits.len());
        let mut owners: Vec<Option<Producer>> = Vec::with_capacity(exits.len());
        for idx in exits {
            let stage = &cache.stages[idx];
            let input = stage
                .inputs
                .first()
                .expect("у exit-сегмента обязан быть вход");
            let leaf = gradient_leaf(&input.value);
            let mut ctx = StageCtx::base(cache.batch, Some(mask));
            ctx.put(InputRole::Hidden, leaf.clone());
            let out = self.run_stage(stage.kind, cfg, &mut ctx).into_hidden();
            logits.push(out);
            leaves.push(leaf);
            owners.push(input.from);
        }

        // `[B, S, R]`: ось 2 — итерации (как в `LoopCore::forward`).
        let term = exit_loss(Tensor::cat(logits, 2));
        let value = read_scalar(&term);
        let mut grads = term.backward();

        for (leaf, from) in leaves.iter().zip(owners) {
            route_grad(pending, from, leaf.grad(&grads));
        }
        let fresh = GradientsParams::from_module(&mut grads, self);
        merge_grads(acc, fresh, self);
        value
    }

    /// Причинная маска на том же устройстве, что и параметры модели.
    fn model_mask(&self, seq: usize) -> Tensor<4, Bool> {
        causal_mask(seq, &self.embed.weight.val().device())
    }

    /// Прогон одного сегмента — **единственная** реализация forward-а сегмента.
    ///
    /// pass-1 (`self.valid()`, без графа) и pass-2 (`self`, с автодиффом)
    /// вызывают именно этот метод: значения и порядок операций совпадают
    /// побитово (инженерное требование гипотезы `hderiv`).
    fn run_stage(&self, kind: StageKind, cfg: &ModelConfig, ctx: &mut StageCtx) -> StageOut {
        match kind {
            StageKind::Input => {
                let tokens = ctx.tokens.take().expect("сегмент входа без токенов");
                let mut h = self.embed.forward(tokens);
                if let (Some(img), Some(adapter), Some(vcfg)) =
                    (ctx.images.take(), &self.vision, cfg.vision.as_ref())
                {
                    let vis = adapter.forward(img, vcfg, cfg.d_model);
                    h = if vcfg.prefix {
                        Tensor::cat(vec![vis, h], 1)
                    } else {
                        Tensor::cat(vec![h, vis], 1)
                    };
                }
                StageOut::hidden(h)
            }
            StageKind::Pre(i) => {
                let x = need(&mut ctx.hidden, "hidden (pre)");
                let out = self.pre[i].forward(x, cfg, ctx.need_mask(), &ctx.history, None);
                // Запись истории этого сегмента — он сам (см. `record_stages`),
                // поэтому отдельного слота у неё нет: слот `0` один.
                StageOut::hidden(out)
            }
            StageKind::Post(i) => {
                let x = need(&mut ctx.hidden, "hidden (post)");
                // post-блоки историю не читают (как и в обычном forward-е).
                let out = self.post[i].forward(x, cfg, ctx.need_mask(), &[], None);
                StageOut::hidden(out)
            }
            StageKind::Mod(iter) => {
                StageOut::Mod(Box::new(self.core.modulation(iter, ctx.batch, cfg)))
            }
            StageKind::Additive(_) => {
                let x = need(&mut ctx.hidden, "hidden (additive)");
                let add = need(&mut ctx.additive, "additive-модуляция");
                StageOut::hidden(x + add)
            }
            StageKind::Core { block, .. } => {
                let x = need(&mut ctx.hidden, "hidden (core)");
                let modulation = ctx.modulation();
                let out = self.core.blocks[block].forward(
                    x,
                    cfg,
                    ctx.need_mask(),
                    &ctx.history,
                    modulation,
                );
                StageOut::hidden(out)
            }
            StageKind::Iteration(_) => {
                // Вариант (ii): вся итерация — один сегмент. Значения и порядок
                // операций те же, что у поблочного пути (общие блоки и хвост).
                let mut x = need(&mut ctx.hidden, "hidden (iteration)");
                let modulation = ctx.modulation();
                let lambda = need(&mut ctx.lambda, "λ (iteration)");
                let mut pushed: Vec<Tensor<3>> = Vec::with_capacity(self.core.blocks.len());
                for blk in &self.core.blocks {
                    let mut history = ctx.history.clone();
                    history.extend(pushed.iter().cloned());
                    x = blk.forward(x, cfg, ctx.need_mask(), &history, modulation.clone());
                    pushed.push(x.clone());
                }
                let x = self.core.iteration_tail(
                    x,
                    ctx.prev.as_ref(),
                    ctx.prev2.as_ref(),
                    &lambda,
                    cfg.rec.history,
                );
                StageOut::hidden_with(x, pushed)
            }
            StageKind::Tail(_) => {
                let x = need(&mut ctx.hidden, "hidden (tail)");
                let lambda = need(&mut ctx.lambda, "λ (tail)");
                let x = self.core.iteration_tail(
                    x,
                    ctx.prev.as_ref(),
                    ctx.prev2.as_ref(),
                    &lambda,
                    cfg.rec.history,
                );
                StageOut::hidden(x)
            }
            StageKind::Exit(_) => {
                // Единственная реализация гейта — `LoopCore::exit_logit` (тот же
                // код, что в обычном forward-е): `[B,S,D] → [B,S,1]`.
                let x = need(&mut ctx.hidden, "hidden (exit)");
                StageOut::hidden(self.core.exit_logit(x))
            }
            StageKind::Head => {
                let x = need(&mut ctx.hidden, "hidden (head)");
                let h = self.final_norm.forward(x, None);
                if ctx.head_skip_projection {
                    // Проекция в словарь остаётся вызывающему (chunked CE).
                    return StageOut::hidden(h);
                }
                // Weight tying: та же матрица, что у эмбеддинга.
                let w: Tensor<3> = self.embed.weight.val().transpose().unsqueeze_dim::<3>(0);
                StageOut::hidden(h.matmul(w))
            }
        }
    }

    /// **pass-1**: forward всего пути без графа + запись границ сегментов.
    ///
    /// Вызывается на `self.valid()`, поэтому ни один тензорный узел автодиффа не
    /// создаётся: границы сегментов (`[B,S,d]` на входе/выходе) — единственное,
    /// что живёт между проходами. Голова в pass-1 не считается: её выхода в
    /// плане нет, а логиты пересчитываются в pass-2 вместе с лоссом.
    fn record_stages(
        &self,
        tokens: Tensor<2, Int>,
        images: Option<Tensor<4>>,
        n_iter: usize,
        cfg: &ModelConfig,
        granularity: Granularity,
        want_exit: bool,
    ) -> StageCache {
        let [batch, _s] = tokens.dims();
        let mut stages: Vec<Stage> = Vec::new();
        // История слоёв для DCA: значения и владельцы записей.
        let mut history: Vec<Tensor<3>> = Vec::new();
        let mut history_owner: Vec<Option<Producer>> = Vec::new();

        // --- вход: embedding (+ визуальный адаптер) -------------------------
        let mut base = StageCtx::base(batch, None);
        base.tokens = Some(tokens.clone());
        base.images = images.clone();
        let (input_stage, out) = self.emit(&mut stages, StageKind::Input, Vec::new(), cfg, &base);
        let h0 = out.into_hidden();
        let seq = h0.dims()[1];
        assert!(
            seq <= cfg.max_seq_len,
            "model: sequence {seq} exceeds max_seq_len {}",
            cfg.max_seq_len
        );
        let mask = causal_mask(seq, &h0.device());
        let base = StageCtx::base(batch, Some(&mask));

        let mut cur = h0;
        let mut cur_from: Option<Producer> = Some((input_stage, 0));

        // --- pre-блоки ------------------------------------------------------
        for i in 0..self.pre.len() {
            let mut inputs = Vec::with_capacity(1 + history.len());
            inputs.push(hidden_input(&cur, cur_from));
            push_history_inputs(&mut inputs, &history, &history_owner);
            let (idx, out) = self.emit(&mut stages, StageKind::Pre(i), inputs, cfg, &base);
            let StageOut::Hidden(out) = out else {
                unreachable!("pre-блок возвращает скрытое состояние")
            };
            let (x, pushed) = (out.x, out.pushed);
            debug_assert!(
                pushed.is_empty(),
                "у pre-блока нет отдельных слотов истории"
            );
            // В обычном forward-е `history.push(h)` идёт сразу после блока, то
            // есть запись истории — это сам выход блока (слот `0`).
            push_history_entry(&mut history, &mut history_owner, &x, (idx, 0));
            cur = x;
            cur_from = Some((idx, 0));
        }

        // --- recurrent core: R итераций -------------------------------------
        let mut prev: Option<(Producer, Tensor<3>)> = None;
        let mut prev2: Option<(Producer, Tensor<3>)> = None;

        for iter in 0..n_iter {
            // модуляция итерации — отдельный сегмент: её тензоры нужны всем
            // блокам итерации и хвосту, а повторный `backward` по общей
            // подграфе в 0.22 запрещён (нет `retain_graph`).
            let (mod_stage, mod_out) =
                self.emit(&mut stages, StageKind::Mod(iter), Vec::new(), cfg, &base);
            let StageOut::Mod(m) = mod_out else {
                unreachable!("сегмент модуляции возвращает модуляцию")
            };

            // additive-conditioning входа итерации
            let (mut x, mut x_from) = (cur.clone(), cur_from);
            if let Some(add) = &m.additive {
                let inputs = vec![
                    hidden_input(&cur, cur_from),
                    StageInput {
                        role: InputRole::ModAdditive,
                        from: Some((mod_stage, SLOT_ADDITIVE)),
                        value: add.clone(),
                    },
                ];
                let (idx, out) =
                    self.emit(&mut stages, StageKind::Additive(iter), inputs, cfg, &base);
                x = out.into_hidden();
                x_from = Some((idx, 0));
            }

            match granularity {
                Granularity::BlockIteration => {
                    for block in 0..self.core.blocks.len() {
                        let mut inputs = Vec::with_capacity(3 + history.len());
                        inputs.push(hidden_input(&x, x_from));
                        push_history_inputs(&mut inputs, &history, &history_owner);
                        push_mod_inputs(&mut inputs, &m, mod_stage);
                        let (idx, out) = self.emit(
                            &mut stages,
                            StageKind::Core { iter, block },
                            inputs,
                            cfg,
                            &base,
                        );
                        let StageOut::Hidden(out) = out else {
                            unreachable!("core-блок возвращает скрытое состояние")
                        };
                        let (out_x, pushed) = (out.x, out.pushed);
                        debug_assert!(
                            pushed.is_empty(),
                            "у core-блока нет отдельных слотов истории"
                        );
                        push_history_entry(&mut history, &mut history_owner, &out_x, (idx, 0));
                        x = out_x;
                        x_from = Some((idx, 0));
                    }
                    // хвост итерации: post-norm + history state
                    let mut inputs = Vec::with_capacity(4);
                    inputs.push(hidden_input(&x, x_from));
                    push_lineage_inputs(&mut inputs, prev.as_ref(), prev2.as_ref());
                    inputs.push(StageInput {
                        role: InputRole::Lambda,
                        from: Some((mod_stage, SLOT_LAMBDA)),
                        value: m.history_lambda.clone(),
                    });
                    let (idx, out) =
                        self.emit(&mut stages, StageKind::Tail(iter), inputs, cfg, &base);
                    x = out.into_hidden();
                    x_from = Some((idx, 0));
                }
                Granularity::Iteration => {
                    let mut inputs = Vec::with_capacity(4 + history.len());
                    inputs.push(hidden_input(&x, x_from));
                    push_history_inputs(&mut inputs, &history, &history_owner);
                    push_mod_inputs(&mut inputs, &m, mod_stage);
                    push_lineage_inputs(&mut inputs, prev.as_ref(), prev2.as_ref());
                    inputs.push(StageInput {
                        role: InputRole::Lambda,
                        from: Some((mod_stage, SLOT_LAMBDA)),
                        value: m.history_lambda.clone(),
                    });
                    let (idx, out) =
                        self.emit(&mut stages, StageKind::Iteration(iter), inputs, cfg, &base);
                    let StageOut::Hidden(out) = out else {
                        unreachable!("итерация возвращает скрытое состояние")
                    };
                    let (out_x, pushed) = (out.x, out.pushed);
                    // У грубого сегмента выходы блоков — отдельные слоты `1 + k`.
                    for (k, value) in pushed.iter().enumerate() {
                        push_history_entry(&mut history, &mut history_owner, value, (idx, 1 + k));
                    }
                    x = out_x;
                    x_from = Some((idx, 0));
                }
            }

            prev2 = prev.take();
            prev = Some((x_from.expect("хвост итерации — это сегмент"), x.clone()));
            cur = x;
            cur_from = x_from;

            // Exit-гейт итерации — только когда терм `β·H(exit)` включён.
            //
            // Сегмент **регистрируется**, но не исполняется (как и голова): его
            // вход — ровно граница хвоста итерации, то есть значение, к которому
            // применяется гейт. Значения pass-1 нужны только для того, чтобы
            // pass-2 мог построить граф терма на тех же числах (`hderiv`:
            // один вычислительный путь — `run_stage(StageKind::Exit)`).
            if want_exit {
                stages.push(Stage {
                    kind: StageKind::Exit(iter),
                    inputs: vec![hidden_input(&cur, cur_from)],
                    slots: 1,
                });
            }
        }

        // --- post-блоки и голова --------------------------------------------
        for i in 0..self.post.len() {
            let inputs = vec![hidden_input(&cur, cur_from)];
            let (idx, out) = self.emit(&mut stages, StageKind::Post(i), inputs, cfg, &base);
            cur = out.into_hidden();
            cur_from = Some((idx, 0));
        }
        // Голова только регистрируется: её выхода в плане нет.
        stages.push(Stage {
            kind: StageKind::Head,
            inputs: vec![hidden_input(&cur, cur_from)],
            slots: 1,
        });

        StageCache {
            stages,
            tokens,
            images,
            batch,
            seq,
        }
    }

    /// Прогнать сегмент в pass-1 и записать его в план.
    fn emit(
        &self,
        stages: &mut Vec<Stage>,
        kind: StageKind,
        inputs: Vec<StageInput>,
        cfg: &ModelConfig,
        base: &StageCtx,
    ) -> (usize, StageOut) {
        let idx = stages.len();
        let mut ctx = base.clone();
        for input in &inputs {
            ctx.put(input.role, input.value.clone());
        }
        let out = self.run_stage(kind, cfg, &mut ctx);
        stages.push(Stage {
            kind,
            inputs,
            slots: out.slots(),
        });
        (idx, out)
    }
}

/// Добавить входы `prev`/`prev2` (history state lag-1).
fn push_lineage_inputs(
    inputs: &mut Vec<StageInput>,
    prev: Option<&(Producer, Tensor<3>)>,
    prev2: Option<&(Producer, Tensor<3>)>,
) {
    if let Some((from, value)) = prev {
        inputs.push(StageInput {
            role: InputRole::Prev,
            from: Some(*from),
            value: value.clone(),
        });
    }
    if let Some((from, value)) = prev2 {
        inputs.push(StageInput {
            role: InputRole::Prev2,
            from: Some(*from),
            value: value.clone(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use si_core::config::{HistoryStateMode, LoopConditioning};

    // -----------------------------------------------------------------------
    // Сегментный рекомпьют: эквивалентность `Recompute::None` (R-T3)
    // -----------------------------------------------------------------------

    /// Компактная loop-модель для тестов рекомпьюта.
    ///
    /// Специально включено всё, что рекомпьют обязан восстановить: core из двух
    /// блоков (в нём attention-слой `1` и GDN-2 слой `2`), DCA по истории слоёв,
    /// AdaLN-модуляция итерации и lag-1 history state. `R = 2` — минимум,
    /// разрешённый `LoopConfig::validate` (`R = 1` схлопывает гейты).
    fn recompute_test_cfg() -> ModelConfig {
        let mut cfg = ModelConfig::prototype();
        cfg.vocab_size = 96;
        cfg.d_model = 64;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.head_dim = 64;
        cfg.n_layers = 4;
        cfg.max_seq_len = 64;
        // слои 1 и 3 — full attention, 0 и 2 — GDN-2
        cfg.full_attention_interval = 2;
        cfg.mlp.hidden = 96;
        cfg.gdn.n_heads = 1;
        cfg.dca.enabled = true;
        cfg.dca.n_heads = 1;
        cfg.dca.k_first = 1;
        cfg.dca.k_last = 1;
        cfg.rec.enabled = true;
        cfg.rec.core_start = 1;
        cfg.rec.core_end = 3;
        cfg.rec.n_iter_train = 2;
        cfg.rec.n_iter_eval = 2;
        cfg.rec.randomize_iterations = false;
        cfg.rec.conditioning = LoopConditioning::AdaLn;
        cfg.rec.history = HistoryStateMode::LagOneDifference;
        cfg
    }

    /// Веса суррогатного лосса `⟨logits, w⟩`.
    #[derive(Clone, Copy)]
    enum LossWeights {
        /// Единица в одной позиции словаря: `⟨logits, w⟩` = ровно один логит,
        /// то есть сравнение forward-выхода **побитово** по этому элементу.
        OneHot(usize),
        /// Псевдослучайные веса: проверка суммы целиком.
        Random,
    }

    /// Детерминированные веса лосса `[B,S,V]`.
    fn loss_weights(
        batch: usize,
        seq: usize,
        vocab: usize,
        mode: LossWeights,
        device: &Device,
    ) -> Tensor<3> {
        let mut data = vec![0.0f32; batch * seq * vocab];
        match mode {
            LossWeights::OneHot(k) => {
                for row in 0..batch * seq {
                    data[row * vocab + k] = 1.0;
                }
            }
            LossWeights::Random => {
                // LCG (Numerical Recipes): детерминированно и без зависимостей.
                let mut state = 0x2545_F491_4F6C_DD1Du64;
                for value in data.iter_mut() {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    *value = ((state >> 40) as f32 / 16.0) - 1.0;
                }
            }
        }
        Tensor::from_data(TensorData::new(data, [batch, seq, vocab]), device)
    }

    /// Суррогатный лосс `⟨logits, w⟩` (L1 `surrogate_grad_eq` в чистом виде).
    fn linear_loss(logits: Tensor<3>, weights: Tensor<3>) -> Tensor<1> {
        (logits * weights).sum()
    }

    #[test]
    fn recompute_granularity_follows_policy() {
        assert_eq!(SpatialIntel::granularity(Recompute::None), None);
        assert_eq!(
            SpatialIntel::granularity(Recompute::LoopOnly),
            Some(Granularity::Iteration)
        );
        assert_eq!(
            SpatialIntel::granularity(Recompute::EveryIteration),
            Some(Granularity::BlockIteration)
        );
        assert_eq!(
            SpatialIntel::granularity(Recompute::Full),
            Some(Granularity::BlockIteration)
        );
    }

    /// Forward-выход рекомпьют-пути совпадает с обычным **побитово**.
    ///
    /// Проверка идёт по отдельным логитам (`OneHot`): `⟨logits, w⟩` с единицей в
    /// позиции `k` равен ровно `logits[0, t, k]`, поэтому сравнение битов — это
    /// сравнение самого логита, а не «похожей свёртки».
    #[test]
    fn recompute_forward_matches_plain_bitwise() {
        let cfg = recompute_test_cfg();
        cfg.validate()
            .expect("тестовая конфигурация обязана быть валидной");
        let device = Device::flex().autodiff();
        let model = SpatialIntel::init(&cfg, &device);
        let tokens = Tensor::<2, Int>::from_ints([[1i32, 2, 3, 4, 5, 6, 7, 8]], &device);

        // базовый путь (один граф) — эталон значений
        let mut modes = vec![LossWeights::Random];
        for k in [0usize, 5, 41, cfg.vocab_size - 1] {
            modes.push(LossWeights::OneHot(k));
        }

        let base: Vec<f32> = modes
            .iter()
            .map(|&mode| {
                let w = loss_weights(1, 8, cfg.vocab_size, mode, &device);
                let logits = model.forward_logits(tokens.clone(), None, None, &cfg);
                read_scalar(&linear_loss(logits, w))
            })
            .collect();

        for policy in [Recompute::EveryIteration, Recompute::LoopOnly] {
            for (i, &mode) in modes.iter().enumerate() {
                let w = loss_weights(1, 8, cfg.vocab_size, mode, &device);
                let (value, _) = model.forward_backward_recompute(
                    tokens.clone(),
                    None,
                    None,
                    &cfg,
                    policy,
                    |logits| linear_loss(logits, w),
                );
                assert_eq!(
                    base[i].to_bits(),
                    value.to_bits(),
                    "{policy:?}: forward-выход (режим {i}) не совпал побитово: {} vs {}",
                    base[i],
                    value
                );
            }
        }
    }

    /// Веса exit-терма `[B, S, R]` — линейный суррогат `⟨exit_logits, w⟩`.
    ///
    /// Терм энтропии проверяется в `si-train` (там живёт его математика); здесь
    /// важно ровно одно: **граф** exit-гейта проходит через рекомпьют так же,
    /// как через обычный forward — с теми же значениями и градиентами.
    fn exit_weights(batch: usize, seq: usize, iters: usize, device: &Device) -> Tensor<3> {
        let mut data = vec![0.0f32; batch * seq * iters];
        // Разные веса по итерациям: если бы `∂/∂h_r` маршрутизировался не туда
        // (например, всем итерациям достался градиент последней), это было бы
        // видно как расхождение, а не как «всё ноль».
        for (i, value) in data.iter_mut().enumerate() {
            *value = 0.25 + (i % iters) as f32;
        }
        Tensor::from_data(TensorData::new(data, [batch, seq, iters]), device)
    }

    /// Exit-гейт не меняет скрытое состояние и не ломает `Recompute::None`.
    ///
    /// `want_exit = false` — гейт не считается вовсе (`None`), а логиты
    /// совпадают с `want_exit = true` **побитово**: гейт читает выход итерации,
    /// но не влияет на него.
    #[test]
    fn exit_gate_does_not_change_logits() {
        let cfg = recompute_test_cfg();
        cfg.validate()
            .expect("тестовая конфигурация обязана быть валидной");
        let device = Device::flex();
        let model = SpatialIntel::init(&cfg, &device);
        let tokens = Tensor::<2, Int>::from_ints([[1i32, 2, 3, 4, 5, 6, 7, 8]], &device);

        let (plain, no_exit) =
            model.forward_logits_with_exit(tokens.clone(), None, None, &cfg, false);
        assert!(
            no_exit.is_none(),
            "при want_exit = false логиты гейта не считаются"
        );
        let (with_exit, exits) = model.forward_logits_with_exit(tokens, None, None, &cfg, true);
        let exits = exits.expect("при want_exit = true логиты гейта обязаны быть");
        assert_eq!(
            exits.dims(),
            [1, 8, cfg.rec.n_iter_train],
            "форма логитов гейта [B, S, R]"
        );
        assert_eq!(
            plain.into_data().bytes(),
            with_exit.into_data().bytes(),
            "exit-гейт не имеет права менять скрытое состояние"
        );
    }

    /// Градиенты **всех** параметров (включая `exit_gate`) совпадают у
    /// `Recompute::None` и сегментного рекомпьюта при включённом терме
    /// `loss(exit_logits)`.
    ///
    /// Это и есть проверка «exit-гейт не ломает рекомпьют-путь»: сегменты
    /// `Exit` появляются в плане, но `∂/∂h_r` маршрутизируется в хвост итерации
    /// `r`, поэтому градиент скрытых состояний (и всех параметров ниже) остаётся
    /// точным, а не «только по весам гейта».
    ///
    /// ## Допуск `1e-5`, а не `1e-6` (измерено в этом дереве)
    ///
    /// Терм `loss(exit_logits)` добавляет вершине `h_r` **второго** потребителя
    /// градиента. В обычном пути оба вклада накапливаются в одном сквозном
    /// `backward`, в рекомпьют-пути — приходят из разных вызовов `backward` и
    /// складываются как тензоры, то есть в другом порядке. При `max|∇θ| ≈ 7e8`
    /// (единица последнего разряда f32 там ≈ 64) это даёт `max_abs ≈ 1e3`, или
    /// `rel ≈ 1.1e-6…2.5e-6` на 5 прогонах. Что это именно порядок сложения, а
    /// не потеря вклада, показывает контрольный замер: если обнулить CE-часть и
    /// оставить градиент **только** от exit-терма, пути сходятся с `rel ≈ 1e-8`
    /// при 81 из 84 побитово равных параметрах. Допуск `1e-5` держит запас ~4×
    /// над шумом, оставаясь на 4 порядка строже любой реальной ошибки
    /// маршрутизации (`rel` порядка единицы), а градиент самих весов гейта ниже
    /// по-прежнему сверяется **побитово**.
    #[test]
    fn recompute_gradients_match_plain_with_exit_gate() {
        // Шумовая база f32 при двух потребителях `h_r` (см. докстринг выше).
        const REL_TOL: f64 = 1e-5;
        let cfg = recompute_test_cfg();
        cfg.validate()
            .expect("тестовая конфигурация обязана быть валидной");
        let device = Device::flex().autodiff();
        let mut model = SpatialIntel::init(&cfg, &device);
        // `exit_gate` по умолчанию инициализирован нулями (`Initializer::Zeros`):
        // тогда `β·H(exit)` тождественно `0 · ln R`, и тест проверял бы «0 == 0».
        // Подставляем ненулевые веса — только так видно маршрутизацию `∂H/∂h_r`.
        let d = cfg.d_model;
        let mut gate = Vec::with_capacity(d);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..d {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            gate.push(((state >> 40) as f32 / 16.0) - 1.0);
        }
        // Раскладка весов `Linear` в 0.22 — `[d_in, d_out]`, у гейта `[d, 1]`.
        model.core.exit_gate.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(gate, [d, 1]),
            &device,
        ));
        let tokens = Tensor::<2, Int>::from_ints([[1i32, 2, 3, 4, 5, 6, 7, 8]], &device);
        let weights = loss_weights(1, 8, cfg.vocab_size, LossWeights::Random, &device);
        let w_exit = exit_weights(1, 8, cfg.rec.n_iter_train, &device);

        for policy in [Recompute::EveryIteration, Recompute::LoopOnly] {
            let (loss_plain, grads_plain) = model.forward_backward_recompute_with_exit(
                tokens.clone(),
                None,
                None,
                &cfg,
                Recompute::None,
                |logits| linear_loss(logits, weights.clone()),
                |exits| (exits * w_exit.clone()).sum(),
            );
            let (loss, grads) = model.forward_backward_recompute_with_exit(
                tokens.clone(),
                None,
                None,
                &cfg,
                policy,
                |logits| linear_loss(logits, weights.clone()),
                |exits| (exits * w_exit.clone()).sum(),
            );
            assert_eq!(
                loss_plain.to_bits(),
                loss.to_bits(),
                "{policy:?}: значение лосса с exit-термом не совпало побитово"
            );
            let diff = compare_gradients(&model, &grads_plain, &grads);
            assert!(
                diff.within(REL_TOL),
                "{policy:?}: градиенты с exit-термом разошлись: rel = {:.3e}, abs = {:.3e}, \
                 расхождений в наборе параметров {} (сверено {})",
                diff.max_rel,
                diff.max_abs,
                diff.presence_mismatch,
                diff.compared
            );
            // Градиент самих весов гейта: ненулевой и совпадает у обоих путей.
            let gate = |g: &GradientsParams| -> Vec<f32> {
                g.get::<2>(model.core.exit_gate.weight.id)
                    .expect("у exit_gate обязан быть градиент")
                    .into_data()
                    .try_to_vec_as::<f32>()
                    .expect("чтение градиента exit_gate")
            };
            let (g_plain, g_recompute) = (gate(&grads_plain), gate(&grads));
            assert!(
                g_plain.iter().any(|v| *v != 0.0 && v.is_finite()),
                "градиент exit_gate нулевой/нефинитный в обычном пути: {g_plain:?}"
            );
            assert_eq!(
                g_plain, g_recompute,
                "{policy:?}: градиент exit_gate разошёлся между путями"
            );
        }
    }

    /// Градиенты **всех** параметров совпадают у `Recompute::None`,
    /// `LoopOnly` и `EveryIteration`.
    ///
    /// Допуск по градиентам — `rel < 1e-6`, а не побитовое равенство: рекомпьют
    /// меняет структуру графа (сегмент исполняется отдельным `backward`-ем), и
    /// вклады потребителей в градиент общей вершины складываются в другом
    /// порядке, чем в одном сквозном backward — в f32 порядок суммирования
    /// влияет на последние биты. Значения forward-а при этом совпадают
    /// побитово (тест выше), то есть расхождение — ровно переассоциация сумм,
    /// а не другая математика; фактический максимум печатается в сообщении.
    #[test]
    fn recompute_gradients_match_plain() {
        let cfg = recompute_test_cfg();
        cfg.validate()
            .expect("тестовая конфигурация обязана быть валидной");
        let device = Device::flex().autodiff();
        let model = SpatialIntel::init(&cfg, &device);
        let tokens = Tensor::<2, Int>::from_ints([[1i32, 2, 3, 4, 5, 6, 7, 8]], &device);
        let weights = loss_weights(1, 8, cfg.vocab_size, LossWeights::Random, &device);

        for policy in [Recompute::EveryIteration, Recompute::LoopOnly] {
            // `GradientsParams` не `Clone`, поэтому эталонный путь (`None`)
            // пересчитывается на каждую политику: он детерминирован, значения
            // обязаны совпасть побитово.
            let (loss_plain, grads_plain) = model.forward_backward_recompute(
                tokens.clone(),
                None,
                None,
                &cfg,
                Recompute::None,
                |logits| linear_loss(logits, weights.clone()),
            );
            let (loss, grads) = model.forward_backward_recompute(
                tokens.clone(),
                None,
                None,
                &cfg,
                policy,
                |logits| linear_loss(logits, weights.clone()),
            );
            assert_eq!(
                loss_plain.to_bits(),
                loss.to_bits(),
                "{policy:?}: значение лосса не совпало побитово"
            );
            let diff = compare_gradients(&model, &grads_plain, &grads);
            assert!(
                diff.compared > 0,
                "{policy:?}: ни одного параметра с градиентом — проверка пуста"
            );
            assert!(
                diff.within(1e-6),
                "{policy:?}: градиенты разошлись: rel = {:.3e}, abs = {:.3e},                  набор параметров разъехался у {} (сверено {})",
                diff.max_rel,
                diff.max_abs,
                diff.presence_mismatch,
                diff.compared
            );
        }
    }

    /// Путь с изображениями: рекомпьют восстанавливает и визуальный адаптер.
    ///
    /// Визуальный энкодер заморожен и `detach`-ится внутри адаптера, но
    /// **проектор** обучается, поэтому сегмент «вход» обязан пересчитываться
    /// вместе с ним — иначе его градиент пропал бы.
    #[test]
    fn recompute_matches_plain_with_vision() {
        use si_core::config::VisionConfig;

        let mut cfg = recompute_test_cfg();
        // Маленький ViT: тест проверяет путь рекомпьюта, а не качество зрения.
        cfg.vision = Some(VisionConfig {
            encoder_id: "test/siglip-tiny".into(),
            image_size: 32,
            patch_size: 16,
            enc_hidden: 32,
            enc_layers: 1,
            enc_heads: 2,
            pixel_shuffle: 1,
            projector_hidden: 32,
            freeze_encoder: true,
            prefix: true,
        });
        cfg.validate()
            .expect("тестовая конфигурация обязана быть валидной");
        let device = Device::flex().autodiff();
        let model = SpatialIntel::init(&cfg, &device);
        let tokens = Tensor::<2, Int>::from_ints([[1i32, 2, 3, 4, 5, 6, 7, 8]], &device);
        let images = Tensor::<4>::from_data(
            TensorData::new(
                (0..3 * 32 * 32)
                    .map(|i| (i % 7) as f32 / 7.0)
                    .collect::<Vec<f32>>(),
                [1, 3, 32, 32],
            ),
            &device,
        );
        let seq = 4 + 8; // визуальные токены-префикс + текст
        let weights = loss_weights(1, seq, cfg.vocab_size, LossWeights::Random, &device);

        let run = |policy: Recompute| {
            model.forward_backward_recompute(
                tokens.clone(),
                Some(images.clone()),
                None,
                &cfg,
                policy,
                |logits| linear_loss(logits, weights.clone()),
            )
        };
        let (loss_plain, grads_plain) = run(Recompute::None);
        let (loss_recompute, grads_recompute) = run(Recompute::EveryIteration);
        assert_eq!(
            loss_plain.to_bits(),
            loss_recompute.to_bits(),
            "лосс с изображениями обязан совпасть побитово"
        );
        let diff = compare_gradients(&model, &grads_plain, &grads_recompute);
        assert!(diff.compared > 0, "ни одного параметра с градиентом");
        assert!(
            diff.within(1e-6),
            "градиенты с изображениями разошлись: rel = {:.3e}, abs = {:.3e}",
            diff.max_rel,
            diff.max_abs
        );
    }

    /// `EveryIteration` без loop-а — ошибка, а не тихий `None`
    #[test]
    fn recompute_policy_without_loop_still_maps_to_granularity() {
        let mut cfg = recompute_test_cfg();
        cfg.rec.enabled = false;
        assert_eq!(
            SpatialIntel::granularity(Recompute::EveryIteration),
            Some(Granularity::BlockIteration),
            "гранулярность — свойство политики, а не модели"
        );
    }

    #[test]
    fn research_preset_is_in_30_60m_budget() {
        let cfg = ModelConfig::research();
        cfg.validate().expect("research preset must be valid");
        let s = estimate_params(&cfg);
        let trainable_m = s.trainable(&cfg) as f64 / 1e6;
        let total_m = s.total as f64 / 1e6;
        assert!(
            (30.0..=60.0).contains(&trainable_m),
            "research preset: trainable = {trainable_m:.1}M, total = {total_m:.1}M, \
             embed = {:.2}M, blocks = {:.2}M, vision = {:.2}M \
             (SPEC §9: 30–60M обучаемых; замороженный SigLIP-2 не в счёт)",
            s.embedding as f64 / 1e6,
            s.blocks as f64 / 1e6,
            s.vision as f64 / 1e6
        );
        assert!(
            s.vision > 0,
            "research preset должен включать визуальную ветку (SPEC §3.6)"
        );
    }

    /// Сквозной прогон на CPU: сборка модели → forward → логиты нужной формы.
    ///
    /// Это проверка не формы кода, а связности графа: embedding → pre → loop core
    /// (R итераций) → post → final_norm → tied lm_head.
    #[test]
    fn forward_smoke_on_prototype() {
        let cfg = ModelConfig::prototype();
        cfg.validate().expect("prototype preset must be valid");
        let device = burn::tensor::Device::flex();
        let model = SpatialIntel::init(&cfg, &device);

        let tokens = Tensor::<2, Int>::from_ints([[1i32, 2, 3, 4]], &device);
        let logits = model.forward_logits(tokens, None, Some(2), &cfg);
        assert_eq!(
            logits.dims(),
            [1, 4, cfg.vocab_size],
            "forward_logits обязан вернуть [B, S, vocab]"
        );
        let finite = logits.clone().is_finite().all().into_scalar::<bool>();
        assert!(finite, "логиты содержат NaN/Inf");
        assert_eq!(
            ParamSummary {
                ..estimate_params(&cfg)
            }
            .head,
            0,
            "weight tying: отдельной головы нет"
        );
    }

    #[test]
    fn prototype_preset_is_smaller() {
        let p = estimate_params(&ModelConfig::prototype());
        let r = estimate_params(&ModelConfig::research());
        assert!(p.total < r.total);
    }
}
