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

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Initializer};
use burn::prelude::*;

use si_core::config::ModelConfig;

use crate::nn::attention::causal_mask;
use crate::nn::block::TransformerBlock;
use crate::nn::loop_core::LoopCore;
use crate::nn::rmsnorm::ModulatedRmsNorm;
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
        let [b, _s] = tokens.dims();
        let device = tokens.device();

        let mut h = self.embed.forward(tokens);

        // визуальные токены — префикс текста
        if let (Some(img), Some(adapter), Some(vcfg)) = (images, &self.vision, cfg.vision.as_ref()) {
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
        let (h_core, exit_logits) = self.core.forward(h, cfg, mask.clone(), history, r);
        h = h_core;
        // exit_logits используются loss-ом регуляризации в `si-train`;
        // здесь они не нужны (инференс), но факт их наличия фиксируется:
        debug_assert_eq!(exit_logits.dims()[0], b);

        for blk in &self.post {
            h = blk.forward(h, cfg, mask.clone(), &[], None);
        }

        let h = self.final_norm.forward(h, None);
        // Weight tying: выходная матрица — та же, что у эмбеддинга (SPEC §9:
        // бюджет 30–60M не позволяет держать вторую матрицу vocab×d).
        let w: Tensor<3> = self.embed.weight.val().transpose().unsqueeze_dim::<3>(0); // [1, d, vocab]
        h.matmul(w) // [B, S, vocab]
    }

    /// Удобная обёртка над [`Self::forward_logits`].
    pub fn forward(&self, batch: ModelBatch, cfg: &ModelConfig) -> Tensor<3> {
        self.forward_logits(batch.tokens, batch.images, batch.n_iter, cfg)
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
    let attn = d * d
        + 2 * d * (cfg.n_kv_heads as u64 * cfg.head_dim as u64)
        + d * d;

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
    let vision = cfg
        .vision
        .as_ref()
        .map_or(0, |v| {
            let d_enc = v.enc_hidden as u64;
            let patch = 3 * d_enc * (v.patch_size as u64).pow(2) + d_enc;
            let pos = v.n_visual_tokens() as u64 * d_enc;
            // слой ViT: qkv (3d²), proj (d²), mlp (8d²), 2·2d
            let per_vit = 12 * d_enc * d_enc + 4 * d_enc;
            let adapter = d_enc
                * (v.pixel_shuffle as u64).pow(2)
                * v.projector_hidden as u64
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(ParamSummary {
            ..estimate_params(&cfg)
        }
        .head, 0, "weight tying: отдельной головы нет");
    }

    #[test]
    fn prototype_preset_is_smaller() {
        let p = estimate_params(&ModelConfig::prototype());
        let r = estimate_params(&ModelConfig::research());
        assert!(p.total < r.total);
    }
}
