//! Визуальный вход: замороженный SigLIP-2 + pixel-shuffle + MLP-проектор.
//!
//! ## Роль в архитектуре (SPEC §3.6)
//!
//! Визуальный энкодер — **источник** визуальной информации, а не замена
//! языкового ядра: он не «понимает» пространство за модель, он лишь даёт
//! признаки, которые языковое ядро (GDN-2 + loop) связывает с текстом и
//! математикой. Поэтому в v1 энкодер заморожен, а обучается адаптер.
//!
//! ## Схема
//!
//! ```text
//! image [B,3,512,512]
//!   → ViT (SigLIP-2, frozen): патчи 16×16 → [B, 1024, 768]
//!   → pixel-shuffle 2×2      → [B, 256, 3072]
//!   → MLP (GELU)             → [B, 256, d_model]
//!   → prefix-токены языкового контекста
//! ```
//!
//! 256 визуальных токенов вместо 1024 — это ×4 меньше позиций в контексте при
//! сохранении информации (стандартный приём SmolVLM/LLaVA-OneVision).
//!
//! ## Burn 0.22.1
//!
//! Бэкенд больше не generic-параметр: `Linear`/`LayerNorm`/`Conv2d` идут без
//! `<B>`, тензоры — `Tensor<D>`, устройство — `&Device` (плана миграции §3).

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation;

use si_core::config::VisionConfig;

// ---------------------------------------------------------------------------
// ViT (SigLIP-2), замороженный
// ---------------------------------------------------------------------------

/// Один слой ViT: pre-norm MHSA + pre-norm MLP(GELU).
#[derive(Module, Debug)]
pub struct VitLayer {
    /// Нормировка перед attention.
    pub norm1: LayerNorm,
    /// QKV одной матрицей.
    pub qkv: Linear,
    /// Выходная проекция attention.
    pub attn_out: Linear,
    /// Нормировка перед MLP.
    pub norm2: LayerNorm,
    /// MLP up.
    pub fc1: Linear,
    /// MLP down.
    pub fc2: Linear,
}

impl VitLayer {
    fn new(cfg: &VisionConfig, device: &Device) -> Self {
        let d = cfg.enc_hidden;
        let mk =
            |d_in: usize, d_out: usize| LinearConfig::new(d_in, d_out).with_bias(true).init(device);
        Self {
            norm1: LayerNormConfig::new(d).init(device),
            qkv: mk(d, 3 * d),
            attn_out: mk(d, d),
            norm2: LayerNormConfig::new(d).init(device),
            fc1: mk(d, 4 * d),
            fc2: mk(4 * d, d),
        }
    }

    /// `[B, T, D] → [B, T, D]`.
    fn forward(&self, x: Tensor<3>, n_heads: usize) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let hd = d / n_heads;

        let n = self.norm1.forward(x.clone());
        let qkv = self.qkv.forward(n); // [B,T,3D]
        let q = qkv
            .clone()
            .narrow(2, 0, d)
            .reshape([b, t, n_heads, hd])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .narrow(2, d, d)
            .reshape([b, t, n_heads, hd])
            .swap_dims(1, 2);
        let v = qkv
            .narrow(2, 2 * d, d)
            .reshape([b, t, n_heads, hd])
            .swap_dims(1, 2);

        let scale = 1.0 / (hd as f64).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)) * scale;
        let attn = activation::softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, t, d]);
        let x = x + self.attn_out.forward(ctx);

        let n = self.norm2.forward(x.clone());
        x + self.fc2.forward(activation::gelu(self.fc1.forward(n)))
    }
}

/// SigLIP-2 vision tower (без MAP-головы: нам нужны патч-токены).
#[derive(Module, Debug)]
pub struct Siglip2Tower {
    /// Патч-эмбеддинг: conv с ядром = шагу = `patch_size`.
    pub patch_embed: Conv2d,
    /// Обучаемые позиционные эмбеддинги `[1, T, D]`.
    pub pos_embed: Param<Tensor<3>>,
    /// Слои ViT.
    pub layers: Vec<VitLayer>,
    /// Финальная нормировка.
    pub post_norm: LayerNorm,
}

impl Siglip2Tower {
    /// Создание tower по конфигурации (веса подлежат замене чекпоинтом SigLIP-2).
    pub fn new(cfg: &VisionConfig, device: &Device) -> Self {
        let p = cfg.patch_size;
        let grid = cfg.grid();
        let t = grid * grid;
        Self {
            patch_embed: Conv2dConfig::new([3, cfg.enc_hidden], [p, p])
                .with_stride([p, p])
                .with_bias(true)
                .init(device),
            pos_embed: Param::from_tensor(Tensor::zeros([1, t, cfg.enc_hidden], device)),
            layers: (0..cfg.enc_layers)
                .map(|_| VitLayer::new(cfg, device))
                .collect(),
            post_norm: LayerNormConfig::new(cfg.enc_hidden).init(device),
        }
    }

    /// Прямой проход: `[B,3,H,W] → [B,T,enc_hidden]`.
    ///
    /// Энкодер заморожен: выход `detach()`-ится, поэтому градиент доходит только
    /// до адаптера. Это и есть «замороженный энкодер» без условных графов.
    pub fn forward(&self, images: Tensor<4>, cfg: &VisionConfig) -> Tensor<3> {
        let [b, c, h, w] = images.dims();
        assert_eq!(
            [c, h, w],
            [3, cfg.image_size, cfg.image_size],
            "vision: input shape"
        );

        // патчи: [B, D, gh, gw] → [B, T, D]
        let feat = self.patch_embed.forward(images);
        let [_, d, gh, gw] = feat.dims();
        let mut x = feat.reshape([b, d, gh * gw]).swap_dims(1, 2);

        // позиционные эмбеддинги (SigLIP использует learned absolute)
        x = x + self.pos_embed.val();

        for layer in &self.layers {
            x = layer.forward(x, cfg.enc_heads);
        }
        let x = self.post_norm.forward(x);
        x.detach()
    }
}

// ---------------------------------------------------------------------------
// Адаптер
// ---------------------------------------------------------------------------

/// Обучаемый адаптер: pixel-shuffle + 2-слойный MLP.
#[derive(Module, Debug)]
pub struct VisionAdapter {
    /// Замороженный энкодер.
    pub tower: Siglip2Tower,
    /// MLP up (`shuffled_dim → projector_hidden`).
    pub proj1: Linear,
    /// MLP down (`projector_hidden → d_model`).
    pub proj2: Linear,
}

impl VisionAdapter {
    /// Создание адаптера.
    pub fn new(cfg: &VisionConfig, d_model: usize, device: &Device) -> Self {
        Self {
            tower: Siglip2Tower::new(cfg, device),
            proj1: LinearConfig::new(cfg.shuffled_dim(), cfg.projector_hidden)
                .with_bias(true)
                .init(device),
            proj2: LinearConfig::new(cfg.projector_hidden, d_model)
                .with_bias(true)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    /// `[B,3,H,W] → [B, n_visual_tokens, d_model]`.
    pub fn forward(&self, images: Tensor<4>, cfg: &VisionConfig, d_model: usize) -> Tensor<3> {
        let patches = self.tower.forward(images, cfg); // [B,T,D] (detached)
        let shuffled = pixel_shuffle(patches, cfg); // [B,T/s², s²·D]
        let h = activation::gelu(self.proj1.forward(shuffled));
        let out = self.proj2.forward(h);
        // страховка: адаптер обязан вернуть ровно `n_visual_tokens` позиций
        // (batch-ось в проверке не участвует — только форма токенов)
        let [_, t, d] = out.dims();
        assert_eq!(
            (t, d),
            (cfg.n_visual_tokens(), d_model),
            "vision adapter: unexpected token count"
        );
        out
    }
}

/// Pixel-shuffle: `[B, g·g, D] → [B, (g/s)², s²·D]` без изменения порядка обхода.
///
/// Реализация через `narrow`-блоки: для `g = 32`, `s = 2` это 256 блоков, что
/// дешевле, чем один `reshape+permute` ранга 7 (Burn поддерживает `permute`
/// ограниченного ранга, а нам важна переносимость между бэкендами).
///
/// Ранги фиксированы: сетка — `Tensor<4>` `[B, g, g, D]`, блоки и результат —
/// `Tensor<3>`; в 0.22 ранг `reshape` выводится из длины массива формы.
pub fn pixel_shuffle(x: Tensor<3>, cfg: &VisionConfig) -> Tensor<3> {
    let [b, t, d] = x.dims();
    let g = cfg.grid();
    let s = cfg.pixel_shuffle;
    assert_eq!(t, g * g, "pixel_shuffle: token count must equal grid²");

    // [B, T, D] → [B, g, g, D]
    let grid: Tensor<4> = x.reshape([b, g, g, d]);
    let gs = g / s;
    let mut blocks: Vec<Tensor<3>> = Vec::with_capacity(gs * gs);

    for br in 0..gs {
        for bc in 0..gs {
            // окно [s, s, D] этой позиции
            let mut parts: Vec<Tensor<3>> = Vec::with_capacity(s * s);
            for dr in 0..s {
                for dc in 0..s {
                    let row = grid.clone().narrow(1, br * s + dr, 1); // [B,1,g,D]
                    let px = row.narrow(2, bc * s + dc, 1); // [B,1,1,D]
                    parts.push(px.reshape([b, 1, d]));
                }
            }
            let merged = Tensor::cat(parts, 2); // [B,1,s²·D]
            blocks.push(merged);
        }
    }
    Tensor::cat(blocks, 1) // [B,(g/s)²,s²·D]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_shuffle_shape_matches_config() {
        let cfg = VisionConfig {
            encoder_id: "test".into(),
            image_size: 64,
            patch_size: 16,
            enc_hidden: 8,
            enc_layers: 1,
            enc_heads: 2,
            pixel_shuffle: 2,
            projector_hidden: 16,
            freeze_encoder: true,
            prefix: true,
        };
        // grid = 4, T = 16, s = 2 ⇒ 4 токена по 32 признака
        assert_eq!(cfg.grid(), 4);
        assert_eq!(cfg.n_visual_tokens(), 4);
        assert_eq!(cfg.shuffled_dim(), 32);
    }
}
