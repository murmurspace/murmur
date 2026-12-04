//! Трансформерный блок: pre-norm → mixer → residual → pre-norm → MLP → residual.
//!
//! `mixer` — либо GDN-2, либо full attention (гибрид 3:1). Блок знает про
//! AdaLN-модуляцию итерации loop-а и про DCA (история слоёв), но не знает, на
//! какой итерации он находится: это решает [`super::loop_core`].

use burn::module::Module;
use burn::prelude::*;

use si_core::config::ModelConfig;

use crate::nn::attention::{GqaAttention, KvHeadConfig};
use crate::nn::dca::DcaLayer;
use crate::nn::gdn2::Gdn2Layer;
use crate::nn::mlp::SwiGlu;
use crate::nn::rmsnorm::{ModulatedRmsNorm, Modulation};
use crate::state::LayerState;

/// Token-mixer блока (ровно один из вариантов активен).
#[derive(Module, Debug)]
pub struct Mixer {
    /// GDN-2 (линейное внимание, основной путь).
    pub gdn2: Option<Gdn2Layer>,
    /// Full attention (каждый `full_attention_interval`-й слой).
    pub attention: Option<GqaAttention>,
}

/// Один физический блок модели.
#[derive(Module, Debug)]
pub struct TransformerBlock {
    /// Нормировка перед mixer.
    pub norm1: ModulatedRmsNorm,
    /// Mixer.
    pub mixer: Mixer,
    /// Нормировка перед MLP.
    pub norm2: ModulatedRmsNorm,
    /// Feed-forward.
    pub mlp: SwiGlu,
    /// DCA (опционально; слой-специфичен).
    pub dca: Option<DcaLayer>,
}

impl TransformerBlock {
    /// Создание блока `index` в модели.
    pub fn new(cfg: &ModelConfig, index: usize, device: &Device) -> Self {
        let d = cfg.d_model;
        let is_attn = cfg.is_full_attention(index);
        let mixer = if is_attn {
            Mixer {
                gdn2: None,
                attention: Some(GqaAttention::new(
                    d,
                    KvHeadConfig {
                        n_heads: cfg.n_heads,
                        n_kv_heads: cfg.n_kv_heads,
                        head_dim: cfg.head_dim,
                        rope_theta: cfg.rope_theta,
                    },
                    device,
                )),
            }
        } else {
            Mixer {
                gdn2: Some(Gdn2Layer::new(&cfg.gdn, d, device)),
                attention: None,
            }
        };

        // DCA включается, если механизм включён и слой попадает в политику
        // `every_n_layers`; история при этом — предыдущие слои модели.
        let dca = (cfg.dca.enabled
            && cfg.dca.every_n_layers.max(1) > 0
            && index.is_multiple_of(cfg.dca.every_n_layers.max(1))
            && index > 0)
            .then(|| {
                let history = cfg.dca.history_len(cfg.n_layers);
                DcaLayer::new(d, &cfg.dca, history, device)
            });

        Self {
            norm1: ModulatedRmsNorm::new(d, cfg.norm_eps, device),
            mixer,
            norm2: ModulatedRmsNorm::new(d, cfg.norm_eps, device),
            mlp: SwiGlu::new(&cfg.mlp, d, device),
            dca,
        }
    }

    /// Прямой проход блока.
    ///
    /// * `x : [B, S, D]`;
    /// * `mask` — причинная маска (для attention-слоя);
    /// * `history` — выходы предыдущих слоёв (для DCA);
    /// * `mod_` — AdaLN-модуляция итерации loop-а.
    pub fn forward(
        &self,
        x: Tensor<3>,
        cfg: &ModelConfig,
        mask: Tensor<4, Bool>,
        history: &[Tensor<3>],
        mod_: Option<Modulation>,
    ) -> Tensor<3> {
        let normed1 = self.norm1.forward(x.clone(), mod_.clone());

        let mixed = match (&self.mixer.gdn2, &self.mixer.attention) {
            (Some(g), _) => g.forward_train(normed1, &cfg.gdn),
            (None, Some(a)) => a.forward(
                normed1,
                KvHeadConfig {
                    n_heads: cfg.n_heads,
                    n_kv_heads: cfg.n_kv_heads,
                    head_dim: cfg.head_dim,
                    rope_theta: cfg.rope_theta,
                },
                Some(mask),
            ),
            (None, None) => unreachable!("block must have exactly one mixer"),
        };

        let mut h = x + mixed;

        // DCA: residual-добавка по истории слоёв (при init = 0, T4.1).
        if let Some(dca) = &self.dca {
            h = dca.forward(h, history, &cfg.dca);
        }

        let normed2 = self.norm2.forward(h.clone(), mod_);
        h + self.mlp.forward(normed2)
    }

    /// Прямой проход одного токена (декод-путь).
    ///
    /// Последовательный аналог [`Self::forward`]: `x : [B, 1, D]`, маски нет
    /// (причинность обеспечивает само состояние — кэши и рекуррентный state
    /// содержат только прошлое), а `state` обновляется на месте.
    ///
    /// * `history` — выходы предыдущих слоёв **этой же позиции** `[B,1,D]`
    ///   (DCA работает по глубине, а не по времени, поэтому для эквивалентности
    ///   достаточно текущей позиции);
    /// * `mod_` — AdaLN-модуляция итерации loop-а (как в полном пути);
    /// * `pos` — абсолютный номер позиции (для RoPE в attention-слое).
    ///
    /// Эквивалентность полному forward-у проверяется тестом
    /// `tests/decode_equivalence.rs`.
    pub fn forward_decode(
        &self,
        x: Tensor<3>,
        cfg: &ModelConfig,
        history: &[Tensor<3>],
        mod_: Option<Modulation>,
        state: &mut LayerState,
        pos: usize,
    ) -> Tensor<3> {
        let normed1 = self.norm1.forward(x.clone(), mod_.clone());

        let heads = KvHeadConfig {
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
        };
        let mixed = match (&self.mixer.gdn2, &self.mixer.attention, &mut *state) {
            (Some(g), _, LayerState::Gdn2(st)) => {
                let [b, s, d] = normed1.dims();
                assert_eq!(s, 1, "forward_decode: одна позиция на шаг");
                // Слой работает с `[B, D]`; `st.clone()` — дешёвый handle, а не
                // копия данных (тензор передаётся по значению в контракте).
                let (y, new_st) = g.forward_decode(normed1.reshape([b, d]), &cfg.gdn, st.clone());
                *st = new_st;
                y.reshape([b, 1, d])
            }
            (None, Some(a), LayerState::Attention(cache)) => {
                a.forward_decode(normed1, heads, cache, pos)
            }
            _ => panic!("forward_decode: тип состояния не совпадает с mixer-ом блока"),
        };

        let mut h = x + mixed;

        // DCA: residual-добавка по истории слоёв (при init = 0, T4.1).
        if let Some(dca) = &self.dca {
            h = dca.forward(h, history, &cfg.dca);
        }

        let normed2 = self.norm2.forward(h.clone(), mod_);
        h + self.mlp.forward(normed2)
    }
}
