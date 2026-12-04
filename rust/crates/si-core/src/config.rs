//! Конфигурация модели, обучения и RL.
//!
//! Источники значений: `SPEC.md` §3/§9/§10/§13, `THEORY.md` §1–§2.
//! Всё, что помечено в спеке как ГИПОТЕЗА, здесь оформлено как **выключаемый флаг**
//! (абляция A–I из SPEC §4), а не как захардкоженное поведение.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

// ---------------------------------------------------------------------------
// GDN-2
// ---------------------------------------------------------------------------

/// Режим erase-гейта.
///
/// * `ChannelWise` — GDN-2 (arXiv:2605.22791): `u = b ⊙ k`, поканальный erase.
///   Оценка роста: [`crate::math::erase_expand_bound`] (`1 + ‖k‖‖u‖`) — Warmup.lean,
///   константа `√(1+‖k‖²‖u‖²)` **опровергнута** (ℚ-контрпример).
/// * `Symmetric` — Stable GDN-2 (arXiv:2611.34051): `u = β k`,
///   `β‖k‖² ≤ 2` ⇒ erase не растягивает норму (`erase_nonexpansive_symm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EraseMode {
    /// `u = b ⊙ k` — поканальный erase-гейт.
    ChannelWise,
    /// `u = β · k` со стабилизацией `0 ≤ β‖k‖² ≤ 2`.
    Symmetric,
}

/// Предел `chunk_size · |decay_min|` для chunkwise-пути GDN-2.
///
/// `σ = Σ g` внутри чанка, поэтому `|σ| ≤ chunk_size · |decay_min|`, а
/// chunked-путь считает абсолютные множители `e^{±σ}`. В f32 переполнение
/// наступает при `chunk_size · |decay_min| > 88.7` (измерено: `g = −1.4` при
/// `chunk = 64` даёт 14368 из 16384 NaN). Потолок 80 оставляет запас ~10 %.
pub const DECAY_SIGMA_LIMIT: f64 = 80.0;

/// Параметры GDN-2-микшера (один слой).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gdn2Config {
    /// Число голов.
    pub n_heads: usize,
    /// Размерность ключа/erase-направления в голове (`dK`).
    pub head_k_dim: usize,
    /// Размерность значения в голове (`dV`).
    pub head_v_dim: usize,
    /// Ядро короткой свёртки на q/k/v (FLA: `k=4`, SiLU).
    pub conv_kernel: usize,
    /// Размер чанка для тренировочного (chunked WY) пути. 64 в FLA.
    pub chunk_size: usize,
    /// Размер под-чанка для треугольного solve. 16 в FLA.
    pub sub_chunk: usize,
    /// Нижняя граница `g` (лог-пространство decay). Защита от `exp`-переполнения
    /// в chunkwise обязана удовлетворять `chunk_size · |decay_min| ≤ 80`
    /// (см. [`DECAY_SIGMA_LIMIT`]).
    ///
    /// Граница в модели не «жёсткая»: `g` получается гладким отображением
    /// (`si_model::nn::gdn2::soft_clamp`), поэтому внутри диапазона decay
    /// обучается, а сама граница работает как предел, а не как срез градиента.
    pub decay_min: f64,
    /// Верхняя граница `g` (обычно 0: decay не усиливает).
    pub decay_max: f64,
    /// `dt`-параметризация: нижняя граница softplus-аргумента.
    pub dt_min: f64,
    /// `dt`-параметризация: верхняя граница.
    pub dt_max: f64,
    /// Начальное значение `A_log` (per-head): `g = −exp(A_log)·softplus(·)`.
    pub a_log_init: f64,
    /// Режим erase-гейта (см. [`EraseMode`]).
    pub erase: EraseMode,
    /// L2-нормировка q и k внутри ядра (FLA делает это в ядре, не в проекциях).
    pub normalize_qk: bool,
    /// Выходной гейт (`o = o ⊙ sigmoid(W_g x)`) — как в GDN/GatedAttn.
    pub output_gate: bool,
    /// Держать state в f32 даже при bf16-вычислениях (обязательно по THEORY §2).
    pub state_f32: bool,
    /// `beta_guard`: проецировать erase на нерастягивающее множество.
    pub beta_guard: bool,
}

impl Gdn2Config {
    /// Эталонная конфигурация голов (`d_model = n_heads · head_v_dim`).
    pub fn head_dim_total(&self) -> usize {
        self.n_heads * self.head_v_dim
    }

    /// Проверка внутренней согласованности.
    pub fn validate(&self, d_model: usize) -> Result<()> {
        if self.head_k_dim != self.head_v_dim {
            // Разные dK/dV поддержаны математикой, но в первой версии не нужны:
            // упрощает state-буферы и сверку с Lean (там dK, dV независимы).
            return Err(CoreError::Config(format!(
                "head_k_dim ({}) != head_v_dim ({}): поддерживается, но не входит в v1",
                self.head_k_dim, self.head_v_dim
            )));
        }
        if self.head_dim_total() != d_model {
            return Err(CoreError::Config(format!(
                "n_heads*head_v_dim = {} != d_model = {}",
                self.head_dim_total(),
                d_model
            )));
        }
        if self.chunk_size == 0 || !self.chunk_size.is_multiple_of(self.sub_chunk) {
            return Err(CoreError::Config(format!(
                "chunk_size ({}) must be a positive multiple of sub_chunk ({})",
                self.chunk_size, self.sub_chunk
            )));
        }
        if self.conv_kernel < 2 {
            return Err(CoreError::Config("conv_kernel must be >= 2".into()));
        }
        // `is_nan() || >=` в точности повторяет `!(decay_min < decay_max)`:
        // конфиг с NaN в границах decay обязан быть отвергнут, а не пройти.
        if self.decay_min.is_nan() || self.decay_max.is_nan() || self.decay_min >= self.decay_max {
            return Err(CoreError::Config("require decay_min < decay_max".into()));
        }
        if self.decay_max > 0.0 {
            // decay > 1 на шаг превращает state в источник расходимости: T1.3
            // (`state_bound`) требует ρ < 1, где ρ = e^g (1 + ‖k‖‖u‖).
            return Err(CoreError::Config(
                "decay_max must be <= 0 (decay is a contraction factor)".into(),
            ));
        }
        // Инвариант chunkwise-пути (D1): `σ = cumsum(g)` в чанке, и абсолютные
        // множители `e^{±σ}` (chunkwise.rs: `kt = k·e^{−σ}`, `ut = u·e^{σ}`)
        // переполняют f32 при `chunk_size · |decay_min| > 88.7` — порог измерен
        // на этой реализации (g = −1.4 и chunk = 64 ⇒ 14368/16384 NaN).
        // Берём запас ~10 %: потолок 80, т.е. при chunk_size = 64 предел
        // |decay_min| = 1.25, при 16 — 5.0, при 8 — 10.0.
        let sigma_max = self.chunk_size as f64 * self.decay_min.abs();
        if sigma_max > DECAY_SIGMA_LIMIT {
            return Err(CoreError::Config(format!(
                "chunk_size ({}) * |decay_min| ({}) = {sigma_max:.3} > {DECAY_SIGMA_LIMIT}: \
                 exp(±σ) переполнит f32 в chunkwise (измеренный порог 88.7)",
                self.chunk_size, self.decay_min
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// MLP
// ---------------------------------------------------------------------------

/// Тип feed-forward блока.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlpKind {
    /// `down(silu(gate(x)) * up(x))` — стандарт для компактных моделей.
    SwiGlu,
    /// `down(gelu(up(x)))` — для сверки с простыми baselines.
    Gelu,
}

/// Параметры MLP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlpConfig {
    /// Тип активации/схемы.
    pub kind: MlpKind,
    /// Скрытая размерность.
    pub hidden: usize,
}

// ---------------------------------------------------------------------------
// DCA
// ---------------------------------------------------------------------------

/// Параметры DeepCrossAttention (arXiv:2502.06785).
///
/// Математика, которую мы используем: GRN-v3 над стеком выходов слоёв и
/// depth-wise cross-attention. При init (`b = 1`, `w = 0`) смешивание равно
/// тождественному на последнем слое — `DCA.dca_init_identity` (T4.1),
/// в Rust: [`crate::math::dca_init_weights`] + [`crate::math::dca_combine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcaConfig {
    /// Включён ли механизм (абляции A–D).
    pub enabled: bool,
    /// k-DCA: сколько первых слоёв в истории.
    pub k_first: usize,
    /// k-DCA: сколько последних слоёв в истории.
    pub k_last: usize,
    /// Сколько голов у depth-wise attention.
    pub n_heads: usize,
    /// `eps` GRN-нормировки.
    pub grn_eps: f64,
    /// `Some(n)` — ограниченная история (только последние `n` слоёв), `None` — полная.
    pub max_history: Option<usize>,
    /// Применять DCA раз в `every_n_layers` слоёв (0/1 = каждый слой).
    pub every_n_layers: usize,
}

impl DcaConfig {
    /// Число слоёв в истории при глубине модели `n_layers`.
    pub fn history_len(&self, n_layers: usize) -> usize {
        let k = self.k_first + self.k_last;
        let k = self.max_history.map_or(k, |m| m.min(k));
        k.min(n_layers)
    }
}

// ---------------------------------------------------------------------------
// Recurrent Loop
// ---------------------------------------------------------------------------

/// Управление итерациями цикла (Loop Conditioning).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopConditioning {
    /// Без conditioning — baseline (конфигурация C).
    None,
    /// Скалярный learned embedding итерации, прибавляемый к скрытому состоянию.
    Additive,
    /// AdaLN: итерация модулирует scale/shift каждой нормировки.
    AdaLn,
}

/// Передача истории между итерациями (History State).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryStateMode {
    /// Только скрытое состояние (обычный looped transformer).
    None,
    /// `h_r = Block(h_{r-1}) + λ_r · h_{r-1}` — структурированная передача.
    Hidden,
    /// `h_r = Block(h_{r-1} + λ_r · (h_{r-1} − h_{r-2}))` — lag-1 difference
    /// (THEORY §2: улучшает экстраполяцию по глубине).
    LagOneDifference,
}

/// Параметры recurrent loop (THEORY §2, arXiv:2610.00673 / 2609.36636).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopConfig {
    /// Включён ли loop (абляции A/C/D).
    pub enabled: bool,
    /// Физические блоки `[start, end)`, которые переиспользуются как recurrent core.
    pub core_start: usize,
    /// Конец (исключающая) диапазона core-блоков.
    pub core_end: usize,
    /// Число итераций на обучении.
    pub n_iter_train: usize,
    /// Число итераций на инференсе (может отличаться — проверка экстраполяции).
    pub n_iter_eval: usize,
    /// Случайное число итераций из `iter_choices` на каждом шаге (робастность).
    pub randomize_iterations: bool,
    /// Допустимые числа итераций. R = 1 **исключён**: гейты схлопываются (THEORY §2).
    pub iter_choices: Vec<usize>,
    /// Как сообщать блоку номер итерации.
    pub conditioning: LoopConditioning,
    /// Как передавать историю между итерациями.
    pub history: HistoryStateMode,
    /// Делить KV-кэш между итерациями (экономия ~50% памяти).
    pub share_kv_cache: bool,
    /// `β` KL/entropy-регуляризации exit-гейта (THEORY §2: 0.15).
    pub exit_entropy_beta: f64,
}

impl LoopConfig {
    /// Число переиспользуемых блоков.
    pub fn core_len(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    /// Действующий вес `β` entropy-регуляризации exit-гейта (SPEC, Loop Conditioning).
    ///
    /// Лосс шага — `CE + β · H(exit)`, где `H` — энтропия распределения выхода по
    /// итерациям (softmax по оси итераций). Функция отвечает на единственный
    /// вопрос тренера: **надо ли считать терм вообще**. Ноль здесь — это не
    /// «маленький вес», а гарантия нулевых накладных расходов: `si-model`
    /// получает флаг и не строит ни одного узла графа под exit-гейт, а
    /// `si-train` не зовёт ни одного лишнего `backward`.
    ///
    /// `0` возвращается, если:
    /// * loop выключен (`enabled = false`) — exit-гейта в лоссе не существует;
    /// * `β` не положителен (регуляризация отключена вручную) или не конечен
    ///   (испорченный конфиг/чекпоинт: `inf · H` или `NaN · H` убили бы шаг).
    pub fn exit_entropy_weight(&self) -> f32 {
        if !self.enabled {
            return 0.0;
        }
        let beta = self.exit_entropy_beta;
        if !beta.is_finite() || beta <= 0.0 {
            return 0.0;
        }
        beta as f32
    }

    pub fn validate(&self, n_layers: usize) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        // `β` обязан быть конечным и неотрицательным: `β = NaN` сделал бы лосс
        // NaN на каждом шаге, а `β < 0` — поощрял бы схлопывание гейта (обратный
        // знак у энтропии), то есть ровно то, от чего регуляризация защищает.
        if !self.exit_entropy_beta.is_finite() || self.exit_entropy_beta < 0.0 {
            return Err(CoreError::Config(format!(
                "exit_entropy_beta must be finite and >= 0, got {}",
                self.exit_entropy_beta
            )));
        }
        if self.core_len() == 0 || self.core_end > n_layers || self.core_start >= self.core_end {
            return Err(CoreError::Config(format!(
                "loop core [{}, {}) is not a non-empty subrange of n_layers = {}",
                self.core_start, self.core_end, n_layers
            )));
        }
        if self.n_iter_train < 2 || self.n_iter_eval < 1 {
            return Err(CoreError::Config(
                "require n_iter_train >= 2 (R=1 collapses gates) and n_iter_eval >= 1".into(),
            ));
        }
        if self.randomize_iterations && self.iter_choices.iter().any(|&r| r < 2) {
            return Err(CoreError::Config(
                "iter_choices must not contain R < 2 (see THEORY §2)".into(),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Vision
// ---------------------------------------------------------------------------

/// Замороженный визуальный энкодер SigLIP-2 + обучаемый адаптер.
///
/// Схема: ViT → патчи `[N, hidden]` → pixel-shuffle `s×s` → `[N/s², s²·hidden]`
/// → 2-слойный MLP (GELU) → `d_model` → prefix-токены языкового контекста.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionConfig {
    /// Идентификатор чекпоинта (например `google/siglip2-base-patch16-512`).
    pub encoder_id: String,
    /// Сторона входного изображения (квадрат).
    pub image_size: usize,
    /// Размер патча ViT.
    pub patch_size: usize,
    /// Скрытая размерность ViT.
    pub enc_hidden: usize,
    /// Число слоёв ViT.
    pub enc_layers: usize,
    /// Число голов ViT.
    pub enc_heads: usize,
    /// Кратность pixel-shuffle по стороне (`2` ⇒ площадь /4).
    pub pixel_shuffle: usize,
    /// Скрытая размерность проектора.
    pub projector_hidden: usize,
    /// Энкодер всегда заморожен в v1 (SPEC §3.6); флаг — для будущих абляций.
    pub freeze_encoder: bool,
    /// Положение визуальных токенов: `true` — перед текстом (prefix), `false` — после.
    pub prefix: bool,
}

impl VisionConfig {
    /// Число патчей на стороне.
    pub fn grid(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Число визуальных токенов после pixel-shuffle.
    pub fn n_visual_tokens(&self) -> usize {
        let g = self.grid();
        let s = self.pixel_shuffle.max(1);
        (g / s) * (g / s)
    }

    /// Размерность токена после pixel-shuffle (вход проектора).
    pub fn shuffled_dim(&self) -> usize {
        self.enc_hidden * self.pixel_shuffle * self.pixel_shuffle
    }

    pub fn validate(&self) -> Result<()> {
        let g = self.grid();
        // `is_multiple_of` вместо `%` семантически тот же тест делимости; при
        // нулевом делителе он даёт `x == 0` вместо паники, но `patch_size == 0`
        // до этой строки не доживает — падает деление внутри `grid()`.
        if g == 0 || !self.image_size.is_multiple_of(self.patch_size) {
            return Err(CoreError::Config(
                "image_size must be a positive multiple of patch_size".into(),
            ));
        }
        // Здесь нулевой `pixel_shuffle` отсекается левым операндом `||` (в старом
        // виде — до вычисления `%`), так что порядок проверок и вердикт те же.
        if self.pixel_shuffle == 0 || !g.is_multiple_of(self.pixel_shuffle) {
            return Err(CoreError::Config(
                "pixel_shuffle must be positive and divide the patch grid".into(),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Модель
// ---------------------------------------------------------------------------

/// Полная конфигурация модели.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Размер словаря.
    pub vocab_size: usize,
    /// Ширина модели.
    pub d_model: usize,
    /// Максимальная длина последовательности (текст + визуальные токены).
    pub max_seq_len: usize,
    /// Число физических блоков.
    pub n_layers: usize,
    /// Гибрид 3:1 как у Qwen3.5 (`full_attention_interval = 4`).
    /// `0` — все слои GDN-2.
    pub full_attention_interval: usize,
    /// Число голов full attention.
    pub n_heads: usize,
    /// Число KV-голов (GQA).
    pub n_kv_heads: usize,
    /// Размерность головы full attention.
    pub head_dim: usize,
    /// `eps` нормализаций.
    pub norm_eps: f64,
    /// База RoPE.
    pub rope_theta: f64,
    /// GDN-2-микшер.
    pub gdn: Gdn2Config,
    /// MLP.
    pub mlp: MlpConfig,
    /// DCA.
    pub dca: DcaConfig,
    /// Recurrent loop.
    pub rec: LoopConfig,
    /// Визуальный вход (`None` — текстовая-only абляция).
    pub vision: Option<VisionConfig>,
}

impl ModelConfig {
    /// Прототип 10–20M параметров (SPEC §9).
    pub fn prototype() -> Self {
        Self {
            vocab_size: 16_384,
            d_model: 256,
            max_seq_len: 1_024,
            n_layers: 8,
            full_attention_interval: 4,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            norm_eps: 1e-6,
            rope_theta: 10_000.0,
            gdn: Gdn2Config {
                n_heads: 4,
                head_k_dim: 64,
                head_v_dim: 64,
                conv_kernel: 4,
                chunk_size: 64,
                sub_chunk: 16,
                // Пер-токенный лог-decay. Границы держат `exp` в пределах f32
                // при чанке 64: при g = -0.5 фактор `exp(-sigma)` достигает
                // e^{31.5} ≈ 5e13 — далеко от переполнения, а произведение
                // ũ·k̃ᵀ всё равно зависит только от разностей σ_i − σ_j (≤ 0).
                // Значение -20 (допустимое математически) в chunked-пути давало
                // e^{1260} → Inf → NaN уже на первом шаге обучения.
                decay_min: -0.5,
                decay_max: 0.0,
                dt_min: 1e-3,
                dt_max: 0.1,
                a_log_init: 0.0,
                erase: EraseMode::ChannelWise,
                normalize_qk: true,
                output_gate: true,
                state_f32: true,
                beta_guard: true,
            },
            mlp: MlpConfig {
                kind: MlpKind::SwiGlu,
                hidden: 704,
            },
            dca: DcaConfig {
                enabled: false,
                k_first: 2,
                k_last: 2,
                n_heads: 4,
                grn_eps: 1e-6,
                max_history: None,
                every_n_layers: 1,
            },
            rec: LoopConfig {
                enabled: false,
                core_start: 3,
                core_end: 6,
                n_iter_train: 4,
                n_iter_eval: 4,
                randomize_iterations: true,
                iter_choices: vec![2, 3, 4],
                conditioning: LoopConditioning::AdaLn,
                history: HistoryStateMode::LagOneDifference,
                share_kv_cache: true,
                exit_entropy_beta: 0.15,
            },
            vision: None,
        }
    }

    /// Основная исследовательская модель 30–60M обучаемых параметров (SPEC §9).
    ///
    /// Бюджет считается по **обучаемому** ядру: эмбеддинг (он же выходная матрица —
    /// weight tying), блоки, recurrent loop, визуальный адаптер. Замороженный
    /// SigLIP-2 (~91M) в бюджет не входит — он не обучается (SPEC §3.6/§9).
    ///
    /// Числа подобраны под `d_model = 512`, 9 слоёв, DCA на **каждом** слое,
    /// словарь 16384, MLP 896 (1.75·d), проектор 1024. Итог ≈ 58M trainable
    /// (включая обучаемый визуальный адаптер), ≈ 144M с замороженным SigLIP-2.
    pub fn research() -> Self {
        Self {
            vocab_size: 16_384,
            d_model: 512,
            max_seq_len: 2_048,
            n_layers: 9,
            full_attention_interval: 4,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 64,
            norm_eps: 1e-6,
            rope_theta: 10_000.0,
            gdn: Gdn2Config {
                n_heads: 8,
                head_k_dim: 64,
                head_v_dim: 64,
                conv_kernel: 4,
                chunk_size: 64,
                sub_chunk: 16,
                // Пер-токенный лог-decay. Границы держат `exp` в пределах f32
                // при чанке 64: при g = -0.5 фактор `exp(-sigma)` достигает
                // e^{31.5} ≈ 5e13 — далеко от переполнения, а произведение
                // ũ·k̃ᵀ всё равно зависит только от разностей σ_i − σ_j (≤ 0).
                // Значение -20 (допустимое математически) в chunked-пути давало
                // e^{1260} → Inf → NaN уже на первом шаге обучения.
                decay_min: -0.5,
                decay_max: 0.0,
                dt_min: 1e-3,
                dt_max: 0.1,
                a_log_init: 0.0,
                erase: EraseMode::ChannelWise,
                normalize_qk: true,
                output_gate: true,
                state_f32: true,
                beta_guard: true,
            },
            mlp: MlpConfig {
                kind: MlpKind::SwiGlu,
                hidden: 896,
            },
            dca: DcaConfig {
                enabled: true,
                k_first: 2,
                k_last: 2,
                n_heads: 8,
                grn_eps: 1e-6,
                max_history: None,
                // DCA на каждом слое — основная исследуемая архитектура (SPEC §4.D).
                every_n_layers: 1,
            },
            rec: LoopConfig {
                enabled: true,
                core_start: 4,
                core_end: 8,
                n_iter_train: 4,
                n_iter_eval: 4,
                randomize_iterations: true,
                iter_choices: vec![2, 3, 4],
                conditioning: LoopConditioning::AdaLn,
                history: HistoryStateMode::LagOneDifference,
                share_kv_cache: true,
                exit_entropy_beta: 0.15,
            },
            vision: Some(VisionConfig {
                encoder_id: "google/siglip2-base-patch16-512".into(),
                image_size: 512,
                patch_size: 16,
                enc_hidden: 768,
                enc_layers: 12,
                enc_heads: 12,
                pixel_shuffle: 2,
                projector_hidden: 1_024,
                freeze_encoder: true,
                prefix: true,
            }),
        }
    }

    /// Является ли слой `i` слоем full attention (гибрид 3:1).
    pub fn is_full_attention(&self, i: usize) -> bool {
        self.full_attention_interval != 0 && (i + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Является ли слой `i` частью recurrent core.
    pub fn is_core_layer(&self, i: usize) -> bool {
        self.rec.enabled && i >= self.rec.core_start && i < self.rec.core_end
    }

    /// Полная проверка конфигурации.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.n_layers == 0 {
            return Err(CoreError::Config(
                "d_model and n_layers must be positive".into(),
            ));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(CoreError::Config(
                "n_heads must be divisible by n_kv_heads (GQA)".into(),
            ));
        }
        if self.n_heads * self.head_dim != self.d_model {
            return Err(CoreError::Config(format!(
                "n_heads*head_dim = {} != d_model = {}",
                self.n_heads * self.head_dim,
                self.d_model
            )));
        }
        self.gdn.validate(self.d_model)?;
        self.rec.validate(self.n_layers)?;
        if let Some(v) = &self.vision {
            v.validate()?;
        }
        if self.rec.enabled && self.rec.core_end > self.n_layers {
            return Err(CoreError::Config("loop core exceeds n_layers".into()));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Обучение
// ---------------------------------------------------------------------------

/// Расписание learning rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LrSchedule {
    /// Линейный warmup + косинус до `min_lr_ratio`.
    Cosine,
    /// Линейный warmup + константа (для коротких абляций).
    Constant,
    /// warmup + обратный корень (масштабирование по числу токенов).
    InvSqrt,
}

/// Политика gradient checkpointing.
///
/// Сегмент рекомпьюта — это участок forward-прохода, активации которого не
/// удерживаются в графе, а пересчитываются на backward. Чем мельче сегмент, тем
/// ниже пик памяти и тем дороже шаг (каждый сегмент считается дважды).
///
/// Разрешение на сам приём (пересчёт детерминированного forward-а даёт тот же
/// градиент) — Lean `SpatialIntel/Recompute.lean`: `surrogate_grad_eq` (L1) и
/// `recompute_eq_grad` (следствие, гипотеза `hderiv` — обе реализации forward-а
/// обязаны быть одним и тем же вычислительным путём).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Recompute {
    /// Без рекомпьюта.
    None,
    /// Рекомпьют только итераций recurrent core (самый дорогой по активациям участок).
    ///
    /// Гранулярность — одна итерация целиком (все core-блоки разом, вариант (ii)
    /// `perf-plan` §2.1-a): пик = один прогон итерации.
    LoopOnly,
    /// Полный рекомпьют блока.
    Full,
    /// Рекомпьют **каждой** итерации отдельно: сегмент = `(блок, итерация)`.
    ///
    /// Вариант (iii) `perf-plan` §2.1-a (`perf-mem-ce` §6.3): пик определяется
    /// одним прогоном блока, а не всеми `R` итерациями и не всеми слоями.
    /// Требует включённого loop (`rec.enabled`) — иначе пересчитывать нечего.
    EveryIteration,
}

/// Конфигурация обучения (SPEC §10, §13.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    /// Длина последовательности.
    pub seq_len: usize,
    /// Микро-батч на шаг.
    pub micro_batch: usize,
    /// Накопление градиента.
    pub grad_accum: usize,
    /// Пиковый LR.
    pub lr: f64,
    /// Доля LR в конце.
    pub min_lr_ratio: f64,
    /// Warmup. **1000 шагов обязательны** для loop-моделей (THEORY §2).
    pub warmup_steps: usize,
    /// Расписание.
    pub schedule: LrSchedule,
    /// AdamW weight decay.
    pub weight_decay: f64,
    /// AdamW beta1.
    pub beta1: f64,
    /// AdamW beta2.
    pub beta2: f64,
    /// AdamW eps.
    pub eps: f64,
    /// Клип нормы градиента.
    pub grad_clip: f64,
    /// Максимум шагов (0 — считать из `tokens_budget`).
    pub max_steps: usize,
    /// Бюджет токенов.
    pub tokens_budget: u64,
    /// Период логгирования.
    pub log_every: usize,
    /// Период валидации.
    pub eval_every: usize,
    /// Период чекпоинта.
    pub ckpt_every: usize,
    /// Seed (данные, инициализация, сэмплирование итераций).
    pub seed: u64,
    /// bf16 compute + fp32 master weights.
    pub bf16: bool,
    /// Рекомпьют активаций.
    pub recompute: Recompute,
    /// Сколько последних чекпоинтов хранить в `out_dir/ckpt` (retention).
    ///
    /// Один чекпоинт — это тройка `meta + model + opt`; на модели проекта это
    /// ~550 МБ, поэтому без чистки прогон на 39 332 шага при `ckpt_every = 1000`
    /// занимает ~22 ГБ. Значение — «сколько последних шагов оставить»;
    /// чекпоинт, помеченный лучшим по валидации, не удаляется никогда.
    ///
    /// * `None` (по умолчанию) — не удаляется ничего: прежнее поведение,
    ///   конфигурации, записанные до появления ключа, читаются как `None`;
    /// * `Some(0)` — то же, что `None` (retention выключен); ноль как «удалить
    ///   всё» запрещён, иначе прогон остался бы без единого чекпоинта;
    /// * `Some(n)` — после успешной записи нового чекпоинта удаляются все,
    ///   кроме последних `n` по шагу и кроме лучшего по валидации.
    ///
    /// Поле не участвует в каноническом JSON при `None`
    /// (`skip_serializing_if`), поэтому `cfg_hash` старых запусков не меняется:
    /// resume на прежнем чекпоинте продолжает работать.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ckpt_keep: Option<usize>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            seq_len: 2_048,
            micro_batch: 4,
            grad_accum: 8,
            lr: 3e-4,
            min_lr_ratio: 0.1,
            warmup_steps: 1_000,
            schedule: LrSchedule::Cosine,
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: 1.0,
            max_steps: 0,
            tokens_budget: 20_000_000,
            log_every: 10,
            eval_every: 500,
            ckpt_every: 1_000,
            seed: 0xC0FFEE,
            bf16: true,
            recompute: Recompute::LoopOnly,
            ckpt_keep: None,
        }
    }
}

impl TrainConfig {
    /// Токенов за один оптимизационный шаг.
    pub fn tokens_per_step(&self) -> u64 {
        (self.seq_len * self.micro_batch * self.grad_accum) as u64
    }

    /// Число шагов до исчерпания бюджета (если `max_steps == 0`).
    pub fn steps_from_budget(&self) -> usize {
        if self.max_steps > 0 {
            return self.max_steps;
        }
        let per_step = self.tokens_per_step().max(1);
        self.tokens_budget.div_ceil(per_step) as usize
    }

    /// Действующее правило retention чекпоинтов: `None` — не удалять ничего.
    ///
    /// `Some(0)` трактуется как выключенное правило (см. [`Self::ckpt_keep`]):
    /// «оставить ноль последних» означало бы удалить все чекпоинты прогона.
    pub fn ckpt_keep_effective(&self) -> Option<usize> {
        self.ckpt_keep.filter(|n| *n > 0)
    }

    /// LR на шаге `step` (0-based) для выбранного расписания.
    pub fn lr_at(&self, step: usize, total_steps: usize) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.lr * (step as f64 + 1.0) / self.warmup_steps as f64;
        }
        let t = (step - self.warmup_steps) as f64;
        let span = (total_steps.saturating_sub(self.warmup_steps)).max(1) as f64;
        match self.schedule {
            LrSchedule::Constant => self.lr,
            LrSchedule::InvSqrt => self.lr / (t + 1.0).sqrt(),
            LrSchedule::Cosine => {
                let p = (t / span).clamp(0.0, 1.0);
                let min = self.lr * self.min_lr_ratio;
                min + 0.5 * (self.lr - min) * (1.0 + (std::f64::consts::PI * p).cos())
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.seq_len == 0 || self.micro_batch == 0 {
            return Err(CoreError::Config(
                "seq_len and micro_batch must be positive".into(),
            ));
        }
        if self.lr <= 0.0 {
            return Err(CoreError::Config("lr must be positive".into()));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RL (GRPO)
// ---------------------------------------------------------------------------

/// Веса награды для verifiable-reward RL (SPEC §10, этап 5).
///
/// Важно (SPEC §9/§10): **длина рассуждения не вознаграждается**, только
/// правильность, единицы и соблюдение ограничений.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardWeights {
    /// Правильный численный ответ.
    pub correct_answer: f64,
    /// Правильные единицы измерения.
    pub correct_units: f64,
    /// Соблюдение геометрических ограничений/условий.
    pub constraints_ok: f64,
    /// Корректный формат ответа.
    pub format_ok: f64,
    /// Штраф за выдуманные визуальные детали.
    pub hallucination_penalty: f64,
}

impl Default for RewardWeights {
    fn default() -> Self {
        Self {
            correct_answer: 1.0,
            correct_units: 0.05,
            constraints_ok: 0.1,
            format_ok: 0.02,
            hallucination_penalty: 0.2,
        }
    }
}

/// Конфигурация GRPO (arXiv:2402.03300).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlConfig {
    /// Размер группы сэмплов на один промпт.
    pub group_size: usize,
    /// Коэффициент KL к SFT-политике.
    pub kl_coef: f64,
    /// Клип отношения вероятностей.
    pub clip_eps: f64,
    /// LR (обычно на порядок ниже SFT).
    pub lr: f64,
    /// Максимум новых токенов.
    pub max_new_tokens: usize,
    /// Число задач в RL-корпусе (SPEC §10: 20–50K).
    pub n_tasks: usize,
    /// Веса награды.
    pub reward: RewardWeights,
}

impl Default for RlConfig {
    fn default() -> Self {
        Self {
            group_size: 8,
            kl_coef: 0.02,
            clip_eps: 0.2,
            lr: 1e-5,
            max_new_tokens: 512,
            n_tasks: 20_000,
            reward: RewardWeights::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Полная конфигурация запуска
// ---------------------------------------------------------------------------

/// Всё, что нужно для воспроизводимого запуска.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunConfig {
    /// Имя запуска (директория артефактов).
    pub name: String,
    /// Модель.
    pub model: ModelConfig,
    /// Обучение.
    pub train: TrainConfig,
    /// RL (этап 5; `None` — не запускаем).
    pub rl: Option<RlConfig>,
    /// Каталог артефактов.
    pub out_dir: String,
}

impl RunConfig {
    /// Проверка всех вложенных конфигураций.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        self.train.validate()?;
        // let-chain (edition 2024): то же, что вложенные `if let` + `if`.
        if let Some(rl) = &self.rl
            && rl.group_size < 2
        {
            return Err(CoreError::Config(
                "GRPO group_size must be >= 2 (relative advantage needs a group)".into(),
            ));
        }
        if self.train.seq_len > self.model.max_seq_len {
            return Err(CoreError::Config(format!(
                "train.seq_len ({}) > model.max_seq_len ({})",
                self.train.seq_len, self.model.max_seq_len
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Инвариант chunkwise (D1): `chunk_size · |decay_min| ≤ 80`.
    ///
    /// При `chunk_size = 64` потолок `|decay_min| = 1.25`, и конфиг с
    /// `decay_min = −2.0` (произведение 128) обязан быть отвергнут — иначе
    /// chunked-путь даёт `e^{±σ}` с `|σ|` до 128 и NaN на первом же чанке
    /// (измеренный порог переполнения f32: 88.7).
    #[test]
    fn validate_rejects_decay_that_overflows_chunkwise() {
        let mut cfg = ModelConfig::prototype().gdn;
        cfg.chunk_size = 64;
        cfg.sub_chunk = 16;
        cfg.decay_min = -2.0;
        let err = cfg
            .validate(256)
            .expect_err("chunk_size 64 × |decay_min| 2.0 = 128 > 80 обязано быть отвергнуто");
        let msg = format!("{err}");
        assert!(
            msg.contains("128") && msg.contains("decay_min"),
            "сообщение об ошибке не про инвариант chunkwise: {msg}"
        );

        // Ровно на пределе (64 × 1.25 = 80) — допустимо.
        cfg.decay_min = -1.25;
        cfg.validate(256)
            .expect("64 × 1.25 = 80 — ровно на пределе, конфиг валиден");

        // Штатные конфигурации проекта проходят инвариант с запасом:
        // prototype/research: 64 × 0.5 = 32.
        let proto = ModelConfig::prototype();
        proto.validate().expect("prototype обязан быть валидным");
        assert!(proto.gdn.chunk_size as f64 * proto.gdn.decay_min.abs() <= DECAY_SIGMA_LIMIT);
        let research = ModelConfig::research();
        research.validate().expect("research обязан быть валидным");
        assert!(research.gdn.chunk_size as f64 * research.gdn.decay_min.abs() <= DECAY_SIGMA_LIMIT);
    }

    /// `β` entropy-регуляризации exit-гейта (SPEC: 0.15) доходит до тренера
    /// **только** когда терм `β·H(exit)` вообще имеет смысл.
    ///
    /// Ноль — это выключатель, а не «маленькое значение»: по нему тренер не
    /// считает ни одного лишнего узла графа (см. `LoopConfig::exit_entropy_weight`).
    #[test]
    fn exit_entropy_weight_zero_disables_the_term() {
        // `prototype` — loop выключен: гейта в лоссе нет вовсе.
        let proto = ModelConfig::prototype();
        assert!(!proto.rec.enabled);
        assert_eq!(proto.rec.exit_entropy_beta, 0.15);
        assert_eq!(proto.rec.exit_entropy_weight(), 0.0);

        // loop включён — доезжает ровно β из конфигурации (SPEC: 0.15).
        let mut on = proto.rec.clone();
        on.enabled = true;
        assert_eq!(on.exit_entropy_weight(), 0.15f32);

        // β = 0 (регуляризация отключена вручную)
        let mut zero = on.clone();
        zero.exit_entropy_beta = 0.0;
        assert_eq!(zero.exit_entropy_weight(), 0.0);

        // испорченный конфиг: NaN/отрицательный/бесконечный β не должен
        // порождать NaN-лосс — терм просто выключается
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.15] {
            let mut cfg = on.clone();
            cfg.exit_entropy_beta = bad;
            assert_eq!(
                cfg.exit_entropy_weight(),
                0.0,
                "β = {bad} обязано выключать терм, а не течь в лосс"
            );
        }
    }

    /// `β = NaN`/`β < 0` для включённого loop — ошибка конфигурации.
    #[test]
    fn validate_rejects_nonfinite_or_negative_exit_beta() {
        let mut proto = ModelConfig::prototype();
        proto.rec.enabled = true;
        proto.rec.core_start = 3;
        proto.rec.core_end = 6;
        proto.rec.n_iter_train = 4;
        proto.rec.n_iter_eval = 4;
        proto
            .validate()
            .expect("включённый loop обязан быть валидным");

        for bad in [f64::NAN, -0.15, f64::INFINITY] {
            let mut cfg = proto.clone();
            cfg.rec.exit_entropy_beta = bad;
            let err = cfg
                .validate()
                .expect_err("некорректный exit_entropy_beta обязан быть отвергнут");
            assert!(
                format!("{err}").contains("exit_entropy_beta"),
                "сообщение не про exit_entropy_beta: {err}"
            );
        }

        // β = 0 — легальное «выключено».
        let mut zero = proto.clone();
        zero.rec.exit_entropy_beta = 0.0;
        zero.validate().expect("β = 0 — легальное отключение терма");
    }
}
