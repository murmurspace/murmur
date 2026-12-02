//! Метрики оценки: точность, perplexity, калибровка, эффективность.
//!
//! SPEC §12 требует три группы чисел, и они живут в разных пространствах, поэтому
//! не сводятся к одному «score»:
//!
//! 1. **Качество** — accuracy по категориям (язык/математика/пространство/
//!    визуальное/инженерия), а не одна общая цифра: цель проекта — показать
//!    вклад механизмов на *пространственных* задачах (SPEC §14.1).
//! 2. **Надёжность** — калибровка (ECE) и устойчивость: модель, которая права
//!    с уверенностью 51% и ошибается с уверенностью 99%, для абляций хуже
//!    честно неуверенной.
//! 3. **Эффективность** — токены/с, пиковая память, FLOPs и MFU: SPEC §13.2
//!    оценивает MFU 20–35% на RTX 4060 Ti, и это надо измерять, а не постулировать.
//!
//! ## Оценки FLOPs — это оценки
//!
//! `estimate_flops` считает FLOPs по числу параметров и длине контекста, без
//! учёта ядер. Множители (2 на MAC, 4 на пару QK^T+AV, квадратичный член
//! full attention) помечены `[ГИПОТЕЗА]` там, где они модельные, а не точные.
//! Измеренное значение (`MFU`) всегда выводится из них и из секунд — то есть
//! это «MFU по модели», а не по профайлеру; в отчётах это надо указывать.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use si_core::config::{ModelConfig, MlpKind};

use crate::error::{EvalError, Result};

// ---------------------------------------------------------------------------
// Категории
// ---------------------------------------------------------------------------

/// Категория задачи (SPEC §1: пространство, математика, визуальное, инженерия).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// Язык и общее понимание (FineWeb-Edu, PPL-контроль).
    Language,
    /// Математика (OpenWebMath, MathSpatial-Corpus 8 000 задач).
    Math,
    /// Пространственные отношения (CLEVR, VSR, MathSpatial-Bench).
    Spatial,
    /// Визуальное понимание (AI2D, MathVista).
    Visual,
    /// Инженерные диаграммы и механизмы (MechVQA, SolidGeo).
    Engineering,
}

impl Category {
    /// Все категории в порядке отчёта.
    pub const ALL: [Self; 5] = [
        Self::Language,
        Self::Math,
        Self::Spatial,
        Self::Visual,
        Self::Engineering,
    ];

    /// Идентификатор для JSON/логов.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Language => "language",
            Self::Math => "math",
            Self::Spatial => "spatial",
            Self::Visual => "visual",
            Self::Engineering => "engineering",
        }
    }
}

// ---------------------------------------------------------------------------
// Точность
// ---------------------------------------------------------------------------

/// Точность `correct / total`; `0.0`, если измерять нечего.
pub fn accuracy(correct: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        correct as f64 / total as f64
    }
}

/// Агрегат по категории.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CategoryStats {
    /// Число примеров.
    pub total: usize,
    /// Число верных.
    pub correct: usize,
    /// Точность.
    pub accuracy: f64,
    /// Средняя уверенность модели (если собиралась).
    pub mean_confidence: Option<f64>,
}

impl CategoryStats {
    /// Добавить наблюдение.
    pub fn push(&mut self, correct: bool, confidence: Option<f64>) {
        self.total += 1;
        if correct {
            self.correct += 1;
        }
        if let Some(c) = confidence {
            let prev = self.mean_confidence.unwrap_or(0.0);
            let n = self.total as f64;
            self.mean_confidence = Some(prev + (c - prev) / n);
        }
        self.accuracy = accuracy(self.correct, self.total);
    }

    /// Слить другой агрегат (для объединения сплитов/батчей).
    pub fn merge(&mut self, other: &Self) {
        self.total += other.total;
        self.correct += other.correct;
        self.accuracy = accuracy(self.correct, self.total);
        if let Some(c) = other.mean_confidence {
            self.mean_confidence = Some(
                self.mean_confidence
                    .map(|m| (m + c) / 2.0)
                    .unwrap_or(c),
            );
        }
    }
}

/// Агрегировать наблюдения по категориям.
pub fn aggregate_categories<I>(items: I) -> BTreeMap<Category, CategoryStats>
where
    I: IntoIterator<Item = (Category, bool, Option<f64>)>,
{
    let mut out: BTreeMap<Category, CategoryStats> = BTreeMap::new();
    for (category, correct, confidence) in items {
        out.entry(category).or_default().push(correct, confidence);
    }
    out
}

/// Общий агрегат (micro-average по всем категориям).
pub fn overall_stats(per_category: &BTreeMap<Category, CategoryStats>) -> CategoryStats {
    let mut out = CategoryStats::default();
    for stats in per_category.values() {
        out.total += stats.total;
        out.correct += stats.correct;
    }
    out.accuracy = accuracy(out.correct, out.total);
    out
}

// ---------------------------------------------------------------------------
// Perplexity
// ---------------------------------------------------------------------------

/// Perplexity из среднего отрицательного логправдоподобия (натуральный логарифм).
pub fn perplexity(mean_nll: f64) -> f64 {
    if !mean_nll.is_finite() {
        return f64::INFINITY;
    }
    mean_nll.exp()
}

/// Взвешенная по токенам perplexity: `exp(Σ nll_i / Σ n_i)`.
///
/// Нельзя усреднять perplexity напрямую (нелинейна): складываются именно NLL.
pub fn perplexity_weighted(nll_sum: f64, tokens: u64) -> f64 {
    if tokens == 0 {
        return f64::INFINITY;
    }
    perplexity(nll_sum / tokens as f64)
}

// ---------------------------------------------------------------------------
// Калибровка
// ---------------------------------------------------------------------------

/// Один бин калибровочной диаграммы.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EceBin {
    /// Нижняя граница уверенности.
    pub lo: f64,
    /// Верхняя граница уверенности.
    pub hi: f64,
    /// Примеров в бине.
    pub n: usize,
    /// Средняя уверенность.
    pub mean_confidence: f64,
    /// Фактическая точность.
    pub accuracy: f64,
}

/// Результат оценки калибровки.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EceReport {
    /// Expected Calibration Error (взвешенно по числу примеров).
    pub ece: f64,
    /// Maximum Calibration Error (максимум по бинам).
    pub mce: f64,
    /// Число бинов.
    pub n_bins: usize,
    /// Заполненные бины.
    pub bins: Vec<EceBin>,
}

/// Expected Calibration Error.
///
/// `confidences[i]` — уверенность модели в выбранном ответе (`0..=1`),
/// `correct[i]` — верен ли он. ECE = `Σ_b (n_b/N) · |acc_b − conf_b|`.
///
/// Требование SPEC §12 («надёжность: калибровка») выполняется именно здесь:
/// без ECE сравнение механизмов смещено в пользу переуверенных моделей.
pub fn expected_calibration_error(
    confidences: &[f64],
    correct: &[bool],
    n_bins: usize,
) -> Result<EceReport> {
    if confidences.len() != correct.len() {
        return Err(EvalError::Contract(format!(
            "ECE: {} уверенностей против {} исходов",
            confidences.len(),
            correct.len()
        )));
    }
    if n_bins == 0 {
        return Err(EvalError::Contract("ECE: n_bins = 0".into()));
    }
    if confidences.is_empty() {
        return Ok(EceReport {
            ece: 0.0,
            mce: 0.0,
            n_bins,
            bins: Vec::new(),
        });
    }

    let mut counts = vec![0usize; n_bins];
    let mut conf_sum = vec![0.0f64; n_bins];
    let mut correct_sum = vec![0usize; n_bins];

    for (conf, ok) in confidences.iter().zip(correct.iter()) {
        if !conf.is_finite() {
            return Err(EvalError::Contract(format!(
                "ECE: нефинитная уверенность {conf}"
            )));
        }
        let clamped = conf.clamp(0.0, 1.0);
        // Верхняя граница 1.0 должна попасть в последний бин.
        let mut idx = (clamped * n_bins as f64).floor() as usize;
        if idx >= n_bins {
            idx = n_bins - 1;
        }
        counts[idx] += 1;
        conf_sum[idx] += clamped;
        if *ok {
            correct_sum[idx] += 1;
        }
    }

    let total = confidences.len() as f64;
    let width = 1.0 / n_bins as f64;
    let mut bins = Vec::new();
    let mut ece = 0.0f64;
    let mut mce = 0.0f64;
    for i in 0..n_bins {
        if counts[i] == 0 {
            continue;
        }
        let n = counts[i] as f64;
        let mean_confidence = conf_sum[i] / n;
        let acc = correct_sum[i] as f64 / n;
        let gap = (acc - mean_confidence).abs();
        ece += (n / total) * gap;
        mce = mce.max(gap);
        bins.push(EceBin {
            lo: i as f64 * width,
            hi: (i + 1) as f64 * width,
            n: counts[i],
            mean_confidence,
            accuracy: acc,
        });
    }

    Ok(EceReport {
        ece,
        mce,
        n_bins,
        bins,
    })
}

// ---------------------------------------------------------------------------
// Эффективность
// ---------------------------------------------------------------------------

/// Источник измерения пиковой памяти (VRAM/RSS).
///
/// Трейт, а не конкретная функция, потому что измерять приходится по-разному:
/// `cudaMemGetInfo` (CubeCL/CUDA), `/proc/self/status` (CPU), счётчик
/// аллокатора. `None` означает «не измерено» — и это должно быть видно в
/// отчёте, а не превращаться в 0.
pub trait MemoryProbe {
    /// Пиковое потребление памяти в байтах, если измерение доступно.
    fn peak_bytes(&self) -> Option<u64>;

    /// Имя источника измерения (для отчёта).
    fn name(&self) -> &'static str;
}

/// Проба «измерение недоступно»: честный `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoMemoryProbe;

impl MemoryProbe for NoMemoryProbe {
    fn peak_bytes(&self) -> Option<u64> {
        None
    }

    fn name(&self) -> &'static str {
        "unavailable"
    }
}

/// Разложение оценки FLOPs по источникам (forward-проход).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct FlopsBreakdown {
    /// Embedding + выходная голова.
    pub embedding: f64,
    /// GDN-2: проекции + рекуррентная математика state.
    pub gdn2: f64,
    /// Full attention: проекции + квадратичный член.
    pub attention: f64,
    /// MLP (SwiGLU/GELU).
    pub mlp: f64,
    /// DCA-надбавка.
    pub dca: f64,
    /// Визуальный энкодер + проектор (на изображение).
    pub vision: f64,
    /// Сумма.
    pub total: f64,
}

/// Доля FLOPs/параметров, которую добавляет DCA.
///
/// **[ГИПОТЕЗА]** THEORY §2: «overhead ~0.5% FLOPs, ~0.3–0.6% параметров» при
/// d = 512, L = 24, T = 2K, k = 2. Значение берётся как константа, потому что
/// вывести его из `DcaConfig` без реализации GRN-v3 дало бы ложную точность.
pub const DCA_OVERHEAD_SHARE: f64 = 0.005;

/// FLOPs на токен для одного блока указанного типа.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct BlockFlops {
    gdn2: f64,
    attention: f64,
    mlp: f64,
}

/// Число MAC-ов, умноженное на 2 (одна операция = 1 multiply + 1 add).
fn linear_flops(in_dim: usize, out_dim: usize) -> f64 {
    2.0 * in_dim as f64 * out_dim as f64
}

/// FLOPs MLP на токен.
fn mlp_flops(cfg: &ModelConfig) -> f64 {
    let d = cfg.d_model as f64;
    let hidden = cfg.mlp.hidden as f64;
    match cfg.mlp.kind {
        // gate + up + down
        MlpKind::SwiGlu => 6.0 * d * hidden,
        // up + down
        MlpKind::Gelu => 4.0 * d * hidden,
    }
}

/// FLOPs GDN-2-микшера на токен (без loop-множителя).
fn gdn2_flops_per_token(cfg: &ModelConfig) -> f64 {
    let d = cfg.d_model as usize;
    let g = &cfg.gdn;
    let mut flops = 4.0 * linear_flops(d, d); // q, k, v, o
    if g.output_gate {
        flops += linear_flops(d, d); // выходной гейт
    }
    // a/dt-проекции: d → n_heads (мало, но пусть будет честно)
    flops += 2.0 * linear_flops(d, g.n_heads);
    // короткая свёртка (SiLU) на q, k, v: 3 × conv_kernel × d MAC
    flops += 2.0 * 3.0 * g.conv_kernel as f64 * d as f64;
    // рекуррентная математика: на токен — чтение state (dK·dV) и запись (dK·dV),
    // ~4 MAC на элемент state на голову.
    flops += 4.0 * (g.head_k_dim * g.head_v_dim * g.n_heads) as f64;
    flops
}

/// FLOPs full attention на токен при длине `seq_len`.
fn attention_flops_per_token(cfg: &ModelConfig, seq_len: usize) -> f64 {
    let d = cfg.d_model;
    let q = linear_flops(d, d); // Q
    let kv = linear_flops(d, cfg.n_kv_heads * cfg.head_dim); // K, V
    let o = linear_flops(d, d); // O
    // QK^T и AV: по 2·T·d на токен (все головы вместе дают d).
    let quadratic = 4.0 * seq_len as f64 * d as f64;
    q + 2.0 * kv + o + quadratic
}

/// FLOPs визуального пути на одно изображение.
fn vision_flops_per_image(cfg: &ModelConfig) -> f64 {
    let Some(v) = &cfg.vision else {
        return 0.0;
    };
    let hidden = v.enc_hidden as f64;
    let layers = v.enc_layers as f64;
    let patches = (v.grid() * v.grid()) as f64;
    // ViT-блок: 4 проекции d² + MLP 8d² ≈ 12d² параметров → 24d² FLOPs на токен,
    // плюс квадратичное внимание 4·N·d на токен.
    let per_layer_per_token = 24.0 * hidden * hidden + 4.0 * patches * hidden;
    let encoder = layers * per_layer_per_token * patches;
    let projector = 2.0
        * (linear_flops(v.shuffled_dim(), v.projector_hidden)
            + linear_flops(v.projector_hidden, cfg.d_model))
        * v.n_visual_tokens() as f64;
    encoder + projector
}

/// Оценка forward-FLOPs прогона.
///
/// * `tokens` — сколько токенов прогоняется;
/// * `seq_len` — длина контекста (влияет на квадратичный член attention);
/// * `n_iter` — число итераций recurrent core (loop умножает вклад core-слоёв);
/// * `images` — сколько изображений в прогоне.
///
/// Возвращается **forward**-оценка. Для шага обучения умножайте на ~3
/// (forward + backward-по-активациям + backward-по-весам) — **[ГИПОТЕЗА]**,
/// стандартное приближение; в отчётах это надо указывать.
pub fn estimate_flops(
    cfg: &ModelConfig,
    tokens: u64,
    seq_len: usize,
    n_iter: usize,
    images: u64,
) -> FlopsBreakdown {
    let tokens_f = tokens as f64;
    let seq_len = seq_len.max(1);
    let n_iter = n_iter.max(1);

    let mut gdn2_per_token = 0.0f64;
    let mut attention_per_token = 0.0f64;
    let mut mlp_per_token = 0.0f64;

    for layer in 0..cfg.n_layers {
        let (g, a) = if cfg.is_full_attention(layer) {
            (0.0, attention_flops_per_token(cfg, seq_len))
        } else {
            (gdn2_flops_per_token(cfg), 0.0)
        };
        let m = mlp_flops(cfg);
        // Loop: core-слои прогоняются `n_iter` раз.
        let multiplier = if cfg.is_core_layer(layer) {
            n_iter as f64
        } else {
            1.0
        };
        gdn2_per_token += g * multiplier;
        attention_per_token += a * multiplier;
        mlp_per_token += m * multiplier;
    }

    let embedding = linear_flops(cfg.vocab_size, cfg.d_model)
        + linear_flops(cfg.d_model, cfg.vocab_size);
    let dca_share = if cfg.dca.enabled {
        DCA_OVERHEAD_SHARE
    } else {
        0.0
    };

    let gdn2 = gdn2_per_token * tokens_f;
    let attention = attention_per_token * tokens_f;
    let mlp = mlp_per_token * tokens_f;
    let dca = (gdn2 + attention + mlp) * dca_share;
    let vision = vision_flops_per_image(cfg) * images as f64;
    let embedding_total = embedding * tokens_f;

    FlopsBreakdown {
        embedding: embedding_total,
        gdn2,
        attention,
        mlp,
        dca,
        vision,
        total: embedding_total + gdn2 + attention + mlp + dca + vision,
    }
}

/// Оценка числа параметров (только текстовая часть + визуальный путь отдельно).
///
/// Считается по конфигурации формулами (не интроспекцией модели), чтобы
/// отчёт об абляции содержал числа до запуска. Авторитетный подсчёт по
/// фактическим тензорам даёт `si_model::model::estimate_params`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamBreakdown {
    /// Embedding-таблица.
    pub embedding: u64,
    /// Блоки (миксеры + MLP + нормировки).
    pub blocks: u64,
    /// Выходная голова (если не связана с embedding).
    pub head: u64,
    /// Визуальный энкодер (заморожен, но в отчёте нужен его размер).
    pub vision: u64,
    /// Сумма текстовых параметров (обучаемых).
    pub text_total: u64,
}

/// Оценка параметров по конфигурации.
pub fn param_count(cfg: &ModelConfig) -> ParamBreakdown {
    let d = cfg.d_model;
    let embedding = (cfg.vocab_size * d) as u64;
    let head = (d * cfg.vocab_size) as u64;

    let mut blocks = 0u64;
    for layer in 0..cfg.n_layers {
        let mixer = if cfg.is_full_attention(layer) {
            // Q + K + V + O + 2 нормировки
            d * d + 2 * d * cfg.n_kv_heads * cfg.head_dim + d * d
        } else {
            let mut p = 4 * d * d;
            if cfg.gdn.output_gate {
                p += d * d;
            }
            p + 3 * cfg.gdn.conv_kernel * d
        };
        let mlp = match cfg.mlp.kind {
            MlpKind::SwiGlu => 3 * d * cfg.mlp.hidden,
            MlpKind::Gelu => 2 * d * cfg.mlp.hidden,
        };
        let norms = 2 * d;
        blocks += (mixer + mlp + norms) as u64;
    }
    if cfg.dca.enabled {
        blocks += (blocks as f64 * DCA_OVERHEAD_SHARE) as u64;
    }

    let vision = match &cfg.vision {
        None => 0,
        Some(v) => {
            let h = v.enc_hidden;
            // ViT-блок ≈ 12h² (4 проекции + MLP 8h²), на слой; + патч-эмбеддинг.
            let per_layer = (12 * h * h + 4 * h) as u64;
            let enc = per_layer * v.enc_layers as u64;
            let patch_embed = (v.patch_size * v.patch_size * 3) as u64 * h as u64;
            let projector = (v.shuffled_dim() * v.projector_hidden
                + v.projector_hidden * d) as u64;
            enc + patch_embed + projector
        }
    };

    ParamBreakdown {
        embedding,
        blocks,
        head,
        vision,
        text_total: embedding + blocks + head,
    }
}

/// Пропускная способность и MFU.
///
/// `Deserialize` не выводится: `memory_probe` — `&'static str` (имя источника
/// измерения), такую ссылку нельзя десериализовать; отчёт читается как JSON
/// без обратной загрузки в структуру.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Efficiency {
    /// Обработано токенов.
    pub tokens: u64,
    /// Затрачено секунд.
    pub seconds: f64,
    /// Токенов в секунду.
    pub tokens_per_sec: f64,
    /// Пиковая память в байтах (`None` — не измерялась).
    pub peak_bytes: Option<u64>,
    /// Источник измерения памяти.
    pub memory_probe: &'static str,
    /// Оценка forward-FLOPs прогона.
    pub flops: FlopsBreakdown,
    /// MFU относительно пика железа (`None` — пик не задан).
    pub mfu: Option<f64>,
    /// Пик железа в FLOPs/с (bf16), на который считался MFU.
    pub peak_flops: Option<f64>,
}

impl Efficiency {
    /// Собрать метрики прогона.
    ///
    /// MFU = `фактические FLOPs/с ÷ пик железа`. Если `peak_flops` не задан,
    /// MFU = `None` — «не измерено» вместо выдуманного числа.
    pub fn measure(
        tokens: u64,
        seconds: f64,
        probe: &dyn MemoryProbe,
        flops: FlopsBreakdown,
        peak_flops: Option<f64>,
    ) -> Self {
        let safe_seconds = if seconds.is_finite() && seconds > 0.0 {
            seconds
        } else {
            f64::MIN_POSITIVE
        };
        let tokens_per_sec = tokens as f64 / safe_seconds;
        let mfu = peak_flops
            .filter(|p| p.is_finite() && *p > 0.0)
            .map(|p| flops.total / safe_seconds / p);
        Self {
            tokens,
            seconds: safe_seconds,
            tokens_per_sec,
            peak_bytes: probe.peak_bytes(),
            memory_probe: probe.name(),
            flops,
            mfu,
            peak_flops,
        }
    }

    /// Пиковая память в гибибайтах (как её видит пользователь GPU).
    pub fn peak_gib(&self) -> Option<f64> {
        self.peak_bytes
            .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

/// Пик bf16 RTX 4060 Ti (SPEC §13.2: ~67 TFLOPS bf16).
///
/// Используется как значение по умолчанию для MFU локальных прогонов.
pub const RTX_4060TI_BF16_PEAK_FLOPS: f64 = 67e12;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accuracy_guards_zero_total() {
        assert_eq!(accuracy(0, 0), 0.0);
        assert!((accuracy(3, 4) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn category_stats_merge_is_micro_average() {
        let mut a = CategoryStats::default();
        a.push(true, None);
        a.push(false, None);
        let mut b = CategoryStats::default();
        b.push(true, None);
        a.merge(&b);
        assert_eq!(a.total, 3);
        assert_eq!(a.correct, 2);
        assert!((a.accuracy - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn categories_aggregate_and_overall() {
        let per = aggregate_categories(vec![
            (Category::Spatial, true, Some(0.9)),
            (Category::Spatial, false, Some(0.7)),
            (Category::Math, true, None),
        ]);
        assert_eq!(per.len(), 2);
        assert_eq!(per.get(&Category::Spatial).map(|s| s.correct), Some(1));
        let overall = overall_stats(&per);
        assert_eq!(overall.total, 3);
        assert_eq!(overall.correct, 2);
    }

    #[test]
    fn perplexity_is_exp_of_nll() {
        assert!((perplexity(0.0) - 1.0).abs() < 1e-12);
        assert!((perplexity_weighted(2.0 * 10.0, 10) - 2.0f64.exp()).abs() < 1e-9);
        assert_eq!(perplexity_weighted(1.0, 0), f64::INFINITY);
    }

    #[test]
    fn ece_perfect_calibration_is_zero() {
        // Уверенность 1.0 и всё верно → ECE = 0.
        let conf = vec![1.0, 1.0, 1.0];
        let correct = vec![true, true, true];
        let r = expected_calibration_error(&conf, &correct, 10).unwrap_or_else(|e| panic!("{e}"));
        assert!(r.ece < 1e-12);
        assert!(r.mce < 1e-12);
    }

    #[test]
    fn ece_detects_overconfidence() {
        // Все ответы неверны, уверенность 0.9 → |0 − 0.9| = 0.9.
        let conf = vec![0.9; 10];
        let correct = vec![false; 10];
        let r = expected_calibration_error(&conf, &correct, 10).unwrap_or_else(|e| panic!("{e}"));
        assert!((r.ece - 0.9).abs() < 1e-9);
        assert_eq!(r.bins.len(), 1);
    }

    #[test]
    fn ece_rejects_mismatched_lengths() {
        assert!(expected_calibration_error(&[0.5], &[true, false], 5).is_err());
        assert!(expected_calibration_error(&[0.5], &[true], 0).is_err());
    }

    #[test]
    fn confidence_one_lands_in_last_bin() {
        let r = expected_calibration_error(&[1.0], &[true], 4).unwrap_or_else(|e| panic!("{e}"));
        let bin = r.bins.first().unwrap_or_else(|| panic!("нет бинов"));
        assert!((bin.hi - 1.0).abs() < 1e-12);
    }

    #[test]
    fn flops_grow_with_context_and_loop() {
        let cfg = ModelConfig::research();
        let short = estimate_flops(&cfg, 1_000, 256, 1, 0);
        let long = estimate_flops(&cfg, 1_000, 2_048, 1, 0);
        assert!(long.attention > short.attention, "attention должна расти как T");
        let looped = estimate_flops(&cfg, 1_000, 256, 4, 0);
        let plain = estimate_flops(&cfg, 1_000, 256, 1, 0);
        assert!(looped.total > plain.total, "loop умножает вклад core-слоёв");
    }

    #[test]
    fn vision_adds_flops_only_with_images() {
        let cfg = ModelConfig::research();
        assert!(cfg.vision.is_some());
        let no_images = estimate_flops(&cfg, 100, 128, 1, 0);
        let with_images = estimate_flops(&cfg, 100, 128, 1, 4);
        assert_eq!(no_images.vision, 0.0);
        assert!(with_images.vision > 0.0);
        assert!(with_images.total > no_images.total);
    }

    #[test]
    fn params_are_in_the_expected_order_of_magnitude() {
        // SPEC §9 задаёт 10–20M (прототип) и 30–60M (research). Диапазон SPEC
        // относится к самой модели; несвязанные embedding+head при vocab 32K
        // добавляют к research ещё ~33M, поэтому проверяем блоки отдельно и
        // соотношение, а не «полное» число, зависящее от решения о tying.
        let p = param_count(&ModelConfig::prototype());
        assert!((8_000_000..=25_000_000).contains(&p.text_total), "прототип: {p:?}");
        let r = param_count(&ModelConfig::research());
        assert!(
            (30_000_000..=60_000_000).contains(&r.blocks),
            "research blocks: {}",
            r.blocks
        );
        assert!(r.text_total >= r.blocks);
    }

    #[test]
    fn mfu_is_none_without_peak() {
        let flops = estimate_flops(&ModelConfig::prototype(), 1_000, 128, 1, 0);
        let e = Efficiency::measure(1_000, 2.0, &NoMemoryProbe, flops, None);
        assert!(e.mfu.is_none());
        assert!(e.peak_bytes.is_none());
        assert!((e.tokens_per_sec - 500.0).abs() < 1e-6);
        let with_peak = Efficiency::measure(
            1_000,
            2.0,
            &NoMemoryProbe,
            flops,
            Some(RTX_4060TI_BF16_PEAK_FLOPS),
        );
        assert!(with_peak.mfu.is_some_and(|m| m > 0.0 && m < 1.0));
    }
}
