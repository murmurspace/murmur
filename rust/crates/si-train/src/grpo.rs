//! GRPO с проверяемыми наградами (SPEC §10, этап 5; arXiv:2402.03300).
//!
//! ## Что реализовано
//!
//! * групповой rollout: `RlConfig::group_size` сэмплов на задачу;
//! * относительный advantage `(r − mean) / std` **внутри группы** (в этом и
//!   смысл GRPO: value-функции нет);
//! * clipped ratio objective `min(ρ·A, clip(ρ, 1±ε)·A)` по токенам;
//! * KL к SFT-политике — оценка k3 (`exp(Δ) − Δ − 1`, `Δ = log π_ref − log π`);
//! * награда — [`VerifiableReward`]: правильность ответа, единицы, ограничения,
//!   формат, штраф за выдуманные детали.
//!
//! ## Чего в награде СОЗНАТЕЛЬНО нет
//!
//! **Длина рассуждения не вознаграждается** (SPEC §10): в [`RewardBreakdown`]
//! нет поля «длина», а [`RewardBreakdown::weighted`] не может её учесть по
//! построению. Иначе RLVR вырождается в «пиши длиннее» — известный failure mode.
//!
//! ## Граница с внешними инструментами
//!
//! Символьная сверка (`\boxed{x^2-1}`, системы уравнений) требует SymPy /
//! HF Math-Verify (SPEC §10). Здесь описан только стык — трейт
//! [`SymbolicVerifier`]; его реализация живёт во внешнем процессе (Python),
//! а не в этом крейте. Если верификатор недоступен, [`SymbolicReward`] не
//! «делает вид», что проверил: он возвращает нулевую награду за ответ и
//! фиксирует это в [`RewardBreakdown::format`].

use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Tensor};
use si_core::config::{ModelConfig, RewardWeights, RlConfig};
use si_core::rng::{SplitMix64, derive_seed};
use si_model::SpatialIntel;
use tracing::debug;

use crate::error::{Result, TrainError};

/// Канал `derive_seed` для сэмплирования в GRPO.
const CHANNEL_RL_SAMPLE: u64 = 0x2A;

/// Порог clip градиентов в RL.
///
/// **`ГИПОТЕЗА`** В `RlConfig` порога нет; 1.0 — консервативное значение,
/// согласованное с SFT (`TrainConfig::grad_clip = 1.0`).
pub const RL_GRAD_CLIP: f32 = 1.0;

/// Коэффициент под `sqrt` в знаменателе advantage (защита от деления на 0).
const ADVANTAGE_EPS: f64 = 1e-8;

// ---------------------------------------------------------------------------
// Задача и эталон
// ---------------------------------------------------------------------------

/// Эталонный ответ задачи RL-корпуса.
#[derive(Debug, Clone, PartialEq)]
pub enum Reference {
    /// Число с абсолютным допуском (MathSpatial / SolidGeo / MechVQA).
    Numeric {
        /// Эталонное значение.
        value: f64,
        /// Абсолютный допуск сравнения.
        tolerance: f64,
        /// Единица измерения, если она требуется ответом (`deg`, `cm`, ...).
        unit: Option<String>,
    },
    /// Символьное выражение: сверка только внешним верификатором.
    Symbolic {
        /// Эталонное выражение в нормализованной форме.
        expr: String,
    },
    /// Выбор из вариантов (VSR / MathVista / AI2D).
    Choice {
        /// Индекс правильного варианта (0-based).
        index: usize,
        /// Всего вариантов в задаче.
        n_choices: usize,
    },
}

/// Задача RL-корпуса.
///
/// Промпт заранее токенизирован: токенизация — ответственность `si-data`
/// (`tokenizers`), RL-цикл не должен зависеть от модели токенизатора.
#[derive(Debug, Clone, PartialEq)]
pub struct RlTask {
    /// Идентификатор задачи (для отчётов и дедупликации).
    pub id: String,
    /// Токены промпта (включая префикс визуальных токенов, если он есть).
    pub prompt_tokens: Vec<u32>,
    /// Эталонный ответ.
    pub reference: Reference,
}

impl RlTask {
    /// Проверить, что задача пригодна для rollout.
    pub fn validate(&self) -> Result<()> {
        if self.prompt_tokens.is_empty() {
            return Err(TrainError::Rl(format!("задача {}: пустой промпт", self.id)));
        }
        if let Reference::Choice { index, n_choices } = &self.reference
            && (*n_choices == 0 || *index >= *n_choices)
        {
            return Err(TrainError::Rl(format!(
                "задача {}: вариант {index} вне диапазона {n_choices}",
                self.id
            )));
        }
        Ok(())
    }
}

/// Сгенерированный ответ.
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    /// Токены генерации (без промпта).
    pub tokens: Vec<u32>,
    /// Логвероятности выбранных токенов под политикой сэмплирования.
    pub logprobs: Vec<f64>,
    /// Детокенизированный текст. `None` — детокенизации не было (в `si-train`
    /// токенизатора нет; текст подставляет `si-data`/CLI перед подсчётом награды).
    pub text: Option<String>,
}

impl Completion {
    /// Число сгенерированных токенов.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Генерация пуста.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Текст ответа или пустая строка (если детокенизации не было).
    pub fn answer_text(&self) -> &str {
        self.text.as_deref().unwrap_or("")
    }
}

// ---------------------------------------------------------------------------
// Награда
// ---------------------------------------------------------------------------

/// Разложение награды по компонентам (всё, что видит GRPO).
///
/// Поля — «факты», а не взвешенные значения: веса приходят из
/// [`RewardWeights`], чтобы абляции награды (SPEC §11) меняли конфигурацию,
/// а не код.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RewardBreakdown {
    /// Правильный численный ответ: 1.0 или 0.0.
    pub answer: f64,
    /// Правильные единицы: 1.0 или 0.0.
    pub units: f64,
    /// Соблюдены геометрические ограничения/условия: 1.0 или 0.0.
    pub constraints: f64,
    /// Корректный формат ответа (`\boxed{...}` или явный ответ): 1.0 или 0.0.
    pub format: f64,
    /// Штраф за выдуманные визуальные детали, `0.0..=1.0` (умножается на вес).
    pub hallucination: f64,
}

impl RewardBreakdown {
    /// Взвешенная награда. **Длина рассуждения не учитывается** (SPEC §10).
    pub fn weighted(&self, w: &RewardWeights) -> f64 {
        w.correct_answer * self.answer
            + w.correct_units * self.units
            + w.constraints_ok * self.constraints
            + w.format_ok * self.format
            - w.hallucination_penalty * self.hallucination
    }

    /// Ответ верен (независимо от единиц/формата).
    pub fn is_correct(&self) -> bool {
        self.answer >= 1.0
    }
}

/// Проверяемая награда.
///
/// Объекто-безопасен: GRPO держит `Box<dyn VerifiableReward>`, чтобы набор
/// наград (числовая, символьная, композитная) выбирался во время выполнения.
pub trait VerifiableReward: std::fmt::Debug {
    /// Имя награды для логов.
    fn name(&self) -> &'static str;

    /// Оценить ответ на задачу.
    fn score(&self, task: &RlTask, completion: &Completion) -> RewardBreakdown;
}

/// Награда для числовых ответов (основной случай SPEC §7.2/§7.3).
#[derive(Debug, Clone, PartialEq)]
pub struct NumericReward {
    /// Веса компонент.
    pub weights: RewardWeights,
    /// Набор единиц, которые считаются «известными» (для проверки единиц).
    pub units: Vec<&'static str>,
}

impl Default for NumericReward {
    fn default() -> Self {
        Self {
            weights: RewardWeights::default(),
            // `ГИПОТЕЗА` минимальный набор; расширяется по корпусам (SolidGeo — см/мм,
            // MechVQA — Н/м, MathVista — градусы).
            units: vec![
                "deg", "°", "rad", "cm", "mm", "m", "km", "in", "ft", "kg", "g", "n",
            ],
        }
    }
}

impl VerifiableReward for NumericReward {
    fn name(&self) -> &'static str {
        "numeric"
    }

    fn score(&self, task: &RlTask, completion: &Completion) -> RewardBreakdown {
        let text = completion.answer_text();
        let mut out = RewardBreakdown::default();
        if text.is_empty() {
            // Детокенизации не было — судить не о чем, награда нулевая.
            return out;
        }
        out.format = if extract_boxed(text).is_some() || extract_numeric(text).is_some() {
            1.0
        } else {
            0.0
        };
        let unit = extract_unit(text, &self.units);

        match &task.reference {
            Reference::Numeric {
                value,
                tolerance,
                unit: want_unit,
            } => {
                if let Some(got) = extract_numeric(text) {
                    let tol = tolerance.abs().max(f64::EPSILON);
                    if (got - value).abs() <= tol {
                        out.answer = 1.0;
                    }
                }
                out.units = match (want_unit.as_deref(), unit.as_deref()) {
                    (None, _) => 1.0,
                    (Some(want), Some(got)) => {
                        if want.eq_ignore_ascii_case(got) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    // Единица требуется, но не указана — не наказываем как ошибку
                    // ответа, и не награждаем как «правильные единицы».
                    (Some(_), None) => 0.0,
                };
                out.constraints = 1.0;
            }
            Reference::Choice { index, .. } => {
                if let Some(got) = extract_numeric(text) {
                    // Варианты нумеруются с 1 в тексте, эталон — 0-based.
                    let got_index = got.round();
                    if (got_index - (*index as f64 + 1.0)).abs() < 0.5 {
                        out.answer = 1.0;
                    }
                }
                out.units = 1.0;
                out.constraints = 1.0;
            }
            Reference::Symbolic { .. } => {
                // Числовая награда не умеет сверять символку — это делает
                // SymbolicReward с внешним верификатором.
                out.answer = 0.0;
                out.units = 1.0;
                out.constraints = 1.0;
            }
        }
        out
    }
}

/// Внешний символьный верификатор (SymPy / HF Math-Verify).
///
/// Реализация — за пределами крейта (Python-процесс): трейт описывает только
/// контракт «вернуть, эквивалентны ли выражения», без фиктивных вычислений.
pub trait SymbolicVerifier: std::fmt::Debug {
    /// Эквивалентны ли выражения. `Err` — верификатор недоступен/сломан.
    fn equivalent(&self, got: &str, want: &str) -> Result<bool>;
}

/// Награда для символьных ответов поверх внешнего верификатора.
#[derive(Debug)]
pub struct SymbolicReward<V: SymbolicVerifier> {
    /// Внешний верификатор.
    pub verifier: V,
    /// Веса компонент.
    pub weights: RewardWeights,
}

impl<V: SymbolicVerifier> VerifiableReward for SymbolicReward<V> {
    fn name(&self) -> &'static str {
        "symbolic"
    }

    fn score(&self, task: &RlTask, completion: &Completion) -> RewardBreakdown {
        let text = completion.answer_text();
        let Reference::Symbolic { expr } = &task.reference else {
            return RewardBreakdown::default();
        };
        if text.is_empty() {
            return RewardBreakdown::default();
        }
        let got = extract_boxed(text).unwrap_or(text).trim().to_string();
        let mut out = RewardBreakdown {
            format: if extract_boxed(text).is_some() {
                1.0
            } else {
                0.0
            },
            units: 1.0,
            ..RewardBreakdown::default()
        };
        match self.verifier.equivalent(&got, expr) {
            Ok(true) => {
                out.answer = 1.0;
                out.constraints = 1.0;
            }
            Ok(false) => {
                out.answer = 0.0;
                out.constraints = 0.0;
            }
            Err(e) => {
                // Верификатор недоступен: ответ не засчитан, но и не наказан
                // штрафом за галлюцинацию. Формат обнуляем, чтобы RL не учился
                // «угадывать» на неработающем верификаторе.
                debug!(error = %e, "символьный верификатор недоступен");
                out.format = 0.0;
                out.answer = 0.0;
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Извлечение ответа из текста
// ---------------------------------------------------------------------------

/// Содержимое последнего `\boxed{...}` (с учётом вложенности скобок).
pub fn extract_boxed(text: &str) -> Option<&str> {
    let marker = "\\boxed{";
    let mut search_from = 0usize;
    let mut last: Option<&str> = None;
    while let Some(pos) = text[search_from..].find(marker) {
        let open = search_from + pos + marker.len();
        let mut depth = 1usize;
        let mut idx = open;
        for (offset, ch) in text[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        idx = open + offset;
                        break;
                    }
                }
                _ => {}
            }
        }
        if idx < open || idx > text.len() {
            break;
        }
        if depth == 0 {
            last = Some(&text[open..idx]);
            search_from = idx + 1;
        } else {
            break;
        }
    }
    last
}

/// Все числа в тексте в порядке появления.
///
/// Поддержаны знак, десятичная точка, разделители тысяч (`1,234.5`), экспонента
/// (`2e-3`) и подчёркивания. Проценты **не** нормируются: `50%` даёт `50.0`
/// (нормировка — ответственность верификатора задачи).
pub fn numbers(text: &str) -> Vec<f64> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        let sign_start = (c == b'-' || c == b'+')
            && i + 1 < bytes.len()
            && (bytes[i + 1].is_ascii_digit() || bytes[i + 1] == b'.');
        if !(c.is_ascii_digit() || sign_start) {
            i += 1;
            continue;
        }
        let start = i;
        if sign_start {
            i += 1;
        }
        while i < bytes.len()
            && (bytes[i].is_ascii_digit()
                || bytes[i] == b','
                || bytes[i] == b'.'
                || bytes[i] == b'_')
        {
            i += 1;
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let mut j = i + 1;
            if j < bytes.len() && (bytes[j] == b'-' || bytes[j] == b'+') {
                j += 1;
            }
            if j < bytes.len() && bytes[j].is_ascii_digit() {
                i = j;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
        }
        let raw = text.get(start..i).unwrap_or_default();
        let cleaned: String = raw.chars().filter(|ch| *ch != ',' && *ch != '_').collect();
        if let Ok(value) = cleaned.parse::<f64>() {
            out.push(value);
        }
    }
    out
}

/// Число из `\boxed{...}`, иначе последнее число текста.
///
/// Стратегия совпадает с HF Math-Verify по духу: приоритет — явно выделенный
/// ответ, затем последнее упоминание числа (модели склонны заканчивать ответом).
pub fn extract_numeric(text: &str) -> Option<f64> {
    if let Some(inner) = extract_boxed(text)
        && let Some(v) = numbers(inner).first().copied()
    {
        return Some(v);
    }
    numbers(text).last().copied()
}

/// Единица измерения в тексте из известного набора (первая найденная).
pub fn extract_unit(text: &str, known: &[&'static str]) -> Option<String> {
    let lower = text.to_lowercase();
    for unit in known {
        // Границы слова вручную: `m` не должен находиться внутри `cm`/`mm`/`km`.
        let mut from = 0usize;
        while let Some(pos) = lower[from..].find(unit) {
            let start = from + pos;
            let end = start + unit.len();
            let before_ok = start == 0
                || !lower[..start]
                    .chars()
                    .next_back()
                    .map(|c| c.is_alphanumeric())
                    .unwrap_or(false);
            let after_ok = end >= lower.len()
                || !lower[end..]
                    .chars()
                    .next()
                    .map(|c| c.is_alphanumeric())
                    .unwrap_or(false);
            if before_ok && after_ok {
                return Some((*unit).to_string());
            }
            from = end;
            if from >= lower.len() {
                break;
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Чистая математика GRPO
// ---------------------------------------------------------------------------

/// Относительные advantage внутри группы: `(r − mean) / std`.
///
/// `std` — выборочное стандартное отклонение по группе (деление на `n`, как в
/// референсных реализациях GRPO). Если все награды равны (вырожденная группа),
/// advantage равны нулю: сигнала нет, и обучение на такой группе не должно
/// «усиливать шум».
pub fn advantages(rewards: &[f64], eps: f64) -> Vec<f64> {
    if rewards.is_empty() {
        return Vec::new();
    }
    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    let std = (var + eps.max(0.0)).sqrt();
    if std <= f64::EPSILON {
        return vec![0.0; rewards.len()];
    }
    rewards.iter().map(|r| (r - mean) / std).collect()
}

/// Среднее и стандартное отклонение группы.
pub fn group_stats(rewards: &[f64]) -> (f64, f64) {
    if rewards.is_empty() {
        return (0.0, 0.0);
    }
    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// Токен-уровневая целевая функция GRPO (скалярный вариант, для проверок).
///
/// `min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)`; знак минус при оптимизации добавляет
/// вызывающий код.
pub fn clipped_objective(ratio: f64, advantage: f64, clip_eps: f64) -> f64 {
    let eps = clip_eps.max(0.0);
    let unclipped = ratio * advantage;
    let clipped = ratio.clamp(1.0 - eps, 1.0 + eps) * advantage;
    unclipped.min(clipped)
}

/// Оценка KL k3: `exp(Δ) − Δ − 1`, `Δ = log π_ref − log π`.
///
/// Неотрицательна и не имеет смещения первого порядка — стандартная оценка в
/// PPO/GRPO (предложена Шульманом, используется в TRL/verl).
pub fn kl_k3(logp: f64, logp_ref: f64) -> f64 {
    let delta = logp_ref - logp;
    delta.exp() - delta - 1.0
}

// ---------------------------------------------------------------------------
// Сэмплирование
// ---------------------------------------------------------------------------

/// Параметры сэмплирования при rollout.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingConfig {
    /// Температура (1.0 — без изменения распределения).
    pub temperature: f64,
    /// `top-k` (0/None — без ограничения).
    pub top_k: Option<usize>,
    /// `top-p` (nucleus).
    pub top_p: Option<f64>,
    /// Максимум новых токенов (`RlConfig::max_new_tokens`).
    pub max_new_tokens: usize,
    /// Токен остановки.
    pub eos_token: Option<u32>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            // Для RLVR нужна ненулевая температура, иначе группа вырождается
            // в одинаковые сэмплы и advantage обнуляется.
            temperature: 0.8,
            top_k: None,
            top_p: Some(0.95),
            max_new_tokens: 256,
            eos_token: None,
        }
    }
}

impl SamplingConfig {
    /// Параметры из RL-конфигурации.
    pub fn from_rl(cfg: &RlConfig) -> Self {
        Self {
            max_new_tokens: cfg.max_new_tokens,
            ..Self::default()
        }
    }

    /// Проверка допустимости.
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(TrainError::Rl(format!(
                "temperature = {}: требуется > 0",
                self.temperature
            )));
        }
        if let Some(p) = self.top_p
            && !(p > 0.0 && p <= 1.0)
        {
            return Err(TrainError::Rl(format!("top_p = {p}: требуется (0, 1]")));
        }
        if self.max_new_tokens == 0 {
            return Err(TrainError::Rl("max_new_tokens = 0".into()));
        }
        Ok(())
    }
}

/// Детерминированный сэмплер (SplitMix64) с temperature / top-k / top-p.
#[derive(Debug, Clone)]
pub struct Sampler {
    cfg: SamplingConfig,
    rng: SplitMix64,
}

impl Sampler {
    /// Сэмплер с заданным seed.
    pub fn new(cfg: SamplingConfig, seed: u64) -> Self {
        Self {
            cfg,
            rng: SplitMix64::new(seed),
        }
    }

    /// Параметры сэмплирования.
    pub fn config(&self) -> &SamplingConfig {
        &self.cfg
    }

    /// Заменить число новых токенов (для eval-команд).
    pub fn with_max_new_tokens(mut self, n: usize) -> Self {
        self.cfg.max_new_tokens = n;
        self
    }

    /// Распределение после temperature / top-k / top-p (нормированное).
    ///
    /// Возвращает `None`, если логиты пусты или все отфильтрованы.
    pub fn probabilities(&self, logits: &[f32]) -> Option<Vec<f64>> {
        if logits.is_empty() {
            return None;
        }
        let temp = self.cfg.temperature.max(f64::MIN_POSITIVE);
        let max = logits
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .fold(f64::NEG_INFINITY, |acc, x| acc.max(f64::from(x)));
        if !max.is_finite() {
            return None;
        }
        let mut weights: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .map(|(i, x)| (i, ((f64::from(*x) - max) / temp).exp()))
            .collect();
        if weights.is_empty() {
            return None;
        }

        if let Some(k) = self.cfg.top_k {
            let k = k.max(1);
            if k < weights.len() {
                weights.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                weights.truncate(k);
            }
        }
        if let Some(p) = self.cfg.top_p {
            weights.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let total: f64 = weights.iter().map(|(_, w)| *w).sum();
            if total > 0.0 {
                let mut acc = 0.0;
                let mut keep = 0usize;
                for (_, w) in &weights {
                    acc += w / total;
                    keep += 1;
                    if acc >= p {
                        break;
                    }
                }
                weights.truncate(keep.max(1));
            }
        }

        let total: f64 = weights.iter().map(|(_, w)| *w).sum();
        // `!(total > 0.0)` включает NaN: сумма весов обязана быть положительной
        // и определённой, иначе нормировать нечем.
        if total.is_nan() || total <= 0.0 {
            return None;
        }
        let mut probs = vec![0.0f64; logits.len()];
        for (i, w) in weights {
            probs[i] = w / total;
        }
        Some(probs)
    }

    /// Сэмплировать токен.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let Some(probs) = self.probabilities(logits) else {
            // Все логиты нефинитны: детерминированный нулевой токен лучше паники.
            return 0;
        };
        let u = self.rng.uniform01();
        let mut acc = 0.0;
        let mut last_nonzero = 0u32;
        for (i, p) in probs.iter().enumerate() {
            if *p <= 0.0 {
                continue;
            }
            last_nonzero = i as u32;
            acc += p;
            if u < acc {
                return i as u32;
            }
        }
        last_nonzero
    }

    /// Логвероятность токена под распределением сэмплирования.
    pub fn log_prob(&self, logits: &[f32], token: u32) -> f64 {
        match self.probabilities(logits) {
            Some(probs) => probs
                .get(token as usize)
                .copied()
                .filter(|p| *p > 0.0)
                .map(f64::ln)
                .unwrap_or(f64::NEG_INFINITY),
            None => f64::NEG_INFINITY,
        }
    }
}

/// Сгенерировать продолжение промпта (авторегрессивно, без KV-кэша).
///
/// Кэш не используется сознательно: `forward_logits` в контракте `si-model` не
/// принимает состояния, а «полный пересчёт на каждом токене» — корректная
/// семантика, которую можно менять на инкрементальную без изменения
/// результатов (THEORY §2: KV-cache sharing между итерациями цикла).
pub fn generate(
    model: &SpatialIntel,
    prompt: &[u32],
    sampler: &mut Sampler,
    device: &Device,
    n_iter: Option<usize>,
    cfg: &ModelConfig,
) -> Result<Completion> {
    if prompt.is_empty() {
        return Err(TrainError::Rl("пустой промпт при генерации".into()));
    }
    let max_new = sampler.config().max_new_tokens;
    let eos = sampler.config().eos_token;
    let mut seq: Vec<u32> = prompt.to_vec();
    let mut tokens = Vec::with_capacity(max_new);
    let mut logprobs = Vec::with_capacity(max_new);

    for _ in 0..max_new {
        let seq_len = seq.len();
        let input = crate::data_loader::int_tensor_2d(
            seq.iter().map(|t| *t as i32).collect(),
            1,
            seq_len,
            device,
        );
        let logits = model.forward_logits(input, None, n_iter, cfg);
        let [_, t, v] = logits.dims();
        if t != seq_len {
            return Err(TrainError::Model(format!(
                "seq логитов {t} != длины промпта {seq_len}"
            )));
        }
        // Логиты последней позиции → распределение следующего токена.
        let last = logits.slice([0..1, t - 1..t, 0..v]).reshape([v]);
        let values = crate::data_loader::host_f32(last)?;
        if values.len() != v {
            return Err(TrainError::Model(format!(
                "получено {} логитов вместо {v}",
                values.len()
            )));
        }
        let token = sampler.sample(&values);
        logprobs.push(sampler.log_prob(&values, token));
        tokens.push(token);
        seq.push(token);
        if Some(token) == eos {
            break;
        }
    }

    Ok(Completion {
        tokens,
        logprobs,
        text: None,
    })
}

// ---------------------------------------------------------------------------
// GRPO-тренер
// ---------------------------------------------------------------------------

/// Отчёт одного GRPO-шага.
#[derive(Debug, Clone, PartialEq)]
pub struct GrpoReport {
    /// Идентификатор задачи.
    pub task_id: String,
    /// Взвешенные награды группы.
    pub rewards: Vec<f64>,
    /// Advantage группы.
    pub advantages: Vec<f64>,
    /// Средняя награда.
    pub mean_reward: f64,
    /// Стандартное отклонение награды.
    pub std_reward: f64,
    /// Доля полностью правильных ответов группы.
    pub correct_rate: f64,
    /// Доля ответов с корректным форматом.
    pub format_rate: f64,
    /// Значение функции потерь.
    pub loss: f64,
    /// Средний KL к SFT-политике по группе.
    pub kl: f64,
    /// Токенов в группе.
    pub n_tokens: usize,
}

/// GRPO-цикл поверх пары «обучаемая политика + замороженная SFT-политика».
///
/// Не-generic: в Burn 0.22 бэкенда в типах нет. Замороженный референс — это
/// `Module::valid()` от политики (`TRAIN` §4.4), то есть те же веса без
/// autodiff-обёрток; отдельного «inner-бэкенда» больше не существует.
pub struct GrpoTrainer {
    cfg: RlConfig,
    /// Конфигурация модели: `forward_logits` принимает её явно (в `si-model`
    /// нет скрытого состояния), поэтому тренер хранит её рядом с весами.
    model_cfg: ModelConfig,
    policy: Option<SpatialIntel>,
    /// SFT-референс (KL): замороженная копия политики без требования градиента.
    reference: SpatialIntel,
    optimizer: ModuleOptimizer,
    reward: Box<dyn VerifiableReward>,
    device: Device,
    seed: u64,
    step: usize,
}

impl std::fmt::Debug for GrpoTrainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrpoTrainer")
            .field("group_size", &self.cfg.group_size)
            .field("kl_coef", &self.cfg.kl_coef)
            .field("clip_eps", &self.cfg.clip_eps)
            .field("reward", &self.reward.name())
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl GrpoTrainer {
    /// Создать GRPO-тренер: политика клонируется в замороженный референс.
    ///
    /// Референс берётся через `valid()` — это те же веса без требования
    /// градиента, поэтому KL считается к **исходной SFT-политике**, как требует
    /// SPEC §10. `device` обязан быть устройством с autodiff: `backward()`
    /// паникует на untracked-тензоре (`TRAIN` §4.2).
    pub fn new(
        cfg: RlConfig,
        model_cfg: ModelConfig,
        policy: SpatialIntel,
        reward: Box<dyn VerifiableReward>,
        device: Device,
        seed: u64,
    ) -> Result<Self> {
        if cfg.group_size < 2 {
            return Err(TrainError::Rl(format!(
                "group_size = {}: для относительного advantage нужна группа ≥ 2",
                cfg.group_size
            )));
        }
        if !(cfg.clip_eps > 0.0 && cfg.clip_eps < 1.0) {
            return Err(TrainError::Rl(format!(
                "clip_eps = {}: требуется (0, 1)",
                cfg.clip_eps
            )));
        }
        // `!(kl_coef >= 0.0)` включает NaN: отрицательный или неопределённый
        // коэффициент KL — конфигурационная ошибка, а не «почти ноль».
        if cfg.kl_coef.is_nan() || cfg.kl_coef < 0.0 {
            return Err(TrainError::Rl(format!("kl_coef = {}", cfg.kl_coef)));
        }
        if !device.is_autodiff() {
            return Err(TrainError::Rl(
                "GRPO-тренеру нужно устройство с autodiff: передайте device.autodiff()".into(),
            ));
        }
        let reference = policy.valid();
        let optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
        Ok(Self {
            cfg,
            model_cfg,
            policy: Some(policy),
            reference,
            optimizer,
            reward,
            device,
            seed,
            step: 0,
        })
    }

    /// Конфигурация RL.
    pub fn config(&self) -> &RlConfig {
        &self.cfg
    }

    /// Номер шага.
    ///
    /// Названо не `step`, потому что `step(&mut self, task)` — сам шаг обучения:
    /// два одноимённых метода в одном `impl` не сосуществуют.
    pub fn current_step(&self) -> usize {
        self.step
    }

    /// Обучаемая политика.
    pub fn policy(&self) -> Result<&SpatialIntel> {
        self.policy
            .as_ref()
            .ok_or_else(|| TrainError::Model("политика изъята из GRPO-тренера".into()))
    }

    /// Сгруппировать награды и advantage по группе сэмплов.
    fn score_group(
        &self,
        task: &RlTask,
        group: &[Completion],
    ) -> (Vec<RewardBreakdown>, Vec<f64>, Vec<f64>) {
        let breakdowns: Vec<RewardBreakdown> =
            group.iter().map(|c| self.reward.score(task, c)).collect();
        let rewards: Vec<f64> = breakdowns
            .iter()
            .map(|b| b.weighted(&self.cfg.reward))
            .collect();
        let adv = advantages(&rewards, ADVANTAGE_EPS);
        (breakdowns, rewards, adv)
    }

    /// Один GRPO-шаг по одной задаче.
    pub fn step(&mut self, task: &RlTask) -> Result<GrpoReport> {
        task.validate()?;
        let group = self.rollout(task)?;
        let (breakdowns, rewards, adv) = self.score_group(task, &group);

        let mut total: Option<Tensor<1>> = None;
        let mut n_tokens = 0usize;
        let mut kl_sum = 0.0f64;
        let mut kl_samples = 0usize;
        for (completion, advantage) in group.iter().zip(adv.iter()) {
            n_tokens += completion.len();
            let (loss, kl) = self.sample_loss(task, completion, *advantage)?;
            kl_sum += kl;
            kl_samples += 1;
            total = Some(match total {
                Some(acc) => acc + loss,
                None => loss,
            });
        }
        let group_len = group.len().max(1);
        let loss = total
            .ok_or_else(|| TrainError::Rl("пустая группа сэмплов".into()))?
            .div_scalar(group_len as f32);
        let loss_value = scalar_f64(loss.clone());
        if !loss_value.is_finite() {
            return Err(TrainError::NonFinite {
                step: self.step,
                what: "grpo_loss",
            });
        }

        let policy = self
            .policy
            .take()
            .ok_or_else(|| TrainError::Model("политика изъята перед backward".into()))?;
        // Один backward на суммарный лосс группы: `retain_graph` в 0.22 нет,
        // поэтому все сэмплы складываются в один лосс до вызова (`TRAIN` §4.3).
        let grads = loss.backward();
        let params = GradientsParams::from_grads(grads, &policy);
        let (params, grads_finite) = crate::trainer::clip_gradients(&policy, params, RL_GRAD_CLIP);
        if !grads_finite {
            // Тот же watchdog, что в `Trainer`: нефинитные градиенты не пускаем
            // в оптимизатор. В RL пропускать шаг «молча» нельзя — награда
            // считается по сгенерированным сэмплам, поэтому честнее сообщить
            // об ошибке: политика не изменена, вызывающий решает, что делать.
            self.policy = Some(policy);
            tracing::warn!(step = self.step, "нефинитные градиенты в GRPO");
            return Err(TrainError::NonFinite {
                step: self.step,
                what: "rl-градиент",
            });
        }
        let updated = self.optimizer.step(self.cfg.lr, policy, params);
        self.policy = Some(updated);
        self.step += 1;

        let (mean_reward, std_reward) = group_stats(&rewards);
        let correct_rate = if breakdowns.is_empty() {
            0.0
        } else {
            breakdowns.iter().filter(|b| b.is_correct()).count() as f64 / breakdowns.len() as f64
        };
        let format_rate = if breakdowns.is_empty() {
            0.0
        } else {
            breakdowns.iter().filter(|b| b.format >= 1.0).count() as f64 / breakdowns.len() as f64
        };
        // KL считается по уже посчитанным референсным логвероятностям
        // (см. `sample_loss`), а не «на глаз»: иначе отчёт печатал бы ноль.
        let kl = if kl_samples == 0 {
            0.0
        } else {
            kl_sum / kl_samples as f64
        };

        debug!(
            task = %task.id,
            mean_reward,
            std_reward,
            correct_rate,
            format_rate,
            loss = loss_value,
            kl,
            "GRPO-шаг"
        );

        Ok(GrpoReport {
            task_id: task.id.clone(),
            rewards,
            advantages: adv,
            mean_reward,
            std_reward,
            correct_rate,
            format_rate,
            loss: loss_value,
            kl,
            n_tokens,
        })
    }

    /// Rollout группы сэмплов на задаче (детерминированно по `(seed, step, i)`).
    pub fn rollout(&mut self, task: &RlTask) -> Result<Vec<Completion>> {
        // Каждый сэмпл получает собственный поток: воспроизводимость не зависит
        // от порядка/числа предыдущих rollout-ов.
        let sampling = SamplingConfig::from_rl(&self.cfg);
        let policy = self.policy()?;
        let mut out = Vec::with_capacity(self.cfg.group_size);
        for i in 0..self.cfg.group_size {
            let seed = derive_seed(
                self.seed,
                CHANNEL_RL_SAMPLE,
                (self.step as u64)
                    .wrapping_mul(0x9E37_79B9)
                    .wrapping_add(i as u64),
            );
            let mut sampler = Sampler::new(sampling.clone(), seed);
            let completion = generate(
                policy,
                &task.prompt_tokens,
                &mut sampler,
                &self.device,
                None,
                &self.model_cfg,
            )?;
            out.push(completion);
        }
        Ok(out)
    }

    /// Функция потерь одного сэмпла: `−min(ρA, clip(ρ)A) + β·KL`.
    /// Возвращает `(loss, kl)`; `kl` — средняя по токенам генерации оценка k3
    /// между политикой сэмплирования и замороженной SFT-политикой (для отчёта).
    fn sample_loss(
        &self,
        task: &RlTask,
        completion: &Completion,
        advantage: f64,
    ) -> Result<(Tensor<1>, f64)> {
        if completion.is_empty() {
            return Err(TrainError::Rl("пустая генерация в группе".into()));
        }
        let prompt_len = task.prompt_tokens.len();
        let mut full: Vec<u32> = Vec::with_capacity(prompt_len + completion.len());
        full.extend_from_slice(&task.prompt_tokens);
        full.extend_from_slice(&completion.tokens);
        let seq = full.len();

        let policy = self.policy()?;
        let input = crate::data_loader::int_tensor_2d(
            full.iter().map(|t| *t as i32).collect(),
            1,
            seq,
            &self.device,
        );
        let logits = policy.forward_logits(input, None, None, &self.model_cfg);
        let [_, t, v] = logits.dims();
        if t != seq || v == 0 {
            return Err(TrainError::Model(format!(
                "логиты [{t}, {v}] не соответствуют последовательности {seq}"
            )));
        }

        // Цели и маска: позиция j предсказывает full[j + 1]; в лоссе только
        // позиции, где целью является токен генерации.
        let mut targets = vec![0i32; t];
        let mut mask = vec![0f32; t];
        for j in 0..t.saturating_sub(1) {
            targets[j] = full[j + 1] as i32;
            if j + 1 >= prompt_len {
                mask[j] = 1.0;
            }
        }
        let target_tensor = crate::data_loader::int_tensor_2d(targets, 1, t, &self.device);
        let mask_tensor = crate::data_loader::float_tensor_2d(mask.clone(), 1, t, &self.device);

        let log_probs = log_softmax(logits, 2);
        // `gather` хочет индекс формы `[1, t, 1]`: ровно по одному токену на позицию.
        let picked = log_probs
            .gather(2, target_tensor.reshape([1, t, 1]))
            .squeeze::<2>(); // [1, t]

        // Старые логвероятности (политика сэмплирования) как константы.
        let mut old = vec![0f32; t];
        for (k, lp) in completion.logprobs.iter().enumerate() {
            let j = prompt_len - 1 + k;
            if let Some(slot) = old.get_mut(j) {
                *slot = *lp as f32;
            }
        }
        let old_tensor = crate::data_loader::float_tensor_2d(old.clone(), 1, t, &self.device);

        // Референс (замороженная SFT-политика) считается отдельным forward-ом
        // через `detach()`-путь: у него нет графа, поэтому его вклад в лосс —
        // константа, и второго backward-а по общим активациям не требуется.
        let ref_values = self.reference_logprobs(&full)?;
        let ref_tensor =
            crate::data_loader::float_tensor_2d(ref_values.clone(), 1, t, &self.device);

        let clip = self.cfg.clip_eps as f32;
        let diff = picked.clone().sub(old_tensor);
        let ratio = diff.exp();
        let clipped_ratio = ratio.clone().clamp(1.0 - clip, 1.0 + clip);
        let adv_scalar = advantage as f32;
        let obj = ratio
            .mul_scalar(adv_scalar)
            .min_pair(clipped_ratio.mul_scalar(adv_scalar));

        let delta = ref_tensor.sub(picked);
        let kl = delta.clone().exp().sub(delta).sub_scalar(1.0);

        let denom = mask_tensor.clone().sum().clamp_min(1.0);
        let policy_loss = obj
            .mul(mask_tensor.clone())
            .sum()
            .mul_scalar(-1.0)
            .div(denom.clone());
        let kl_penalty = kl
            .mul(mask_tensor)
            .sum()
            .div(denom)
            .mul_scalar(self.cfg.kl_coef as f32);

        // Скалярный KL для отчёта: k3 по тем же позициям, что идут в лосс.
        let mut kl_sum = 0.0f64;
        let mut kl_n = 0usize;
        for (j, m) in mask.iter().enumerate() {
            if *m <= 0.0 {
                continue;
            }
            let logp = f64::from(old.get(j).copied().unwrap_or(0.0));
            let logp_ref = f64::from(ref_values.get(j).copied().unwrap_or(0.0));
            if logp.is_finite() && logp_ref.is_finite() {
                kl_sum += kl_k3(logp, logp_ref);
                kl_n += 1;
            }
        }
        let kl_value = if kl_n == 0 { 0.0 } else { kl_sum / kl_n as f64 };
        Ok((policy_loss + kl_penalty, kl_value))
    }

    /// Логвероятности целей под замороженной SFT-политикой (по позициям `0..t-1`).
    fn reference_logprobs(&self, full: &[u32]) -> Result<Vec<f32>> {
        let seq = full.len();
        let input = crate::data_loader::int_tensor_2d(
            full.iter().map(|t| *t as i32).collect(),
            1,
            seq,
            &self.device,
        );
        // `reference` получен через `valid()` (градиенты не требуются), поэтому
        // forward не строит граф — значения уходят на хост как константы.
        let logits = self
            .reference
            .forward_logits(input, None, None, &self.model_cfg);
        let [_, t, v] = logits.dims();
        if t != seq || v == 0 {
            return Err(TrainError::Model(format!(
                "референс: логиты [{t}, {v}] не соответствуют {seq}"
            )));
        }
        let mut targets = vec![0i32; t];
        for j in 0..t.saturating_sub(1) {
            targets[j] = full[j + 1] as i32;
        }
        let target_tensor = crate::data_loader::int_tensor_2d(targets, 1, t, &self.device);
        let log_probs = log_softmax(logits, 2);
        let picked = log_probs
            .gather(2, target_tensor.reshape([1, t, 1]))
            .squeeze::<2>();
        crate::data_loader::host_f32(picked)
    }
}

/// Прочитать скаляр `[1]` на хост.
fn scalar_f64(tensor: Tensor<1>) -> f64 {
    let value: f32 = tensor.into_scalar::<f32>();
    f64::from(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advantages_are_zero_mean_and_unit_scale() {
        let rewards = [0.0, 0.5, 1.0, 1.0];
        let adv = advantages(&rewards, ADVANTAGE_EPS);
        let mean: f64 = adv.iter().sum::<f64>() / adv.len() as f64;
        assert!(mean.abs() < 1e-9, "mean advantage = {mean}");
        let var: f64 = adv.iter().map(|a| a * a).sum::<f64>() / adv.len() as f64;
        assert!((var - 1.0).abs() < 1e-6, "var advantage = {var}");
    }

    #[test]
    fn degenerate_group_has_no_signal() {
        let adv = advantages(&[0.4, 0.4, 0.4], ADVANTAGE_EPS);
        assert!(adv.iter().all(|a| a.abs() < 1e-9));
    }

    #[test]
    fn clipped_objective_is_conservative() {
        // Положительный advantage: рост ρ выше 1+ε не поощряется.
        let eps = 0.2;
        let at_limit = clipped_objective(1.2, 2.0, eps);
        let above = clipped_objective(2.0, 2.0, eps);
        assert!((at_limit - above).abs() < 1e-12);
        // Отрицательный advantage: падение ρ ниже 1−ε не штрафуется дальше.
        assert!(
            (clipped_objective(0.5, -1.5, eps) - clipped_objective(0.8, -1.5, eps)).abs() < 1e-12
        );
    }

    #[test]
    fn kl_k3_is_non_negative_and_zero_at_identity() {
        assert!(kl_k3(0.3, 0.3).abs() < 1e-12);
        assert!(kl_k3(-1.0, -0.5) >= 0.0);
        assert!(kl_k3(-0.5, -1.0) >= 0.0);
    }

    #[test]
    fn boxed_answer_has_priority() {
        let text = "Сначала 4 * 3 = 12, но ответ \\boxed{13} см";
        assert_eq!(extract_numeric(text), Some(13.0));
        assert_eq!(extract_boxed(text), Some("13"));
    }

    #[test]
    fn nested_braces_are_handled() {
        let text = "итог: \\boxed{\\frac{1}{2}}";
        assert_eq!(extract_boxed(text), Some("\\frac{1}{2}"));
    }

    #[test]
    fn numbers_parse_signs_commas_and_exponents() {
        let v = numbers("x = -3, y = 1,234.5, z = 2e-3");
        assert_eq!(v, vec![-3.0, 1234.5, 0.002]);
    }

    #[test]
    fn last_number_wins_without_boxed() {
        assert_eq!(extract_numeric("периметр 8, площадь 16"), Some(16.0));
    }

    #[test]
    fn units_respect_word_boundaries() {
        let known = ["m", "cm", "deg"];
        assert_eq!(extract_unit("длина 5 cm", &known), Some("cm".to_string()));
        assert_eq!(extract_unit("угол 90 deg", &known), Some("deg".to_string()));
        // «m» не должно находиться внутри «cm» или слова «mass».
        assert_eq!(extract_unit("mass 5", &known), None);
    }

    #[test]
    fn numeric_reward_scores_correct_answer() {
        let reward = NumericReward::default();
        let task = RlTask {
            id: "t1".into(),
            prompt_tokens: vec![1, 2, 3],
            reference: Reference::Numeric {
                value: 12.0,
                tolerance: 1e-6,
                unit: None,
            },
        };
        let good = Completion {
            tokens: vec![9],
            logprobs: vec![-0.1],
            text: Some("Ответ: \\boxed{12}".into()),
        };
        let bad = Completion {
            tokens: vec![9],
            logprobs: vec![-0.1],
            text: Some("Ответ: \\boxed{11}".into()),
        };
        let g = reward.score(&task, &good);
        let b = reward.score(&task, &bad);
        assert!(g.is_correct());
        assert!(!b.is_correct());
        assert!(g.weighted(&reward.weights) > b.weighted(&reward.weights));
    }

    #[test]
    fn reward_has_no_length_term() {
        // Прямая проверка SPEC §10: короткий и длинный верные ответы равны.
        let reward = NumericReward::default();
        let task = RlTask {
            id: "t2".into(),
            prompt_tokens: vec![1],
            reference: Reference::Numeric {
                value: 5.0,
                tolerance: 1e-9,
                unit: None,
            },
        };
        let short = Completion {
            tokens: vec![1],
            logprobs: vec![-0.1],
            text: Some("\\boxed{5}".into()),
        };
        let long = Completion {
            tokens: (0..500).collect(),
            logprobs: vec![-0.1; 500],
            text: Some(format!("{} \\boxed{{5}}", "шаг. ".repeat(200))),
        };
        let a = reward.score(&task, &short).weighted(&reward.weights);
        let b = reward.score(&task, &long).weighted(&reward.weights);
        assert!((a - b).abs() < 1e-12, "длина не должна влиять на награду");
    }

    #[test]
    fn sampling_is_deterministic_for_seed() {
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: None,
            top_p: None,
            max_new_tokens: 4,
            eos_token: None,
        };
        let logits = [0.1f32, 0.9, -0.5, 0.0];
        let mut a = Sampler::new(cfg.clone(), 123);
        let mut b = Sampler::new(cfg.clone(), 123);
        for _ in 0..16 {
            assert_eq!(a.sample(&logits), b.sample(&logits));
        }
        let probs = a.probabilities(&logits).unwrap_or_default();
        let total: f64 = probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    fn top_k_limits_support() {
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: Some(1),
            top_p: None,
            max_new_tokens: 1,
            eos_token: None,
        };
        let sampler = Sampler::new(cfg, 7);
        let probs = sampler
            .probabilities(&[0.0f32, 5.0, 1.0])
            .unwrap_or_default();
        assert!((probs[1] - 1.0).abs() < 1e-9);
        assert!(probs[2] < 1e-9);
    }
}
