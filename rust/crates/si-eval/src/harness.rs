//! Реестр бенчмарков, прогон и агрегация отчёта.
//!
//! ## Что здесь есть, а чего нет
//!
//! Метаданные семи пространственных бенчмарков SPEC §12 (CLEVR, VSR,
//! MathSpatial, SolidGeo, MathVista, MechVQA, AI2D) + типы для элементов,
//! предсказаний и отчёта + прогон по уже **загруженным** элементам.
//!
//! **Данные не скачиваются.** Скачивание, конвертация в единый JSONL-формат и
//! проверка лицензий — задача пайплайна данных; оценка не ходит в сеть
//! (иначе прогон становится невоспроизводимым). [`load_benchmark`] читает
//! локальный `*.jsonl` и возвращает [`EvalError::DatasetUnavailable`] с
//! ожидаемым путём, если файла нет — это явная ошибка, а не «0% accuracy».
//!
//! ## Объектобезопасность
//!
//! `trait Benchmark { evaluate(&self, model) }` из постановки не может быть
//! объектобезопасным: метод с generic-параметром модели нельзя положить в
//! `Box<dyn Benchmark>`. Поэтому модель приходит через [`Predictor`] — узкий
//! объектобезопасный интерфейс «элемент → ответ». Это же разделение позволяет
//! подменять модель заглушкой в тестах метрик и прогонять один и тот же harness
//! на любом устройстве: с Burn 0.22 бэкенд — runtime-свойство `Device`, а не
//! generic-параметр, поэтому трейт остаётся объектобезопасным без оговорок.
//!
//! ## Токенизация
//!
//! `si-eval` не зависит от `si-train` и не содержит модели токенизатора:
//! текст ↔ токены приходит через [`Tokenizer`]. Реализация — `si-data`
//! (`tokenizers`) или CLI. Greedy-декодирование живёт здесь, потому что оно не
//! требует сэмплера: argmax однозначен и воспроизводим.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use si_core::config::ModelConfig;
use si_model::SpatialIntel;
use tracing::{debug, info, warn};

use crate::error::{EvalError, Result};
use crate::metrics::{
    self, Category, CategoryStats, EceReport, Efficiency, expected_calibration_error,
};

// ---------------------------------------------------------------------------
// Описание бенчмарка
// ---------------------------------------------------------------------------

/// Модальность задачи.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    /// Только текст.
    Text,
    /// Изображение + текст.
    ImageText,
    /// Диаграмма/чертёж + текст (AI2D, MechVQA, SolidGeo).
    Diagram,
}

/// Ожидаемый формат ответа (влияет на нормализацию при сверке).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerFormat {
    /// Число (допускается допуск).
    Numeric,
    /// Выбор из вариантов (номером или текстом).
    MultipleChoice,
    /// Свободный текст (сравнение по нормализованной строке).
    FreeText,
}

/// Метаданные бенчмарка. Числа — из SPEC §7.2/§7.3/§12.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkMeta {
    /// Идентификатор (он же имя JSONL-файла без расширения).
    pub name: &'static str,
    /// Категория для агрегации.
    pub category: Category,
    /// Модальность.
    pub modality: Modality,
    /// Формат ответа.
    pub answer_format: AnswerFormat,
    /// Число элементов в опубликованной версии.
    pub n_items: usize,
    /// Лицензия.
    pub license: &'static str,
    /// Источник (arXiv / конференция).
    pub source: &'static str,
    /// Комментарий (что именно мерить).
    pub note: &'static str,
}

/// Реестр бенчмарков SPEC §12.
///
/// Порядок фиксирован: отчёты сравниваются построчно.
pub static REGISTRY: [BenchmarkMeta; 7] = [
    BenchmarkMeta {
        name: "clevr",
        category: Category::Spatial,
        modality: Modality::ImageText,
        answer_format: AnswerFormat::MultipleChoice,
        // SPEC §7.3: 100K изображений (70k/15k/15k), ~1M вопросов (853k уникальных).
        n_items: 853_000,
        license: "CC BY 4.0",
        source: "CVPR 2017, arXiv:1612.06890",
        note: "вопросы о числе/размере/материале/положении объектов; CLEVR+CoGenT — на обобщение",
    },
    BenchmarkMeta {
        name: "vsr",
        category: Category::Spatial,
        modality: Modality::ImageText,
        answer_format: AnswerFormat::MultipleChoice,
        // SPEC §7.3: 65 типов пространственных отношений (TACL'23).
        n_items: 65,
        license: "см. датасет",
        source: "TACL 2023, arXiv:2205.00363",
        note: "сверка 65 пространственных предикатов; accuracy стоит репортить по предикатам",
    },
    BenchmarkMeta {
        name: "mathspatial",
        category: Category::Spatial,
        modality: Modality::Diagram,
        answer_format: AnswerFormat::Numeric,
        // SPEC §7.2: MathSpatial-Bench = 2 000 задач (корпус — 8 000).
        n_items: 2_000,
        license: "CC BY-NC-SA 4.0",
        source: "Findings of EMNLP 2026, arXiv:2602.11635",
        note: "геометрия по диаграммам; лицензия NC — учитывать при публикации (SPEC §16.9)",
    },
    BenchmarkMeta {
        name: "solidgeo",
        category: Category::Engineering,
        modality: Modality::Text,
        answer_format: AnswerFormat::Numeric,
        // SPEC §7.2: 3 113 задач.
        n_items: 3_113,
        license: "см. датасет",
        source: "NeurIPS 2025 D&B, HF SolidGeo/SolidGeo",
        note: "стереометрия: объёмы/сечения; проверяет 3D-рассуждение без изображения",
    },
    BenchmarkMeta {
        name: "mathvista",
        category: Category::Math,
        modality: Modality::Diagram,
        answer_format: AnswerFormat::FreeText,
        // SPEC §7.3: 6 141 пример, 31 источник.
        n_items: 6_141,
        license: "см. датасет",
        source: "MathVista (6 141 пример, 31 источник)",
        note: "31 подмножество; агрегировать по подмножествам, не только overall",
    },
    BenchmarkMeta {
        name: "mechvqa",
        category: Category::Engineering,
        modality: Modality::Diagram,
        answer_format: AnswerFormat::FreeText,
        // SPEC §7.3: 13 515 QA / 3 371 изображений.
        n_items: 13_515,
        license: "см. датасет",
        source: "ICML 2026, arXiv:2605.30794",
        note: "механические схемы; 13 515 QA на 3 371 изображение (несколько вопросов на картинку)",
    },
    BenchmarkMeta {
        name: "ai2d",
        category: Category::Visual,
        modality: Modality::Diagram,
        answer_format: AnswerFormat::MultipleChoice,
        // SPEC §7.3: ~4.8–5K диаграмм, >15K вопросов.
        n_items: 15_000,
        license: "см. датасет",
        source: "AI2D",
        note: "научные диаграммы; варианты ответа всегда есть — нормализовать в номер",
    },
];

/// Реестр бенчмарков (см. [`REGISTRY`]).
pub fn registry() -> &'static [BenchmarkMeta] {
    &REGISTRY
}

/// Найти метаданные бенчмарка по имени.
pub fn find(name: &str) -> Option<&'static BenchmarkMeta> {
    REGISTRY.iter().find(|m| m.name == name)
}

// ---------------------------------------------------------------------------
// Элементы и предсказания
// ---------------------------------------------------------------------------

/// Ссылка на изображение элемента (декодирование — задача вызывающего кода).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRef {
    /// Путь к файлу изображения.
    pub path: PathBuf,
}

impl ImageRef {
    /// Ссылка на файл.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

/// Один элемент бенчмарка в едином формате.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchItem {
    /// Идентификатор внутри бенчмарка.
    pub id: String,
    /// Текст вопроса.
    pub question: String,
    /// Изображение (если модальность подразумевает).
    pub image: Option<ImageRef>,
    /// Эталонный ответ в текстовой форме.
    pub gold: String,
    /// Варианты (для MultipleChoice), если есть.
    pub choices: Vec<String>,
    /// Подкатегория: предикат VSR, подмножество MathVista и т. п.
    pub subcategory: Option<String>,
}

impl BenchItem {
    /// Текстовый элемент без изображения и вариантов.
    pub fn text(
        id: impl Into<String>,
        question: impl Into<String>,
        gold: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            question: question.into(),
            image: None,
            gold: gold.into(),
            choices: Vec::new(),
            subcategory: None,
        }
    }
}

/// Ответ модели на элемент.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    /// Текст ответа (после декодирования).
    pub answer: String,
    /// Уверенность в ответе (`0..=1`), если модель её даёт.
    pub confidence: Option<f64>,
    /// Число сгенерированных токенов (для efficiency-метрик).
    pub n_tokens: usize,
    /// Задержка генерации, мс.
    pub latency_ms: u64,
}

impl Prediction {
    /// Ответ без метаданных.
    pub fn new(answer: impl Into<String>) -> Self {
        Self {
            answer: answer.into(),
            confidence: None,
            n_tokens: 0,
            latency_ms: 0,
        }
    }
}

/// Токенизатор — стык с `si-data` (`tokenizers`).
pub trait Tokenizer: std::fmt::Debug {
    /// Текст → токены.
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Токены → текст.
    fn decode(&self, tokens: &[u32]) -> String;

    /// Токен остановки, если есть.
    fn eos_token(&self) -> Option<u32>;
}

/// Узкий интерфейс «элемент → ответ».
///
/// Объектобезопасен: именно на него опирается [`Benchmark::evaluate`].
pub trait Predictor {
    /// Ответить на элемент.
    fn predict(&mut self, item: &BenchItem, max_new_tokens: usize) -> Result<Prediction>;
}

/// Результат по одному элементу.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemOutcome {
    /// Идентификатор элемента.
    pub id: String,
    /// Бенчмарк.
    pub benchmark: String,
    /// Категория.
    pub category: Category,
    /// Верно ли.
    pub correct: bool,
    /// Эталон.
    pub gold: String,
    /// Ответ модели.
    pub prediction: String,
    /// Уверенность.
    pub confidence: Option<f64>,
    /// Сгенерированных токенов.
    pub n_tokens: usize,
    /// Задержка, мс.
    pub latency_ms: u64,
    /// Подкатегория.
    pub subcategory: Option<String>,
}

// ---------------------------------------------------------------------------
// Бенчмарк
// ---------------------------------------------------------------------------

/// Бенчмарк с загруженными элементами.
pub trait Benchmark {
    /// Метаданные.
    fn meta(&self) -> &BenchmarkMeta;

    /// Имя бенчмарка (удобный аксессор).
    fn name(&self) -> &'static str {
        self.meta().name
    }

    /// Число элементов в наличии.
    fn n_items(&self) -> usize;

    /// Прогнать все элементы.
    ///
    /// Реализация по умолчанию: по одному элементу через [`Predictor`],
    /// сверка ответа по формату бенчмарка.
    fn evaluate(
        &self,
        predictor: &mut dyn Predictor,
        max_new_tokens: usize,
    ) -> Result<Vec<ItemOutcome>>;
}

/// Бенчмарк, элементы которого загружены из JSONL.
#[derive(Debug, Clone)]
pub struct LoadedBenchmark {
    meta: BenchmarkMeta,
    items: Vec<BenchItem>,
}

impl LoadedBenchmark {
    /// Собрать бенчмарк из готовых элементов.
    pub fn new(meta: BenchmarkMeta, items: Vec<BenchItem>) -> Self {
        Self { meta, items }
    }

    /// Элементы.
    pub fn items(&self) -> &[BenchItem] {
        &self.items
    }

    /// Урезать до `limit` элементов (для быстрых прогонов по подмножеству).
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.items.truncate(limit);
        self
    }
}

impl Benchmark for LoadedBenchmark {
    fn meta(&self) -> &BenchmarkMeta {
        &self.meta
    }

    fn n_items(&self) -> usize {
        self.items.len()
    }

    fn evaluate(
        &self,
        predictor: &mut dyn Predictor,
        max_new_tokens: usize,
    ) -> Result<Vec<ItemOutcome>> {
        let mut out = Vec::with_capacity(self.items.len());
        for item in &self.items {
            let prediction = predictor.predict(item, max_new_tokens)?;
            let correct = match self.meta.answer_format {
                AnswerFormat::Numeric => answers_match_numeric(&item.gold, &prediction.answer),
                AnswerFormat::MultipleChoice => {
                    choice_matches(&item.choices, &item.gold, &prediction.answer)
                }
                AnswerFormat::FreeText => normalized_eq(&item.gold, &prediction.answer),
            };
            out.push(ItemOutcome {
                id: item.id.clone(),
                benchmark: self.meta.name.to_string(),
                category: self.meta.category,
                correct,
                gold: item.gold.clone(),
                prediction: prediction.answer,
                confidence: prediction.confidence,
                n_tokens: prediction.n_tokens,
                latency_ms: prediction.latency_ms,
                subcategory: item.subcategory.clone(),
            });
        }
        info!(
            benchmark = self.meta.name,
            items = self.items.len(),
            "бенчмарк прогнан"
        );
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Загрузка из JSONL
// ---------------------------------------------------------------------------

/// Сырой элемент JSONL-файла бенчмарка.
#[derive(Debug, Clone, Deserialize)]
struct RawItem {
    id: String,
    question: String,
    gold: String,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    choices: Vec<String>,
    #[serde(default)]
    subcategory: Option<String>,
}

/// Загрузить бенчмарк из `<dir>/<name>.jsonl`.
///
/// Формат (по строке на элемент):
/// ```json
/// {"id":"x1","question":"...","gold":"3","image":"img/x1.png","choices":[],"subcategory":"left"}
/// ```
/// `image` и `choices` необязательны. Отсутствие файла — явная ошибка
/// [`EvalError::DatasetUnavailable`] с ожидаемым путём: молчаливый ноль исказил
/// бы отчёт.
pub fn load_benchmark(meta: &BenchmarkMeta, dir: &Path) -> Result<LoadedBenchmark> {
    let path = dir.join(format!("{}.jsonl", meta.name));
    let text = std::fs::read_to_string(&path).map_err(|e| EvalError::DatasetUnavailable {
        benchmark: meta.name.to_string(),
        path: path.display().to_string(),
        hint: format!(
            "нет файла ({e}); подготовка данных — `si-data`, загрузка — вручную по лицензии ({})",
            meta.license
        ),
    })?;

    let mut items = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let raw: RawItem = serde_json::from_str(trimmed).map_err(|e| {
            EvalError::Contract(format!(
                "{}:{}: невалидный JSON-элемент: {e}",
                path.display(),
                line_no + 1
            ))
        })?;
        if raw.id.is_empty() {
            return Err(EvalError::Contract(format!(
                "{}:{}: пустой id",
                path.display(),
                line_no + 1
            )));
        }
        items.push(BenchItem {
            id: raw.id,
            question: raw.question,
            image: raw.image.map(ImageRef::new),
            gold: raw.gold,
            choices: raw.choices,
            subcategory: raw.subcategory,
        });
    }
    if items.is_empty() {
        return Err(EvalError::Contract(format!(
            "{}: не найдено ни одного элемента",
            path.display()
        )));
    }
    debug!(benchmark = meta.name, n = items.len(), "бенчмарк загружен");
    Ok(LoadedBenchmark::new(*meta, items))
}

// ---------------------------------------------------------------------------
// Сверка ответов
// ---------------------------------------------------------------------------

/// Нормализовать ответ: нижний регистр, без мусорных символов по краям,
/// схлопнутые пробелы, без завершающей точки.
pub fn normalize_answer(answer: &str) -> String {
    let mut s = answer.trim().to_lowercase();
    // `\boxed{X}` → X (модели любят оформлять ответ).
    if let Some(start) = s.find("\\boxed{") {
        let open = start + "\\boxed{".len();
        if let Some(rel_end) = s[open..].find('}') {
            s = s[open..open + rel_end].to_string();
        }
    }
    let stripped: String = s
        .chars()
        .filter(|c| !matches!(c, '$' | '\\' | '"' | '\'' | ' ' | '\t' | '_'))
        .collect();
    let stripped = stripped.trim_end_matches('.').to_string();
    if stripped.is_empty() {
        // Если после чистки ничего не осталось (например, ответ «.»), вернём
        // исходный trim — сравнение всё равно провалится осмысленно.
        return s.trim().to_string();
    }
    stripped
}

/// Сравнить строки после [`normalize_answer`].
pub fn normalized_eq(gold: &str, pred: &str) -> bool {
    let a = normalize_answer(gold);
    let b = normalize_answer(pred);
    !a.is_empty() && a == b
}

/// Извлечь число из ответа.
///
/// Упрощённая версия `si_train::grpo::extract_numeric`: берёт первое число
/// после `\boxed{}`, иначе последнее число строки. Полная логика проверяемых
/// наград (единицы, ограничения) живёт в `si-train`; здесь нужна только сверка.
pub fn extract_number(answer: &str) -> Option<f64> {
    let normalized = answer.replace(',', ".");
    let mut best: Option<f64> = None;
    let bytes = normalized.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start_ok = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if !start_ok {
            i += 1;
            continue;
        }
        let start = i;
        if bytes[i] == b'-' {
            i += 1;
        }
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            i += 1;
        }
        if let Some(raw) = normalized.get(start..i)
            && let Ok(v) = raw.parse::<f64>()
        {
            best = Some(v);
        }
    }
    best
}

/// Числовой литерал с метаданными: точность записи и признак процента.
#[derive(Debug, Clone, Copy)]
struct NumberLiteral {
    /// Значение.
    value: f64,
    /// Число знаков после запятой в записи (0 — целое).
    decimals: usize,
    /// За литералом стоит `%`.
    percent: bool,
}

/// Найти **последний** числовой литерал в ответе вместе с его точностью.
///
/// Точность нужна для сверки округлённых эталонов: `3.14` — это утверждение
/// «с точностью до сотых», поэтому `3.14159` ему соответствует, а `13` не
/// соответствует `12` ни при какой точности.
fn scan_last_number(answer: &str) -> Option<NumberLiteral> {
    let normalized = answer.replace(',', ".");
    let bytes = normalized.as_bytes();
    let mut last: Option<(usize, usize)> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let start_ok = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if !start_ok {
            i += 1;
            continue;
        }
        let start = i;
        if bytes[i] == b'-' {
            i += 1;
        }
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            i += 1;
        }
        last = Some((start, i));
    }
    let (start, end) = last?;
    let literal = normalized.get(start..end)?;
    let value = literal.parse::<f64>().ok()?;
    let decimals = literal.split('.').nth(1).map_or(0, str::len);
    let percent = normalized
        .get(end..)
        .unwrap_or("")
        .trim_start()
        .starts_with('%');
    Some(NumberLiteral {
        value,
        decimals,
        percent,
    })
}

/// Сверка числовых ответов с относительным допуском.
///
/// Две поправки поверх относительного допуска `1e-4`:
/// * проценты приводятся к доле, если записаны только с одной стороны:
///   `0.5` и `50%` — один и тот же ответ;
/// * если эталон записан с дробной частью, он считается округлённым: допуск
///   расширяется до половины последнего разряда (`3.14` принимает `3.14159`).
///   Для целых эталонов это не применяется — `12` не равно `12.4`.
pub fn answers_match_numeric(gold: &str, pred: &str) -> bool {
    const TOL: f64 = 1e-4;
    match (scan_last_number(gold), scan_last_number(pred)) {
        (Some(g_lit), Some(p_lit)) => {
            let (g, p) = match (g_lit.percent, p_lit.percent) {
                (false, true) => (g_lit.value, p_lit.value / 100.0),
                (true, false) => (g_lit.value / 100.0, p_lit.value),
                _ => (g_lit.value, p_lit.value),
            };
            let scale = g.abs().max(p.abs()).max(1.0);
            let rounding = if g_lit.decimals > 0 {
                0.5 * 10f64.powi(-(g_lit.decimals as i32))
            } else {
                0.0
            };
            (g - p).abs() <= (TOL * scale).max(rounding)
        }
        // Эталон не число (например, «нельзя») — сравниваем нормализованно.
        _ => normalized_eq(gold, pred),
    }
}

/// Сверка ответа с вариантами: и эталон, и предсказание могут быть как номером
/// варианта (1-based, как обычно печатают модели), так и его текстом.
pub fn choice_matches(choices: &[String], gold: &str, pred: &str) -> bool {
    if normalized_eq(gold, pred) {
        return true;
    }

    // Текст варианта по номеру 1..=N.
    let choice_text = |raw: &str| -> Option<String> {
        let n = extract_number(raw)?;
        let idx = n.round();
        if !(idx >= 1.0 && idx <= choices.len() as f64) {
            return None;
        }
        choices.get(idx as usize - 1).cloned()
    };
    // Номер варианта по его тексту.
    let choice_index = |raw: &str| -> Option<String> {
        let norm = normalize_answer(raw);
        choices
            .iter()
            .position(|c| normalize_answer(c) == norm)
            .map(|i| normalize_answer(&(i + 1).to_string()))
    };

    let gold_norm = normalize_answer(gold);
    let pred_norm = normalize_answer(pred);

    // Номер ↔ текст в любую сторону, включая «оба номера» и «оба текста».
    for (lhs, rhs) in [(&gold_norm, &pred_norm), (&pred_norm, &gold_norm)] {
        if let Some(text) = choice_text(lhs)
            && normalize_answer(&text) == *rhs
        {
            return true;
        }
        if let Some(index) = choice_index(lhs)
            && index == *rhs
        {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Отчёт
// ---------------------------------------------------------------------------

/// Итог по одному бенчмарку.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkOutcome {
    /// Имя бенчмарка.
    pub name: String,
    /// Категория.
    pub category: Category,
    /// Агрегат.
    pub stats: CategoryStats,
    /// ECE, если собиралась уверенность.
    pub ece: Option<f64>,
}

/// Сводный отчёт оценки.
///
/// Только `Serialize`: отчёт — артефакт прогона (пишется в JSON), обратная
/// загрузка в структуру не нужна и тянула бы `Deserialize` на `Efficiency`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// Агрегат по категориям.
    pub per_category: BTreeMap<Category, CategoryStats>,
    /// Общий micro-average.
    pub overall: CategoryStats,
    /// Итоги по бенчмаркам.
    pub benchmarks: Vec<BenchmarkOutcome>,
    /// Калибровка по всем элементам (если была уверенность).
    pub calibration: Option<EceReport>,
    /// Эффективность прогона.
    pub efficiency: Option<Efficiency>,
    /// Всего элементов.
    pub n_items: usize,
}

impl Report {
    /// Записать отчёт в JSON (pretty), создав каталоги.
    pub fn write(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        std::fs::write(path, bytes)?;
        info!(path = %path.display(), "отчёт записан");
        Ok(())
    }
}

/// Собрать отчёт из наблюдений.
pub fn build_report(
    outcomes: &[ItemOutcome],
    efficiency: Option<Efficiency>,
    n_bins: usize,
) -> Result<Report> {
    if n_bins == 0 {
        return Err(EvalError::Contract("ECE: n_bins = 0".into()));
    }
    let per_category = metrics::aggregate_categories(
        outcomes
            .iter()
            .map(|o| (o.category, o.correct, o.confidence)),
    );
    let overall = metrics::overall_stats(&per_category);

    // Итоги по бенчмаркам
    let mut by_benchmark: BTreeMap<String, (Category, CategoryStats)> = BTreeMap::new();
    for outcome in outcomes {
        by_benchmark
            .entry(outcome.benchmark.clone())
            .or_insert_with(|| (outcome.category, CategoryStats::default()))
            .1
            .push(outcome.correct, outcome.confidence);
    }
    let benchmarks = by_benchmark
        .into_iter()
        .map(|(name, (category, stats))| BenchmarkOutcome {
            name,
            category,
            stats,
            ece: None,
        })
        .collect();

    // Калибровка: только если уверенность есть хотя бы у части элементов.
    let confidences: Vec<f64> = outcomes.iter().filter_map(|o| o.confidence).collect();
    let calibration = if confidences.is_empty() {
        None
    } else {
        let correct: Vec<bool> = outcomes
            .iter()
            .filter(|o| o.confidence.is_some())
            .map(|o| o.correct)
            .collect();
        Some(expected_calibration_error(&confidences, &correct, n_bins)?)
    };

    Ok(Report {
        per_category,
        overall,
        benchmarks,
        calibration,
        efficiency,
        n_items: outcomes.len(),
    })
}

/// Прогнать набор бенчмарков и собрать единый отчёт.
pub fn evaluate_all(
    benchmarks: &[LoadedBenchmark],
    predictor: &mut dyn Predictor,
    max_new_tokens: usize,
    n_bins: usize,
) -> Result<Report> {
    let mut outcomes = Vec::new();
    for benchmark in benchmarks {
        let mut part = benchmark.evaluate(predictor, max_new_tokens)?;
        if part.is_empty() {
            warn!(benchmark = benchmark.name(), "бенчмарк пуст, пропущен");
            continue;
        }
        outcomes.append(&mut part);
    }
    build_report(&outcomes, None, n_bins)
}

// ---------------------------------------------------------------------------
// Greedy-предсказатель поверх si-model
// ---------------------------------------------------------------------------

/// Предсказатель на основе `SpatialIntel` с greedy-декодированием.
///
/// Greedy выбран потому, что оценка должна быть воспроизводимой: сэмплирование
/// с температурой даёт разные accuracy на одном чекпоинте. Сэмплирующая
/// генерация для GRPO/человекочитаемых демо живёт в `si-train`/`si-cli`.
///
/// Бэкенд в 0.22 — не generic-параметр, а runtime-свойство [`Device`], поэтому
/// структура хранит устройство и работает с моделью одного конкретного типа.
pub struct SpatialPredictor<'a> {
    model: &'a SpatialIntel,
    cfg: &'a ModelConfig,
    tokenizer: &'a dyn Tokenizer,
    device: Device,
    /// Итераций цикла на инференсе (`None` — значение из конфигурации модели).
    n_iter: Option<usize>,
}

impl std::fmt::Debug for SpatialPredictor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpatialPredictor")
            .field("n_iter", &self.n_iter)
            .finish_non_exhaustive()
    }
}

impl<'a> SpatialPredictor<'a> {
    /// Собрать предсказатель.
    pub fn new(
        model: &'a SpatialIntel,
        cfg: &'a ModelConfig,
        tokenizer: &'a dyn Tokenizer,
        device: Device,
    ) -> Self {
        Self {
            model,
            cfg,
            tokenizer,
            device,
            n_iter: None,
        }
    }

    /// Переопределить число итераций цикла (проверка экстраполяции по глубине,
    /// THEORY §2: 1/2/4/6).
    pub fn with_iterations(mut self, n_iter: usize) -> Self {
        self.n_iter = Some(n_iter.max(1));
        self
    }

    /// Greedy-генерация до `max_new_tokens` или EOS.
    fn greedy(&self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        let eos = self.tokenizer.eos_token();
        let mut seq: Vec<u32> = prompt.to_vec();
        let mut generated = Vec::new();
        for _ in 0..max_new_tokens {
            let seq_len = seq.len();
            if seq_len == 0 {
                return Err(EvalError::Contract("пустой промпт при генерации".into()));
            }
            // Индексы словаря — `i32` (burn `Int` = i32).
            let input = int_tensor_2d(
                seq.iter().map(|t| *t as i32).collect(),
                1,
                seq_len,
                &self.device,
            );
            let logits = self
                .model
                .forward_logits(input, None, self.n_iter, self.cfg);
            let [_, t, v] = logits.dims();
            if t != seq_len || v == 0 {
                return Err(EvalError::Contract(format!(
                    "логиты [{t}, {v}] не соответствуют последовательности {seq_len}"
                )));
            }
            let last = logits.slice([0..1, t - 1..t, 0..v]).reshape([v]);
            let values = host_f32(last)?;
            let token = argmax(&values);
            generated.push(token);
            seq.push(token);
            if Some(token) == eos {
                break;
            }
        }
        Ok(generated)
    }
}

impl Predictor for SpatialPredictor<'_> {
    fn predict(&mut self, item: &BenchItem, max_new_tokens: usize) -> Result<Prediction> {
        let started = std::time::Instant::now();
        let prompt = self.tokenizer.encode(&item.question);
        let tokens = self.greedy(&prompt, max_new_tokens)?;
        let answer = self.tokenizer.decode(&tokens);
        Ok(Prediction {
            answer,
            confidence: None,
            n_tokens: tokens.len(),
            latency_ms: started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
        })
    }
}

/// Индекс максимального значения (`NaN` игнорируются, `0` — если всё нефинитно).
fn argmax(values: &[f32]) -> u32 {
    let mut best_index = 0u32;
    let mut best = f32::NEG_INFINITY;
    for (i, v) in values.iter().enumerate() {
        if v.is_finite() && *v > best {
            best = *v;
            best_index = i as u32;
        }
    }
    best_index
}

/// `[rows, cols]` целочисленный тензор.
fn int_tensor_2d(values: Vec<i32>, rows: usize, cols: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(values, [rows, cols]), device)
}

/// Значения тензора на хосте (row-major).
///
/// В 0.22 `TensorData::to_vec` объявлен deprecated и возвращает `Result`
/// (``CORE` §2.7`) — читаем через `try_to_vec::<f32>()`. Ошибка чтения
/// (например, dtype тензора не `f32`) — это ошибка модели, а не «нет логитов»,
/// поэтому она отдаётся как [`EvalError::Model`], а не превращается в пустой
/// вектор: пустой вектор молча дал бы accuracy 0 вместо явного падения.
fn host_f32<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| EvalError::Model(format!("не удалось прочитать значения тензора: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_matches_spec_counts() {
        let r = registry();
        assert_eq!(r.len(), 7);
        let names: Vec<&str> = r.iter().map(|m| m.name).collect();
        assert_eq!(
            names,
            vec![
                "clevr",
                "vsr",
                "mathspatial",
                "solidgeo",
                "mathvista",
                "mechvqa",
                "ai2d"
            ]
        );
        // SPEC §7.2/§7.3
        assert_eq!(find("mathspatial").map(|m| m.n_items), Some(2_000));
        assert_eq!(find("solidgeo").map(|m| m.n_items), Some(3_113));
        assert_eq!(find("mathvista").map(|m| m.n_items), Some(6_141));
        assert_eq!(find("mechvqa").map(|m| m.n_items), Some(13_515));
    }

    #[test]
    fn normalization_strips_boxed_and_spaces() {
        assert_eq!(normalize_answer("\\boxed{ 42 }"), "42");
        assert_eq!(normalize_answer("Yes."), "yes");
        assert!(normalized_eq("Left", "left"));
        assert!(!normalized_eq("left", "right"));
    }

    #[test]
    fn numeric_match_has_tolerance() {
        assert!(answers_match_numeric("12", "12.0000001"));
        assert!(!answers_match_numeric("12", "13"));
        assert!(answers_match_numeric("0.5", "50%"));
        assert!(answers_match_numeric("3.14", "\\boxed{3.14159}"));
    }

    #[test]
    fn multiple_choice_accepts_index_and_text() {
        let choices = vec!["left".to_string(), "right".to_string()];
        assert!(choice_matches(&choices, "left", "1"));
        assert!(choice_matches(&choices, "left", "left"));
        assert!(choice_matches(&choices, "2", "right"));
        assert!(!choice_matches(&choices, "left", "2"));
    }

    #[test]
    fn missing_dataset_is_explicit_error() {
        let meta = find("clevr").unwrap_or_else(|| panic!("нет меты"));
        let dir = std::env::temp_dir().join("si-eval-no-such-dataset");
        let err = load_benchmark(meta, &dir).err();
        assert!(matches!(err, Some(EvalError::DatasetUnavailable { .. })));
    }

    #[test]
    fn report_aggregates_by_category_and_benchmark() {
        let outcome = |bench: &str, cat: Category, correct: bool, conf: Option<f64>| ItemOutcome {
            id: "i".into(),
            benchmark: bench.into(),
            category: cat,
            correct,
            gold: "g".into(),
            prediction: "p".into(),
            confidence: conf,
            n_tokens: 1,
            latency_ms: 1,
            subcategory: None,
        };
        let items = vec![
            outcome("clevr", Category::Spatial, true, Some(0.8)),
            outcome("clevr", Category::Spatial, false, Some(0.9)),
            outcome("mathspatial", Category::Spatial, true, None),
            outcome("mathvista", Category::Math, false, None),
        ];
        let report = build_report(&items, None, 10).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(report.n_items, 4);
        assert_eq!(report.overall.correct, 2);
        assert_eq!(report.per_category.len(), 2);
        assert_eq!(report.benchmarks.len(), 3);
        assert!(report.calibration.is_some());
        let ece = report.calibration.map(|c| c.ece).unwrap_or(0.0);
        assert!(ece > 0.0);
    }

    #[test]
    fn argmax_ignores_nan() {
        assert_eq!(argmax(&[f32::NAN, 0.1, 0.9]), 2);
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), 0);
    }

    /// Заглушка предсказателя для проверки `evaluate` без модели.
    #[derive(Debug)]
    struct ConstantPredictor(&'static str);

    impl Predictor for ConstantPredictor {
        fn predict(&mut self, _item: &BenchItem, _max: usize) -> Result<Prediction> {
            Ok(Prediction::new(self.0))
        }
    }

    #[test]
    fn evaluate_uses_answer_format() {
        let meta = *find("solidgeo").unwrap_or_else(|| panic!("нет меты"));
        let bench = LoadedBenchmark::new(
            meta,
            vec![
                BenchItem::text("a", "объём?", "8"),
                BenchItem::text("b", "объём?", "27"),
            ],
        );
        let mut predictor = ConstantPredictor("8");
        let outcomes = bench
            .evaluate(&mut predictor, 8)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes[0].correct);
        assert!(!outcomes[1].correct);
    }
}
