//! Смешивание текстовых корпусов и сэмплирование документов (SPEC §7.1).
//!
//! Задача модуля — превратить «у нас есть FineWeb-2 / FineWeb-Edu / OpenWebMath
//! и русский текст» в **воспроизводимый план**: сколько токенов берётся из
//! каждого корпуса, какие именно документы и в каком порядке. Всё детерминировано
//! от seed, поэтому один и тот же `CorpusMix` даёт один и тот же поток
//! документов — без этого нельзя сравнивать прогоны (SPEC §11: matched tokens).
//!
//! Почему документы, а не «нарезка токенов»: реальные корпуса хранятся
//! документами (JSONL/Parquet), и склейка «середина документа» портит
//! обучающие примеры. План оперирует документами и токенными бюджетами, а
//! фактическая токенизация — за [`Tokenizer`].

use std::path::Path;

use serde::{Deserialize, Serialize};
use si_core::rng::{SplitMix64, derive_seed};

use crate::error::{DataError, Result};

/// Канал [`derive_seed`] для потока документов.
const DOC_SEED_CHANNEL: u64 = 0xD0C0_0000_0000_0001;

/// Текстовый корпус.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorpusKind {
    /// FineWeb-2 (многоязычный веб, ~5 млрд документов).
    FineWeb2,
    /// FineWeb-2, русский срез.
    FineWeb2Ru,
    /// FineWeb-Edu (~1.3 трлн токенов).
    FineWebEdu,
    /// OpenWebMath (6.3M документов / 14.7B токенов).
    OpenWebMath,
    /// Произвольный локальный корпус.
    Custom(String),
}

impl CorpusKind {
    /// Имя корпуса.
    pub fn name(&self) -> &'static str {
        match self {
            CorpusKind::FineWeb2 => "fineweb2",
            CorpusKind::FineWeb2Ru => "fineweb2_ru",
            CorpusKind::FineWebEdu => "fineweb_edu",
            CorpusKind::OpenWebMath => "openwebmath",
            CorpusKind::Custom(_) => "custom",
        }
    }

    /// Основной язык корпуса (для контроля пропорций).
    pub fn language(&self) -> &'static str {
        match self {
            CorpusKind::FineWeb2Ru => "ru",
            CorpusKind::OpenWebMath => "math",
            _ => "en",
        }
    }
}

/// Описание источника в смеси.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusSpec {
    /// Уникальный идентификатор внутри смеси.
    pub id: String,
    /// Тип корпуса.
    pub kind: CorpusKind,
    /// Вес при сэмплировании (нормируется по сумме весов).
    pub weight: f64,
    /// Сколько документов доступно (для выбора индекса).
    pub documents: u64,
    /// Оценка доступных токенов (для проверки бюджета).
    pub tokens_available: u64,
    /// Средняя длина документа в токенах (для планирования).
    #[serde(default)]
    pub mean_doc_tokens: u64,
}

impl CorpusSpec {
    /// Валидация источника.
    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(DataError::Text("пустой id источника".into()));
        }
        if !self.weight.is_finite() || self.weight < 0.0 {
            return Err(DataError::Text(format!(
                "источник {}: вес вне [0, ∞): {}",
                self.id, self.weight
            )));
        }
        if self.documents == 0 {
            return Err(DataError::Text(format!(
                "источник {}: ноль документов",
                self.id
            )));
        }
        if self.tokens_available == 0 {
            return Err(DataError::Text(format!(
                "источник {}: ноль доступных токенов",
                self.id
            )));
        }
        Ok(())
    }
}

/// Квота одного источника в плане.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceQuota {
    /// Источник.
    pub source_id: String,
    /// Сколько токенов взять.
    pub tokens: u64,
    /// Доля в общем бюджете.
    pub fraction: f64,
}

/// План смешивания на `N` токенов.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixPlan {
    /// Общий бюджет.
    pub total_tokens: u64,
    /// Квоты по источникам (в порядке источников смеси).
    pub quotas: Vec<SourceQuota>,
}

impl MixPlan {
    /// Сумма квот (для проверки, что план не «теряет» токены).
    pub fn sum_tokens(&self) -> u64 {
        self.quotas.iter().map(|q| q.tokens).sum()
    }

    /// Итоговые пропорции в процентах — удобно для отчёта.
    pub fn percentages(&self) -> Vec<(String, f64)> {
        let total = self.total_tokens.max(1) as f64;
        self.quotas
            .iter()
            .map(|q| (q.source_id.clone(), q.tokens as f64 / total * 100.0))
            .collect()
    }
}

/// Смесь текстовых корпусов.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusMix {
    /// Источники.
    pub sources: Vec<CorpusSpec>,
    /// Бюджет токенов (SPEC §9: 20–50M / 100–200M / 300M+).
    pub target_tokens: u64,
}

impl CorpusMix {
    /// Смесь по умолчанию для бюджета `target_tokens`.
    ///
    /// Числа — [ГИПОТЕЗА]: пропорции выбраны так, чтобы (а) русский текст был
    /// представлен явно, но не доминировал, (б) математика занимала четверть
    /// бюджета (SPEC §6 — математическая база нужна пространственному
    /// рассуждению), (в) остальное — общий веб/образовательный текст.
    pub fn default_for(target_tokens: u64) -> Result<Self> {
        let mix = Self {
            sources: vec![
                CorpusSpec {
                    id: "fineweb2-en".into(),
                    kind: CorpusKind::FineWeb2,
                    weight: 0.40,
                    documents: 4_500_000_000,
                    tokens_available: 2_700_000_000_000,
                    mean_doc_tokens: 600,
                },
                CorpusSpec {
                    id: "fineweb2-ru".into(),
                    kind: CorpusKind::FineWeb2Ru,
                    weight: 0.10,
                    documents: 500_000_000,
                    tokens_available: 300_000_000_000,
                    mean_doc_tokens: 600,
                },
                CorpusSpec {
                    id: "fineweb-edu-en".into(),
                    kind: CorpusKind::FineWebEdu,
                    weight: 0.25,
                    documents: 200_000_000,
                    tokens_available: 1_300_000_000_000,
                    mean_doc_tokens: 700,
                },
                CorpusSpec {
                    id: "openwebmath".into(),
                    kind: CorpusKind::OpenWebMath,
                    weight: 0.25,
                    documents: 6_300_000,
                    tokens_available: 14_700_000_000,
                    mean_doc_tokens: 2_300,
                },
            ],
            target_tokens,
        };
        mix.validate()?;
        Ok(mix)
    }

    /// Валидация смеси: уникальные id, положительная сумма весов, бюджет
    /// покрывается доступными токенами.
    pub fn validate(&self) -> Result<()> {
        if self.sources.is_empty() {
            return Err(DataError::Text("пустая смесь корпусов".into()));
        }
        if self.target_tokens == 0 {
            return Err(DataError::Text("нулевой бюджет токенов".into()));
        }
        let mut ids = std::collections::BTreeSet::new();
        let mut weight_sum = 0.0;
        let mut available = 0u64;
        for source in &self.sources {
            source.validate()?;
            if !ids.insert(source.id.clone()) {
                return Err(DataError::Text(format!("дубль источника: {}", source.id)));
            }
            weight_sum += source.weight;
            available = available.saturating_add(source.tokens_available);
        }
        if !(weight_sum > 0.0) {
            return Err(DataError::Text("сумма весов источников равна нулю".into()));
        }
        if available < self.target_tokens {
            return Err(DataError::Text(format!(
                "бюджет {} токенов больше доступного объёма {}",
                self.target_tokens, available
            )));
        }
        Ok(())
    }

    /// Мягкие предупреждения по пропорциям (не блокируют план).
    ///
    /// Проверки отражают реальные риски этого проекта: перекос в математику
    /// ломает общий язык, отсутствие русского противоречит цели двуязычности,
    /// слишком большая доля одного источника не даёт «matched-data» сравнений.
    pub fn policy_warnings(&self) -> Result<Vec<String>> {
        self.validate()?;
        let mut warnings = Vec::new();
        let plan = self.plan()?;
        for quota in &plan.quotas {
            if quota.fraction > 0.60 {
                warnings.push(format!(
                    "источник {} занимает {:.0}% бюджета — риск перекоса домена",
                    quota.source_id,
                    quota.fraction * 100.0
                ));
            }
        }
        let ru: f64 = self
            .sources
            .iter()
            .filter(|s| s.kind.language() == "ru")
            .map(|s| s.weight)
            .sum();
        let total: f64 = self.sources.iter().map(|s| s.weight).sum();
        if ru <= 0.0 {
            warnings.push(
                "нет русского источника: двуязычная цель SPEC §1 не покрыта".into(),
            );
        } else if ru / total < 0.05 {
            warnings.push(format!(
                "доля русского текста {:.1}% — меньше 5%, язык будет слабо представлен",
                ru / total * 100.0
            ));
        }
        let math: f64 = self
            .sources
            .iter()
            .filter(|s| matches!(s.kind, CorpusKind::OpenWebMath))
            .map(|s| s.weight)
            .sum();
        if math / total > 0.40 {
            warnings.push(format!(
                "доля математики {:.1}% — риск потери качества общего языка",
                math / total * 100.0
            ));
        }
        Ok(warnings)
    }

    /// План на бюджет смеси.
    ///
    /// Остаток от округления раздаётся детерминированно (по убыванию дробной
    /// части, затем по `id`), поэтому план воспроизводим побитово.
    pub fn plan(&self) -> Result<MixPlan> {
        self.validate()?;
        let total_weight: f64 = self.sources.iter().map(|s| s.weight).sum();
        let mut parts: Vec<(usize, u64, f64)> = Vec::with_capacity(self.sources.len());
        let mut assigned = 0u64;
        for (index, source) in self.sources.iter().enumerate() {
            let exact = self.target_tokens as f64 * (source.weight / total_weight);
            let base = exact.floor().max(0.0) as u64;
            assigned = assigned.saturating_add(base);
            parts.push((index, base, exact - base as f64));
        }
        parts.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.sources[a.0].id.cmp(&self.sources[b.0].id))
        });
        let mut remainder = self.target_tokens.saturating_sub(assigned);
        let mut cursor = 0usize;
        let slots = parts.len();
        while remainder > 0 && slots > 0 {
            parts[cursor % slots].1 += 1;
            cursor += 1;
            remainder -= 1;
        }
        let mut quotas = vec![
            SourceQuota {
                source_id: String::new(),
                tokens: 0,
                fraction: 0.0,
            };
            self.sources.len()
        ];
        for (index, tokens, _) in parts {
            let source = &self.sources[index];
            quotas[index] = SourceQuota {
                source_id: source.id.clone(),
                tokens,
                fraction: tokens as f64 / self.target_tokens.max(1) as f64,
            };
        }
        Ok(MixPlan {
            total_tokens: self.target_tokens,
            quotas,
        })
    }

    /// Найти источник по id.
    pub fn source(&self, id: &str) -> Option<&CorpusSpec> {
        self.sources.iter().find(|s| s.id == id)
    }
}

// ---------------------------------------------------------------------------
// Сэмплирование документов
// ---------------------------------------------------------------------------

/// Ссылка на выбранный документ.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentRef {
    /// Источник.
    pub source_id: String,
    /// Индекс документа внутри источника.
    pub doc_index: u64,
    /// Оценка длины документа в токенах.
    pub tokens: u64,
}

/// Детерминированный сэмплер документов по весам корпусов.
#[derive(Debug, Clone)]
pub struct DocumentSampler {
    rng: SplitMix64,
    mix: CorpusMix,
    weights: Vec<f64>,
    emitted: Vec<u64>,
}

impl DocumentSampler {
    /// Создать сэмплер.
    pub fn new(seed: u64, mix: CorpusMix) -> Result<Self> {
        mix.validate()?;
        let weights = mix.sources.iter().map(|s| s.weight).collect();
        Ok(Self {
            rng: SplitMix64::new(derive_seed(seed, DOC_SEED_CHANNEL, 0)),
            emitted: vec![0; mix.sources.len()],
            mix,
            weights,
        })
    }

    /// Смесь, по которой идёт сэмплирование.
    pub fn mix(&self) -> &CorpusMix {
        &self.mix
    }

    /// Следующий документ: источник по весам, индекс — равномерно по доступным.
    pub fn next_document(&mut self, tokens_range: (u64, u64)) -> Result<DocumentRef> {
        let (lo, hi) = tokens_range;
        if lo == 0 || hi < lo {
            return Err(DataError::Text(format!(
                "некорректный диапазон длины документа: [{lo}, {hi}]"
            )));
        }
        let index = self
            .rng
            .weighted_index(&self.weights)
            .ok_or_else(|| DataError::Text("все веса источников нулевые".into()))?;
        let source = self
            .mix
            .sources
            .get(index)
            .ok_or_else(|| DataError::Text(format!("нет источника с индексом {index}")))?;
        let doc_index = self.rng.below(source.documents);
        let tokens = lo + self.rng.below(hi - lo + 1);
        if let Some(slot) = self.emitted.get_mut(index) {
            *slot = slot.saturating_add(tokens);
        }
        Ok(DocumentRef {
            source_id: source.id.clone(),
            doc_index,
            tokens,
        })
    }

    /// Пакет документов.
    pub fn sample_batch(
        &mut self,
        count: usize,
        tokens_range: (u64, u64),
    ) -> Result<Vec<DocumentRef>> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.next_document(tokens_range)?);
        }
        Ok(out)
    }

    /// Документы, покрывающие бюджет `target_tokens` (с округлением вверх по
    /// последнему документу).
    ///
    /// Возвращает и фактический объём: он может превышать цель на длину одного
    /// документа — это нормально и фиксируется в отчёте, а не «подрезается».
    pub fn fill_budget(
        &mut self,
        target_tokens: u64,
        tokens_range: (u64, u64),
    ) -> Result<(Vec<DocumentRef>, u64)> {
        if target_tokens == 0 {
            return Err(DataError::Text("нулевой бюджет документов".into()));
        }
        let mut docs = Vec::new();
        let mut collected = 0u64;
        while collected < target_tokens {
            let doc = self.next_document(tokens_range)?;
            collected = collected.saturating_add(doc.tokens);
            docs.push(doc);
        }
        Ok((docs, collected))
    }

    /// Сколько токенов уже выдано по каждому источнику (в порядке смеси).
    pub fn emitted_tokens(&self) -> &[u64] {
        &self.emitted
    }
}

// ---------------------------------------------------------------------------
// Токенизаторы
// ---------------------------------------------------------------------------

/// Минимальный контракт токенизатора пайплайна.
///
/// Обёртка нужна, чтобы пайплайн данных не зависел от конкретной библиотеки:
/// HF `tokenizers` — основной путь, [`Utf8ByteTokenizer`] — для тестов и
/// отладки без скачивания чекпоинтов.
pub trait Tokenizer: std::fmt::Debug {
    /// Имя токенизатора (для логов и манифеста).
    fn name(&self) -> &str;

    /// Размер словаря.
    fn vocab_size(&self) -> usize;

    /// Кодировать текст в id.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;

    /// Декодировать id обратно в текст.
    fn decode(&self, ids: &[u32]) -> Result<String>;

    /// id конца последовательности, если он есть.
    fn eos_token_id(&self) -> Option<u32>;

    /// Число токенов в тексте.
    fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self.encode(text)?.len())
    }
}

/// Обёртка над [`tokenizers::Tokenizer`] (HF, BPE/Unigram).
#[derive(Debug)]
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    name: String,
}

impl HfTokenizer {
    /// Загрузить `tokenizer.json` с диска.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| {
            DataError::Tokenizer(format!("не удалось загрузить {}: {e}", path.display()))
        })?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("hf-tokenizer")
            .to_string();
        Ok(Self { inner, name })
    }

    /// Разобрать `tokenizer.json` из памяти.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| DataError::Tokenizer(format!("не удалось разобрать JSON: {e}")))?;
        Ok(Self {
            inner,
            name: "hf-tokenizer".to_string(),
        })
    }

    /// Доступ к внутреннему объекту (нужен для паддинга/спец-токенов).
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }
}

impl Tokenizer for HfTokenizer {
    fn name(&self) -> &str {
        &self.name
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(false)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| DataError::Tokenizer(format!("encode: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, false)
            .map_err(|e| DataError::Tokenizer(format!("decode: {e}")))
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.token_to_id("</s>").or_else(|| self.inner.token_to_id("<|endoftext|>"))
    }
}

/// Байтовый «токенизатор»: id = байт UTF-8 + смещение.
///
/// Нужен там, где нельзя тянуть HF-чекпоинт (тесты, юнит-проверки бюджета
/// токенов). Смещение [`BYTE_TOKEN_OFFSET`] оставляет место служебным токенам:
/// `0` — pad, `1` — bos, `2` — eos, `3` — unk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf8ByteTokenizer {
    eos: u32,
}

/// Смещение байтовых id (см. [`Utf8ByteTokenizer`]).
pub const BYTE_TOKEN_OFFSET: u32 = 4;

impl Utf8ByteTokenizer {
    /// Создать байтовый токенизатор.
    pub fn new() -> Self {
        Self { eos: 2 }
    }
}

impl Default for Utf8ByteTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer for Utf8ByteTokenizer {
    fn name(&self) -> &str {
        "utf8-bytes"
    }

    fn vocab_size(&self) -> usize {
        BYTE_TOKEN_OFFSET as usize + 256
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(text
            .as_bytes()
            .iter()
            .map(|b| BYTE_TOKEN_OFFSET + *b as u32)
            .collect())
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for id in ids {
            if *id < BYTE_TOKEN_OFFSET {
                return Err(DataError::Tokenizer(format!(
                    "служебный токен {id} нельзя декодировать в текст"
                )));
            }
            let byte = (*id - BYTE_TOKEN_OFFSET) as u8;
            bytes.push(byte);
        }
        String::from_utf8(bytes)
            .map_err(|e| DataError::Tokenizer(format!("не UTF-8: {e}")))
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(self.eos)
    }
}

/// Оценить бюджет документов через токенизатор: сколько документов нужно,
/// чтобы набрать `target_tokens`, и сколько реально получилось.
pub fn estimate_documents(
    tokenizer: &dyn Tokenizer,
    sample_texts: &[&str],
    target_tokens: u64,
) -> Result<(u64, u64)> {
    if sample_texts.is_empty() {
        return Err(DataError::Text(
            "нет текстов для оценки средней длины документа".into(),
        ));
    }
    let mut total = 0u64;
    for text in sample_texts {
        total = total.saturating_add(tokenizer.count_tokens(text)? as u64);
    }
    let mean = (total / sample_texts.len() as u64).max(1);
    Ok((target_tokens.div_ceil(mean), mean))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_mix_is_valid_and_plan_sums_to_budget() {
        let mix = CorpusMix::default_for(20_000_000);
        assert!(mix.is_ok());
        if let Ok(mix) = mix {
            let plan = mix.plan();
            assert!(plan.is_ok());
            if let Ok(plan) = plan {
                assert_eq!(plan.sum_tokens(), mix.target_tokens);
                assert_eq!(plan.quotas.len(), mix.sources.len());
                // OpenWebMath с весом 0.25 ⇒ 5M токенов из 20M.
                let math = plan
                    .quotas
                    .iter()
                    .find(|q| q.source_id == "openwebmath")
                    .map(|q| q.tokens)
                    .unwrap_or(0);
                assert!((math as i64 - 5_000_000).abs() <= 1, "math = {math}");
            }
        }
    }

    #[test]
    fn mix_policy_warns_about_language_gap() {
        let mix = CorpusMix {
            sources: vec![CorpusSpec {
                id: "only-math".into(),
                kind: CorpusKind::OpenWebMath,
                weight: 1.0,
                documents: 1_000_000,
                tokens_available: 10_000_000,
                mean_doc_tokens: 2_000,
            }],
            target_tokens: 1_000_000,
        };
        let warnings = mix.policy_warnings();
        assert!(warnings.is_ok());
        if let Ok(warnings) = warnings {
            assert!(warnings.iter().any(|w| w.contains("русск")));
            assert!(warnings.iter().any(|w| w.contains("математики")));
        }
    }

    #[test]
    fn sampler_is_deterministic() {
        let mix = match CorpusMix::default_for(1_000_000) {
            Ok(m) => m,
            Err(e) => panic!("смесь должна создаваться: {e}"),
        };
        let a = DocumentSampler::new(42, mix.clone());
        let b = DocumentSampler::new(42, mix);
        assert!(a.is_ok() && b.is_ok());
        if let (Ok(mut a), Ok(mut b)) = (a, b) {
            for _ in 0..16 {
                let da = a.next_document((100, 400));
                let db = b.next_document((100, 400));
                assert!(da.is_ok() && db.is_ok());
                if let (Ok(da), Ok(db)) = (da, db) {
                    assert_eq!(da, db);
                    assert!(da.tokens >= 100 && da.tokens <= 400);
                }
            }
        }
    }

    #[test]
    fn fill_budget_reaches_target() {
        let mix = match CorpusMix::default_for(1_000_000) {
            Ok(m) => m,
            Err(e) => panic!("смесь должна создаваться: {e}"),
        };
        let mut sampler = match DocumentSampler::new(7, mix) {
            Ok(s) => s,
            Err(e) => panic!("сэмплер должен создаваться: {e}"),
        };
        let result = sampler.fill_budget(10_000, (200, 600));
        assert!(result.is_ok());
        if let Ok((docs, collected)) = result {
            assert!(collected >= 10_000);
            assert!(!docs.is_empty());
        }
    }

    #[test]
    fn byte_tokenizer_roundtrip() {
        let tokenizer = Utf8ByteTokenizer::new();
        let text = "Пространство и π ≈ 3.14";
        let ids = tokenizer.encode(text);
        assert!(ids.is_ok());
        if let Ok(ids) = ids {
            assert_eq!(tokenizer.count_tokens(text).unwrap_or(0), ids.len());
            let back = tokenizer.decode(&ids);
            assert!(back.is_ok());
            if let Ok(back) = back {
                assert_eq!(back, text);
            }
        }
        assert!(tokenizer.decode(&[0]).is_err());
        assert_eq!(tokenizer.eos_token_id(), Some(2));
    }
}
