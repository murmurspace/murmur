//! `meta.json` рядом с `tokens.bin`: происхождение данных и контрольные суммы.
//!
//! Файл пишется для того, чтобы по одному каталогу данных можно было понять,
//! **из чего** получился `tokens.bin`, не пересчитывая корпус заново:
//! сколько документов и токенов, какой словарь, какие источники и их доли,
//! совпадает ли размер/`sha256` с тем, что реально лежит на диске.
//!
//! Намеренно **не пишется** отметка времени: повторная подготовка того же
//! корпуса должна давать тот же `sha256` токенов, и хочется, чтобы `meta.json`
//! отличался от прогона к прогону только измеренными скоростями
//! (`elapsed_seconds`, `tokens_per_second`) — их полезно видеть глазами, но
//! опираться на них в проверках нельзя.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::bpe::TokenizeReport;
use super::corpus::Source;

/// Версия схемы `meta.json` (растёт при несовместимом изменении полей).
pub const META_FORMAT: u32 = 1;

/// `sha256` в hex из финального дайджеста.
pub fn sha256_of_digest(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        // Запись в `String` не может провалиться; ошибку игнорируем осознанно.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// `sha256` по байтам в hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    sha256_of_digest(&Sha256::digest(bytes))
}

/// `sha256` файла в hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("не читается файл для sha256: {}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

/// Описание записанного файла.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileMeta {
    /// Имя файла внутри каталога данных.
    pub name: String,
    /// Размер в байтах.
    pub bytes: u64,
    /// `sha256` содержимого (hex).
    pub sha256: String,
}

/// Доля источника в корпусе (по токенам).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceShare {
    /// Имя источника (`txt` / `jsonl` / `mathgen`).
    pub source: String,
    /// Сколько документов пришло из источника.
    pub documents: usize,
    /// Сколько токенов (с EOS) пришло из источника.
    pub tokens: usize,
    /// Доля токенов источника в общем потоке (0..1).
    pub share: f64,
}

/// Содержимое `meta.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataMeta {
    /// Версия схемы.
    pub format: u32,
    /// Кем создан файл (`si prepare-data` + версия крейта).
    pub producer: String,
    /// Корпус, как он был передан в `--corpus`.
    pub corpus: String,
    /// Число документов в `tokens.bin`.
    pub documents: usize,
    /// Число токенов (`u32`) в `tokens.bin`, включая EOS.
    pub tokens: usize,
    /// Токенов на документ.
    pub tokens_per_document: f64,
    /// Размер словаря токенизатора.
    pub vocab_size: usize,
    /// Id EOS-токена (им же разделены документы).
    pub eos_token: u32,
    /// Id токена паддинга, если он размечен в токенизаторе.
    ///
    /// `None` — в словаре нет служебного паддинга (типичный случай: BPE этой
    /// команды заводит только EOS). Тогда тренер берёт свободный id за словарём
    /// (`si_train::data_loader::free_pad_token`), а если запаса нет — работает
    /// без паддинга. Поле появилось после первого прогона подготовки данных и
    /// потому `Option` + `#[serde(default)]`: старые `meta.json` читаются как
    /// прежде, без паники (backward compatibility).
    #[serde(default)]
    pub pad_token: Option<u32>,
    /// Порог `--min-tokens`.
    pub min_tokens: usize,
    /// Сколько документов отброшено порогом.
    pub dropped_documents: usize,
    /// Доли источников, в порядке [`Source`] (детерминированно).
    pub sources: Vec<SourceShare>,
    /// Файл токенов.
    pub tokens_bin: FileMeta,
    /// Файл токенизатора.
    pub tokenizer_json: FileMeta,
    /// Обучался ли токенизатор в этом запуске (иначе — загружен по `--tokenizer`).
    pub tokenizer_trained: bool,
    /// Скорость токенизации, токенов/с (измеренная, не воспроизводимая).
    pub tokens_per_second: f64,
    /// Время токенизации и записи, с (измеренное, не воспроизводимое).
    pub elapsed_seconds: f64,
}

impl DataMeta {
    /// Собрать метаданные из отчёта токенизации и фактических файлов.
    #[allow(clippy::too_many_arguments)]
    pub fn from_report(
        report: &TokenizeReport,
        corpus: &Path,
        vocab_size: usize,
        eos_token: u32,
        pad_token: Option<u32>,
        min_tokens: usize,
        tokenizer_trained: bool,
        tokens_meta: FileMeta,
        tokenizer_meta: FileMeta,
    ) -> Self {
        let sources: Vec<SourceShare> =
            [Source::Text, Source::Jsonl, Source::MathGen, Source::Scene]
                .into_iter()
                .filter_map(|source| {
                    let (documents, tokens) = *report.sources.get(&source)?;
                    Some(SourceShare {
                        source: source.name().to_string(),
                        documents,
                        tokens,
                        share: round(report.share(source), 6),
                    })
                })
                .collect();
        Self {
            format: META_FORMAT,
            producer: format!("si prepare-data {}", env!("CARGO_PKG_VERSION")),
            corpus: corpus.display().to_string(),
            documents: report.documents,
            tokens: report.tokens,
            tokens_per_document: round(report.tokens_per_document(), 3),
            vocab_size,
            eos_token,
            pad_token,
            min_tokens,
            dropped_documents: report.dropped,
            sources,
            tokens_bin: tokens_meta,
            tokenizer_json: tokenizer_meta,
            tokenizer_trained,
            tokens_per_second: round(report.tokens_per_second(), 1),
            elapsed_seconds: round(report.elapsed.as_secs_f64(), 3),
        }
    }
}

/// Округление для стабильного вывода (шум измерений не должен менять файл).
pub fn round(value: f64, digits: i32) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vectors() {
        // Пустой ввод и `abc` — стандартные векторы FIPS 180-4.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// Обратная совместимость: `meta.json`, записанный до появления `pad_token`,
    /// читается без паники, а отсутствие паддинга видно вызывающему коду.
    #[test]
    fn old_meta_without_pad_token_is_readable() {
        let old = r#"{
  "format": 1,
  "producer": "si prepare-data 0.1.0",
  "corpus": "../data/corpus",
  "documents": 10,
  "tokens": 100,
  "tokens_per_document": 10.0,
  "vocab_size": 16384,
  "eos_token": 0,
  "min_tokens": 50,
  "dropped_documents": 0,
  "sources": [],
  "tokens_bin": {"name": "tokens.bin", "bytes": 400, "sha256": "00"},
  "tokenizer_json": {"name": "tokenizer.json", "bytes": 10, "sha256": "00"},
  "tokenizer_trained": true,
  "tokens_per_second": 1.0,
  "elapsed_seconds": 1.0
}"#;
        let meta: DataMeta = serde_json::from_str(old).expect("старая мета обязана читаться");
        assert_eq!(meta.eos_token, 0);
        assert_eq!(meta.pad_token, None, "паддинга в старой мете не было");
    }

    #[test]
    fn rounding_keeps_text_stable() {
        assert_eq!(round(1.23456, 3), 1.235);
        assert_eq!(round(f64::NAN, 3), 0.0);
        assert_eq!(round(f64::INFINITY, 1), 0.0);
    }
}
