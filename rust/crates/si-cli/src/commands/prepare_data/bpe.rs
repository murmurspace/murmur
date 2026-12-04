//! BPE-токенизатор: обучение на корпусе, загрузка готового, запись `tokens.bin`.
//!
//! ## Как обучается токенизатор
//!
//! Словарь строится крейтом `tokenizers` (он уже в зависимостях `si-cli`):
//!
//! * модель — BPE (`tokenizers::models::bpe::BPE`) с `vocab_size = --vocab`;
//! * pre-tokenizer и decoder — `ByteLevel`: любой байт UTF-8 представим, поэтому
//!   неизвестных символов не бывает, а `decode` возвращает исходный текст
//!   (важно для `si eval`, где ответ модели декодируется обратно);
//! * спец-токен ровно один — `<|endoftext|>`; он же EOS-разделитель документов
//!   в `tokens.bin` (его ищет `si_cli::tokenizer::HfTokenizerAdapter`);
//! * `min_frequency = 2`: пары, встретившиеся один раз, не раздувают словарь
//!   одноразовыми мержами.
//!
//! Обучение идёт потоково по документам (`Tokenizer::train`, в 0.23 он заменил
//! `train_from_iterator`), в память целиком корпус не копируется повторно —
//! документы уже лежат в [`crate::commands::prepare_data::corpus::Doc`].
//!
//! ## Детерминизм
//!
//! `tokenizers` суммирует счётчики пар детерминированно, а алфавит сортирует по
//! коду символа (`compute_alphabet`), ничьи в очереди мержей разрешаются
//! сравнением пары, а не порядком вставки. Поэтому одинаковый список документов
//! даёт одинаковый словарь, одинаковые id и одинаковый `sha256` файла токенов.
//!
//! ## Формат `tokens.bin`
//!
//! Плоский поток `u32` little-endian без заголовка — ровно то, что читает
//! `si_train::data_loader::read_flat_tokens`. EOS дописывается после каждого
//! документа, поэтому тренер восстанавливает границы документов по нему.

use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use tokenizers::models::TrainerWrapper;
use tokenizers::models::bpe::{BPE, BpeTrainer};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

use super::corpus::{Doc, Source};
use super::meta::sha256_of_digest;

/// Спец-токен, он же разделитель документов.
pub const EOS_TOKEN: &str = "<|endoftext|>";

/// Имена, под которыми в словаре ищется токен паддинга.
///
/// Обученный здесь BPE паддинг **не** заводит (в словаре ровно один спец-токен,
/// EOS), поэтому у своего токенизатора `pad_id` вернёт `None` — и это норма:
/// тренер возьмёт свободный id за пределами словаря, а если запаса нет, пойдёт
/// без паддинга (`PackingMode::Concat`). Имена нужны для чужих `tokenizer.json`
/// (HF-модели), где паддинг уже размечен.
pub const PAD_CANDIDATES: [&str; 4] = ["<pad>", "<|pad|>", "<|padding|>", "`PAD`"];

/// Минимальная частота пары, чтобы она попала в словарь.
const MIN_FREQUENCY: u64 = 2;

/// Сколько документов кодируется за один заход (`encode_batch` идёт параллельно).
const ENCODE_BATCH: usize = 256;

/// Каждые сколько документов писать прогресс в лог.
const PROGRESS_EVERY: usize = 2_000;

/// Обученный или загруженный токенизатор.
pub type HfTokenizer = Tokenizer;

/// Обучить BPE на последовательности документов.
///
/// `texts` — поток текстов; обучение потоковое, поэтому корпус не дублируется
/// в памяти ещё раз.
pub fn train<I, S>(texts: I, vocab_size: usize) -> Result<HfTokenizer>
where
    I: Iterator<Item = S> + Send,
    S: AsRef<str> + Send,
{
    // 1 алфавит + спец-токены: словарь меньше этого физически не строится.
    if vocab_size < 2 {
        bail!("--vocab {vocab_size}: размер словаря должен быть хотя бы 2");
    }
    let mut tokenizer = Tokenizer::new(BPE::default());
    tokenizer.with_pre_tokenizer(Some(ByteLevel::default()));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    // `Tokenizer` (0.23) хранит модель в `ModelWrapper`, поэтому и тренер нужен
    // в обёртке `TrainerWrapper` — иначе не сходится ассоциированный тип.
    let mut trainer: TrainerWrapper = BpeTrainer::builder()
        .vocab_size(vocab_size)
        .min_frequency(MIN_FREQUENCY)
        .show_progress(false)
        .special_tokens(vec![AddedToken::from(EOS_TOKEN, true)])
        .build()
        .into();
    tokenizer
        .train(&mut trainer, texts)
        .map_err(|e| anyhow::anyhow!("BPE: обучение на корпусе не удалось: {e}"))?;
    let vocab = tokenizer.get_vocab_size(false);
    if vocab < vocab_size {
        // Не ошибка: маленький корпус физически не даёт нужного словаря, но
        // тренер должен знать, что модель выделит embedding шире словаря.
        tracing::warn!(
            requested = vocab_size,
            actual = vocab,
            "корпус мал: словарь получился меньше запрошенного"
        );
    }
    Ok(tokenizer)
}

/// Загрузить готовый `tokenizer.json`.
pub fn load(path: &Path) -> Result<HfTokenizer> {
    Tokenizer::from_file(path).map_err(|e| {
        anyhow::anyhow!(
            "не читается токенизатор {}: {e} (нужен tokenizer.json из HF \
             или файл, созданный `si prepare-data`)",
            path.display()
        )
    })
}

/// Id EOS-токена в токенизаторе.
///
/// Без EOS нельзя ни разделить документы, ни остановить генерацию: лучше упасть
/// сразу, чем получить `tokens.bin`, в котором границы документов потеряны.
pub fn eos_id(tokenizer: &HfTokenizer) -> Result<u32> {
    crate::tokenizer::EOS_CANDIDATES
        .iter()
        .find_map(|name| tokenizer.token_to_id(name))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "в токенизаторе нет ни одного EOS-токена {:?}",
                crate::tokenizer::EOS_CANDIDATES
            )
        })
}

/// Id токена паддинга, если он **размечен в самом токенизаторе**.
///
/// `None` — служебного паддинга в словаре нет (обычный случай для словаря,
/// обученного этой командой). Тогда `meta.json` пишет `"pad_token": null`, а
/// тренер выбирает свободный id сам (`si_train::data_loader::free_pad_token`)
/// или работает без паддинга.
pub fn pad_id(tokenizer: &HfTokenizer) -> Option<u32> {
    let eos = eos_id(tokenizer).ok();
    PAD_CANDIDATES.iter().find_map(|name| {
        let id = tokenizer.token_to_id(name)?;
        // Паддинг, совпавший с EOS, — не паддинг, а второй разделитель документов.
        (Some(id) != eos).then_some(id)
    })
}

/// Итог токенизации корпуса.
#[derive(Debug, Clone, Default)]
pub struct TokenizeReport {
    /// Сколько документов записано.
    pub documents: usize,
    /// Сколько токенов записано (включая EOS).
    pub tokens: usize,
    /// Сколько документов отброшено (`--min-tokens` или пустое кодирование).
    pub dropped: usize,
    /// Размер файла в байтах (4 × токенов).
    pub bytes: u64,
    /// `sha256` записанных байтов (hex).
    pub sha256: String,
    /// Сколько времени заняла токенизация и запись.
    pub elapsed: Duration,
    /// Документы и токены по источникам.
    pub sources: BTreeMap<Source, (usize, usize)>,
}

impl TokenizeReport {
    /// Токенов на документ (0, если документов нет).
    pub fn tokens_per_document(&self) -> f64 {
        if self.documents == 0 {
            0.0
        } else {
            self.tokens as f64 / self.documents as f64
        }
    }

    /// Токенов в секунду (0, если время не измерилось).
    pub fn tokens_per_second(&self) -> f64 {
        let secs = self.elapsed.as_secs_f64();
        if secs > 0.0 {
            self.tokens as f64 / secs
        } else {
            0.0
        }
    }

    /// Доля токенов источника (0..1); 0, если токенов нет.
    pub fn share(&self, source: Source) -> f64 {
        match (self.sources.get(&source), self.tokens) {
            (Some((_, tokens)), total) if total > 0 => *tokens as f64 / total as f64,
            _ => 0.0,
        }
    }
}

/// Токенизировать документы и записать плоский поток `u32` LE.
///
/// Документы короче `min_tokens` токенов отбрасываются: короткие обрывки только
/// разбавляют окно обучения. EOS дописывается после каждого записанного
/// документа, включая последний (тренер режет поток по EOS).
pub fn tokenize_to_file(
    tokenizer: &HfTokenizer,
    docs: &[Doc],
    eos: u32,
    min_tokens: usize,
    path: &Path,
) -> Result<TokenizeReport> {
    let file = std::fs::File::create(path)
        .with_context(|| format!("не создаётся файл токенов {}", path.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    let mut hasher = Sha256::new();
    let mut report = TokenizeReport::default();
    let mut buffer: Vec<u8> = Vec::with_capacity(ENCODE_BATCH * 64);
    let started = Instant::now();

    for (index, chunk) in docs.chunks(ENCODE_BATCH).enumerate() {
        let texts: Vec<&str> = chunk.iter().map(|doc| doc.text.as_str()).collect();
        let encodings = tokenizer.encode_batch(texts, false).map_err(|e| {
            anyhow::anyhow!(
                "токенизация документов {}..{}: {e}",
                index * ENCODE_BATCH,
                index * ENCODE_BATCH + chunk.len()
            )
        })?;
        for (doc, encoding) in chunk.iter().zip(encodings.iter()) {
            let ids = encoding.get_ids();
            // Пустое кодирование и слишком короткий документ — не пишем: иначе
            // в потоке появятся одинокие EOS.
            if ids.is_empty() || ids.len() < min_tokens {
                report.dropped += 1;
                continue;
            }
            buffer.clear();
            for id in ids {
                buffer.extend_from_slice(&id.to_le_bytes());
            }
            buffer.extend_from_slice(&eos.to_le_bytes());
            writer
                .write_all(&buffer)
                .with_context(|| format!("не пишется {}", path.display()))?;
            hasher.update(&buffer);

            report.documents += 1;
            report.tokens += ids.len() + 1;
            let entry = report.sources.entry(doc.source).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += ids.len() + 1;

            if report.documents % PROGRESS_EVERY == 0 {
                tracing::info!(
                    documents = report.documents,
                    tokens = report.tokens,
                    "токенизация"
                );
            }
        }
    }

    writer
        .flush()
        .with_context(|| format!("не сбрасывается буфер {}", path.display()))?;
    drop(writer);
    report.elapsed = started.elapsed();
    report.bytes = (report.tokens as u64) * 4;
    report.sha256 = sha256_of_digest(&hasher.finalize());
    Ok(report)
}

/// Записать токенизатор в `tokenizer.json` и вернуть `sha256` файла.
pub fn save(tokenizer: &HfTokenizer, path: &Path) -> Result<String> {
    tokenizer
        .save(path, false)
        .map_err(|e| anyhow::anyhow!("не пишется токенизатор {}: {e}", path.display()))?;
    super::meta::sha256_file(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::AddedToken;

    /// Тексты фикстуры: без `!`, чтобы проверка «лишних восклицательных знаков»
    /// не зависела от корпуса.
    fn texts() -> Vec<&'static str> {
        vec![
            "первый документ про векторы и матрицы",
            "второй документ про перспективную проекцию",
        ]
    }

    /// Реальные id служебных токенов: EOS занимает 0, а id 1 — **обычный**
    /// токен алфавита (в словаре на 16K это печатный `!`).
    ///
    /// Это ровно тот факт, из-за которого хардкод `pad = 0, eos = 1` (B1) портил
    /// границы документов: `pad` совпадал с разделителем, а разделителем
    /// становился обычный символ.
    #[test]
    fn eos_occupies_id_zero_and_id_one_is_an_ordinary_token() {
        let tokenizer = train(texts().into_iter(), 512).expect("BPE обучается");
        let eos = eos_id(&tokenizer).expect("EOS в словаре");
        assert_eq!(eos, 0, "у byte-level BPE спец-токен идёт первым");
        // Спец-токен при `skip_special_tokens = true` исчезает из текста, обычный
        // токен — нет. Значит id 1 разделителем быть не может: он часть текста.
        assert_eq!(
            tokenizer.decode(&[eos], true).expect("декодирование EOS"),
            "",
            "EOS — служебный токен"
        );
        assert!(
            !tokenizer
                .decode(&[1], true)
                .expect("декодирование id 1")
                .is_empty(),
            "id 1 — обычный токен алфавита, а не служебный разделитель"
        );
        assert!(
            tokenizer
                .id_to_token(1)
                .is_some_and(|t| !t.starts_with('<')),
            "id 1 не спец-токен: {:?}",
            tokenizer.id_to_token(1)
        );
    }

    #[test]
    fn trained_vocabulary_has_no_pad_and_no_free_tail() {
        let tokenizer = train(texts().into_iter(), 512).expect("BPE обучается");
        assert_eq!(pad_id(&tokenizer), None, "паддинг в словаре не заводится");
        // Словарь токенизатора занимает весь embedding модели такого же размера:
        // свободного id для паддинга нет — тренер пойдёт без паддинга.
        let vocab = tokenizer.get_vocab_size(false);
        assert_eq!(
            si_train::data_loader::free_pad_token(0, vocab, vocab),
            None,
            "при словаре во весь embedding паддинга нет"
        );
    }

    #[test]
    fn pad_id_finds_a_marked_padding_token() {
        let mut tokenizer = train(texts().into_iter(), 512).expect("BPE обучается");
        tokenizer
            .add_special_tokens(vec![AddedToken::from("<pad>", true)])
            .expect("спец-токен добавляется");
        let pad = pad_id(&tokenizer);
        assert!(pad.is_some(), "размеченный паддинг обязан находиться");
        assert_ne!(pad, eos_id(&tokenizer).ok(), "и не совпадать с EOS");
    }
}
