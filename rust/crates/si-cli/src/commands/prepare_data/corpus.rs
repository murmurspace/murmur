//! Сбор документов корпуса: `.txt`, `.jsonl` и синтетическая математика.
//!
//! Модуль отвечает ровно за одно: превратить путь к корпусу (каталог или файл)
//! в **упорядоченный** список документов [`Doc`]. Порядок важен: он задаёт
//! порядок токенов в `tokens.bin`, а значит и `sha256` этого файла — повторный
//! запуск должен давать побитово тот же результат.
//!
//! ## Форматы входа
//!
//! | Формат | Как режется на документы | Поля текста |
//! |---|---|---|
//! | `.txt` | пустая строка между абзацами (`\n\n`, `\r\n\r\n`) | — |
//! | `.jsonl` | одна строка файла = один документ | `text`, `content`, `raw_content` |
//!
//! `.jsonl` описан по датасетам HF: там текст лежит в `text` (FineWeb),
//! `content` (OpenWebMath, запасной вариант) или `raw_content` (MC4-подобные
//! выгрузки) — все три принимаются, приоритет в порядке перечисления.
//!
//! ## Почему математика здесь, а не отдельным шагом
//!
//! `--mathgen` добавляет документы **до** обучения токенизатора: BPE строит
//! словарь по тому, что видит, и если математика подмешивается после, символы
//! `∠`, `‖`, `π`, записи матриц и единицы измерения просто не попадают в
//! словарь (или попадают байтовыми обрубками). Формат документа —
//! [`task_to_text`], единый для всего корпуса.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use si_data::mathgen::{MathGenConfig, MathGenerator, MathTask};

/// Поля JSONL, откуда берётся текст (порядок = приоритет).
const JSONL_TEXT_FIELDS: [&str; 3] = ["text", "content", "raw_content"];

/// Маркер BOM: срезается в начале текстового файла.
const BOM: char = '\u{feff}';

/// Источник документа.
///
/// Нужен для отчётности (`meta.json` → доли источников). Порядок вариантов
/// задаёт порядок источников в `meta.json`, поэтому он фиксирован: текст,
/// JSONL, математика.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Source {
    /// Абзацы из `.txt`.
    Text,
    /// Строки из `.jsonl`.
    Jsonl,
    /// Задачи `si_data::mathgen`.
    MathGen,
}

impl Source {
    /// Имя источника для `meta.json` и сводки.
    pub fn name(self) -> &'static str {
        match self {
            Self::Text => "txt",
            Self::Jsonl => "jsonl",
            Self::MathGen => "mathgen",
        }
    }
}

/// Документ корпуса (ещё не токенизированный).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Doc {
    /// Текст документа; непустой, без внешних пробелов.
    pub text: String,
    /// Откуда документ пришёл.
    pub source: Source,
}

/// Собрать документы корпуса: вход + сгенерированная математика.
///
/// `mathgen` — сколько задач добавить (0 — не добавлять), `seed` — корневой
/// seed генератора (детерминизм задач, SPEC §8.5).
pub fn collect(corpus: &Path, mathgen: usize, seed: u64) -> Result<Vec<Doc>> {
    let mut docs = collect_path(corpus)?;
    if mathgen > 0 {
        let generated = mathgen_docs(mathgen, seed)?;
        tracing::info!(
            tasks = generated.len(),
            seed,
            "математические задачи добавлены в корпус"
        );
        docs.extend(generated);
    }
    let (docs, dropped) = drop_garbage(docs);
    if !dropped.is_empty() {
        tracing::warn!(
            dropped = dropped.iter().map(|(_, n)| n).sum::<usize>(),
            "мусорные документы отброшены"
        );
    }
    if docs.is_empty() {
        bail!(
            "корпус {} не дал ни одного документа (ожидаются .txt с абзацами \
             или .jsonl с полем text)",
            corpus.display()
        );
    }
    Ok(docs)
}

/// Отбросить мусорные документы и вернуть счётчики по каждому правилу.
///
/// Правила живут в [`si_data::text_filter`] и не зависят от формата входа —
/// здесь только применение к уже собранным документам и подсчёт того, сколько
/// отброшено по какому правилу (аудит: 0.3–0.6% корпуса, но это ровно те
/// документы, которые ломают BPE).
///
/// Счётчики отсортированы по возрастанию имени правила, чтобы лог был
/// стабильным между запусками.
pub fn drop_garbage(docs: Vec<Doc>) -> (Vec<Doc>, Vec<(&'static str, usize)>) {
    use std::collections::BTreeMap;

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut kept = Vec::with_capacity(docs.len());
    for doc in docs {
        match si_data::text_filter::classify(&doc.text) {
            None => kept.push(doc),
            Some(rule) => *counts.entry(rule.as_str()).or_insert(0) += 1,
        }
    }
    if !counts.is_empty() {
        for (rule, count) in &counts {
            tracing::info!(rule = %rule, documents = count, "отброшено правило фильтра");
        }
    }
    (kept, counts.into_iter().collect())
}

/// Собрать документы по пути: каталог (рекурсивно) или один файл.
pub fn collect_path(path: &Path) -> Result<Vec<Doc>> {
    let meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("не читается корпус {}", path.display()))?;
    if meta.is_dir() {
        let mut docs = Vec::new();
        let mut files = 0usize;
        for file in list_corpus_files(path)? {
            docs.extend(collect_file(&file)?);
            files += 1;
        }
        if files == 0 {
            bail!("в каталоге {} нет файлов .txt/.jsonl", path.display());
        }
        tracing::info!(files, documents = docs.len(), "каталог корпуса прочитан");
        Ok(docs)
    } else {
        collect_file(path)
    }
}

/// Прочитать один файл корпуса, выбрав разбор по расширению.
pub fn collect_file(path: &Path) -> Result<Vec<Doc>> {
    let text = read_text(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let docs: Vec<Doc> = match ext.as_str() {
        "txt" => split_txt(&text)
            .into_iter()
            .map(|text| Doc {
                text,
                source: Source::Text,
            })
            .collect(),
        "jsonl" => parse_jsonl(&text)
            .into_iter()
            .map(|text| Doc {
                text,
                source: Source::Jsonl,
            })
            .collect(),
        other => bail!(
            "{}: формат {other:?} не поддерживается (нужны .txt или .jsonl)",
            path.display()
        ),
    };
    tracing::debug!(
        path = %path.display(),
        documents = docs.len(),
        "файл корпуса прочитан"
    );
    Ok(docs)
}

/// Рекурсивно собрать пути `.txt`/`.jsonl`, отсортированные по возрастанию.
///
/// Сортировка — не косметика: от неё зависит порядок документов, а значит и
/// `sha256` файла токенов при повторном запуске.
pub fn list_corpus_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let entries = std::fs::read_dir(&current)
            .with_context(|| format!("не читается каталог {}", current.display()))?;
        let mut subdirs = Vec::new();
        for entry in entries {
            let entry = entry.with_context(|| format!("сбой обхода {}", current.display()))?;
            let path = entry.path();
            let file_type = entry
                .file_type()
                .with_context(|| format!("не определяется тип {}", path.display()))?;
            if file_type.is_dir() {
                subdirs.push(path);
            } else if file_type.is_file() && is_corpus_file(&path) {
                files.push(path);
            }
        }
        // Обход в глубину со стеком: порядок не важен, итог всё равно
        // сортируется, но подкаталоги пушим отсортированными — так проще
        // отлаживать и не зависит от порядка ФС.
        subdirs.sort();
        stack.extend(subdirs.into_iter().rev());
    }
    files.sort();
    Ok(files)
}

/// Файл считается входным, если расширение `.txt` или `.jsonl`.
fn is_corpus_file(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "txt" | "jsonl"
    )
}

/// Прочитать файл как UTF-8 (невалидные байты заменяются, но это логируется).
fn read_text(path: &Path) -> Result<String> {
    let bytes =
        std::fs::read(path).with_context(|| format!("не читается файл {}", path.display()))?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if text.contains('\u{fffd}') {
        tracing::warn!(
            path = %path.display(),
            "в файле есть невалидный UTF-8: байты заменены на U+FFFD"
        );
    }
    Ok(if text.starts_with(BOM) {
        text.trim_start_matches(BOM).to_string()
    } else {
        text
    })
}

/// Разбить `.txt` на документы по пустым строкам.
///
/// Разделителем считается любая строка из пробельных символов, поэтому
/// `\n\n`, `\r\n\r\n` и абзац, разделённый строкой с пробелами, работают
/// одинаково. Каждый документ обрезается по краям; пустые отбрасываются.
pub fn split_txt(text: &str) -> Vec<String> {
    let mut docs = Vec::new();
    let mut current = String::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            push_doc(&mut docs, &mut current);
        } else {
            if !current.is_empty() {
                current.push('\n');
            }
            current.push_str(line.trim_end());
        }
    }
    push_doc(&mut docs, &mut current);
    docs
}

/// Забрать накопленный документ, если он непустой.
fn push_doc(docs: &mut Vec<String>, current: &mut String) {
    let doc = current.trim();
    if !doc.is_empty() {
        docs.push(doc.to_string());
    }
    current.clear();
}

/// Разобрать `.jsonl`: по документу на строку.
///
/// Битые строки не роняют прогон (датасеты HF регулярно содержат обрезанные
/// хвосты), но их число логируется — молча терять данные нельзя.
pub fn parse_jsonl(text: &str) -> Vec<String> {
    let mut docs = Vec::new();
    let mut broken = 0usize;
    let mut without_text = 0usize;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: serde_json::Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(_) => {
                broken += 1;
                continue;
            }
        };
        match jsonl_text(&value) {
            Some(text) => docs.push(text.to_string()),
            None => without_text += 1,
        }
    }
    if broken > 0 {
        tracing::warn!(
            broken,
            "в .jsonl есть строки, которые не разобрались как JSON"
        );
    }
    if without_text > 0 {
        tracing::warn!(
            without_text,
            fields = ?JSONL_TEXT_FIELDS,
            "в .jsonl есть строки без текстового поля"
        );
    }
    docs
}

/// Достать текст документа из JSON-строки.
fn jsonl_text(value: &serde_json::Value) -> Option<&str> {
    let object = value.as_object()?;
    JSONL_TEXT_FIELDS.iter().find_map(|field| {
        object
            .get(*field)
            .and_then(|text| text.as_str())
            .map(str::trim)
            .filter(|text| !text.is_empty())
    })
}

/// Сгенерировать `count` математических задач и превратить их в документы.
pub fn mathgen_docs(count: usize, seed: u64) -> Result<Vec<Doc>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let cfg = MathGenConfig {
        seed,
        total: count,
        // Объём задаётся прогрессом подготовки данных, а не финальным SPEC
        // §7.2 (300–500K): отладочный прогон на 5 задач должен работать.
        allow_out_of_spec: true,
        ..MathGenConfig::default()
    };
    let mut generator = MathGenerator::new(cfg)
        .with_context(|| format!("генератор математики не создался (total = {count})"))?;
    let tasks = generator
        .generate(count)
        .with_context(|| format!("не сгенерировалось {count} задач"))?;
    Ok(tasks.iter().map(task_doc).collect())
}

/// Документ из математической задачи.
fn task_doc(task: &MathTask) -> Doc {
    Doc {
        text: task_to_text(task),
        source: Source::MathGen,
    }
}

/// Текст документа для [`MathTask`].
///
/// Формат согласован с SFT-шаблоном SPEC §7.2: вопрос, пошаговое решение,
/// ответ с единицами измерения. Ровно эти строки попадают и в BPE-обучение, и
/// в `tokens.bin`, поэтому модель видит ту же разметку, что и при генерации.
pub fn task_to_text(task: &MathTask) -> String {
    let mut out = String::with_capacity(64 + task.solution_steps.len() * 32);
    out.push_str("Question: ");
    out.push_str(task.prompt.trim());
    out.push('\n');
    out.push_str("Solution:");
    for step in &task.solution_steps {
        let step = step.trim();
        if step.is_empty() {
            continue;
        }
        out.push('\n');
        out.push_str(step);
    }
    out.push('\n');
    out.push_str("Answer: ");
    out.push_str(task.answer.trim());
    // Единицы дописываем ТОЛЬКО если их нет в самом ответе. Иначе в корпус
    // уходило «… = 42 cm² [cm^2]», то есть модель училась дублировать единицы
    // и в двух разных нотациях сразу (обнаружено независимым ревью).
    if let Some(units) = task.units.as_deref().map(str::trim)
        && !units.is_empty()
        && !answer_carries_units(task.answer.as_str(), units)
    {
        out.push_str(" [");
        out.push_str(units);
        out.push(']');
    }
    out
}

/// Содержит ли ответ единицы измерения `units` (хотя бы в одной нотации)?
///
/// Генератор пишет единицы и как `cm²`/`m³`, и как `cm^2`/`m^3`, и как `cm2`,
/// поэтому сравнение идёт по нормализованной форме: показатель приводится к
/// обычной цифре (`²`/`^2`/`2` → `2`), пробелы выкидываются.
fn answer_carries_units(answer: &str, units: &str) -> bool {
    fn normalize(text: &str) -> String {
        text.replace('²', "2")
            .replace('³', "3")
            .replace('^', "")
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect()
    }
    let answer = normalize(answer);
    let units = normalize(units);
    !units.is_empty() && answer.contains(&units)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_are_not_duplicated_when_answer_has_them() {
        // Реальный случай из корпуса: ответ уже содержит единицы, раньше
        // дописывалось « [cm^2]» и выходило «42 cm² [cm^2]».
        assert!(answer_carries_units("S = 42 cm²", "cm^2"));
        assert!(answer_carries_units("d ≈ 178.042130 cm", "cm"));
        assert!(answer_carries_units("V = 12 m³", "m^3"));
    }

    #[test]
    fn units_are_appended_when_answer_has_none() {
        assert!(!answer_carries_units("d = sqrt(31699) ≈ 178.04", "cm"));
        assert!(!answer_carries_units("S = 42", "cm^2"));
    }

    #[test]
    fn unit_comparison_ignores_spaces_and_carets() {
        assert!(answer_carries_units("A = 5 c m²", "cm^2"));
        assert!(answer_carries_units("A = 5 cm2", "cm^2"));
    }


    #[test]
    fn txt_splits_on_blank_lines() {
        let text = "первый\nдокумент\n\nвторой\n\n\n  \nтретий\r\n\r\n";
        let docs = split_txt(text);
        assert_eq!(
            docs,
            vec![
                "первый\nдокумент".to_string(),
                "второй".to_string(),
                "третий".to_string()
            ]
        );
    }

    #[test]
    fn txt_keeps_internal_blank_free_lines() {
        let docs = split_txt("a\nb\nc");
        assert_eq!(docs, vec!["a\nb\nc".to_string()]);
    }

    #[test]
    fn jsonl_accepts_all_known_text_fields() {
        let text = concat!(
            r#"{"text":"из text"}"#,
            "\n",
            r#"{"content":"из content"}"#,
            "\n",
            r#"{"raw_content":"из raw_content"}"#,
            "\n",
            r#"{"text":"text важнее content","content":"не брать"}"#,
            "\n",
            r#"{"meta":1}"#,
            "\n",
            "{битая строка",
        );
        let docs = parse_jsonl(text);
        assert_eq!(
            docs,
            vec![
                "из text".to_string(),
                "из content".to_string(),
                "из raw_content".to_string(),
                "text важнее content".to_string()
            ]
        );
    }

    #[test]
    fn jsonl_skips_empty_and_blank_text() {
        let docs = parse_jsonl("{\"text\":\"\"}\n{\"text\":\"   \"}\n\n{\"text\":\"ok\"}");
        assert_eq!(docs, vec!["ok".to_string()]);
    }

    #[test]
    fn mathgen_documents_follow_the_sft_layout() {
        let docs = mathgen_docs(3, 2026).expect("задачи должны генерироваться");
        assert_eq!(docs.len(), 3);
        for doc in &docs {
            assert_eq!(doc.source, Source::MathGen);
            let text = doc.text.as_str();
            assert!(text.starts_with("Question: "), "{text}");
            assert!(text.contains("\nSolution:"), "{text}");
            assert!(text.contains("\nAnswer: "), "{text}");
        }
        // Тот же seed — те же документы (детерминизм корпуса).
        let again = mathgen_docs(3, 2026).expect("задачи должны генерироваться");
        assert_eq!(docs, again);
    }

    #[test]
    fn zero_mathgen_adds_nothing() {
        assert!(mathgen_docs(0, 1).expect("пустая генерация").is_empty());
    }
}
