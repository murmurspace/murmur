//! `prepare-data` — корпус → `tokens.bin` + `tokenizer.json` + `meta.json`.
//!
//! До этой команды пайплайна «корпус → токены» в проекте не было: `si train`
//! читает готовый `tokens.bin` (плоский `u32` LE) и падал, если файла нет.
//! Здесь этот шаг появляется целиком и в одном месте.
//!
//! ## Что создаётся
//!
//! ```text
//! <out>/
//! ├── tokens.bin        плоский поток u32 LE, документы разделены <|endoftext|>
//! ├── tokenizer.json    обученный BPE или копия --tokenizer
//! └── meta.json         документы/токены/словарь/источники/скорость/sha256
//! ```
//!
//! ## Порядок шагов (он важен)
//!
//! 1. **Сбор документов** — [`corpus`]: `.txt` (абзацы), `.jsonl` (`text`,
//!    `content`, `raw_content`), плюс `--mathgen N` задач из `si_data::mathgen`.
//! 2. **Токенизатор** — [`bpe`]: если `--tokenizer` не задан, BPE обучается на
//!    собранном корпусе (включая математику — иначе её символов нет в словаре).
//! 3. **Токенизация** — [`bpe::tokenize_to_file`]: документ → id'ы + EOS, сразу
//!    в файл и в `sha256`.
//! 4. **Метаданные** — [`meta`]: то, по чему потом сверяют размер и контрольную
//!    сумму.
//!
//! ## Границы
//!
//! Команда не обучает модель, не скачивает датасеты и не режет сплиты. Она
//! детерминирована: тот же вход (и тот же `--seed` для `--mathgen`) даёт тот же
//! `sha256` файла токенов, поэтому испорченный прогон видно по `meta.json`.
//!
//! Документы держатся в памяти целиком (список `Doc`): BPE обучается по
//! итератору текстов, но сам корпус уже прочитан. Для корпусов в единицы
//! гигабайт этого достаточно; для десятков гигабайт нужен потоковый вариант
//! (`Tokenizer::train_from_files` по предварительно нарезанным `.txt`) — он
//! вынесен за рамки этой команды, чтобы не плодить второй формат входа.

pub mod bpe;
pub mod corpus;
pub mod meta;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Args;
use tracing::{info, warn};

use super::write_json;
use meta::{DataMeta, FileMeta};

/// Размер словаря BPE по умолчанию (SPEC §9: 16K для прототипа).
pub const DEFAULT_VOCAB: usize = 16_384;

/// Корневой seed генератора математики (`MathGenConfig::default().seed`).
pub const DEFAULT_MATHGEN_SEED: u64 = 2026;

/// Имя файла токенов (формат читает `si_train::data_loader::read_flat_tokens`).
pub const TOKENS_NAME: &str = "tokens.bin";

/// Имя файла токенизатора (формат `si eval --tokenizer`).
pub const TOKENIZER_NAME: &str = "tokenizer.json";

/// Имя файла метаданных.
pub const META_NAME: &str = "meta.json";

/// Аргументы `prepare-data`.
#[derive(Debug, Clone, Args)]
pub struct PrepareDataArgs {
    /// Корпус: каталог (рекурсивно) или файл `.txt` / `.jsonl`.
    #[arg(long)]
    pub corpus: PathBuf,

    /// Каталог артефактов (`tokens.bin`, `tokenizer.json`, `meta.json`).
    #[arg(long)]
    pub out: PathBuf,

    /// Размер словаря BPE (игнорируется, если задан `--tokenizer`).
    #[arg(long, default_value_t = DEFAULT_VOCAB)]
    pub vocab: usize,

    /// Готовый `tokenizer.json`: тогда BPE не обучается, а копируется в `--out`.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,

    /// Отбрасывать документы короче N токенов (0 — не отбрасывать).
    #[arg(long, default_value_t = 0)]
    pub min_tokens: usize,

    /// Сколько математических задач добавить в корпус (`si_data::mathgen`).
    #[arg(long, default_value_t = 0)]
    pub mathgen: usize,

    /// Каталог 3D-сцен от `si gen-data`: QA-пары уйдут в корпус третьим
    /// источником (`Source::Scene`).
    ///
    /// Требует, чтобы сцены были сверены с рендером: без `render_validation.json`
    /// с принятыми сценами команда откажется — метки видимости считаются
    /// аналитически, и без сверки никто не знает, соответствует ли картинка
    /// ответам.
    #[arg(long)]
    pub scenes: Option<std::path::PathBuf>,

    /// Брать QA из сцен, даже если сверки рендера не было.
    ///
    /// Явное признание риска: ответы могут противоречить картинке (окклюзии
    /// считаются аналитически). Нужно только для отладки самого конвейера.
    #[arg(long)]
    pub scenes_allow_unvalidated: bool,

    /// Корневой seed генератора математики (детерминизм `--mathgen`).
    #[arg(long, default_value_t = DEFAULT_MATHGEN_SEED)]
    pub seed: u64,
}

/// Выполнить команду.
pub fn run(args: PrepareDataArgs) -> Result<()> {
    if args.vocab < 2 {
        bail!(
            "--vocab {}: размер словаря должен быть хотя бы 2",
            args.vocab
        );
    }
    if args.tokenizer.is_some() && args.vocab != DEFAULT_VOCAB {
        warn!(
            vocab = args.vocab,
            "--vocab игнорируется: словарь берётся из --tokenizer"
        );
    }

    // 1. Документы корпуса (включая математику — до обучения токенизатора).
    let scene_input = args.scenes.as_ref().map(|dir| corpus::SceneInput {
        dir: dir.clone(),
        require_validated: !args.scenes_allow_unvalidated,
    });
    let docs = corpus::collect(
        &args.corpus,
        args.mathgen,
        args.seed,
        scene_input.as_ref(),
    )?;
    info!(
        corpus = %args.corpus.display(),
        documents = docs.len(),
        mathgen = args.mathgen,
        scenes = args.scenes.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
        "корпус собран"
    );

    if out_inside_corpus(&args.corpus, &args.out) {
        warn!(
            corpus = %args.corpus.display(),
            out = %args.out.display(),
            "каталог данных лежит внутри корпуса: артефакты попадут в обход корпуса"
        );
    }
    std::fs::create_dir_all(&args.out)
        .with_context(|| format!("не создаётся каталог {}", args.out.display()))?;

    // 2. Токенизатор: обучение или загрузка готового.
    let (tokenizer, trained) = match args.tokenizer.as_deref() {
        Some(path) => {
            let tokenizer = bpe::load(path)?;
            info!(tokenizer = %path.display(), "токенизатор загружен, обучение пропущено");
            (tokenizer, false)
        }
        None => {
            info!(vocab = args.vocab, "обучение BPE на корпусе");
            let tokenizer = bpe::train(docs.iter().map(|doc| doc.text.as_str()), args.vocab)?;
            (tokenizer, true)
        }
    };
    let eos = bpe::eos_id(&tokenizer)?;
    // Паддинг не выдумывается: пишем его только если он размечен в самом
    // токенизаторе (обычно его нет — тренер возьмёт свободный id или пойдёт без
    // паддинга; см. `si_train::data_loader::free_pad_token`).
    let pad = bpe::pad_id(&tokenizer);
    let vocab_size = tokenizer.get_vocab_size(false);
    info!(vocab = vocab_size, eos, pad = ?pad, "токенизатор готов");
    if pad.is_none() {
        info!(
            "в словаре нет служебного паддинга: в meta.json уйдёт pad_token = null, \
             паддинг выберет тренер (свободный id) или обойдётся без него"
        );
    }

    let tokenizer_path = args.out.join(TOKENIZER_NAME);
    let tokenizer_meta = install_tokenizer(
        &tokenizer,
        args.tokenizer.as_deref(),
        &tokenizer_path,
        trained,
    )?;

    // 3. Токенизация: документ → id'ы + EOS, потоком в файл.
    let tokens_path = args.out.join(TOKENS_NAME);
    let report = bpe::tokenize_to_file(&tokenizer, &docs, eos, args.min_tokens, &tokens_path)?;
    if report.documents == 0 {
        bail!(
            "после фильтра --min-tokens {} не осталось ни одного документа",
            args.min_tokens
        );
    }
    verify_size(&tokens_path, report.bytes)?;
    info!(
        documents = report.documents,
        tokens = report.tokens,
        dropped = report.dropped,
        tokens_per_second = report.tokens_per_second(),
        "токенизация завершена"
    );

    // 4. Метаданные рядом с токенами.
    let tokens_meta = FileMeta {
        name: TOKENS_NAME.to_string(),
        bytes: report.bytes,
        sha256: report.sha256.clone(),
    };
    let meta = DataMeta::from_report(
        &report,
        &args.corpus,
        vocab_size,
        eos,
        pad,
        args.min_tokens,
        trained,
        tokens_meta,
        tokenizer_meta,
    );
    write_json(&args.out.join(META_NAME), &meta)?;

    print_summary(&report, &meta);
    info!(
        out = %args.out.display(),
        tokens_bin = %tokens_path.display(),
        tokenizer = %tokenizer_path.display(),
        sha256 = %report.sha256,
        "данные подготовлены"
    );
    Ok(())
}

/// Положить `tokenizer.json` в каталог данных: сохранить обученный или скопировать готовый.
fn install_tokenizer(
    tokenizer: &bpe::HfTokenizer,
    source: Option<&Path>,
    target: &Path,
    trained: bool,
) -> Result<FileMeta> {
    let sha256 = if trained {
        bpe::save(tokenizer, target)?
    } else {
        let source = source.expect("источник задан: иначе токенизатор обучался бы здесь");
        // `--tokenizer` может уже указывать внутрь `--out`: тогда копировать
        // файл в себя не нужно (и нельзя).
        let same = matches!(
            (source.canonicalize(), target.canonicalize()),
            (Ok(a), Ok(b)) if a == b
        );
        if same {
            warn!(
                path = %target.display(),
                "токенизатор уже лежит в каталоге данных, копирование не нужно"
            );
        } else {
            std::fs::copy(source, target).with_context(|| {
                format!(
                    "не копируется токенизатор {} -> {}",
                    source.display(),
                    target.display()
                )
            })?;
        }
        meta::sha256_file(target)?
    };
    let bytes = std::fs::metadata(target)
        .with_context(|| format!("не читается размер {}", target.display()))?
        .len();
    Ok(FileMeta {
        name: TOKENIZER_NAME.to_string(),
        bytes,
        sha256,
    })
}

/// Лежит ли каталог данных внутри корпуса.
///
/// Это не ошибка (артефакты не имеют расширений `.txt`/`.jsonl` и при повторном
/// обходе не подхватятся), но почти всегда — недоразумение, о котором лучше
/// сказать вслух.
fn out_inside_corpus(corpus: &Path, out: &Path) -> bool {
    let Ok(corpus) = corpus.canonicalize() else {
        return false;
    };
    if !corpus.is_dir() {
        return false;
    }
    // `out` может ещё не существовать — тогда сравниваем канонический родитель.
    let out = out.canonicalize().or_else(|_| {
        out.parent()
            .map_or_else(|| Ok(PathBuf::new()), Path::canonicalize)
            .map(|parent| parent.join(out.file_name().unwrap_or_default()))
    });
    match out {
        Ok(out) => out.starts_with(&corpus),
        Err(_) => false,
    }
}

/// Проверить, что файл токенов на диске ровно того размера, сколько записали.
fn verify_size(path: &Path, expected: u64) -> Result<()> {
    let actual = std::fs::metadata(path)
        .with_context(|| format!("не читается размер {}", path.display()))?
        .len();
    if actual != expected {
        bail!(
            "{}: записано {actual} байт вместо {expected} — запись прервана",
            path.display()
        );
    }
    Ok(())
}

/// Итоговая строка для человека (то, что читает ночной скрипт).
fn print_summary(report: &bpe::TokenizeReport, meta: &DataMeta) {
    println!(
        "документов {}, токенов {} (≈{:.1} токенов/документ), vocab {}, \
         tokens.bin {:.2} MB, tokenizer.json {:.1} KB",
        report.documents,
        report.tokens,
        report.tokens_per_document(),
        meta.vocab_size,
        mib(report.bytes),
        kib(meta.tokenizer_json.bytes),
    );
    let sources: Vec<String> = meta
        .sources
        .iter()
        .map(|s| {
            format!(
                "{}: {} док., {:.1}%",
                s.source,
                s.documents,
                s.share * 100.0
            )
        })
        .collect();
    println!(
        "источники — {}; sha256 tokens.bin {}",
        if sources.is_empty() {
            "нет".to_string()
        } else {
            sources.join(", ")
        },
        meta.tokens_bin.sha256,
    );
}

/// Байты в MiB (подпись «MB» — как в сводке для человека).
fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Байты в KiB.
fn kib(bytes: u64) -> f64 {
    bytes as f64 / 1024.0
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use si_train::data_loader::read_flat_tokens;

    use super::*;

    /// Счётчик временных каталогов внутри процесса.
    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// Временный каталог, удаляемый при `drop`.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let index = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "si-prepare-data-{}-{index}-{tag}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("временный каталог создаётся");
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Корпус из трёх `.txt`-документов и двух `.jsonl`-документов.
    fn fixture(root: &TempDir) -> PathBuf {
        let corpus = root.join("corpus");
        std::fs::create_dir_all(corpus.join("nested")).expect("каталог корпуса");
        std::fs::write(
            corpus.join("a.txt"),
            "Первый документ про векторы.\n\nВторой документ про матрицы поворота.\n\n\
             Третий документ про перспективную проекцию.\n",
        )
        .expect("txt записан");
        std::fs::write(
            corpus.join("nested/b.jsonl"),
            concat!(
                "{\"text\":\"Документ из поля text про кватернионы.\"}\n",
                "{\"content\":\"Документ из поля content про однородные координаты.\"}\n",
                // Битая строка не должна ронять прогон.
                "{битая строка\n",
            ),
        )
        .expect("jsonl записан");
        corpus
    }

    /// Аргументы теста: маленький словарь, чтобы обучение было быстрым.
    fn args(corpus: PathBuf, out: PathBuf) -> PrepareDataArgs {
        PrepareDataArgs {
            corpus,
            out,
            vocab: 512,
            tokenizer: None,
            min_tokens: 0,
            mathgen: 5,
            seed: DEFAULT_MATHGEN_SEED,
            scenes: None,
            scenes_allow_unvalidated: false,
        }
    }

    fn read_meta(out: &Path) -> DataMeta {
        let bytes = std::fs::read(out.join(META_NAME)).expect("meta.json читается");
        serde_json::from_slice(&bytes).expect("meta.json разбирается")
    }

    #[test]
    fn tokens_bin_is_readable_and_documents_are_eos_separated() {
        let root = TempDir::new("tokens");
        let corpus = fixture(&root);
        let out = root.join("data");
        run(args(corpus, out.clone())).expect("подготовка данных проходит");

        let tokens = read_flat_tokens(&out.join(TOKENS_NAME)).expect("tokens.bin читается");
        assert!(!tokens.is_empty(), "поток токенов непустой");

        // Токенизатор обучен здесь же: EOS достаём из него, а не «знаем» наперёд.
        let tokenizer = bpe::load(&out.join(TOKENIZER_NAME)).expect("tokenizer.json читается");
        let eos = bpe::eos_id(&tokenizer).expect("EOS есть в словаре");

        // 3 txt + 2 jsonl + 5 mathgen = 10 документов, значит 10 EOS.
        let eos_count = tokens.iter().filter(|id| **id == eos).count();
        assert_eq!(eos_count, 10, "по EOS на каждый документ");
        assert_eq!(tokens.last().copied(), Some(eos), "поток кончается EOS");

        // Границы документов: между двумя EOS всегда есть хотя бы один токен.
        let mut run_len = 0usize;
        for id in &tokens {
            if *id == eos {
                assert!(run_len > 0, "пустой документ между EOS");
                run_len = 0;
            } else {
                run_len += 1;
            }
        }
        assert_eq!(run_len, 0, "хвост после последнего EOS пуст");

        let vocab = tokenizer.get_vocab_size(false);
        assert!(vocab <= 512, "словарь не больше запрошенного: {vocab}");
        assert!(vocab > 1, "словарь не вырожден: {vocab}");
    }

    #[test]
    fn meta_matches_the_files_on_disk() {
        let root = TempDir::new("meta");
        let corpus = fixture(&root);
        let out = root.join("data");
        run(args(corpus, out.clone())).expect("подготовка данных проходит");

        let meta = read_meta(&out);
        let tokens_path = out.join(TOKENS_NAME);
        let size = std::fs::metadata(&tokens_path)
            .expect("размер tokens.bin")
            .len();
        let tokens = read_flat_tokens(&tokens_path).expect("tokens.bin читается");

        assert_eq!(meta.format, meta::META_FORMAT);
        assert_eq!(meta.documents, 10, "3 txt + 2 jsonl + 5 mathgen");
        assert_eq!(meta.tokens, tokens.len());
        assert_eq!(meta.tokens_bin.name, TOKENS_NAME);
        assert_eq!(meta.tokens_bin.bytes, size);
        assert_eq!(meta.tokens_bin.bytes, meta.tokens as u64 * 4);
        assert_eq!(
            meta.tokens_bin.sha256,
            meta::sha256_file(&tokens_path).expect("sha256 файла"),
            "sha256 в meta.json — от реального файла"
        );
        assert_eq!(
            meta.tokenizer_json.bytes,
            std::fs::metadata(out.join(TOKENIZER_NAME))
                .expect("размер tokenizer.json")
                .len()
        );

        let tokenizer = bpe::load(&out.join(TOKENIZER_NAME)).expect("tokenizer.json читается");
        assert_eq!(meta.vocab_size, tokenizer.get_vocab_size(false));
        assert_eq!(meta.eos_token, bpe::eos_id(&tokenizer).expect("EOS"));
        // Паддинг пишется честно: у обученного здесь словаря его нет (§B1), и
        // `meta.json` фиксирует это полем `pad_token: null`, а не выдуманным id.
        assert_eq!(meta.pad_token, bpe::pad_id(&tokenizer));
        assert_eq!(meta.pad_token, None, "своя BPE паддинга не заводит");
        assert!(meta.tokenizer_trained, "токенизатор обучен в этом прогоне");

        // Доли источников: все три присутствуют и в сумме дают 1.
        let names: Vec<&str> = meta.sources.iter().map(|s| s.source.as_str()).collect();
        assert_eq!(names, vec!["txt", "jsonl", "mathgen"]);
        let total: f64 = meta.sources.iter().map(|s| s.share).sum();
        assert!((total - 1.0).abs() < 1e-4, "сумма долей = {total}");
        let mathgen = meta
            .sources
            .iter()
            .find(|s| s.source == "mathgen")
            .expect("mathgen в источниках");
        assert_eq!(mathgen.documents, 5);
        assert!(mathgen.tokens > 0);

        // Скорость и токены/документ — величины, а не нули.
        assert!(meta.tokens_per_second > 0.0);
        assert!(meta.tokens_per_document > 1.0);
    }

    #[test]
    fn repeated_run_is_deterministic() {
        let root = TempDir::new("determinism");
        let corpus = fixture(&root);
        let first = root.join("data-1");
        let second = root.join("data-2");
        run(args(corpus.clone(), first.clone())).expect("первый прогон");
        run(args(corpus, second.clone())).expect("второй прогон");

        let meta_first = read_meta(&first);
        let meta_second = read_meta(&second);
        assert_eq!(
            meta_first.tokens_bin.sha256, meta_second.tokens_bin.sha256,
            "тот же корпус — тот же sha256 tokens.bin"
        );
        assert_eq!(meta_first.tokens, meta_second.tokens);
        assert_eq!(meta_first.documents, meta_second.documents);
        // Токенизатор тоже воспроизводим: иначе разъехались бы id'ы.
        assert_eq!(
            meta_first.tokenizer_json.sha256, meta_second.tokenizer_json.sha256,
            "обучение BPE детерминировано"
        );

        let bytes_first = std::fs::read(first.join(TOKENS_NAME)).expect("tokens.bin 1");
        let bytes_second = std::fs::read(second.join(TOKENS_NAME)).expect("tokens.bin 2");
        assert_eq!(bytes_first, bytes_second, "файлы совпадают побайтово");
    }

    #[test]
    fn min_tokens_drops_short_documents() {
        let root = TempDir::new("min-tokens");
        let corpus = root.join("corpus");
        std::fs::create_dir_all(&corpus).expect("каталог корпуса");
        std::fs::write(
            corpus.join("a.txt"),
            // Короткий документ — один символ: даже при словаре 512 это один токен,
            // поэтому порог в 4 токена отбрасывает его гарантированно.
            "а\n\nДокумент подлиннее, из нескольких слов и знаков препинания.\n",
        )
        .expect("txt записан");
        let out = root.join("data");
        let mut args = args(corpus, out.clone());
        // Без математики, чтобы фильтр касался только текстовых документов.
        args.mathgen = 0;
        args.min_tokens = 4;
        run(args).expect("подготовка данных проходит");

        let meta = read_meta(&out);
        assert_eq!(meta.min_tokens, 4);
        assert_eq!(
            meta.documents + meta.dropped_documents,
            2,
            "всего два документа"
        );
        assert_eq!(meta.dropped_documents, 1, "короткий документ отброшен");
        assert_eq!(meta.documents, 1);
    }

    #[test]
    fn provided_tokenizer_is_copied_and_not_retrained() {
        let root = TempDir::new("given-tokenizer");
        let corpus = fixture(&root);

        // Готовый токенизатор берём из первого прогона.
        let first = root.join("data-1");
        let mut first_args = args(corpus.clone(), first.clone());
        first_args.mathgen = 0;
        run(first_args).expect("первый прогон");
        let given = first.join(TOKENIZER_NAME);

        let out = root.join("data-2");
        let mut second_args = args(corpus, out.clone());
        second_args.mathgen = 0;
        second_args.tokenizer = Some(given.clone());
        run(second_args).expect("второй прогон с готовым токенизатором");

        let meta = read_meta(&out);
        assert!(!meta.tokenizer_trained, "обучение не выполнялось");
        assert_eq!(
            meta.tokenizer_json.sha256,
            meta::sha256_file(&given).expect("sha256 готового токенизатора"),
            "готовый токенизатор скопирован как есть"
        );
        assert!(
            !read_flat_tokens(&out.join(TOKENS_NAME))
                .expect("tokens.bin")
                .is_empty()
        );
    }

    #[test]
    fn cli_registers_prepare_data_with_expected_flags() {
        use clap::CommandFactory;

        // `debug_assert` ловит конфликтующие аргументы и битые значения по умолчанию.
        crate::Cli::command().debug_assert();
        let command = crate::Cli::command();
        let sub = command
            .find_subcommand("prepare-data")
            .expect("подкоманда prepare-data зарегистрирована");
        for flag in [
            "corpus",
            "out",
            "vocab",
            "tokenizer",
            "min-tokens",
            "mathgen",
        ] {
            assert!(
                sub.get_arguments().any(|arg| arg.get_long() == Some(flag)),
                "нет флага --{flag}"
            );
        }
        let help = sub.clone().render_long_help().to_string();
        assert!(
            help.contains("tokens.bin"),
            "справка упоминает tokens.bin:\n{help}"
        );
        assert!(
            help.contains("16384"),
            "справка показывает размер словаря по умолчанию:\n{help}"
        );
    }
}
