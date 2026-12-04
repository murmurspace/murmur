//! Команда `train` — обучение SFT по `RunConfig`.
//!
//! ## Откуда берутся данные
//!
//! `--data <dir>` указывает каталог с `tokens.bin` — плоским потоком `u32`
//! little-endian, который готовит `si prepare-data` (корпус → токены,
//! [`super::prepare_data`]); формат читает `si_train::data_loader::read_flat_tokens`.
//! Поток режется на документы по `eos_token`, затем:
//!
//! Служебные id (`eos_token`, `pad_token`) **читаются с диска**
//! ([`read_data_tokens`]): из `meta.json` рядом с `tokens.bin`, а если меты нет —
//! из `tokenizer.json`. Угадывать их нельзя: у byte-level BPE `EOS`
//! (`<|endoftext|>`) занимает id 0, а id 1 — печатный `!`, и прежние константы
//! `eos = 1`, `pad = 0` вставляли между документами настоящий восклицательный
//! знак, а паддинг делали равным разделителю.
//!
//! * валидация собирается **стратифицированно по позиции в потоке**: в неё
//!   идёт каждый `1/EVAL_HOLDOUT_DIVISOR`-й документ по всему потоку (а не
//!   хвост), поэтому в val попадают все источники, а не только последний;
//! * документ, у которого в корпусе есть дословная копия, в валидацию не
//!   попадает: иначе val мерил бы запоминание (см. [`stratified_split`]);
//! * остальное упаковывается в окна `seq_len + 1` (см. `si_train::data_loader`).
//!
//! Мультимодальные батчи (`DocumentAligned` + изображения) в этой команде не
//! собираются: декодирование картинок — `si-data`, и смешивать его с SFT-циклом
//! здесь означало бы протащить декодеры в CLI обучения. Контракт `BatchSpec`
//! уже поддерживает режим; включается он на этапе визуального выравнивания
//! (SPEC §10, этап 2).
//!
//! ## Детерминизм
//!
//! Seed берётся из `TrainConfig::seed`; эпохи и число итераций цикла — функции
//! `(seed, epoch|step)`. Повторный запуск с тем же конфигом и данными даёт тот
//! же порядок батчей, поэтому `--resume` продолжает, а не «начинает заново».

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use si_train::data_loader::{
    BatchSpec, Batcher, Document, PackingMode, free_pad_token, read_flat_tokens,
};
use si_train::trainer::{Trainer, validate_run};
use tracing::{info, warn};

use crate::backend::{self, DeviceKind};
use crate::commands::prepare_data::{META_NAME, TOKENIZER_NAME, bpe, meta::DataMeta};
use crate::commands::{Preset, checkpoint_dir, load_run_config, write_json};

/// Делитель для held-out валидации: вал — каждый `1/100`-й документ потока.
///
/// Доля берётся **по всему потоку**, а не от его хвоста. Хвост потока — это
/// документы последнего по порядку источника (`prepare-data` дописывает
/// математику в конец), поэтому «последние 1%» давали val, целиком состоящий из
/// mathgen: изменения текстового корпуса такой метрикой не видны вообще.
const EVAL_HOLDOUT_DIVISOR: usize = 100;

/// Аргументы `train`.
#[derive(Debug, clap::Args)]
pub struct TrainArgs {
    /// Путь к `RunConfig` в JSON (иначе собирается из `--preset`).
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Пресет модели, если `--config` не задан.
    #[arg(long, value_enum, default_value_t = Preset::Prototype)]
    pub preset: Preset,

    /// Имя запуска (перекрывает `RunConfig::name`).
    #[arg(long)]
    pub name: Option<String>,

    /// Каталог артефактов (перекрывает `RunConfig::out_dir`).
    #[arg(long, default_value = "./runs")]
    pub out_dir: PathBuf,

    /// Каталог с `tokens.bin` (u32 LE).
    #[arg(long)]
    pub data: Option<PathBuf>,

    /// Перекрыть число шагов (`TrainConfig::max_steps`).
    #[arg(long)]
    pub max_steps: Option<usize>,

    /// Только проверить конфигурацию и напечатать план, без инициализации модели.
    #[arg(long)]
    pub dry_run: bool,

    /// Продолжить с последнего чекпоинта в `out_dir/ckpt`.
    #[arg(long)]
    pub resume: bool,

    /// Взять **веса** из чекпоинта другого прогона (warm start), но начать
    /// обучение с шага 0, со свежим оптимизатором и новым расписанием.
    ///
    /// Это не `--resume`: продолжение требует совпадения `cfg_hash`, а смена
    /// корпуса или бюджета шагов его меняет. Здесь переносится только модель;
    /// архитектура обязана совпадать.
    #[arg(long, value_name = "DIR", conflicts_with = "resume")]
    pub init_from: Option<PathBuf>,

    /// Устройство.
    #[arg(long, value_enum, default_value_t = DeviceKind::Cpu)]
    pub device: DeviceKind,
}

/// Выполнить команду.
pub fn run(args: TrainArgs) -> Result<()> {
    let name = args
        .name
        .clone()
        .unwrap_or_else(|| format!("sft-{}", backend::BACKEND_NAME));
    let mut cfg = load_run_config(args.config.as_deref(), args.preset, &name, &args.out_dir)?;
    if let Some(steps) = args.max_steps {
        cfg.train.max_steps = steps;
    }
    validate_run(&cfg).map_err(|e| anyhow!("конфигурация отклонена: {e}"))?;

    if args.dry_run {
        println!("{}", serde_json::to_string_pretty(&cfg)?);
        println!("{}", describe_plan(&cfg));
        return Ok(());
    }

    let data_dir = args.data.ok_or_else(|| {
        anyhow!(
            "--data <dir> обязателен: ожидается <dir>/tokens.bin \
             (плоский поток u32 LE, его пишет `si prepare-data`)"
        )
    })?;
    let tokens_path = data_dir.join("tokens.bin");
    let tokens = read_flat_tokens(&tokens_path).with_context(|| {
        format!(
            "не читается поток токенов {}; формат — u32 little-endian без заголовка",
            tokens_path.display()
        )
    })?;
    if tokens.is_empty() {
        bail!("{}: пустой поток токенов", tokens_path.display());
    }
    // Служебные id берутся из каталога данных, а не из констант: см. модульную
    // документацию (`eos`/`pad` у byte-level BPE совсем не те, что «по гипотезе»).
    let data_tokens = read_data_tokens(&data_dir, cfg.model.vocab_size)?;
    info!(
        eos = data_tokens.eos,
        pad = ?data_tokens.pad,
        tokenizer_vocab = data_tokens.tokenizer_vocab,
        model_vocab = cfg.model.vocab_size,
        "служебные токены данных"
    );
    if data_tokens.pad.is_none() {
        info!(
            "свободного id для паддинга нет: упаковка без паддинга (Concat), \
             маска обнуляет границы документов"
        );
    }
    if let Some(max) = tokens.iter().max().copied()
        && max as usize >= cfg.model.vocab_size
    {
        bail!(
            "{}: максимальный id {max} вне словаря модели ({}): поток подготовлен другим \
             токенизатором",
            tokens_path.display(),
            cfg.model.vocab_size
        );
    }

    let spec = BatchSpec {
        mode: PackingMode::Concat,
        ..BatchSpec::from_train(&cfg.train, data_tokens.eos, data_tokens.pad)
    };
    let docs = documents_from_stream(&tokens, spec.eos_token);
    let holdout = stratified_split(docs, EVAL_HOLDOUT_DIVISOR)?;
    info!(
        train_docs = holdout.train.len(),
        eval_docs = holdout.eval.len(),
        tokens = tokens.len(),
        candidates = holdout.candidates,
        duplicates_skipped = holdout.duplicates_skipped,
        "корпус прочитан"
    );
    // Состав валидации печатается всегда, до обучения: иначе «улучшилось» нечем
    // проверить. Источник в потоке не помечен (`tokens.bin` — плоский поток
    // токенов), поэтому состав оценивается по длинам документов, и об этом
    // сказано явно.
    println!("{}", holdout.describe());
    if holdout.eval.is_empty() {
        bail!(
            "в валидацию не попал ни один документ: в корпусе {} документов, у всех \
             есть дословная копия — валидация мерила бы запоминание. Нужен корпус \
             с уникальными документами",
            holdout.train.len()
        );
    }
    let (train_docs, eval_docs) = (holdout.train, holdout.eval);

    // Обучение требует autodiff-контекста на устройстве (в 0.22 это свойство
    // рантайм-устройства, а не отдельный тип бэкенда).
    let device = backend::train_device(args.device)?;
    let seed = cfg.train.seed;

    let mut train_batcher = Batcher::new(spec.clone(), train_docs.to_vec(), seed, device.clone())
        .map_err(|e| anyhow!("тренер: {e}"))?;
    let eval_spec = BatchSpec {
        batch: cfg.train.micro_batch,
        ..spec
    };
    let mut eval_batcher = Batcher::new(eval_spec, eval_docs.to_vec(), seed, device.clone())
        .map_err(|e| anyhow!("валидация: {e}"))?;

    let mut trainer = Trainer::new(cfg.clone(), device.clone())
        .map_err(|e| anyhow!("не удалось создать тренер: {e}"))?;
    trainer.set_checkpoint_dir(checkpoint_dir(&cfg));

    if args.resume {
        match trainer
            .resume_from_latest()
            .map_err(|e| anyhow!("resume: {e}"))?
        {
            Some(meta) => {
                info!(
                    step = meta.step,
                    tokens_seen = meta.tokens_seen,
                    "продолжаем с чекпоинта"
                );
                // Провайдер создан ДО resume и стоит на нулевом окне: без seek
                // продолжение пошло бы по другим данным (порядок документов в
                // эпохе зависит от эпохи, а курсор — от числа выданных окон).
                match meta.position() {
                    Some(position) => {
                        train_batcher
                            .seek(position.epoch, position.cursor)
                            .map_err(|e| anyhow!("resume: восстановление позиции данных: {e}"))?;
                        info!(
                            epoch = position.epoch,
                            cursor = position.cursor,
                            "позиция потока данных восстановлена — окна после рестарта совпадут с прямым прогоном"
                        );
                    }
                    None => warn!(
                        step = meta.step,
                        "в чекпоинте нет позиции потока данных (старый формат): поток начнётся с эпохи 0 и нулевого окна — окна после рестарта НЕ совпадут с прямым прогоном"
                    ),
                }
            }
            None => info!("чекпоинтов нет — обучение с нуля"),
        }
    }

    if let Some(dir) = args.init_from.as_deref() {
        let meta = trainer
            .warm_start_from(dir)
            .map_err(|e| anyhow!("warm start из {}: {e}", dir.display()))?;
        info!(
            from_step = meta.step,
            from_cfg = %meta.cfg_hash,
            "warm start: веса взяты из чужого прогона, шаг и оптимизатор — с нуля"
        );
    }

    let summary = trainer
        .run(&mut train_batcher, Some(&mut eval_batcher))
        .map_err(|e| anyhow!("обучение прервано: {e}"))?;

    let summary_path = Path::new(&cfg.out_dir).join("summary.json");
    write_json(&summary_path, &summary)?;
    write_json(&Path::new(&cfg.out_dir).join("config.json"), &cfg)?;
    // История шагов НЕ переписывается здесь: тренер ведёт её журналом
    // (`history.json`, JSON-lines) и дописывает каждую запись сразу после шага.
    // Прежний `write_json(history(), ...)` в конце прогона и был дефектом: после
    // `--resume` в памяти были только шаги нового сеанса, и файл ими
    // перезаписывался (шаги 0–59 теряли шаги, в `runs/night1b` история
    // начиналась с шага 2545). Теперь файл после resume продолжается.
    match trainer.history_path() {
        Some(path) => info!(
            path = %path.display(),
            records = trainer.history_records(),
            "история шагов дописана (журнал append-only)"
        ),
        None => warn!(
            "история шагов не велась: файл был недоступен при старте тренера \
             (см. WARN выше)"
        ),
    }

    println!(
        "шагов: {} | токенов: {} | loss: {:.4} | best val ppl: {} | {:.1} мин",
        summary.steps,
        summary.tokens_seen,
        summary.last_loss,
        summary
            .best_eval_ppl
            .map(|p| format!("{p:.3}"))
            .unwrap_or_else(|| "—".to_string()),
        summary.wall_ms as f64 / 60_000.0
    );
    info!(path = %summary_path.display(), "обучение завершено");
    Ok(())
}

/// Человекочитаемый план запуска (для `--dry-run`).
fn describe_plan(cfg: &si_core::config::RunConfig) -> String {
    let t = &cfg.train;
    format!(
        "backend={backend}\n \
         model: d_model={d}, layers={l}, vocab={v}, seq={s}, loop={loop_},\n \
         train: steps={steps}, tokens/step={tps}, grad_accum={ga}, lr={lr}, warmup={wu}, recompute={rc:?}\n \
         budget: tokens={tb} → шагов={steps}",
        backend = backend::BACKEND_NAME,
        d = cfg.model.d_model,
        l = cfg.model.n_layers,
        v = cfg.model.vocab_size,
        s = cfg.model.max_seq_len,
        loop_ = cfg.model.rec.enabled,
        steps = t.steps_from_budget(),
        tps = t.tokens_per_step(),
        ga = t.grad_accum,
        lr = t.lr,
        wu = t.warmup_steps,
        rc = t.recompute,
        tb = t.tokens_budget,
    )
}

/// Служебные id каталога данных.
///
/// `eos` — разделитель документов в `tokens.bin`; `pad` — токен паддинга, если
/// свободный id в словаре модели есть (иначе `None`: упаковка без паддинга).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DataTokens {
    /// Id конца документа.
    eos: u32,
    /// Id паддинга (`None` — свободного id нет).
    pad: Option<u32>,
    /// Размер словаря токенизатора (для лога и выбора паддинга).
    tokenizer_vocab: usize,
}

/// Прочитать служебные id из каталога данных.
///
/// Источник истины — `meta.json`, который пишет `si prepare-data`
/// (`eos_token`, `pad_token`). Если меты нет (старый каталог), id'ы берутся из
/// `tokenizer.json` рядом: `eos` — по имени спец-токена, размер словаря — из
/// самого токенизатора.
///
/// Паддинг выбирается по правилу «свободный id вне словаря токенизатора»
/// ([`free_pad_token`]): осмысленный символ под паддинг не годится, а
/// совпадение с `eos` запрещено. Если запаса в embedding'е нет (словарь
/// токенизатора занимает его целиком), паддинга не будет вовсе — это штатный
/// режим, а не деградация.
fn read_data_tokens(data_dir: &Path, model_vocab: usize) -> Result<DataTokens> {
    let meta_path = data_dir.join(META_NAME);
    let tokenizer_path = data_dir.join(TOKENIZER_NAME);

    let meta = match std::fs::read(&meta_path) {
        Ok(bytes) => Some(serde_json::from_slice::<DataMeta>(&bytes).with_context(|| {
            format!(
                "невалидный {}: ожидается метаданные `si prepare-data`",
                meta_path.display()
            )
        })?),
        // Мету мог никто не положить (в старых каталогах её нет) — это не ошибка.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return Err(anyhow!("не читается {}: {e}", meta_path.display()));
        }
    };
    let tokenizer = if tokenizer_path.exists() {
        Some(bpe::load(&tokenizer_path)?)
    } else {
        None
    };

    let (eos, tokenizer_vocab) = match (&meta, &tokenizer) {
        (Some(meta), Some(tokenizer)) => {
            // Мета и токенизатор обязаны согласоваться: рассинхронизация
            // означала бы, что `tokens.bin` нарезан не тем словарём.
            let from_tokenizer = bpe::eos_id(tokenizer)?;
            if from_tokenizer != meta.eos_token {
                warn!(
                    meta = meta.eos_token,
                    tokenizer = from_tokenizer,
                    path = %meta_path.display(),
                    "id EOS в meta.json и в tokenizer.json расходятся: берём значение из meta.json"
                );
            }
            (meta.eos_token, tokenizer.get_vocab_size(false))
        }
        (Some(meta), None) => (meta.eos_token, meta.vocab_size),
        (None, Some(tokenizer)) => (bpe::eos_id(tokenizer)?, tokenizer.get_vocab_size(false)),
        (None, None) => bail!(
            "в {} нет ни {META_NAME}, ни {TOKENIZER_NAME}: id EOS и паддинга взять неоткуда. \
             Угадывать их нельзя — у byte-level BPE id 1 это печатный `!`",
            data_dir.display()
        ),
    };
    if eos as usize >= model_vocab {
        bail!(
            "EOS id {eos} вне словаря модели ({model_vocab}): данные подготовлены другим \
             токенизатором"
        );
    }

    let pad = match meta.and_then(|m| m.pad_token) {
        Some(pad) if pad as usize >= model_vocab => {
            warn!(
                pad,
                model_vocab, "pad_token из meta.json вне словаря модели: игнорируем"
            );
            free_pad_token(eos, tokenizer_vocab, model_vocab)
        }
        Some(pad) if pad == eos => {
            warn!(
                pad,
                "pad_token из meta.json совпал с EOS: паддинг делает границу документов                  неотличимой от конца окна, игнорируем"
            );
            free_pad_token(eos, tokenizer_vocab, model_vocab)
        }
        Some(pad) => Some(pad),
        None => free_pad_token(eos, tokenizer_vocab, model_vocab),
    };
    Ok(DataTokens {
        eos,
        pad,
        tokenizer_vocab,
    })
}

/// Разбить поток токенов на документы по `eos`.
///
/// Документы нужны не «для красоты»: упаковка склеивает их через EOS, и без
/// границ модель училась бы продолжать текст сквозь границу документа.
pub(crate) fn documents_from_stream(tokens: &[u32], eos: u32) -> Vec<Document> {
    let mut docs = Vec::new();
    let mut current: Vec<u32> = Vec::new();
    for token in tokens {
        if *token == eos {
            if !current.is_empty() {
                docs.push(Document::text(std::mem::take(&mut current)));
            }
        } else {
            current.push(*token);
        }
    }
    if !current.is_empty() {
        docs.push(Document::text(current));
    }
    docs
}

/// Итог разбиения потока на обучение и валидацию.
#[derive(Debug)]
pub(crate) struct Holdout {
    /// Документы обучения (в порядке потока).
    pub train: Vec<Document>,
    /// Документы валидации (в порядке потока).
    pub eval: Vec<Document>,
    /// Сколько документов было кандидатами в валидацию.
    pub candidates: usize,
    /// Кандидатов отброшено: у их содержимого есть дословная копия в корпусе.
    pub duplicates_skipped: usize,
}

impl Holdout {
    /// Строка(и) отчёта о составе валидации.
    ///
    /// Источник документа в `tokens.bin` **не помечен** (это плоский поток
    /// токенов, а `meta.json` знает только суммарные доли). Поэтому состав
    /// оценивается по длинам документов — этого достаточно, чтобы увидеть
    /// деградацию «валидация из одного источника», но недостаточно для
    /// раздельного ppl. О чём и сказано в тексте.
    pub fn describe(&self) -> String {
        let total = self.train.len() + self.eval.len();
        if self.eval.is_empty() {
            return format!(
                "валидация: 0 док. из {total} — все кандидаты ({}) оказались дословными \
                 копиями документов обучения\n  ВНИМАНИЕ: источник документа в потоке не \
                 помечен, раздельный ppl по источникам невозможен",
                self.candidates
            );
        }
        let lengths: Vec<usize> = self.eval.iter().map(|doc| doc.tokens.len()).collect();
        let mean = lengths.iter().sum::<usize>() as f64 / lengths.len() as f64;
        let min = lengths.iter().copied().min().unwrap_or(0);
        let max = lengths.iter().copied().max().unwrap_or(0);
        // Грубая оценка состава: короткие документы — синтетические задачи,
        // длинные — текст корпуса. Это косвенная оценка, а не метка.
        let bucket = |lo: usize, hi: usize| {
            lengths
                .iter()
                .filter(|len| **len >= lo && **len <= hi)
                .count()
        };
        let mut out = format!(
            "валидация: {} док. из {total} ({:.2}%), средняя длина {:.0} ток. (min {min}, max {max})\n  \
             длины в val: <=64: {}, 65..256: {}, 257..1024: {}, >1024: {}",
            self.eval.len(),
            self.eval.len() as f64 / total.max(1) as f64 * 100.0,
            mean,
            bucket(0, 64),
            bucket(65, 256),
            bucket(257, 1024),
            bucket(1025, usize::MAX),
        );
        if self.duplicates_skipped > 0 {
            out.push_str(&format!(
                "\n  исключено дублей: {} из {} кандидатов (дословная копия уже есть в корпусе)",
                self.duplicates_skipped, self.candidates
            ));
        }
        out.push_str(
            "\n  ВНИМАНИЕ: источник документа в потоке не помечен — раздельный ppl по \
             источникам посчитать нельзя, состав выше оценён по длинам",
        );
        out
    }
}

/// Разбить поток на обучение и валидацию: стратифицированно по позиции.
///
/// Правила:
///
/// 1. **По всему потоку, а не по хвосту.** В валидацию идут середины
///    `max(1, len / divisor)` равных отрезков потока. При потоке «33 866
///    текстовых документов, затем mathgen» хвостовой разрез давал val, целиком
///    состоящий из mathgen; размазанная выборка даёт оба источника.
/// 2. **Только уникальные по содержимому.** Кандидат, у которого в корпусе есть
///    дословная копия (совпадение токенов), остаётся в обучении: иначе val-документ
///    присутствовал бы в train и метрика мерила бы запоминание. Правило строгое —
///    копия не берётся, даже если она тоже кандидат, поэтому в val не может
///    оказаться пары одинаковых документов.
pub(crate) fn stratified_split(docs: Vec<Document>, divisor: usize) -> Result<Holdout> {
    if docs.is_empty() {
        bail!("поток не дал ни одного документа");
    }
    let divisor = divisor.max(1);
    // Хеш содержимого каждого документа (по токенам) и число его копий в корпусе.
    let hashes: Vec<u64> = docs.iter().map(|doc| tokens_hash(&doc.tokens)).collect();
    let mut copies: HashMap<u64, usize> = HashMap::with_capacity(docs.len());
    for hash in &hashes {
        *copies.entry(*hash).or_insert(0) += 1;
    }

    let candidates = (docs.len() / divisor).max(1).min(docs.len());
    let mut eval_flags = vec![false; docs.len()];
    let mut duplicates_skipped = 0usize;
    for bucket in 0..candidates {
        // Середина `bucket`-го отрезка: выборка размазана по всему потоку и не
        // смещена ни в начало (первый источник), ни в конец (последний).
        let index = (2 * bucket + 1) * docs.len() / (2 * candidates);
        if copies.get(&hashes[index]).copied().unwrap_or(0) == 1 {
            eval_flags[index] = true;
        } else {
            duplicates_skipped += 1;
        }
    }

    let mut train = Vec::with_capacity(docs.len());
    let mut eval = Vec::new();
    for (index, doc) in docs.into_iter().enumerate() {
        if eval_flags[index] {
            eval.push(doc);
        } else {
            train.push(doc);
        }
    }
    if train.is_empty() && !eval.is_empty() {
        bail!(
            "корпус вырожден: {} документов, все ушли в валидацию — обучать не на чем",
            eval.len()
        );
    }
    Ok(Holdout {
        train,
        eval,
        candidates,
        duplicates_skipped,
    })
}

/// Хеш содержимого документа по его токенам (FNV-1a, `u64`).
///
/// Нужен, чтобы отличить «другой документ» от «дословной копии»: у тренера нет
/// текста, есть только id'ы. Реализация своя, а не `DefaultHasher`, чтобы состав
/// валидации не менялся от версии компилятора.
fn tokens_hash(tokens: &[u32]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash ^ (tokens.len() as u64).wrapping_mul(FNV_PRIME)
}

#[cfg(test)]
mod tests {
    use std::path::{Path as StdPath, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use si_core::config::TrainConfig;
    use si_train::data_loader::pack_documents;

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
            let path = std::env::temp_dir()
                .join(format!("si-train-cmd-{}-{index}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("временный каталог создаётся");
            Self { path }
        }

        fn dir(&self) -> &StdPath {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Метаданные каталога данных в формате `si prepare-data`
    /// (с `pad_token`, как в новой схеме).
    fn write_meta(dir: &StdPath, eos: u32, pad: Option<u32>, vocab: usize) {
        let meta = DataMeta {
            format: crate::commands::prepare_data::meta::META_FORMAT,
            producer: "si prepare-data test".to_string(),
            corpus: "test".to_string(),
            documents: 2,
            tokens: 8,
            tokens_per_document: 4.0,
            vocab_size: vocab,
            eos_token: eos,
            pad_token: pad,
            min_tokens: 0,
            dropped_documents: 0,
            sources: Vec::new(),
            tokens_bin: crate::commands::prepare_data::meta::FileMeta {
                name: "tokens.bin".to_string(),
                bytes: 32,
                sha256: "00".to_string(),
            },
            tokenizer_json: crate::commands::prepare_data::meta::FileMeta {
                name: "tokenizer.json".to_string(),
                bytes: 1,
                sha256: "00".to_string(),
            },
            tokenizer_trained: true,
            tokens_per_second: 1.0,
            elapsed_seconds: 1.0,
        };
        let bytes = serde_json::to_vec_pretty(&meta).expect("мета сериализуется");
        std::fs::write(dir.join(META_NAME), bytes).expect("meta.json записан");
    }

    /// Метаданные **старого** формата: поля `pad_token` ещё нет.
    fn write_old_meta(dir: &StdPath, eos: u32, vocab: usize) {
        let json = format!(
            r#"{{
  "format": 1,
  "producer": "si prepare-data 0.1.0",
  "corpus": "../data/corpus",
  "documents": 265643,
  "tokens": 87403349,
  "tokens_per_document": 329.026,
  "vocab_size": {vocab},
  "eos_token": {eos},
  "min_tokens": 50,
  "dropped_documents": 18232,
  "sources": [],
  "tokens_bin": {{"name": "tokens.bin", "bytes": 349613396, "sha256": "00"}},
  "tokenizer_json": {{"name": "tokenizer.json", "bytes": 474297, "sha256": "00"}},
  "tokenizer_trained": true,
  "tokens_per_second": 4721772.4,
  "elapsed_seconds": 18.511
}}"#
        );
        std::fs::write(dir.join(META_NAME), json).expect("старая meta.json записана");
    }

    #[test]
    fn meta_json_supplies_eos_and_says_there_is_no_pad() {
        let root = TempDir::new("meta-eos");
        // Реальная ситуация ночей #1/#2: eos = 0, словарь занимает весь embedding.
        write_meta(root.dir(), 0, None, 16_384);
        let tokens = read_data_tokens(root.dir(), 16_384).expect("токены читаются");
        assert_eq!(tokens.eos, 0, "EOS берётся из meta.json, а не из константы");
        assert_eq!(tokens.pad, None, "свободного id в словаре модели нет");
        assert_eq!(tokens.tokenizer_vocab, 16_384);
    }

    #[test]
    fn old_meta_without_pad_token_is_read_without_panic() {
        let root = TempDir::new("old-meta");
        write_old_meta(root.dir(), 0, 16_384);
        let tokens = read_data_tokens(root.dir(), 16_384).expect("старая мета читается");
        assert_eq!(tokens.eos, 0);
        assert_eq!(tokens.pad, None, "хвоста embedding'а нет — паддинга нет");

        // А если в embedding'е есть запас — паддинг берётся из свободного id.
        let with_tail = read_data_tokens(root.dir(), 16_400).expect("старая мета читается");
        assert_eq!(
            with_tail.pad,
            Some(16_384),
            "первый свободный id за словарём токенизатора"
        );
    }

    #[test]
    fn pad_equal_to_eos_from_meta_is_rejected() {
        let root = TempDir::new("pad-eq-eos");
        write_meta(root.dir(), 0, Some(0), 16_384);
        let tokens = read_data_tokens(root.dir(), 16_400).expect("мета читается");
        assert_eq!(tokens.eos, 0);
        assert_eq!(
            tokens.pad,
            Some(16_384),
            "паддинг, совпавший с EOS, заменяется свободным id"
        );
    }

    #[test]
    fn missing_both_meta_and_tokenizer_is_an_error() {
        let root = TempDir::new("no-files");
        let err = read_data_tokens(root.dir(), 16_384)
            .err()
            .map(|e| e.to_string());
        assert!(
            err.as_deref().is_some_and(|m| m.contains(META_NAME)),
            "ошибка обязана объяснять, что нет ни меты, ни токенизатора: {err:?}"
        );
    }

    /// B1 сквозным образом: настоящий byte-level BPE, поток с EOS из меты,
    /// упаковка тренера → в декодированном тексте нет ни одного лишнего `!`.
    #[test]
    fn packed_stream_decodes_without_extra_exclamation_marks() {
        let root = TempDir::new("decode");
        let texts = [
            "первый документ про векторы и матрицы",
            "второй документ про проекции",
        ];
        let tokenizer = bpe::train(texts.iter().copied(), 512).expect("BPE обучается");
        let eos = bpe::eos_id(&tokenizer).expect("EOS в словаре");
        let vocab = tokenizer.get_vocab_size(false);

        // Поток документов через EOS — ровно как пишет `prepare-data`.
        let mut stream: Vec<u32> = Vec::new();
        for text in texts {
            let ids = tokenizer
                .encode(text, false)
                .expect("кодирование")
                .get_ids()
                .to_vec();
            stream.extend_from_slice(&ids);
            stream.push(eos);
        }
        let bytes: Vec<u8> = stream.iter().flat_map(|id| id.to_le_bytes()).collect();
        std::fs::write(root.dir().join("tokens.bin"), bytes).expect("tokens.bin записан");
        // Старая мета (без pad) — проверяется и путь backward compatibility.
        write_old_meta(root.dir(), eos, vocab);

        let data = read_data_tokens(root.dir(), vocab).expect("токены данных");
        assert_eq!(data.eos, eos, "id EOS — из меты/токенизатора");
        assert_eq!(data.pad, None);

        // До упаковки: текст декодируется без восклицательных знаков.
        let before = tokenizer
            .decode(&stream, true)
            .expect("декодирование потока");
        assert!(
            !before.contains('!'),
            "исходный поток уже содержит `!`: {before:?}"
        );

        let docs = documents_from_stream(&stream, data.eos);
        assert_eq!(docs.len(), 2, "два документа");
        let spec = BatchSpec::from_train(
            &TrainConfig {
                seq_len: 8,
                ..TrainConfig::default()
            },
            data.eos,
            data.pad,
        );
        let samples = pack_documents(&docs, &spec, 3, 0).expect("упаковка");
        assert!(samples.len() >= 2, "окон должно быть хотя бы два");

        let mut packed: Vec<u32> = Vec::new();
        for sample in &samples {
            packed.extend_from_slice(&sample.tokens[..spec.seq_len]);
            assert!(
                sample.tokens.iter().filter(|t| **t == data.eos).count() <= 1,
                "в одном окне не больше одной границы документа: {:?}",
                sample.tokens
            );
        }
        let after = tokenizer
            .decode(&packed, true)
            .expect("декодирование упакованных окон");
        assert!(
            !after.contains('!'),
            "упаковка вставила `!` между документами: {after:?}"
        );
        // Разделители в упакованном потоке обязаны остаться: иначе границы
        // документов не размечены (прежний фикс их просто не видел).
        let separators = packed.iter().filter(|t| **t == data.eos).count();
        assert!(separators >= 1, "границы документов потеряны: {packed:?}");
        assert!(
            sample_mask_has_zero_at_boundary(&samples, data.eos),
            "маска обязана обнулять позиции на границе документа"
        );
    }

    /// Есть ли в окнах позиция «вход = EOS» с нулевой маской.
    fn sample_mask_has_zero_at_boundary(
        samples: &[si_train::data_loader::PackedSample],
        eos: u32,
    ) -> bool {
        samples.iter().any(|sample| {
            sample
                .tokens
                .iter()
                .enumerate()
                .any(|(j, t)| *t == eos && j < sample.mask.len() && sample.mask[j] == 0.0)
        })
    }

    /// Реальные каталоги данных проекта (`runs/*/data`) обязаны читаться: их
    /// `meta.json` записан до появления `pad_token` — это и есть проверка
    /// backward compatibility на настоящем файле, а не только на фикстуре.
    /// Если каталогов рядом нет (сборка в другом окружении) — тест пропускается.
    #[test]
    fn real_run_meta_without_pad_token_is_readable_when_present() {
        let candidates = ["../../../runs/night1/data", "../../runs/night1/data"];
        let Some(dir) = candidates
            .iter()
            .map(StdPath::new)
            .find(|dir| dir.join(META_NAME).exists())
        else {
            return;
        };
        let tokens = read_data_tokens(dir, 16_384).expect("реальная мета читается");
        assert_eq!(tokens.eos, 0, "в runs/*/data/meta.json eos_token = 0");
        assert_eq!(
            tokens.pad, None,
            "словарь занимает весь embedding (16384) — свободного id нет"
        );
        assert_eq!(tokens.tokenizer_vocab, 16_384);
    }

    #[test]
    fn stream_splits_into_documents() {
        let tokens = vec![10, 11, 1, 20, 21, 22, 1, 1, 30, 1];
        let docs = documents_from_stream(&tokens, 1);
        assert_eq!(docs.len(), 3);
        assert_eq!(docs[0].tokens, vec![10, 11]);
        assert_eq!(docs[1].tokens, vec![20, 21, 22]);
        assert_eq!(docs[2].tokens, vec![30]);
    }

    #[test]
    fn empty_stream_yields_no_documents() {
        assert!(documents_from_stream(&[1, 1, 1], 1).is_empty());
    }

    /// Кусок потока из двух «источников»: 300 коротких документов (как задачи
    /// mathgen) и 300 длинных (как текст корпуса), без дублей.
    fn two_source_stream(eos: u32) -> Vec<u32> {
        let mut stream = Vec::new();
        for i in 0..300u32 {
            stream.extend((0..20).map(|j| i * 100 + j + 1));
            stream.push(eos);
        }
        for i in 0..300u32 {
            stream.extend((0..500).map(|j| 900_000 + i * 1000 + j));
            stream.push(eos);
        }
        stream
    }

    /// Главный тест фикса: val обязан содержать документы **обоих** источников.
    ///
    /// До фикса holdout был последними `1%` потока, а последний источник —
    /// mathgen, поэтому в валидации не было ни одного текстового документа.
    #[test]
    fn val_contains_documents_of_every_source_not_only_the_tail() {
        let stream = two_source_stream(0);
        let docs = documents_from_stream(&stream, 0);
        assert_eq!(docs.len(), 600, "300 коротких + 300 длинных");

        let holdout =
            stratified_split(docs, EVAL_HOLDOUT_DIVISOR).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(holdout.candidates, 6, "1% от 600 документов");
        assert_eq!(holdout.eval.len(), 6, "все кандидаты уникальны — все в val");
        assert_eq!(holdout.duplicates_skipped, 0);
        assert_eq!(holdout.train.len(), 594);

        let short = holdout
            .eval
            .iter()
            .filter(|doc| doc.tokens.len() <= 64)
            .count();
        let long = holdout
            .eval
            .iter()
            .filter(|doc| doc.tokens.len() > 256)
            .count();
        assert_eq!(
            (short, long),
            (3, 3),
            "валидация обязана взять документы из начала потока (короткие) и из конца \
             (длинные): длины {:?}",
            holdout
                .eval
                .iter()
                .map(|d| d.tokens.len())
                .collect::<Vec<_>>()
        );

        // Ни один val-документ не повторяет документ обучения.
        let train: std::collections::HashSet<u64> = holdout
            .train
            .iter()
            .map(|d| tokens_hash(&d.tokens))
            .collect();
        for doc in &holdout.eval {
            assert!(
                !train.contains(&tokens_hash(&doc.tokens)),
                "val-документ присутствует в обучении дословно: {:?}",
                &doc.tokens[..doc.tokens.len().min(4)]
            );
        }
        // И отчёт говорит, что источник в потоке не помечен.
        let report = holdout.describe();
        assert!(report.contains("не помечен"), "{report}");
        assert!(report.contains("<=64: 3"), "{report}");
        assert!(report.contains("257..1024: 3"), "{report}");
    }

    /// Точный дубль документа обучения в валидацию не попадает.
    #[test]
    fn duplicate_of_a_train_document_is_excluded_from_val() {
        // 400 уникальных документов и дословные копии первых 150. Кандидаты при
        // divisor = 100 и 550 документах — 5 штук: 55, 165, 275, 385, 495.
        let mut docs: Vec<Document> = (0..400u32)
            .map(|i| Document::text((0..10).map(|j| i * 1000 + j + 1).collect()))
            .collect();
        for i in 0..150u32 {
            docs.push(Document::text((0..10).map(|j| i * 1000 + j + 1).collect()));
        }
        let total = docs.len();
        let holdout =
            stratified_split(docs, EVAL_HOLDOUT_DIVISOR).unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(holdout.train.len() + holdout.eval.len(), total);
        assert_eq!(holdout.candidates, 5);
        assert_eq!(
            holdout.duplicates_skipped,
            2,
            "кандидаты 55 и 495 — дословные копии: {}",
            holdout.describe()
        );
        assert_eq!(holdout.eval.len(), 3, "остальные кандидаты уникальны");

        let train: std::collections::HashSet<u64> = holdout
            .train
            .iter()
            .map(|d| tokens_hash(&d.tokens))
            .collect();
        for doc in &holdout.eval {
            assert!(
                !train.contains(&tokens_hash(&doc.tokens)),
                "дословный дубль попал в val"
            );
        }
        let eval_unique: std::collections::HashSet<u64> = holdout
            .eval
            .iter()
            .map(|d| tokens_hash(&d.tokens))
            .collect();
        assert_eq!(eval_unique.len(), holdout.eval.len(), "в val нет дублей");
    }

    /// Вырожденный корпус (все документы — копии одного) не даёт валидации, и
    /// `run` падает с объяснением, а не учится «на запоминание».
    #[test]
    fn corpus_of_pure_duplicates_yields_no_val() {
        let docs: Vec<Document> = (0..20).map(|_| Document::text(vec![1, 2, 3, 4])).collect();
        let holdout = stratified_split(docs, 4).unwrap_or_else(|e| panic!("{e}"));
        assert!(holdout.eval.is_empty());
        assert!(
            holdout.describe().contains("0 док."),
            "{}",
            holdout.describe()
        );
    }
}
