//! Команда `train` — обучение SFT по `RunConfig`.
//!
//! ## Откуда берутся данные
//!
//! `--data <dir>` указывает каталог с `tokens.bin` — плоским потоком `u32`
//! little-endian, который готовит `si-data` (токенизация корпусов SPEC §7).
//! Поток режется на документы по `eos_token`, затем:
//!
//! * последние `1%` документов (минимум один) уходят в валидацию —
//!   held-out контроль, а не «лосс на трейне» (иначе абляции SPEC §11 меряют
//!   переобучение);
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

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use si_train::data_loader::{
    BatchSpec, Batcher, Document, PackingMode, read_flat_tokens,
};
use si_train::trainer::{Trainer, validate_run};
use tracing::info;

use crate::backend::{self, DeviceKind};
use crate::commands::{Preset, checkpoint_dir, load_run_config, write_json};

/// Делитель для held-out валидации (1/100 документов).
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
            "--data <dir> обязателен: ожидается {}/tokens.bin (плоский поток u32 LE из si-data)",
            "<dir>"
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

    let spec = BatchSpec {
        mode: PackingMode::Concat,
        ..BatchSpec::from_train(&cfg.train)
    };
    let docs = documents_from_stream(&tokens, spec.eos_token);
    let holdout = (docs.len() / EVAL_HOLDOUT_DIVISOR).max(1);
    if docs.len() <= holdout {
        bail!(
            "в корпусе {} документов — этого мало для валидационного held-out (нужно > {holdout})",
            docs.len()
        );
    }
    let split = docs.len() - holdout;
    let (train_docs, eval_docs) = docs.split_at(split);
    info!(
        train_docs = train_docs.len(),
        eval_docs = eval_docs.len(),
        tokens = tokens.len(),
        "корпус прочитан"
    );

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
            Some(meta) => info!(
                step = meta.step,
                tokens_seen = meta.tokens_seen,
                "продолжаем с чекпоинта"
            ),
            None => info!("чекпоинтов нет — обучение с нуля"),
        }
    }

    let summary = trainer
        .run(&mut train_batcher, Some(&mut eval_batcher))
        .map_err(|e| anyhow!("обучение прервано: {e}"))?;

    let summary_path = Path::new(&cfg.out_dir).join("summary.json");
    write_json(&summary_path, &summary)?;
    write_json(&Path::new(&cfg.out_dir).join("config.json"), &cfg)?;
    // История шагов: нужна для кривых обучения и отчёта об абляции.
    write_json(&Path::new(&cfg.out_dir).join("history.json"), &trainer.history())?;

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

/// Разбить поток токенов на документы по `eos`.
///
/// Документы нужны не «для красоты»: упаковка склеивает их через EOS, и без
/// границ модель училась бы продолжать текст сквозь границу документа.
fn documents_from_stream(tokens: &[u32], eos: u32) -> Vec<Document> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
