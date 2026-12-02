//! Команда `export` — выгрузка чекпоинта в переносимый вид.
//!
//! Что делает:
//!
//! 1. находит последний завершённый чекпоинт в `--ckpt`;
//! 2. загружает веса (burnpack-чекпоинт) и метаданные;
//! 3. пишет в `--out`: веса (`<name>.safetensors`), `config.json` (модель+обучение),
//!    `checkpoint.json` (шаг, токены, `cfg_hash`, формат);
//! 4. сверяет `cfg_hash` конфигурации и чекпоинта и **предупреждает** при
//!    расхождении (экспорт — не resume: экспортировать чужой чекпоинт бывает
//!    нужно, но об этом должно быть сказано).
//!
//! Формат весов — `.safetensors` в fp32 (`SafetensorsStore` в Burn 0.22 заменил
//! рекордеры `burn::record`): экспорт нужен для интеропа с Python-инструментами и
//! инференса, где потеря точности недопустима. bf16-вариант появится, когда
//! понадобится `HalfPrecisionAdapter` (SPEC §13.1).

use std::path::PathBuf;

use anyhow::{anyhow, bail, Context, Result};
use burn::store::{ModuleSnapshot, SafetensorsStore};
use si_train::checkpoint::{CheckpointMeta, cfg_hash};
use tracing::info;

use crate::backend::{self, DeviceKind};
use crate::commands::{Preset, checkpoint_dir, load_run_config, write_json};

/// Аргументы `export`.
#[derive(Debug, clap::Args)]
pub struct ExportArgs {
    /// Каталог чекпоинтов (по умолчанию берётся из `--out-dir` запуска).
    #[arg(long)]
    pub ckpt: Option<PathBuf>,

    /// Каталог назначения.
    #[arg(long)]
    pub out: PathBuf,

    /// Конфигурация запуска (иначе пресет).
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Пресет модели, если `--config` не задан.
    #[arg(long, value_enum, default_value_t = Preset::Research)]
    pub preset: Preset,

    /// Каталог артефактов запуска (для конфигурации по умолчанию).
    #[arg(long, default_value = "./runs")]
    pub run_dir: PathBuf,

    /// Имя файла весов (без расширения).
    #[arg(long, default_value = "model")]
    pub name: String,

    /// Устройство для загрузки/перезаписи.
    #[arg(long, value_enum, default_value_t = DeviceKind::Cpu)]
    pub device: DeviceKind,
}

/// Метаданные экспорта.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ExportManifest {
    /// Шаг, с которого снят чекпоинт.
    pub step: usize,
    /// Просмотрено токенов.
    pub tokens_seen: u64,
    /// `cfg_hash` чекпоинта.
    pub checkpoint_cfg_hash: String,
    /// `cfg_hash` конфигурации, с которой выполнен экспорт.
    pub config_cfg_hash: String,
    /// Файл весов.
    pub model_file: String,
    /// Точность весов.
    pub precision: String,
    /// Бэкенд, которым записан файл.
    pub backend: String,
    /// Заметки (расхождения конфигурации и т. п.).
    pub notes: Vec<String>,
}

/// Выполнить команду.
pub fn run(args: ExportArgs) -> Result<()> {
    let cfg = load_run_config(
        args.config.as_deref(),
        args.preset,
        "export",
        &args.run_dir,
    )?;
    let ckpt_dir = args
        .ckpt
        .clone()
        .unwrap_or_else(|| checkpoint_dir(&cfg));
    if !ckpt_dir.exists() {
        bail!(
            "каталог чекпоинтов не существует: {} (укажите --ckpt или обучите запуск)",
            ckpt_dir.display()
        );
    }

    let device = backend::device(args.device)?;
    let manager = si_train::CheckpointManager::new(&ckpt_dir)
        .map_err(|e| anyhow!("открытие {}: {e}", ckpt_dir.display()))?;
    let latest = manager
        .latest()
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| anyhow!("в {} нет завершённых чекпоинтов", ckpt_dir.display()))?;
    info!(
        step = latest.step,
        tokens_seen = latest.tokens_seen,
        file = %latest.model_file,
        "выбран чекпоинт"
    );

    let name = CheckpointMeta::name_for_step(latest.step);
    let (model, meta) = manager
        .load(&name, &device, None)
        .map_err(|e| anyhow!("{e}"))?;

    std::fs::create_dir_all(&args.out)
        .with_context(|| format!("не создаётся {}", args.out.display()))?;

    let model_file = format!("{}.safetensors", args.name);
    let model_path = args.out.join(&model_file);
    // Burn 0.22: рекордеров больше нет — пишем через snapshot-API burn-store.
    let mut store = SafetensorsStore::from_file(model_path.clone());
    model
        .save_into(&mut store)
        .map_err(|e| anyhow!("запись весов: {e}"))?;

    let expected = cfg_hash(&cfg).map_err(|e| anyhow!("{e}"))?;
    let mut notes = Vec::new();
    if expected != meta.cfg_hash {
        notes.push(format!(
            "конфигурация не совпадает с чекпоинтом ({expected} != {}) — веса экспортированы как есть",
            meta.cfg_hash
        ));
        tracing::warn!(
            checkpoint = %meta.cfg_hash,
            config = %expected,
            "cfg_hash расходится: экспорт возможен, resume — нет"
        );
    }
    if !meta.has_optimizer_state() {
        notes.push("состояние оптимизатора отсутствует в чекпоинте".to_string());
    }

    let manifest = ExportManifest {
        step: meta.step,
        tokens_seen: meta.tokens_seen,
        checkpoint_cfg_hash: meta.cfg_hash.clone(),
        config_cfg_hash: expected,
        model_file: model_file.clone(),
        precision: "fp32 (safetensors)".to_string(),
        backend: backend::BACKEND_NAME.to_string(),
        notes,
    };
    write_json(&args.out.join("export.json"), &manifest)?;
    write_json(&args.out.join("config.json"), &cfg)?;

    let size = std::fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "экспортировано: {} ({:.1} MB), шаг {}, токенов {}",
        model_path.display(),
        size as f64 / (1024.0 * 1024.0),
        manifest.step,
        manifest.tokens_seen
    );
    info!(
        path = %args.out.display(),
        step = manifest.step,
        precision = %manifest.precision,
        "экспорт завершён"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_is_serializable() {
        let manifest = ExportManifest {
            step: 1,
            tokens_seen: 2,
            checkpoint_cfg_hash: "a".into(),
            config_cfg_hash: "b".into(),
            model_file: "model.mpk".into(),
            precision: "fp32".into(),
            backend: "ndarray".into(),
            notes: vec!["x".into()],
        };
        let json = serde_json::to_string(&manifest).unwrap_or_default();
        assert!(json.contains("\"step\":1"));
    }
}
