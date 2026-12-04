//! Подкоманды CLI.
//!
//! Общие части вынесены сюда: пресеты модели, чтение/запись `RunConfig`,
//! атомарная запись JSON — чтобы команды не расходились в поведении.

pub mod bench;
pub mod eval;
pub mod export;
pub mod gen_data;
pub mod generate;
pub mod prepare_data;
pub mod train;
pub mod verify_kernels;
pub mod verify_math;
// Запуск `#[cube]`-ядер: нужен клиент CubeCL, поэтому только в cuda-сборке.
#[cfg(feature = "cuda")]
pub mod verify_gpu;

use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use si_core::config::{ModelConfig, RunConfig, TrainConfig};

/// Пресет модели (`ModelConfig::prototype` / `ModelConfig::research`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Preset {
    /// 10–20M параметров, текст (SPEC §9).
    Prototype,
    /// 30–60M параметров, DCA + loop + SigLIP-2 (SPEC §9).
    Research,
}

impl Preset {
    /// Собрать `ModelConfig`.
    pub fn model(self) -> ModelConfig {
        match self {
            Self::Prototype => ModelConfig::prototype(),
            Self::Research => ModelConfig::research(),
        }
    }
}

/// Прочитать `RunConfig` из файла или собрать из пресета.
///
/// При чтении из файла конфигурация **валидируется**: невалидный JSON-конфиг,
/// который «почти» подходит, не должен доходить до инициализации модели.
pub fn load_run_config(
    config: Option<&Path>,
    preset: Preset,
    name: &str,
    out_dir: &Path,
) -> Result<RunConfig> {
    match config {
        Some(path) => {
            let bytes = std::fs::read(path)
                .with_context(|| format!("не читается конфигурация {}", path.display()))?;
            let cfg: RunConfig = serde_json::from_slice(&bytes)
                .with_context(|| format!("невалидный RunConfig в {}", path.display()))?;
            cfg.validate()
                .with_context(|| format!("RunConfig::validate для {}", path.display()))?;
            Ok(cfg)
        }
        None => {
            let cfg = RunConfig {
                name: name.to_string(),
                model: preset.model(),
                train: TrainConfig::default(),
                rl: None,
                out_dir: out_dir.display().to_string(),
            };
            cfg.validate().context("RunConfig::validate для пресета")?;
            Ok(cfg)
        }
    }
}

/// Записать значение в JSON (pretty), создав каталоги.
pub fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("не создаётся каталог {}", parent.display()))?;
    }
    let bytes = serde_json::to_vec_pretty(value).context("сериализация JSON")?;
    std::fs::write(path, bytes).with_context(|| format!("не пишется {}", path.display()))?;
    Ok(())
}

/// Путь каталога чекпоинтов запуска.
pub fn checkpoint_dir(cfg: &RunConfig) -> std::path::PathBuf {
    Path::new(&cfg.out_dir).join("ckpt")
}
