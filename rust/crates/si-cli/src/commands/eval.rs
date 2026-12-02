//! Команда `eval` — оценка чекпоинта на реестре бенчмарков SPEC §12.
//!
//! Генерация **greedy** (см. `si_eval::harness::SpatialPredictor`): accuracy
//! должна быть воспроизводимой при повторном прогоне одного чекпоинта, иначе
//! сравнивать конфигурации A–I (SPEC §11) нельзя.
//!
//! Отчёт содержит:
//! * `per_category` — агрегат по 5 категориям (язык/математика/пространство/
//!   визуальное/инженерия);
//! * `benchmarks` — по каждому бенчмарку отдельно (важно: MathVista — 31
//!   подмножество, усреднять их в одно число бессмысленно);
//! * `calibration` — ECE/MCE, если модель отдаёт уверенность (greedy её не даёт,
//!   поэтому обычно `null` — это ожидаемо, а не ноль);
//! * `efficiency` — токены/с и MFU по оценке FLOPs.
//!
//! Датасеты не скачиваются: `--datasets` указывает каталог с `<name>.jsonl`.
//! Отсутствие файла — ошибка команды, а не «0% accuracy».

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, Result};
use si_eval::harness::{
    Benchmark, SpatialPredictor, build_report, find, load_benchmark, registry,
};
use si_eval::metrics::{Efficiency, NoMemoryProbe, estimate_flops};
use si_model::SpatialIntel;
use si_train::checkpoint::{CheckpointManager, CheckpointMeta, cfg_hash};
use tracing::{info, warn};

use crate::backend::{self, DeviceKind};
use crate::commands::{Preset, load_run_config};
use crate::tokenizer::HfTokenizerAdapter;

/// Аргументы `eval`.
#[derive(Debug, clap::Args)]
pub struct EvalArgs {
    /// Путь к `RunConfig` (иначе пресет).
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Пресет модели, если `--config` не задан.
    #[arg(long, value_enum, default_value_t = Preset::Research)]
    pub preset: Preset,

    /// Каталог чекпоинтов; без него оцениваются случайные веса (smoke-тест).
    #[arg(long)]
    pub ckpt: Option<PathBuf>,

    /// Каталог с `<benchmark>.jsonl`.
    #[arg(long)]
    pub datasets: PathBuf,

    /// `tokenizer.json` (HF).
    #[arg(long)]
    pub tokenizer: PathBuf,

    /// Куда писать отчёт.
    #[arg(long, default_value = "./runs/report.json")]
    pub out: PathBuf,

    /// Максимум новых токенов на ответ.
    #[arg(long, default_value_t = 256)]
    pub max_new_tokens: usize,

    /// Ограничить число элементов каждого бенчмарка.
    #[arg(long)]
    pub limit: Option<usize>,

    /// Только эти бенчмарки (по имени); пусто — все из реестра.
    #[arg(long = "bench")]
    pub benchmarks: Vec<String>,

    /// Число бинов ECE.
    #[arg(long, default_value_t = 10)]
    pub ece_bins: usize,

    /// Итераций цикла на инференсе (по умолчанию — `rec.n_iter_eval`).
    #[arg(long)]
    pub n_iter: Option<usize>,

    /// Пик bf16 FLOPs/с для MFU (по умолчанию RTX 4060 Ti, SPEC §13.2).
    #[arg(long, default_value_t = 67e12)]
    pub peak_flops: f64,

    /// Устройство.
    #[arg(long, value_enum, default_value_t = DeviceKind::Cpu)]
    pub device: DeviceKind,
}

/// Выполнить команду.
pub fn run(args: EvalArgs) -> Result<()> {
    let out_dir = args
        .out
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let cfg = load_run_config(args.config.as_deref(), args.preset, "eval", &out_dir)?;
    let device = backend::device(args.device)?;

    let model = load_model(&cfg, args.ckpt.as_deref(), &device)?;

    let tokenizer = HfTokenizerAdapter::from_file(&args.tokenizer)?;
    tokenizer.ensure_fits(cfg.model.vocab_size)?;

    // Какие бенчмарки прогоняем.
    let selected: Vec<_> = registry()
        .iter()
        .filter(|meta| {
            args.benchmarks.is_empty() || args.benchmarks.iter().any(|n| n == meta.name)
        })
        .copied()
        .collect();
    if selected.is_empty() {
        return Err(anyhow!(
            "не найдено ни одного бенчмарка из {:?}; реестр: {:?}",
            args.benchmarks,
            registry().iter().map(|m| m.name).collect::<Vec<_>>()
        ));
    }

    let mut loaded = Vec::new();
    for meta in &selected {
        let bench = load_benchmark(meta, &args.datasets)?;
        let bench = match args.limit {
            Some(limit) => bench.with_limit(limit),
            None => bench,
        };
        info!(
            benchmark = bench.name(),
            items = bench.n_items(),
            "бенчмарк подготовлен"
        );
        loaded.push(bench);
    }

    let mut predictor = SpatialPredictor::new(&model, &cfg.model, &tokenizer, device.clone());
    if let Some(n) = args.n_iter {
        predictor = predictor.with_iterations(n);
    }

    let started = Instant::now();
    let mut outcomes = Vec::new();
    for bench in &loaded {
        let mut part = bench.evaluate(&mut predictor, args.max_new_tokens)?;
        outcomes.append(&mut part);
    }
    let seconds = started.elapsed().as_secs_f64();

    let tokens: u64 = outcomes.iter().map(|o| o.n_tokens as u64).sum();
    let n_iter = args.n_iter.unwrap_or({
        if cfg.model.rec.enabled {
            cfg.model.rec.n_iter_eval
        } else {
            1
        }
    });
    // Длина контекста для квадратичного члена attention: фактически это
    // prompt + ответ; берём максимум конфигурации как верхнюю границу.
    let flops = estimate_flops(&cfg.model, tokens, cfg.model.max_seq_len, n_iter, 0);
    let efficiency = Efficiency::measure(
        tokens,
        seconds,
        &NoMemoryProbe,
        flops,
        Some(args.peak_flops),
    );

    let report = build_report(&outcomes, Some(efficiency), args.ece_bins)?;
    report.write(&args.out)?;

    println!(
        "{:<14} {:>9} {:>9} {:>10}",
        "benchmark", "items", "acc", "category"
    );
    for bench in &report.benchmarks {
        println!(
            "{:<14} {:>9} {:>8.2}% {:>10}",
            bench.name,
            bench.stats.total,
            bench.stats.accuracy * 100.0,
            bench.category.label()
        );
    }
    println!(
        "итого: {} элементов, точность {:.2}%, tokens/s {:.1}, MFU {}",
        report.n_items,
        report.overall.accuracy * 100.0,
        efficiency.tokens_per_sec,
        efficiency
            .mfu
            .map(|m| format!("{:.1}%", m * 100.0))
            .unwrap_or_else(|| "—".to_string())
    );
    if let Some(calib) = &report.calibration {
        println!("калибровка: ECE {:.4}, MCE {:.4}", calib.ece, calib.mce);
    } else {
        println!("калибровка: не измерялась (greedy не даёт уверенности)");
    }
    Ok(())
}

/// Загрузить модель из последнего чекпоинта каталога.
fn load_model(
    cfg: &si_core::config::RunConfig,
    ckpt: Option<&Path>,
    device: &backend::Device,
) -> Result<SpatialIntel> {
    match ckpt {
        Some(dir) => {
            let manager = CheckpointManager::new(dir).map_err(|e| {
                anyhow!("каталог чекпоинтов {}: {e}", dir.display())
            })?;
            let latest = manager
                .latest()
                .map_err(|e| anyhow!("{e}"))?
                .ok_or_else(|| anyhow!("в {} нет завершённых чекпоинтов", dir.display()))?;
            let name = CheckpointMeta::name_for_step(latest.step);
            let (model, meta) = manager
                .load(&name, device, None)
                .map_err(|e| anyhow!("{e}"))?;
            let expected = cfg_hash(cfg).map_err(|e| anyhow!("{e}"))?;
            if meta.cfg_hash != expected {
                warn!(
                    checkpoint = %meta.cfg_hash,
                    config = %expected,
                    "конфигурация не совпадает с чекпоинтом: используются веса чекпоинта"
                );
            }
            info!(step = meta.step, file = %meta.model_file, "чекпоинт загружен");
            Ok(model)
        }
        None => {
            warn!(
                "--ckpt не задан: оцениваются случайно инициализированные веса \
                 (годится только для smoke-теста harness)"
            );
            Ok(SpatialIntel::init(&cfg.model, device))
        }
    }
}

/// Проверить, что имя бенчмарка есть в реестре (используется в тестах CLI).
///
/// В бинаре вызывается только тестами, поэтому в не-тестовой сборке линт
/// «мёртвый код» глушится осознанно: функция — часть проверяемой поверхности
/// реестра, а не забытый код.
#[cfg_attr(not(test), allow(dead_code))]
pub fn known_benchmark(name: &str) -> bool {
    find(name).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_names_are_known() {
        for meta in registry() {
            assert!(known_benchmark(meta.name));
        }
        assert!(!known_benchmark("nonexistent"));
    }
}
