//! CLI SPATIAL INTELLIGENCE.
//!
//! Команды соответствуют этапам SPEC §10 и проверкам:
//!
//! | Команда | Что делает |
//! |---|---|
//! | `train` | SFT-обучение по `RunConfig` (JSON) с resume и чекпоинтами |
//! | `bench` | замер реальной пропускной способности обучения (токенов/с, MFU) |
//! | `eval` | прогон реестра бенчмарков SPEC §12 по чекпоинту, отчёт в JSON |
//! | `gen-data` | манифест синтетических сцен Blender (SPEC §8) + запуск рендера |
//! | `verify-math` | исполняемая проверка T2.MAIN: `chunked ≡ recurrent` (si-core) |
//! | `export` | выгрузка чекпоинта в переносимый вид |
//!
//! `main` возвращает `anyhow::Result<()>`: любая ошибка печатается с цепочкой
//! контекста и даёт ненулевой код возврата (важно для CI и для скриптов
//! абляций SPEC §11, где молчаливый успех недопустим).

mod backend;
mod commands;
mod tokenizer;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

/// CLI исследования SPATIAL INTELLIGENCE.
#[derive(Debug, Parser)]
#[command(
    name = "si",
    version,
    about = "SPATIAL INTELLIGENCE: обучение, оценка, синтетика, формальные проверки",
    long_about = None
)]
struct Cli {
    /// Уровень логирования (`error|warn|info|debug|trace`) или `EnvFilter`.
    ///
    /// Без флага и без `SI_LOG`/`RUST_LOG` берётся [`default_log_level`]:
    /// `info` для обычных команд, `warn` для `verify-math` (см. функцию).
    #[arg(long, global = true, env = "SI_LOG")]
    log: Option<String>,

    /// Подкоманда.
    #[command(subcommand)]
    command: Command,
}

/// Подкоманды.
#[derive(Debug, Subcommand)]
enum Command {
    /// Обучение SFT по конфигурации.
    Train(commands::train::TrainArgs),
    /// Замер пропускной способности обучения (токенов/с, TFLOP/s, MFU).
    Bench(commands::bench::BenchArgs),
    /// Оценка чекпоинта на бенчмарках.
    Eval(commands::eval::EvalArgs),
    /// Генерация манифеста синтетических сцен (и запуск Blender).
    #[command(name = "gen-data")]
    GenData(commands::gen_data::GenDataArgs),
    /// Исполняемая проверка chunked ≡ recurrent (T2.MAIN).
    #[command(name = "verify-math")]
    VerifyMath(commands::verify_math::VerifyMathArgs),
    /// Экспорт чекпоинта.
    Export(commands::export::ExportArgs),
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let level = cli
        .log
        .clone()
        .unwrap_or_else(|| default_log_level(&cli.command).to_string());
    init_tracing(&level);

    tracing::debug!(backend = backend::BACKEND_NAME, "старт si");
    match cli.command {
        Command::Train(args) => commands::train::run(args),
        Command::Bench(args) => commands::bench::run(args),
        Command::Eval(args) => commands::eval::run(args),
        Command::GenData(args) => commands::gen_data::run(args),
        Command::VerifyMath(args) => commands::verify_math::run(args),
        Command::Export(args) => commands::export::run(args),
    }
}

/// Уровень логирования по умолчанию для подкоманды.
///
/// `verify-math` — ворота G3: его вывод читает ночной скрипт, а рантайм CubeCL
/// пишет на `INFO` весь IR каждого ядра (тысячи строк на ядро,
/// `cubecl-runtime`/`cubecl-llvm` через `tracing`). Поэтому по умолчанию здесь
/// `warn`: в stdout остаются только таблица и сводка, а `--log info` или
/// `SI_LOG=info` возвращают всё как есть.
fn default_log_level(command: &Command) -> &'static str {
    match command {
        Command::VerifyMath(_) => "warn",
        _ => "info",
    }
}

/// Инициализация `tracing-subscriber`.
///
/// Приоритет: `RUST_LOG` → `--log` → `info`. Ошибка повторной инициализации
/// игнорируется (бинарь может вызывать `main` в тестах).
fn init_tracing(level: &str) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}
