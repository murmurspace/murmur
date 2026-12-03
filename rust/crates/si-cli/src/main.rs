//! CLI SPATIAL INTELLIGENCE.
//!
//! Команды соответствуют этапам SPEC §10 и проверкам:
//!
//! | Команда | Что делает |
//! |---|---|
//! | `prepare-data` | корпус (`.txt`/`.jsonl` + mathgen) → `tokens.bin`, `tokenizer.json`, `meta.json` |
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
    /// Подготовка обучающих данных: корпус → `tokens.bin` + `tokenizer.json` + `meta.json`.
    #[command(name = "prepare-data")]
    PrepareData(commands::prepare_data::PrepareDataArgs),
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
    /// Свободная генерация по промпту (инференс).
    Generate(commands::generate::GenerateArgs),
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
        Command::PrepareData(args) => commands::prepare_data::run(args),
        Command::Train(args) => commands::train::run(args),
        Command::Bench(args) => commands::bench::run(args),
        Command::Eval(args) => commands::eval::run(args),
        Command::GenData(args) => commands::gen_data::run(args),
        Command::VerifyMath(args) => commands::verify_math::run(args),
        Command::Generate(args) => commands::generate::run(args),
        Command::Export(args) => commands::export::run(args),
    }
}

/// Уровень логирования по умолчанию для подкоманды.
///
/// Раньше `verify-math` опускался до `warn`, потому что CubeCL писал на `INFO`
/// весь IR каждого ядра. Теперь шум снимается адресно в [`filter_spec`], и
/// уровень можно держать `info` везде: логи ядер всё равно не попадут в вывод,
/// пока их не попросят явно (`SI_LOG="info,cubecl=info"`).
fn default_log_level(_command: &Command) -> &'static str {
    "info"
}

/// Наши крейты — единственные, чьи `INFO` нужны в обычном выводе.
///
/// Все остальные (cubecl и подкрейты, burn-*, tracel-llvm, tokenizers) пишут на
/// `INFO` внутренности компиляции ядер и планировщика: тысячи строк на одно
/// ядро, и вывод `si generate`/`si train` становится нечитаемым. Поэтому по
/// умолчанию для посторонних включён `warn`, а вернуть подробности можно явно:
/// `SI_LOG="info,cubecl=info"` — переменная окружения используется как есть.
///
/// Белый список, а не чёрный: новый сторонний крейт не должен внезапно залить
/// вывод, а забыть добавить его в чёрный список слишком легко.
const OUR_CRATES: &[&str] = &[
    "si_core",
    "si_model",
    "si_train",
    "si_data",
    "si_eval",
    "si_cli",
];

/// Спецификация фильтра: `warn` для всего + запрошенный уровень для наших крейтов.
///
/// Порядок директив в `EnvFilter` важен: последняя совпавшая побеждает, поэтому
/// общий уровень идёт первым, а исключения — после него.
fn filter_spec(level: &str) -> String {
    let mut spec = String::with_capacity(8 + OUR_CRATES.len() * 16);
    spec.push_str("warn");
    for target in OUR_CRATES {
        spec.push(',');
        spec.push_str(target);
        spec.push('=');
        spec.push_str(level);
    }
    spec
}

/// Инициализация `tracing-subscriber`.
///
/// Приоритет: `SI_LOG`/`RUST_LOG` → `--log` → `info`. Переменная окружения
/// задаётся как есть (полный контроль, включая дампы ядер), а `--log`
/// расширяется глушением [`NOISY_CRATES`].
///
/// Логи пишутся в **stderr**: stdout принадлежит результату команды. Иначе
/// `si generate` в пайпе отдавал бы ответ модели вперемешку с IR-дампами.
/// Ошибка повторной инициализации игнорируется (бинарь может вызывать `main`
/// в тестах).
fn init_tracing(level: &str) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(filter_spec(level)));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(std::io::stderr)
        .try_init();
}
