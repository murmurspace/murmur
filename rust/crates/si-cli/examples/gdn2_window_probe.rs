//! Пробник GDN-2: loss и хеш логитов на фиксированных окнах, магнитуды
//! треугольного solve-а и время шага.
//!
//! ## Зачем
//!
//! Ночные `NaN` в лоссе рождались в треугольном solve-е chunked-пути
//! (`(I + N)⁻¹` степенным рядом на f32-тензорах при TF32-матмуле). Чтобы
//! сравнение «до/после» было воспроизводимым, пробник умеет три вещи:
//!
//! 1. считать loss/логиты на **фиксированных** окнах (шаг → окна), печатая
//!    хеш логитов (FNV-1a по битам `f32`) — по нему видно, изменились ли числа
//!    на «нормальных» окнах;
//! 2. печатать `max|N|` и `max|T|`/`max|X|` из самого solve-а
//!    (`SI_GDN2_STATS=1`, см. `si_model::nn::gdn2::chunkwise::stats`) — это и
//!    есть «числа усиления»: точная `|T| = 1.000`, ряд на TF32 давал `≈ 12`;
//! 3. мерить время шага (`--iters`) — вперёд+назад на одном батче.
//!
//! ## Воспроизводимость
//!
//! По умолчанию пробник **не** читает чекпоинты: модель инициализируется
//! случайно, но детерминированно (`Device::seed(cfg.train.seed)`), а токены
//! генерируются LCG-ом. Так ключевые цифры (время шага, конечность лосса)
//! воспроизводятся после удаления каталогов `runs/`.
//!
//! Для разовой диагностики на настоящих весах есть `--ckpt` (чекпоинт) и
//! `--data` (реальный `tokens.bin`) — тогда окна берутся тем же `Batcher`-ом,
//! что и в обучении.
//!
//! ## Запуск
//!
//! ```text
//! # случайная инициализация, 3 «окна», замер шага на 20 итерациях
//! SI_GDN2_STATS=1 cargo run --release -p si-cli \
//!     --no-default-features --features cuda --example gdn2_window_probe -- \
//!     --iters 20
//!
//! # прежний путь (степенной ряд) на тех же окнах — для сравнения «до/после»
//! SI_GDN2_SOLVE=series SI_GDN2_STATS=1 cargo run --release -p si-cli \
//!     --no-default-features --features cuda --example gdn2_window_probe -- \
//!     --iters 20
//!
//! # разовая диагностика на реальных весах и реальных окнах
//! SI_GDN2_STATS=1 cargo run --release -p si-cli \
//!     --no-default-features --features cuda --example gdn2_window_probe -- \
//!     --config ../runs/night2/config.json --ckpt ../runs/night2/ckpt \
//!     --data ../runs/night2/data --steps 547,664,685
//! ```

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::TensorData;
use si_core::config::{ModelConfig, RunConfig, TrainConfig};
use si_model::SpatialIntel;
use si_train::checkpoint::{CheckpointManager, CheckpointMeta};
use si_train::data_loader::{
    BatchProvider, BatchSpec, Batcher, Document, PackingMode, read_flat_tokens,
};
use si_train::trainer::{align_targets, masked_cross_entropy};

/// Аргументы командной строки (без `clap`: пример должен собираться минимально).
#[derive(Debug)]
struct Args {
    /// `RunConfig` в JSON; `None` — пресет `ModelConfig::research()`.
    config: Option<PathBuf>,
    /// Каталог чекпоинтов (разовая диагностика на реальных весах).
    ckpt: Option<PathBuf>,
    /// Каталог с `tokens.bin` (реальные окна вместо синтетических).
    data: Option<PathBuf>,
    /// Номера шагов обучения, окна которых надо посчитать.
    steps: Vec<usize>,
    /// Сколько итераций «вперёд+назад» мерить (0 — не мерить).
    iters: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            config: None,
            ckpt: None,
            data: None,
            // 0 — самое первое окно эпохи; 547/664/685 — окна, дававшие NaN
            // в ночных прогонах (см. `docs/nan-findings.md`).
            steps: vec![0, 547, 664],
            iters: 0,
        }
    }
}

/// Разбор аргументов: `--флаг значение`, `--iters N`, `--steps a,b,c`.
fn parse_args() -> Result<Args> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || -> Result<String> {
            it.next()
                .ok_or_else(|| anyhow!("флаг {flag}: ожидалось значение"))
        };
        match flag.as_str() {
            "--config" => args.config = Some(PathBuf::from(value()?)),
            "--ckpt" => args.ckpt = Some(PathBuf::from(value()?)),
            "--data" => args.data = Some(PathBuf::from(value()?)),
            "--steps" => {
                let raw = value()?;
                args.steps = raw
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .with_context(|| format!("--steps «{raw}»: ожидался список чисел"))?;
            }
            "--iters" => {
                args.iters = value()?
                    .parse::<usize>()
                    .context("--iters: ожидалось число")?
            }
            "--help" | "-h" => {
                println!(
                    "gdn2_window_probe [--config JSON] [--ckpt DIR] [--data DIR] \
                     [--steps a,b,c] [--iters N]"
                );
                std::process::exit(0);
            }
            other => bail!("неизвестный флаг {other} (см. --help)"),
        }
    }
    Ok(args)
}

/// Устройство сборки: CUDA, если она включена фичей, иначе `flex` (CPU).
fn device() -> Device {
    #[cfg(feature = "cuda")]
    {
        Device::cuda(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Device::flex()
    }
}

/// Максимум модуля по всем float-параметрам модели + число нефинитных.
#[derive(Default)]
struct ParamScan {
    max_abs: f32,
    nonfinite: usize,
    params: usize,
}

impl ModuleVisitor for ParamScan {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Ok(values) = param.val().to_data().try_into_vec_as::<f32>() else {
            return;
        };
        self.params += 1;
        for v in values {
            if !v.is_finite() {
                self.nonfinite += 1;
            } else {
                self.max_abs = self.max_abs.max(v.abs());
            }
        }
    }
}

/// FNV-1a по битам `f32` — компактная подпись «те же ли числа».
fn logits_hash(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Конфигурация запуска: из `--config` либо из пресета.
fn load_config(path: Option<&Path>) -> Result<RunConfig> {
    match path {
        Some(p) => {
            let text = std::fs::read_to_string(p)
                .with_context(|| format!("не читается конфиг {}", p.display()))?;
            serde_json::from_str(&text).with_context(|| format!("разбор {}", p.display()))
        }
        None => Ok(RunConfig {
            name: "probe".into(),
            model: ModelConfig::research(),
            // Контекст и батч — как в ночных прогонах (`runs/*/config.json`):
            // `TrainConfig::default()` берёт 2048 токенов на 4 примера, и на
            // 8 ГиБ видеопамяти headroom под логиты `[4, 2048, 16384]` нет.
            train: TrainConfig {
                seq_len: 512,
                micro_batch: 2,
                ..TrainConfig::default()
            },
            rl: None,
            out_dir: "runs/probe".into(),
        }),
    }
}

/// Окно для пробы: вход, цели, маска.
struct Window {
    input: Tensor<2, Int>,
    targets: Tensor<2, Int>,
    mask: Tensor<2>,
}

/// Синтетические окна (детерминированный LCG) — путь по умолчанию.
fn synthetic_window(cfg: &RunConfig, step: usize, device: &Device) -> Window {
    let (batch, seq) = (cfg.train.micro_batch, cfg.train.seq_len);
    let vocab = cfg.model.vocab_size;
    let mut state = cfg.train.seed.wrapping_add(step as u64);
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize % vocab) as i32
    };
    let mut input = Vec::with_capacity(batch * seq);
    let mut targets = Vec::with_capacity(batch * seq);
    for _ in 0..batch * seq {
        let t = next();
        input.push(t);
        targets.push(next());
    }
    Window {
        input: Tensor::<2, Int>::from_data(TensorData::new(input, [batch, seq]), device),
        targets: Tensor::<2, Int>::from_data(TensorData::new(targets, [batch, seq]), device),
        mask: Tensor::<2>::ones([batch, seq], device),
    }
}

/// Реальные окна: тот же `Batcher`, что в обучении (шаг → окна `step·batch`).
struct RealWindows {
    batcher: Batcher,
    batch: usize,
}

impl RealWindows {
    fn new(cfg: &RunConfig, data_dir: &Path, device: &Device) -> Result<Self> {
        let tokens = read_flat_tokens(&data_dir.join("tokens.bin"))?;
        // `eos_token` — из меты данных (угадывать нельзя: id 0 у byte-level BPE).
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(data_dir.join("meta.json")).unwrap_or_default(),
        )
        .unwrap_or(serde_json::Value::Null);
        let eos = meta
            .get("eos_token")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as u32;

        // Документы режутся по EOS — ровно как `si train`.
        let mut docs = Vec::new();
        let mut current: Vec<u32> = Vec::new();
        for token in tokens {
            if token == eos {
                if !current.is_empty() {
                    docs.push(Document::text(std::mem::take(&mut current)));
                }
            } else {
                current.push(token);
            }
        }
        if !current.is_empty() {
            docs.push(Document::text(current));
        }

        let spec = BatchSpec {
            mode: PackingMode::Concat,
            ..BatchSpec::from_train(&cfg.train, eos, None)
        };
        let batch = spec.batch;
        let batcher = Batcher::new(spec, docs, cfg.train.seed, device.clone())?;
        Ok(Self { batcher, batch })
    }

    fn window(&mut self, step: usize) -> Result<Window> {
        self.batcher
            .seek(0, step * self.batch)
            .with_context(|| format!("seek на шаг {step}"))?;
        let batch = self
            .batcher
            .next_batch()?
            .ok_or_else(|| anyhow!("батчер не выдал окно на шаге {step}"))?;
        Ok(Window {
            input: batch.input,
            targets: batch.targets,
            mask: batch.loss_mask,
        })
    }

    /// Сколько окон в эпохе (для сообщения о границах).
    fn windows(&self) -> usize {
        self.batcher.windows_per_epoch()
    }
}

/// Один прогон окна: loss, |logits|, хеш логитов, магнитуды solve-а.
struct WindowReport {
    step: usize,
    loss: f32,
    logit_max: f32,
    nonfinite_logits: usize,
    hash: u64,
    n_max: f32,
    solve_max: f32,
    solves: u64,
    logits_dims: [usize; 3],
}

fn probe_window(
    model: &SpatialIntel,
    cfg: &RunConfig,
    window: Window,
    step: usize,
) -> Result<WindowReport> {
    let prefix = 0usize; // текстовая абляция: визуальных токенов нет
    let (targets, mask) = align_targets(window.targets, window.mask, prefix, &window.input)?;

    // Магнитуды solve-а с прошлого вызова не должны примешиваться.
    let _ = si_model::nn::gdn2::chunkwise::stats::take();

    let logits = model.forward_logits(window.input, None, None, &cfg.model);
    let dims = logits.dims();
    let loss = masked_cross_entropy(logits.clone(), targets, mask)?.into_scalar::<f32>();

    let values: Vec<f32> = logits.to_data().try_into_vec_as::<f32>()?;
    let nonfinite = values.iter().filter(|v| !v.is_finite()).count();
    let logit_max = logits.abs().max().into_scalar::<f32>();
    let hash = logits_hash(&values);

    let (n_max, solve_max, solves) = si_model::nn::gdn2::chunkwise::stats::take();
    Ok(WindowReport {
        step,
        loss,
        logit_max,
        nonfinite_logits: nonfinite,
        hash,
        n_max,
        solve_max,
        solves,
        logits_dims: dims,
    })
}

/// Сколько миллисекунд занимает одна итерация «вперёд+назад» на этом батче.
fn measure_step(
    model: &SpatialIntel,
    cfg: &RunConfig,
    window: &Window,
    iters: usize,
) -> Result<Vec<f64>> {
    let (targets, mask) = align_targets(
        window.targets.clone(),
        window.mask.clone(),
        0,
        &window.input,
    )?;
    let mut samples = Vec::with_capacity(iters);
    for i in 0..iters {
        let started = Instant::now();
        let logits = model.forward_logits(window.input.clone(), None, None, &cfg.model);
        let loss = masked_cross_entropy(logits, targets.clone(), mask.clone())?;
        let grads = loss.backward();
        // Материализуем граф: без `GradientsParams` замер был бы асинхронным.
        let _ = GradientsParams::from_grads(grads, model);
        let ms = started.elapsed().as_secs_f64() * 1e3;
        // Первая итерация включает ленивую компиляцию ядер — в статистику не идёт.
        if i > 0 {
            samples.push(ms);
        }
    }
    Ok(samples)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let cfg = load_config(args.config.as_deref())?;
    cfg.validate()
        .map_err(|e| anyhow!("конфигурация отклонена: {e}"))?;

    let device = device();
    // Детерминизм инициализации: те же веса при том же сиде, без чекпоинтов.
    device.seed(cfg.train.seed);
    println!(
        "режим solve: {} | сид: {} | seq_len={} batch={}",
        // Разбор переменной обязан совпадать с `chunkwise::solve_mode`:
        // в ревью это уже ловили — пробник печатал режим, которого не было
        // (умолчание уехало на блочную подстановку, а ярлык остался прежним).
        match std::env::var("SI_GDN2_SOLVE").as_deref() {
            Ok("series") => "степенной ряд f32 (прежний путь, неустойчив при TF32)",
            Ok("series64") => "степенной ряд f64 (точно, но FP64 мимо tensor core)",
            Ok("row") => "построчная подстановка (f64-накопление)",
            Ok("substitution") => "построчная подстановка (псевдоним 'row')",
            _ => "блочная подстановка 16x16 (умолчание)",
        },
        cfg.train.seed,
        cfg.train.seq_len,
        cfg.train.micro_batch
    );

    // Модель: из чекпоинта (разовая диагностика) либо случайная инициализация.
    // Autodiff нужен только для замера шага (`--iters`): граф весит больше
    // самих активаций, и на 8 ГиБ он лишний, если считать только loss.
    let train_device = if args.iters > 0 {
        device.clone().autodiff()
    } else {
        device.clone()
    };
    let (model, source) = match &args.ckpt {
        Some(dir) => {
            let manager = CheckpointManager::new(dir)?;
            let latest = manager
                .latest()?
                .ok_or_else(|| anyhow!("в {} нет чекпоинтов", dir.display()))?;
            let name = CheckpointMeta::name_for_step(latest.step);
            let (model, meta) = manager.load(&name, &train_device, None)?;
            (
                model,
                format!("чекпоинт {} (шаг {})", dir.display(), meta.step),
            )
        }
        None => (
            SpatialIntel::init(&cfg.model, &train_device),
            "случайная инициализация".to_string(),
        ),
    };

    let mut scan = ParamScan::default();
    model.visit(&mut scan);
    println!(
        "веса: {source} | параметров: {} | max|w|={:.4} | нефинитных: {}",
        scan.params, scan.max_abs, scan.nonfinite
    );

    // Окна: реальные (`--data`) или синтетические (по умолчанию).
    let mut real = match &args.data {
        Some(dir) => {
            let windows = RealWindows::new(&cfg, dir, &device)?;
            println!("окна: реальные, эпоха = {} окон", windows.windows());
            Some(windows)
        }
        None => None,
    };

    println!(
        "--- окна (stats={}) ---",
        if si_model::nn::gdn2::chunkwise::stats::enabled() {
            "включена"
        } else {
            "выключена: SI_GDN2_STATS=1"
        }
    );
    let mut keep: Option<Window> = None;
    for &step in &args.steps {
        let window = match real.as_mut() {
            Some(rw) => rw.window(step)?,
            None => synthetic_window(&cfg, step, &device),
        };
        // Первое окно запоминается для замера времени шага.
        if keep.is_none() {
            keep = Some(Window {
                input: window.input.clone(),
                targets: window.targets.clone(),
                mask: window.mask.clone(),
            });
        }
        let report = probe_window(&model, &cfg, window, step)?;
        println!(
            "шаг {:<5} loss={:>12.6} logits={:?} max|logit|={:.4} нефинитных={} \
             хеш={:016x} | max|N|={:.4} max|solve|={:.4} (вызовов {})",
            report.step,
            report.loss,
            report.logits_dims,
            report.logit_max,
            report.nonfinite_logits,
            report.hash,
            report.n_max,
            report.solve_max,
            report.solves
        );
    }

    // Замер шага: та же модель, что выше (autodiff-устройство).
    if args.iters > 0 {
        let window = keep.ok_or_else(|| anyhow!("нет окна для замера"))?;
        let ms = measure_step(&model, &cfg, &window, args.iters)?;
        if ms.is_empty() {
            bail!("--iters должно быть ≥ 2");
        }
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        let min = ms.iter().fold(f64::INFINITY, |a, v| a.min(*v));
        let max = ms.iter().fold(0.0f64, |a, v| a.max(*v));
        println!(
            "шаг (вперёд+назад) на {} итерациях: среднее {mean:.1} мс, мин {min:.1}, \
             макс {max:.1} мс",
            ms.len()
        );
    }
    Ok(())
}
