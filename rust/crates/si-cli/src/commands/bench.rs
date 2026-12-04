//! Команда `bench` — замер пропускной способности обучения.
//!
//! Нужна, чтобы планировать ночные прогоны по **измерению**, а не по оценке:
//! FLOPs/токен считается аналитически (`si-model::estimate_params` +
//! `si_eval::estimate_flops`), а токены/с меряются на реальном графе
//! forward → backward → optimizer.step.
//!
//! ## Что меряется
//!
//! Шаг обучения с настоящей моделью, настоящим лоссом и настоящим оптимизатором,
//! но на синтетическом батче: цель — измерить железо и бэкенд, а не качество
//! данных. Батч-провайдер детерминированный (LCG), поэтому повторные прогоны
//! сравнимы между собой.
//!
//! ## Как читать вывод
//!
//! * `tokens/s` — основной результат: умножьте на длительность ночи, чтобы
//!   получить бюджет токенов;
//! * `TFLOP/s` — достигнутая эффективность против пика карты (MFU): у маленькой
//!   модели с рекуррентным loop-ом и DCA MFU низкий по определению, но его рост
//!   после fusion-ядер — прямой измеритель инженерного прогресса;
//! * `extrapolate_*` — сколько токенов и шагов набежит за заданное число часов.

use std::time::Instant;

use anyhow::{Result, anyhow};
use burn::optim::{AdamWConfig, ModuleOptimizer};
use burn::tensor::{Device, Int, Tensor, TensorData};
use si_core::config::{ModelConfig, Recompute, RunConfig, TrainConfig};
use si_eval::metrics::{MemorySnapshot, pool_snapshot};
use si_model::SpatialIntel;
use si_model::model::compare_gradients;
use si_train::RecomputePlan;
use si_train::data_loader::{Batch, BatchProvider};
use si_train::error::TrainError;
use si_train::trainer::{Trainer, masked_cross_entropy, validate_run};
use tracing::info;

use crate::backend::{self, DeviceKind};
use crate::commands::{Preset, load_run_config};

/// Аргументы `bench`.
#[derive(Debug, clap::Args)]
pub struct BenchArgs {
    /// Пресет модели (иначе берётся из `--config`).
    #[arg(long, value_enum, default_value_t = Preset::Research)]
    pub preset: Preset,

    /// `RunConfig` в JSON (перекрывает `--preset`).
    #[arg(long)]
    pub config: Option<std::path::PathBuf>,

    /// Устройство.
    #[arg(long, value_enum, default_value_t = DeviceKind::Cpu)]
    pub device: DeviceKind,

    /// Длина последовательности (перекрывает конфигурацию).
    #[arg(long)]
    pub seq_len: Option<usize>,

    /// Микро-батч (перекрывает конфигурацию).
    #[arg(long)]
    pub micro_batch: Option<usize>,

    /// Накопление градиента (перекрывает конфигурацию).
    #[arg(long)]
    pub grad_accum: Option<usize>,

    /// Сколько шагов мерить (после прогрева).
    #[arg(long, default_value_t = 5)]
    pub steps: usize,

    /// Сколько шагов прогрева (прогрев не учитывается в замере).
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,

    /// Горизонт для экстраполяции, часов.
    #[arg(long, default_value_t = 8.5)]
    pub hours: f64,

    /// Пик производительности карты, TFLOP/s (для MFU; 0 — не считать).
    #[arg(long, default_value_t = 0.0)]
    pub peak_tflops: f64,

    /// Политика gradient checkpointing (`perf-plan` §2.1-a).
    ///
    /// `every-layer` — это [`Recompute::Full`] (все блоки, сегмент = блок),
    /// `every-iteration` — сегмент `(блок, итерация)` recurrent loop (вариант
    /// (iii), задача R-T3), `loop-only` — итерация целиком (вариант (ii)).
    #[arg(long, value_enum, default_value_t = RecomputeArg::None)]
    pub recompute: RecomputeArg,

    /// Бюджет VRAM процесса для предохранителя памяти, MiB (0 — значение
    /// тренера по умолчанию, 6.5 GiB).
    ///
    /// Нужен, чтобы прогонять предохранитель намеренно: бюджет меньше реального
    /// пика заставляет `Trainer::train_step` очищать пул, а затем пропускать
    /// шаги (`StepStats::skipped`) — smoke-тест на искусственном давлении
    /// (perf-plan §2.1-e).
    #[arg(long, default_value_t = 0)]
    pub memory_budget_mib: u64,
}

/// Политика рекомпьюта в терминах CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum RecomputeArg {
    /// Без рекомпьюта: один граф на микро-батч.
    None,
    /// Пересчёт итераций recurrent core целиком (вариант (ii)).
    LoopOnly,
    /// Пересчёт всех блоков, сегмент = блок (соответствует `Recompute::Full`).
    EveryLayer,
    /// Пересчёт по `(блок, итерация)` — вариант (iii), задача R-T3.
    EveryIteration,
}

impl RecomputeArg {
    /// Политика из конфигурации обучения.
    pub fn policy(self) -> Recompute {
        match self {
            Self::None => Recompute::None,
            Self::LoopOnly => Recompute::LoopOnly,
            Self::EveryLayer => Recompute::Full,
            Self::EveryIteration => Recompute::EveryIteration,
        }
    }
}

/// Синтетический провайдер батчей: детерминированные токены, полная маска.
///
/// Замеряет железо, а не данные: настоящий корпус здесь не нужен и только
/// добавил бы дисковый ввод-вывод в измерение.
struct SyntheticProvider {
    batch: usize,
    seq_len: usize,
    vocab: usize,
    device: burn::tensor::Device,
    state: u64,
    epoch: u64,
    tokens_emitted: u64,
    calls: u64,
}

impl SyntheticProvider {
    fn new(batch: usize, seq_len: usize, vocab: usize, device: burn::tensor::Device) -> Self {
        Self {
            batch,
            seq_len,
            vocab,
            device,
            state: 0x2545_F491_4F6C_DD1D,
            epoch: 0,
            tokens_emitted: 0,
            calls: 0,
        }
    }

    /// LCG (Numerical Recipes): дешёвый, детерминированный, без зависимостей.
    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.state >> 33) as u32
    }
}

impl BatchProvider for SyntheticProvider {
    fn next_batch(&mut self) -> std::result::Result<Option<Batch>, TrainError> {
        let n = self.batch * self.seq_len;
        let vocab = self.vocab as u32;
        let mut input = Vec::with_capacity(n);
        let mut targets = Vec::with_capacity(n);
        for _ in 0..n {
            let token = (self.next_u32() % vocab) as i32;
            input.push(token);
            // Цель — сдвиг на единицу: любое отличие от входа допустимо,
            // важна только форма и то, что лосс финитен.
            targets.push((token + 1) % vocab as i32);
        }

        let input = Tensor::<2, Int>::from_data(
            TensorData::new(input, [self.batch, self.seq_len]),
            &self.device,
        );
        let targets = Tensor::<2, Int>::from_data(
            TensorData::new(targets, [self.batch, self.seq_len]),
            &self.device,
        );
        let loss_mask = Tensor::<2>::ones([self.batch, self.seq_len], &self.device);

        self.tokens_emitted += n as u64;
        self.calls += 1;
        // Эпоха «растёт» каждые 100 батчей: тренер использует её для отчётности.
        if self.calls.is_multiple_of(100) {
            self.epoch += 1;
        }

        Ok(Some(Batch {
            input,
            targets,
            loss_mask,
            images: None,
            n_tokens: n,
            epoch: self.epoch,
        }))
    }

    fn epoch(&self) -> u64 {
        self.epoch
    }

    /// У синтетического источника нет позиции в корпусе: батчи он выдумывает.
    fn cursor(&self) -> usize {
        0
    }

    /// Позиционирование синтетическому источнику не нужно и не поддерживается:
    /// молча «прыгнуть в никуда» здесь было бы ложью (замер не воспроизводим).
    fn seek(&mut self, epoch: u64, cursor: usize) -> std::result::Result<(), TrainError> {
        Err(TrainError::Data(format!(
            "синтетический батч-провайдер замера не поддерживает seek({epoch}, {cursor})"
        )))
    }

    fn tokens_emitted(&self) -> u64 {
        self.tokens_emitted
    }
}

/// Выполнить замер.
pub fn run(args: BenchArgs) -> Result<()> {
    // Замер не должен зависеть от дефолтов обучения: seq_len по умолчанию (2048)
    // может не влезать в max_seq_len пресета, а валидация RunConfig это отвергает.
    let mut cfg = match args.config.as_deref() {
        Some(path) => load_run_config(
            Some(path),
            args.preset,
            "bench",
            std::path::Path::new("./runs"),
        )?,
        None => RunConfig {
            name: "bench".to_string(),
            model: args.preset.model(),
            train: TrainConfig::default(),
            rl: None,
            out_dir: "./runs".to_string(),
        },
    };
    cfg.train.seq_len = cfg.train.seq_len.min(cfg.model.max_seq_len);

    // Бенч не должен писать чекпоинты/логи/валидацию: это искажает замер.
    cfg.train.ckpt_every = 0;
    cfg.train.eval_every = 0;
    cfg.train.log_every = 0;
    // Политика рекомпьюта задаётся флагом: замер меряет именно её цену
    // (память против токенов/с, `perf-plan` §2.1-a).
    cfg.train.recompute = args.recompute.policy();
    // План шагов: ровно столько, сколько нужно замеру (валидация RunConfig требует > 0).
    cfg.train.max_steps = args.steps + args.warmup;
    if let Some(v) = args.seq_len {
        cfg.train.seq_len = v;
    }
    if let Some(v) = args.micro_batch {
        cfg.train.micro_batch = v;
    }
    if let Some(v) = args.grad_accum {
        cfg.train.grad_accum = v;
    }
    if cfg.train.seq_len > cfg.model.max_seq_len {
        return Err(anyhow!(
            "--seq-len {} больше max_seq_len {} пресета",
            cfg.train.seq_len,
            cfg.model.max_seq_len
        ));
    }
    validate_run(&cfg).map_err(|e| anyhow!("конфигурация: {e}"))?;

    let params = si_model::estimate_params(&cfg.model);
    let flops_per_token = flops_per_token(&cfg.model, cfg.train.seq_len);
    info!(
        backend = backend::BACKEND_NAME,
        device = %args.device,
        seq_len = cfg.train.seq_len,
        micro_batch = cfg.train.micro_batch,
        grad_accum = cfg.train.grad_accum,
        n_iter = format!("{:?}", iter_plan(&cfg)),
        trainable_m = params.total as f64 / 1e6,
        "старт замера"
    );

    let device = backend::train_device(args.device)?;
    let policy = args.recompute.policy();

    // Рекомпьют меряется сегментным путём `si-model` напрямую: тренер пока
    // политику в модель не передаёт (это правка `si-train/trainer.rs`, файл за
    // R-T2), а математика шага та же — forward → masked CE → backward → AdamW.
    // Когда тренер начнёт передавать политику в модель, эта ветка станет
    // ненужной: `Trainer` сам позовёт `forward_backward_recompute` и получит и
    // предохранитель, и накопление градиентов.
    let measurement = if policy == Recompute::None {
        measure_plain(&cfg, &device, &args)?
    } else {
        measure_recompute(&cfg, &device, &args, policy)?
    };

    let elapsed = measurement.elapsed;
    let tokens = measurement.tokens;
    if elapsed <= 0.0 || tokens == 0 {
        // Все шаги могли быть пропущены предохранителем памяти (`--memory-budget-mib`):
        // это не «вырожденный» замер, а сообщение о том, что конфигурация не
        // влезает в заданный бюджет.
        return Err(anyhow!(
            "замер вырожден: {tokens} токенов за {elapsed:.3} с (пропущено шагов: {})",
            measurement.skipped_steps
        ));
    }

    let tokens_per_sec = tokens as f64 / elapsed;
    let tflops = tokens_per_sec * flops_per_token / 1e12;
    let seconds_per_hour = 3_600.0;

    println!("бэкенд:        {} ({})", backend::BACKEND_NAME, args.device);
    println!(
        "модель:        seq_len {}, micro_batch {}, grad_accum {} => {} токенов/шаг",
        cfg.train.seq_len,
        cfg.train.micro_batch,
        cfg.train.grad_accum,
        cfg.train.tokens_per_step()
    );
    // План рекомпьюта строится по конфигурации, без инициализации модели.
    let plan = RecomputePlan::with_policy(&cfg.model, policy)
        .map(|p| p.describe())
        .unwrap_or_else(|e| format!("<{e}>"));
    println!("рекомпьют:     {} [{}]", policy_name(policy), plan);
    let trainable = params.trainable(&cfg.model);
    println!(
        "параметры:     {:.1}M trainable / {:.1}M в графе (из них vision {:.1}M, заморожен)",
        trainable as f64 / 1e6,
        params.total as f64 / 1e6,
        params.vision as f64 / 1e6
    );
    println!(
        "счёт на токен: {:.3} GFLOP (forward+backward, аналитически)",
        flops_per_token / 1e9
    );
    if let Some(eq) = &measurement.equivalence {
        println!(
            "эквивалентн.:  none vs {}: лосс {}, градиенты rel = {:.2e} (побитово {}/{}; \
             шум бэкенда none-vs-none = {:.2e})",
            eq.policy,
            if eq.loss_bitwise {
                "побитово"
            } else {
                "РАСХОЖДЕНИЕ"
            },
            eq.max_rel,
            eq.exact,
            eq.compared,
            eq.noise_rel
        );
    }
    if let Some(peak) = &measurement.peak {
        println!(
            "память (пик):  {:.0} MiB (пик страниц пула; в шаге bytes_reserved до {:.0} MiB, \
             live {:.0} MiB, padding {:.0} KiB = {:.2}%)",
            measurement.peak_page as f64 / (1024.0 * 1024.0),
            peak.bytes_reserved as f64 / (1024.0 * 1024.0),
            peak.bytes_in_use as f64 / (1024.0 * 1024.0),
            peak.bytes_padding as f64 / 1024.0,
            peak.padding_share() * 100.0,
        );
    } else {
        println!("память (пик):  бэкенд не отчитывается о пуле");
    }
    println!(
        "память шага:   очисток пула {}, пропущено шагов {} (предохранитель памяти)",
        measurement.memory_cleanups, measurement.skipped_steps
    );
    println!(
        "замер:         {} шагов, {} токенов за {:.2} с",
        args.steps, tokens, elapsed
    );
    println!("пропускная:    {:.0} токенов/с", tokens_per_sec);
    println!("производит.:   {:.2} TFLOP/s эффективно", tflops);
    if args.peak_tflops > 0.0 {
        println!(
            "MFU:           {:.1}% от пика {:.0} TFLOP/s",
            tflops / args.peak_tflops * 100.0,
            args.peak_tflops
        );
    }
    if measurement.losses.is_empty() {
        println!("лосс (средн.): нет измеренных шагов (все пропущены предохранителем)");
    } else {
        let mean_loss = measurement.losses.iter().sum::<f64>() / measurement.losses.len() as f64;
        println!(
            "лосс (средн.): {mean_loss:.4} (perplexity {:.2})",
            mean_loss.exp()
        );
    }
    println!();
    let horizon = args.hours * seconds_per_hour;
    let tokens_horizon = tokens_per_sec * horizon;
    let steps_horizon = tokens_horizon / cfg.train.tokens_per_step() as f64;
    println!(
        "за {:.1} ч: {:.1}M токенов, ~{:.0} шагов, ~{:.1} эпох по бюджету {}",
        args.hours,
        tokens_horizon / 1e6,
        steps_horizon,
        tokens_horizon / cfg.train.tokens_budget.max(1) as f64,
        cfg.train.tokens_budget
    );
    println!(
        "токенов на параметр за горизонт: {:.1} (Chinchilla-ориентир ≈ 20)",
        tokens_horizon / trainable as f64
    );
    Ok(())
}

/// Итог замера (общий для обоих путей меры).
struct Measurement {
    /// Сколько токенов прошло через модель за замер.
    tokens: u64,
    /// Длительность замера, с.
    elapsed: f64,
    /// Лоссы шагов замера.
    losses: Vec<f64>,
    /// Снимок памяти пула в шаге с максимальным `bytes_reserved`
    /// (`None` — бэкенд не отчитывается).
    peak: Option<MemorySnapshot>,
    /// Исторический пик страниц пула (`Σ pages_peak · page_size`) за замер.
    ///
    /// Два числа нужны потому, что они отвечают на разные вопросы:
    /// `peak.bytes_reserved` — объём пула **в шаге** (снят после
    /// `memory_cleanup`, поэтому это нижняя оценка живого объёма), а `peak_page`
    /// очисткой не сбрасывается и потому сопоставим между политиками
    /// рекомпьюта.
    peak_page: u64,
    /// Сверка с путём без рекомпьюта (только для рекомпьют-ветки).
    equivalence: Option<Equivalence>,
    /// Шагов пропущено предохранителем памяти (`Trainer::skipped_steps`).
    ///
    /// У рекомпьют-ветки всегда `0`: она не идёт через `Trainer`, и предохранитель
    /// там не применяется.
    skipped_steps: u64,
    /// Сколько раз вызывался `memory_cleanup()` (`Trainer::memory_cleanups`).
    memory_cleanups: u64,
}

/// Итог сверки `Recompute::None` и выбранной политики.
struct Equivalence {
    /// Политика, с которой сверялись.
    policy: &'static str,
    /// Значение лосса совпало побитово.
    loss_bitwise: bool,
    /// Максимальное относительное расхождение градиентов.
    max_rel: f64,
    /// Сколько параметров совпало побитово.
    exact: usize,
    /// Сколько параметров сверено.
    compared: usize,
    /// «Шум» бэкенда: расхождение двух прогонов **одного и того же** пути без
    /// рекомпьюта. Атомарные свёртки на CUDA не гарантируют побитового
    /// повторения между запусками, поэтому это и есть нижняя граница, ниже
    /// которой расхождение рекомпьюта трактовать нечего.
    noise_rel: f64,
}

/// Максимум двух снимков памяти по `bytes_reserved` (текущий объём пула).
///
/// Именно `bytes_reserved`, а не [`MemorySnapshot::peak_bytes`]: `pages_peak`
/// живёт всё время жизни пула и включает разовые прогоны (например эталонный
/// `Recompute::None` перед сверкой), поэтому как «пик шага» он некорректен.
fn max_peak(
    current: Option<MemorySnapshot>,
    next: Option<MemorySnapshot>,
) -> Option<MemorySnapshot> {
    match (current, next) {
        (Some(a), Some(b)) => Some(if b.bytes_reserved > a.bytes_reserved {
            b
        } else {
            a
        }),
        (Some(a), None) => Some(a),
        (None, b) => b,
    }
}

/// Замер обычным путём тренера (`Recompute::None`).
fn measure_plain(cfg: &RunConfig, device: &Device, args: &BenchArgs) -> Result<Measurement> {
    let mut trainer = Trainer::new(cfg.clone(), device.clone()).map_err(|e| anyhow!("{e}"))?;
    if args.memory_budget_mib > 0 {
        trainer.set_memory_budget_bytes(args.memory_budget_mib * 1024 * 1024);
        info!(
            memory_budget_mib = args.memory_budget_mib,
            "бюджет VRAM для предохранителя задан вручную"
        );
    }
    let mut provider = SyntheticProvider::new(
        cfg.train.micro_batch,
        cfg.train.seq_len,
        cfg.model.vocab_size,
        device.clone(),
    );

    // Прогрев: первая инициализация ядер и аллокаторов не должна попасть в замер.
    for _ in 0..args.warmup {
        trainer
            .train_step(&mut provider)
            .map_err(|e| anyhow!("{e}"))?;
    }

    let start = Instant::now();
    let mut tokens = 0u64;
    let mut losses = Vec::with_capacity(args.steps);
    let mut peak = None;
    let mut peak_page = 0u64;
    for _ in 0..args.steps {
        let stats = trainer
            .train_step(&mut provider)
            .map_err(|e| anyhow!("{e}"))?;
        tokens += stats.tokens;
        // Пропущенный предохранителем шаг лосса не имеет (`NaN`): в средний лосс
        // он не идёт, но в отчёте виден отдельным счётчиком.
        if !stats.skipped {
            losses.push(stats.loss);
        }
        // Снимок берётся из статистики шага: он снят уже **после**
        // `memory_cleanup()`, поэтому `pages_peak_bytes` в нём — исторический
        // пик шага, а не только текущее состояние пула.
        let snapshot = stats.memory.or_else(|| trainer.memory_snapshot());
        peak_page = peak_page.max(snapshot.map_or(0, |s| s.pages_peak_bytes));
        peak = max_peak(peak, snapshot);
    }
    let elapsed = start.elapsed().as_secs_f64();
    Ok(Measurement {
        tokens,
        elapsed,
        losses,
        peak,
        peak_page,
        equivalence: None,
        skipped_steps: trainer.skipped_steps(),
        memory_cleanups: trainer.memory_cleanups(),
    })
}

/// Замер сегментным рекомпьютом (`si-model::SpatialIntel::forward_backward_recompute`).
///
/// Один микро-батч на шаг оптимизатора (`grad_accum` не применяется: накопление
/// градиентов — логика тренера, см. `perf-plan` §2.1-c), клип нормы и
/// предохранитель памяти (`--memory-budget-mib`) тоже: они живут в тренере.
/// Математика шага та же, что в `si_train::trainer::Trainer::train_step`,
/// поэтому ток/с и пик сопоставимы с путём без рекомпьюта **по токенам**, а не
/// по числу микро-батчей на шаг.
fn measure_recompute(
    cfg: &RunConfig,
    device: &Device,
    args: &BenchArgs,
    policy: Recompute,
) -> Result<Measurement> {
    // Модель в `Option`: `ModuleOptimizer::step` принимает владение, а модель
    // (143.9M параметров) нельзя переинициализировать на каждом шаге — это была
    // бы подмена замера инициализацией весов.
    let mut model: Option<SpatialIntel> = Some(SpatialIntel::init(&cfg.model, device));
    let mut optimizer = AdamWConfig::new()
        .with_beta_1(cfg.train.beta1 as f32)
        .with_beta_2(cfg.train.beta2 as f32)
        .with_epsilon(cfg.train.eps as f32)
        .with_weight_decay(cfg.train.weight_decay as f32)
        .init();
    let mut provider = SyntheticProvider::new(
        cfg.train.micro_batch,
        cfg.train.seq_len,
        cfg.model.vocab_size,
        device.clone(),
    );
    let n_iter = cfg.model.rec.enabled.then_some(cfg.model.rec.n_iter_train);
    let total_steps = args.steps + args.warmup;

    // Прогрев: первая инициализация ядер и аллокаторов не попадает в замер.
    for step in 0..args.warmup {
        let lr = cfg.train.lr_at(step, total_steps);
        train_segment_step(
            &mut model,
            &mut optimizer,
            &cfg.model,
            &mut provider,
            n_iter,
            policy,
            lr,
            device,
        )?;
    }

    let start = Instant::now();
    let mut tokens = 0u64;
    let mut losses = Vec::with_capacity(args.steps);
    let mut peak = None;
    let mut peak_page = 0u64;
    for step in 0..args.steps {
        let lr = cfg.train.lr_at(args.warmup + step, total_steps);
        let (loss, n_tokens) = train_segment_step(
            &mut model,
            &mut optimizer,
            &cfg.model,
            &mut provider,
            n_iter,
            policy,
            lr,
            device,
        )?;
        tokens = tokens.saturating_add(n_tokens);
        losses.push(loss);
        let snapshot = pool_snapshot(device);
        peak_page = peak_page.max(snapshot.map_or(0, |s| s.pages_peak_bytes));
        peak = max_peak(peak, snapshot);
    }
    let elapsed = start.elapsed().as_secs_f64();

    // Сверка эквивалентности — **после** замера: эталонный прогон
    // `Recompute::None` имеет свой, гораздо больший пик, и до замера он портил
    // бы `pages_peak` пула.
    let probe = provider
        .next_batch()
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| anyhow!("провайдер не выдал батч для сверки"))?;
    // Сверка идёт на **первом сэмпле** батча: эталонный путь (без рекомпьюта)
    // держит всё дерево активаций, и при micro_batch ≥ 4 он не влезает в карту —
    // тогда замер падал бы не из-за политики, а из-за самой сверки.
    let probe = truncate_batch(probe, 1)?;
    let model_ref = model
        .as_ref()
        .ok_or_else(|| anyhow!("модель изъята перед сверкой"))?;
    let equivalence = Some(check_equivalence(
        model_ref, &cfg.model, &probe, n_iter, policy,
    ));

    Ok(Measurement {
        tokens,
        elapsed,
        losses,
        peak,
        peak_page,
        equivalence,
        // Рекомпьют-ветка идёт мимо `Trainer`: предохранителя и его счётчиков нет.
        skipped_steps: 0,
        memory_cleanups: 0,
    })
}

/// Один шаг «forward → cross-entropy → сегментный backward → AdamW».
///
/// Возвращает `(значение лосса, токенов в батче)`.
#[allow(clippy::too_many_arguments)]
fn train_segment_step(
    model: &mut Option<SpatialIntel>,
    optimizer: &mut ModuleOptimizer,
    model_cfg: &ModelConfig,
    provider: &mut SyntheticProvider,
    n_iter: Option<usize>,
    policy: Recompute,
    lr: f64,
    device: &Device,
) -> Result<(f64, u64)> {
    let batch = provider
        .next_batch()
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| anyhow!("провайдер не выдал батч"))?;
    let n_tokens = batch.n_tokens as u64;
    let (input, images) = (batch.input, batch.images);
    let (targets, loss_mask) = (batch.targets, batch.loss_mask);
    let borrowed = model
        .as_ref()
        .ok_or_else(|| anyhow!("модель изъята перед шагом"))?;
    let (loss, grads) =
        borrowed.forward_backward_recompute(input, images, n_iter, model_cfg, policy, |logits| {
            masked_cross_entropy(logits, targets, loss_mask)
                .expect("cross-entropy по валидным формам батча")
        });
    // Модель забирается и возвращается: `step` в 0.22 принимает владение.
    let taken = model
        .take()
        .ok_or_else(|| anyhow!("модель изъята перед шагом оптимизатора"))?;
    *model = Some(optimizer.step(lr, taken, grads));
    // «Детерминированное освобождение» — явная очистка пула (perf-mem-ce §1.2).
    device.memory_cleanup();
    let _ = device;
    Ok((loss as f64, n_tokens))
}

/// Оставить в батче первые `keep` сэмплов.
///
/// Нужно сверке эквивалентности: эталонный путь без рекомпьюта при большом
/// `micro_batch` не влезает в память карты, а сравнивать политики можно и на
/// одном сэмпле — математика от размера батча не зависит.
fn truncate_batch(batch: Batch, keep: usize) -> Result<Batch> {
    let rows = batch.input.dims()[0];
    if rows <= keep {
        return Ok(batch);
    }
    let input = batch.input.narrow(0, 0, keep);
    let targets = batch.targets.narrow(0, 0, keep);
    let loss_mask = batch.loss_mask.narrow(0, 0, keep);
    let images = batch.images.map(|img| img.narrow(0, 0, keep));
    let n_tokens = batch.n_tokens / rows.max(1) * keep;
    Ok(Batch {
        input,
        targets,
        loss_mask,
        images,
        n_tokens,
        epoch: batch.epoch,
    })
}

/// Сверить лосс и градиенты `Recompute::None` с выбранной политикой.
fn check_equivalence(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    batch: &Batch,
    n_iter: Option<usize>,
    policy: Recompute,
) -> Equivalence {
    let (input, targets, loss_mask) = (
        batch.input.clone(),
        batch.targets.clone(),
        batch.loss_mask.clone(),
    );
    let run = |p: Recompute| {
        model.forward_backward_recompute(input.clone(), None, n_iter, cfg, p, |logits| {
            masked_cross_entropy(logits, targets.clone(), loss_mask.clone())
                .expect("cross-entropy по валидным формам батча")
        })
    };
    let (loss_plain, grads_plain) = run(Recompute::None);
    let (_, grads_again) = run(Recompute::None);
    let noise = compare_gradients(model, &grads_plain, &grads_again);
    let (loss_policy, grads_policy) = run(policy);
    let diff = compare_gradients(model, &grads_plain, &grads_policy);
    Equivalence {
        policy: policy_name(policy),
        loss_bitwise: loss_plain.to_bits() == loss_policy.to_bits(),
        max_rel: diff.max_rel,
        exact: diff.exact,
        compared: diff.compared,
        noise_rel: noise.max_rel,
    }
}

/// Имя политики для вывода.
fn policy_name(policy: Recompute) -> &'static str {
    match policy {
        Recompute::None => "none",
        Recompute::LoopOnly => "loop-only",
        Recompute::Full => "every-layer",
        Recompute::EveryIteration => "every-iteration",
    }
}

/// План числа итераций loop-а на шаг (для лога).
fn iter_plan(cfg: &RunConfig) -> Option<usize> {
    cfg.model.rec.enabled.then_some(cfg.model.rec.n_iter_train)
}

/// Аналитическая оценка FLOPs на токен для обучения (forward + backward).
///
/// Считается по фактическому плану исполнения блоков: блоки core прогоняются
/// `R` раз, поэтому «эффективная глубина» больше числа физических слоёв.
fn flops_per_token(cfg: &ModelConfig, seq_len: usize) -> f64 {
    let d = cfg.d_model as f64;
    let h = cfg.gdn.n_heads as f64;
    let conv = cfg.gdn.conv_kernel as f64;
    let dca_slots = cfg.dca.history_len(cfg.n_layers) as f64;

    // параметры микера: q,k,v,b,w + f + o_proj (+gate)
    let gdn = 5.0 * d * d + d * h + 3.0 * d * conv + if cfg.gdn.output_gate { d * d } else { 0.0 };
    let attn_proj = d * d + 2.0 * d * (cfg.n_kv_heads as f64 * cfg.head_dim as f64) + d * d;
    let mlp = match cfg.mlp.kind {
        si_core::config::MlpKind::SwiGlu => 3.0 * d * cfg.mlp.hidden as f64,
        si_core::config::MlpKind::Gelu => 2.0 * d * cfg.mlp.hidden as f64,
    };
    let dca = dca_slots * (d * d + 2.0 * d) + 4.0 * d * d;
    let r = if cfg.rec.enabled {
        cfg.rec.n_iter_train as f64
    } else {
        1.0
    };
    let seq = seq_len as f64;

    let mut forward = 0.0;
    for i in 0..cfg.n_layers {
        let is_attn = cfg.is_full_attention(i);
        let mut per_token = 2.0 * ((if is_attn { attn_proj } else { gdn }) + mlp);
        if cfg.dca.enabled && i > 0 {
            per_token += 2.0 * dca;
        }
        if is_attn {
            // QK^T + AV: 2 × 2 × seq × d на токен.
            per_token += 4.0 * seq * d;
        }
        let passes = if cfg.rec.enabled && cfg.is_core_layer(i) {
            r
        } else {
            1.0
        };
        forward += per_token * passes;
    }
    // backward ≈ 2× forward.
    3.0 * forward
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flops_grow_with_sequence_and_loop() {
        let mut cfg = ModelConfig::prototype();
        let short = flops_per_token(&cfg, 128);
        let long = flops_per_token(&cfg, 1024);
        assert!(long > short, "более длинный контекст стоит дороже");

        cfg.rec.enabled = true;
        cfg.rec.core_start = 2;
        cfg.rec.core_end = 5;
        cfg.rec.n_iter_train = 4;
        let looped = flops_per_token(&cfg, 128);
        assert!(
            looped > short,
            "loop-модель дороже на тех же слоях: {looped} vs {short}"
        );
    }

    #[test]
    fn synthetic_provider_is_deterministic() {
        let device = burn::tensor::Device::flex();
        let mut a = SyntheticProvider::new(1, 4, 16, device.clone());
        let mut b = SyntheticProvider::new(1, 4, 16, device);
        let x = a.next_batch().unwrap().unwrap();
        let y = b.next_batch().unwrap().unwrap();
        assert_eq!(
            x.input.into_data().try_to_vec_as::<i32>().unwrap(),
            y.input.into_data().try_to_vec_as::<i32>().unwrap()
        );
        assert_eq!(x.n_tokens, 4);
    }
}
