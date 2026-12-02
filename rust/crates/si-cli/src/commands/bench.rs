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

use anyhow::{anyhow, Result};
use burn::tensor::{Int, Tensor, TensorData};
use si_core::config::{ModelConfig, Recompute, RunConfig, TrainConfig};
use si_train::data_loader::{Batch, BatchProvider};
use si_train::error::TrainError;
use si_train::trainer::{Trainer, validate_run};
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

    fn tokens_emitted(&self) -> u64 {
        self.tokens_emitted
    }
}

/// Выполнить замер.
pub fn run(args: BenchArgs) -> Result<()> {
    // Замер не должен зависеть от дефолтов обучения: seq_len по умолчанию (2048)
    // может не влезать в max_seq_len пресета, а валидация RunConfig это отвергает.
    let mut cfg = match args.config.as_deref() {
        Some(path) => load_run_config(Some(path), args.preset, "bench", std::path::Path::new("./runs"))?,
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
    // Замер меряет «сырой» шаг: recompute выключен (он влияет на память, не на FLOPs).
    cfg.train.recompute = Recompute::None;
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
    let mut trainer = Trainer::new(cfg.clone(), device.clone()).map_err(|e| anyhow!("{e}"))?;
    let mut provider = SyntheticProvider::new(
        cfg.train.micro_batch,
        cfg.train.seq_len,
        cfg.model.vocab_size,
        device,
    );

    // Прогрев: первая инициализация ядер и аллокаторов не должна попасть в замер.
    for _ in 0..args.warmup {
        trainer.train_step(&mut provider).map_err(|e| anyhow!("{e}"))?;
    }

    let start = Instant::now();
    let mut tokens = 0u64;
    let mut losses = Vec::with_capacity(args.steps);
    for _ in 0..args.steps {
        let stats = trainer.train_step(&mut provider).map_err(|e| anyhow!("{e}"))?;
        tokens += stats.tokens;
        losses.push(stats.loss);
    }
    let elapsed = start.elapsed().as_secs_f64();

    if elapsed <= 0.0 || tokens == 0 {
        return Err(anyhow!("замер вырожден: {tokens} токенов за {elapsed:.3} с"));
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
    println!("замер:         {} шагов, {} токенов за {:.2} с", args.steps, tokens, elapsed);
    println!("пропускная:    {:.0} токенов/с", tokens_per_sec);
    println!("производит.:   {:.2} TFLOP/s эффективно", tflops);
    if args.peak_tflops > 0.0 {
        println!(
            "MFU:           {:.1}% от пика {:.0} TFLOP/s",
            tflops / args.peak_tflops * 100.0,
            args.peak_tflops
        );
    }
    let mean_loss = losses.iter().sum::<f64>() / losses.len() as f64;
    println!("лосс (средн.): {mean_loss:.4} (perplexity {:.2})", mean_loss.exp());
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
    let gdn = 5.0 * d * d
        + d * h
        + 3.0 * d * conv
        + if cfg.gdn.output_gate { d * d } else { 0.0 };
    let attn_proj = d * d
        + 2.0 * d * (cfg.n_kv_heads as f64 * cfg.head_dim as f64)
        + d * d;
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
