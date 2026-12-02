//! Шаг обучения SFT: forward → masked cross-entropy → backward → clip → step.
//!
//! ## Что именно делает тренер
//!
//! 1. **Бюджет шагов** — [`TrainConfig::steps_from_budget`] (`max_steps`, иначе
//!    `tokens_budget / токенов-за-шаг`), SPEC §9.
//! 2. **LR** — [`TrainConfig::lr_at`] (warmup + cosine/constant/inv-sqrt).
//! 3. **Gradient accumulation** — `TrainConfig::grad_accum` микро-батчей на один
//!    оптимизационный шаг. Реализовано как сумма лоссов микро-батчей с весом
//!    `1/grad_accum`: математически это ровно усреднение градиентов
//!    (grad = ∂/∂θ Σ L_i / k), что и есть accumulation. Отличие от
//!    «классического» accumulation только в памяти: граф держит все
//!    микро-батчи сразу, поэтому для 8 GB (SPEC §13.2) включается
//!    `Recompute::LoopOnly`. Обратное (пошаговый backward + слияние
//!    `GradientsParams`) в 0.22 возможно (`GradientsAccumulator`, [TRAIN] §3.8),
//!    но дороже по памяти графа; выбрана форма, не меняющая оптимизацию.
//! 4. **Clip по норме** — `grad_clip` из конфигурации (SPEC §13.1). Реализован
//!    своим проходом по `GradientsParams` (см. [`clip_gradients`]): в Burn 0.22
//!    `GradientsParams::clip_by_norm` больше нет, а встроенный
//!    `GradientClipping::Norm` оптимизатора режет **каждый тензор** отдельно —
//!    это другая математика (глобальная норма ≠ набор тензорных норм), поэтому
//!    выбран собственный глобальный клип.
//! 5. **Логирование/валидация/чекпоинты** — по `log_every` / `eval_every` /
//!    `ckpt_every`.
//!
//! ## Recurrent loop (THEORY §2)
//!
//! * `warmup_steps >= 1000` обязателен: иначе exit-gate схлопывается, и это не
//!   видно по LM-loss. Нарушение — [`TrainError::LoopWarmup`], а не warning.
//! * Число итераций на шаге: при `randomize_iterations` — равномерно из
//!   `iter_choices` (`R = 1` исключён конфигурацией), иначе `n_iter_train`.
//! * На валидации — `n_iter_eval` (проверка экстраполяции по глубине).
//!
//! ## Детерминизм
//!
//! Случайность счётная: номер итерации на шаге `s` — функция
//! `derive_seed(seed, КАНАЛ_ИТЕРАЦИЙ, s)`. Поэтому `resume` не зависит от того,
//! успел ли ГПСЧ продвинуться внутри шага, и совпадает при повторном запуске
//! с того же шага.

use std::path::PathBuf;
use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Int, Tensor};
use si_core::config::{ModelConfig, Recompute, RunConfig};
use si_core::rng::{SplitMix64, derive_seed};
use si_model::SpatialIntel;
use tracing::{info, warn};

use crate::checkpoint::{
    Checkpoint, CheckpointManager, CheckpointMeta, OptimizerState, cfg_hash,
};
use crate::data_loader::{Batch, BatchProvider};
use crate::error::{MIN_LOOP_WARMUP, Result, TrainError};
use crate::recompute::RecomputePlan;

/// Канал `derive_seed` для числа итераций цикла.
const CHANNEL_ITERATIONS: u64 = 0x1D;

/// Верхняя граница числа батчей на одну валидацию по умолчанию.
///
/// Валидация — не обучение: 32 батча по `micro_batch × seq_len` дают статистику
/// лосса лучше, чем полный проход, при 8 GB VRAM (SPEC §13.2).
pub const DEFAULT_EVAL_BATCHES: usize = 32;

/// Статистика одного оптимизационного шага.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct StepStats {
    /// Номер шага (0-based).
    pub step: usize,
    /// Средний masked cross-entropy лосс по микро-батчам шага.
    pub loss: f64,
    /// Perplexity (`exp(loss)`).
    pub perplexity: f64,
    /// Learning rate, применённый на этом шаге.
    pub lr: f64,
    /// Участвовавших в лоссе токенов.
    pub tokens: u64,
    /// Число батчей на эпоху, из которой пришли данные.
    pub epoch: u64,
    /// Число итераций цикла на шаге (`None` — loop выключен).
    pub n_iter: Option<usize>,
    /// Длительность шага, мс.
    pub elapsed_ms: u64,
    /// Пропускная способность шага, токенов/с.
    pub tokens_per_sec: f64,
}

/// Итог валидации.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct EvalStats {
    /// Средний masked cross-entropy лосс.
    pub loss: f64,
    /// Perplexity (`exp(loss)`).
    pub perplexity: f64,
    /// Токенов в валидации.
    pub n_tokens: u64,
    /// Батчей в валидации.
    pub n_batches: usize,
}

/// Итог прогона обучения.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct TrainSummary {
    /// Сделано оптимизационных шагов.
    pub steps: usize,
    /// Токенов просмотрено.
    pub tokens_seen: u64,
    /// Лосс последнего шага.
    pub last_loss: f64,
    /// Лучшая валидационная perplexity (если валидация шла).
    pub best_eval_ppl: Option<f64>,
    /// Время прогона, мс.
    pub wall_ms: u64,
}

/// Проверить конфигурацию запуска до инициализации модели.
///
/// Отдельная функция, потому что все эти правила — про конфигурацию, а не про
/// железо: их нужно уметь проверять в CI и в `si-cli train --dry-run` без GPU.
///
/// Ловятся:
/// * нарушение [`RunConfig::validate`] / [`TrainConfig::validate`];
/// * `warmup_steps < 1000` при включённом loop (THEORY §2);
/// * `Recompute::LoopOnly` при выключенном loop;
/// * `bf16` при `state_f32 = false` (THEORY §2);
/// * `grad_accum == 0`, `micro_batch == 0`, пустой бюджет.
pub fn validate_run(cfg: &RunConfig) -> Result<()> {
    cfg.validate()?;
    cfg.train.validate()?;

    let rec = &cfg.model.rec;
    if rec.enabled && cfg.train.warmup_steps < MIN_LOOP_WARMUP {
        return Err(TrainError::LoopWarmup {
            got: cfg.train.warmup_steps,
        });
    }
    if cfg.train.grad_accum == 0 {
        return Err(TrainError::Config(
            "grad_accum = 0: оптимизационный шаг нечем накопить".into(),
        ));
    }
    if cfg.train.micro_batch == 0 {
        return Err(TrainError::Config("micro_batch = 0".into()));
    }
    if matches!(cfg.train.recompute, Recompute::LoopOnly) && !rec.enabled {
        return Err(TrainError::Config(
            "recompute = LoopOnly при rec.enabled = false: пересчитывать нечего; \
             выберите None или Full"
                .into(),
        ));
    }
    if cfg.train.bf16 && !cfg.model.gdn.state_f32 {
        return Err(TrainError::Config(
            "bf16 = true требует gdn.state_f32 = true (THEORY §2): \
             state линейного внимания не должен накапливаться в bf16"
                .into(),
        ));
    }
    if cfg.train.grad_clip.is_finite() && cfg.train.grad_clip < 0.0 {
        return Err(TrainError::Config(format!(
            "grad_clip = {} отрицателен",
            cfg.train.grad_clip
        )));
    }
    if cfg.train.steps_from_budget() == 0 {
        return Err(TrainError::Config(
            "бюджет токенов даёт 0 шагов: проверьте tokens_budget/max_steps".into(),
        ));
    }
    // План рекомпьюта тоже проверяется здесь: он зависит только от конфигурации.
    let _ = RecomputePlan::with_policy(&cfg.model, cfg.train.recompute)?;
    Ok(())
}

/// Тренер SFT.
///
/// Не-generic: в Burn 0.22 бэкенда в типах нет, autodiff включается на
/// устройстве ([`Device::autodiff`]), и тренер держит это устройство полем
/// (решение D4 плана миграции). Поэтому модель, тензоры и шаги оптимизатора —
/// без параметров типа.
///
/// Модель хранится в `Option`, потому что `ModuleOptimizer::step` и
/// `Module::into_record` потребляют модуль по значению (так устроен Burn);
/// изъятие модели зафиксировано отдельной ошибкой [`TrainError::Model`], чтобы
/// паника была невозможна.
pub struct Trainer {
    cfg: RunConfig,
    cfg_hash: String,
    total_steps: usize,
    step: usize,
    tokens_seen: u64,
    model: Option<SpatialIntel>,
    optimizer: ModuleOptimizer,
    recompute: RecomputePlan,
    /// Счётное состояние ГПСЧ: `derive_seed(seed, КАНАЛ_ИТЕРАЦИЙ, step)`.
    rng_state: u64,
    device: Device,
    ckpt_dir: Option<PathBuf>,
    best_eval_ppl: Option<f64>,
    history: Vec<StepStats>,
}

impl std::fmt::Debug for Trainer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trainer")
            .field("run", &self.cfg.name)
            .field("step", &self.step)
            .field("total_steps", &self.total_steps)
            .field("tokens_seen", &self.tokens_seen)
            .field("cfg_hash", &self.cfg_hash)
            .field("recompute", &self.recompute.describe())
            .field("best_eval_ppl", &self.best_eval_ppl)
            .finish_non_exhaustive()
    }
}

impl Trainer {
    /// Создать тренер: проверить конфигурацию, инициализировать модель и AdamW.
    ///
    /// Все проверки вынесены в [`validate_run`], чтобы их можно было
    /// протестировать без GPU и без создания тензоров.
    ///
    /// `device` обязан быть устройством с включённым autodiff
    /// ([`Device::autodiff`], [TRAIN] §4.2): иначе `backward()` паникует на
    /// untracked-тензоре. Проверка стоит здесь, на единственной границе
    /// создания тренера, и превращает панику в понятную ошибку.
    pub fn new(cfg: RunConfig, device: Device) -> Result<Self> {
        validate_run(&cfg)?;
        if !device.is_autodiff() {
            return Err(TrainError::Config(
                "тренеру нужно устройство с autodiff: передайте device.autodiff() \
                 (иначе backward() упадёт на untracked-тензоре)"
                    .into(),
            ));
        }
        debug_assert!(
            device.is_autodiff(),
            "Trainer::new требует device.autodiff() (Burn 0.22, [TRAIN] §4.2)"
        );

        let rec = &cfg.model.rec;
        let total_steps = cfg.train.steps_from_budget();
        let recompute = RecomputePlan::with_policy(&cfg.model, cfg.train.recompute)?;
        let hash = cfg_hash(&cfg)?;

        // Гиперпараметры в `TrainConfig` — f64 (они же в мете и в отчётах),
        // а `AdamWConfig` 0.22 принимает f32: сужаем на границе, как и раньше.
        let optimizer = AdamWConfig::new()
            .with_beta_1(cfg.train.beta1 as f32)
            .with_beta_2(cfg.train.beta2 as f32)
            .with_epsilon(cfg.train.eps as f32)
            .with_weight_decay(cfg.train.weight_decay as f32)
            .init();

        let model = SpatialIntel::init(&cfg.model, &device);
        let ckpt_dir = Some(PathBuf::from(&cfg.out_dir).join("ckpt"));
        let rng_state = derive_seed(cfg.train.seed, CHANNEL_ITERATIONS, 0);

        info!(
            run = %cfg.name,
            total_steps,
            tokens_budget = cfg.train.tokens_budget,
            tokens_per_step = cfg.train.tokens_per_step(),
            grad_accum = cfg.train.grad_accum,
            warmup = cfg.train.warmup_steps,
            loop = rec.enabled,
            n_iter_train = rec.n_iter_train,
            cfg_hash = %hash,
            "тренер инициализирован"
        );
        if cfg.train.bf16 {
            info!("bf16-вычисления: master-веса fp32 (SPEC §13.1)");
        }
        if let Some(v) = &cfg.model.vision {
            let total = cfg.train.seq_len.saturating_add(v.n_visual_tokens());
            if total > cfg.model.max_seq_len {
                warn!(
                    seq_len = cfg.train.seq_len,
                    n_visual = v.n_visual_tokens(),
                    max_seq_len = cfg.model.max_seq_len,
                    "мультимодальный батч не поместится в контекст: уменьшите train.seq_len                      (текстовые батчи при этом работают)"
                );
            }
        }

        Ok(Self {
            cfg,
            cfg_hash: hash,
            total_steps,
            step: 0,
            tokens_seen: 0,
            model: Some(model),
            optimizer,
            recompute,
            rng_state,
            device,
            ckpt_dir,
            best_eval_ppl: None,
            history: Vec::new(),
        })
    }

    /// Конфигурация запуска.
    pub fn config(&self) -> &RunConfig {
        &self.cfg
    }

    /// Конфигурация модели.
    pub fn model_config(&self) -> &ModelConfig {
        &self.cfg.model
    }

    /// Хэш конфигурации (см. [`crate::checkpoint::cfg_hash`]).
    pub fn cfg_hash(&self) -> &str {
        &self.cfg_hash
    }

    /// Текущий шаг.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Всего шагов по бюджету.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Просмотрено токенов.
    pub fn tokens_seen(&self) -> u64 {
        self.tokens_seen
    }

    /// План рекомпьюта (для логов и отчёта об абляции).
    pub fn recompute_plan(&self) -> &RecomputePlan {
        &self.recompute
    }

    /// История шагов (в памяти; для отчётов и графиков).
    pub fn history(&self) -> &[StepStats] {
        &self.history
    }

    /// Лучшая валидационная perplexity.
    pub fn best_eval_ppl(&self) -> Option<f64> {
        self.best_eval_ppl
    }

    /// Модель (для экспорта/оценки).
    pub fn model(&self) -> Result<&SpatialIntel> {
        self.model
            .as_ref()
            .ok_or_else(|| TrainError::Model("модель изъята из тренера".into()))
    }

    /// Переопределить каталог чекпоинтов (по умолчанию `out_dir/ckpt`).
    pub fn set_checkpoint_dir(&mut self, dir: impl Into<PathBuf>) {
        self.ckpt_dir = Some(dir.into());
    }

    /// LR текущего шага.
    fn lr_at(&self, step: usize) -> f64 {
        self.cfg.train.lr_at(step, self.total_steps)
    }

    /// Число итераций цикла для текущего шага (`None` — loop выключен).
    fn n_iter_for_step(&mut self) -> Option<usize> {
        let rec = &self.cfg.model.rec;
        if !rec.enabled {
            return None;
        }
        self.rng_state = derive_seed(self.cfg.train.seed, CHANNEL_ITERATIONS, self.step as u64);
        if rec.randomize_iterations {
            let mut rng = SplitMix64::new(self.rng_state);
            Some(rng.pick_iterations(&rec.iter_choices))
        } else {
            Some(rec.n_iter_train)
        }
    }

    /// Один оптимизационный шаг (с accumulation внутри).
    pub fn train_step(&mut self, provider: &mut dyn BatchProvider) -> Result<StepStats> {
        if self.step >= self.total_steps {
            return Err(TrainError::Config(format!(
                "бюджет исчерпан: шаг {} из {}",
                self.step, self.total_steps
            )));
        }
        let started = Instant::now();
        let n_iter = self.n_iter_for_step();
        let accum = self.cfg.train.grad_accum.max(1);

        let mut accumulated: Option<Tensor<1>> = None;
        let mut tokens: u64 = 0;
        let mut epoch: u64 = 0;

        for _ in 0..accum {
            let batch = provider
                .next_batch()?
                .ok_or_else(|| TrainError::Data("провайдер не выдал батч".into()))?;
            tokens = tokens.saturating_add(batch.n_tokens as u64);
            epoch = batch.epoch;

            let (logits, visual_prefix) = self.forward_train(&batch, n_iter)?;
            let (targets, loss_mask) =
                align_targets(batch.targets, batch.loss_mask, visual_prefix, &batch.input)?;
            // Деление на accum — чтобы градиент шага был средним по микро-батчам.
            let loss = masked_cross_entropy(logits, targets, loss_mask)?
                .div_scalar(accum as f32);
            accumulated = Some(match accumulated {
                Some(acc) => acc + loss,
                None => loss,
            });
        }

        let loss = accumulated.ok_or_else(|| {
            TrainError::Config("ни один микро-батч не участвовал в шаге".into())
        })?;
        let loss_value = read_scalar(loss.clone());
        if !loss_value.is_finite() {
            return Err(TrainError::NonFinite {
                step: self.step,
                what: "loss",
            });
        }

        // Один backward на суммарный лосс микро-батчей: в 0.22 `retain_graph`
        // нет, граф потребляется одним вызовом ([TRAIN] §4.3).
        let grads = loss.backward();
        let model = self
            .model
            .take()
            .ok_or_else(|| TrainError::Model("модель изъята перед backward".into()))?;
        let params = GradientsParams::from_grads(grads, &model);
        let params = clip_gradients(&model, params, self.cfg.train.grad_clip as f32);
        let lr = self.lr_at(self.step);
        let updated = self.optimizer.step(lr, model, params);
        self.model = Some(updated);

        let elapsed = started.elapsed();
        let elapsed_ms = elapsed.as_millis().min(u128::from(u64::MAX)) as u64;
        let secs = elapsed.as_secs_f64().max(f64::MIN_POSITIVE);
        let stats = StepStats {
            step: self.step,
            loss: loss_value,
            perplexity: loss_value.exp(),
            lr,
            tokens,
            epoch,
            n_iter,
            elapsed_ms,
            tokens_per_sec: tokens as f64 / secs,
        };

        self.step += 1;
        self.tokens_seen = self.tokens_seen.saturating_add(tokens);
        self.rng_state = derive_seed(self.cfg.train.seed, CHANNEL_ITERATIONS, self.step as u64);
        Ok(stats)
    }

    /// Основной цикл обучения до исчерпания бюджета.
    ///
    /// `eval` — валидационный источник (обычно отдельный корпус); при `None`
    /// валидация не выполняется, и `eval_every` игнорируется.
    ///
    /// Оба провайдера строятся на том же устройстве, что и тренер: в 0.22
    /// устройство — рантайм-значение, а не тип, поэтому «eval на inner-бэкенде»
    /// выражается не типом, а `model.valid()` внутри [`Trainer::evaluate`].
    pub fn run(
        &mut self,
        train: &mut dyn BatchProvider,
        mut eval: Option<&mut dyn BatchProvider>,
    ) -> Result<TrainSummary> {
        let wall_start = Instant::now();
        let mut last_loss = f64::NAN;

        while self.step < self.total_steps {
            let stats = self.train_step(train)?;
            last_loss = stats.loss;
            self.history.push(stats);

            let t = &self.cfg.train;
            let finished = self.step >= self.total_steps;
            if t.log_every > 0 && (self.step % t.log_every == 0 || finished) {
                info!(
                    step = stats.step,
                    total = self.total_steps,
                    loss = stats.loss,
                    ppl = stats.perplexity,
                    lr = stats.lr,
                    tokens_seen = self.tokens_seen,
                    tokens_per_s = stats.tokens_per_sec,
                    epoch = stats.epoch,
                    n_iter = stats.n_iter,
                    step_ms = stats.elapsed_ms,
                    "шаг обучения"
                );
            }

            if t.eval_every > 0 && self.step % t.eval_every == 0 {
                if let Some(provider) = eval.as_mut() {
                    let e = self.evaluate(*provider, DEFAULT_EVAL_BATCHES)?;
                    let improved = self.best_eval_ppl.map(|b| e.perplexity < b).unwrap_or(true);
                    if improved {
                        self.best_eval_ppl = Some(e.perplexity);
                    }
                    info!(
                        step = self.step,
                        val_loss = e.loss,
                        val_ppl = e.perplexity,
                        val_tokens = e.n_tokens,
                        val_batches = e.n_batches,
                        best = ?self.best_eval_ppl,
                        "валидация"
                    );
                }
            }

            if t.ckpt_every > 0 && self.step % t.ckpt_every == 0 {
                let meta = self.save_checkpoint(None)?;
                info!(
                    step = meta.step,
                    file = %meta.model_file,
                    "чекпоинт сохранён"
                );
            }
        }

        Ok(TrainSummary {
            steps: self.step,
            tokens_seen: self.tokens_seen,
            last_loss,
            best_eval_ppl: self.best_eval_ppl,
            wall_ms: wall_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
        })
    }

    /// Валидация на отдельном корпусе (без графа, fp32-арифметика бэкенда).
    ///
    /// `Module::valid()` в 0.22 заменяет трейт автодиффа модуля ([TRAIN] §4.4):
    /// возвращается та же модель с выключенным требованием градиентов, поэтому
    /// forward не строит граф и `backward` не нужен.
    pub fn evaluate(
        &self,
        provider: &mut dyn BatchProvider,
        max_batches: usize,
    ) -> Result<EvalStats> {
        if max_batches == 0 {
            return Err(TrainError::Eval("max_batches = 0".into()));
        }
        let model = self.model()?.valid();
        let rec = &self.cfg.model.rec;
        let n_iter = if rec.enabled {
            Some(rec.n_iter_eval)
        } else {
            None
        };

        let mut nll_sum = 0.0f64;
        let mut n_tokens: u64 = 0;
        let mut n_batches = 0usize;

        while n_batches < max_batches {
            let Some(batch) = provider.next_batch()? else {
                break;
            };
            // Префикс считаем ДО передачи `batch.images` в модель: поле
            // перемещается, и после вызова `batch.images` уже не прочитать.
            let visual_prefix = self.visual_prefix(&batch)?;
            let logits = model.forward_logits(
                batch.input.clone(),
                batch.images,
                n_iter,
                &self.cfg.model,
            );
            let (targets, loss_mask) =
                align_targets(batch.targets, batch.loss_mask, visual_prefix, &batch.input)?;
            let loss = masked_cross_entropy(logits, targets, loss_mask)?;
            let value = read_scalar(loss);
            if !value.is_finite() {
                return Err(TrainError::NonFinite {
                    step: self.step,
                    what: "val_loss",
                });
            }
            let weight = batch.n_tokens.max(1) as f64;
            nll_sum += value * weight;
            n_tokens = n_tokens.saturating_add(batch.n_tokens as u64);
            n_batches += 1;
        }

        if n_batches == 0 {
            return Err(TrainError::Eval(
                "валидационный провайдер не выдал ни одного батча".into(),
            ));
        }
        let mean = nll_sum / (n_tokens.max(1) as f64);
        Ok(EvalStats {
            loss: mean,
            perplexity: mean.exp(),
            n_tokens,
            n_batches,
        })
    }

    /// Число визуальных токенов-префикса в батче (`0` для текстового).
    ///
    /// `si-model::forward_logits` добавляет визуальные токены **в начало**
    /// последовательности: выход имеет длину `n_visual + n_text`. Поэтому цели и
    /// маска лосса дополняются нулями на `n_visual` позиций (см. [`align_targets`]).
    fn visual_prefix(&self, batch: &Batch) -> Result<usize> {
        if batch.images.is_none() {
            return Ok(0);
        }
        let vision = self.cfg.model.vision.as_ref().ok_or_else(|| {
            TrainError::Model(
                "батч содержит изображения, но model.vision = None (текстовая абляция)".into(),
            )
        })?;
        let n_visual = vision.n_visual_tokens();
        let total = self.cfg.train.seq_len.saturating_add(n_visual);
        if total > self.cfg.model.max_seq_len {
            // `si-model` содержит assert на `s_total <= max_seq_len`: лучше
            // вернуть ошибку здесь, чем упасть в недрах forward.
            return Err(TrainError::Model(format!(
                "визуальный префикс: train.seq_len {} + {n_visual} визуальных токенов =                  {total} > model.max_seq_len {}",
                self.cfg.train.seq_len, self.cfg.model.max_seq_len
            )));
        }
        Ok(n_visual)
    }

    /// Forward обучающей модели с проверкой контракта `forward_logits`.
    ///
    /// Возвращает логиты и число визуальных токенов-префикса.
    fn forward_train(&self, batch: &Batch, n_iter: Option<usize>) -> Result<(Tensor<3>, usize)> {
        let visual_prefix = self.visual_prefix(batch)?;
        let model = self.model()?;
        let logits = model.forward_logits(
            batch.input.clone(),
            batch.images.clone(),
            n_iter,
            &self.cfg.model,
        );
        let [_, seq, vocab] = logits.dims();
        let expected = self.cfg.train.seq_len + visual_prefix;
        if seq != expected {
            return Err(TrainError::Model(format!(
                "seq логитов {seq} != train.seq_len {} + visual {visual_prefix}",
                self.cfg.train.seq_len
            )));
        }
        if vocab != self.cfg.model.vocab_size {
            return Err(TrainError::Model(format!(
                "vocab логитов {vocab} != model.vocab_size {}",
                self.cfg.model.vocab_size
            )));
        }
        Ok((logits, visual_prefix))
    }

    /// Сохранить чекпоинт текущего состояния (веса + полное состояние AdamW).
    ///
    /// После записи модель читается обратно из файла: это проверка, что
    /// чекпоинт действительно загружается (а не только пишется), ценой одного
    /// чтения на `ckpt_every` шагов.
    pub fn save_checkpoint(&mut self, name: Option<&str>) -> Result<CheckpointMeta> {
        let dir = self
            .ckpt_dir
            .clone()
            .ok_or_else(|| TrainError::Checkpoint("каталог чекпоинтов не задан".into()))?;
        let manager = CheckpointManager::new(dir)?;

        let lr = self.lr_at(self.step);
        let opt_state = OptimizerState::full(&self.cfg.train, self.step, lr);

        let model = self
            .model
            .take()
            .ok_or_else(|| TrainError::Model("модель изъята перед чекпоинтом".into()))?;
        let ckpt = Checkpoint {
            step: self.step,
            tokens_seen: self.tokens_seen,
            model,
            optimizer: Some(&self.optimizer),
            optimizer_state: Some(opt_state),
            rng_state: self.rng_state,
            cfg_hash: self.cfg_hash.clone(),
            model_config: self.cfg.model.clone(),
        };
        let step = self.step;
        let meta = manager.save(ckpt)?;

        let load_name = name
            .map(str::to_string)
            .unwrap_or_else(|| CheckpointMeta::name_for_step(step));
        let (model, _) = manager.load(&load_name, &self.device, Some(&self.cfg_hash))?;
        self.model = Some(model);
        Ok(meta)
    }

    /// Продолжить с последнего чекпоинта каталога.
    ///
    /// Проверяется `cfg_hash`: resume на другой конфигурации запрещён.
    /// Моменты AdamW восстанавливаются из `.opt.bpk` (формат v2, решение D5b):
    /// resume продолжает оптимизацию, а не перезапускает её. Состояние
    /// ключёвано по `ParamId`, а загрузка весов их сохраняет, поэтому моменты
    /// попадают на те же параметры ([TRAIN] §10.6).
    pub fn resume_from_latest(&mut self) -> Result<Option<CheckpointMeta>> {
        let dir = self
            .ckpt_dir
            .clone()
            .ok_or_else(|| TrainError::Checkpoint("каталог чекпоинтов не задан".into()))?;
        let manager = CheckpointManager::new(dir)?;
        let Some(latest) = manager.latest()? else {
            return Ok(None);
        };
        let name = CheckpointMeta::name_for_step(latest.step);
        let (model, meta) = manager.load(&name, &self.device, Some(&self.cfg_hash))?;
        // Клон дешёвый (Arc + состояния по ParamId), а `from_bytes` потребляет
        // оптимизатор — поэтому клонируем текущий и заменяем восстановленным.
        let optimizer = manager.load_optimizer(&name, self.optimizer.clone())?;

        self.model = Some(model);
        self.optimizer = optimizer;
        self.step = meta.step;
        self.tokens_seen = meta.tokens_seen;
        self.rng_state = meta.rng_state;
        if meta.has_optimizer_state() {
            info!(
                step = meta.step,
                tokens_seen = meta.tokens_seen,
                optimizer_file = %meta.optimizer_file,
                "resume: веса и моменты AdamW восстановлены из чекпоинта"
            );
        } else {
            warn!(
                step = meta.step,
                tokens_seen = meta.tokens_seen,
                "resume: в чекпоинте нет состояния AdamW — моменты начинаются с нуля"
            );
        }
        Ok(Some(meta))
    }
}

/// Маскированный cross-entropy по предсказываемым позициям.
///
/// Эквивалент `burn::tensor::loss::cross_entropy` (log-softmax + выбор цели),
/// но с маской: паддинг и нецелевые позиции вклада в лосс не дают. Реализован
/// здесь, а не взят из лосс-модуля, потому что маска применяется до
/// нормировки — иначе дешёвые паддинг-позиции занижали бы лосс.
///
/// `logits: [batch, seq, vocab]`, `targets: [batch, seq]`, `loss_mask: [batch, seq]`.
/// Возвращает средний лосс по позициям с `mask > 0`.
pub fn masked_cross_entropy(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
) -> Result<Tensor<1>> {
    let [batch, seq, vocab] = logits.dims();
    let [target_batch, target_seq] = targets.dims();
    let [mask_batch, mask_seq] = loss_mask.dims();
    if (target_batch, target_seq) != (batch, seq) {
        return Err(TrainError::Model(format!(
            "targets [{target_batch}, {target_seq}] не совпадают с логитами [{batch}, {seq}]"
        )));
    }
    if (mask_batch, mask_seq) != (batch, seq) {
        return Err(TrainError::Model(format!(
            "loss_mask [{mask_batch}, {mask_seq}] не совпадает с логитами [{batch}, {seq}]"
        )));
    }
    if vocab == 0 {
        return Err(TrainError::Model("vocab_size = 0".into()));
    }
    let flat = batch.saturating_mul(seq);
    if flat == 0 {
        return Err(TrainError::Model("пустой батч в лоссе".into()));
    }

    let logits = logits.reshape([flat, vocab]);
    // В 0.22 активации — функции в `burn::tensor::activation`, методов больше нет.
    let log_probs = log_softmax(logits, 1);
    // Защита от выхода за словарь: паддинг-индекс может быть больше vocab-1 при
    // рассинхронизации конфигурации — тогда позиция всё равно обнулена маской.
    // `gather` требует индекс той же формы, что и результат: `[flat, 1]`,
    // а не `[1, flat]` (unsqueeze добавляет ось в начало).
    let safe_targets = targets.reshape([flat, 1]).clamp(0, vocab as i32 - 1);
    let picked = log_probs.gather(1, safe_targets).squeeze::<1>();
    let mask = loss_mask.reshape([flat]);
    let nll = picked.mul(mask.clone()).sum().mul_scalar(-1.0);
    let denominator = mask.sum().clamp_min(1.0);
    Ok(nll / denominator)
}

/// Дополнить цели и маску нулями на `prefix` визуальных позиций.
///
/// Позиции визуальных токенов в логитах не предсказывают текст: их цели
/// не определены, а маска обязана быть нулевой. Без этого выравнивания лосс
/// сдвинулся бы на `n_visual` позиций и обучал бы модель предсказывать
/// визуальный токен по предыдущему визуальному — классический тихий баг
/// мультимодального SFT.
pub fn align_targets(
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
    prefix: usize,
    like: &Tensor<2, Int>,
) -> Result<(Tensor<2, Int>, Tensor<2>)> {
    if prefix == 0 {
        return Ok((targets, loss_mask));
    }
    let [batch, _] = targets.dims();
    let device = like.device();
    let pad_targets = Tensor::<2, Int>::zeros([batch, prefix], &device);
    let pad_mask = Tensor::<2>::zeros([batch, prefix], &device);
    Ok((
        Tensor::cat(vec![pad_targets, targets], 1),
        Tensor::cat(vec![pad_mask, loss_mask], 1),
    ))
}

/// Сумма квадратов норм всех градиентов модуля — как `Tensor<1>`.
///
/// Обход идёт по `ParamId` модели: `GradientsParams` в 0.22 не даёт итератора
/// (только `get/remove/register` по id, [TRAIN] §3.7), поэтому список
/// параметров берётся у модуля через [`ModuleVisitor`]. Сумма накапливается
/// **тензором**, без синхронизации с хостом на каждый тензор.
struct GradSqSum<'a> {
    grads: &'a GradientsParams,
    total: Option<Tensor<1>>,
}

impl ModuleVisitor for GradSqSum<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(grad) = self.grads.get::<D>(param.id) else {
            return;
        };
        let sq = grad.clone().mul(grad).sum();
        self.total = Some(match self.total.take() {
            Some(acc) => acc + sq,
            None => sq,
        });
    }
}

/// Умножить все градиенты модуля на общий коэффициент `scale`.
struct GradScaler<'a> {
    grads: &'a mut GradientsParams,
    scale: f32,
}

impl ModuleVisitor for GradScaler<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(grad) = self.grads.remove::<D>(param.id) {
            self.grads.register(param.id, grad.mul_scalar(self.scale));
        }
    }
}

/// Clip градиентов по **общей** L2-норме всех параметров шага.
///
/// В Burn 0.22 у `GradientsParams` нет `clip_by_norm`, а встроенный
/// `GradientClipping::Norm` оптимизатора режет каждый тензор отдельно — это
/// другая математика, поэтому клип считается здесь: глобальная норма, как
/// требует SPEC §13.1 (`grad_clip` — один порог на шаг, а не на параметр).
///
/// Нефинитный или неположительный порог трактуется как «клип выключен»: это
/// значение приходит из конфигурации и уже проверено
/// [`si_core::config::TrainConfig::validate`].
pub(crate) fn clip_gradients(
    model: &SpatialIntel,
    mut grads: GradientsParams,
    max_norm: f32,
) -> GradientsParams {
    if !(max_norm.is_finite() && max_norm > 0.0) {
        return grads;
    }
    let mut collector = GradSqSum {
        grads: &grads,
        total: None,
    };
    model.visit(&mut collector);
    let Some(total_sq) = collector.total else {
        // Градиентов нет вовсе (все параметры заморожены) — клип нечего делать.
        return grads;
    };
    let norm: f32 = total_sq.sqrt().into_scalar::<f32>();
    if !(norm.is_finite() && norm > max_norm) {
        return grads;
    }
    let scale = max_norm / norm;
    let mut scaler = GradScaler {
        grads: &mut grads,
        scale,
    };
    model.visit(&mut scaler);
    grads
}

/// Прочитать скаляр `[1]` тензора на хост (f64).
///
/// Возвращает `NaN` вместо паники: вызывающий код обязан проверить
/// конечность (см. [`TrainError::NonFinite`]).
fn read_scalar(tensor: Tensor<1>) -> f64 {
    // `try_into_scalar` вместо `into_scalar`: при ошибке исполнения (например,
    // OOM или развалившийся JIT-кернел) паника Burn прячет исходную причину,
    // а нам нужен текст ошибки, чтобы понять, что именно не так на устройстве.
    match tensor.try_into_scalar::<f32>() {
        Ok(value) => f64::from(value),
        Err(err) => {
            tracing::error!(error = %err, "чтение скаляра лосса не удалось");
            f64::NAN
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use si_core::config::{LrSchedule, TrainConfig};

    /// Конфигурация с бюджетом ровно на 10 шагов.
    ///
    /// `Prototype`-модель имеет `max_seq_len = 1024`, а `TrainConfig::default()`
    /// просит `seq_len = 2048`: такая пара не проходит `RunConfig::validate`
    /// (это не связано с Burn — фикстура была несогласованной). Поэтому
    /// `seq_len` приводится к контексту модели.
    fn run_cfg(rec: bool, warmup: usize) -> RunConfig {
        let mut model = ModelConfig::prototype();
        model.rec.enabled = rec;
        let mut train = TrainConfig::default();
        train.seq_len = model.max_seq_len;
        train.warmup_steps = warmup;
        train.grad_accum = 2;
        train.recompute = if rec {
            Recompute::LoopOnly
        } else {
            Recompute::None
        };
        train.schedule = LrSchedule::Cosine;
        // 10 шагов × (seq_len × micro_batch × grad_accum) токенов.
        train.tokens_budget = train.tokens_per_step() * 10;
        RunConfig {
            name: "t".into(),
            model,
            train,
            rl: None,
            out_dir: "/tmp/si-train-test".into(),
        }
    }

    #[test]
    fn loop_without_warmup_is_rejected() {
        let cfg = run_cfg(true, 999);
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err.as_deref(), Some("loop_warmup"));
    }

    #[test]
    fn loop_with_required_warmup_passes() {
        let cfg = run_cfg(true, MIN_LOOP_WARMUP);
        assert!(validate_run(&cfg).is_ok());
    }

    #[test]
    fn text_only_model_has_no_warmup_requirement() {
        let cfg = run_cfg(false, 10);
        assert!(validate_run(&cfg).is_ok());
    }

    #[test]
    fn loop_only_recompute_without_loop_is_rejected() {
        let mut cfg = run_cfg(false, 0);
        cfg.train.recompute = Recompute::LoopOnly;
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err.as_deref(), Some("config"));
    }

    #[test]
    fn bf16_requires_f32_state() {
        let mut cfg = run_cfg(false, 0);
        cfg.model.gdn.state_f32 = false;
        cfg.train.bf16 = true;
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err.as_deref(), Some("config"));
    }

    #[test]
    fn budget_defines_step_count() {
        let cfg = run_cfg(false, 0);
        assert_eq!(cfg.train.steps_from_budget(), 10);
        assert_eq!(
            cfg.train.tokens_per_step(),
            (cfg.train.seq_len * cfg.train.micro_batch * cfg.train.grad_accum) as u64
        );
    }

    /// Минимальная модель для сквозного теста шага: 4 токена контекста,
    /// словарь 64 — считается на CPU за миллисекунды.
    fn tiny_model() -> ModelConfig {
        let mut model = ModelConfig::prototype();
        model.vocab_size = 64;
        model.d_model = 32;
        model.max_seq_len = 64;
        model.n_layers = 2;
        model.full_attention_interval = 2;
        model.n_heads = 2;
        model.n_kv_heads = 1;
        model.head_dim = 16;
        model.mlp.hidden = 64;
        model.dca.enabled = false;
        model.dca.k_first = 0;
        model.dca.k_last = 0;
        model.rec.enabled = false;
        model.rec.core_start = 1;
        model.rec.core_end = 2;
        model.vision = None;
        model.gdn.n_heads = 2;
        model.gdn.head_k_dim = 16;
        model.gdn.head_v_dim = 16;
        model
    }

    /// Сквозной шаг на реальных тензорах: forward → masked CE → backward →
    /// глобальный clip → `ModuleOptimizer::step`. Проверяет, что клип по общей
    /// норме (`clip_gradients`) и шаг оптимизатора работают на живом графе.
    #[test]
    fn train_step_updates_weights_and_reports_finite_loss() {
        use crate::data_loader::{BatchSpec, Batcher, Document, PackingMode};

        let mut model = tiny_model();
        model.max_seq_len = 64;
        let mut train = TrainConfig::default();
        train.seq_len = 4;
        train.micro_batch = 1;
        train.grad_accum = 2;
        train.ckpt_every = 0;
        train.eval_every = 0;
        train.log_every = 0;
        train.recompute = Recompute::None;
        // Шаг 0 при warmup = 1000 имеет lr ≈ 0: веса законно не меняются, и тест
        // становится плавающим. Для проверки самого шага нужен ненулевой LR.
        train.warmup_steps = 1;
        train.lr = 1e-2;
        let mut cfg = RunConfig {
            name: "tiny".into(),
            model,
            train,
            rl: None,
            out_dir: "/tmp/si-train-test-step".into(),
        };
        cfg.train.tokens_budget = cfg.train.tokens_per_step() * 2;

        let device = Device::flex().autodiff();
        let mut trainer = Trainer::new(cfg.clone(), device.clone())
            .unwrap_or_else(|e| panic!("{e}"));

        let spec = BatchSpec {
            seq_len: cfg.train.seq_len,
            batch: cfg.train.micro_batch,
            pad_token: 0,
            eos_token: 1,
            drop_last: false,
            mode: PackingMode::DocumentAligned,
        };
        let docs: Vec<Document> = (0..8)
            .map(|i| Document::text(vec![i as u32 + 2, i as u32 + 3, i as u32 + 4]))
            .collect();
        let mut batcher = Batcher::new(spec, docs, 7, device.clone())
            .unwrap_or_else(|e| panic!("{e}"));

        let before = collect_scalar_fingerprint(&trainer);
        let stats = trainer
            .train_step(&mut batcher)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(stats.step, 0);
        assert!(stats.loss.is_finite(), "лосс нефинитен: {}", stats.loss);
        assert_eq!(stats.lr, trainer.config().train.lr_at(0, trainer.total_steps()));
        assert!(stats.tokens > 0, "шаг не увидел токенов");
        let after = collect_scalar_fingerprint(&trainer);
        assert_ne!(before, after, "шаг не изменил веса");
        assert_eq!(trainer.step(), 1);
    }

    /// Отпечаток весов — первые значения параметров.
    ///
    /// Сравниваем значения как `f32` без квантования: шаг AdamW с малым LR
    /// меняет веса на ~1e-5, и любое округление при суммировании сделало бы
    /// проверку ложно-отрицательной.
    fn collect_scalar_fingerprint(trainer: &Trainer) -> Vec<f32> {
        let model = trainer.model().unwrap_or_else(|e| panic!("{e}"));
        collect_first_values(model)
    }

    fn collect_first_values(model: &SpatialIntel) -> Vec<f32> {
        struct First {
            out: Vec<f32>,
        }
        impl ModuleVisitor for First {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if self.out.len() >= 16 {
                    return;
                }
                let data = param.val().into_data();
                if let Ok(values) = data.try_to_vec_as::<f32>() {
                    if let Some(v) = values.first() {
                        self.out.push(*v);
                    }
                }
            }
        }
        let mut first = First { out: Vec::new() };
        model.visit(&mut first);
        first.out
    }

    #[test]
    fn zero_accumulation_is_rejected() {
        let mut cfg = run_cfg(false, 0);
        cfg.train.grad_accum = 0;
        let err = validate_run(&cfg).err().map(|e| e.code());
        assert_eq!(err.as_deref(), Some("config"));
    }
}
