//! Команда `generate` — свободная генерация по промпту.
//!
//! Зачем отдельная команда, а не `eval`: `eval` прогоняет бенчмарки и отвечает
//! **greedy** ради воспроизводимости accuracy (см. `si-eval::harness`). Здесь
//! задача обратная — поговорить с моделью: нужны температура, top-k и несколько
//! сэмплов на один промпт, чтобы видеть распределение ответов, а не один argmax.
//!
//! ## Инкрементальный путь (по умолчанию)
//!
//! Генерация идёт через `SpatialIntel::forward_logits_decode` и
//! `si_model::ModelState`: состояние (рекуррентный `ssm` GDN-2, кэши причинной
//! свёртки, KV-кэши attention-слоёв, состояние ядра **на итерацию** loop-а)
//! переносится между токенами, поэтому шаг стоит `O(1)` по длине контекста для
//! GDN-2-слоёв вместо полного forward-а по всем `prompt_len + сгенерировано`
//! токенам.
//!
//! Промпт тоже прогоняется пошагово (`prefill`): «прокрутить» состояние полным
//! forward-ом нельзя — состояние GDN-2 обязано обновиться на каждом токене
//! промпта, иначе первый сгенерированный токен будет посчитан по другому
//! состоянию.
//!
//! Всё это — оптимизация, а не другая модель: эквивалентность полному forward-у
//! (промпт 64, декод 32, все логиты ≤ 1e-4) закреплена тестом
//! `si-model/tests/decode_equivalence.rs`. Отключается флагом `--no-cache` —
//! ровно для A/B-замеров «до/после» на одном и том же прогоне.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use burn::tensor::{Int, Tensor, TensorData};
use si_core::config::ModelConfig;
use si_model::{ModelState, SpatialIntel};
use si_train::checkpoint::{CheckpointManager, CheckpointMeta, cfg_hash};
use tracing::{info, warn};

use crate::backend::{self, DeviceKind};
use crate::commands::{Preset, load_run_config};
use crate::tokenizer::HfTokenizerAdapter;

/// Аргументы `generate`.
#[derive(Debug, clap::Args)]
pub struct GenerateArgs {
    /// Путь к `RunConfig` (иначе пресет).
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Пресет модели, если `--config` не задан.
    #[arg(long, value_enum, default_value_t = Preset::Research)]
    pub preset: Preset,

    /// Каталог чекпоинтов; без него веса случайны (только smoke-тест).
    #[arg(long)]
    pub ckpt: Option<PathBuf>,

    /// `tokenizer.json` (тот же, что при обучении).
    #[arg(long)]
    pub tokenizer: PathBuf,

    /// Промпт. Можно передать несколько раз — каждый генерируется отдельно.
    #[arg(long = "prompt", required = true)]
    pub prompts: Vec<String>,

    /// Максимум новых токенов на ответ.
    #[arg(long, default_value_t = 64)]
    pub max_new_tokens: usize,

    /// Температура; `0` — greedy (argmax), без сэмплирования.
    #[arg(long, default_value_t = 0.8)]
    pub temperature: f32,

    /// Ограничить выборку top-k кандидатами (`0` — без ограничения).
    #[arg(long, default_value_t = 0)]
    pub top_k: usize,

    /// Сколько независимых ответов на каждый промпт.
    #[arg(long, default_value_t = 1)]
    pub samples: usize,

    /// Seed сэмплера (детерминизм при одном и том же seed).
    #[arg(long, default_value_t = 2026)]
    pub seed: u64,

    /// Итераций цикла на инференсе (по умолчанию — `rec.n_iter_eval`).
    #[arg(long)]
    pub n_iter: Option<usize>,

    /// Отключить инкрементальный путь: полный forward по всей последовательности
    /// на каждый токен (поведение до появления декод-пути, ~`O(S)` работы на шаг).
    ///
    /// Нужен ровно для A/B-замеров «до/после» на одном и том же железе и весах:
    /// логиты и токены обязаны совпасть с инкрементальным путём
    /// (`si-model/tests/decode_equivalence.rs`).
    #[arg(long)]
    pub no_cache: bool,

    /// Устройство.
    #[arg(long, value_enum, default_value_t = DeviceKind::Gpu)]
    pub device: DeviceKind,
}

/// Выполнить команду.
pub fn run(args: GenerateArgs) -> Result<()> {
    let out_dir = PathBuf::from("./runs");
    let cfg = load_run_config(args.config.as_deref(), args.preset, "generate", &out_dir)?;
    let device = backend::device(args.device)?;

    let model = load_model(&cfg, args.ckpt.as_deref(), &device)?;
    let tokenizer = HfTokenizerAdapter::from_file(&args.tokenizer)?;
    tokenizer.ensure_fits(cfg.model.vocab_size)?;

    let n_iter = args.n_iter.or({
        if cfg.model.rec.enabled {
            Some(cfg.model.rec.n_iter_eval)
        } else {
            None
        }
    });
    let eos = si_eval::harness::Tokenizer::eos_token(&tokenizer);
    info!(
        n_iter = n_iter.unwrap_or(1),
        max_new = args.max_new_tokens,
        temperature = args.temperature,
        top_k = args.top_k,
        "генерация"
    );

    let mut rng = Rng::new(args.seed);
    for prompt in &args.prompts {
        let encoded = si_eval::harness::Tokenizer::encode(&tokenizer, prompt);
        if encoded.is_empty() {
            bail!("промпт {prompt:?} дал пустую последовательность токенов");
        }
        for sample in 0..args.samples.max(1) {
            let started = std::time::Instant::now();
            let out = generate(
                &model,
                &cfg.model,
                &device,
                &encoded,
                &args,
                n_iter,
                eos,
                &mut rng,
            )?;
            let text = si_eval::harness::Tokenizer::decode(&tokenizer, &out.tokens);
            let elapsed = started.elapsed();
            let ms = elapsed.as_millis();
            // мс/токен считаем по числу сгенерированных токенов: это та метрика,
            // по которой виден эффект инкрементального пути (и она же —
            // стоимость rollout-а в RL).
            let per_token = elapsed.as_secs_f64() * 1e3 / out.tokens.len().max(1) as f64;
            let path = if args.no_cache {
                "полный forward"
            } else {
                "инкрементальный"
            };
            println!("--- промпт ---\n{prompt}");
            let counter = if args.samples > 1 {
                format!("#{sample} ")
            } else {
                String::new()
            };
            println!(
                "--- ответ {counter}({ms} мс, {per_token:.2} мс/токен, {path} путь, \
                 {} токенов) ---",
                out.tokens.len()
            );
            println!("{text}");
            if out.hit_context_limit {
                println!("[упёрлись в max_seq_len = {}]", cfg.model.max_seq_len);
            }
            println!();
        }
    }
    Ok(())
}

/// Результат одной генерации.
struct Generated {
    tokens: Vec<u32>,
    hit_context_limit: bool,
}

/// Сгенерировать продолжение.
///
/// `no_cache = false` (по умолчанию) — инкрементальный путь
/// ([`generate_incremental`]); `true` — прежнее поведение
/// ([`generate_full_forward`]) для A/B-замеров.
#[allow(clippy::too_many_arguments)]
fn generate(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &backend::Device,
    prompt: &[u32],
    args: &GenerateArgs,
    n_iter: Option<usize>,
    eos: Option<u32>,
    rng: &mut Rng,
) -> Result<Generated> {
    if args.no_cache {
        return generate_full_forward(model, cfg, device, prompt, args, n_iter, eos, rng);
    }
    generate_incremental(model, cfg, device, prompt, args, n_iter, eos, rng)
}

/// Выбор следующего токена по логитам последней позиции.
fn pick_token(values: &[f32], args: &GenerateArgs, rng: &mut Rng) -> u32 {
    if args.temperature <= 0.0 {
        argmax(values)
    } else {
        sample(values, args.temperature, args.top_k, rng)
    }
}

/// Инкрементальная генерация: состояние модели переносится между токенами.
///
/// Шаг стоит `O(1)` по длине контекста для GDN-2-слоёв (рекуррентный `ssm` +
/// кэши свёрток) и `O(S)` внутри attention-слоёв гибрида 3:1 — вместо полного
/// forward-а по `prompt_len + сгенерировано` токенам.
#[allow(clippy::too_many_arguments)]
fn generate_incremental(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &backend::Device,
    prompt: &[u32],
    args: &GenerateArgs,
    n_iter: Option<usize>,
    eos: Option<u32>,
    rng: &mut Rng,
) -> Result<Generated> {
    // Действующее число итераций loop-а: под него выделяется состояние ядра.
    let iters = n_iter.unwrap_or_else(|| SpatialIntel::default_iterations(cfg));
    let mut state = ModelState::new(cfg, 1, iters, device);
    let mut tokens = Vec::with_capacity(args.max_new_tokens);
    let mut hit_context_limit = false;

    if prompt.len() >= cfg.max_seq_len {
        bail!(
            "промпт ({} токенов) не помещается в max_seq_len = {}",
            prompt.len(),
            cfg.max_seq_len
        );
    }

    // Префилл: каждый токен промпта проходит декод-путь, чтобы состояние
    // обновилось ровно так же, как в полном forward-е по промпту.
    let mut last_logits: Option<Vec<f32>> = None;
    for token in prompt {
        last_logits = Some(decode_step(model, cfg, device, &mut state, *token, iters)?);
    }
    let mut logits = last_logits
        .ok_or_else(|| anyhow!("пустой промпт: логитов для первого токена нет"))?;

    for step in 0..args.max_new_tokens {
        if state.pos >= cfg.max_seq_len {
            hit_context_limit = true;
            break;
        }
        let token = pick_token(&logits, args, rng);
        tokens.push(token);
        if Some(token) == eos || step + 1 == args.max_new_tokens {
            break;
        }
        // Логиты следующего шага нужны только если генерируем ещё токен.
        logits = decode_step(model, cfg, device, &mut state, token, iters)?;
    }

    Ok(Generated {
        tokens,
        hit_context_limit,
    })
}

/// Один шаг декода: подать токен, получить логиты **его** позиции `[vocab]`.
fn decode_step(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &backend::Device,
    state: &mut ModelState,
    token: u32,
    iters: usize,
) -> Result<Vec<f32>> {
    let input = int_tensor_2d(vec![token as i32], 1, 1, device);
    let logits = model.forward_logits_decode(input, state, Some(iters), cfg);
    let [b, s, v] = logits.dims();
    if (b, s, v) != (1, 1, cfg.vocab_size) {
        bail!("логиты декода [{b}, {s}, {v}] не совпадают с [1, 1, {}]", cfg.vocab_size);
    }
    host_f32(logits.reshape([v]))
}

/// Прежний путь: полный forward по всей последовательности на каждый токен.
///
/// Оставлен как эталон для A/B-замеров (`--no-cache`) и как страховка: он не
/// использует состояние вовсе, поэтому любое расхождение с
/// [`generate_incremental`] — баг декод-пути.
#[allow(clippy::too_many_arguments)]
fn generate_full_forward(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &backend::Device,
    prompt: &[u32],
    args: &GenerateArgs,
    n_iter: Option<usize>,
    eos: Option<u32>,
    rng: &mut Rng,
) -> Result<Generated> {
    let mut seq: Vec<u32> = prompt.to_vec();
    let mut tokens = Vec::with_capacity(args.max_new_tokens);
    let mut hit_context_limit = false;

    for _ in 0..args.max_new_tokens {
        if seq.len() >= cfg.max_seq_len {
            hit_context_limit = true;
            break;
        }
        let seq_len = seq.len();
        let input = int_tensor_2d(seq.iter().map(|t| *t as i32).collect(), 1, seq_len, device);
        let logits = model.forward_logits(input, None, n_iter, cfg);
        let [_, t, v] = logits.dims();
        if t != seq_len || v == 0 {
            bail!("логиты [{t}, {v}] не соответствуют длине последовательности {seq_len}");
        }
        // Нужен только последний временной шаг: он и предсказывает следующий токен.
        let last = logits.slice([0..1, t - 1..t, 0..v]).reshape([v]);
        let values = host_f32(last)?;
        let token = pick_token(&values, args, rng);
        tokens.push(token);
        seq.push(token);
        if Some(token) == eos {
            break;
        }
    }
    Ok(Generated {
        tokens,
        hit_context_limit,
    })
}

/// Загрузить модель из последнего чекпоинта каталога.
fn load_model(
    cfg: &si_core::config::RunConfig,
    ckpt: Option<&Path>,
    device: &backend::Device,
) -> Result<SpatialIntel> {
    match ckpt {
        Some(dir) => {
            let manager = CheckpointManager::new(dir)
                .map_err(|e| anyhow!("каталог чекпоинтов {}: {e}", dir.display()))?;
            let latest = manager
                .latest()
                .map_err(|e| anyhow!("{e}"))?
                .ok_or_else(|| anyhow!("в {} нет завершённых чекпоинтов", dir.display()))?;
            let name = CheckpointMeta::name_for_step(latest.step);
            let (model, meta) = manager.load(&name, device, None).map_err(|e| anyhow!("{e}"))?;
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
                "--ckpt не задан: генерация на случайных весах (только smoke-тест)"
            );
            Ok(SpatialIntel::init(&cfg.model, device))
        }
    }
}

/// `[rows, cols]` целочисленный тензор (словарные индексы — `i32`).
fn int_tensor_2d(values: Vec<i32>, rows: usize, cols: usize, device: &backend::Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(values, [rows, cols]), device)
}

/// Значения тензора на хосте.
fn host_f32<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow!("не удалось прочитать логиты: {e}"))
}

/// Индекс максимума (`NaN`/`inf` игнорируются).
fn argmax(values: &[f32]) -> u32 {
    let mut best_index = 0u32;
    let mut best = f32::NEG_INFINITY;
    for (i, v) in values.iter().enumerate() {
        if v.is_finite() && *v > best {
            best = *v;
            best_index = i as u32;
        }
    }
    best_index
}

/// Сэмплирование с температурой и top-k.
///
/// Численно устойчиво: из логитов вычитается максимум, экспоненты считаются по
/// сдвинутым значениям; `top-k` отбирает k наибольших, остальным вероятность
/// обнуляется. Если все значения нефинитны — возвращается argmax-фолбэк, чтобы
/// генерация не падала на испорченном forward.
fn sample(values: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> u32 {
    let mut max = f32::NEG_INFINITY;
    for v in values {
        if v.is_finite() && *v > max {
            max = *v;
        }
    }
    if !max.is_finite() {
        return argmax(values);
    }

    // Отбор top-k: индексы k наибольших логитов.
    let mut allowed: Vec<usize> = (0..values.len()).collect();
    if top_k > 0 && top_k < values.len() {
        allowed.sort_by(|a, b| {
            values[*b]
                .partial_cmp(&values[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        allowed.truncate(top_k);
    }

    let mut weights: Vec<(usize, f64)> = Vec::with_capacity(allowed.len());
    let mut total = 0.0f64;
    for &i in &allowed {
        let v = values[i];
        if !v.is_finite() {
            continue;
        }
        let w = (((v - max) / temperature) as f64).exp();
        if w > 0.0 && w.is_finite() {
            total += w;
            weights.push((i, w));
        }
    }
    if total <= 0.0 || weights.is_empty() {
        return argmax(values);
    }

    let threshold = rng.next_f64() * total;
    let mut acc = 0.0f64;
    for (i, w) in weights {
        acc += w;
        if acc >= threshold {
            return i as u32;
        }
    }
    argmax(values)
}

/// Детерминированный ГПСЧ (xorshift64*).
///
/// Внешняя зависимость здесь не нужна: генерация — инструмент исследования, и
/// воспроизводимость важнее криптостойкости.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            // Нулевое состояние для xorshift вырождено.
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Равномерное значение в `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_skips_non_finite() {
        assert_eq!(argmax(&[f32::NAN, 1.0, f32::INFINITY, 2.0]), 3);
    }

    #[test]
    fn sample_respects_top_k() {
        // При top_k = 1 выбор детерминирован — это argmax.
        let mut rng = Rng::new(7);
        let values = [0.0, 5.0, 1.0];
        assert_eq!(sample(&values, 1.0, 1, &mut rng), 1);
    }

    #[test]
    fn sample_is_deterministic_for_seed() {
        let values = [0.1, 0.2, 0.3, 0.4];
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        let seq_a: Vec<u32> = (0..8).map(|_| sample(&values, 1.0, 0, &mut a)).collect();
        let seq_b: Vec<u32> = (0..8).map(|_| sample(&values, 1.0, 0, &mut b)).collect();
        assert_eq!(seq_a, seq_b);
    }

    #[test]
    fn sample_falls_back_on_non_finite() {
        let mut rng = Rng::new(1);
        let values = [f32::NAN, f32::NAN];
        assert_eq!(sample(&values, 1.0, 0, &mut rng), 0);
    }

    #[test]
    fn rng_produces_unit_interval() {
        let mut rng = Rng::new(3);
        for _ in 0..1000 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v), "значение вне [0,1): {v}");
        }
    }
}
