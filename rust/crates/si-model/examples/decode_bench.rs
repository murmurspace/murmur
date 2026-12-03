//! Замер «до/после»: полный forward на каждый токен против инкрементального
//! декода (состояние переносится между токенами).
//!
//! ## Что сравнивается
//!
//! Обе ветки гоняют **одну и ту же** модель и **одну и ту же** последовательность
//! (токены промпта берутся из детерминированного LCG, поэтому не зависят от
//! весов), и обе читают логиты последней позиции на хост — ровно так, как это
//! делает `si generate`:
//!
//! * `full` — полный forward по `prompt + сгенерировано` токенам на каждый шаг
//!   (`SpatialIntel::forward_logits`), то есть поведение до появления
//!   декод-пути: `O(S)` работы на токен;
//! * `decode` — один токен за вызов с переносом состояния
//!   (`SpatialIntel::forward_logits_decode` + `ModelState`): `O(1)` по длине
//!   контекста для GDN-2-слоёв.
//!
//! Кроме времени печатается эквивалентность: максимальное |Δ| логитов по всем
//! сверенным позициям и совпадение greedy-токенов. Декод — оптимизация, а не
//! другая модель: расходящиеся токены означали бы баг, а не «шум».
//!
//! ## Воспроизводимость
//!
//! Модель инициализируется случайно, но детерминированно (`Device::seed`), а
//! входная последовательность задаётся LCG — поэтому числа повторяются на одном
//! и том же железе и сборке.
//!
//! ## Запуск
//!
//! ```text
//! # GPU (research-пресет: 9 слоёв, d = 512, loop R = 4, DCA)
//! cargo run --release -p si-model --features cuda --example decode_bench -- \
//!     --preset research --prompt 64 --new 32 --runs 3
//!
//! # CPU (flex), если GPU нет
//! cargo run --release -p si-model --example decode_bench -- --prompt 8 --new 4 --runs 1
//! ```

use std::time::Instant;

use burn::prelude::*;
use burn::tensor::Int;
use si_core::config::ModelConfig;
use si_model::{ModelState, SpatialIntel};

/// Параметры прогона.
struct Args {
    preset: String,
    prompt: usize,
    new: usize,
    runs: usize,
    seed: u64,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            preset: "research".to_string(),
            prompt: 64,
            new: 32,
            runs: 3,
            seed: 2026,
        }
    }
}

fn main() {
    let args = parse_args();

    let cfg = match args.preset.as_str() {
        "prototype" => ModelConfig::prototype(),
        "research" => ModelConfig::research(),
        other => {
            eprintln!("неизвестный пресет {other:?}: ожидался research | prototype");
            std::process::exit(2);
        }
    };

    let device = make_device();
    device.seed(args.seed);
    let model = SpatialIntel::init(&cfg, &device);
    let iters = if cfg.rec.enabled {
        cfg.rec.n_iter_eval
    } else {
        1
    };
    let n_iter = cfg.rec.enabled.then_some(iters);

    println!(
        "модель: preset = {}, слоёв = {}, d = {}, loop R = {}, словарь = {}, \
         dtype = {:?}",
        args.preset,
        cfg.n_layers,
        cfg.d_model,
        iters,
        cfg.vocab_size,
        model.embed.weight.val().dtype()
    );

    // Входная последовательность: детерминированная, от весов не зависит.
    let seq = token_stream(args.prompt + args.new, cfg.vocab_size, args.seed);

    // Прогрев: первый прогон включает аллокации/компиляцию кернелов и к замерам
    // отношения путей не относится.
    let warm = &seq[..(args.prompt.min(seq.len()))];
    let _ = run_full(&model, &cfg, &device, warm, 1, n_iter);
    let _ = run_decode(&model, &cfg, &device, warm, 1, iters);

    let mut full_ms = Vec::with_capacity(args.runs);
    let mut decode_ms = Vec::with_capacity(args.runs);
    let mut full_tokens = Vec::new();
    let mut decode_tokens = Vec::new();
    let mut worst_diff = 0.0f32;
    let mut compared = 0usize;

    for run in 1..=args.runs {
        let (t_full, tok_full) = run_full(&model, &cfg, &device, &seq, args.new, n_iter);
        let (t_decode, tok_decode, diff, n) =
            run_decode_compared(&model, &cfg, &device, &seq, args.new, iters, args.prompt);
        worst_diff = worst_diff.max(diff);
        compared += n;

        let per_full = t_full * 1e3 / args.new as f64;
        let per_decode = t_decode * 1e3 / args.new as f64;
        println!(
            "прогон {run}/{}: полный forward {:>8.2} мс/токен ({:.0} мс на {} токенов), \
             декод {:>6.2} мс/токен ({:.0} мс), ускорение {:.1}x",
            args.runs,
            per_full,
            t_full * 1e3,
            args.new,
            per_decode,
            t_decode * 1e3,
            per_full / per_decode
        );
        full_ms.push(per_full);
        decode_ms.push(per_decode);
        full_tokens.push(tok_full);
        decode_tokens.push(tok_decode);
    }

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (m_full, m_decode) = (mean(&full_ms), mean(&decode_ms));
    println!(
        "\nитог: {m_full:.2} → {m_decode:.2} мс/токен, ускорение {:.1}x \
         (случайная инициализация, сид {}, {} прогона)",
        m_full / m_decode,
        args.seed,
        args.runs
    );

    // Эквивалентность: токены и логиты.
    let mut token_mismatches = 0usize;
    for (a, b) in full_tokens.iter().zip(decode_tokens.iter()) {
        token_mismatches += a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
    }
    println!(
        "эквивалентность: сверено {compared} позиций, max |Δ| логитов = {worst_diff:.3e}, \
         расхождений greedy-токенов = {token_mismatches}"
    );

    // Память состояния декода против полного forward-а.
    let mut state = ModelState::new(&cfg, 1, iters, &device);
    let n_state = state.n_elements();
    println!(
        "состояние декода: {n_state} элементов = {:.2} МиБ на последовательность \
         (не зависит от длины контекста для GDN-2; растёт только KV-кэш attention-слоёв)",
        n_state as f64 * 4.0 / (1024.0 * 1024.0)
    );
    // `reset` — чтобы clippy не считал `state` неизменяемым (и как smoke-тест API).
    state.reset(&cfg, 1, &device);

    if worst_diff > 1e-4 || token_mismatches > 0 {
        eprintln!("ПРОВАЛ: декод-путь не эквивалентен полному forward-у");
        std::process::exit(1);
    }
}

/// Разбор `--key value` из аргументов командной строки.
fn parse_args() -> Args {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next().unwrap_or_else(|| {
                eprintln!("флаг {flag} требует значения");
                std::process::exit(2);
            })
        };
        match flag.as_str() {
            "--preset" => args.preset = value(),
            "--prompt" => args.prompt = value().parse().expect("--prompt: число"),
            "--new" => args.new = value().parse().expect("--new: число"),
            "--runs" => args.runs = value().parse().expect("--runs: число"),
            "--seed" => args.seed = value().parse().expect("--seed: число"),
            other => {
                eprintln!("неизвестный флаг {other:?}");
                std::process::exit(2);
            }
        }
    }
    if args.new == 0 {
        args.new = 1;
    }
    if args.runs == 0 {
        args.runs = 1;
    }
    args
}

/// Устройство: CUDA при `--features cuda`, иначе CPU (`flex`).
fn make_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        Device::cuda(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Device::flex()
    }
}

/// Детерминированная последовательность токенов (LCG).
fn token_stream(len: usize, vocab: usize, seed: u64) -> Vec<i32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).max(1);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % vocab as u64) as i32
        })
        .collect()
}

/// Полный forward на каждый токен (поведение `si generate` до декод-пути).
///
/// Возвращает `(секунды, greedy-токены)`.
fn run_full(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &Device,
    seq: &[i32],
    new: usize,
    n_iter: Option<usize>,
) -> (f64, Vec<u32>) {
    let started = Instant::now();
    let mut tokens = Vec::with_capacity(new);
    for step in 0..new {
        let prefix = &seq[..(seq.len() - new + step).min(seq.len())];
        let input = tokens_tensor(prefix, device);
        let logits = model.forward_logits(input, None, n_iter, cfg);
        let [_, t, v] = logits.dims();
        let values = read_row(logits, t - 1, v);
        tokens.push(argmax(&values));
    }
    (started.elapsed().as_secs_f64(), tokens)
}

/// Инкрементальный декод (только время и greedy-токены).
fn run_decode(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &Device,
    seq: &[i32],
    new: usize,
    iters: usize,
) -> (f64, Vec<u32>) {
    // `usize::MAX` — сверку с полным forward-ом не делаем (нужен только замер).
    let (t, tok, _, _) = run_decode_compared(model, cfg, device, seq, new, iters, usize::MAX);
    (t, tok)
}

/// Инкрементальный декод + сверка логитов с полным forward-ом.
///
/// Гоняем **ту же** входную последовательность, что и [`run_full`] (токены из
/// LCG, а не собственные предсказания): иначе пути сравнивались бы на разных
/// входах, и «расхождение» ничего бы не значило. Greedy-токены при этом
/// считаются и сверяются отдельно.
///
/// `compare_from` — первая позиция, с которой логиты сверяются с полным
/// forward-ом (обычно начало декодируемой части: сверять весь промпт значило бы
/// гонять 64 полных forward-а ради проверки). Время полных forward-ов в замер
/// **не** входит — только шаги декода.
fn run_decode_compared(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &Device,
    seq: &[i32],
    new: usize,
    iters: usize,
    compare_from: usize,
) -> (f64, Vec<u32>, f32, usize) {
    let mut state = ModelState::new(cfg, 1, iters, device);
    let prompt_len = seq.len() - new;
    let mut tokens = Vec::with_capacity(new);
    let mut worst = 0.0f32;
    let mut compared = 0usize;
    let mut decode_time = 0.0f64;

    for (i, token) in seq.iter().enumerate() {
        // Замер — только шаг декода (внутри него логиты читаются на хост, то
        // есть работа синхронизируется с устройством и время честное).
        let started = Instant::now();
        let values = decode_one(model, cfg, device, &mut state, *token, iters);
        decode_time += started.elapsed().as_secs_f64();

        // Позиции декодируемой части (ровно `new`, те же, что у `run_full`):
        // greedy-токен предсказания, стоящего на позиции `i`.
        if i + 1 >= prompt_len && i + 1 < prompt_len + new {
            tokens.push(argmax(&values));
        }
        if i >= compare_from {
            let reference = full_row(model, cfg, device, &seq[..=i], iters);
            worst = worst.max(max_abs_diff(&values, &reference));
            compared += 1;
        }
    }
    (decode_time, tokens, worst, compared)
}

/// Один шаг декода: логиты позиции токена `token` на хосте.
fn decode_one(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &Device,
    state: &mut ModelState,
    token: i32,
    iters: usize,
) -> Vec<f32> {
    let input = Tensor::<2, Int>::from_data(TensorData::new(vec![token], [1, 1]), device);
    let logits = model.forward_logits_decode(input, state, Some(iters), cfg);
    let [_, s, v] = logits.dims();
    read_row(logits, s - 1, v)
}

/// Логиты последней позиции полного forward-а по `prefix`.
fn full_row(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &Device,
    prefix: &[i32],
    iters: usize,
) -> Vec<f32> {
    let logits = model.forward_logits(tokens_tensor(prefix, device), None, Some(iters), cfg);
    let [_, t, v] = logits.dims();
    read_row(logits, t - 1, v)
}

fn tokens_tensor(values: &[i32], device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(values.to_vec(), [1, values.len()]), device)
}

/// Строка `row` логитов `[1, S, V]` на хосте.
fn read_row(logits: Tensor<3>, row: usize, vocab: usize) -> Vec<f32> {
    logits
        .slice([0..1, row..row + 1, 0..vocab])
        .reshape([vocab])
        .into_data()
        .try_to_vec::<f32>()
        .expect("чтение логитов на хост")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = (0u32, f32::NEG_INFINITY);
    for (i, v) in values.iter().enumerate() {
        if v.is_finite() && *v > best.1 {
            best = (i as u32, *v);
        }
    }
    best.0
}
