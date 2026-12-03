//! Эквивалентность декод-пути полному forward-у.
//!
//! ## Зачем этот тест существует
//!
//! Декод-путь (`SpatialIntel::forward_logits_decode`, `ModelState`) — это
//! **оптимизация**, а не другая модель: на одной и той же последовательности
//! логиты обязаны совпадать. Поэтому здесь два независимых прогона по одним и
//! тем же токенам:
//!
//! * **полный forward** — `forward_logits(tokens[0..=t])` на каждый `t`
//!   (именно так `si generate` работал до появления декод-пути: `O(t)` работы
//!   на токен);
//! * **декод-путь** — `forward_logits_decode` по одному токену с переносом
//!   состояния между шагами.
//!
//! Сравниваются **все** логиты последних 32 позиций (промпт 64 токена), а не
//! argmax: совпасть должен весь вектор, иначе расхождение просто ещё не успело
//! перевернуть максимум.
//!
//! ## Что здесь покрыто по архитектуре
//!
//! Конфигурация теста включает все механизмы, у которых есть состояние:
//!
//! * GDN-2 (рекуррентный `ssm` + кэши причинной свёртки);
//! * full attention внутри recurrent core (гибрид 3:1: слой 3 при
//!   `n_layers = 6`, `full_attention_interval = 4`) — то есть KV-кэш **на
//!   итерацию** loop-а;
//! * loop из 3 итераций над ядром `[2, 4)` с AdaLN-модуляцией и lag-1 history
//!   state;
//! * DCA (`every_n_layers = 2`) — она читает историю слоёв, и в декод-пути
//!   история строится по текущей позиции.
//!
//! Допуск `1e-4` — требование задачи; фактическое расхождение печатается
//! (ожидается на 3–4 порядка меньше, поскольку оба пути считают одну и ту же
//! математику разными порядками операций).

use burn::prelude::*;
use burn::tensor::Int;
use si_core::config::ModelConfig;
use si_model::{ModelState, SpatialIntel};

/// Конфигурация: маленькая модель, но со всеми механизмами состояния.
fn test_cfg() -> ModelConfig {
    let mut cfg = ModelConfig::prototype();
    cfg.vocab_size = 512;
    cfg.d_model = 256;
    cfg.n_layers = 6;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.gdn.n_heads = 4;
    cfg.gdn.head_k_dim = 64;
    cfg.gdn.head_v_dim = 64;
    // loop: 3 итерации над блоками [2, 4) — внутри есть attention-слой 3,
    // поэтому покрывается и «KV-кэш на итерацию».
    cfg.rec.enabled = true;
    cfg.rec.core_start = 2;
    cfg.rec.core_end = 4;
    cfg.rec.n_iter_train = 3;
    cfg.rec.n_iter_eval = 3;
    // DCA на каждом втором слое: слой 2 (внутри ядра) и слой 4 (post).
    cfg.dca.enabled = true;
    cfg.dca.every_n_layers = 2;
    cfg
}

/// `[1, n]` индексы словаря.
fn tokens(values: &[i32], device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(values.to_vec(), [1, values.len()]), device)
}

/// Детерминированная «случайная» последовательность (LCG, без зависимости от
/// весов модели: вход обязан быть одинаковым в обоих путях).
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

/// Прогнать декод-путь по `tokens` и вернуть логиты каждой позиции.
fn decode_all(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &Device,
    seq: &[i32],
    n_iter: usize,
) -> Vec<Vec<f32>> {
    let mut state = ModelState::new(cfg, 1, n_iter, device);
    seq.iter()
        .map(|t| {
            let logits = model.forward_logits_decode(
                tokens(std::slice::from_ref(t), device),
                &mut state,
                Some(n_iter),
                cfg,
            );
            let [_, s, v] = logits.dims();
            assert_eq!(s, 1, "декод обязан вернуть одну позицию");
            logits
                .reshape([v])
                .into_data()
                .try_to_vec::<f32>()
                .expect("чтение логитов декода")
        })
        .collect()
}

/// Логиты позиции `t` из полного forward-а по `seq[0..=t]`.
fn full_forward_at(
    model: &SpatialIntel,
    cfg: &ModelConfig,
    device: &Device,
    seq: &[i32],
    t: usize,
    n_iter: usize,
) -> Vec<f32> {
    let logits = model.forward_logits(tokens(&seq[0..=t], device), None, Some(n_iter), cfg);
    let [_, s, v] = logits.dims();
    assert_eq!(s, t + 1, "полный forward обязан вернуть все позиции");
    logits
        .slice([0..1, s - 1..s, 0..v])
        .reshape([v])
        .into_data()
        .try_to_vec::<f32>()
        .expect("чтение логитов полного forward")
}

/// Максимальное |Δ| по всем логитам двух векторов.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "длины логитов различаются");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// **Главный тест задачи.** Промпт 64 токена, декодируем 32 токена двумя
/// путями, сравниваем все логиты (32 позиции × весь словарь).
#[test]
fn decode_matches_full_forward_prompt64_decode32() {
    const PROMPT: usize = 64;
    const DECODE: usize = 32;

    let device = Device::flex();
    device.seed(2026);
    let cfg = test_cfg();
    cfg.validate().expect("конфигурация теста обязана быть валидной");
    let model = SpatialIntel::init(&cfg, &device);
    let n_iter = cfg.rec.n_iter_eval;

    // входная последовательность (детерминированная, от весов не зависит)
    let seq = token_stream(PROMPT + DECODE, cfg.vocab_size, 42);
    let total = seq.len();

    let decode = decode_all(&model, &cfg, &device, &seq, n_iter);

    // (1) первый токен: сравнивать нечего, кроме себя, поэтому это самая
    // сильная проверка — путь chunked (S = 1) против рекуррентного шага.
    let first_full = full_forward_at(&model, &cfg, &device, &seq, 0, n_iter);
    let first_diff = max_abs_diff(&decode[0], &first_full);
    println!("первый токен (S = 1): max |Δ| = {first_diff:.3e}");
    assert!(
        first_diff <= 1e-4,
        "первый токен: расхождение decode и full forward {first_diff:e} > 1e-4"
    );
    assert_eq!(
        argmax(&decode[0]),
        argmax(&first_full),
        "первый токен: argmax разошёлся"
    );

    // (2) последние DECODE позиций: полный forward по префиксу против декода.
    let mut worst = 0.0f32;
    let mut worst_pos = 0usize;
    let mut argmax_mismatches = 0usize;
    for (t, row) in decode.iter().enumerate().skip(PROMPT - 1) {
        let reference = full_forward_at(&model, &cfg, &device, &seq, t, n_iter);
        let diff = max_abs_diff(row, &reference);
        if diff > worst {
            worst = diff;
            worst_pos = t;
        }
        if argmax(&decode[t]) != argmax(&reference) {
            argmax_mismatches += 1;
            println!(
                "  позиция {t}: argmax {} (decode) vs {} (full forward)",
                argmax(row),
                argmax(&reference)
            );
        }
        assert!(
            diff <= 1e-4,
            "позиция {t}: max |Δ| логитов {diff:e} > 1e-4"
        );
    }
    println!(
        "промпт {PROMPT} + декод {DECODE}: сверено {} позиций, max |Δ| = {worst:.3e} \
         (позиция {worst_pos}), расхождений argmax: {argmax_mismatches}",
        total - (PROMPT - 1)
    );
    assert_eq!(argmax_mismatches, 0, "argmax разошёлся — логиты не эквивалентны");
}

/// То же для конфигурации **без** loop-а (`rec.enabled = false`, `R = 1`):
/// проверяет, что декод не зависит от наличия recurrent core и что при
/// `n_iter = 1` состояние ядра всё равно выделяется корректно.
#[test]
fn decode_matches_full_forward_without_loop() {
    const PROMPT: usize = 8;
    const DECODE: usize = 4;

    let device = Device::flex();
    device.seed(11);
    let mut cfg = test_cfg();
    cfg.rec.enabled = false;
    let model = SpatialIntel::init(&cfg, &device);
    let n_iter = 1;

    let seq = token_stream(PROMPT + DECODE, cfg.vocab_size, 7);
    let decode = decode_all(&model, &cfg, &device, &seq, n_iter);

    let mut worst = 0.0f32;
    for (t, row) in decode.iter().enumerate().skip(PROMPT - 1) {
        let reference = full_forward_at(&model, &cfg, &device, &seq, t, n_iter);
        let diff = max_abs_diff(row, &reference);
        worst = worst.max(diff);
        assert!(
            diff <= 1e-4,
            "позиция {t} (loop выключен): max |Δ| = {diff:e} > 1e-4"
        );
    }
    println!("loop выключен, n_iter = 1: max |Δ| = {worst:.3e}");
}

/// Индекс максимума (`NaN`/`inf` игнорируются) — как в `si generate`.
fn argmax(values: &[f32]) -> usize {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, v) in values.iter().enumerate() {
        if v.is_finite() && *v > best.1 {
            best = (i, *v);
        }
    }
    best.0
}
