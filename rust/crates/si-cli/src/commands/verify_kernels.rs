//! Сверка ядер `si-kernels` с эталоном `si-core` по реестру `plan::KERNELS`.
//!
//! Источник истины — реестр `si_kernels::plan::KERNELS`: по каждому ядру в нём
//! есть имя, `lean_ref`, точность и допуск. Задача этого модуля — пройти по
//! реестру **целиком** и по каждому пункту выдать число:
//!
//! ```text
//! max |ядро(f32) − si_core(f64)|  ≤  plan::KERNELS[i].tolerance ?
//! ```
//!
//! Две ступени:
//!
//! 1. **SIMT** (`si_kernels::simt`, всегда) — та же арифметика, что в ядре, но
//!    записанная по-поточно: скалярные индексы, ручные циклы, раскладка
//!    `[BH, …]` row-major. Сверка с `si_core` на той же машине, что и бинарь.
//! 2. **CUDA** (`si_kernels::cuda`, только фича `cuda`) — те же уравнения
//!    исполняет PTX-код (`super::verify_gpu`, только в сборке с фичей `cuda`).
//!
//! Ядро, для которого проверки нет, **не** пропускается молча: строка сводки
//! получает `FAIL` с пометкой «нет сверки» (инвариант §6.3 `perf-brief.md`).
//! Ядро без CUDA-реализации и машина без карты дают `SKIP` с причиной и `WARN`
//! в stderr: это не «зелено», это «не проверено», и в отчёте это написано.
//!
//! ## Почему decay ограничен и почему `bh > 1`
//!
//! Ограничение на decay — то же, что в [`super::verify_math`] (шапка модуля):
//! каноническая форма `si_core` содержит абсолютные множители `e^{±σ}`, и при
//! `|Σg| ≳ 80` f64 переполняется. Здесь `g ∈ [−0.05, 0]`, на чанк длины `c`
//! набегает `|Σ g| ≤ 0.05·c` (для `c = 64` это 3.2, `e^{3.2} ≈ 25` — запас и в
//! f32). `bh = 2` берётся намеренно: смещения `bh·d·…` — самое частое место
//! ошибки порта, и на одной голове они не проверяются вовсе.

use anyhow::{Context, Result};
use si_core::math::{self as core, Matrix, Step};
use si_core::rng::{SplitMix64, derive_seed};
use si_kernels::plan::{KERNELS, KernelSpec};
use si_kernels::simt;

use super::verify_math::CheckRow;

#[cfg(feature = "cuda")]
use super::verify_gpu::Gpu;

/// Канал seed-а для генерации случаев сверки ядер.
const CHANNEL_KERNEL: u64 = 0x5E;

/// Предел модуля decay на шаг: та же «безопасная» область, что в `verify_math`.
const DECAY_STEP_MAX: f64 = 0.05;

/// Причина `SKIP` в сборке без CUDA (в cuda-сборке не используется).
#[cfg_attr(feature = "cuda", allow(dead_code))]
const NO_CUDA_FEATURE: &str = "сборка без feature cuda";

/// Геометрия одного случая сверки.
#[derive(Debug, Clone, Copy)]
struct Case {
    /// Размерность ключа/erase.
    dk: usize,
    /// Размерность значения.
    dv: usize,
    /// Длина чанка.
    c: usize,
    /// Число батч-голов (ось `z` в ядрах).
    bh: usize,
}

/// Наборы форм, на которых сверяется каждое чанковое ядро.
///
/// 1. **Реальная форма** `research()`/`prototype()`: `dk = dv = 64`,
///    `chunk_size = 64` (`si-core/src/config.rs:397, 472`). Именно здесь
///    работает длинная нильпотентная сумма `Σ_{l<64}(−N)^l`, то есть проверяется
///    тот режим, ради которого в `plan.rs` стоят допуски 2e-3/5e-3;
/// 2. prototype-масштаб `dk = dv = 32`, чанк 8 — дешёвый случай с другим
///    отношением `c/dk`;
/// 3. **некратная тайлу** форма `dk = 5`, `dv = 3`, `c = 3` — граничные потоки
///    (`i ≥ dk`, `j ≥ dv`) и хвостовые блоки.
const CASES: &[Case] = &[
    Case {
        dk: 64,
        dv: 64,
        c: 64,
        bh: 2,
    },
    Case {
        dk: 32,
        dv: 32,
        c: 8,
        bh: 2,
    },
    Case {
        dk: 5,
        dv: 3,
        c: 3,
        bh: 2,
    },
];

/// Наблюдённые отклонения одного ядра от эталона.
struct Observed {
    /// `max |simt − si_core|` по всем случаям.
    simt: f64,
    /// `max |cuda − si_core|`, если GPU-сверка состоялась.
    cuda: Option<f64>,
    /// Причина, по которой GPU-сверки нет (`Some` — сверки не было).
    cuda_skip: Option<String>,
}

/// Прогнать сверку всех ядер реестра.
///
/// Возвращает по две строки на ядро (SIMT и CUDA) в порядке `plan::KERNELS` —
/// так сводка читается как сам реестр.
pub fn check_registry() -> Result<Vec<CheckRow>> {
    #[cfg(feature = "cuda")]
    match Gpu::open() {
        Ok(gpu) => println!("CUDA-устройство: {}", gpu.name()),
        Err(e) => eprintln!("WARN: GPU-сверка ядер выключена — {e}"),
    }

    let mut rows = Vec::with_capacity(2 * KERNELS.len());
    for spec in KERNELS {
        let observed = match run_kernel(spec) {
            Ok(observed) => observed,
            // Ошибка генерации/эталона — это FAIL проверки, а не паника:
            // строка обязана попасть в сводку, даже если числа нет.
            Err(e) => {
                rows.push(CheckRow::failed(
                    format!("{} [simt]", spec.name),
                    spec.lean_ref,
                    spec.tolerance,
                    format!("нет сверки: {e:#}"),
                ));
                continue;
            }
        };

        rows.push(CheckRow::checked(
            format!("{} [simt]", spec.name),
            spec.lean_ref,
            spec.tolerance,
            observed.simt,
        ));
        rows.push(match observed.cuda {
            Some(err) => CheckRow::checked(
                format!("{} [cuda]", spec.name),
                spec.lean_ref,
                spec.tolerance,
                err,
            ),
            None => {
                let reason = observed
                    .cuda_skip
                    .unwrap_or_else(|| "нет CUDA-сверки".to_string());
                eprintln!(
                    "WARN: {} [cuda]: сверка не выполнялась — {reason}",
                    spec.name
                );
                CheckRow::skipped(
                    format!("{} [cuda]", spec.name),
                    spec.lean_ref,
                    spec.tolerance,
                    reason,
                )
            }
        });
    }
    Ok(rows)
}

/// Прогнать сверку одного ядра реестра по его имени.
///
/// Имя — ключ связи реестра и проверки: ядро, добавленное в `KERNELS` без
/// ветки здесь, получает `FAIL` «нет сверки» (инвариант §6.3 `perf-brief.md`).
fn run_kernel(spec: &KernelSpec) -> Result<Observed> {
    match spec.name {
        "recurrent_step" => run_all(check_recurrent_step),
        "chunk_kkt" => run_all(check_chunk_kkt),
        "solve_tril" => run_all(check_solve_tril),
        "chunk_wu" => run_all(check_chunk_wu),
        "chunk_state_scan" => run_all(check_chunk_state_step),
        "chunk_out" => run_all(check_chunk_out),
        other => anyhow::bail!(
            "ядро `{other}` есть в plan::KERNELS, но сверки для него нет \
             (добавьте ветку в run_kernel, si-cli/src/commands/verify_kernels.rs)"
        ),
    }
}

/// Прогнать проверку `check` по всем случаям [`CASES`] и собрать максимумы.
fn run_all(check: fn(&Case, u64) -> Result<Observed>) -> Result<Observed> {
    let mut out = Observed {
        simt: 0.0,
        cuda: None,
        cuda_skip: None,
    };
    for (i, case) in CASES.iter().enumerate() {
        let seed = derive_seed(0xC0FFEE, CHANNEL_KERNEL, i as u64);
        let observed = check(case, seed)
            .with_context(|| format!("dk={} dv={} c={}", case.dk, case.dv, case.c))?;
        out.simt = out.simt.max(observed.simt);
        out.cuda = match (observed.cuda, out.cuda) {
            (Some(x), Some(acc)) => Some(acc.max(x)),
            (Some(x), None) => Some(x),
            (None, prev) => prev,
        };
        if out.cuda_skip.is_none() {
            out.cuda_skip = observed.cuda_skip;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Генерация входов случая.
// ---------------------------------------------------------------------------

/// Срез `n` элементов головы `h`.
fn hs(buf: &[f32], h: usize, n: usize) -> &[f32] {
    &buf[h * n..(h + 1) * n]
}

/// Изменяемый срез `n` элементов головы `h`.
fn hs_mut(buf: &mut [f32], h: usize, n: usize) -> &mut [f32] {
    &mut buf[h * n..(h + 1) * n]
}

/// `Vec<f64>` → `Vec<f32>` (эталон `si_core` в точности ядра).
fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// Случайный шаг в «модельном» масштабе: `‖k‖ ≈ 1`, `u = b ⊙ k`, `‖wv‖ ≈ 1`.
///
/// `u = b ⊙ k` (поканальный erase, GDN-2 arXiv:2605.22791) — форма `chan`-ветви
/// `verify_math`: проверяется ядро, а не геометрия записи (её держит `beta_guard`
/// в спецификации).
fn random_step(rng: &mut SplitMix64, dk: usize, dv: usize) -> Step {
    let inv_k = 1.0 / (dk as f64).sqrt();
    let k: Vec<f64> = (0..dk).map(|_| rng.normal() * inv_k).collect();
    let u: Vec<f64> = k.iter().map(|ki| rng.uniform(0.0, 1.5) * ki).collect();
    let inv_v = 1.0 / (dv as f64).sqrt();
    Step {
        k,
        u,
        g: -rng.uniform(0.0, DECAY_STEP_MAX),
        wv: (0..dv).map(|_| rng.normal() * inv_v).collect(),
    }
}

/// Шаги случая по головам: `[bh][c]`.
fn case_steps(case: &Case, seed: u64) -> Vec<Vec<Step>> {
    let mut rng = SplitMix64::new(seed);
    (0..case.bh)
        .map(|_| {
            (0..case.c)
                .map(|_| random_step(&mut rng, case.dk, case.dv))
                .collect()
        })
        .collect()
}

/// Случайное состояние `[bh, dk, dv]` (плоское, f64).
fn case_state(case: &Case, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed ^ 0xA5A5);
    (0..case.bh * case.dk * case.dv)
        .map(|_| rng.normal())
        .collect()
}

/// Случайный запрос `[bh, dk]` с `‖q‖ ≈ 1`.
fn case_query(case: &Case, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed ^ 0x1234_5678);
    let inv = 1.0 / (case.dk as f64).sqrt();
    (0..case.bh * case.dk).map(|_| rng.normal() * inv).collect()
}

// ---------------------------------------------------------------------------
// Упаковка: `[bh][c]` шаги → плоские буферы `[bh, c, d]` раскладки ядра.
// ---------------------------------------------------------------------------

/// Плоский `[bh, c, d]` буфер из поля шага (`k`, `u`, `wv`).
fn pack_steps(steps: &[Vec<Step>], field: impl Fn(&Step) -> &[f64], d: usize) -> Vec<f32> {
    let c = steps.first().map_or(0, Vec::len);
    let mut out = Vec::with_capacity(steps.len() * c * d);
    for head in steps {
        for s in head {
            out.extend(to_f32(field(s)));
        }
    }
    out
}

/// Плоский `[bh, d]` буфер из **нулевого** шага каждой головы.
///
/// Нужен одношаговым ядрам (`recurrent_step`): там на голову приходится ровно
/// один вектор, а не чанк `[bh, c, d]`. Используется только GPU-сверкой,
/// поэтому в сборке без `cuda` не вызывается.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn pack_one_step(steps: &[Vec<Step>], field: impl Fn(&Step) -> &[f64]) -> Vec<f32> {
    let mut out = Vec::new();
    for head in steps {
        if let Some(first) = head.first() {
            out.extend(to_f32(field(first)));
        }
    }
    out
}

/// Плоский `[bh]` буфер скаляра **нулевого** шага каждой головы (decay `g`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn pack_one_scalar(steps: &[Vec<Step>], field: impl Fn(&Step) -> f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(steps.len());
    for head in steps {
        if let Some(first) = head.first() {
            out.push(field(first) as f32);
        }
    }
    out
}

/// Плоский `[bh, c]` буфер включающих префиксных сумм decay (`σ`).
fn pack_sigma(steps: &[Vec<Step>]) -> Vec<f32> {
    let mut out = Vec::new();
    for head in steps {
        out.extend(to_f32(&core::cum_decay(head)));
    }
    out
}

/// Матрица головы `h` из плоского состояния.
fn head_matrix(state: &[f32], h: usize, dk: usize, dv: usize) -> Result<Matrix> {
    let rows = hs(state, h, dk * dv).iter().map(|&x| x as f64).collect();
    Matrix::from_vec(dk, dv, rows).context("состояние головы")
}

/// Положить матрицу `m` в плоский буфер `[bh, …]` на место головы `h`.
fn put_matrix(m: &Matrix, h: usize, n: usize, out: &mut [f64]) {
    out[h * n..(h + 1) * n].copy_from_slice(m.as_slice());
}

/// Максимальное поэлементное расхождение `f32`-результата с `f64`-эталоном.
fn max_abs(got: &[f32], want: &[f64]) -> f64 {
    got.iter()
        .zip(want.iter())
        .map(|(a, b)| (*a as f64 - b).abs())
        .fold(0.0f64, f64::max)
}

// ---------------------------------------------------------------------------
// GPU-ступень: одна точка ветвления по фиче и по наличию карты.
// ---------------------------------------------------------------------------

/// Открыть клиент и выполнить сверку; `Err` — причина, по которой сверки не было.
#[cfg(feature = "cuda")]
fn gpu_eval(check: impl FnOnce(&Gpu) -> Result<f64>) -> std::result::Result<f64, String> {
    let gpu = Gpu::open().map_err(|e| format!("нет CUDA-устройства: {e}"))?;
    check(&gpu).map_err(|e| format!("ошибка запуска ядра: {e:#}"))
}

// ---------------------------------------------------------------------------
// 1. recurrent_step — `S' = (I − k uᵀ)(e^g • S) + k wvᵀ`, `o = S'ᵀq`
// ---------------------------------------------------------------------------

fn check_recurrent_step(case: &Case, seed: u64) -> Result<Observed> {
    let (dk, dv, bh) = (case.dk, case.dv, case.bh);
    let (n_state, n_vec, n_val) = (dk * dv, dk, dv);
    let steps = case_steps(case, seed);
    let state0 = case_state(case, seed);
    let q = case_query(case, seed);
    let (state0_32, q_32) = (to_f32(&state0), to_f32(&q));

    // Эталон: `gdn2Step`, затем `readOut` уже обновлённого состояния
    // (выход шага читается из `S'` — так же, как в decode-ядре).
    let mut ref_state = vec![0.0f64; bh * n_state];
    let mut ref_out = vec![0.0f64; bh * n_val];
    for h in 0..bh {
        let s0 = head_matrix(&state0_32, h, dk, dv)?;
        let s1 = core::gdn2_step(&steps[h][0], &s0)?;
        let out = core::read_out(&s1, &q[h * n_vec..(h + 1) * n_vec])?;
        put_matrix(&s1, h, n_state, &mut ref_state);
        ref_out[h * n_val..(h + 1) * n_val].copy_from_slice(&out);
    }

    // SIMT-эталон раскладки ядра.
    let mut simt_state = state0_32.clone();
    let mut simt_out = vec![0.0f32; bh * n_val];
    for (h, head) in steps.iter().enumerate() {
        let step = &head[0];
        simt::recurrent_step(
            hs_mut(&mut simt_state, h, n_state),
            hs_mut(&mut simt_out, h, n_val),
            hs(&q_32, h, n_vec),
            &to_f32(&step.k),
            &to_f32(&step.u),
            &to_f32(&step.wv),
            step.g as f32,
            dk,
            dv,
        );
    }
    let simt = max_abs(&simt_state, &ref_state).max(max_abs(&simt_out, &ref_out));

    // GPU: буферы `[bh, …]` в раскладке `(i, j, bh)` из `verify_gpu`. Внимание:
    // это **одношаговое** ядро, поэтому на голову идёт ровно один вектор
    // (`[bh, dk]`/`[bh, dv]`/`[bh]`), а не весь чанк `[bh, c, dk]` — иначе
    // головы разъедутся по смещению `bh · d`.
    #[cfg(feature = "cuda")]
    let cuda = gpu_eval(|gpu| {
        let (state, out) = gpu.recurrent_step(
            bh,
            dk,
            dv,
            &q_32,
            &pack_one_step(&steps, |s| s.k.as_slice()),
            &pack_one_step(&steps, |s| s.u.as_slice()),
            &pack_one_step(&steps, |s| s.wv.as_slice()),
            &pack_one_scalar(&steps, |s| s.g),
            &state0_32,
        )?;
        Ok(max_abs(&state, &ref_state).max(max_abs(&out, &ref_out)))
    });
    #[cfg(not(feature = "cuda"))]
    let cuda: std::result::Result<f64, String> = Err(NO_CUDA_FEATURE.to_string());

    Ok(observed(simt, cuda))
}

// ---------------------------------------------------------------------------
// 2. chunk_kkt — `A_ij = (u_i·k_j)·e^{σ_i−σ_j}, j < i`
// ---------------------------------------------------------------------------

fn check_chunk_kkt(case: &Case, seed: u64) -> Result<Observed> {
    let (c, dk, bh) = (case.c, case.dk, case.bh);
    let steps = case_steps(case, seed);
    let k_all = pack_steps(&steps, |s| s.k.as_slice(), dk);
    let u_all = pack_steps(&steps, |s| s.u.as_slice(), dk);
    let sigma = pack_sigma(&steps);

    let mut ref_a = vec![0.0f64; bh * c * c];
    let mut simt_a = vec![0.0f32; bh * c * c];
    for (h, head) in steps.iter().enumerate() {
        put_matrix(&core::chunk_a(head)?, h, c * c, &mut ref_a);
        simt::chunk_kkt(
            hs_mut(&mut simt_a, h, c * c),
            hs(&k_all, h, c * dk),
            hs(&u_all, h, c * dk),
            hs(&sigma, h, c),
            c,
            dk,
        );
    }
    let simt = max_abs(&simt_a, &ref_a);

    #[cfg(feature = "cuda")]
    let cuda = gpu_eval(|gpu| {
        let a = gpu.chunk_kkt(bh, c, dk, &k_all, &u_all, &sigma)?;
        Ok(max_abs(&a, &ref_a))
    });
    #[cfg(not(feature = "cuda"))]
    let cuda: std::result::Result<f64, String> = Err(NO_CUDA_FEATURE.to_string());

    Ok(observed(simt, cuda))
}

// ---------------------------------------------------------------------------
// 3. solve_tril — `T = (I + N)^{-1} = Σ_{l<C}(−N)^l`
// ---------------------------------------------------------------------------

fn check_solve_tril(case: &Case, seed: u64) -> Result<Observed> {
    let (c, bh) = (case.c, case.bh);
    let steps = case_steps(case, seed);

    let mut a_all = vec![0.0f32; bh * c * c];
    let mut ref_t = vec![0.0f64; bh * c * c];
    let mut simt_t = vec![0.0f32; bh * c * c];
    for h in 0..bh {
        let a = core::chunk_a(&steps[h])?;
        let t = core::nilpotent_inverse(&core::strict_lower(&a)?)?;
        put_matrix(&t, h, c * c, &mut ref_t);
        // Вход ядра — уже строго нижняя `A` (как её видит `chunkT`).
        let a32 = to_f32(a.as_slice());
        a_all[h * c * c..(h + 1) * c * c].copy_from_slice(&a32);
        simt::solve_tril(hs_mut(&mut simt_t, h, c * c), hs(&a_all, h, c * c), c);
    }
    let simt = max_abs(&simt_t, &ref_t);

    #[cfg(feature = "cuda")]
    let cuda = gpu_eval(|gpu| {
        let t = gpu.solve_tril(bh, c, &a_all)?;
        Ok(max_abs(&t, &ref_t))
    });
    #[cfg(not(feature = "cuda"))]
    let cuda: std::result::Result<f64, String> = Err(NO_CUDA_FEATURE.to_string());

    Ok(observed(simt, cuda))
}

// ---------------------------------------------------------------------------
// 4. chunk_wu — `W = T Ũ`, `U = T V`
// ---------------------------------------------------------------------------

fn check_chunk_wu(case: &Case, seed: u64) -> Result<Observed> {
    let (c, dk, dv, bh) = (case.c, case.dk, case.dv, case.bh);
    let steps = case_steps(case, seed);

    let mut ref_w = vec![0.0f64; bh * c * dk];
    let mut ref_u = vec![0.0f64; bh * c * dv];
    let mut simt_w = vec![0.0f32; bh * c * dk];
    let mut simt_u = vec![0.0f32; bh * c * dv];
    for (h, head) in steps.iter().enumerate() {
        let t = core::chunk_t_m(head)?;
        let ut = core::chunk_u_t(head)?;
        let v = core::chunk_val(head)?;
        let (w, u) = core::chunk_wu(head)?;
        put_matrix(&w, h, c * dk, &mut ref_w);
        put_matrix(&u, h, c * dv, &mut ref_u);
        simt::chunk_wu(
            hs_mut(&mut simt_w, h, c * dk),
            hs_mut(&mut simt_u, h, c * dv),
            &to_f32(t.as_slice()),
            &to_f32(ut.as_slice()),
            &to_f32(v.as_slice()),
            c,
            dk,
            dv,
        );
    }
    let simt = max_abs(&simt_w, &ref_w).max(max_abs(&simt_u, &ref_u));

    // Отдельного `#[cube]`-ядра нет: в `chunk_state_step` матрица `W` не
    // materialize-ится (там сразу считается `E = U − W S`).
    let cuda: std::result::Result<f64, String> =
        Err("нет #[cube]-ядра (W не materialize-ится; K-T2)".to_string());

    Ok(observed(simt, cuda))
}

// ---------------------------------------------------------------------------
// 5. chunk_state_scan — `S' = e^{σ_last} • (S + K̃ᵀ (U − W S))`
// ---------------------------------------------------------------------------

fn check_chunk_state_step(case: &Case, seed: u64) -> Result<Observed> {
    let (c, dk, dv, bh) = (case.c, case.dk, case.dv, case.bh);
    let steps = case_steps(case, seed);
    let state0_32 = to_f32(&case_state(case, seed));

    let mut kt_all = vec![0.0f32; bh * c * dk];
    let mut w_all = vec![0.0f32; bh * c * dk];
    let mut u_all = vec![0.0f32; bh * c * dv];
    let mut decay_last = vec![0.0f32; bh];
    let mut ref_state = vec![0.0f64; bh * dk * dv];
    for h in 0..bh {
        let kt = core::chunk_k_t(&steps[h])?;
        let (w, u) = core::chunk_wu(&steps[h])?;
        let s1 = core::chunk_transition(&steps[h], &head_matrix(&state0_32, h, dk, dv)?)?;
        put_matrix(&s1, h, dk * dv, &mut ref_state);
        kt_all[h * c * dk..(h + 1) * c * dk].copy_from_slice(&to_f32(kt.as_slice()));
        w_all[h * c * dk..(h + 1) * c * dk].copy_from_slice(&to_f32(w.as_slice()));
        u_all[h * c * dv..(h + 1) * c * dv].copy_from_slice(&to_f32(u.as_slice()));
        decay_last[h] = core::total_decay(&steps[h]).exp() as f32;
    }

    let mut simt_state = state0_32.clone();
    for (h, &decay_h) in decay_last.iter().enumerate() {
        simt::chunk_state_step(
            hs_mut(&mut simt_state, h, dk * dv),
            hs(&kt_all, h, c * dk),
            hs(&w_all, h, c * dk),
            hs(&u_all, h, c * dv),
            decay_h,
            c,
            dk,
            dv,
        );
    }
    let simt = max_abs(&simt_state, &ref_state);

    #[cfg(feature = "cuda")]
    let cuda = gpu_eval(|gpu| {
        let state = gpu.chunk_state_step(
            bh,
            c,
            dk,
            dv,
            &kt_all,
            &w_all,
            &u_all,
            &decay_last,
            &state0_32,
        )?;
        Ok(max_abs(&state, &ref_state))
    });
    #[cfg(not(feature = "cuda"))]
    let cuda: std::result::Result<f64, String> = Err(NO_CUDA_FEATURE.to_string());

    Ok(observed(simt, cuda))
}

// ---------------------------------------------------------------------------
// 6. chunk_out — `o_j = e^{σ_j}(Sᵀq + Σ_{i≤j}(k̃_i·q)E_i)`
// ---------------------------------------------------------------------------

fn check_chunk_out(case: &Case, seed: u64) -> Result<Observed> {
    let (c, dk, dv, bh) = (case.c, case.dk, case.dv, case.bh);
    let steps = case_steps(case, seed);
    let state0_32 = to_f32(&case_state(case, seed));
    let q = case_query(case, seed);
    let q_32 = to_f32(&q);
    let sigma = pack_sigma(&steps);

    let mut ref_outs = vec![0.0f64; bh * c * dv];
    let mut simt_outs = vec![0.0f32; bh * c * dv];
    for h in 0..bh {
        let s0 = head_matrix(&state0_32, h, dk, dv)?;
        let outs = core::chunk_outs(&steps[h], &q[h * dk..(h + 1) * dk], &s0)?;
        put_matrix(&outs, h, c * dv, &mut ref_outs);

        let kt = core::chunk_k_t(&steps[h])?;
        let (w, u) = core::chunk_wu(&steps[h])?;
        simt::chunk_out(
            hs_mut(&mut simt_outs, h, c * dv),
            &to_f32(kt.as_slice()),
            &to_f32(w.as_slice()),
            &to_f32(u.as_slice()),
            hs(&q_32, h, dk),
            hs(&sigma, h, c),
            hs(&state0_32, h, dk * dv),
            c,
            dk,
            dv,
        );
    }
    let simt = max_abs(&simt_outs, &ref_outs);

    // Ядра выхода чанка на GPU нет: decode-ядро считает `o` только для одного
    // шага. Закрывается вместе с fused-ядром (K-T2/K1).
    let cuda: std::result::Result<f64, String> =
        Err("нет #[cube]-ядра выхода чанка (K-T2/K1)".to_string());

    Ok(observed(simt, cuda))
}

/// Собрать [`Observed`] из результата GPU-ступени.
fn observed(simt: f64, cuda: std::result::Result<f64, String>) -> Observed {
    match cuda {
        Ok(err) => Observed {
            simt,
            cuda: Some(err),
            cuda_skip: None,
        },
        Err(reason) => Observed {
            simt,
            cuda: None,
            cuda_skip: Some(reason),
        },
    }
}

/// Проверить, что реестр и набор проверок согласованы.
///
/// Тест намеренно слабый по форме и сильный по смыслу: он падает, если в
/// `KERNELS` появится имя без ветки в [`run_kernel`], и печатает, какое именно.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_registered_kernel_has_a_check() {
        for spec in KERNELS {
            if let Err(e) = run_kernel(spec) {
                let msg = format!("{e:#}");
                assert!(
                    !msg.contains("сверки для него нет"),
                    "ядро {} есть в реестре, но сверки нет: {msg}",
                    spec.name
                );
            }
        }
    }

    #[test]
    fn packing_follows_head_layout() {
        let case = Case {
            dk: 2,
            dv: 2,
            c: 3,
            bh: 2,
        };
        let steps = case_steps(&case, 7);
        let k = pack_steps(&steps, |s| s.k.as_slice(), case.dk);
        assert_eq!(k.len(), case.bh * case.c * case.dk);
        // Первая голова — первые `c·dk` элементов, вторая — следующие.
        assert_eq!(hs(&k, 0, case.c * case.dk), &k[..case.c * case.dk]);
        assert_eq!(k[0], steps[0][0].k[0] as f32);
        assert_eq!(k[case.c * case.dk], steps[1][0].k[0] as f32);
    }

    /// Одношаговое ядро ждёт `[bh, d]`, а не `[bh, c, d]`: перепутать эти формы
    /// легко, а цена — «головы разъехались» на GPU (ловилось воротами G3).
    #[test]
    fn one_step_buffers_are_strictly_per_head() {
        let case = Case {
            dk: 3,
            dv: 2,
            c: 4,
            bh: 2,
        };
        let steps = case_steps(&case, 3);
        let k = pack_one_step(&steps, |s| s.k.as_slice());
        assert_eq!(k.len(), case.bh * case.dk);
        assert_eq!(hs(&k, 1, case.dk), &to_f32(&steps[1][0].k)[..]);
        let g = pack_one_scalar(&steps, |s| s.g);
        assert_eq!(g.len(), case.bh);
        assert_eq!(g[1], steps[1][0].g as f32);
        // Чанковые буферы — наоборот, с осью чанка.
        let k_all = pack_steps(&steps, |s| s.k.as_slice(), case.dk);
        assert_eq!(k_all.len(), case.bh * case.c * case.dk);
    }

    #[test]
    fn sigma_is_inclusive_prefix() {
        let case = Case {
            dk: 2,
            dv: 2,
            c: 3,
            bh: 1,
        };
        let steps = case_steps(&case, 11);
        let sigma = pack_sigma(&steps);
        let mut acc = 0.0f64;
        for (i, s) in steps[0].iter().enumerate() {
            acc += s.g;
            assert!((sigma[i] as f64 - acc).abs() < 1e-6);
        }
    }

    #[test]
    fn cases_are_non_degenerate() {
        for case in CASES {
            assert!(case.dk > 0 && case.dv > 0 && case.c > 0);
            // Больше одной головы: смещения `bh·d·…` — отдельный класс ошибок.
            assert!(case.bh > 1, "нужно ≥ 2 голов, иначе ось z не проверяется");
        }
    }
}
