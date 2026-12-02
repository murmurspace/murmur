//! Команда `verify-math` — исполняемая спецификация T2.MAIN.
//!
//! Команда проверяет то, ради чего существует `si-core`: **chunked-WY форма
//! GDN-2 (трейн) совпадает с рекуррентной формой (инференс)** на случайных
//! конфигурациях. Это же число потом защищает порт в Burn/CubeCL: если ядро
//! расходится с `si-core` больше допуска, виновато ядро, а не эталон.
//!
//! Проверяется:
//!
//! 1. `chunk_equiv` (T2.MAIN) — состояние после чанков против последнего
//!    состояния рекуррентного scan-а, для `C = 1..=max_chunk` и разного числа
//!    чанков;
//! 2. `chunk_outs_equiv` (T2.C) — попарные выходы внутри чанка;
//! 3. `dca_init_identity` (T4.1) — `dca_combine` с init-весами возвращает
//!    последний слой стека (ретрофит-совместимость DCA);
//! 4. `ContractionCertificate` (T1.3) — при `--all` печатается, применима ли
//!    гипотеза `ρ < 1` к сгенерированным шагам.
//!
//! ## Почему decay ограничен
//!
//! Каноническая форма `si-core` содержит абсолютные множители `e^{±σ}`
//! (см. оговорку в шапке `math/chunk.rs`): при `|Σg| ≳ 80` f64 переполняется, и
//! расхождение будет артефактом представления, а не ошибкой преобразования.
//! Поэтому на шаг берётся `g ∈ [−0.05, 0]`, а чанк — не длиннее `max_chunk`.
//! Проверка «быстрого пути» с под-чанковой нормировкой (`SubChunkScale`) —
//! задача сверки `si-model` vs `si-core`, а не этой команды.

use anyhow::{anyhow, bail, Result};
use si_core::math::{
    ContractionCertificate, Matrix, Step, beta_guard, chunk_equiv, chunk_outs_equiv, chunk_steps,
    chunked_run, dca_combine, dca_init_weights, recurrent,
};
use si_core::rng::{SplitMix64, derive_seed};

/// Канал seed-а для генерации случаев.
const CHANNEL_CASE: u64 = 0x7E;

/// Аргументы `verify-math`.
#[derive(Debug, clap::Args)]
pub struct VerifyMathArgs {
    /// Число случайных конфигураций.
    #[arg(long, default_value_t = 64)]
    pub cases: usize,

    /// Допуск на расхождение (абсолютный, по элементам state).
    #[arg(long, default_value_t = 1e-10)]
    pub tol: f64,

    /// Корневой seed.
    #[arg(long, default_value_t = 0xC0FFEE)]
    pub seed: u64,

    /// Максимальная длина чанка.
    #[arg(long, default_value_t = 16)]
    pub max_chunk: usize,

    /// Максимальная размерность головы.
    #[arg(long, default_value_t = 6)]
    pub max_dim: usize,

    /// Дополнительно печатать анализ сертификата сжатия (T1.3).
    #[arg(long)]
    pub all: bool,
}

/// Итог одного случая.
#[derive(Debug, Clone)]
struct CaseResult {
    label: String,
    state_err: f64,
    outs_err: f64,
    /// Результат контрактной проверки `si_core::math::chunk_equiv` при `--tol`.
    contract_ok: bool,
    certificate: Option<(f64, f64)>,
}

/// Выполнить команду.
pub fn run(args: VerifyMathArgs) -> Result<()> {
    if args.cases == 0 {
        bail!("--cases 0: нечего проверять");
    }
    if !(args.tol.is_finite() && args.tol > 0.0) {
        bail!("--tol должен быть положительным и конечным");
    }
    if args.max_chunk == 0 || args.max_dim == 0 {
        bail!("--max-chunk и --max-dim должны быть > 0");
    }

    println!(
        "verify-math: cases={}, tol={:.1e}, max_chunk={}, max_dim={}",
        args.cases, args.tol, args.max_chunk, args.max_dim
    );
    println!(
        "{:<48} {:>12} {:>12} {:>10}",
        "case", "|Δstate|", "|Δouts|", "chunk_equiv"
    );

    let mut results = Vec::with_capacity(args.cases);
    let mut failures = Vec::new();

    for case in 0..args.cases {
        let result = run_case(args.seed, case as u64, &args)?;
        let state_ok = result.state_err <= args.tol;
        let outs_ok = result.outs_err <= args.tol;
        println!(
            "{:<48} {:>12.3e} {:>12.3e} {:>10}",
            result.label,
            result.state_err,
            result.outs_err,
            if state_ok { "ok" } else { "FAIL" }
        );
        if !state_ok || !outs_ok || !result.contract_ok {
            failures.push(result.label.clone());
        }
        results.push(result);
    }

    let max_state = results
        .iter()
        .map(|r| r.state_err)
        .fold(0.0f64, f64::max);
    let max_outs = results.iter().map(|r| r.outs_err).fold(0.0f64, f64::max);

    // DCA T4.1: init-веса возвращают последний слой стека.
    let dca_err = check_dca_identity(args.seed)?;
    println!("\nDCA.dca_init_identity (T4.1): max|Δ| = {dca_err:.3e}");

    if args.all {
        let applicable = results
            .iter()
            .filter(|r| r.certificate.is_some())
            .count();
        println!(
            "T1.3 (ρ < 1): сертификат применим в {applicable} из {} случаев \
             (остальные — шаги вне области сжатия, это ожидаемо при β > 2/‖k‖²)",
            results.len()
        );
        if let Some((rho, bound)) = results.iter().filter_map(|r| r.certificate).next() {
            println!("  пример: ρmax = {rho:.4}, ‖Sᵀq‖ ≤ {bound:.4}");
        }
    }

    println!(
        "\nитого: max|Δstate| = {max_state:.3e}, max|Δouts| = {max_outs:.3e}, допуск {:.1e}",
        args.tol
    );

    if !failures.is_empty() {
        bail!(
            "нарушена эквивалентность в {} случаях из {}: {:?}",
            failures.len(),
            args.cases,
            &failures[..failures.len().min(5)]
        );
    }
    if dca_err > args.tol {
        bail!("DCA init не тождественен: max|Δ| = {dca_err:.3e}");
    }
    println!("T2.MAIN и T4.1 подтверждены на случайных конфигурациях");
    Ok(())
}

/// Прогнать один случай.
fn run_case(seed: u64, case: u64, args: &VerifyMathArgs) -> Result<CaseResult> {
    let mut rng = SplitMix64::new(derive_seed(seed, CHANNEL_CASE, case));
    let dk = 1 + rng.below(args.max_dim as u64) as usize;
    let dv = 1 + rng.below(args.max_dim as u64) as usize;
    let n_chunks = 1 + rng.below(4) as usize;
    let symmetric = rng.below(2) == 0;
    // Ограниченный decay: см. модульную документацию (f64-переполнение e^{±σ}).
    let decay_scale = [0.0, 0.01, 0.05][rng.below(3) as usize];

    let mut chunks: Vec<Vec<Step>> = Vec::with_capacity(n_chunks);
    for _ in 0..n_chunks {
        let len = 1 + rng.below(args.max_chunk as u64) as usize;
        let mut chunk = Vec::with_capacity(len);
        for _ in 0..len {
            chunk.push(random_step(&mut rng, dk, dv, decay_scale, symmetric));
        }
        chunks.push(chunk);
    }

    let s0 = Matrix::zeros(dk, dv);
    let steps = chunk_steps(&chunks);

    // 1) Состояние после чанков против рекуррентного scan-а.
    let chunked = chunked_run(&chunks, &s0)?;
    let states = recurrent(&steps, &s0)?;
    let last = states
        .last()
        .ok_or_else(|| anyhow!("recurrent вернул пустой список состояний"))?;
    let state_err = max_abs_diff(&chunked, last);

    // 2) Контрактная проверка si-core (T2.MAIN) с тем же допуском, что в CLI:
    //    подменять допуск фактической ошибкой значило бы проверять себя собой.
    let contract_ok = match chunk_equiv(&chunks, &s0, args.tol) {
        Ok(()) => true,
        Err(e) => {
            eprintln!("case {case}: chunk_equiv(T2.MAIN) провалился: {e}");
            false
        }
    };

    // 3) Выходы чанка против readOut (T2.C) — на первом чанке и ненулевом state.
    let first = chunks
        .first()
        .ok_or_else(|| anyhow!("нет ни одного чанка"))?;
    let mut q = vec![0.0f64; dk];
    for x in q.iter_mut() {
        *x = rng.normal();
    }
    // Стартовый state берём после «разогрева» рекуррентой, чтобы проверять
    // ненулевое состояние: на нулевом state часть ошибок маскируется.
    let warm = recurrent(&steps[..steps.len().min(3)], &s0)?;
    let warm_state = warm.last().cloned().unwrap_or_else(|| s0.clone());
    let outs_err = match chunk_outs_equiv(first, &q, &warm_state, args.tol.max(1e-12)) {
        Ok(()) => 0.0,
        Err(_) => {
            // Считаем фактическую ошибку, чтобы вернуть число, а не только факт.
            let outs = si_core::math::chunk_outs(first, &q, &warm_state)?;
            let states = recurrent(first, &warm_state)?;
            let mut err = 0.0f64;
            for j in 0..first.len() {
                let expect = si_core::math::read_out(&states[j], &q)?;
                for (a, b) in outs.row(j).iter().zip(expect.iter()) {
                    err = err.max((a - b).abs());
                }
            }
            err
        }
    };

    let certificate = ContractionCertificate::from_steps(&steps)
        .map(|c| (c.rho_max, c.state_bound()));

    Ok(CaseResult {
        label: format!(
            "C≤{:<2} chunks={} dk={} dv={} g∈[−{:.2},0] erase={}",
            args.max_chunk,
            n_chunks,
            dk,
            dv,
            decay_scale,
            if symmetric { "sym" } else { "chan" }
        ),
        state_err,
        outs_err,
        contract_ok,
        certificate,
    })
}

/// Один случайный шаг GDN-2 с малым decay.
fn random_step(
    rng: &mut SplitMix64,
    dk: usize,
    dv: usize,
    decay_scale: f64,
    symmetric: bool,
) -> Step {
    let inv_k = 1.0 / (dk as f64).sqrt();
    let mut k = vec![0.0f64; dk];
    for x in k.iter_mut() {
        *x = rng.normal() * inv_k;
    }
    let mut u = vec![0.0f64; dk];
    if symmetric {
        // Stable GDN-2 (arXiv:2611.34051): u = βk, 0 ≤ β‖k‖² ≤ 2.
        let beta = beta_guard(&k, rng.uniform(0.0, 2.0));
        for (ui, ki) in u.iter_mut().zip(k.iter()) {
            *ui = beta * ki;
        }
    } else {
        // GDN-2 (arXiv:2605.22791): u = b ⊙ k, поканальный erase.
        for (ui, ki) in u.iter_mut().zip(k.iter()) {
            *ui = rng.uniform(0.0, 1.5) * ki;
        }
    }
    let inv_v = 1.0 / (dv as f64).sqrt();
    let mut wv = vec![0.0f64; dv];
    for x in wv.iter_mut() {
        *x = rng.normal() * inv_v;
    }
    Step {
        k,
        u,
        g: -rng.uniform(0.0, decay_scale),
        wv,
    }
}

/// Максимальное поэлементное расхождение матриц.
fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
    let mut err = 0.0f64;
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        err = err.max((x - y).abs());
    }
    err
}

/// T4.1: `dca_combine` с init-весами = последний слой стека.
fn check_dca_identity(seed: u64) -> Result<f64> {
    let mut rng = SplitMix64::new(derive_seed(seed, CHANNEL_CASE, u64::MAX));
    let n = 2 + rng.below(6) as usize;
    let dim = 4;
    let mut hs: Vec<Vec<f64>> = Vec::with_capacity(n);
    for _ in 0..n {
        let mut layer = Vec::with_capacity(dim);
        for _ in 0..dim {
            layer.push(rng.normal());
        }
        hs.push(layer);
    }
    let last = n - 1;
    let weights = dca_init_weights(n, last);
    let combined = dca_combine(&weights, &hs)?;
    let expect = hs
        .get(last)
        .ok_or_else(|| anyhow!("нет последнего слоя в стеке"))?;
    let mut err = 0.0f64;
    for (a, b) in combined.iter().zip(expect.iter()) {
        err = err.max((a - b).abs());
    }
    Ok(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_steps_respect_decay_and_erase_modes() {
        let mut rng = SplitMix64::new(5);
        for symmetric in [true, false] {
            for _ in 0..32 {
                let step = random_step(&mut rng, 4, 3, 0.05, symmetric);
                assert!(step.g <= 0.0, "decay_max ≤ 0");
                assert!(step.g >= -0.05 - 1e-12);
                assert_eq!(step.k.len(), 4);
                assert_eq!(step.wv.len(), 3);
                assert_eq!(step.u.len(), step.k.len());
                if symmetric {
                    // u = βk ⇒ все миноры 2×2 матрицы [u; k] нулевые.
                    for i in 0..step.k.len() {
                        for j in 0..step.k.len() {
                            let minor = step.u[i] * step.k[j] - step.u[j] * step.k[i];
                            assert!(minor.abs() < 1e-12, "u не коллинеарен k");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn max_abs_diff_is_symmetric() {
        let a = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]).unwrap_or_else(|e| panic!("{e}"));
        let b = Matrix::from_rows(&[[1.0, 2.0], [3.0, 5.5]]).unwrap_or_else(|e| panic!("{e}"));
        assert!((max_abs_diff(&a, &b) - 1.5).abs() < 1e-12);
        assert!((max_abs_diff(&b, &a) - 1.5).abs() < 1e-12);
    }
}
