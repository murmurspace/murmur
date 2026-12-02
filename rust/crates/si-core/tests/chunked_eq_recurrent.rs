//! T2.MAIN как интеграционный тест: `chunked ≡ recurrent`.
//!
//! Формально это доказано в Lean (`ChunkEquiv.chunked_eq_recurrent`) для
//! произвольного размера чанка. Здесь проверяется **реализация**: если
//! `si_core::math::chunk_transition` и `si_core::math::chunk_outs` не совпадают
//! с пошаговым `recurrent`, то Rust-код разошёлся с доказательством, и это баг
//! (а не «численный шум»), потому что обе стороны считаются в f64 по одним и
//! тем же формулам.

use si_core::math::{
    Matrix, Step, chunk_equiv, chunk_outs_equiv, chunk_steps, chunk_transition, chunked_run,
    cum_decay, recurrent, total_decay,
};
use si_core::rng::SplitMix64;

/// Детерминированный набор шагов с умеренным decay (чтобы `e^{±σ}` не
/// переполнялось: каноническая форма использует абсолютные множители).
fn steps(n: usize, dk: usize, dv: usize, seed: u64, g_max: f64) -> Vec<Step> {
    let mut r = SplitMix64::new(seed);
    (0..n)
        .map(|_| Step {
            k: (0..dk).map(|_| r.uniform(-1.0, 1.0)).collect(),
            // u = b ⊙ k при b ∈ (0,1): держим erase «мягким», как в слое
            u: (0..dk).map(|_| r.uniform(-0.5, 0.5)).collect(),
            g: -r.uniform(0.0, g_max),
            wv: (0..dv).map(|_| r.uniform(-1.0, 1.0)).collect(),
        })
        .collect()
}

fn state(dk: usize, dv: usize, seed: u64) -> Matrix {
    let mut r = SplitMix64::new(seed);
    Matrix::from_vec(dk, dv, (0..dk * dv).map(|_| r.uniform(-1.0, 1.0)).collect()).unwrap()
}

fn chunks_of(steps: &[Step], c: usize) -> Vec<Vec<Step>> {
    steps.chunks(c).map(|s| s.to_vec()).collect()
}

/// Состояние после chunked-прогона совпадает с последним состоянием scan-а
/// для всех размеров чанка `C = 1..=8` и неполного последнего чанка.
#[test]
fn chunked_state_equals_recurrent_for_all_chunk_sizes() {
    let (dk, dv, n) = (4, 3, 19);
    for c in 1..=8usize {
        let st = steps(n, dk, dv, 1000 + c as u64, 0.3);
        let s0 = state(dk, dv, 7);
        let cs = chunks_of(&st, c);

        // контракт из si_core (возвращает Err при расхождении > tol)
        chunk_equiv(&cs, &s0, 1e-9)
            .unwrap_or_else(|e| panic!("C = {c}: {e}"));

        // и явно: последнее состояние scan-а по «сплющенному» списку
        let flat = chunk_steps(&cs);
        let rec = recurrent(&flat, &s0).unwrap();
        let chunked = chunked_run(&cs, &s0).unwrap();
        let last = rec.last().unwrap();
        for (a, b) in chunked.as_slice().iter().zip(last.as_slice()) {
            assert!((a - b).abs() < 1e-9, "C = {c}: {a} vs {b}");
        }
    }
}

/// Выходы чанка совпадают с `readOut` по состояниям **до** шага.
///
/// Для `C = 1` и `C = 2` это доказано формально (`ChunkOuts`), общий случай —
/// численно; здесь проверяется оба режима.
#[test]
fn chunk_outs_equal_per_step_readouts() {
    let (dk, dv) = (5, 4);
    let mut r = SplitMix64::new(31);
    let q: Vec<f64> = (0..dk).map(|_| r.uniform(-1.0, 1.0)).collect();

    for c in 1..=6usize {
        let st = steps(12, dk, dv, 2000 + c as u64, 0.25);
        let s0 = state(dk, dv, 11);
        let cs = chunks_of(&st, c);
        let mut carry = s0.clone();

        for (idx, chunk) in cs.iter().enumerate() {
            chunk_outs_equiv(chunk, &q, &carry, 1e-9)
                .unwrap_or_else(|e| panic!("C = {c}, чанк {idx}: {e}"));
            carry = chunk_transition(chunk, &carry).unwrap();
        }
    }
}

/// `cumDecay` и `totalDecay` согласованы: последний префикс равен сумме,
/// и добавление шага не меняет уже посчитанные префиксы.
#[test]
fn decay_prefix_sums_are_consistent() {
    let st = steps(9, 3, 3, 5, 0.4);
    let sigma = cum_decay(&st);
    assert_eq!(sigma.len(), st.len());
    let total = total_decay(&st);
    assert!((sigma[st.len() - 1] - total).abs() < 1e-12);

    // добавление шага в конец не меняет префиксы
    let mut ext = st.clone();
    ext.push(Step {
        k: vec![0.1, 0.2, 0.3],
        u: vec![0.1, 0.0, -0.1],
        g: -0.05,
        wv: vec![0.5, -0.5, 0.0],
    });
    let sigma_ext = cum_decay(&ext);
    for i in 0..st.len() {
        assert_eq!(sigma[i], sigma_ext[i], "префикс {i} изменился");
    }
    assert!((total_decay(&ext) - (total - 0.05)).abs() < 1e-12);
}

/// Пустой чанк — тождественный переход (крайний случай, который легко сломать).
#[test]
fn empty_chunk_is_identity() {
    let s0 = state(3, 2, 3);
    let empty: Vec<Step> = Vec::new();
    let out = chunk_transition(&empty, &s0).unwrap();
    assert_eq!(out, s0);
    assert_eq!(total_decay(&empty), 0.0);
}

/// Одиночный шаг чанка равен `gdn2_step` — мост между двумя модулями.
#[test]
fn single_step_chunk_equals_gdn2_step() {
    let (dk, dv) = (4, 4);
    let st = steps(1, dk, dv, 77, 0.3);
    let s0 = state(dk, dv, 9);
    let via_chunk = chunk_transition(&st, &s0).unwrap();
    let via_step = si_core::math::gdn2_step(&st[0], &s0).unwrap();
    for (a, b) in via_chunk.as_slice().iter().zip(via_step.as_slice()) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
}

/// Чанк из двух шагов: проверка блочной формы `T' = [[T,0],[−aT,1]]`
/// на уровне чисел (в Lean — `chunkTM_append_singleton`).
#[test]
fn two_step_chunk_matches_two_recurrent_steps() {
    let (dk, dv) = (3, 3);
    let st = steps(2, dk, dv, 13, 0.35);
    let s0 = state(dk, dv, 17);
    let rec = recurrent(&st, &s0).unwrap();
    let chunk = chunk_transition(&st, &s0).unwrap();
    for (a, b) in chunk.as_slice().iter().zip(rec[2].as_slice()) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
}
