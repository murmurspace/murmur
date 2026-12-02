//! Chunked WY-форма GDN-2 — дословный порт `Chunk.lean`.
//!
//! ## Уравнения (заморожены, сверены с `fla/ops/gdn2` и `scripts/gdn2_sanity.py`)
//!
//! Для чанка из `n` шагов с индексами `0..n-1`:
//!
//! ```text
//! σ_i   = Σ_{l ≤ i} g_l                            (включающая префиксная сумма)
//! k̃_i   = e^{−σ_i} k_i          ũ_i = e^{σ_i} u_i   (масштабирование свободно:
//!                                                  k_i u_iᵀ = k̃_i ũ_iᵀ)
//! A_ij  = ũ_i · k̃_j  при j < i, иначе 0             (KKT-матрица с decay-маской)
//! N     = tril(A, −1)                               (строго нижнетреугольная)
//! T     = (I + N)^{-1} = Σ_{l < n} (−N)^l           (нильпотентность, без inverse)
//! W     = T Ũ,   U = T V
//! S'    = e^{σ_{n−1}} • (S + K̃ᵀ (U − W S))          (inter-chunk transition)
//! o_j   = e^{σ_j} • (Sᵀ q + Σ_{i ≤ j} (k̃_i · q)(U_i − W_i S))
//! ```
//!
//! ## Численная оговорка (важно для порта в Burn/CubeCL)
//!
//! Каноническая форма выше содержит абсолютные множители `e^{±σ}`, которые в
//! f64 переполняются при сильном суммарном decay чанка (например `g ≈ −5`,
//! `C = 64`). Вектор `k̃` растёт, `ũ` падает, а их произведения вида
//! `e^{σ_j − σ_i}` (встречаются в `W`, `U` и в transition) остаются
//! ограниченными — то есть переполнение промежуточное, но реальное.
//!
//! Здесь эталон намеренно оставлен **каноническим** (один-в-один с Lean), чтобы
//! служить арбитром. Быстрый путь (`si-model`, `si-kernels`) обязан применять
//! под-чанковую нормировку (`sub_chunk = 16`, `SubChunkScale`) и проверяться
//! сверкой с этим модулем на «безопасных» decay-режимах
//! (`|Σ g| ≲ 80`, где f64 ещё жив).

use crate::error::{CoreError, Result};
use crate::math::matrix::{Matrix, dot};
use crate::math::step::Step;

/// Декларация «чанк» = список шагов (`Chunk.lean`: `abbrev Chunk := List Step`).
pub type Chunk = [Step];

/// Проверка, что все шаги чанка имеют одну размерность, и возврат `(dK, dV)`.
fn chunk_dims(chunk: &Chunk) -> Result<(usize, usize)> {
    let first = chunk
        .first()
        .ok_or(CoreError::Config("empty chunk has no dims".into()))?;
    let (dk, dv) = (first.dk(), first.dv());
    for s in chunk {
        if s.dk() != dk || s.dv() != dv {
            return Err(CoreError::Config(
                "chunk contains steps of different dimensions".into(),
            ));
        }
    }
    Ok((dk, dv))
}

/// `σ_i = Σ_{l ≤ i} g_l` — **включающая** префиксная сумма decay-ов.
pub fn cum_decay(chunk: &Chunk) -> Vec<f64> {
    let mut out = Vec::with_capacity(chunk.len());
    let mut acc = 0.0;
    for s in chunk {
        acc += s.g;
        out.push(acc);
    }
    out
}

/// `σ_{n−1} = Σ_l g_l` — суммарный decay чанка (для пустого — `0`).
pub fn total_decay(chunk: &Chunk) -> f64 {
    chunk.iter().map(|s| s.g).sum()
}

/// `K̃` (`n × dK`): строки `k̃_i = e^{−σ_i} k_i`.
pub fn chunk_k_t(chunk: &Chunk) -> Result<Matrix> {
    let (dk, _) = chunk_dims(chunk)?;
    let sigma = cum_decay(chunk);
    let mut m = Matrix::zeros(chunk.len(), dk);
    for (i, s) in chunk.iter().enumerate() {
        let inv = (-sigma[i]).exp();
        // `s.k.len() == dk` гарантирован `chunk_dims`; обход по возрастанию `a`,
        // как и в индексации, поэтому порядок записи элементов не меняется.
        for (a, &ka) in s.k.iter().enumerate() {
            m.set(i, a, inv * ka);
        }
    }
    Ok(m)
}

/// `Ũ` (`n × dK`): строки `ũ_i = e^{σ_i} u_i`.
pub fn chunk_u_t(chunk: &Chunk) -> Result<Matrix> {
    let (dk, _) = chunk_dims(chunk)?;
    let sigma = cum_decay(chunk);
    let mut m = Matrix::zeros(chunk.len(), dk);
    for (i, s) in chunk.iter().enumerate() {
        let f = sigma[i].exp();
        // `s.u.len() == dk` гарантирован `chunk_dims`; порядок `a` возрастающий.
        for (a, &ua) in s.u.iter().enumerate() {
            m.set(i, a, f * ua);
        }
    }
    Ok(m)
}

/// `V` (`n × dV`): строки `v_i = wv_i`.
pub fn chunk_val(chunk: &Chunk) -> Result<Matrix> {
    let (_, dv) = chunk_dims(chunk)?;
    let mut m = Matrix::zeros(chunk.len(), dv);
    for (i, s) in chunk.iter().enumerate() {
        // `s.wv.len() == dv` гарантирован `chunk_dims`; порядок `b` возрастающий.
        for (b, &wv) in s.wv.iter().enumerate() {
            m.set(i, b, wv);
        }
    }
    Ok(m)
}

/// `A_ij = ũ_i · k̃_j` при `j < i`, иначе `0`.
pub fn chunk_a(chunk: &Chunk) -> Result<Matrix> {
    let n = chunk.len();
    let kt = chunk_k_t(chunk)?;
    let ut = chunk_u_t(chunk)?;
    let mut a = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..i {
            a.set(i, j, dot(ut.row(i), kt.row(j)));
        }
    }
    Ok(a)
}

/// `N = tril(A, −1)` — строго нижнетреугольная часть.
pub fn strict_lower(a: &Matrix) -> Result<Matrix> {
    a.tril(-1)
}

/// `T = (I + N)^{-1} = Σ_{l < C} (−N)^l` через нильпотентность
/// (`Warmup.nil_geom_inv`).
pub fn nilpotent_inverse(n: &Matrix) -> Result<Matrix> {
    let c = n.rows();
    if n.cols() != c {
        return Err(CoreError::NotSquare {
            context: "nilpotent_inverse",
            rows: n.rows(),
            cols: n.cols(),
        });
    }
    // term_0 = I, term_{l+1} = term_l · (−N); T = Σ_{l < C} term_l.
    let neg = n.scale(-1.0);
    let mut term = Matrix::identity(c);
    let mut acc = Matrix::identity(c);
    for _ in 1..c {
        term = term.mul(&neg)?;
        acc = acc.add(&term)?;
    }
    Ok(acc)
}

/// `T = chunkTM` для чанка.
pub fn chunk_t_m(chunk: &Chunk) -> Result<Matrix> {
    let a = chunk_a(chunk)?;
    let n = strict_lower(&a)?;
    nilpotent_inverse(&n)
}

/// `(W, U) = (T Ũ, T V)`.
pub fn chunk_wu(chunk: &Chunk) -> Result<(Matrix, Matrix)> {
    let t = chunk_t_m(chunk)?;
    let w = t.mul(&chunk_u_t(chunk)?)?;
    let u = t.mul(&chunk_val(chunk)?)?;
    Ok((w, u))
}

/// `stateAct (w, S)`: `(w ᵥ* S)_b = Σ_a w_a S_ab`.
pub fn state_act(w: &[f64], state: &Matrix) -> Result<Vec<f64>> {
    let (dk, dv) = (state.rows(), state.cols());
    if w.len() != dk {
        return Err(CoreError::Dim {
            context: "state_act: len(w) vs dK",
            expected: dk,
            got: w.len(),
        });
    }
    let mut out = vec![0.0f64; dv];
    for (a, &wa) in w.iter().enumerate() {
        if wa == 0.0 {
            continue;
        }
        for (b, ob) in out.iter_mut().enumerate() {
            *ob += wa * state.get(a, b);
        }
    }
    Ok(out)
}

/// `E = U − W S` (`n × dV`) — то, что записывается в state на позиции чанка.
fn correction(chunk: &Chunk, state: &Matrix) -> Result<Matrix> {
    let (dk, dv) = chunk_dims(chunk)?;
    state.expect(dk, dv, "chunk correction: state dims")?;
    let (w, u) = chunk_wu(chunk)?;
    let ws = w.mul(state)?;
    u.sub(&ws)
}

/// `S' = e^{σ_{n−1}} • (S + K̃ᵀ (U − W S))` — inter-chunk переход.
pub fn chunk_transition(chunk: &Chunk, state: &Matrix) -> Result<Matrix> {
    if chunk.is_empty() {
        return Ok(state.clone());
    }
    let (dk, dv) = chunk_dims(chunk)?;
    state.expect(dk, dv, "chunk_transition: state dims")?;

    let e = correction(chunk, state)?;
    let kt = chunk_k_t(chunk)?;
    let update = kt.transpose().mul(&e)?;
    let inside = state.add(&update)?;
    let decay = total_decay(chunk).exp();
    let out = inside.scale(decay);
    out.ensure_finite("chunk_transition")?;
    Ok(out)
}

/// Выходы чанка (`n × dV`): строка `j` — `o_j`.
///
/// `o_j = e^{σ_j} • (Sᵀ q + Σ_{i ≤ j} (k̃_i · q)(U_i − W_i S))`.
pub fn chunk_outs(chunk: &Chunk, q: &[f64], state: &Matrix) -> Result<Matrix> {
    let (dk, dv) = chunk_dims(chunk)?;
    state.expect(dk, dv, "chunk_outs: state dims")?;
    if q.len() != dk {
        return Err(CoreError::Dim {
            context: "chunk_outs: len(q) vs dK",
            expected: dk,
            got: q.len(),
        });
    }

    let sigma = cum_decay(chunk);
    let kt = chunk_k_t(chunk)?;
    let e = correction(chunk, state)?;
    let base = crate::math::step::read_out(state, q)?;

    let mut out = Matrix::zeros(chunk.len(), dv);
    let mut acc = vec![0.0f64; dv];
    // `sigma.len() == chunk.len()`; `j` идёт по возрастанию, поэтому накопление
    // `acc` (префикс по `i ≤ j`) идёт в том же порядке, что и раньше.
    for (j, &sg) in sigma.iter().enumerate() {
        // добавляем вклад i = j, затем фиксируем o_j (маска i ≤ j)
        let kq = dot(kt.row(j), q);
        for (b, ab) in acc.iter_mut().enumerate() {
            *ab += kq * e.get(j, b);
        }
        let f = sg.exp();
        for (b, &bb) in base.iter().enumerate() {
            out.set(j, b, f * (bb + acc[b]));
        }
    }
    Ok(out)
}

/// Выход на одной позиции `j` (`Chunk.chunkOut`).
pub fn chunk_out_at(chunk: &Chunk, q: &[f64], state: &Matrix, j: usize) -> Result<Vec<f64>> {
    let outs = chunk_outs(chunk, q, state)?;
    if j >= outs.rows() {
        return Err(CoreError::Dim {
            context: "chunk_out_at: j vs chunk length",
            expected: outs.rows(),
            got: j,
        });
    }
    Ok(outs.row(j).to_vec())
}

/// Проход по всем чанкам: `chunkedRun cs S₀ = cs.foldl chunkTransition S₀`.
pub fn chunked_run(chunks: &[Vec<Step>], s0: &Matrix) -> Result<Matrix> {
    let mut state = s0.clone();
    for c in chunks {
        state = chunk_transition(c, &state)?;
    }
    Ok(state)
}

/// «Сплющенный» список шагов (`MainTheorem.chunkSteps`) — вход рекуррентной спецификации.
pub fn chunk_steps(chunks: &[Vec<Step>]) -> Vec<Step> {
    let mut out = Vec::new();
    for c in chunks {
        out.extend_from_slice(c);
    }
    out
}

/// Исполняемая спецификация T2.MAIN (`chunked_eq_recurrent`).
///
/// Возвращает `Ok(())`, если chunked-прогон совпал с последним состоянием
/// рекуррентного scan-а в пределах допуска, иначе — `Err` с максимумом
/// отклонения. Это не «проверка качества», а контракт: реализация обязана
/// удовлетворять ему точно (с точностью до плавающей арифметики).
pub fn chunk_equiv(chunks: &[Vec<Step>], s0: &Matrix, tol: f64) -> Result<()> {
    let chunked = chunked_run(chunks, s0)?;
    let steps = chunk_steps(chunks);
    let rec = crate::math::step::recurrent(&steps, s0)?;
    let last = rec
        .last()
        .ok_or(CoreError::Config("recurrent scan returned no states".into()))?;

    let mut max_err = 0.0f64;
    for (a, b) in chunked.as_slice().iter().zip(last.as_slice()) {
        max_err = max_err.max((a - b).abs());
    }
    if max_err <= tol {
        Ok(())
    } else {
        Err(CoreError::NonFinite {
            context: "chunk_equiv (T2.MAIN)",
            detail: format!("max |chunked − recurrent| = {max_err:e} > tol = {tol:e}"),
        })
    }
}

/// Выходы чанка против рекуррентной спецификации (для C = 1 и C = 2 доказано
/// формально; общий случай — численная проверка, см. `STATUS.md`).
///
/// Важно про индексацию: выход шага `j` читается из состояния **после** записи
/// шага `j` — ровно как в decode-ядре (`h += k v'ᵀ; o = hᵀq`) и как в
/// `Chunk.chunkOut` (`e^{σ_j}(Sᵀq + Σ_{i≤j}(k̃_i·q)E_i)`, где вклад `i = j`
/// уже включён). `recurrent` возвращает `scanl`-состояния с `S₀` в нулевой
/// позиции, поэтому шагу `j` соответствует `states[j + 1]`.
pub fn chunk_outs_equiv(chunk: &Chunk, q: &[f64], state: &Matrix, tol: f64) -> Result<()> {
    let chunked = chunk_outs(chunk, q, state)?;
    let states = crate::math::step::recurrent(chunk, state)?;
    let mut max_err = 0.0f64;
    for j in 0..chunk.len() {
        let expect = crate::math::step::read_out(&states[j + 1], q)?;
        for (a, b) in chunked.row(j).iter().zip(expect.iter()) {
            max_err = max_err.max((a - b).abs());
        }
    }
    if max_err <= tol {
        Ok(())
    } else {
        Err(CoreError::NonFinite {
            context: "chunk_outs_equiv",
            detail: format!("max |chunkOuts − readOut(states)| = {max_err:e} > tol = {tol:e}"),
        })
    }
}

/// Один шаг «сборки» state без промежуточных матриц: `Sᵀ q` для пустого state.
pub fn empty_state(dk: usize, dv: usize) -> Matrix {
    Matrix::zeros(dk, dv)
}

/// Масштаб чанка для перехода к относительной форме (см. оговорку в шапке).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubChunkScale {
    /// Сдвиг `σ_ref`, вычтенный из всех `σ_i` под-чанка.
    pub sigma_ref: f64,
    /// Восстановленный множитель `e^{σ_ref}` (для внешнего переноса decay).
    pub restore: f64,
}

impl SubChunkScale {
    /// Сдвиг относительно **последнего** элемента под-чанка: `σ_ref = σ_max`.
    ///
    /// В этой нормировке `k̃` не растёт (`e^{−σ̂_i} ≤ 1` при `g ≤ 0`), а
    /// `ũ` может расти — на под-чанке из 16 шагов это ограничено
    /// `exp(|Σ g|)`, что при `g` из `decay_min..=decay_max` и `Σ g ≈ −80`
    /// остаётся в f64. Именно так устроены `fla`-ядра.
    pub fn over_tail(chunk: &Chunk, start: usize, end: usize) -> Result<Self> {
        if start >= end || end > chunk.len() {
            return Err(CoreError::Config(format!(
                "invalid sub-chunk range [{start}, {end}) for chunk of {} steps",
                chunk.len()
            )));
        }
        let sigma = cum_decay(chunk);
        let sigma_ref = sigma[end - 1];
        Ok(Self {
            sigma_ref,
            restore: sigma_ref.exp(),
        })
    }

    /// `σ̂_i = σ_i − σ_ref`.
    pub fn shift(&self, sigma_i: f64) -> f64 {
        sigma_i - self.sigma_ref
    }
}

/// Вспомогательное: `Σ_i (k̃_i · q) · E_i` для тестов/отладки.
pub fn intra_sum(kt: &Matrix, q: &[f64], e: &Matrix) -> Result<Vec<f64>> {
    if kt.rows() != e.rows() {
        return Err(CoreError::Dim {
            context: "intra_sum: rows of K̃ vs E",
            expected: kt.rows(),
            got: e.rows(),
        });
    }
    let mut out = vec![0.0f64; e.cols()];
    for i in 0..kt.rows() {
        let kq = dot(kt.row(i), q);
        for (o, x) in out.iter_mut().zip(e.row(i).iter()) {
            *o += kq * x;
        }
    }
    Ok(out)
}
