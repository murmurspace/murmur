//! Один шаг GDN-2 и рекуррентный scan — дословный порт `DeltaRule.lean`.
//!
//! Замороженная ориентация (см. `DeltaRule.lean`, шапка файла и `LEAN_PLAN.md` §0):
//!
//! * `state : Matrix dK dV`, индексы `(i : ключ, j : значение)`;
//! * `step : S ↦ (I − k uᵀ)(e^g • S) + k wvᵀ`
//!   (`u = b ⊙ k` — erase-направление, `wv = w ⊙ v` — write-направление);
//! * `readOut(S, q) = Sᵀ q` — вектор в пространстве значений.
//!
//! Это ровно decode-уравнение FLA/GDN-2:
//! `h *= exp(g); v' = w⊙v − (b⊙k)ᵀh; h += k v'ᵀ; o = hᵀq`.

use crate::error::{CoreError, Result};
use crate::math::matrix::{self, Matrix, dot};

/// Один шаг (`DeltaRule.Step`).
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// Ключ `k` (длина `dK`).
    pub k: Vec<f64>,
    /// Erase-направление `u = b ⊙ k` (длина `dK`).
    pub u: Vec<f64>,
    /// Скалярный decay в лог-пространстве (`exp(g)` — множитель state).
    pub g: f64,
    /// Запись `wv = w ⊙ v` (длина `dV`).
    pub wv: Vec<f64>,
}

impl Step {
    /// Размерность ключа.
    pub fn dk(&self) -> usize {
        self.k.len()
    }

    /// Размерность значения.
    pub fn dv(&self) -> usize {
        self.wv.len()
    }

    fn check(&self) -> Result<()> {
        if self.u.len() != self.k.len() {
            return Err(CoreError::Dim {
                context: "Step: len(u) vs len(k)",
                expected: self.k.len(),
                got: self.u.len(),
            });
        }
        Ok(())
    }
}

/// `erase s = I − k uᵀ` (матрица `dK × dK`).
pub fn erase(s: &Step) -> Result<Matrix> {
    s.check()?;
    let d = s.dk();
    let mut m = Matrix::identity(d);
    for i in 0..d {
        let ki = s.k[i];
        if ki == 0.0 {
            continue;
        }
        // `u.len() == k.len() == d` проверено в `check()`; порядок `j` возрастающий.
        // Пропуск строки при `ki == 0` сохранён: `0.0 * u[j]` дало бы NaN на
        // нефинитном `u`, а так строка остаётся ровно `I`.
        for (j, &uj) in s.u.iter().enumerate() {
            let v = m.get(i, j) - ki * uj;
            m.set(i, j, v);
        }
    }
    Ok(m)
}

/// `gdn2_step s S = (I − k uᵀ)(e^g • S) + k wvᵀ`.
///
/// Реализуется без явной сборки `dK × dK`-матрицы: раскрывая произведение,
/// `S' = e^g S − k ⊗ (e^g uᵀ S) + k ⊗ wv`, что и есть форма decode-ядра.
pub fn gdn2_step(s: &Step, state: &Matrix) -> Result<Matrix> {
    s.check()?;
    let (dk, dv) = (s.dk(), s.dv());
    state.expect(dk, dv, "gdn2_step: state dims (dK, dV)")?;
    state.ensure_finite("gdn2_step: input state")?;

    let decay = s.g.exp();

    // r[j] = e^g · Σ_a u[a] S[a][j]   (эрозия, спроецированная на ось значений)
    let mut r = vec![0.0f64; dv];
    for (a, &ua) in s.u.iter().enumerate() {
        if ua == 0.0 {
            continue;
        }
        for (j, rj) in r.iter_mut().enumerate() {
            *rj += ua * state.get(a, j);
        }
    }
    for rj in r.iter_mut() {
        *rj *= decay;
    }

    let mut out = Matrix::zeros(dk, dv);
    for i in 0..dk {
        let ki = s.k[i];
        for j in 0..dv {
            // e^g S − k⊗r + k⊗wv
            out.set(i, j, decay * state.get(i, j) - ki * r[j] + ki * s.wv[j]);
        }
    }
    out.ensure_finite("gdn2_step: output state")?;
    Ok(out)
}

/// Рекуррентная семантика: `List.scanl gdn2Step S₀ steps`.
///
/// Возвращает `steps.len() + 1` состояний: индекс `0` — `S₀`, индекс `t + 1` —
/// состояние после шага `t`. Это **спецификация** (ground truth) для chunked-пути.
pub fn recurrent(steps: &[Step], s0: &Matrix) -> Result<Vec<Matrix>> {
    let mut out = Vec::with_capacity(steps.len() + 1);
    out.push(s0.clone());
    let mut cur = s0.clone();
    for s in steps {
        // Ошибка шага уже содержит контекст `gdn2_step`; на первом шаге она
        // означает рассогласование `S₀` и `Step`, дальше — рассогласование
        // между самими шагами внутри списка.
        cur = gdn2_step(s, &cur)?;
        out.push(cur.clone());
    }
    Ok(out)
}

/// `readOut S q = Sᵀ q` — выход на запрос `q`.
pub fn read_out(state: &Matrix, q: &[f64]) -> Result<Vec<f64>> {
    let (dk, dv) = (state.rows(), state.cols());
    if q.len() != dk {
        return Err(CoreError::Dim {
            context: "read_out: len(q) vs dK",
            expected: dk,
            got: q.len(),
        });
    }
    let mut out = vec![0.0f64; dv];
    for (i, &qi) in q.iter().enumerate() {
        if qi == 0.0 {
            continue;
        }
        for (j, oj) in out.iter_mut().enumerate() {
            *oj += state.get(i, j) * qi;
        }
    }
    Ok(out)
}

/// Адъюнктное действие erase на запрос: `(I − k uᵀ)ᵀ z = z − (k·z) u`.
///
/// Используется в `StateBounds.readOut_erase` и в заявлении о `rho`.
pub fn erase_query(s: &Step, z: &[f64]) -> Vec<f64> {
    let kz = dot(&s.k, z);
    matrix::sub(z, &matrix::scale(kz, &s.u))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(dk: usize, dv: usize, seed: u64) -> Step {
        let mut r = crate::rng::SplitMix64::new(seed);
        Step {
            k: (0..dk).map(|_| r.uniform(-1.0, 1.0)).collect(),
            u: (0..dk).map(|_| r.uniform(-1.0, 1.0)).collect(),
            g: -r.uniform(0.0, 0.5),
            wv: (0..dv).map(|_| r.uniform(-1.0, 1.0)).collect(),
        }
    }

    /// `gdn2_step` в «матричной» записи совпадает с явной сборкой erase.
    #[test]
    fn step_matches_explicit_erase_matrix() {
        let s = step(8, 5, 42);
        let mut r = crate::rng::SplitMix64::new(7);
        let state = Matrix::from_vec(
            8,
            5,
            (0..40).map(|_| r.uniform(-1.0, 1.0)).collect(),
        )
        .unwrap();

        let fast = gdn2_step(&s, &state).unwrap();
        let slow = erase(&s)
            .unwrap()
            .mul(&state.scale(s.g.exp()))
            .unwrap()
            .add(&outer(&s.k, &s.wv))
            .unwrap();
        for (a, b) in fast.as_slice().iter().zip(slow.as_slice()) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// Zero state + zero erase: шаг — просто запись `k ⊗ wv`.
    #[test]
    fn first_step_writes_rank_one() {
        let s = step(4, 3, 1);
        let st = gdn2_step(&s, &Matrix::zeros(4, 3)).unwrap();
        for i in 0..4 {
            for j in 0..3 {
                assert_eq!(st.get(i, j), s.k[i] * s.wv[j]);
            }
        }
    }

    fn outer(a: &[f64], b: &[f64]) -> Matrix {
        let mut m = Matrix::zeros(a.len(), b.len());
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                m.set(i, j, ai * bj);
            }
        }
        m
    }
}
