//! Обвязка: recurrent loop, history state, DCA-смешивание.
//!
//! Порт `Loop.lean` и `DCA.lean`:
//!
//! * [`loop_apply`] — `Loop.loop Block R h₀` (`R` композиций одного блока);
//! * [`loop_iter`] — `Loop.loopIter` (шаг-зависимые блоки; нужен для conditioning);
//! * [`loop_bound`] — правая часть T3.1 `κ^R‖h₀‖ + C(1−κ^R)/(1−κ)`;
//! * [`dca_combine`] / [`dca_init_weights`] — `DCA.dcaCombine` / `DCA.dcaInit`,
//!   с гарантией `dca_combine(dca_init_weights(n, last), hs) == hs[last]` (T4.1).

use crate::config::HistoryStateMode;
use crate::error::{CoreError, Result};

/// `R` итераций одного блока (`Loop.loop`).
///
/// Важно: это **не** поиск нескольких альтернатив (SPEC §3.3) — повторные
/// проходы преобразуют состояние, а не исследуют разные траектории.
pub fn loop_apply<H, F>(block: &F, r: usize, h0: &H) -> H
where
    H: Clone,
    F: Fn(&H) -> H,
{
    let mut h = h0.clone();
    for _ in 0..r {
        h = block(&h);
    }
    h
}

/// Итерации с шаг-зависимыми блоками: `Block(r, ·)` на итерации `r`
/// (`Loop.loopIter`; именно сюда приходит Loop Conditioning).
pub fn loop_iter<H, F>(block: &F, h0: &H, r: usize) -> H
where
    H: Clone,
    F: Fn(usize, &H) -> H,
{
    let mut h = h0.clone();
    for step in 0..r {
        h = block(step, &h);
    }
    h
}

/// Правая часть T3.1: `κ^R‖h₀‖ + C(1−κ^R)/(1−κ)` при `κ < 1`.
///
/// Гипотеза `κ < 1` обязательна: при `κ = 1` выражение вырождается
/// (`Loop.loop_bound_kappa_one_fails`), корректная граница —
/// `‖h₀‖ + R·C` (см. [`loop_bound_one`]).
pub fn loop_bound(kappa: f64, c: f64, r: usize, h0_norm: f64) -> f64 {
    let kr = kappa.powi(r as i32);
    kr * h0_norm + c * (1.0 - kr) / (1.0 - kappa)
}

/// Граничный случай `κ = 1`: `‖h₀‖ + R·C`.
pub fn loop_bound_one(c: f64, r: usize, h0_norm: f64) -> f64 {
    h0_norm + r as f64 * c
}

/// History state: как передавать информацию между итерациями.
///
/// * `None` — только скрытое состояние;
/// * `Hidden` — `h_r + λ·h_{r−1}` (структурированная передача);
/// * `LagOneDifference` — `h_r + λ·(h_{r−1} − h_{r−2})` (lag-1 разность, THEORY §2).
///
/// `prev2 = None` на первой итерации: разность недоступна, вклад равен нулю.
pub fn history_mix(
    mode: HistoryStateMode,
    h_cur: &[f64],
    prev: Option<&[f64]>,
    prev2: Option<&[f64]>,
    lambda: f64,
) -> Result<Vec<f64>> {
    let n = h_cur.len();
    match mode {
        HistoryStateMode::None => Ok(h_cur.to_vec()),
        HistoryStateMode::Hidden => {
            let Some(p) = prev else {
                return Ok(h_cur.to_vec());
            };
            check_len(p, n, "history_mix::Hidden prev")?;
            Ok(h_cur
                .iter()
                .zip(p.iter())
                .map(|(h, p)| h + lambda * p)
                .collect())
        }
        HistoryStateMode::LagOneDifference => {
            let (Some(p), Some(p2)) = (prev, prev2) else {
                return Ok(h_cur.to_vec());
            };
            check_len(p, n, "history_mix::LagOneDifference prev")?;
            check_len(p2, n, "history_mix::LagOneDifference prev2")?;
            Ok(h_cur
                .iter()
                .zip(p.iter().zip(p2.iter()))
                .map(|(h, (p, p2))| h + lambda * (p - p2))
                .collect())
        }
    }
}

fn check_len(v: &[f64], n: usize, context: &'static str) -> Result<()> {
    if v.len() != n {
        return Err(CoreError::Dim {
            context,
            expected: n,
            got: v.len(),
        });
    }
    Ok(())
}

/// `DCA.dcaCombine w hs = Σ_l w_l • hs_l`.
pub fn dca_combine(weights: &[f64], hs: &[Vec<f64>]) -> Result<Vec<f64>> {
    if weights.len() != hs.len() {
        return Err(CoreError::Dim {
            context: "dca_combine: len(weights) vs len(hs)",
            expected: hs.len(),
            got: weights.len(),
        });
    }
    let dim = hs.first().map_or(0, Vec::len);
    let mut out = vec![0.0f64; dim];
    for (w, h) in weights.iter().zip(hs.iter()) {
        check_len(h, dim, "dca_combine: layer output length")?;
        for (o, x) in out.iter_mut().zip(h.iter()) {
            *o += w * x;
        }
    }
    Ok(out)
}

/// `DCA.dcaInit hlast` — веса «вся масса на последнем слое».
pub fn dca_init_weights(n: usize, last: usize) -> Vec<f64> {
    let mut w = vec![0.0f64; n];
    if last < n {
        w[last] = 1.0;
    }
    w
}

/// GRN-v3 (arXiv:2502.06785): `w̄_t = ReLU(W x_t)`, `g_t = (G_t ⊙ (b + w̄_t))·1`,
/// где `G_t` — `LayerNorm` выхода слоя. Возвращает веса смешивания.
///
/// `x` — пулинг выхода текущего слоя (вектор длины `d`), `grn_w` — матрица
/// `d × d` (row-major), `b` — bias длины `d`, `grn_g` — вектор нормализации
/// длины `d`. При `b = 1`, `grn_w = 0`: `g_t = 1`, то есть `dca_combine` с
/// init-весами даёт identity (T4.1).
pub fn grn_v3_weights(
    x: &[f64],
    grn_w: &[f64],
    b: &[f64],
    g: &[f64],
    eps: f64,
) -> Result<Vec<f64>> {
    let d = x.len();
    if grn_w.len() != d * d || b.len() != d || g.len() != d {
        return Err(CoreError::Config(format!(
            "grn_v3_weights: expected W {d}x{d}, b {d}, g {d}; got W {}, b {}, g {}",
            grn_w.len(),
            b.len(),
            g.len()
        )));
    }
    // W x
    let mut wx = vec![0.0f64; d];
    for i in 0..d {
        let mut acc = 0.0;
        for j in 0..d {
            acc += grn_w[i * d + j] * x[j];
        }
        wx[i] = acc;
    }
    // LayerNorm(x) по `x`
    let mean = x.iter().sum::<f64>() / d as f64;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
    let inv_std = 1.0 / (var + eps).sqrt();
    // g_t = Σ_i G_i (b_i + relu(W x)_i)
    let mut acc = 0.0;
    for i in 0..d {
        let gn = (x[i] - mean) * inv_std;
        acc += gn * g[i] * (b[i] + wx[i].max(0.0));
    }
    Ok(vec![acc; d])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// T4.1: init-веса дают identity.
    #[test]
    fn dca_init_is_identity() {
        let hs = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let w = dca_init_weights(3, 2);
        let mixed = dca_combine(&w, &hs).unwrap();
        assert_eq!(mixed, hs[2]);
    }

    /// T3.1 на геометрическом примере: блок `x ↦ κx + C`.
    #[test]
    fn loop_bound_matches_geometric_series() {
        let (kappa, c) = (0.5, 1.0);
        let block = |x: &f64| kappa * x + c;
        for r in 0..8 {
            let actual = loop_apply(&block, r, &0.0);
            let bound = loop_bound(kappa, c, r, 0.0);
            assert!(actual <= bound + 1e-12, "R={r}: {actual} > {bound}");
        }
    }
}
