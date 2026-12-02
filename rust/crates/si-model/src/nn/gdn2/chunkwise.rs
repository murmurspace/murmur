//! Chunked WY-путь GDN-2 (тренировка) — тензорная реализация уравнений,
//! проверенных в Lean (`Chunk.lean`, `ChunkEquiv.chunked_eq_recurrent`).
//!
//! ```text
//! σ  = cumsum(g)                                    (включающая)
//! k̃  = k ⊙ e^{−σ},   ũ = u ⊙ e^{σ}
//! A  = ũ · k̃ᵀ, маска j < i                          (строго нижняя)
//! T  = (I + A)^{-1} = Σ_{l<C} (−A)^l                 (нильпотентная сумма)
//! W  = T ũ,  U = T wv
//! S' = e^{σ_C} · (S + k̃ᵀ (U − W S))
//! o  = e^{σ} ⊙ (q S + mask_{i≤j}(q k̃ᵀ)(U − W S))
//! ```
//!
//! ## Производительность
//!
//! Здесь T считается **прямой нильпотентной суммой** — это буквальный перенос
//! доказанного тождества, удобный как эталон и как «медленный, но точный путь».
//! Production-ядро (`si-kernels`) заменяет сумму на блочный обратный ход
//! (recursive doubling по под-чанкам 16×16, как в `fla/ops/common/solve_tril`),
//! сохраняя ту же математику; сверка — через `debug-reference`.
//!
//! ## Численная оговорка
//!
//! Абсолютные множители `e^{±σ}` переполняются при сильном суммарном decay.
//! Поэтому: (а) `g` клипается в `[decay_min, decay_max]` в слое,
//! (б) на длинных последовательностях используется под-чанковая нормировка
//! (`sin_core::math::chunk::SubChunkScale`), (в) state всегда f32.

use burn::prelude::*;
use burn::tensor::DType;

/// Маски для чанка `[1,1,C,C]` (bool, `true` = позиция маскируется).
mod masks {
    use burn::prelude::*;

    /// `true` где `j >= i` (верхняя часть, включая диагональ).
    pub fn upper_incl(c: usize, device: &Device) -> Tensor<4, Bool> {
        let mut data = Vec::with_capacity(c * c);
        for i in 0..c {
            for j in 0..c {
                data.push(j >= i);
            }
        }
        Tensor::<2, Bool>::from_data(TensorData::new(data, [c, c]), device).reshape([1, 1, c, c])
    }

    /// `true` где `j > i` (строго верхняя часть).
    pub fn upper_strict(c: usize, device: &Device) -> Tensor<4, Bool> {
        let mut data = Vec::with_capacity(c * c);
        for i in 0..c {
            for j in 0..c {
                data.push(j > i);
            }
        }
        Tensor::<2, Bool>::from_data(TensorData::new(data, [c, c]), device).reshape([1, 1, c, c])
    }

    /// `true` где `i == j`.
    // С фичей `fused` тело `solve_unit_lower` уходит в `ops`, и в сборке без
    // тестов функция нужна только тестам — глушим `dead_code` точечно.
    #[cfg_attr(feature = "fused", allow(dead_code))]
    pub fn diagonal(c: usize, device: &Device) -> Tensor<4, Bool> {
        let mut data = Vec::with_capacity(c * c);
        for i in 0..c {
            for j in 0..c {
                data.push(i == j);
            }
        }
        Tensor::<2, Bool>::from_data(TensorData::new(data, [c, c]), device).reshape([1, 1, c, c])
    }
}

/// Треугольный solve `T = (I + N)^{-1}` для строго нижнетреугольной `N`.
///
/// `n` — `[B, H, C, C]`. Возвращает `[B, H, C, C]`.
///
/// Реализация — сумма нильпотентного ряда `Σ_{l<C} (−N)^l` (Lean
/// `Warmup.nil_geom_inv`): это ровно то, что доказано, без `Matrix::inverse`,
/// поэтому результат воспроизводим и не зависит от LAPACK-эвристик.
///
/// С фичей `fused` тело заменяется на [`crate::ops::solve_tril`] — f64-эталон
/// `si_kernels::solve_tril_f64` (сертифицирован как `SolveTril.blockSolve_eq_chunkT`).
/// Математика та же, совпадение путей проверяется тестом `ops`.
pub fn solve_unit_lower(n: Tensor<4>) -> Tensor<4> {
    #[cfg(feature = "fused")]
    {
        crate::ops::solve_tril(n)
    }

    #[cfg(not(feature = "fused"))]
    {
        let [b, h, c, c2] = n.dims();
        assert_eq!(c, c2, "solve_unit_lower: matrix must be square");
        let device = n.device();

        let identity = masks::diagonal(c, &device).expand([b, h, c, c]).float();
        let neg = n.neg();

        let mut term = identity.clone();
        let mut acc = identity;
        for _ in 1..c {
            term = term.matmul(neg.clone());
            acc = acc + term.clone();
        }
        acc
    }
}

/// Прямой проход chunked-пути.
///
/// Входы (все `[B, H, S, ·]`, кроме `g`):
/// * `q`, `k`, `u` — `[B, H, S, dK]`,
/// * `wv` — `[B, H, S, dV]`,
/// * `g` — `[B, H, S]` (лог-decay на токен),
/// * `state` — `Option<[B, H, dK, dV]>` — начальное состояние (для продолжения
///   последовательности; `None` = нулевое),
/// * `chunk` — размер чанка (по умолчанию `chunk_size = 64`).
///
/// Возвращает `(o, S_final)`: `o : [B, H, S, dV]`, `S_final : [B, H, dK, dV]`.
pub fn forward(
    q: Tensor<4>,
    k: Tensor<4>,
    u: Tensor<4>,
    wv: Tensor<4>,
    g: Tensor<3>,
    state: Option<Tensor<4>>,
    chunk: usize,
) -> (Tensor<4>, Tensor<4>) {
    let [b, h, s, dk] = q.dims();
    let dv = wv.dims()[3];
    assert_eq!(k.dims(), [b, h, s, dk], "chunkwise: k shape");
    assert_eq!(u.dims(), [b, h, s, dk], "chunkwise: u shape");
    assert_eq!(wv.dims(), [b, h, s, dv], "chunkwise: wv shape");
    assert_eq!(g.dims(), [b, h, s], "chunkwise: g shape");
    assert!(chunk > 0, "chunkwise: chunk must be positive");

    let device = q.device();
    // D7: state GDN-2 всегда f32 (`DeviceSettings` не должен влиять, [CORE] §2.2).
    let mut st = state.unwrap_or_else(|| Tensor::zeros([b, h, dk, dv], (&device, DType::F32)));
    assert_eq!(st.dims(), [b, h, dk, dv], "chunkwise: initial state shape");

    let n_chunks = s.div_ceil(chunk);
    let mut outs: Vec<Tensor<4>> = Vec::with_capacity(n_chunks);

    for ci in 0..n_chunks {
        let start = ci * chunk;
        let len = (s - start).min(chunk);

        let qc = q.clone().narrow(2, start, len);
        let kc = k.clone().narrow(2, start, len);
        let uc = u.clone().narrow(2, start, len);
        let vc = wv.clone().narrow(2, start, len);
        let gc = g.clone().narrow(2, start, len);

        // σ: включающая префиксная сумма decay-ов чанка
        let sigma = gc.cumsum(2); // [B,H,C]

        // k̃ = k·e^{−σ},  ũ = u·e^{σ}
        let kt = kc * sigma.clone().neg().exp().unsqueeze_dim::<4>(3);
        let ut = uc * sigma.clone().exp().unsqueeze_dim::<4>(3);

        // A = ũ k̃ᵀ, оставляем только j < i
        let a = ut.clone().matmul(kt.clone().swap_dims(2, 3)); // [B,H,C,C]
        let keep_strict = masks::upper_incl(len, &device).expand([b, h, len, len]);
        let n_mat = a.mask_fill(keep_strict, 0.0);

        // T = (I + N)^{-1}
        let t = solve_unit_lower(n_mat);

        // W = T ũ, U = T wv
        let w_mat = t.clone().matmul(ut);
        let u_mat = t.matmul(vc);

        // E = U − W S
        let e = u_mat - w_mat.matmul(st.clone()); // [B,H,C,dV]

        // Выходы считаются по состоянию ДО обновления (важен порядок!)
        let base = qc.matmul(st.clone()); // [B,H,C,dV]
        let qk = q
            .clone()
            .narrow(2, start, len)
            .matmul(kt.clone().swap_dims(2, 3));
        let future = masks::upper_strict(len, &device).expand([b, h, len, len]);
        let qk_masked = qk.mask_fill(future, 0.0);
        let intra = qk_masked.matmul(e.clone());
        let decay = sigma.clone().exp().unsqueeze_dim::<4>(3); // [B,H,C,1]
        outs.push((base + intra) * decay);

        // S' = e^{σ_last} · (S + k̃ᵀ E)
        let decay_last = sigma.narrow(2, len - 1, 1).exp().unsqueeze_dim::<4>(3); // [B,H,1,1]
        let update = kt.swap_dims(2, 3).matmul(e);
        st = (st + update) * decay_last;
    }

    let out = if outs.len() == 1 {
        outs.pop().expect("non-empty")
    } else {
        Tensor::cat(outs, 2)
    };
    (out, st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    /// `solve_unit_lower` возвращает обратную к `I + N` (при C = 4).
    #[test]
    fn solve_is_inverse_of_unit_plus_strict_lower() {
        let device = Device::flex();
        let c = 4;
        let mut data = vec![0.0f32; c * c];
        for i in 0..c {
            for j in 0..i {
                data[i * c + j] = 0.1 * (i as f32) - 0.05 * (j as f32);
            }
        }
        let n = Tensor::<4>::from_data(TensorData::new(data, [1, 1, c, c]), &device);
        let t = solve_unit_lower(n.clone());
        let eye = masks::diagonal(c, &device).expand([1, 1, c, c]).float();
        let prod = (n + eye).matmul(t);
        let diff = (prod - masks::diagonal(c, &device).expand([1, 1, c, c]).float())
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(diff < 1e-5, "max |(I+N)T − I| = {diff}");
    }

    /// `solve_unit_lower` совпадает с эталонной нильпотентной суммой на боевых
    /// размерах чанка — в обеих конфигурациях: без фичи тело и есть эталон,
    /// с фичей `fused` оно делегируется в `ops::solve_tril` (f64-эталон
    /// `si-kernels`). Допуск `1e-6` — уровень представления `f32`.
    #[test]
    fn solve_matches_reference_series() {
        const TOL: f32 = 1e-6;
        let device = Device::flex();

        for (c, seed) in [(4usize, 0x5EED_u64), (16, 0xBEEF), (64, 0xC0FFEE)] {
            // Детерминированный LCG: строго нижняя часть, верхняя — нули.
            // Вход обязан быть strictly lower: эталон `si-kernels` маскирует
            // верх сам, нильпотентная сумма — нет (она применяется как есть).
            let mut state = seed;
            let mut data = Vec::with_capacity(c * c);
            for i in 0..c {
                for j in 0..c {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let x = (((state >> 11) as f64) / ((1u64 << 53) as f64)) as f32 * 0.1;
                    data.push(if j < i { x } else { 0.0 });
                }
            }
            let n = Tensor::<4>::from_data(TensorData::new(data, [1, 1, c, c]), &device);

            let got = solve_unit_lower(n.clone());
            let want = crate::ops::solve_tril_series(n);

            let d = (got - want).abs().max().into_scalar::<f32>();
            assert!(d <= TOL, "C={c}: max |solve_unit_lower − Σ(−N)^l| = {d:e}");
        }
    }
}
