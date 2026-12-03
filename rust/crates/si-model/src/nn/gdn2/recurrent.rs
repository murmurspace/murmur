//! Рекуррентный путь GDN-2 (инференс, шаг за шагом).
//!
//! Прямой перенос decode-ядра FLA:
//!
//! ```text
//! h  ← h ⊙ e^{g}                       (decay, state в f32)
//! v' ← wv − (uᵀ h)                     (erase из состояния)
//! h  ← h + k v'ᵀ                       (запись)
//! o  ← hᵀ q                            (чтение)
//! ```
//!
//! Это ровно `si_core::math::gdn2_step` + `read_out`, и именно это равенство
//! (chunked ≡ recurrent) формально доказано в Lean: T2.MAIN
//! (`ChunkEquiv.chunked_eq_recurrent`). Любое расхождение с
//! [`super::chunkwise`] — ошибка реализации.

use burn::prelude::*;
use burn::tensor::DType;

/// Один шаг.
///
/// * `q`, `k`, `u` — `[B, H, 1, dK]`;
/// * `wv` — `[B, H, 1, dV]`;
/// * `g` — `[B, H, 1]`;
/// * `state` — `[B, H, dK, dV]`.
///
/// Возвращает `(o [B,H,1,dV], new_state [B,H,dK,dV])`.
pub fn step(
    q: Tensor<4>,
    k: Tensor<4>,
    u: Tensor<4>,
    wv: Tensor<4>,
    g: Tensor<3>,
    state: Tensor<4>,
) -> (Tensor<4>, Tensor<4>) {
    let [b, h, s, dk] = q.dims();
    let dv = wv.dims()[3];
    assert_eq!(s, 1, "recurrent::step expects a single position");
    assert_eq!(k.dims(), [b, h, 1, dk], "recurrent: k shape");
    assert_eq!(u.dims(), [b, h, 1, dk], "recurrent: u shape");
    assert_eq!(wv.dims(), [b, h, 1, dv], "recurrent: wv shape");
    assert_eq!(g.dims(), [b, h, 1], "recurrent: g shape");
    assert_eq!(state.dims(), [b, h, dk, dv], "recurrent: state shape");

    // State живёт в f32 (THEORY §2), активации — в dtype устройства. Если
    // dtype-ы разошлись (bf16-модель), считаем в dtype активаций, а state
    // возвращаем обратно в f32: точность «в покое» сохраняется, а matmul не
    // падает на mismatch. При совпадении dtype оба `cast` — no-op.
    let dtype = q.dtype();
    let mut st = if state.dtype() == dtype {
        state
    } else {
        state.cast(dtype)
    };

    // h ← h ⊙ e^g  (decay скаляр на голову, трансляция по обеим матричным осям)
    let decay = g.clone().exp().unsqueeze_dim::<4>(3).unsqueeze_dim::<5>(4);
    st = st * decay.reshape([b, h, 1, 1]);

    // v' = wv − u h   (u h : [B,H,1,dV]); эталон: r[j] = Σ_a u[a]·S[a][j],
    // т.е. вектор-строка на матрицу — БЕЗ transpose (transpose меняет две
    // последние оси и дал бы [B,H,dK,1] × [B,H,dK,dV], что несовместимо при dK>1).
    let erased = u.clone().matmul(st.clone());
    let v_prime = wv - erased;

    // h ← h + k v'ᵀ
    let write = k.clone().transpose().matmul(v_prime.clone());
    st = st + write;

    // o = q h (чтение, эталон read_out: o[j] = Σ_a q[a]·S[a][j]) — снова
    // вектор-строка на матрицу, без transpose.
    let o = q.clone().matmul(st.clone());
    // state возвращается в f32 (THEORY §2); при f32-активациях это no-op.
    (o, st.cast(DType::F32))
}

/// Шаг по последовательности целиком (для тестов эквивалентности и для
/// `debug-reference`); возвращает выходы `[B,H,S,dV]` и финальный state.
pub fn forward_sequence(
    q: Tensor<4>,
    k: Tensor<4>,
    u: Tensor<4>,
    wv: Tensor<4>,
    g: Tensor<3>,
    state: Option<Tensor<4>>,
) -> (Tensor<4>, Tensor<4>) {
    let [b, h, s, dk] = q.dims();
    let dv = wv.dims()[3];
    let device = q.device();
    // D7: state GDN-2 всегда f32 (`DeviceSettings` не должен влиять, [CORE] §2.2).
    let mut st = state.unwrap_or_else(|| Tensor::zeros([b, h, dk, dv], (&device, DType::F32)));
    let mut outs = Vec::with_capacity(s);

    for t in 0..s {
        let (o, new_st) = step(
            q.clone().narrow(2, t, 1),
            k.clone().narrow(2, t, 1),
            u.clone().narrow(2, t, 1),
            wv.clone().narrow(2, t, 1),
            g.clone().narrow(2, t, 1),
            st,
        );
        st = new_st;
        outs.push(o);
    }

    let out = if outs.is_empty() {
        Tensor::zeros([b, h, 0, dv], (&device, DType::F32))
    } else {
        Tensor::cat(outs, 2)
    };
    (out, st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gdn2::chunkwise;
    use burn::tensor::Device;

    /// T2.MAIN на тензорах: chunked ≡ recurrent (C = 1 и C = 3).
    #[test]
    fn chunkwise_equals_recurrent_small() {
        let device = Device::flex();
        let (b, h, s, dk, dv) = (1, 2, 6, 3, 3);
        let rnd = |n: usize| -> Tensor<1> {
            // детерминированный «случайный» вектор
            let data: Vec<f32> = (0..n).map(|i| ((i * 37 % 11) as f32 - 5.0) / 11.0).collect();
            Tensor::from_data(TensorData::new(data, [n]), &device)
        };
        let make4 = |n: usize| rnd(b * h * s * n).reshape([b, h, s, n]);
        let q = make4(dk);
        let k = make4(dk);
        let u = make4(dk);
        let wv = make4(dv);
        let g = rnd(b * h * s).reshape([b, h, s]) * (-0.1);

        for chunk in [1usize, 3] {
            let (a, _) = chunkwise::forward(
                q.clone(),
                k.clone(),
                u.clone(),
                wv.clone(),
                g.clone(),
                None,
                chunk,
            );
            let (r, _) = forward_sequence(
                q.clone(),
                k.clone(),
                u.clone(),
                wv.clone(),
                g.clone(),
                None,
            );
            let diff = (a - r).abs().max().into_scalar::<f32>();
            assert!(diff < 1e-4, "chunk = {chunk}: max diff = {diff}");
        }
    }
}
