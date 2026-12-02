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

/// Один шаг.
///
/// * `q`, `k`, `u` — `[B, H, 1, dK]`;
/// * `wv` — `[B, H, 1, dV]`;
/// * `g` — `[B, H, 1]`;
/// * `state` — `[B, H, dK, dV]`.
///
/// Возвращает `(o [B,H,1,dV], new_state [B,H,dK,dV])`.
pub fn step<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    u: Tensor<B, 4>,
    wv: Tensor<B, 4>,
    g: Tensor<B, 3>,
    state: Tensor<B, 4>,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let [b, h, s, dk] = q.dims();
    let dv = wv.dims()[3];
    assert_eq!(s, 1, "recurrent::step expects a single position");
    assert_eq!(k.dims(), [b, h, 1, dk], "recurrent: k shape");
    assert_eq!(u.dims(), [b, h, 1, dk], "recurrent: u shape");
    assert_eq!(wv.dims(), [b, h, 1, dv], "recurrent: wv shape");
    assert_eq!(g.dims(), [b, h, 1], "recurrent: g shape");
    assert_eq!(state.dims(), [b, h, dk, dv], "recurrent: state shape");

    // h ← h ⊙ e^g  (decay скаляр на голову, трансляция по обеим матричным осям)
    let decay = g.clone().exp().unsqueeze_dim::<4>(3).unsqueeze_dim::<5>(4);
    let mut h = state * decay.reshape([b, h, 1, 1]);

    // v' = wv − uᵀ h   (uᵀ h : [B,H,1,dV])
    let erased = u.clone().transpose().matmul(h.clone());
    let v_prime = wv - erased;

    // h ← h + k v'ᵀ
    let write = k.clone().transpose().matmul(v_prime.clone());
    h = h + write;

    // o = hᵀ q
    let o = q.clone().transpose().matmul(h.clone());
    (o, h)
}

/// Шаг по последовательности целиком (для тестов эквивалентности и для
/// `debug-reference`); возвращает выходы `[B,H,S,dV]` и финальный state.
pub fn forward_sequence<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    u: Tensor<B, 4>,
    wv: Tensor<B, 4>,
    g: Tensor<B, 3>,
    state: Option<Tensor<B, 4>>,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let [b, h, s, dk] = q.dims();
    let dv = wv.dims()[3];
    let device = q.device();
    let mut st = state.unwrap_or_else(|| Tensor::zeros([b, h, dk, dv], &device));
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
        Tensor::zeros([b, h, 0, dv], &device)
    } else {
        Tensor::cat(outs, 2)
    };
    (out, st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::gdn2::chunkwise;
    use burn::backend::NdArray;

    type B = NdArray;

    /// T2.MAIN на тензорах: chunked ≡ recurrent (C = 1 и C = 3).
    #[test]
    fn chunkwise_equals_recurrent_small() {
        let device = Default::default();
        let (b, h, s, dk, dv) = (1, 2, 6, 3, 3);
        let rnd = |n: usize| -> Tensor<B, 1> {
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
            let diff = (a - r).abs().max().into_scalar().elem::<f32>();
            assert!(diff < 1e-4, "chunk = {chunk}: max diff = {diff}");
        }
    }
}
