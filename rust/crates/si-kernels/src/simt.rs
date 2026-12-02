//! SIMT-эталоны ядер: та же арифметика, но в «по-поточной» записи.
//!
//! ## Зачем
//!
//! Тензорный код `si-model` удобен, но далёк от того, что будет исполнять GPU:
//! там нет `matmul`, есть индексы, разделяемая память и циклы по тайлам.
//! Отлаживать перенос формул сразу в `#[cube]` дорого (нет отладчика, ошибки
//! видны как «числа не те»). Поэтому здесь тот же алгоритм записан скалярно,
//! с явной раскладкой памяти, и **сверяется с `si_core`** обычными тестами.
//!
//! Цепочка доверия:
//!
//! ```text
//! si_core (f64, дословно Lean)  ==  simt (f32, раскладка ядра)  ==  cuda (CubeCL)
//! ```
//!
//! Первое равенство проверяется тестами этого файла, второе — `si-cli verify-math`
//! на реальной GPU.

// Сигнатура здесь — это раскладка ядра: `state`, `out`, `q`, `k`, `u`, `wv`, `g`
// и три длины идут отдельными параметрами ровно так же, как в `#[cube]`-версии
// (`cuda/mod.rs`). Собирать их в структуру значило бы разойтись с контрактом
// `LaunchArg`, поэтому «много аргументов» — следствие формы, а не небрежности.
#![allow(clippy::too_many_arguments)]

/// Рекуррентный шаг в раскладке ядра.
///
/// * `state` — `[dk × dv]` row-major, обновляется на месте;
/// * `out` — `[dv]`, выход шага;
/// * `q`, `k`, `u` — `[dk]`; `wv` — `[dv]`; `g` — скаляр.
///
/// Уравнение (Lean `DeltaRule.gdn2Step`, `readOut`):
/// ```text
/// S ← (I − k uᵀ)(e^g • S) + k wvᵀ
/// o ← Sᵀ q
/// ```
pub fn recurrent_step(
    state: &mut [f32],
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    u: &[f32],
    wv: &[f32],
    g: f32,
    dk: usize,
    dv: usize,
) {
    assert_eq!(state.len(), dk * dv, "simt::recurrent_step: state size");
    assert_eq!(q.len(), dk);
    assert_eq!(k.len(), dk);
    assert_eq!(u.len(), dk);
    assert_eq!(wv.len(), dv);
    assert_eq!(out.len(), dv);

    let decay = g.exp();

    // r[j] = e^g Σ_a u[a] S[a][j]
    let mut r = vec![0.0f32; dv];
    for (a, &ua) in u.iter().enumerate() {
        if ua == 0.0 {
            continue;
        }
        let row = a * dv;
        for j in 0..dv {
            r[j] += ua * state[row + j];
        }
    }
    for rj in r.iter_mut() {
        *rj *= decay;
    }

    // S[i][j] ← e^g S − k_i r_j + k_i wv_j   (как в ядре: один поток на (i,j))
    for (i, &ki) in k.iter().enumerate() {
        let row = i * dv;
        for j in 0..dv {
            state[row + j] = decay * state[row + j] - ki * r[j] + ki * wv[j];
        }
    }

    // o[j] = Σ_i S[i][j] q[i]
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for (i, &qi) in q.iter().enumerate() {
        if qi == 0.0 {
            continue;
        }
        let row = i * dv;
        for j in 0..dv {
            out[j] += state[row + j] * qi;
        }
    }
}

/// KKT-матрица чанка `A` с decay-маской (Lean `Chunk.chunkA`).
///
/// `A_ij = (u_i·k_j)·e^{σ_i−σ_j}` при `j < i`; иначе `0`.
/// `sigma` — **включающая** префиксная сумма decay-ов чанка.
pub fn chunk_kkt(
    a: &mut [f32],
    k: &[f32],
    u: &[f32],
    sigma: &[f32],
    c: usize,
    dk: usize,
) {
    assert_eq!(a.len(), c * c);
    assert_eq!(k.len(), c * dk);
    assert_eq!(u.len(), c * dk);
    assert_eq!(sigma.len(), c);

    for i in 0..c {
        for j in 0..c {
            let idx = i * c + j;
            if j >= i {
                a[idx] = 0.0;
                continue;
            }
            let mut dot = 0.0f32;
            for d in 0..dk {
                dot += u[i * dk + d] * k[j * dk + d];
            }
            a[idx] = dot * (sigma[i] - sigma[j]).exp();
        }
    }
}

/// Треугольный solve `T = (I + A)^{-1}` **прямой подстановкой** (fused-вариант).
///
/// Математически равно нильпотентной сумме `Σ_{l<C}(−A)^l`, которая доказана в
/// Lean (`nil_geom_inv`) и используется в `si_core`; на GPU подстановка дешевле
/// (`O(C²)` вместо `O(C³·C)`), и её эквивалентность проверяется тестом.
///
/// Реализуется по столбцам: `T = I − A T`, то есть
/// `T_ij = δ_ij − Σ_{l>j} A_il T_lj` (обход снизу вверх по строкам).
pub fn solve_tril(t: &mut [f32], a: &[f32], c: usize) {
    assert_eq!(a.len(), c * c);
    assert_eq!(t.len(), c * c);
    for v in t.iter_mut() {
        *v = 0.0;
    }
    for i in 0..c {
        t[i * c + i] = 1.0;
    }
    // T = I − A·T  ⇒  для каждой строки i (сверху вниз), для каждого столбца j ≤ i
    for i in 0..c {
        for j in 0..i {
            let mut acc = 0.0f32;
            for l in j..i {
                acc += a[i * c + l] * t[l * c + j];
            }
            t[i * c + j] = -acc;
        }
    }
}

/// Один шаг chunked state-перехода (Lean `Chunk.chunkTransition`) в SIMT-виде.
///
/// `state : [dk × dv]`, `kt : [c × dk]` (уже decay-масштабированные ключи),
/// `w : [c × dk]`, `u : [c × dv]`, `decay_last = e^{σ_{n−1}}`.
pub fn chunk_state_step(
    state: &mut [f32],
    kt: &[f32],
    w: &[f32],
    u: &[f32],
    decay_last: f32,
    c: usize,
    dk: usize,
    dv: usize,
) {
    assert_eq!(state.len(), dk * dv);
    assert_eq!(kt.len(), c * dk);
    assert_eq!(w.len(), c * dk);
    assert_eq!(u.len(), c * dv);

    // E = U − W S  (c × dv)
    let mut e = vec![0.0f32; c * dv];
    for i in 0..c {
        for j in 0..dv {
            let mut ws = 0.0f32;
            for a in 0..dk {
                ws += w[i * dk + a] * state[a * dv + j];
            }
            e[i * dv + j] = u[i * dv + j] - ws;
        }
    }

    // S ← e^{σ_last} (S + K̃ᵀ E)
    for a in 0..dk {
        for j in 0..dv {
            let mut acc = 0.0f32;
            for i in 0..c {
                acc += kt[i * dk + a] * e[i * dv + j];
            }
            state[a * dv + j] = decay_last * (state[a * dv + j] + acc);
        }
    }
}

/// `(W, U) = (T Ũ, T V)` (Lean `Chunk.chunkWU`) в раскладке ядра.
///
/// * `t` — `[c × c]`, готовая `T = (I + N)^{-1}`;
/// * `ut` — `[c × dk]` (`Ũ`), `v` — `[c × dv]` (`V`);
/// * `w` — `[c × dk]`, `u` — `[c × dv]` (результат, row-major).
///
/// Порядок суммирования совпадает с `si_core::chunk_wu`: внешний индекс `i`,
/// внутри — `l` по возрастанию (`Matrix::mul`, `matrix.rs:192-204`).
/// Отдельного CUDA-ядра у этой операции нет: в `cuda::chunk_state_step` матрица
/// `W` не materialize-ится, а `E = U − W S` считается тем же обходом `l`.
pub fn chunk_wu(
    w: &mut [f32],
    u: &mut [f32],
    t: &[f32],
    ut: &[f32],
    v: &[f32],
    c: usize,
    dk: usize,
    dv: usize,
) {
    assert_eq!(t.len(), c * c);
    assert_eq!(ut.len(), c * dk);
    assert_eq!(v.len(), c * dv);
    assert_eq!(w.len(), c * dk);
    assert_eq!(u.len(), c * dv);

    // W = T Ũ
    for i in 0..c {
        for a in 0..dk {
            let mut acc = 0.0f32;
            for l in 0..c {
                acc += t[i * c + l] * ut[l * dk + a];
            }
            w[i * dk + a] = acc;
        }
    }
    // U = T V
    for i in 0..c {
        for b in 0..dv {
            let mut acc = 0.0f32;
            for l in 0..c {
                acc += t[i * c + l] * v[l * dv + b];
            }
            u[i * dv + b] = acc;
        }
    }
}

/// Выходы чанка `o_j` (Lean `Chunk.chunkOut`) в раскладке ядра.
///
/// Уравнение:
/// ```text
/// E_i = U_i − W_i S
/// o_j = e^{σ_j} • (Sᵀ q + Σ_{i ≤ j} (k̃_i · q) E_i)
/// ```
///
/// * `kt` — `[c × dk]` (`K̃`), `w` — `[c × dk]`, `u` — `[c × dv]`, `q` — `[dk]`,
///   `sigma` — `[c]` (**включающая** префиксная сумма decay-ов),
///   `state` — `[dk × dv]` (состояние **до** чанка), `outs` — `[c × dv]`.
///
/// Порядок совпадает с `si_core::chunk_outs`: `E` целиком, затем накопление
/// `acc` по `i ≤ j` в возрастании `j`, внутри — возрастание `a`/`b`.
pub fn chunk_out(
    outs: &mut [f32],
    kt: &[f32],
    w: &[f32],
    u: &[f32],
    q: &[f32],
    sigma: &[f32],
    state: &[f32],
    c: usize,
    dk: usize,
    dv: usize,
) {
    assert_eq!(kt.len(), c * dk);
    assert_eq!(w.len(), c * dk);
    assert_eq!(u.len(), c * dv);
    assert_eq!(q.len(), dk);
    assert_eq!(sigma.len(), c);
    assert_eq!(state.len(), dk * dv);
    assert_eq!(outs.len(), c * dv);

    // E = U − W S  (c × dv)
    let mut e = vec![0.0f32; c * dv];
    for i in 0..c {
        for b in 0..dv {
            let mut ws = 0.0f32;
            for a in 0..dk {
                ws += w[i * dk + a] * state[a * dv + b];
            }
            e[i * dv + b] = u[i * dv + b] - ws;
        }
    }

    // base_b = (Sᵀ q)_b — вклад состояния до чанка.
    let mut base = vec![0.0f32; dv];
    for a in 0..dk {
        let qa = q[a];
        if qa == 0.0 {
            continue;
        }
        for b in 0..dv {
            base[b] += state[a * dv + b] * qa;
        }
    }

    // o_j = e^{σ_j}(base + Σ_{i ≤ j} (k̃_i·q) E_i)
    let mut acc = vec![0.0f32; dv];
    for j in 0..c {
        let mut kq = 0.0f32;
        for a in 0..dk {
            kq += kt[j * dk + a] * q[a];
        }
        for b in 0..dv {
            acc[b] += kq * e[j * dv + b];
        }
        let f = sigma[j].exp();
        for b in 0..dv {
            outs[j * dv + b] = f * (base[b] + acc[b]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use si_core::math as core;
    use si_core::rng::SplitMix64;

    fn random_step(rng: &mut SplitMix64, dk: usize, dv: usize) -> core::Step {
        core::Step {
            k: (0..dk).map(|_| rng.uniform(-1.0, 1.0)).collect(),
            u: (0..dk).map(|_| rng.uniform(-1.0, 1.0)).collect(),
            g: -rng.uniform(0.0, 0.5),
            wv: (0..dv).map(|_| rng.uniform(-1.0, 1.0)).collect(),
        }
    }

    fn to_f32(v: &[f64]) -> Vec<f32> {
        v.iter().map(|&x| x as f32).collect()
    }

    /// `simt::recurrent_step` совпадает с `si_core::gdn2_step` + `read_out`.
    #[test]
    fn simt_recurrent_matches_core() {
        let (dk, dv) = (8usize, 5usize);
        let mut rng = SplitMix64::new(1);
        let s = random_step(&mut rng, dk, dv);
        let s0 = core::Matrix::from_vec(
            dk,
            dv,
            (0..dk * dv).map(|_| rng.uniform(-1.0, 1.0)).collect(),
        )
        .unwrap();
        let q: Vec<f64> = (0..dk).map(|_| rng.uniform(-1.0, 1.0)).collect();

        // Выход шага читается из состояния ПОСЛЕ записи (как в decode-ядре:
        // `h += k v'ᵀ; o = hᵀq`), поэтому эталон — readOut обновлённого state.
        let reference = core::gdn2_step(&s, &s0).unwrap();
        let ref_out = core::read_out(&reference, &q).unwrap();

        let mut state = to_f32(s0.as_slice());
        let mut out = vec![0.0f32; dv];
        recurrent_step(
            &mut state,
            &mut out,
            &to_f32(&q),
            &to_f32(&s.k),
            &to_f32(&s.u),
            &to_f32(&s.wv),
            s.g as f32,
            dk,
            dv,
        );

        for (a, b) in state.iter().zip(reference.as_slice()) {
            assert!((*a as f64 - b).abs() < 1e-4, "{a} vs {b}");
        }
        for (a, b) in out.iter().zip(ref_out.iter()) {
            assert!((*a as f64 - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    /// Прямая подстановка solve_tril равна нильпотентной сумме `si_core`.
    #[test]
    fn simt_solve_matches_core_nilpotent_sum() {
        let c = 8usize;
        let mut rng = SplitMix64::new(7);
        let mut a = vec![0.0f64; c * c];
        for i in 0..c {
            for j in 0..i {
                a[i * c + j] = rng.uniform(-0.2, 0.2);
            }
        }
        let n = core::Matrix::from_vec(c, c, a.clone()).unwrap();
        let reference = core::nilpotent_inverse(&n).unwrap();

        let mut t = vec![0.0f32; c * c];
        solve_tril(&mut t, &to_f32(&a), c);

        for (x, y) in t.iter().zip(reference.as_slice()) {
            assert!((*x as f64 - y).abs() < 1e-4, "{x} vs {y}");
        }
    }

    /// KKT-матрица ядра совпадает с `si_core::chunk_a`.
    #[test]
    fn simt_kkt_matches_core() {
        let (c, dk, dv) = (6usize, 4usize, 4usize);
        let mut rng = SplitMix64::new(11);
        let steps: Vec<core::Step> = (0..c).map(|_| random_step(&mut rng, dk, dv)).collect();
        let reference = core::chunk_a(&steps).unwrap();

        let mut k = Vec::with_capacity(c * dk);
        let mut u = Vec::with_capacity(c * dk);
        for s in &steps {
            k.extend(to_f32(&s.k));
            u.extend(to_f32(&s.u));
        }
        let sigma = to_f32(&core::cum_decay(&steps));
        let mut a = vec![0.0f32; c * c];
        chunk_kkt(&mut a, &k, &u, &sigma, c, dk);

        for (x, y) in a.iter().zip(reference.as_slice()) {
            assert!((*x as f64 - y).abs() < 1e-4, "{x} vs {y}");
        }
    }

    /// `(W, U) = (T Ũ, T V)` ядра совпадает с `si_core::chunk_wu`.
    #[test]
    fn simt_chunk_wu_matches_core() {
        let (c, dk, dv) = (5usize, 3usize, 4usize);
        let mut rng = SplitMix64::new(31);
        let steps: Vec<core::Step> = (0..c).map(|_| random_step(&mut rng, dk, dv)).collect();
        let (ref_w, ref_u) = core::chunk_wu(&steps).unwrap();
        let t = core::chunk_t_m(&steps).unwrap();
        let ut = core::chunk_u_t(&steps).unwrap();
        let v = core::chunk_val(&steps).unwrap();

        let mut w = vec![0.0f32; c * dk];
        let mut u = vec![0.0f32; c * dv];
        chunk_wu(
            &mut w,
            &mut u,
            &to_f32(t.as_slice()),
            &to_f32(ut.as_slice()),
            &to_f32(v.as_slice()),
            c,
            dk,
            dv,
        );

        for (x, y) in w.iter().zip(ref_w.as_slice()) {
            assert!((*x as f64 - y).abs() < 1e-4, "W: {x} vs {y}");
        }
        for (x, y) in u.iter().zip(ref_u.as_slice()) {
            assert!((*x as f64 - y).abs() < 1e-4, "U: {x} vs {y}");
        }
    }

    /// Выходы чанка ядра совпадают с `si_core::chunk_outs` (и с рекуррентным
    /// `readOut` — это же и есть T2.C).
    #[test]
    fn simt_chunk_out_matches_core() {
        let (c, dk, dv) = (4usize, 3usize, 2usize);
        let mut rng = SplitMix64::new(37);
        let steps: Vec<core::Step> = (0..c).map(|_| random_step(&mut rng, dk, dv)).collect();
        let s0 = core::Matrix::from_vec(
            dk,
            dv,
            (0..dk * dv).map(|_| rng.uniform(-1.0, 1.0)).collect(),
        )
        .unwrap();
        let q: Vec<f64> = (0..dk).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let reference = core::chunk_outs(&steps, &q, &s0).unwrap();

        let (w, u) = core::chunk_wu(&steps).unwrap();
        let kt = core::chunk_k_t(&steps).unwrap();
        let sigma = to_f32(&core::cum_decay(&steps));

        let mut outs = vec![0.0f32; c * dv];
        chunk_out(
            &mut outs,
            &to_f32(kt.as_slice()),
            &to_f32(w.as_slice()),
            &to_f32(u.as_slice()),
            &to_f32(&q),
            &sigma,
            &to_f32(s0.as_slice()),
            c,
            dk,
            dv,
        );

        for (x, y) in outs.iter().zip(reference.as_slice()) {
            assert!((*x as f64 - y).abs() < 1e-4, "o: {x} vs {y}");
        }
    }

    /// Chunk-переход ядра совпадает с `si_core::chunk_transition`.
    #[test]
    fn simt_chunk_state_matches_core() {
        let (c, dk, dv) = (4usize, 3usize, 3usize);
        let mut rng = SplitMix64::new(23);
        let steps: Vec<core::Step> = (0..c).map(|_| random_step(&mut rng, dk, dv)).collect();
        let s0 = core::Matrix::from_vec(
            dk,
            dv,
            (0..dk * dv).map(|_| rng.uniform(-1.0, 1.0)).collect(),
        )
        .unwrap();
        let reference = core::chunk_transition(&steps, &s0).unwrap();

        let (w, u) = core::chunk_wu(&steps).unwrap();
        let kt = core::chunk_k_t(&steps).unwrap();
        let mut state = to_f32(s0.as_slice());
        chunk_state_step(
            &mut state,
            &to_f32(kt.as_slice()),
            &to_f32(w.as_slice()),
            &to_f32(u.as_slice()),
            core::total_decay(&steps).exp() as f32,
            c,
            dk,
            dv,
        );

        for (x, y) in state.iter().zip(reference.as_slice()) {
            assert!((*x as f64 - y).abs() < 1e-4, "{x} vs {y}");
        }
    }
}
