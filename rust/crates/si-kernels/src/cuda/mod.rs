//! `#[cube]`-ядра для CUDA (feature `cuda`).
//!
//! ## Что здесь важно понимать
//!
//! Ядро **не** вводит новую математику: оно исполняет ровно те же уравнения,
//! что `si_core` (сертифицировано в Lean) и `crate::simt` (сверено тестами).
//! Отличие только в раскладке: один поток на элемент матрицы state, `k/u/wv/g`
//! и тайлы `A`/`T` — в разделяемой памяти.
//!
//! ## Дисциплина порта
//!
//! 1. Формулы берутся из `simt` (не «из головы» и не из статьи).
//! 2. Индексация — row-major, соглашение `(i : ключ, j : значение)`.
//! 3. State — только `f32` (`Precision::F32` в реестре `plan::KERNELS`).
//! 4. Любая оптимизация (тайлинг, sub-chunk 16) обязана сохранять порядок
//!    суммирования из спецификации либо обосновывать переупорядочивание
//!    (сложение не ассоциативно в плавающей точке).
//!
//! ## Статус API
//!
//! CubeCL находится в alpha (SPEC §13.1): сигнатуры `Array`, `ABSOLUTE_POS_*`
//! и генераторов запуска могут меняться между минорными версиями. Версия
//! запинена в `rust/Cargo.toml`; при первом реальном запуске сверить launcher
//! с документацией установленной версии и прогнать `si-cli verify-math`.

use cubecl::prelude::*;

/// Один рекуррентный шаг GDN-2 (decode-ядро).
///
/// Раскладка: `(x, y, z) = (i, j, batch·head)`, `state` — `[BH, dk, dv]`.
/// `out` — `[BH, dv]` (выход шага).
///
/// Уравнение (`DeltaRule.gdn2Step` + `readOut`):
/// ```text
/// S ← (I − k uᵀ)(e^g • S) + k wvᵀ
/// o ← Sᵀ q
/// ```
#[cube(launch)]
pub fn recurrent_step<F: Float>(
    q: &Array<F>,
    k: &Array<F>,
    u: &Array<F>,
    wv: &Array<F>,
    g: &Array<F>,
    state: &mut Array<F>,
    out: &mut Array<F>,
    dk: u32,
    dv: u32,
) {
    let i = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let bh = ABSOLUTE_POS_Z;

    if i >= dk || j >= dv {
        terminate!();
    }

    let dk_us = dk as usize;
    let dv_us = dv as usize;
    let base_state = (bh as usize) * dk_us * dv_us;
    let base_vec = (bh as usize) * dk_us;

    let decay = F::exp(g[bh as usize]);

    // r_j = e^g Σ_a u_a S_aj — каждый поток считает свой j (дублирование
    // работы по i допустимо: dk мало, зато нет барьера и разделяемой памяти).
    let mut r = F::new(0.0);
    for a in 0..dk_us {
        r += u[base_vec + a] * state[base_state + a * dv_us + j as usize];
    }
    r *= decay;

    let idx = base_state + (i as usize) * dv_us + (j as usize);
    let ki = k[base_vec + i as usize];
    state[idx] = decay * state[idx] - ki * r + ki * wv[(bh as usize) * dv_us + j as usize];

    // o_j = Σ_i S_ij q_i
    let mut acc = F::new(0.0);
    for a in 0..dk_us {
        acc += state[base_state + a * dv_us + j as usize] * q[base_vec + a];
    }
    out[(bh as usize) * dv_us + j as usize] = acc;
}

/// KKT-матрица чанка с decay-маской (`Chunk.chunkA`).
///
/// Раскладка: `(x, y, z) = (i, j, bh)`; `a` — `[BH, C, C]`.
#[cube(launch)]
pub fn chunk_kkt<F: Float>(
    k: &Array<F>,
    u: &Array<F>,
    sigma: &Array<F>,
    a: &mut Array<F>,
    c: u32,
    dk: u32,
) {
    let i = ABSOLUTE_POS_X;
    let j = ABSOLUTE_POS_Y;
    let bh = ABSOLUTE_POS_Z;

    if i >= c || j >= c {
        terminate!();
    }

    let c_us = c as usize;
    let dk_us = dk as usize;
    let base_k = (bh as usize) * c_us * dk_us;
    let base_sig = (bh as usize) * c_us;

    if j >= i {
        a[(bh as usize) * c_us * c_us + (i as usize) * c_us + (j as usize)] = F::new(0.0);
        terminate!();
    }

    let mut dot = F::new(0.0);
    for d in 0..dk_us {
        dot += u[base_k + (i as usize) * dk_us + d] * k[base_k + (j as usize) * dk_us + d];
    }
    let dsig = sigma[base_sig + i as usize] - sigma[base_sig + j as usize];
    a[(bh as usize) * c_us * c_us + (i as usize) * c_us + (j as usize)] = dot * F::exp(dsig);
}

/// Треугольный solve `T = (I + A)^{-1}` прямой подстановкой.
///
/// Один поток на столбец `j`: обход строк снизу вверх, как в
/// `crate::simt::solve_tril`. Эквивалентность нильпотентной сумме
/// (`Warmup.nil_geom_inv`) проверяется на CPU.
///
/// Замечание по производительности: для `C = 64` эта версия однопоточная на
/// столбец и является *эталоном*; production-вариант использует блочный
/// обратный ход по под-чанкам 16×16 (recursive doubling), что даёт ту же
/// матрицу при большем параллелизме.
#[cube(launch)]
pub fn solve_tril<F: Float>(a: &Array<F>, t: &mut Array<F>, c: u32) {
    let j = ABSOLUTE_POS_X;
    let bh = ABSOLUTE_POS_Y;
    if j >= c {
        terminate!();
    }

    let c_us = c as usize;
    let j_us = j as usize;
    let base = (bh as usize) * c_us * c_us;
    let idx = |row: usize| base + row * c_us + j_us;

    // столбец j: T_jj = 1, ниже — 0; строки i > j считаются с учётом уже
    // посчитанных T[l][j] (l < i).
    for row in 0..c_us {
        t[idx(row)] = if row == j_us { F::new(1.0) } else { F::new(0.0) };
    }
    for i in (j_us + 1)..c_us {
        let mut acc = F::new(0.0);
        for l in j_us..i {
            acc += a[base + i * c_us + l] * t[idx(l)];
        }
        t[idx(i)] = -acc;
    }
}

/// Переход состояния по чанку (`Chunk.chunkTransition`).
///
/// Один поток на элемент `(a, j)` новой матрицы state: `[BH, dk, dv]`.
/// `E = U − W S` пересчитывается на лету (без materialize в глобальную память).
#[cube(launch)]
pub fn chunk_state_step<F: Float>(
    kt: &Array<F>,
    w: &Array<F>,
    u: &Array<F>,
    state: &mut Array<F>,
    decay_last: &Array<F>,
    c: u32,
    dk: u32,
    dv: u32,
) {
    let a_i = ABSOLUTE_POS_X;
    let j_i = ABSOLUTE_POS_Y;
    let bh = ABSOLUTE_POS_Z;
    if a_i >= dk || j_i >= dv {
        terminate!();
    }

    let c_us = c as usize;
    let dk_us = dk as usize;
    let dv_us = dv as usize;
    let base_state = (bh as usize) * dk_us * dv_us;
    let base_c_dk = (bh as usize) * c_us * dk_us;
    let base_c_dv = (bh as usize) * c_us * dv_us;

    let a = a_i as usize;
    let j = j_i as usize;
    let d = decay_last[bh as usize];

    let mut sum = F::new(0.0);
    for i in 0..c_us {
        // E_i = U_i − W_i S
        let mut ws = F::new(0.0);
        for aa in 0..dk_us {
            ws += w[base_c_dk + i * dk_us + aa] * state[base_state + aa * dv_us + j];
        }
        let e = u[base_c_dv + i * dv_us + j] - ws;
        sum += kt[base_c_dk + i * dk_us + a] * e;
    }
    let idx = base_state + a * dv_us + j;
    state[idx] = d * (state[idx] + sum);
}
