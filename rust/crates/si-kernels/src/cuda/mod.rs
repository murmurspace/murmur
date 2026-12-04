//! `#[cube]`-ядра для CUDA (feature `cuda`).
//!
//! ## Что здесь важно понимать
//!
//! Ядро **не** вводит новую математику: оно исполняет ровно те же уравнения,
//! что `si_core` (сертифицировано в Lean) и `crate::simt` (сверено тестами).
//! Отличие только в раскладке: один поток на элемент матрицы state; `k/u/wv/g`
//! читаются из глобальной памяти напрямую. Разделяемая память и тайлы
//! `A`/`T` — план `plan::plan_recurrent_step`/`plan_chunked` и следующий шаг
//! (K-T2); в 0.11.4 `Shared` требует comptime-длины, поэтому тайлинг
//! появляется только вместе с блочным ядром, а не «заодно» с портом.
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
//! ## Контракт запуска в cubecl 0.11.4
//!
//! В 0.11 `impl LaunchArg for Array<C>` **удалён**: `Array<F>` — это локальный
//! (регистровый) буфер внутри тела ядра, а не параметр `#[cube(launch)]`.
//! Глобальные буферы передаются как `&Tensor<F>` (`LaunchArg` для
//! `Tensor<C>`/`OwnedTensor<C>`), а `Tensor<T>: Deref<Target = [T]>`, поэтому
//! индексация осталась прежней — изменился только тип индекса (`usize`).
//! Формы тензора ядру не нужны: длины (`dk`, `dv`, `c`) по-прежнему идут
//! `u32`-параметрами и читаются так же, как в `crate::simt`.
//!
//! Ограничения 0.11.4, которые определили форму этого файла (см.
//! `docs/perf-cubecl11.md` §6, `docs/perf-kernels-port.md`):
//!
//! * `#[unroll]` требует **comptime**-границ цикла — здесь все циклы
//!   рантаймовые (длины приходят параметрами), поэтому развёртки нет;
//! * `Shared::new_slice` принимает только comptime-длину — разделяемой памяти
//!   в этих ядрах нет совсем;
//! * `Barrier`/`memcpy_async`/`cube_mma` на дефолтном NVPTX-бэкенде
//!   недоступны — не используются;
//! * замыкания в теле `#[cube]` не поддерживаются — индексация выписана
//!   в каждой точке явно.
//!
//! ## Статус API
//!
//! CubeCL в alpha (SPEC §13.1): сигнатуры `Tensor`, `ABSOLUTE_POS_*` и
//! генераторов запуска могут меняться между минорными версиями. Версия
//! запинена в `rust/Cargo.toml`; при первом реальном запуске сверить launcher
//! с документацией установленной версии и прогнать `si-cli verify-math`.
//! Компиляция launcher-кода покрыта тестами в конце файла (без запуска GPU).

use cubecl::prelude::*;

/// Один рекуррентный шаг GDN-2 (decode-ядро).
///
/// Раскладка: `(x, y, z) = (i, j, batch·head)`; `state` — **старое** состояние
/// `[BH, dk, dv]` (только чтение), `next` — новое `[BH, dk, dv]`, `out` — выход
/// шага `[BH, dv]`.
///
/// Уравнение (`DeltaRule.gdn2Step` + `readOut`):
/// ```text
/// S' ← (I − k uᵀ)(e^g • S) + k wvᵀ
/// o  ← S'ᵀ q
/// ```
///
/// ## Почему запись в отдельный буфер, а не на месте
///
/// Поток `(i, j)` владеет элементом `S[i][j]`, но `r_j = e^g Σ_a u_a S_aj`
/// требует **всего столбца** `j` состояния **до** шага, а `o_j = Σ_a S'_aj q_a` —
/// всего столбца **после**. При `dk > CubeDim::x` строки одного столбца живут
/// в разных блоках, а `sync_cube()` синхронизирует только свой блок
/// (`barrier.cta.sync.aligned.all`), сеточного барьера в CubeCL нет. Поэтому
/// «запись на месте + барьер» корректна лишь при `dk, dv ≤ 16` — это и был
/// реальный баг (ворота G3: max|Δ| = 5.4e-1 на `dk = dv = 64`, при
/// `dk, dv ≤ 16` — ноль).
///
/// Решение без барьеров вообще:
///
/// 1. `state` ядро **не пишет** — гонки «чтение старого столбца против записи»
///    не существует; новое состояние идёт в `next`, каждый поток пишет только
///    свой элемент;
/// 2. `o_j` считается **тождеством** из старого столбца и `r_j`
///    (`Σ_i S'_ij q_i = e^g (Sᵀq)_j − r_j (k·q) + (k·q) wv_j`), поэтому выход
///    тоже не требует чужой записи. В ℝ это ровно `S'ᵀq`; меняется только
///    порядок суммирования f32 (допуск — `plan::KERNELS`, 2e-3).
///
/// Функциональная форма (`state` + отдельный `next`) — ещё и контракт Burn:
/// тензор в 0.22 нельзя обновить на месте, операция обязана вернуть новый
/// (K-T3 `#[backend_extension]`).
#[cube(launch)]
pub fn recurrent_step<F: Float>(
    q: &Tensor<F>,
    k: &Tensor<F>,
    u: &Tensor<F>,
    wv: &Tensor<F>,
    g: &Tensor<F>,
    state: &Tensor<F>,
    next: &mut Tensor<F>,
    out: &mut Tensor<F>,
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
    let i_us = i as usize;
    let j_us = j as usize;
    let base_state = (bh as usize) * dk_us * dv_us;
    let base_vec = (bh as usize) * dk_us;

    let decay = F::exp(g[bh as usize]);

    // r_j = e^g Σ_a u_a S_aj по СТАРОМУ состоянию (только чтение — гонки нет).
    let mut r = F::new(0.0f32);
    for a in 0..dk_us {
        r += u[base_vec + a] * state[base_state + a * dv_us + j_us];
    }
    r *= decay;

    // S'[i][j] = e^g S[i][j] − k_i r_j + k_i wv_j.
    let idx = base_state + i_us * dv_us + j_us;
    let ki = k[base_vec + i_us];
    next[idx] = decay * state[idx] - ki * r + ki * wv[(bh as usize) * dv_us + j_us];

    // Выход пишет один поток на столбец (`i = 0`): o_j = e^g (Sᵀq)_j − r_j·kq + kq·wv_j.
    if i == 0 {
        let mut base = F::new(0.0f32);
        let mut kq = F::new(0.0f32);
        for a in 0..dk_us {
            base += state[base_state + a * dv_us + j_us] * q[base_vec + a];
            kq += k[base_vec + a] * q[base_vec + a];
        }
        out[(bh as usize) * dv_us + j_us] =
            decay * base - r * kq + kq * wv[(bh as usize) * dv_us + j_us];
    }
}

/// KKT-матрица чанка с decay-маской (`Chunk.chunkA`).
///
/// Раскладка: `(x, y, z) = (i, j, bh)`; `a` — `[BH, C, C]`.
///
/// Уравнение (`Chunk.chunkA`):
/// ```text
/// A_ij = (u_i·k_j)·e^{σ_i − σ_j},  j < i;  иначе 0
/// ```
#[cube(launch)]
pub fn chunk_kkt<F: Float>(
    k: &Tensor<F>,
    u: &Tensor<F>,
    sigma: &Tensor<F>,
    a: &mut Tensor<F>,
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
    let row = (bh as usize) * c_us * c_us + (i as usize) * c_us;

    if j >= i {
        a[row + (j as usize)] = F::new(0.0f32);
        terminate!();
    }

    let base_k = (bh as usize) * c_us * dk_us;
    let base_sig = (bh as usize) * c_us;

    let mut dot = F::new(0.0f32);
    for d in 0..dk_us {
        dot += u[base_k + (i as usize) * dk_us + d] * k[base_k + (j as usize) * dk_us + d];
    }
    let dsig = sigma[base_sig + i as usize] - sigma[base_sig + j as usize];
    a[row + (j as usize)] = dot * F::exp(dsig);
}

/// Треугольный solve `T = (I + A)^{-1}` прямой подстановкой.
///
/// Один поток на столбец `j`: обход строк снизу вверх, как в
/// `crate::simt::solve_tril`. Эквивалентность нильпотентной сумме
/// (`Warmup.nil_geom_inv`) проверяется на CPU.
///
/// Уравнение (`Warmup.nil_geom_inv`, `Chunk.chunkT`):
/// ```text
/// T = (I + N)^{-1} = Σ_{l < C} (−N)^l,  N = tril(A, −1)
/// T_ij = δ_ij − Σ_{l>j} A_il T_lj      (обход снизу вверх)
/// ```
///
/// Замечание по производительности: для `C = 64` эта версия однопоточная на
/// столбец и является *эталоном*; production-вариант (задача K-T2) использует
/// блочный обратный ход по под-чанкам 16×16 (recursive doubling), что даёт ту
/// же матрицу при большем параллелизме.
#[cube(launch)]
pub fn solve_tril<F: Float>(a: &Tensor<F>, t: &mut Tensor<F>, c: u32) {
    let j = ABSOLUTE_POS_X;
    let bh = ABSOLUTE_POS_Y;
    if j >= c {
        terminate!();
    }

    let c_us = c as usize;
    let j_us = j as usize;
    let base = (bh as usize) * c_us * c_us;

    // столбец j: T_jj = 1, остальное выше диагонали — 0; строки i > j
    // считаются с учётом уже посчитанных T[l][j] (l < i).
    for row in 0..c_us {
        t[base + row * c_us + j_us] = if row == j_us {
            F::new(1.0f32)
        } else {
            F::new(0.0f32)
        };
    }
    for i in (j_us + 1)..c_us {
        let mut acc = F::new(0.0f32);
        for l in j_us..i {
            // t[base + l * c_us + j_us] — уже посчитанный T_lj (индекс
            // выписан явно: замыкания в `#[cube]` не поддерживаются).
            acc += a[base + i * c_us + l] * t[base + l * c_us + j_us];
        }
        t[base + i * c_us + j_us] = -acc;
    }
}

/// Переход состояния по чанку (`Chunk.chunkTransition`).
///
/// Один поток на элемент `(a, j)`: `state` — **старое** состояние `[BH, dk, dv]`
/// (только чтение), `next` — новое `[BH, dk, dv]`. `E = U − W S` не
/// materialize-ится: свёртка по `i` идёт сразу в `sum` потока.
///
/// Уравнение (`Chunk.chunkTransition`):
/// ```text
/// S' = e^{σ_last} • (S + K̃ᵀ (U − W S))
/// ```
///
/// ## Почему запись в отдельный буфер
///
/// `Σ_i K̃_ia (U_ij − Σ_aa W_iaa S_aaj)` читает **весь столбец** `j` старого
/// состояния, а поток `(a, j)` пишет `S[a][j]`; при `dk > CubeDim::x` строки
/// столбца лежат в разных блоках, и блоковый барьер их не упорядочивает
/// (см. [`recurrent_step`]). Поэтому `state` не пишется вовсе, а результат
/// идёт в `next` — тогда ни одного барьера не нужно, а индексация остаётся
/// прежней. Формулы не меняются: тот же обход `i`, затем `aa`, что в
/// `crate::simt::chunk_state_step`.
#[cube(launch)]
pub fn chunk_state_step<F: Float>(
    kt: &Tensor<F>,
    w: &Tensor<F>,
    u: &Tensor<F>,
    state: &Tensor<F>,
    decay_last: &Tensor<F>,
    next: &mut Tensor<F>,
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

    // sum = Σ_i K̃_ia (U_ij − Σ_aa W_iaa S_aaj) по СТАРОМУ состоянию.
    let mut sum = F::new(0.0f32);
    for i in 0..c_us {
        let mut ws = F::new(0.0f32);
        for aa in 0..dk_us {
            ws += w[base_c_dk + i * dk_us + aa] * state[base_state + aa * dv_us + j];
        }
        let e = u[base_c_dv + i * dv_us + j] - ws;
        sum += kt[base_c_dk + i * dk_us + a] * e;
    }

    let idx = base_state + a * dv_us + j;
    next[idx] = d * (state[idx] + sum);
}

#[cfg(test)]
mod tests {
    //! Тесты **без запуска GPU**: проверяют только, что launcher-код
    //! (сгенерированный `#[cube(launch)]`) типизирован корректно.
    //!
    //! Смысл: до порта на 0.11.4 этот файл не собирался вовсе, а `LaunchArg`
    //! проверяется только на сигнатуре `launch` — поэтому тип указателя на
    //! функцию запуска и есть проверка контракта. Реальная численная сверка
    //! (`si-cli verify-math`) требует GPU и в `cargo test` не входит.

    use super::*;

    /// Runtime-параметр тензора в launcher'е 0.11.4.
    type TensorRt = <Tensor<f32> as LaunchArg>::RuntimeArg;

    /// `recurrent_step`: 6 входов (`q,k,u,wv,g,state`) и 2 выхода (`next,out`),
    /// плюс две длины. `state` — только чтение, `next` — отдельный буфер
    /// (см. документацию ядра: иначе гонка «столбец против записи»).
    #[test]
    fn recurrent_step_launcher_signature() {
        #[allow(clippy::type_complexity)]
        let _: fn(
            &Client,
            CubeCount,
            CubeDim,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            u32,
            u32,
        ) = recurrent_step::launch::<f32>;
    }

    /// `chunk_kkt`: 3 входа + 1 выход + `c`, `dk`.
    #[test]
    fn chunk_kkt_launcher_signature() {
        #[allow(clippy::type_complexity)]
        let _: fn(
            &Client,
            CubeCount,
            CubeDim,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            u32,
            u32,
        ) = chunk_kkt::launch::<f32>;
    }

    /// `solve_tril`: `a`, `t` + длина столбца `c`.
    #[test]
    fn solve_tril_launcher_signature() {
        let _: fn(&Client, CubeCount, CubeDim, TensorRt, TensorRt, u32) = solve_tril::launch::<f32>;
    }

    /// `chunk_state_step`: 5 входов (`kt,w,u,state,decay_last`) + `next` + три длины.
    #[test]
    fn chunk_state_step_launcher_signature() {
        #[allow(clippy::type_complexity)]
        let _: fn(
            &Client,
            CubeCount,
            CubeDim,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            TensorRt,
            u32,
            u32,
            u32,
        ) = chunk_state_step::launch::<f32>;
    }

    /// Все четыре ядра должны быть запускаемы и с `f32`, и с `f64`
    /// (тип состояния фиксирован реестром `plan::KERNELS` = `F32`, но
    /// generic-контракт ядра от этого не зависит).
    #[test]
    fn launchers_are_generic_over_float() {
        let _ = recurrent_step::launch::<f64>;
        let _ = chunk_kkt::launch::<f64>;
        let _ = solve_tril::launch::<f64>;
        let _ = chunk_state_step::launch::<f64>;
    }
}
