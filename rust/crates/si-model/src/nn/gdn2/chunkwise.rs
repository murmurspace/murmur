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
//! ## Как считается `(I + N)⁻¹` — прямой подстановкой
//!
//! `T = (I + N)⁻¹` считается **прямой подстановкой по строкам** (не степенным
//! рядом), а `W = T ũ` и `U = T V` — обычными матмулами по готовой `T`:
//!
//! ```text
//! X_0 = B_0,      X_k = B_k − Σ_{j < k} N[k, j] · X_j     (B = I для T)
//! ```
//!
//! Накопление — **f64 на устройстве**, на выход пишется f32 (state GDN-2
//! всегда f32, `CORE` §2.2).
//!
//! ## Почему блочная подстановка (умолчание)
//!
//! Строка за строкой — это `C − 1 = 63` последовательных `slice_assign` по
//! всему тензору `[B, H, C, ·]`: точно, но медленно. Замер на боевой
//! конфигурации (RTX 4060 Ti, seq 512, micro_batch 4, `Recompute::EveryIteration`,
//! `si bench --recompute every-iteration`), токенов/с:
//!
//! | путь | ток/с | точность `rel(T)` | `|T|` |
//! |---|---|---|---|
//! | ряд `Σ(−N)^l`, f32 (TF32) | 2152 | **6.4e0** | 10.3 вместо 1.0 |
//! | ряд `Σ(−N)^l`, f64 | 246 | 3.0e-8 | 1.000 |
//! | построчная подстановка | 908 | 7e-8 | 1.000 |
//! | **блочная подстановка (16×16)** | **1842** | 6e-8 | 1.000 |
//!
//! Видно, что «f64-ряд» (гипотеза «точность подстановки за цену ряда») **не
//! работает**: FP64 на потребительской карте идёт мимо tensor core, и путь
//! оказывается в 8.7 раза медленнее f32-ряда. Работает блочная подстановка:
//! диагональные блоки 16×16 решаются подстановкой **одним проходом на все
//! блоки** (`bs − 1 = 15` шагов вместо 63), вне диагонали —
//! `T_ij = −D_i Σ_{l=j}^{i−1} N_il T_lj` обычными матмулами. Усиления нет
//! (коэффициенты — элементы `N`, а не степени `(−N)^l`), поэтому `|T|`
//! остаётся порядка `1`, как у построчной подстановки.
//!
//! В `forward` правая часть `[ũ | V]` решается **напрямую**
//! ([`solve_unit_lower_multi`], `blocked_solve_multi`): тензор `T` размера
//! `C × C` не материализуется вовсе. Это и дешевле по операциям, и легче по
//! памяти (пик 1298 MiB из 8188 против 1556 у ряда).
//!
//! Так сделано потому, что считать `T` степенным рядом `Σ_{l<C} (−N)^l` на
//! f32-тензорах нельзя:
//!
//! * `cubek-matmul 0.3.1`
//!   (`src/multi_level/definition/blueprint.rs::adjust_dtypes`) для f32-входов
//!   **сам** подменяет тип стадии/регистров на TF32 (переключателя нет;
//!   `NVIDIA_TF32_OVERRIDE=0` не действует — это JIT-ядра cubecl, а не cuBLAS);
//! * ряд усиливает слагаемые до `|N|^l` (на плотной `N` — `1e4…1e5`), поэтому
//!   относительная ошибка `5e-4` превращалась в `|T| ≈ 11.7` вместо `1.000`
//!   (эталон f64 `si-core`), а выход блока — в `4.7e11` вместо `8.4`;
//! * в подстановке коэффициенты — сами элементы `N` (порядка единиц), и
//!   `max|X|` не превосходит решения: усиливать нечего (проверено тестом
//!   `tf32_emulation_breaks_series_not_substitution`).
//!
//! Переключатель `SI_GDN2_SOLVE` (`series` | `series64` | `row`, иначе
//! блочная) нужен только для сравнения «до/после» в пробнике; в обучении
//! используется умолчание.
//!
//! ## Численная оговорка
//!
//! Абсолютные множители `e^{±σ}` переполняются при сильном суммарном decay.
//! Поэтому: (а) `g` **мягко** ограничивается в `[decay_min, decay_max]` в слое
//! (`super::soft_clamp`: значение на границе, но градиент живой; инвариант
//! `chunk_size · |decay_min| ≤ 80` проверяется в `Gdn2Config::validate`),
//! (б) на длинных последовательностях используется под-чанковая нормировка
//! (`sin_core::math::chunk::SubChunkScale`), (в) state всегда f32.

use burn::prelude::*;
use burn::tensor::DType;
use std::sync::OnceLock;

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

/// Какой путь решения треугольной системы использовать.
///
/// [`SolveMode::Blocked`] — **умолчание**: блочная подстановка (диагональные
/// блоки 16 × 16 одним проходом, вне диагонали — матмулы). Усиления нет:
/// коэффициенты — элементы `N` (порядка единиц), а не степени `(−N)^l`.
/// [`SolveMode::Substitution`] — та же математика построчно; устойчиво, но
/// в 2 раза медленнее блочной (63 последовательных `slice_assign`).
/// [`SolveMode::SeriesF64`] — ряд с накоплением в f64: точен (3e-8), но FP64
/// на потребительской карте идёт мимо tensor core (246 ток/с).
/// [`SolveMode::Series`] — прежнее поведение (тензорный степенной ряд
/// `Σ(−N)^l` на f32), **только для диагностики** (`SI_GDN2_SOLVE=series`):
/// при TF32-матмуле ряд усиливает ошибку на 1e4–1e5 (`|T| ≈ 11.7` вместо
/// `1.000`) и даёт нефинитный loss — это и была причина ночных `NaN`.
///
/// Числа и таблица замеров — в шапке модуля.
///
/// Значение читается один раз на процесс ([`OnceLock`]) — в горячем пути нет
/// ни `getenv`, ни ветвления по строке.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SolveMode {
    /// Прямая подстановка по строкам (устойчиво).
    Substitution,
    /// Блочная подстановка: под-блоки 16 × 16 решаются подстановкой, вне
    /// диагонали — матричными произведениями (`O(C/16)` последовательных шагов
    /// вместо `O(C)`).
    Blocked,
    /// Нильпотентная сумма `Σ_{l<C} (−N)^l` с накоплением в **f64**.
    SeriesF64,
    /// Нильпотентная сумма в f32 (прежнее поведение, только диагностика).
    Series,
}

/// Текущий режим решения.
///
/// * `SI_GDN2_SOLVE=series` — прежний ряд в f32 (диагностический откат «как
///   было»: воспроизводит ночные `NaN` и усиление `|T|` на 1e4–1e5);
/// * `SI_GDN2_SOLVE=series64` — тот же ряд, но матмулы и накопление в f64
///   (точен, но на потребительской карте в 8.7 раза медленнее f32-ряда: FP64
///   идёт мимо tensor core — замерено, 246 ток/с против 2152);
/// * `SI_GDN2_SOLVE=row` — подстановка строка за строкой (устойчиво, но
///   `C − 1` последовательных `slice_assign` по всему тензору: 908 ток/с);
/// * всё остальное (в том числе пустая переменная) — **блочная подстановка**
///   (устойчиво и дёшево: те же числа, что у подстановки, 1842 ток/с).
fn solve_mode() -> SolveMode {
    static MODE: OnceLock<SolveMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("SI_GDN2_SOLVE").as_deref() {
        Ok("series") => SolveMode::Series,
        Ok("series64") => SolveMode::SeriesF64,
        Ok("row") | Ok("substitution") => SolveMode::Substitution,
        _ => SolveMode::Blocked,
    })
}

/// Диагностика магнитуд треугольного solve-а (`SI_GDN2_STATS=1`).
///
/// Каждое наблюдение — синхронизация с устройством (`into_scalar`), поэтому в
/// обучающем шаге она запрещена: сбор включается переменной окружения и
/// читается один раз на процесс. Нужна пробнику
/// (`si-cli/examples/gdn2_window_probe.rs`), чтобы «до/после» на реальных
/// весах было видно числами `max|N|` / `max|T|` (или `max|X|`).
pub mod stats {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    /// `max|N|` — максимум модуля входа solve-а (KKT-матрицы `A`, `j < i`).
    static MAX_N: AtomicU32 = AtomicU32::new(0);
    /// `max|T|` (путь степенного ряда) либо `max|X|` (подстановка).
    static MAX_SOLVE: AtomicU32 = AtomicU32::new(0);
    /// Сколько раз solve вызван (для контекста: чанков × голов).
    static CALLS: AtomicU64 = AtomicU64::new(0);

    /// Включён ли сбор (`SI_GDN2_STATS=1`).
    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("SI_GDN2_STATS").as_deref() == Ok("1"))
    }

    /// Учесть наблюдение. Значения обязаны быть неотрицательными: у
    /// неотрицательных `f32` порядок битов совпадает с порядком значений,
    /// поэтому максимум берётся атомарно без блокировок.
    pub(crate) fn observe(n_max: f32, solve_max: f32) {
        if n_max.is_finite() && n_max >= 0.0 {
            MAX_N.fetch_max(n_max.to_bits(), Ordering::Relaxed);
        }
        if solve_max.is_finite() && solve_max >= 0.0 {
            MAX_SOLVE.fetch_max(solve_max.to_bits(), Ordering::Relaxed);
        }
        CALLS.fetch_add(1, Ordering::Relaxed);
    }

    /// Снять накопленные максимумы и число наблюдений: `(max|N|, max|solve|, calls)`.
    ///
    /// Счётчики обнуляются, поэтому пробник может мерить каждое окно отдельно.
    pub fn take() -> (f32, f32, u64) {
        let n = f32::from_bits(MAX_N.swap(0, Ordering::Relaxed));
        let s = f32::from_bits(MAX_SOLVE.swap(0, Ordering::Relaxed));
        let c = CALLS.swap(0, Ordering::Relaxed);
        (n, s, c)
    }
}

/// `max|t|` по всем элементам тензора (диагностика, синхронизация с устройством).
fn max_abs_of(t: Tensor<4>) -> f32 {
    t.cast(DType::F32).abs().max().into_scalar::<f32>()
}

/// Треугольный solve `T = (I + N)^{-1}` для строго нижнетреугольной `N`.
///
/// `n` — `[B, H, C, C]`. Возвращает `[B, H, C, C]`.
///
/// Реализация — [`solve_unit_lower_multi`] с единичной правой частью, то есть
/// **прямая подстановка** `T = (I + N)^{-1}` (см. модульную справку о том,
/// почему степенной ряд на f32-тензорах неустойчив). Математика ровно та же,
/// что у доказанного тождества `Warmup.nil_geom_inv` / `Chunk.chunkT`.
///
/// С фичей `fused` тело заменяется на `crate::ops::solve_tril` — f64-эталон
/// `si_kernels::solve_tril_f64` (сертифицирован как `SolveTril.blockSolve_eq_chunkT`).
/// Математика та же, совпадение путей проверяется тестом `ops`.
pub fn solve_unit_lower(n: Tensor<4>) -> Tensor<4> {
    #[cfg(feature = "fused")]
    {
        crate::ops::solve_tril(n)
    }

    #[cfg(not(feature = "fused"))]
    {
        match solve_mode() {
            // `unit_lower_inverse_substitution` собирает статистику сам.
            SolveMode::Substitution => unit_lower_inverse_substitution(n),
            // Блочная подстановка: статистику собираем здесь и по **полной**
            // `N`, а не по диагональным блокам — иначе `max|N|` в пробнике
            // занижался бы и «до/после» было бы несравнимо.
            SolveMode::Blocked => {
                let t = unit_lower_inverse_blocked(n.clone());
                if stats::enabled() {
                    stats::observe(max_abs_of(n), max_abs_of(t.clone()));
                }
                t
            }
            // Диагностический ряд в f32: раньше `stats::observe` здесь не
            // вызывался, поэтому `SI_GDN2_STATS=1` на реальном forward печатал
            // нули («вызовов 0») — инцидент с NaN снова расследовался бы
            // вслепую.
            SolveMode::Series => {
                let t = solve_unit_lower_series(n.clone());
                if stats::enabled() {
                    stats::observe(max_abs_of(n), max_abs_of(t.clone()));
                }
                t
            }
            // Тот же ряд, но матмулы в f64 (TF32 не включается).
            SolveMode::SeriesF64 => {
                let t = crate::ops::solve_tril_series_f64(n.clone());
                if stats::enabled() {
                    stats::observe(max_abs_of(n), max_abs_of(t.clone()));
                }
                t
            }
        }
    }
}

/// Решить `(I + N) X = B` прямой подстановкой по строкам.
///
/// * `n` — `[B, H, C, C]`, строго нижнетреугольная (наддиагональная часть не
///   читается вовсе: для строки `k` берутся только `j < k`);
/// * `b` — `[B, H, C, m]` — правая часть. В chunked-пути это `[ũ | V]`, то есть
///   `W = T ũ` и `U = T V` за один проход.
///
/// Возвращает `[B, H, C, m]` в dtype правой части (f32 — жёсткое требование
/// к state GDN-2). Внутри считается **f64**: `cubek-matmul` подменяет тип на
/// TF32 только для f32/flex32-входов, поэтому f64-путь идёт в IEEE и ошибка
/// не усиливается. Сама подстановка — `X_0 = B_0`,
/// `X_k = B_k − Σ_{j < k} N[k, j] X_j`; коэффициенты — элементы `N`, а не
/// степени `(−N)^l`, поэтому `max|X|` остаётся порядка `|B|`.
///
/// Формы и dtype результата — те же, что у `solve_unit_lower(·).matmul(b)`.
pub fn solve_unit_lower_multi(n: Tensor<4>, b: Tensor<4>) -> Tensor<4> {
    let [nb, nh, c, c2] = n.dims();
    let [bb, bh, rows, _cols] = b.dims();
    assert_eq!(c, c2, "solve_unit_lower_multi: matrix must be square");
    assert_eq!(
        (nb, nh, c),
        (bb, bh, rows),
        "solve_unit_lower_multi: правая часть должна быть [B, H, C, m]"
    );

    // Диагностика магнитуд (`SI_GDN2_STATS=1`): в горячем пути выключена.
    let watched = stats::enabled();

    // Прежний путь: `T` рядом в f32, затем `T · B`.
    if solve_mode() == SolveMode::Series {
        let t = solve_unit_lower_series(n);
        if watched {
            stats::observe(max_abs_of(t.clone()), max_abs_of(t.clone()));
        }
        return t.matmul(b);
    }

    // Тот же ряд, но в f64 — точность подстановки при стоимости ряда.
    if solve_mode() == SolveMode::SeriesF64 {
        let t = crate::ops::solve_tril_series_f64(n);
        if watched {
            stats::observe(max_abs_of(t.clone()), max_abs_of(t.clone()));
        }
        return t.matmul(b);
    }

    // Блочная подстановка прямо по правой части: `T` не материализуется.
    if solve_mode() == SolveMode::Blocked {
        let c = n.dims()[2];
        let x = blocked_solve_multi(n.clone(), b, sub_block_size(c));
        if watched {
            stats::observe(max_abs_of(n), max_abs_of(x.clone()));
        }
        return x;
    }

    #[cfg(feature = "fused")]
    {
        let t = crate::ops::solve_tril(n);
        if watched {
            stats::observe(max_abs_of(t.clone()), max_abs_of(t.clone()));
        }
        t.matmul(b)
    }

    #[cfg(not(feature = "fused"))]
    {
        solve_unit_lower_multi_substitution(n, b)
    }
}

/// Прямая подстановка `X = (I + N)^{-1} B` (устойчивый путь).
///
/// Отдельная функция (а не тело [`solve_unit_lower_multi`]), чтобы тесты
/// проверяли именно её, не завися от переменной окружения.
#[cfg(not(feature = "fused"))]
fn solve_unit_lower_multi_substitution(n: Tensor<4>, b: Tensor<4>) -> Tensor<4> {
    solve_unit_lower_multi_substitution_inner(n, b, true)
}

/// [`solve_unit_lower_multi_substitution`] с управляемым наблюдением.
///
/// `observe = false` нужен блочному пути: он решает подстановкой только
/// **диагональные блоки**, а статистику по полной `N` собирает сам. Без этого
/// флага `SI_GDN2_STATS=1` считал двойные вызовы (256 вместо 128 на батч) и
/// подменял `max|N|` максимумом по диагональным блокам, то есть занижал его —
/// «до/после» становилось несравнимым.
#[cfg(not(feature = "fused"))]
fn solve_unit_lower_multi_substitution_inner(
    n: Tensor<4>,
    b: Tensor<4>,
    observe: bool,
) -> Tensor<4> {
    let [nb, nh, c, c2] = n.dims();
    let [_, _, rows, cols] = b.dims();
    assert_eq!(c, c2, "solve_unit_lower_multi: matrix must be square");
    assert_eq!((nb, nh, c), (b.dims()[0], b.dims()[1], rows));
    let watched = observe && stats::enabled();
    {
        // Решение хранится в f32 (state GDN-2 всегда f32), а скалярные
        // произведения строки накапливаются в f64: операнды поднимаются в f64
        // (`cast`), результат опускается обратно. Так и точность на уровне
        // f64-арифметики, и граф автодиффа весит вдвое меньше — иначе шаг не
        // влезает в 8 ГиБ видеопамяти (замерено пробником).
        let n64 = n.cast(DType::F64);
        let mut x = b;

        for k in 1..c {
            // Строка `k`: только `N[k, 0..k]` (строго нижняя часть).
            let n_row = n64.clone().narrow(2, k, 1).narrow(3, 0, k); // [B,H,1,k]
            let x_prev = x.clone().narrow(2, 0, k).cast(DType::F64); // [B,H,k,m]
            let corr = n_row.matmul(x_prev).cast(DType::F32); // [B,H,1,m]
            let done = x.clone().narrow(2, k, 1) - corr; // [B,H,1,m]
            x = x.slice_assign([0..nb, 0..nh, k..k + 1, 0..cols], done);
        }

        if watched {
            stats::observe(max_abs_of(n64), max_abs_of(x.clone()));
        }
        x
    }
}

/// Прежний путь: `T = Σ_{l<C} (−N)^l` тензорной суммой (f32).
///
/// Оставлен **только** для диагностического сравнения
/// (`SI_GDN2_SOLVE=series`) и как эталон в тестах: на реальных весах усиление
/// ряда при TF32-матмуле даёт `|T| ≈ 11.7` вместо `1.000` и `NaN` в лоссе.
fn solve_unit_lower_series(n: Tensor<4>) -> Tensor<4> {
    crate::ops::solve_tril_series(n)
}

/// `T = (I + N)^{-1}` прямой подстановкой (устойчивый путь) — правая часть
/// равна единичной матрице.
#[cfg(not(feature = "fused"))]
fn unit_lower_inverse_substitution(n: Tensor<4>) -> Tensor<4> {
    let [b, h, c, c2] = n.dims();
    assert_eq!(c, c2, "solve_unit_lower: matrix must be square");
    let identity = masks::diagonal(c, &n.device()).expand([b, h, c, c]).float();
    solve_unit_lower_multi_substitution(n, identity)
}

/// Размер под-блока для [`unit_lower_inverse_blocked`]: наибольший делитель `C`
/// из ряда `16, 8, 4, 2, 1`, не превосходящий `C`.
///
/// 16 — оптимум для боевой `C = 64`: четыре блока дают `k²/2 = 8` пар и всего
/// `15` последовательных шагов вместо `63`. При `C = 16` (и меньше) блочность
/// вырождается в обычную подстановку — так путь и проверяется на равенство.
fn sub_block_size(c: usize) -> usize {
    for bs in [16usize, 8, 4, 2, 1] {
        if bs <= c && c.is_multiple_of(bs) {
            return bs;
        }
    }
    1
}

/// Блочная подстановка: `T = (I + N)^{-1}` для блочно-треугольной структуры
/// `N` с блоками `bs × bs`.
///
/// ## Зачем
///
/// Подстановка строка за строкой точна, но делает `C − 1` последовательных
/// `slice_assign` **по всему** тензору `[B, H, C, C]`: на `C = 64` это 63
/// полных копии плюс 63 матмула размера `C²` — замерено 782 ток/с против 2129
/// у тензорного ряда, то есть в 2.7 раза медленнее при большей точности.
/// Ряд быстрый, но неустойчив при TF32. Нужно «точность подстановки за цену
/// ряда», и без FP64 (f64-ряд точен — 3e-8, — но на потребительской карте FP64
/// идёт мимо tensor core: 246 ток/с, в 8.6 раза медленнее f32-ряда).
///
/// ## Формула
///
/// `N` разбивается на блоки `N_ij` (`i > j`), диагональные `N_ii` строго
/// нижнетреугольные. Тогда `M = I + N` блочно-треугольна с единичными
/// диагональными блоками `I + N_ii`, и
///
/// ```text
/// T_ii = D_i = (I + N_ii)^{-1}                     (bs − 1 шагов, на всех блоках сразу)
/// T_ij = −D_i · Σ_{l=j}^{i−1} N_il · T_lj          (i > j, только матмулы)
/// ```
///
/// Это то же самое обращение (`SolveTril.blockSolve_eq_chunkT`), просто
/// последовательных шагов остаётся `bs − 1` вместо `C − 1`, и диагональные
/// блоки решаются **одним** проходом на `k · H` «голов».
///
/// ## Точность
///
/// Усиления нет: коэффициенты — элементы `N`, а не степени `(−N)^l`. Вне
/// диагонали стоят настоящие матричные произведения, поэтому относительная
/// ошибка остаётся на уровне арифметики матмула (TF32: ~1e-3), а `|T|` — того
/// же порядка, что `|(I+N)^{-1}|`, а не «на порядок больше», как у ряда.
#[cfg(not(feature = "fused"))]
fn unit_lower_inverse_blocked(n: Tensor<4>) -> Tensor<4> {
    let [_, _, c, c2] = n.dims();
    assert_eq!(c, c2, "solve_unit_lower: matrix must be square");
    unit_lower_inverse_blocked_k(n, sub_block_size(c))
}

/// [`unit_lower_inverse_blocked`] с явным размером блока (для тестов на
/// нескольких разбиениях одной и той же матрицы).
#[cfg(not(feature = "fused"))]
// Индексы `i`/`j`/`l` используются и для сравнений (j > i), и для двумерного
// доступа `done[l][j]`, поэтому range-циклы здесь осмысленны.
#[allow(clippy::needless_range_loop)]
fn unit_lower_inverse_blocked_k(n: Tensor<4>, bs: usize) -> Tensor<4> {
    let [nb, nh, c, c2] = n.dims();
    assert_eq!(c, c2, "unit_lower_inverse_blocked: matrix must be square");
    let (d_stack, k) = blocked_diag_inverses(n.clone(), bs);
    let device = n.device();

    // `D_i` — i-й диагональный блок обратной, `[B, H, bs, bs]`.
    let d = |i: usize| d_stack.clone().narrow(1, i * nh, nh);
    // `N_ij` — блок матрицы `N`.
    let n_blk = |i: usize, j: usize| n.clone().narrow(2, i * bs, bs).narrow(3, j * bs, bs);

    let zeros = Tensor::zeros([nb, nh, bs, bs], (&device, DType::F32));

    // 2. Блоки `T_ij`. Порядок важен: `T_ij` нужен `T_lj` только при `l < i`,
    //    поэтому внешний цикл по `i` монотонно возрастает.
    let mut done: Vec<Vec<Tensor<4>>> = Vec::with_capacity(k);
    let mut rows: Vec<Tensor<4>> = Vec::with_capacity(k);
    for i in 0..k {
        let mut row: Vec<Tensor<4>> = Vec::with_capacity(k);
        for j in 0..k {
            if j > i {
                // Над диагональю `(I + N)^{-1}` не ноль, но там нули в самой
                // `N`, а верхний треугольник `T` задаётся нижним: `T_ij = 0`
                // при `j > i` — это и есть блочно-нижнетреугольная структура.
                row.push(zeros.clone());
                continue;
            }
            if j == i {
                row.push(d(i));
                continue;
            }
            let mut acc: Option<Tensor<4>> = None;
            for l in j..i {
                let term = n_blk(i, l).matmul(done[l][j].clone());
                acc = Some(match acc {
                    None => term,
                    Some(a) => a + term,
                });
            }
            let acc = acc.expect("j < i ⇒ сумма непуста");
            row.push(d(i).matmul(acc).neg());
        }
        done.push(row.clone());
        rows.push(if k == 1 {
            row.into_iter().next().expect("k = 1")
        } else {
            Tensor::cat(row, 3)
        });
    }

    if k == 1 {
        rows.into_iter().next().expect("k = 1")
    } else {
        Tensor::cat(rows, 2)
    }
}

/// Диагональные блоки обратной `(I + N_ii)^{-1}`, сложенные по оси голов.
///
/// Возвращает `([B, k·H, bs, bs], k)`: `i`-й блок занимает головы
/// `[i·H, (i+1)·H)`. Одна подстановка обслуживает все `k` диагональных блоков
/// сразу, поэтому последовательных шагов `bs − 1`, а не `k · (bs − 1)`.
///
/// # Panics
///
/// Если `bs` не делит `C` или последние две оси не квадратны.
#[cfg(not(feature = "fused"))]
fn blocked_diag_inverses(n: Tensor<4>, bs: usize) -> (Tensor<4>, usize) {
    let [nb, nh, c, c2] = n.dims();
    assert_eq!(
        c, c2,
        "blocked_diag_inverses: матрица должна быть квадратной"
    );
    assert!(
        bs > 0 && c % bs == 0,
        "blocked_diag_inverses: блок {bs} не делит C = {c}"
    );
    let k = c / bs;
    let device = n.device();

    // Диагональные блоки `N_ii`, сложенные по оси голов: `[B, k·H, bs, bs]`.
    let diag_blocks: Vec<Tensor<4>> = (0..k)
        .map(|i| n.clone().narrow(2, i * bs, bs).narrow(3, i * bs, bs))
        .collect();
    let diag = if k == 1 {
        diag_blocks.into_iter().next().expect("k ≥ 1")
    } else {
        Tensor::cat(diag_blocks, 1)
    };

    let identity = masks::diagonal(bs, &device)
        .expand([nb, k * nh, bs, bs])
        .float();
    // `observe = false`: статистику собирает вызывающий по полной `N`.
    (
        solve_unit_lower_multi_substitution_inner(diag, identity, false),
        k,
    )
}

/// Блочное решение `(I + N) X = B` **прямо по правой части**, без построения
/// `T = (I + N)^{-1}`.
///
/// ```text
/// X_i = D_i · (B_i − Σ_{j < i} N_ij · X_j),   D_i = (I + N_ii)^{-1}
/// ```
///
/// Ответ тот же, что `T · B`, но тензор `C × C` не материализуется: `bs − 1`
/// шагов подстановки на все диагональные блоки сразу плюс `k` шагов слияния.
/// Для боевого `C = 64` / `bs = 16` это `15 + 4` шагов вместо `63` у построчной
/// подстановки и меньше операций, чем у блочной формы с материализацией `T`.
#[cfg(not(feature = "fused"))]
fn blocked_solve_multi(n: Tensor<4>, b: Tensor<4>, bs: usize) -> Tensor<4> {
    let [nb, nh, c, c2] = n.dims();
    assert_eq!(c, c2, "blocked_solve_multi: матрица должна быть квадратной");
    let [bb, bh, rows, m] = b.dims();
    assert_eq!(
        (nb, nh, c),
        (bb, bh, rows),
        "blocked_solve_multi: правая часть должна быть [B, H, C, m]"
    );
    let (d_stack, k) = blocked_diag_inverses(n.clone(), bs);

    let mut x = b;
    for i in 0..k {
        // `B_i − Σ_{j<i} N_ij X_j`
        let mut rhs = x.clone().narrow(2, i * bs, bs);
        if i > 0 {
            let n_row = n.clone().narrow(2, i * bs, bs).narrow(3, 0, i * bs);
            let x_prev = x.clone().narrow(2, 0, i * bs);
            rhs = rhs - n_row.matmul(x_prev);
        }
        // `X_i = D_i · rhs`
        let d_i = d_stack.clone().narrow(1, i * nh, nh);
        let xi = d_i.matmul(rhs);
        x = x.slice_assign([0..nb, 0..nh, i * bs..i * bs + bs, 0..m], xi);
    }
    x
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
    // D7: state GDN-2 всегда f32 (`DeviceSettings` не должен влиять, `CORE` §2.2).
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

        // T = (I + N)^{-1} — прямой подстановкой (f64-накопление): см.
        // `solve_unit_lower` и модульную справку. Решаем сразу правую часть
        // `[ũ | V]` за один проход (`solve_unit_lower_multi`): тогда `T` размера
        // `C × C` не материализуется вовсе — и по памяти, и по числу операций
        // это дешевле, чем `T`, а затем два матмула `T ũ` и `T V`.
        let rhs = Tensor::cat(vec![ut, vc], 3); // [B, H, C, dK + dV]
        let xu = solve_unit_lower_multi(n_mat, rhs);
        // W = T ũ, U = T V
        let w_mat = xu.clone().narrow(3, 0, dk);
        let u_mat = xu.narrow(3, dk, dv);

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
    use si_core::math::{
        Matrix, forward_substitution, nilpotent_inverse, unit_lower_inverse_forward,
    };

    /// Детерминированный ГПСЧ (LCG) → `[0, 1)`.
    fn next_unit(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Строго нижнетреугольная `C × C` (row-major), элементы `U(−s, s)`.
    fn strict_lower(c: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed;
        let mut data = vec![0.0f32; c * c];
        for i in 0..c {
            for j in 0..i {
                data[i * c + j] = ((2.0 * next_unit(&mut state) - 1.0) * f64::from(scale)) as f32;
            }
        }
        data
    }

    /// Правая часть `C × m` (row-major), элементы `U(−1, 1)`.
    fn rhs(c: usize, m: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut data = Vec::with_capacity(c * m);
        for _ in 0..c * m {
            data.push((2.0 * next_unit(&mut state) - 1.0) as f32);
        }
        data
    }

    fn as_f64_matrix(data: &[f32], rows: usize, cols: usize) -> Matrix {
        Matrix::from_vec(
            rows,
            cols,
            data.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>(),
        )
        .expect("форма матрицы")
    }

    fn vec_of(t: Tensor<4>) -> Vec<f32> {
        t.to_data().try_into_vec_as::<f32>().expect("f32")
    }

    fn max_abs(v: &[f32]) -> f32 {
        v.iter().fold(0.0f32, |a, x| a.max(x.abs()))
    }

    /// Максимум `|got − want|`, нормированный на `max|want|` — «максимальная
    /// относительная ошибка решения».
    fn rel_err(got: &[f32], want: &Matrix) -> f32 {
        assert_eq!(got.len(), want.as_slice().len(), "длины несравнимы");
        let scale = want.max_abs().max(f64::MIN_POSITIVE) as f32;
        let d = got.iter().zip(want.as_slice()).fold(0.0f32, |acc, (g, w)| {
            acc.max((f64::from(*g) - w).abs() as f32)
        });
        d / scale
    }

    /// Округление до TF32 (10 бит мантиссы) — как это делает tensor core.
    ///
    /// Нужно, чтобы воспроизвести ночное расхождение на CPU: `cubek-matmul`
    /// для f32-входов сам подменяет тип стадии/регистров на TF32
    /// (`multi_level/definition/blueprint.rs::adjust_dtypes`).
    fn tf32(x: f32) -> f32 {
        f32::from_bits((x.to_bits() + 0x1000) & 0xFFFF_E000)
    }

    /// `T = Σ_{l<C} (−N)^l` в f32 с накоплением f64 (эмуляция тензорного ряда).
    /// `emulate_tf32` округляет операнды матмула до TF32.
    fn series_t(n: &[f32], c: usize, emulate_tf32: bool) -> Vec<f32> {
        let rd = |x: f32| if emulate_tf32 { tf32(x) } else { x };
        let mut term = vec![0.0f32; c * c];
        let mut acc = vec![0.0f32; c * c];
        for i in 0..c {
            term[i * c + i] = 1.0;
            acc[i * c + i] = 1.0;
        }
        for _ in 1..c {
            let mut next = vec![0.0f32; c * c];
            for i in 0..c {
                for j in 0..c {
                    let mut s = 0.0f64;
                    for k in 0..c {
                        let a = term[i * c + k];
                        let bb = -n[k * c + j];
                        if a == 0.0 || bb == 0.0 {
                            continue;
                        }
                        s += f64::from(rd(a)) * f64::from(rd(bb));
                    }
                    next[i * c + j] = s as f32;
                }
            }
            term = next;
            for (a, t) in acc.iter_mut().zip(term.iter()) {
                *a += *t;
            }
        }
        acc
    }

    /// `X = (I + N)^{-1} B` прямой подстановкой в f32 (эмуляция тензорного
    /// пути); `emulate_tf32` округляет операнды «матмула» строки.
    fn substitution_x(n: &[f32], b: &[f32], c: usize, m: usize, emulate_tf32: bool) -> Vec<f32> {
        let rd = |x: f32| if emulate_tf32 { tf32(x) } else { x };
        let mut x = b.to_vec();
        for k in 1..c {
            for col in 0..m {
                let mut s = f64::from(x[k * m + col]);
                for j in 0..k {
                    s -= f64::from(rd(n[k * c + j])) * f64::from(rd(x[j * m + col]));
                }
                x[k * m + col] = s as f32;
            }
        }
        x
    }

    /// `T · B` в f32 (продолжение пути серии: `W = T ũ`, `U = T V`).
    fn matmul_rhs(t: &[f32], b: &[f32], c: usize, m: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; c * m];
        for i in 0..c {
            for col in 0..m {
                let mut s = 0.0f64;
                for j in 0..c {
                    s += f64::from(t[i * c + j]) * f64::from(b[j * m + col]);
                }
                out[i * m + col] = s as f32;
            }
        }
        out
    }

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
        let t = unit_lower_inverse_substitution(n.clone());
        let eye = masks::diagonal(c, &device).expand([1, 1, c, c]).float();
        let prod = (n + eye).matmul(t);
        let diff = (prod - masks::diagonal(c, &device).expand([1, 1, c, c]).float())
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(diff < 1e-5, "max |(I+N)T − I| = {diff}");
    }

    /// Требование (а): подстановка (тензорный путь, f64-накопление) совпадает с
    /// f64-эталоном `si-core` на боевых размерах чанка. Порог `1e-5` — уровень
    /// представления `f32` (ошибка округления `C · u`), а не `1e1`, как было у
    /// степенного ряда при TF32.
    #[test]
    fn substitution_matches_f64_reference() {
        const TOL: f32 = 1e-5;
        let device = Device::flex();
        let m = 8usize;

        for (c, scale) in [(16usize, 0.3f32), (64, 0.1)] {
            let n_data = strict_lower(c, 0xC0FFEE, scale);
            let b_data = rhs(c, m, 0x9E3779B9);
            let n64 = as_f64_matrix(&n_data, c, c);
            let b64 = as_f64_matrix(&b_data, c, m);

            let n = Tensor::<4>::from_data(TensorData::new(n_data.clone(), [1, 1, c, c]), &device);
            let b = Tensor::<4>::from_data(TensorData::new(b_data.clone(), [1, 1, c, m]), &device);

            // T = (I+N)^{-1}
            let t_got = vec_of(unit_lower_inverse_substitution(n.clone()));
            let t_want = unit_lower_inverse_forward(&n64).expect("T эталон");
            let t_rel = rel_err(&t_got, &t_want);

            // X = (I+N)^{-1} B
            let x_got = vec_of(solve_unit_lower_multi_substitution(n.clone(), b));
            let x_want = forward_substitution(&n64, &b64).expect("X эталон");
            let x_rel = rel_err(&x_got, &x_want);

            // Для сравнения: тот же расчёт прежним путём (ряд в f32).
            let series = series_t(&n_data, c, false);
            let series_t_rel = rel_err(&series, &t_want);
            let series_x = matmul_rhs(&series, &b_data, c, m);
            let series_x_rel = rel_err(&series_x, &x_want);

            println!(
                "C={c} scale={scale}: подстановка rel(T)={t_rel:.3e} rel(X)={x_rel:.3e} | \
                 ряд(f32) rel(T)={series_t_rel:.3e} rel(X)={series_x_rel:.3e}"
            );

            assert!(t_rel <= TOL, "C={c}: rel(T) = {t_rel:e} > {TOL:e}");
            assert!(x_rel <= TOL, "C={c}: rel(X) = {x_rel:e} > {TOL:e}");
        }
    }

    /// Требование (б): на f32-входе `max|T|` и `max|X|` не раздуваются —
    /// подстановка не создаёт величин, которых нет в решении.
    #[test]
    fn substitution_magnitudes_are_bounded() {
        let device = Device::flex();
        let (c, m) = (64usize, 8usize);
        // Плотная, но хорошо обусловленная `N`.
        let n_data = strict_lower(c, 0x7E57, 0.05);
        let b_data = rhs(c, m, 0x1234);
        let b_max = max_abs(&b_data);

        let n = Tensor::<4>::from_data(TensorData::new(n_data, [1, 1, c, c]), &device);
        let b = Tensor::<4>::from_data(TensorData::new(b_data, [1, 1, c, m]), &device);

        let t = solve_unit_lower(n.clone());
        let x = solve_unit_lower_multi_substitution(n, b);
        let (t_max, x_max) = (vec_of(t), vec_of(x));

        // |T| для хорошо обусловленной N близко к единице.
        assert!(max_abs(&t_max) <= 10.0, "max|T| = {}", max_abs(&t_max));
        // |X| <= 10·|B| — требование к подстановке (усиления нет).
        assert!(
            max_abs(&x_max) <= 10.0 * b_max,
            "max|X| = {} > 10·max|B| = {}",
            max_abs(&x_max),
            10.0 * b_max
        );
        println!(
            "C=64: max|B|={b_max:.4} max|T|={:.4} max|X|={:.4} (≤ 10·max|B|)",
            max_abs(&t_max),
            max_abs(&x_max)
        );
    }

    /// Сквозная проверка на случайных входах с детерминированным сидом
    /// (никаких чекпоинтов): chunked-путь с прямой подстановкой остаётся
    /// конечным, а выход и state — ограниченными.
    ///
    /// `g` берётся из рабочего диапазона конфигурации
    /// (`decay_min = −0.5 … decay_max = 0`): при `chunk_size · |decay_min| > 88`
    /// переполняются уже абсолютные множители `e^{±σ}`, и это отдельное
    /// ограничение канонической формы (см. оговорку в шапке `si_core::math::chunk`).
    #[test]
    fn random_forward_stays_finite_and_bounded() {
        let device = Device::flex();
        let (nb, nh, seq, dk, dv, chunk) = (1usize, 2usize, 128usize, 64usize, 64usize, 64usize);
        let mut state = 0xA11CE_u64;

        let mut fill = |n: usize, scale: f64| -> Vec<f32> {
            (0..n)
                .map(|_| ((2.0 * next_unit(&mut state) - 1.0) * scale) as f32)
                .collect()
        };
        // q, k — нормированные (|q| ≈ 1), как в слое (`normalize_qk`).
        let norm = 1.0 / (dk as f64).sqrt();
        let q = fill(nb * nh * seq * dk, norm);
        let k = fill(nb * nh * seq * dk, norm);
        let u = fill(nb * nh * seq * dk, 1.0);
        let wv = fill(nb * nh * seq * dv, 1.0);
        let g: Vec<f32> = (0..nb * nh * seq)
            .map(|_| -(0.5 * next_unit(&mut state)) as f32)
            .collect();

        let mk = |data: Vec<f32>, shape: [usize; 4]| {
            Tensor::<4>::from_data(TensorData::new(data, shape), &device)
        };
        let g = Tensor::<3>::from_data(TensorData::new(g, [nb, nh, seq]), &device);

        let (out, st) = forward(
            mk(q, [nb, nh, seq, dk]),
            mk(k, [nb, nh, seq, dk]),
            mk(u, [nb, nh, seq, dk]),
            mk(wv, [nb, nh, seq, dv]),
            g,
            None,
            chunk,
        );

        assert!(
            out.clone().is_finite().all().into_scalar::<bool>(),
            "выход содержит нефинитные значения"
        );
        assert!(
            st.clone().is_finite().all().into_scalar::<bool>(),
            "state содержит нефинитные значения"
        );
        let out_max = out.abs().max().into_scalar::<f32>();
        let st_max = st.abs().max().into_scalar::<f32>();
        println!("случайные входы: max|out|={out_max:.4} max|state|={st_max:.4}");
        assert!(out_max < 1e3, "max|out| = {out_max}");
        assert!(st_max < 1e3, "max|state| = {st_max}");
    }

    /// Строго нижнетреугольная `C × C` с **неотрицательными** элементами
    /// `U(0, scale)`: так выглядит боевая KKT-матрица `A_ij = ũ_i · k̃_j`
    /// (знаки согласованы decay-структурой), и именно такой профиль даёт
    /// усиление ряда `Σ|N|^l`.
    fn strict_lower_positive(c: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed;
        let mut data = vec![0.0f32; c * c];
        for i in 0..c {
            for j in 0..i {
                data[i * c + j] = (next_unit(&mut state) * f64::from(scale)) as f32;
            }
        }
        data
    }

    /// Корневая причина ночных NaN, воспроизведённая на CPU: TF32-округление
    /// операндов матмула ломает именно **ряд** (`Σ(−N)^l`), а подстановку — нет.
    ///
    /// Числа этого теста — те же, что в отчёте: на «тяжёлой» (боевой по
    /// профилю) `N` точная `|T| = 1.000`, ряд на TF32 даёт `|T| ≈ 10.3`
    /// (относительная ошибка `≈ 10`, то есть 1000 %), а подстановка держит
    /// `rel(X) ≈ 5e-4` — уровень самой TF32-арифметики.
    #[test]
    fn tf32_emulation_breaks_series_not_substitution() {
        let (c, m) = (64usize, 8usize);

        for (label, n) in [
            // Лёгкий режим: оба пути живы (ряд тоже), подстановка не хуже.
            ("uniform 0.1", strict_lower(c, 0xC0FFEE, 0.1)),
            // Тяжёлый режим (боевой профиль): ряд уходит в мусор.
            ("positive 0.5", strict_lower_positive(c, 0x13B7, 0.5)),
        ] {
            let b = rhs(c, m, 0x9E3779B9);
            let n64 = as_f64_matrix(&n, c, c);
            let b64 = as_f64_matrix(&b, c, m);
            let t_ref = nilpotent_inverse(&n64).expect("T эталон");
            let x_ref = forward_substitution(&n64, &b64).expect("X эталон");

            // Путь «ряд»: T (TF32), затем T·B.
            let t_series = series_t(&n, c, true);
            let x_series = matmul_rhs(&t_series, &b, c, m);
            // Путь «подстановка» (худший случай: её матмул тоже на TF32).
            let x_subst = substitution_x(&n, &b, c, m, true);

            let rt = rel_err(&t_series, &t_ref);
            let rx_series = rel_err(&x_series, &x_ref);
            let rx_subst = rel_err(&x_subst, &x_ref);
            let t_exact = t_ref.max_abs() as f32;

            println!(
                "{label}: |T| эталон={t_exact:.4} |T| ряда={:.4} | rel(T) ряда={rt:.3e} \
                 rel(X) ряда={rx_series:.3e} | подстановка: rel(X)={rx_subst:.3e} \
                 max|X|={:.4} (эталон {:.4})",
                max_abs(&t_series),
                max_abs(&x_subst),
                x_ref.max_abs() as f32
            );

            // Подстановка на TF32 ошибается на уровне самой TF32-арифметики.
            assert!(
                rx_subst < 1e-3,
                "{label}: подстановка rel(X) = {rx_subst:e} ≥ 1e-3"
            );
        }

        // Отдельно — количественное сравнение на тяжёлом профиле.
        let n = strict_lower_positive(c, 0x13B7, 0.5);
        let b = rhs(c, m, 0x9E3779B9);
        let n64 = as_f64_matrix(&n, c, c);
        let b64 = as_f64_matrix(&b, c, m);
        let t_ref = nilpotent_inverse(&n64).expect("T эталон");
        let x_ref = forward_substitution(&n64, &b64).expect("X эталон");
        let t_series = series_t(&n, c, true);
        let x_series = matmul_rhs(&t_series, &b, c, m);
        let x_subst = substitution_x(&n, &b, c, m, true);

        let rt = rel_err(&t_series, &t_ref);
        let rx_series = rel_err(&x_series, &x_ref);
        let rx_subst = rel_err(&x_subst, &x_ref);

        // Точная |T| ≈ 1, у ряда — на порядок больше (это и есть усиление).
        assert!(
            (t_ref.max_abs() - 1.0).abs() < 0.05,
            "эталонная |T| = {} (ожидалось ≈ 1)",
            t_ref.max_abs()
        );
        assert!(rt > 1.0, "rel(T) ряда = {rt:e}: усиление не воспроизвелось");
        assert!(
            rx_subst * 100.0 < rx_series,
            "подстановка rel(X) = {rx_subst:e} не лучше ряда {rx_series:e} на 100×"
        );
    }

    /// Цель 1, главное утверждение: **ряд в f64 точен**. Тот же самый степенной
    /// ряд `Σ_{l<C} (−N)^l`, который в f32 на TF32-матмуле даёт `rel(T) ≈ 10`,
    /// при накоплении в f64 обязан попадать в `f64`-эталон `si-core`
    /// (`nilpotent_inverse`) с точностью представления, а не «примерно».
    ///
    /// Проверяется на том же тяжёлом профиле `N` (неотрицательные элементы
    /// `U(0, 0.5)`, боевой вид KKT-матрицы), где f32-ряд разваливается.
    #[test]
    fn series_f64_is_accurate_where_f32_series_is_not() {
        const TOL: f32 = 1e-5;
        let device = Device::flex();
        let c = 64usize;

        for (label, n_data) in [
            ("uniform 0.1", strict_lower(c, 0xC0FFEE, 0.1)),
            ("positive 0.5", strict_lower_positive(c, 0x13B7, 0.5)),
        ] {
            let n64_ref = as_f64_matrix(&n_data, c, c);
            let t_ref = nilpotent_inverse(&n64_ref).expect("T эталон");

            let n = Tensor::<4>::from_data(TensorData::new(n_data.clone(), [1, 1, c, c]), &device);
            let t_f64 = vec_of(crate::ops::solve_tril_series_f64(n));

            let rel = rel_err(&t_f64, &t_ref);
            // Для контраста — тот же ряд в f32 (то, что было в ночь).
            let t_f32 = series_t(&n_data, c, true);
            let rel32 = rel_err(&t_f32, &t_ref);

            println!(
                "{label}: rel(T) ряда f64 = {rel:.3e} | ряда f32+TF32 = {rel32:.3e} \
                 | |T| f64 = {:.4} (эталон {:.4})",
                max_abs(&t_f64),
                t_ref.max_abs() as f32
            );

            assert!(rel <= TOL, "{label}: ряд в f64 rel(T) = {rel:e} > {TOL:e}");
            // Диагональ — ровно единицы: структурное свойство `chunkT`.
            let diag_off = (0..c)
                .map(|i| (t_f64[i * c + i] - 1.0).abs())
                .fold(0.0f32, f32::max);
            assert!(diag_off < TOL, "{label}: |T_ii − 1| = {diag_off:e}");
        }
    }

    /// Блочная подстановка обязана совпадать с f64-эталоном **при любом**
    /// разбиении на блоки: `bs = C` — это вырожденный случай «одна
    /// подстановка», `bs` мельче — реально блочный путь с внедиагональными
    /// матмулами. Если формула `T_ij = −D_i Σ N_il T_lj` где-то неверна, число
    /// блоков это немедленно покажет.
    #[test]
    fn blocked_substitution_matches_reference_for_every_block_size() {
        const TOL: f32 = 1e-5;
        let device = Device::flex();
        let c = 64usize;

        for (label, n_data) in [
            ("uniform 0.1", strict_lower(c, 0xC0FFEE, 0.1)),
            ("positive 0.5", strict_lower_positive(c, 0x13B7, 0.5)),
        ] {
            let n64_ref = as_f64_matrix(&n_data, c, c);
            let t_ref = nilpotent_inverse(&n64_ref).expect("T эталон");
            let n = Tensor::<4>::from_data(TensorData::new(n_data, [1, 1, c, c]), &device);

            for bs in [64usize, 32, 16, 8, 4] {
                let t = vec_of(unit_lower_inverse_blocked_k(n.clone(), bs));
                let rel = rel_err(&t, &t_ref);
                assert!(rel <= TOL, "{label}: блок {bs}: rel(T) = {rel:e} > {TOL:e}");
            }
        }
    }

    /// Выбор размера блока: наибольший делитель из {16, 8, 4, 2, 1}.
    #[test]
    fn sub_block_size_picks_largest_divisor_up_to_16() {
        assert_eq!(sub_block_size(64), 16);
        assert_eq!(sub_block_size(32), 16);
        assert_eq!(sub_block_size(16), 16);
        assert_eq!(sub_block_size(8), 8);
        assert_eq!(sub_block_size(4), 4);
        assert_eq!(sub_block_size(12), 4);
        assert_eq!(sub_block_size(6), 2);
        assert_eq!(sub_block_size(1), 1);
    }
}
