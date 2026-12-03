//! # K1: `solve_tril` — блочный обратный ход `T = (I + N)⁻¹`
//!
//! ## Что это за операция
//!
//! В chunked-пути GDN-2 (`si_core::math::chunk`) на каждом чанке нужно
//! «решить» треугольную систему
//!
//! ```text
//! N    = tril(A, −1)                    строго нижнетреугольная часть KKT-матрицы
//! T    = (I + N)⁻¹ = Σ_{l < C} (−N)^l   нильпотентность: (I + N)(Σ (−N)^l) = I
//! ```
//!
//! Явной подстановки/обращения здесь нет: `N` нильпотентна (`N^C = 0` для
//! чанка размера `C`), поэтому «решение» — это сумма геометрической серии.
//! Отсюда имя операции: `solve_tril(A) = T`.
//!
//! ## Роль этого модуля
//!
//! Модуль — **эталонный адаптер без бэкенда**: срезы `f64` на входе и выходе,
//! внутри — прямой вызов `si_core::math::chunk` (никакой новой математики).
//! Он существует, чтобы
//!
//! * у быстрого пути (CubeCL-ядра, `si-model`) был один канонический вход
//!   `solve_tril` с контрактом точности, не зависящий от tensor-библиотеки;
//! * сверка ядра с эталоном не тянула в `si-kernels` зависимость от Burn:
//!   трейт `SiOps` и реализации на бэкендах (`Flex`, `CubeBackend`,
//!   `Autodiff`) живут в `si-model`, здесь — только числа.
//!
//! ## Сертификация
//!
//! Математика сертифицирована в Lean: **`SolveTril.blockSolve_eq_chunkT`**
//! (вспомогательные леммы — `Warmup.nil_geom_inv`, `Chunk.chunkT`). Теорема
//! утверждает равенство блочного обратного хода (блоки 16×16 по диагонали, как
//! в CUDA-ядре) и `chunkT` из спецификации, то есть блочная реализация обязана
//! давать **тот же** `T`, что и сумма серии выше.
//!
//! ## Численный контракт
//!
//! Эталон считает в `f64` и в фиксированном порядке
//! `term_{l+1} = term_l · (−N)`, `l = 1..C`. Ядра быстрого пути (`f32`) обязаны
//! попадать в допуск из [`crate::plan::KERNELS`] (`solve_tril`: `5e-3`);
//! расхождение с этим модулем на «безопасных» decay-режимах больше допуска —
//! ошибка ядра, а не «разная точность» (см. оговорку в
//! `si_core::math::chunk` про переполнение `e^{±σ}`).

use si_core::math::{Matrix, nilpotent_inverse, strict_lower};

/// `solve_tril N = T = (I + tril(N, −1))⁻¹` для `C × C` (row-major, `f64`).
///
/// * `n` — плоский row-major буфер `C · C` значений; это KKT-матрица чанка
///   `A_ij = ũ_i · k̃_j` (`j < i`) либо уже готовая `N`. Верхняя, наддиагональная
///   часть **игнорируется**: маска `tril(·, −1)` применяется внутри, поэтому
///   функция принимает и полную `A`, и строго нижнюю `N`;
/// * `c` — размер чанка `C` (порядок матрицы, он же порядок нильпотентности).
///
/// Возвращает `T` того же размера `C × C` row-major: нижнетреугольная
/// (включая диагональ) с единицами на диагонали. Это ровно `chunkT` из
/// спецификации — Lean: `SolveTril.blockSolve_eq_chunkT`.
///
/// # Паника
///
/// Паникует, если `n.len() != c · c` или если `si_core` вернул `Err`
/// (не-конечные значения и т.п.): эталон обязан считать на корректном входе,
/// а тихий `NaN` в сверке ядер скрыл бы ошибку раскладки.
///
/// # Пример
///
/// ```text
/// C = 2, N = [[0, 0], [a, 0]]  ⇒  T = (I + N)⁻¹ = [[1, 0], [−a, 1]]
/// ```
pub fn solve_tril_f64(n: &[f64], c: usize) -> Vec<f64> {
    assert_eq!(
        n.len(),
        c * c,
        "solve_tril: ожидается буфер C×C = {} значений (C = {c}), получено {}",
        c * c,
        n.len()
    );

    let a = Matrix::from_vec(c, c, n.to_vec())
        .unwrap_or_else(|e| panic!("solve_tril: входная матрица: {e}"));
    // `N = tril(A, −1)`, `T = Σ_{l < C} (−N)^l` — те же две функции `si_core`,
    // по которым сертифицирован `chunkT`; своей арифметики здесь нет.
    let strict = strict_lower(&a).unwrap_or_else(|e| panic!("solve_tril: strict_lower: {e}"));
    let t = nilpotent_inverse(&strict)
        .unwrap_or_else(|e| panic!("solve_tril: nilpotent_inverse: {e}"));
    t.as_slice().to_vec()
}

/// `X = (I + tril(N, −1))⁻¹ B` **прямой подстановкой** (f64), `C × m`.
///
/// Тот же оператор, что `solve_tril(N) · B`, но без построения `T`: сумма
/// геометрической серии накапливает промежуточные `|N|^l` (на плотной `N` —
/// до `1e4–1e5`), и в f32/TF32 ошибка `5e-4` давала `|T| ≈ 12` вместо `1`.
/// Подстановка считает сразу решение `X`, поэтому усиления в ней нет — это
/// путь быстрых ядер (`si-model::nn::gdn2::chunkwise`).
///
/// * `n` — плоский row-major буфер `C · C`; наддиагональная часть игнорируется
///   (маска `tril(·, −1)` внутри, как и у [`solve_tril_f64`]);
/// * `rhs` — плоский row-major `C · m` (в chunked-пути `[Ũ | V]`);
/// * `cols = m`.
///
/// Накопление — f64, запись результата — тоже f64: сужение до f32 делает
/// вызывающая сторона (state GDN-2 всегда f32).
///
/// # Паника
///
/// Если `n.len() != c · c` или `rhs.len() != c · cols`.
pub fn solve_unit_lower_rhs_f64(n: &[f64], rhs: &[f64], c: usize, cols: usize) -> Vec<f64> {
    assert_eq!(
        n.len(),
        c * c,
        "solve_unit_lower_rhs: ожидается буфер C×C = {} значений (C = {c}), получено {}",
        c * c,
        n.len()
    );
    assert_eq!(
        rhs.len(),
        c * cols,
        "solve_unit_lower_rhs: ожидается правая часть C×m = {} значений (C = {c}, m = {cols}), \
         получено {}",
        c * cols,
        rhs.len()
    );

    let a = Matrix::from_vec(c, c, n.to_vec())
        .unwrap_or_else(|e| panic!("solve_unit_lower_rhs: входная матрица: {e}"));
    let strict = strict_lower(&a)
        .unwrap_or_else(|e| panic!("solve_unit_lower_rhs: strict_lower: {e}"));
    let b = Matrix::from_vec(c, cols, rhs.to_vec())
        .unwrap_or_else(|e| panic!("solve_unit_lower_rhs: правая часть: {e}"));
    si_core::math::forward_substitution(&strict, &b)
        .unwrap_or_else(|e| panic!("solve_unit_lower_rhs: подстановка: {e}"))
        .as_slice()
        .to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Детерминированный ГПСЧ (LCG) — тесты без внешних зависимостей.
    fn next_unit(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // верхние 53 бита → [0, 1)
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Строго нижнетреугольная `C × C` (row-major) с ненулевой верхней частью:
    /// маска `tril(·, −1)` обязана её отбросить. `scale` подобран так, чтобы
    /// серия `Σ(−N)^l` затухала и в `f64` не было сокращения.
    fn strict_lower_input(c: usize, seed: u64, scale: f64) -> Vec<f64> {
        let mut state = seed;
        let mut data = Vec::with_capacity(c * c);
        // Заполняем всю матрицу: элементы `j >= i` — «мусор» над диагональю,
        // он должен быть проигнорирован маской `tril(·, −1)`.
        for _ in 0..c * c {
            data.push((2.0 * next_unit(&mut state) - 1.0) * scale);
        }
        data
    }

    /// Эталон напрямую из `si_core`, минуя обёртку.
    fn via_core(n: &[f64], c: usize) -> Matrix {
        let a = Matrix::from_vec(c, c, n.to_vec()).expect("квадратная матрица");
        nilpotent_inverse(&strict_lower(&a).expect("tril")).expect("T")
    }

    /// Независимая проверка: сумма серии `Σ_{l < C} (−N)^l` на примитивах
    /// `Matrix` (`scale`/`mul`/`add`), без `nilpotent_inverse`.
    fn via_series(n: &[f64], c: usize) -> Matrix {
        let a = Matrix::from_vec(c, c, n.to_vec()).expect("квадратная матрица");
        let strict = strict_lower(&a).expect("tril");
        let neg = strict.scale(-1.0);
        let mut term = Matrix::identity(c);
        let mut acc = Matrix::identity(c);
        for _ in 1..c {
            term = term.mul(&neg).expect("степень (−N)^l");
            acc = acc.add(&term).expect("слагаемое серии");
        }
        acc
    }

    fn max_abs_diff(x: &[f64], y: &[f64]) -> f64 {
        x.iter()
            .zip(y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    }

    /// K1: `solve_tril_f64` ≡ прямой `si_core` ≡ нильпотентная сумма.
    ///
    /// Три пути обязаны совпасть до `1e-12`: обёртка (то, чем сверяют ядра),
    /// эталонный `chunkT` и его определение серией. Совпадение заявлено
    /// в Lean как `SolveTril.blockSolve_eq_chunkT`; здесь оно проверяется
    /// численно на `C = 4` и `C = 64` (боевой размер чанка).
    #[test]
    fn solve_tril_matches_core_and_series() {
        const TOL: f64 = 1e-12;
        for (c, seed, scale) in [(4usize, 0x5EED_u64, 0.30f64), (64, 0xC0FFEE, 0.02)] {
            let n = strict_lower_input(c, seed, scale);

            let t_op = solve_tril_f64(&n, c);
            let t_core = via_core(&n, c);
            let t_series = via_series(&n, c);

            let d_core = max_abs_diff(&t_op, t_core.as_slice());
            let d_series = max_abs_diff(&t_op, t_series.as_slice());
            assert!(
                d_core <= TOL,
                "C={c}: max |solve_tril_f64 − si_core| = {d_core:e} > tol = {TOL:e}"
            );
            assert!(
                d_series <= TOL,
                "C={c}: max |solve_tril_f64 − Σ(−N)^l| = {d_series:e} > tol = {TOL:e}"
            );

            // Единицы на диагонали (структурное свойство `chunkT`), не f64-допуск.
            for i in 0..c {
                assert_eq!(t_op[i * c + i], 1.0, "C={c}: T[{i}][{i}] ≠ 1");
            }
        }
    }

    /// K1 (устойчивый путь): подстановка решает ту же систему, что `T · B`,
    /// но **не** строит `T`, поэтому не накапливает `|N|^l`.
    #[test]
    fn rhs_substitution_matches_t_times_b() {
        const TOL: f64 = 1e-12;
        for (c, seed, scale) in [(16usize, 0xBEEF_u64, 0.30f64), (64, 0xC0FFEE, 0.10)] {
            let n = strict_lower_input(c, seed, scale);
            let cols = 4usize;
            let mut state = seed ^ 0x5A5A;
            let rhs: Vec<f64> = (0..c * cols)
                .map(|_| 2.0 * next_unit(&mut state) - 1.0)
                .collect();

            let got = solve_unit_lower_rhs_f64(&n, &rhs, c, cols);

            // Эталон: `T · B` через сертифицированный `chunkT`.
            let b = Matrix::from_vec(c, cols, rhs.clone()).expect("C×m");
            let want = via_core(&n, c).mul(&b).expect("T·B");

            let d = max_abs_diff(&got, want.as_slice());
            assert!(
                d <= TOL,
                "C={c}: max |подстановка − T·B| = {d:e} > tol = {TOL:e}"
            );
        }
    }
}
