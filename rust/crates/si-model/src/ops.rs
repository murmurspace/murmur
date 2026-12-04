//! Мост `si-model` ↔ `si-kernels`: tensor-операции поверх эталонных f64-ядер.
//!
//! ## Зачем этот модуль
//!
//! Математика GDN-2 сертифицирована в Lean на `f64`-эталоне (`si_core`), а её
//! низкоуровневый адаптер — `si_kernels::solve_tril_f64`: срезы `f64` на входе
//! и выходе, никакой зависимости от tensor-библиотеки. Здесь живёт обратная
//! сторона моста: Burn-тензоры кладутся на CPU, считаются эталоном и
//! возвращаются обратно в тот же `Device`/`DType`.
//!
//! ```text
//! Tensor<4> ──to_data/convert::<f64>──▶ Vec<f64> ──si_kernels::solve_tril_f64──▶
//! ──TensorData::new/convert_dtype──▶ Tensor<4>  (тот же device и dtype)
//! ```
//!
//! ## Почему `fused`, а не «всегда»
//!
//! Круг «тензор → хост → тензор» стоит синхронизации с устройством, поэтому
//! путь включается фичей `fused` (по умолчанию выключена). По умолчанию
//! `si-model` считает `T` чистой тензорной нильпотентной суммой
//! ([`solve_tril_series`]) — эталонное поведение без пересылок.
//!
//! ## Статус `SiOps`
//!
//! В Burn 0.22 бэкенд больше не является generic-параметром тензора
//! (`Tensor<D, K>`, backend выбирается в рантайме через [`Device`]). Поэтому
//! «`impl<B: Backend> SiOps for B`» не типизируется: у метода нет ни `self`, ни
//! бэкенд-параметра, из которых выводился бы `Self`. Шаг 1 (этот модуль) —
//! **свободная функция** [`SiOps::solve_tril`] с проверенным путём значений;
//! трейт [`SiOps`] объявлен как интерфейс шага 2, когда появится настоящая
//! кастомная операция (launcher CubeCL с дескриптором устройства вместо
//! `Self`), и пока реализован единственным носителем [`CpuReference`].

use burn::prelude::*;
use burn::tensor::DType;

/// Операции, которые в быстром пути заменяются fused-ядрами (`si-kernels`).
///
/// Контракт: семантика **та же**, что у тензорного эталона
/// ([`solve_tril_series`]) — расхождение всегда баг реализации, не приближение
/// (Lean `SolveTril.blockSolve_eq_chunkT`).
///
/// Метод — ассоциированная функция без `self`: операция действует на весь
/// тензор, состояние ей не нужно. Реализация выбирается типом-носителем
/// (см. [`CpuReference`]), потому что в 0.22 бэкенд не параметризует тензор.
pub trait SiOps {
    /// `T = (I + N)⁻¹` для батча строго нижнетреугольных блоков `[B, H, C, C]`.
    ///
    /// `N` — строго нижняя часть (`j < i`); элементы над диагональю
    /// игнорируются. Результат — `[B, H, C, C]` с единицами на диагонали.
    fn solve_tril(n: Tensor<4>) -> Tensor<4>;
}

/// Носитель реализации [`SiOps`] в текущем шаге (CPU-эталон через `si-kernels`).
///
/// Нужен только для того, чтобы реализация трейта существовала и проверялась;
/// вызовы идут через [`SiOps::solve_tril`], чтобы не тащить в сигнатуры маркерный тип.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuReference;

#[cfg(feature = "fused")]
impl SiOps for CpuReference {
    fn solve_tril(n: Tensor<4>) -> Tensor<4> {
        solve_tril(n)
    }
}

/// `solve_tril` на значениях: `si_kernels::solve_tril_f64` (f64-эталон) для
/// каждого блока `[C, C]` тензора `[B, H, C, C]`.
///
/// Данные читаются с устройства (`to_data`), конвертируются в `f64`, считаются
/// эталоном и возвращаются на исходные `Device`/`DType`. Точность — как у
/// эталона (`si_core::math::chunk::chunkT`), дальше ограничение только типа
/// хранения (`f32`/`bf16`).
///
/// # Panics
///
/// Если последние две оси не квадратны.
#[cfg(feature = "fused")]
pub fn solve_tril(n: Tensor<4>) -> Tensor<4> {
    let [b, h, c, c2] = n.dims();
    assert_eq!(c, c2, "solve_tril: матрица должна быть квадратной");
    let device = n.device();
    let dtype = n.dtype();

    // Одно чтение с устройства на весь батч: накладные расходы — на чанк, а не
    // на (b, h) блок (важно для C = 64 при многих головах).
    let host: Vec<f64> = n
        .to_data()
        .try_into_vec_as::<f64>()
        .expect("solve_tril: не удалось прочитать тензор в f64 (проверьте DType на бэкенде)");

    let block = c * c;
    let mut out = vec![0.0f64; b * h * block];
    for (dst, src) in out.chunks_mut(block).zip(host.chunks(block)) {
        dst.copy_from_slice(&si_kernels::solve_tril_f64(src, c));
    }

    let data = TensorData::new(out, [b, h, c, c]).convert_dtype(dtype);
    Tensor::from_data(data, &device)
}

/// Эталон/медленный путь: `T = Σ_{l < C} (−N)^l` прямой тензорной суммой
/// **в f32** в dtype входа.
///
/// Пишется ровно так, как доказывает нильпотентность Lean: `N^C = 0`, значит
/// серия обрывается на `l = C − 1`. На f32-входах этот путь **неустойчив**:
/// `cubek-matmul` для f32 сам включает TF32 (10 бит мантиссы вместо 24), а ряд
/// усиливает эту ошибку на 1e4–1e5 (`|T| ≈ 11.7` вместо `1.000`) — это и была
/// причина ночных `NaN`. Оставлен как эталон «как было» и для теста
/// `tf32_emulation_breaks_series_not_substitution`; рабочий путь —
/// [`solve_tril_series_f64`] либо `chunkwise::solve_unit_lower`.
pub fn solve_tril_series(n: Tensor<4>) -> Tensor<4> {
    let [b, h, c, c2] = n.dims();
    assert_eq!(c, c2, "solve_tril_series: матрица должна быть квадратной");
    let device = n.device();
    let dtype = n.dtype();

    let identity = eye(c, &device, dtype).expand([b, h, c, c]);
    let neg = n.neg();

    let mut term = identity.clone();
    let mut acc = identity;
    for _ in 1..c {
        term = term.matmul(neg.clone());
        acc = acc + term.clone();
    }
    acc
}

/// `T = Σ_{l < C} (−N)^l` с **накоплением в f64**, результат — в dtype входа.
///
/// Гипотеза, которую этот путь проверяет: неточность ряда вызвана не формулой
/// `Σ(−N)^l`, а f32-матмулами, где cubek подменяет тип на TF32. В f64 TF32 не
/// включается (`adjust_dtypes` трогает только f32/flex32), поэтому форма серии
/// сохраняется целиком, а ошибка не усиливается.
///
/// Стоимость: как у f32-ряда — `C − 1` матмулов `[B,H,C,C]×[B,H,C,C]`, без
/// чтения на хост (в отличие от [`SiOps::solve_tril`] под фичей `fused`) и без
/// последовательных `slice_assign` (в отличие от подстановки). Граф автодиффа
/// в f64 вдвое тяжелее по памяти на этих узлах, но узлы — `C × C`, а не
/// `C × (dK + dV)`.
pub fn solve_tril_series_f64(n: Tensor<4>) -> Tensor<4> {
    let [b, h, c, c2] = n.dims();
    assert_eq!(
        c, c2,
        "solve_tril_series_f64: матрица должна быть квадратной"
    );
    let device = n.device();
    let out_dtype = n.dtype();

    let n64 = n.cast(DType::F64);
    let identity = eye(c, &device, DType::F64).expand([b, h, c, c]);
    let neg = n64.neg();

    let mut term = identity.clone();
    let mut acc = identity;
    for _ in 1..c {
        term = term.matmul(neg.clone());
        acc = acc + term.clone();
    }

    // Обратно в dtype входа: state GDN-2 всегда f32, f64 живёт только внутри.
    acc.cast(out_dtype)
}

/// Единичная матрица `[1, 1, C, C]` в заданном dtype.
///
/// Строится всегда в `f32` и **кастуется** к `dtype`: `Tensor::from_data` на
/// `Flex`-устройстве приводит данные к float-типу по умолчанию (f32), поэтому
/// `TensorData::new(Vec<f64>, …)` не даёт f64-тензор. `cast` f32→f64 для
/// единиц и нулей точен.
fn eye(c: usize, device: &Device, dtype: DType) -> Tensor<4> {
    let mut data = vec![0.0f32; c * c];
    for i in 0..c {
        data[i * c + i] = 1.0;
    }
    Tensor::<4>::from_data(TensorData::new(data, [1, 1, c, c]), device).cast(dtype)
}

#[cfg(all(test, feature = "fused"))]
mod tests {
    use super::*;
    use burn::tensor::Device;

    /// Детерминированный ГПСЧ (LCG) — тесты без внешних зависимостей.
    fn next_unit(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((*state >> 11) as f64) / ((1u64 << 53) as f64)) as f32
    }

    /// `[B, H, C, C]` со случайными значениями по всей матрице: мусор над
    /// диагональю обязан быть отброшен и эталоном серии, и ядром
    /// (`tril(·, −1)`), поэтому маска накладывается в самом тесте.
    fn noise_batch(b: usize, h: usize, c: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut data = Vec::with_capacity(b * h * c * c);
        for _ in 0..b * h * c * c {
            data.push(next_unit(&mut state) * 0.1);
        }
        data
    }

    fn max_abs_diff(x: Tensor<4>, y: Tensor<4>) -> f32 {
        let a: Vec<f32> = x.to_data().try_into_vec_as::<f32>().expect("f32");
        let b: Vec<f32> = y.to_data().try_into_vec_as::<f32>().expect("f32");
        a.iter()
            .zip(b.iter())
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max)
    }

    /// Совпадение трёх путей на боевых `C`: эталон-серия ≡ `si-kernels` ≡
    /// `chunkwise::solve_unit_lower` (с фичей `fused` последний и есть
    /// `ops::solve_tril`).
    #[test]
    fn fused_path_matches_series_and_chunkwise() {
        const TOL: f32 = 1e-6;
        let device = Device::flex();

        for (c, seed) in [(4usize, 0x5EED_u64), (16, 0xBEEF), (64, 0xC0FFEE)] {
            // B = 2: проверяет, что блоки `[C, C]` раскладываются по (b, h).
            let (b, h) = (2, 2);
            let data = noise_batch(b, h, c, seed);
            let n = Tensor::<4>::from_data(TensorData::new(data, [b, h, c, c]), &device);

            // Структурное отображение: только строго нижняя часть.
            let mut mask = Vec::with_capacity(c * c);
            for i in 0..c {
                for j in 0..c {
                    mask.push(if j < i { 1.0f32 } else { 0.0 });
                }
            }
            let tri = Tensor::<4>::from_data(TensorData::new(mask, [1, 1, c, c]), &device)
                .expand([b, h, c, c]);
            let strict = n * tri;

            let kernel = solve_tril(strict.clone());
            let series = solve_tril_series(strict.clone());
            let chunkwise = crate::nn::gdn2::chunkwise::solve_unit_lower(strict);

            let d_series = max_abs_diff(kernel.clone(), series);
            let d_chunk = max_abs_diff(kernel.clone(), chunkwise);

            assert!(
                d_series <= TOL,
                "C={c}: max |fused − Σ(−N)^l| = {d_series:e} > {TOL:e}"
            );
            assert!(
                d_chunk <= TOL,
                "C={c}: max |fused − chunkwise::solve_unit_lower| = {d_chunk:e} > {TOL:e}"
            );

            // Единицы на диагонали — структурное свойство `chunkT`.
            let k: Vec<f32> = kernel.to_data().try_into_vec_as::<f32>().expect("f32");
            for blk in 0..b * h {
                for i in 0..c {
                    let v = k[blk * c * c + i * c + i];
                    assert!((v - 1.0).abs() < 1e-6, "C={c}: T[{i}][{i}] = {v}");
                }
            }
        }
    }

    /// Трейт-носитель шага 2 обязан совпадать со свободной функцией.
    #[test]
    fn trait_impl_delegates_to_free_fn() {
        let device = Device::flex();
        let (c, b, h) = (4, 1, 1);
        let data = noise_batch(b, h, c, 0x1234);
        let n = Tensor::<4>::from_data(TensorData::new(data, [b, h, c, c]), &device);

        let via_trait = <CpuReference as SiOps>::solve_tril(n.clone());
        let via_fn = solve_tril(n);
        assert!(max_abs_diff(via_trait, via_fn) == 0.0);
    }
}
