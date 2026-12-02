//! Детерминированный PRNG (SplitMix64) — без внешних зависимостей.
//!
//! Нужен для двух вещей:
//!
//! 1. **Воспроизводимость**: генерация данных, инициализация и случайное число
//!    итераций loop-а должны быть восстанавливаемы по seed (SPEC §8.5: сплиты
//!    по сценам, семействам конфигураций и seed-ам).
//! 2. **Отсутствие зависимости от `rand`**: эталонное ядро должно собираться
//!    в любом окружении и не менять численное поведение между версиями `rand`.
//!
//! SplitMix64 — стандартный генератор (Steele, Lea, Flood 2014); качество
//! достаточно для сэмплирования сцен и тестов, криптостойкость не требуется.

/// Детерминированный генератор SplitMix64.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Инициализация seed-ом.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Следующее 64-битное слово.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Равномерное в `[0, 1)` (53 бита мантиссы).
    pub fn uniform01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Равномерное в `[lo, hi)`.
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform01()
    }

    /// Целое в `[0, n)` (n > 0) без смещения за счёт rejection sampling.
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "SplitMix64::below requires n > 0");
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let r = self.next_u64();
            if r < zone {
                return r % n;
            }
        }
    }

    /// Стандартное нормальное распределение (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform01().max(f64::MIN_POSITIVE);
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Нормальное с параметрами `(mu, sigma)`.
    pub fn normal_with(&mut self, mu: f64, sigma: f64) -> f64 {
        mu + sigma * self.normal()
    }

    /// Случайный выбор индекса из `weights` (пропорционально весам).
    ///
    /// Используется для сэмплирования семейств сцен и распределения задач.
    pub fn weighted_index(&mut self, weights: &[f64]) -> Option<usize> {
        let total: f64 = weights.iter().filter(|w| w.is_finite() && **w > 0.0).sum();
        if total <= 0.0 {
            return None;
        }
        let mut x = self.uniform01() * total;
        for (i, w) in weights.iter().enumerate() {
            if !w.is_finite() || *w <= 0.0 {
                continue;
            }
            x -= w;
            if x <= 0.0 {
                return Some(i);
            }
        }
        weights.iter().rposition(|w| w.is_finite() && *w > 0.0)
    }

    /// Перемешивание (Fisher–Yates).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            items.swap(i, j);
        }
    }

    /// Выбор равномерного числа итераций loop-а из `choices`.
    ///
    /// R = 1 исключён конфигурацией (`LoopConfig::validate`), потому что при
    /// одной итерации гейты схлопываются (THEORY §2).
    pub fn pick_iterations(&mut self, choices: &[usize]) -> usize {
        if choices.is_empty() {
            return 2;
        }
        choices[self.below(choices.len() as u64) as usize]
    }
}

/// Потомок-seed для независимого потока (например, на сцену датасета).
///
/// Простое смешивание гарантирует, что потоки разных объектов не совпадают.
pub fn derive_seed(root: u64, channel: u64, index: u64) -> u64 {
    let mut r = SplitMix64::new(root ^ channel.wrapping_mul(0xD1B5_4A32_D192_ED03));
    r.state ^ index.wrapping_mul(0xA076_1D64_78BD_642F)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_same_seed() {
        let mut a = SplitMix64::new(7);
        let mut b = SplitMix64::new(7);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn uniform01_in_range() {
        let mut r = SplitMix64::new(1);
        for _ in 0..10_000 {
            let x = r.uniform01();
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn below_stays_in_range() {
        let mut r = SplitMix64::new(3);
        for n in 1..50u64 {
            for _ in 0..100 {
                assert!(r.below(n) < n);
            }
        }
    }

    #[test]
    fn normal_is_roughly_standard() {
        let mut r = SplitMix64::new(11);
        let n = 20_000;
        let xs: Vec<f64> = (0..n).map(|_| r.normal()).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.05, "mean = {mean}");
        assert!((var - 1.0).abs() < 0.1, "var = {var}");
    }
}
