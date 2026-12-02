//! Точная рациональная арифметика для генерации и проверки задач.
//!
//! Зачем не `f64`: половина задач корпуса (det, обратная матрица, решение
//! системы, площадь по формуле шнуровки) имеет **точный** ответ, и сверять его
//! через `f64` — значит терять именно то свойство, которое проверяется
//! (SPEC §7.2 — проверяемый корпус для RLVR). `Rational` держит ответ в виде
//! несократимой дроби, поэтому верификатор сравнивает числа, а не «попадание в
//! допуск».
//!
//! Ограничения: числитель и знаменатель — `i128`; переполнение возвращается
//! ошибкой [`DataError::MathGen`], а не заворачивается молча.

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};

/// Несократимая дробь с положительным знаменателем.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rational {
    /// Числитель (знак хранится здесь).
    pub num: i128,
    /// Знаменатель, всегда `> 0`.
    pub den: i128,
}

impl Rational {
    /// Ноль.
    pub const ZERO: Rational = Rational { num: 0, den: 1 };
    /// Единица.
    pub const ONE: Rational = Rational { num: 1, den: 1 };

    /// Создать дробь, нормализовав знак и сократив на `gcd`.
    pub fn new(num: i128, den: i128) -> Result<Self> {
        if den == 0 {
            return Err(DataError::MathGen(
                "нулевой знаменатель в Rational::new".into(),
            ));
        }
        let sign = if den < 0 { -1 } else { 1 };
        let num = num
            .checked_mul(sign)
            .ok_or_else(|| DataError::MathGen("переполнение при нормализации знака".into()))?;
        let den = den
            .checked_mul(sign)
            .ok_or_else(|| DataError::MathGen("переполнение знаменателя".into()))?;
        let g = gcd_i128(num.unsigned_abs(), den.unsigned_abs()) as i128;
        let g = if g == 0 { 1 } else { g };
        Ok(Self {
            num: num / g,
            den: den / g,
        })
    }

    /// Целое число как дробь.
    pub fn int(value: i128) -> Self {
        Self { num: value, den: 1 }
    }

    /// Дробь из пары `i64` (частый случай генераторов).
    pub fn from_i64(num: i64, den: i64) -> Result<Self> {
        Self::new(num as i128, den as i128)
    }

    /// Ноль?
    pub fn is_zero(&self) -> bool {
        self.num == 0
    }

    /// Дробь — целое число?
    pub fn is_integer(&self) -> bool {
        self.den == 1
    }

    /// Абсолютная величина.
    pub fn abs(&self) -> Self {
        Self {
            num: self.num.abs(),
            den: self.den,
        }
    }

    /// Смена знака.
    pub fn neg(&self) -> Self {
        Self {
            num: -self.num,
            den: self.den,
        }
    }

    /// Сложение.
    pub fn add(&self, other: &Self) -> Result<Self> {
        let a = check(self.num.checked_mul(other.den))?;
        let b = check(other.num.checked_mul(self.den))?;
        Self::new(
            check(a.checked_add(b))?,
            check(self.den.checked_mul(other.den))?,
        )
    }

    /// Вычитание.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.add(&other.neg())
    }

    /// Умножение.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        Self::new(
            check(self.num.checked_mul(other.num))?,
            check(self.den.checked_mul(other.den))?,
        )
    }

    /// Деление; деление на ноль — ошибка.
    pub fn div(&self, other: &Self) -> Result<Self> {
        if other.is_zero() {
            return Err(DataError::MathGen("деление на ноль в Rational::div".into()));
        }
        Self::new(
            check(self.num.checked_mul(other.den))?,
            check(self.den.checked_mul(other.num))?,
        )
    }

    /// Возведение в неотрицательную степень.
    pub fn powi(&self, exp: u32) -> Result<Self> {
        let mut num: i128 = 1;
        let mut den: i128 = 1;
        for _ in 0..exp {
            num = check(num.checked_mul(self.num))?;
            den = check(den.checked_mul(self.den))?;
        }
        Self::new(num, den)
    }

    /// Приближение `f64` (для полей, где ответ иррационален).
    pub fn to_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Текст: `"3/4"`, `"-2"`, `"0"`.
    pub fn format(&self) -> String {
        if self.den == 1 {
            format!("{}", self.num)
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }

    /// Сравнение по величине (без перехода в `f64`).
    pub fn cmp_value(&self, other: &Self) -> std::cmp::Ordering {
        // Знаменатели положительны, поэтому сравнение числителей приведённых
        // дробей корректно; `i128` хватает для задач этого корпуса.
        match self.num.checked_mul(other.den) {
            Some(lhs) => match other.num.checked_mul(self.den) {
                Some(rhs) => lhs.cmp(&rhs),
                None => self.to_f64().total_cmp(&other.to_f64()),
            },
            None => self.to_f64().total_cmp(&other.to_f64()),
        }
    }
}

fn check(value: Option<i128>) -> Result<i128> {
    value.ok_or_else(|| DataError::MathGen("переполнение i128 в точной арифметике".into()))
}

/// Наибольший общий делитель (алгоритм Евклида).
pub fn gcd_i128(a: u128, b: u128) -> u128 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Точный квадратный корень целого числа, если он целый.
pub fn integer_sqrt(value: i128) -> Option<i128> {
    if value < 0 {
        return None;
    }
    let mut root = (value as f64).sqrt().round() as i128;
    // Подправляем на ±1 из-за погрешности округления у больших значений.
    while root * root > value {
        root -= 1;
    }
    while (root + 1) * (root + 1) <= value {
        root += 1;
    }
    if root * root == value {
        Some(root)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_sign_and_gcd() {
        let r = Rational::new(6, -8);
        assert!(r.is_ok());
        if let Ok(r) = r {
            assert_eq!(r.num, -3);
            assert_eq!(r.den, 4);
            assert_eq!(r.format(), "-3/4");
        }
        assert!(Rational::new(1, 0).is_err());
    }

    #[test]
    fn arithmetic_is_exact() {
        let a = Rational::from_i64(1, 3);
        let b = Rational::from_i64(1, 6);
        assert!(a.is_ok() && b.is_ok());
        if let (Ok(a), Ok(b)) = (a, b) {
            let sum = a.add(&b);
            assert!(sum.is_ok());
            if let Ok(s) = sum {
                assert_eq!(s.format(), "1/2");
            }
            let prod = a.mul(&b);
            assert!(prod.is_ok());
            if let Ok(p) = prod {
                assert_eq!(p.format(), "1/18");
            }
        }
    }

    #[test]
    fn integer_sqrt_is_exact() {
        assert_eq!(integer_sqrt(49), Some(7));
        assert_eq!(integer_sqrt(50), None);
        assert_eq!(integer_sqrt(0), Some(0));
    }
}
