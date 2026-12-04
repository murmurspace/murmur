//! Плотная матрица f64 (row-major) — носитель state в эталонном ядре.
//!
//! Соответствие Lean: `Matrix dK dV ℝ` с индексами `(i : dK, j : dV)`, где
//! `i` — ось ключей/erase, `j` — ось значений. Индексация строк-мажор:
//! `data[i * cols + j]`.

use crate::error::{CoreError, Result};

/// Плотная матрица `rows × cols` в f64.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Нулевая матрица.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Единичная матрица `n × n` (`Matrix.one` в Lean).
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    /// Из плоского row-major буфера с проверкой длины.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(CoreError::BufferLen {
                context: "Matrix::from_vec",
                rows,
                cols,
                got: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Матрица из векторов-строк.
    pub fn from_rows<S: AsRef<[f64]>>(rows: &[S]) -> Result<Self> {
        let r = rows.len();
        let c = rows.first().map_or(0, |x| x.as_ref().len());
        for row in rows.iter() {
            if row.as_ref().len() != c {
                // Индекс строки намеренно не входит в CoreError, чтобы не плодить
                // варианты; при отладке включить `strict-shapes` и печатать `i`.
                return Err(CoreError::Dim {
                    context: "Matrix::from_rows (ragged input)",
                    expected: c,
                    got: row.as_ref().len(),
                });
            }
        }
        let mut data = Vec::with_capacity(r * c);
        for row in rows {
            data.extend_from_slice(row.as_ref());
        }
        Ok(Self {
            rows: r,
            cols: c,
            data,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Плоский доступ (row-major).
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Мутабельный плоский доступ.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Чтение элемента.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        debug_assert!(i < self.rows && j < self.cols, "Matrix::get out of bounds");
        self.data[i * self.cols + j]
    }

    /// Запись элемента.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        debug_assert!(i < self.rows && j < self.cols, "Matrix::set out of bounds");
        self.data[i * self.cols + j] = v;
    }

    /// Строка `i` как срез.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    /// Проверка размеров с контекстом.
    pub fn expect(&self, rows: usize, cols: usize, context: &'static str) -> Result<()> {
        if self.rows != rows {
            return Err(CoreError::Dim {
                context,
                expected: rows,
                got: self.rows,
            });
        }
        if self.cols != cols {
            return Err(CoreError::Dim {
                context,
                expected: cols,
                got: self.cols,
            });
        }
        Ok(())
    }

    fn expect_square(&self, context: &'static str) -> Result<()> {
        if self.rows != self.cols {
            return Err(CoreError::NotSquare {
                context,
                rows: self.rows,
                cols: self.cols,
            });
        }
        Ok(())
    }

    /// `self + other`.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.binary(other, "Matrix::add", |a, b| a + b)
    }

    /// `self − other`.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.binary(other, "Matrix::sub", |a, b| a - b)
    }

    /// Поэлементное `a * b`.
    pub fn hadamard(&self, other: &Self) -> Result<Self> {
        self.binary(other, "Matrix::hadamard", |a, b| a * b)
    }

    fn binary<F: Fn(f64, f64) -> f64>(
        &self,
        other: &Self,
        context: &'static str,
        f: F,
    ) -> Result<Self> {
        other.expect(self.rows, self.cols, context)?;
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| f(*a, *b))
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// `c • self`.
    pub fn scale(&self, c: f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|x| x * c).collect(),
        }
    }

    /// Матричное произведение `self · other`.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        if self.cols != other.rows {
            return Err(CoreError::Dim {
                context: "Matrix::mul (inner dims)",
                expected: self.cols,
                got: other.rows,
            });
        }
        let mut out = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                if a == 0.0 {
                    continue;
                }
                for j in 0..other.cols {
                    let v = a * other.get(k, j);
                    let cur = out.get(i, j);
                    out.set(i, j, cur + v);
                }
            }
        }
        Ok(out)
    }

    /// Транспонирование.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(j, i, self.get(i, j));
            }
        }
        out
    }

    /// Нижняя треугольная часть со сдвигом `diag` (`np.tril(self, diag)`).
    pub fn tril(&self, diag: i64) -> Result<Self> {
        self.expect_square("Matrix::tril")?;
        let mut out = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                let keep = (j as i64) <= (i as i64) + diag;
                if keep {
                    out.set(i, j, self.get(i, j));
                }
            }
        }
        Ok(out)
    }

    /// `1 − self` для единичной матрицы того же размера.
    pub fn identity_minus(&self) -> Result<Self> {
        self.expect_square("Matrix::identity_minus")?;
        let mut out = Self::identity(self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                let v = out.get(i, j) - self.get(i, j);
                out.set(i, j, v);
            }
        }
        Ok(out)
    }

    /// Максимум модуля элемента.
    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0f64, |acc, x| acc.max(x.abs()))
    }

    /// Проверка на конечность всех элементов.
    pub fn ensure_finite(&self, context: &'static str) -> Result<()> {
        if let Some(off) = self.data.iter().position(|x| !x.is_finite()) {
            return Err(CoreError::NonFinite {
                context,
                detail: format!(
                    "element {} (= {}, i = {}, j = {})",
                    off,
                    self.data[off],
                    off / self.cols,
                    off % self.cols
                ),
            });
        }
        Ok(())
    }

    /// Умножение на диагональную матрицу слева: `diag(d) · self`.
    pub fn scale_rows(&self, d: &[f64]) -> Result<Self> {
        if d.len() != self.rows {
            return Err(CoreError::Dim {
                context: "Matrix::scale_rows",
                expected: self.rows,
                got: d.len(),
            });
        }
        let mut out = self.clone();
        // `d.len() == rows` проверено выше; порядок (i, j) тот же, что в индексации.
        for (i, &di) in d.iter().enumerate() {
            for j in 0..self.cols {
                let v = out.get(i, j) * di;
                out.set(i, j, v);
            }
        }
        Ok(out)
    }

    /// Умножение на диагональную матрицу справа: `self · diag(d)`.
    pub fn scale_cols(&self, d: &[f64]) -> Result<Self> {
        if d.len() != self.cols {
            return Err(CoreError::Dim {
                context: "Matrix::scale_cols",
                expected: self.cols,
                got: d.len(),
            });
        }
        let mut out = self.clone();
        // `d.len() == cols` проверено выше; порядок (j, i) тот же, что в индексации.
        for (j, &dj) in d.iter().enumerate() {
            for i in 0..self.rows {
                let v = out.get(i, j) * dj;
                out.set(i, j, v);
            }
        }
        Ok(out)
    }

    /// Поэлементная функция (`exp`, `ln`, …).
    pub fn map<F: Fn(f64) -> f64>(&self, f: F) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|x| f(*x)).collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Векторные примитивы (Vec d = d → ℝ в Lean)
// ---------------------------------------------------------------------------

/// Скалярное произведение `vdot`.
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len(), "dot: length mismatch");
    x.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
}

/// L2-норма (`Warmup.l2`).
pub fn l2(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

/// Супремум-норма (`‖v‖` на `Vec dV` в StateBounds).
pub fn sup_norm(x: &[f64]) -> f64 {
    x.iter().fold(0.0f64, |acc, v| acc.max(v.abs()))
}

/// `a − b`.
pub fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    debug_assert_eq!(a.len(), b.len(), "sub: length mismatch");
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

/// `c • v`.
pub fn scale(c: f64, v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| x * c).collect()
}

/// `a + b`.
pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    debug_assert_eq!(a.len(), b.len(), "add: length mismatch");
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_neutral() {
        let a = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]).unwrap();
        let prod = a.mul(&Matrix::identity(2)).unwrap();
        assert_eq!(prod, a);
    }

    #[test]
    fn tril_masks_upper() {
        let a = Matrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]).unwrap();
        let lower = a.tril(-1).unwrap();
        assert_eq!(lower.get(0, 0), 0.0);
        assert_eq!(lower.get(1, 0), 3.0);
    }

    #[test]
    fn transpose_roundtrip() {
        let a = Matrix::from_rows(&[[1.0, 2.0, 3.0]]).unwrap();
        assert_eq!(a.transpose().transpose(), a);
    }
}
