//! Элементарная 3D-геометрия и матрицы фиксированного размера в `f64`.
//!
//! Модуль намеренно не зависит ни от [`si_core::math::Matrix`], ни от Burn: здесь
//! координаты — это `[f64; 3]`, матрицы — `[[f64; 3]; 3]` и `[[f64; 4]; 4]`.
//! Всё, что считается этими функциями, попадает либо в ground truth синтетики,
//! либо в эталонный ответ QA, поэтому каждая функция либо возвращает осмысленный
//! [`DataError`], либо гарантированно конечное число.
//!
//! Соглашения:
//! * мир — метры, правая тройка, `Z` вверх (как в Blender);
//! * углы Эйлера — порядок `XYZ` (Blender по умолчанию): `R = Rz · Ry · Rx`;
//! * однородные координаты — вектор-строка умножается на матрицу слева:
//!   `p' = M · p`, где `p = (x, y, z, 1)ᵀ`.

use crate::error::{DataError, Result};

/// Трёхмерный вектор или точка в мировых координатах (метры).
pub type Vec3 = [f64; 3];

/// Матрица 3×3 (по строкам).
pub type Mat3 = [[f64; 3]; 3];

/// Матрица 4×4 (однородные координаты, по строкам).
pub type Mat4 = [[f64; 4]; 4];

/// Порог, ниже которого вектор считается нулевым (метры).
pub const EPS: f64 = 1e-12;

/// Нулевой вектор.
pub const ZERO: Vec3 = [0.0, 0.0, 0.0];

/// Единичный вектор по `Z` (верх мира в Blender).
pub const UP_WORLD: Vec3 = [0.0, 0.0, 1.0];

// ---------------------------------------------------------------------------
// Векторы
// ---------------------------------------------------------------------------

/// Покомпонентная сумма.
#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Покомпонентная разность `a - b`.
#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Умножение на скаляр.
#[inline]
pub fn scale(s: f64, a: Vec3) -> Vec3 {
    [s * a[0], s * a[1], s * a[2]]
}

/// Скалярное произведение.
#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Векторное произведение.
#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Квадрат евклидовой нормы.
#[inline]
pub fn norm_sq(a: Vec3) -> f64 {
    dot(a, a)
}

/// Евклидова норма.
#[inline]
pub fn norm(a: Vec3) -> f64 {
    norm_sq(a).sqrt()
}

/// Евклидово расстояние между точками.
#[inline]
pub fn distance(a: Vec3, b: Vec3) -> f64 {
    norm(sub(a, b))
}

/// Горизонтальное (по `XY`) расстояние — удобно для вопросов «насколько далеко
/// по полу», когда разница высот не важна.
#[inline]
pub fn distance_xy(a: Vec3, b: Vec3) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

/// Середина отрезка.
#[inline]
pub fn midpoint(a: Vec3, b: Vec3) -> Vec3 {
    scale(0.5, add(a, b))
}

/// Все компоненты конечны.
#[inline]
pub fn is_finite(a: Vec3) -> bool {
    a.iter().all(|v| v.is_finite())
}

/// Проверка на конечность с контекстом (для сообщений об ошибке).
pub fn require_finite(a: Vec3, context: &'static str) -> Result<()> {
    require_finite_slice(&a, context)
}

/// Проверка конечности произвольного набора чисел (строка матрицы любой длины).
pub fn require_finite_slice(values: &[f64], context: &'static str) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(DataError::Geometry(format!(
            "нефинитные значения в {context}: {values:?}"
        )))
    }
}

/// Нормировка; ошибка на нулевом (или почти нулевом) векторе.
pub fn normalize(a: Vec3) -> Result<Vec3> {
    let n = norm(a);
    if !(n > EPS) {
        return Err(DataError::Geometry(format!(
            "нельзя нормировать вырожденный вектор {a:?} (норма {n:e})"
        )));
    }
    Ok(scale(1.0 / n, a))
}

/// Угол при вершине `vertex` между лучами `vertex → a` и `vertex → b`, в градусах.
///
/// Возвращает `Err`, если хотя бы один луч вырожден: такие вопросы нельзя
/// задавать, и молча подставлять 0° недопустимо.
pub fn angle_deg(a: Vec3, vertex: Vec3, b: Vec3) -> Result<f64> {
    let u = sub(a, vertex);
    let v = sub(b, vertex);
    angle_between_deg(u, v)
}

/// Угол между векторами в градусах (в `[0, 180]`).
pub fn angle_between_deg(a: Vec3, b: Vec3) -> Result<f64> {
    let na = norm(a);
    let nb = norm(b);
    if !(na > EPS) || !(nb > EPS) {
        return Err(DataError::Geometry(
            "угол между вырожденными векторами не определён".into(),
        ));
    }
    // cos может выйти за [-1, 1] из-за округления — зажимаем явно.
    let cos = (dot(a, b) / (na * nb)).clamp(-1.0, 1.0);
    Ok(rad_to_deg(cos.acos()))
}

/// Перевод радиан в градусы.
#[inline]
pub fn rad_to_deg(rad: f64) -> f64 {
    rad.to_degrees()
}

/// Перевод градусов в радианы.
#[inline]
pub fn deg_to_rad(deg: f64) -> f64 {
    deg.to_radians()
}

// ---------------------------------------------------------------------------
// Матрицы 3×3
// ---------------------------------------------------------------------------

/// Единичная матрица 3×3.
#[inline]
pub fn mat3_identity() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Произведение `a · b`.
pub fn mat3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = 0.0;
            for k in 0..3 {
                acc += a[i][k] * b[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Умножение матрицы на вектор.
pub fn mat3_mul_vec(m: Mat3, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Транспонирование.
pub fn mat3_transpose(m: Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// Покомпонентный модуль — нужен для AABB повёрнутого тела:
/// `half_extent_i = Σ_j |R_ij| · h_j`.
pub fn mat3_abs(m: Mat3) -> Mat3 {
    [
        [m[0][0].abs(), m[0][1].abs(), m[0][2].abs()],
        [m[1][0].abs(), m[1][1].abs(), m[1][2].abs()],
        [m[2][0].abs(), m[2][1].abs(), m[2][2].abs()],
    ]
}

/// Определитель 3×3.
pub fn mat3_det(m: Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Матрица поворота из углов Эйлера `XYZ` (радианы): `R = Rz · Ry · Rx`.
pub fn euler_xyz_mat(e: Vec3) -> Mat3 {
    let (sa, ca) = e[0].sin_cos();
    let (sb, cb) = e[1].sin_cos();
    let (sc, cc) = e[2].sin_cos();

    let rx = [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
    let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
    let rz = [[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]];

    mat3_mul(rz, mat3_mul(ry, rx))
}

/// Поворот вокруг произвольной оси на угол в радианах (формула Родрига).
pub fn rotation_about_axis(axis: Vec3, angle_rad: f64) -> Result<Mat3> {
    let k = normalize(axis)?;
    let (s, c) = angle_rad.sin_cos();
    let t = 1.0 - c;
    Ok([
        [
            t * k[0] * k[0] + c,
            t * k[0] * k[1] - s * k[2],
            t * k[0] * k[2] + s * k[1],
        ],
        [
            t * k[0] * k[1] + s * k[2],
            t * k[1] * k[1] + c,
            t * k[1] * k[2] - s * k[0],
        ],
        [
            t * k[0] * k[2] - s * k[1],
            t * k[1] * k[2] + s * k[0],
            t * k[2] * k[2] + c,
        ],
    ])
}

// ---------------------------------------------------------------------------
// Матрицы 4×4 / однородные координаты
// ---------------------------------------------------------------------------

/// Единичная матрица 4×4.
#[inline]
pub fn mat4_identity() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Произведение `a · b`.
pub fn mat4_mul(a: Mat4, b: Mat4) -> Mat4 {
    let mut out = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc = 0.0;
            for k in 0..4 {
                acc += a[i][k] * b[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Умножение матрицы 4×4 на однородный вектор.
pub fn mat4_mul_vec4(m: Mat4, v: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for (i, row) in m.iter().enumerate() {
        out[i] = row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3] * v[3];
    }
    out
}

/// Точка в однородных координатах.
#[inline]
pub fn homogeneous(p: Vec3) -> [f64; 4] {
    [p[0], p[1], p[2], 1.0]
}

/// Применение матрицы 4×4 к точке с перспективным делением.
pub fn mat4_transform_point(m: Mat4, p: Vec3) -> Result<Vec3> {
    let h = mat4_mul_vec4(m, homogeneous(p));
    if !h[3].is_finite() || h[3].abs() < EPS {
        return Err(DataError::Geometry(format!(
            "нулевая/нефинитная однородная координата w = {} при преобразовании {p:?}",
            h[3]
        )));
    }
    let out = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
    require_finite(out, "mat4_transform_point")?;
    Ok(out)
}

/// Матрица переноса.
pub fn translation4(t: Vec3) -> Mat4 {
    [
        [1.0, 0.0, 0.0, t[0]],
        [0.0, 1.0, 0.0, t[1]],
        [0.0, 0.0, 1.0, t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Матрица масштаба.
pub fn scale4(s: Vec3) -> Mat4 {
    [
        [s[0], 0.0, 0.0, 0.0],
        [0.0, s[1], 0.0, 0.0],
        [0.0, 0.0, s[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Матрица жёсткого преобразования из поворота и переноса: `T · R`.
pub fn rigid4(r: Mat3, t: Vec3) -> Mat4 {
    [
        [r[0][0], r[0][1], r[0][2], t[0]],
        [r[1][0], r[1][1], r[1][2], t[1]],
        [r[2][0], r[2][1], r[2][2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Проверка, что все элементы матрицы конечны.
pub fn require_finite_mat3(m: Mat3, context: &'static str) -> Result<()> {
    for row in &m {
        require_finite_slice(row, context)?;
    }
    Ok(())
}

/// Проверка, что все элементы матрицы 4×4 конечны.
pub fn require_finite_mat4(m: Mat4, context: &'static str) -> Result<()> {
    for row in &m {
        require_finite_slice(row, context)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_rejects_zero() {
        assert!(normalize(ZERO).is_err());
        let n = normalize([0.0, 0.0, 3.0]);
        assert!(n.is_ok());
        if let Ok(v) = n {
            assert!((v[2] - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn angle_at_vertex_is_right_angle_for_axes() {
        let a = [1.0, 0.0, 0.0];
        let v = [0.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0];
        let deg = angle_deg(a, v, b);
        assert!(deg.is_ok());
        if let Ok(d) = deg {
            assert!((d - 90.0).abs() < 1e-9, "получили {d}");
        }
    }

    #[test]
    fn euler_zero_is_identity() {
        let m = euler_xyz_mat([0.0, 0.0, 0.0]);
        for (i, row) in m.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((value - expect).abs() < 1e-15);
            }
        }
        assert!((mat3_det(m) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rotation_about_z_maps_x_to_y() {
        let r = rotation_about_axis(UP_WORLD, std::f64::consts::FRAC_PI_2);
        assert!(r.is_ok());
        if let Ok(r) = r {
            let v = mat3_mul_vec(r, [1.0, 0.0, 0.0]);
            assert!((v[0]).abs() < 1e-12);
            assert!((v[1] - 1.0).abs() < 1e-12);
        }
    }
}
