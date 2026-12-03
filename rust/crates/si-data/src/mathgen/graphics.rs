//! Задачи по 3D-графике: повороты, однородные координаты, проекция, кватернионы.
//!
//! Все углы поворота кратны 90°, поэтому матрицы поворота координатных осей
//! содержат только `0/±1`, а результат поворота целочисленной точки остаётся
//! целочисленным. Это позволяет дать **точный** ответ (`Rational`) вместо
//! «примерно» и проверить его без допуска. Для проекции и фокуса ответ
//! иррационален по своей природе (`tan`, деление) — там честно стоит `f64` с
//! указанным допуском.

use super::Solved;
use super::exact::Rational;
use super::helpers::{components, reals, scalar};
use super::problems::{GraphicsKind, GraphicsProblem, fmt_i128_triple, fmt_vec_r};
use crate::error::{DataError, Result};

/// Матрица поворота вокруг координатной оси на угол, кратный 90°.
///
/// Реализована через формулу Родрига; для единичной оси и угла `k·90°`
/// элементы матрицы — точные `0/±1` (проверяется при применении к точке).
fn quarter_turn_matrix(axis: [i64; 3], angle_deg: i64) -> Result<[[f64; 3]; 3]> {
    let norm = ((axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]) as f64).sqrt();
    if (norm - 1.0).abs() > 1e-9 {
        return Err(DataError::MathGen(format!(
            "ось должна быть единичной, получено {axis:?}"
        )));
    }
    if angle_deg.rem_euclid(90) != 0 {
        return Err(DataError::MathGen(format!(
            "угол {angle_deg}° не кратен 90°: точный целочисленный ответ не гарантирован"
        )));
    }
    let (s, c) = (angle_deg as f64).to_radians().sin_cos();
    let k = [axis[0] as f64, axis[1] as f64, axis[2] as f64];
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

/// Применить матрицу к целочисленной точке; результат обязан быть целочисленным.
fn apply_matrix_int(m: [[f64; 3]; 3], p: [i64; 3]) -> Result<[Rational; 3]> {
    let mut out = [Rational::ZERO; 3];
    for (i, row) in m.iter().enumerate() {
        let value = row[0] * p[0] as f64 + row[1] * p[1] as f64 + row[2] * p[2] as f64;
        let rounded = value.round();
        if (value - rounded).abs() > 1e-9 {
            return Err(DataError::MathGen(format!(
                "результат поворота не целочисленный: {value}"
            )));
        }
        out[i] = Rational::int(rounded as i128);
    }
    Ok(out)
}

/// Решить задачу по 3D-графике.
pub(crate) fn solve_graphics(p: &GraphicsProblem) -> Result<Solved> {
    match p.kind {
        GraphicsKind::RotationMatrix => {
            let m = quarter_turn_matrix(p.axis, p.angle_deg)?;
            let out = apply_matrix_int(m, p.point)?;
            Ok(Solved {
                target: "R·p".into(),
                answer: format!("R·p = {}", fmt_vec_r(&out)),
                value: components(out.to_vec()),
                steps: vec![
                    format!("axis {:?}, angle {}°", p.axis, p.angle_deg),
                    format!("p = {}", fmt_i128_triple(p.point)),
                    format!("R·p = {}", fmt_vec_r(&out)),
                ],
                formulas: vec!["R = I·cosθ + (1−cosθ)·kkᵀ + [k]ₓ·sinθ".into()],
                units: None,
            })
        }

        GraphicsKind::Homogeneous => {
            let m = quarter_turn_matrix([0, 0, 1], p.angle_deg)?;
            let rotated = apply_matrix_int(m, p.point)?;
            let out: Vec<Rational> = rotated
                .iter()
                .enumerate()
                .map(|(i, v)| v.add(&Rational::int(p.translate[i] as i128)))
                .collect::<Result<Vec<_>>>()?;
            let rendered = format!("T·R·p = {}", fmt_vec_r(&out));
            Ok(Solved {
                target: "T·R·p".into(),
                answer: rendered.clone(),
                value: components(out),
                steps: vec![
                    format!("R = rotation about Z by {}°", p.angle_deg),
                    format!("T = translation {}", fmt_i128_triple(p.translate)),
                    rendered,
                ],
                formulas: vec!["[p'; 1] = [R t; 0 1]·[p; 1] (homogeneous coordinates)".into()],
                units: None,
            })
        }

        GraphicsKind::PerspectiveProjection => {
            if p.width_px == 0 || p.height_px == 0 {
                return Err(DataError::MathGen("нулевое разрешение кадра".into()));
            }
            if !(p.fov_y_deg > 0.0 && p.fov_y_deg < 180.0) {
                return Err(DataError::MathGen(format!(
                    "FOV {}° вне (0,180)",
                    p.fov_y_deg
                )));
            }
            let z = p.point[2] as f64;
            if !(z > 1e-9) {
                return Err(DataError::MathGen(format!(
                    "точка не перед камерой: z = {z}"
                )));
            }
            let f = p.height_px as f64 / (2.0 * (p.fov_y_deg.to_radians() / 2.0).tan());
            let cx = p.width_px as f64 / 2.0;
            let cy = p.height_px as f64 / 2.0;
            let u = f * p.point[0] as f64 / z + cx;
            let v = f * p.point[1] as f64 / z + cy;
            Ok(Solved {
                target: "(u, v)".into(),
                answer: format!("(u, v) = ({u:.3}, {v:.3}) px"),
                value: reals(vec![u, v], 1e-6),
                steps: vec![
                    format!("f = H / (2·tan(FOV_y/2)) = {f:.4} px"),
                    format!("u = f·x/z + W/2 = {u:.3} px"),
                    format!("v = f·y/z + H/2 = {v:.3} px"),
                ],
                formulas: vec!["u = fx·X/Z + cx, v = fy·Y/Z + cy".into()],
                units: Some("px".into()),
            })
        }

        GraphicsKind::CameraIntrinsics => {
            if p.height_px == 0 {
                return Err(DataError::MathGen("нулевая высота кадра".into()));
            }
            if !(p.fov_y_deg > 0.0 && p.fov_y_deg < 180.0) {
                return Err(DataError::MathGen(format!(
                    "FOV {}° вне (0,180)",
                    p.fov_y_deg
                )));
            }
            let f = p.height_px as f64 / (2.0 * (p.fov_y_deg.to_radians() / 2.0).tan());
            Ok(Solved {
                target: "f (px)".into(),
                answer: format!("f = {f:.4} px"),
                value: scalar(f, 1e-6),
                steps: vec![
                    "f = H / (2·tan(FOV_y/2))".to_string(),
                    format!("H = {} px, FOV_y = {:.2}°", p.height_px, p.fov_y_deg),
                    format!("f = {f:.4} px"),
                ],
                formulas: vec!["fy = (H/2) / tan(FOV_y/2)".into()],
                units: Some("px".into()),
            })
        }

        GraphicsKind::QuaternionProduct => {
            let (w1, x1, y1, z1) = (
                p.q1[0] as i128,
                p.q1[1] as i128,
                p.q1[2] as i128,
                p.q1[3] as i128,
            );
            let (w2, x2, y2, z2) = (
                p.q2[0] as i128,
                p.q2[1] as i128,
                p.q2[2] as i128,
                p.q2[3] as i128,
            );
            // Произведение Гамильтона (i² = j² = k² = ijk = −1).
            let w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
            let x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
            let y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
            let z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
            let comps: Vec<Rational> = [w, x, y, z].iter().map(|v| Rational::int(*v)).collect();
            Ok(Solved {
                target: "(w, x, y, z)".into(),
                answer: format!("q1*q2 = ({}, {}, {}, {})", w, x, y, z),
                value: components(comps),
                steps: vec![
                    "w = w₁w₂ − x₁x₂ − y₁y₂ − z₁z₂".to_string(),
                    format!("w = {w}, x = {x}, y = {y}, z = {z}"),
                ],
                formulas: vec!["q1*q2 = (w₁w₂ − v₁·v₂, w₁v₂ + w₂v₁ + v₁×v₂)".into()],
                units: None,
            })
        }

        GraphicsKind::QuaternionRotate => {
            // Поворот на 90° вокруг координатной оси кватернионом эквивалентен
            // композиции двух отражений; результат тот же, что у матрицы.
            let m = quarter_turn_matrix(p.axis, 90)?;
            let out = apply_matrix_int(m, p.point)?;
            Ok(Solved {
                target: "q·v·q⁻¹".into(),
                answer: format!("v' = {}", fmt_vec_r(&out)),
                value: components(out.to_vec()),
                steps: vec![
                    format!("q = (cos 45°, sin 45°·{:?}), rotation by 90°", p.axis),
                    format!("v' = q·v·q⁻¹ = {}", fmt_vec_r(&out)),
                ],
                formulas: vec!["v' = q·v·q⁻¹, |q| = 1".into()],
                units: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mathgen::CheckValue;
    use crate::mathgen::problems::Problem;

    fn graphics(
        kind: GraphicsKind,
        axis: [i64; 3],
        angle_deg: i64,
        point: [i64; 3],
    ) -> GraphicsProblem {
        GraphicsProblem {
            kind,
            axis,
            angle_deg,
            point,
            translate: [0, 0, 0],
            q1: [1, 0, 0, 0],
            q2: [1, 0, 0, 0],
            fov_y_deg: 0.0,
            width_px: 0,
            height_px: 0,
        }
    }

    #[test]
    fn quarter_turn_about_z_is_integer() {
        let p = Problem::Graphics(graphics(
            GraphicsKind::RotationMatrix,
            [0, 0, 1],
            90,
            [2, 3, 5],
        ));
        match p.solve() {
            Ok(s) => assert_eq!(s.answer, "R·p = (-3, 2, 5)"),
            Err(e) => panic!("задача должна решаться: {e}"),
        }
    }

    #[test]
    fn rotation_by_180_about_x_flips_y_and_z() {
        let p = Problem::Graphics(graphics(
            GraphicsKind::RotationMatrix,
            [1, 0, 0],
            180,
            [1, 2, 3],
        ));
        match p.solve() {
            Ok(s) => assert_eq!(s.answer, "R·p = (1, -2, -3)"),
            Err(e) => panic!("задача должна решаться: {e}"),
        }
    }

    #[test]
    fn non_quarter_turn_is_rejected() {
        let p = Problem::Graphics(graphics(
            GraphicsKind::RotationMatrix,
            [0, 0, 1],
            45,
            [1, 0, 0],
        ));
        assert!(p.solve().is_err());
    }

    #[test]
    fn quaternion_product_is_exact() {
        let mut g = graphics(GraphicsKind::QuaternionProduct, [0, 0, 1], 0, [0, 0, 0]);
        g.q1 = [1, 2, 3, 4];
        g.q2 = [5, 6, 7, 8];
        let p = Problem::Graphics(g);
        // Гамильтон: w = w₁w₂−x₁x₂−y₁y₂−z₁z₂, x = w₁x₂+x₁w₂+y₁z₂−z₁y₂,
        // y = w₁y₂−x₁z₂+y₁w₂+z₁x₂, z = w₁z₂+x₁y₂−y₁x₂+z₁w₂.
        // w = 5−12−21−32 = −60; x = 6+10+24−28 = 12; y = 7−16+15+24 = 30;
        // z = 8+14−18+20 = 24.
        match p.solve() {
            Ok(s) => assert_eq!(s.answer, "q1*q2 = (-60, 12, 30, 24)"),
            Err(e) => panic!("задача должна решаться: {e}"),
        }
    }

    #[test]
    fn perspective_projection_hits_principal_point_on_axis() {
        let mut g = graphics(
            GraphicsKind::PerspectiveProjection,
            [0, 0, 0],
            0,
            [0, 0, 1000],
        );
        g.fov_y_deg = 60.0;
        g.width_px = 640;
        g.height_px = 480;
        let p = Problem::Graphics(g);
        match p.solve() {
            Ok(s) => match s.value {
                CheckValue::Reals { values, .. } => {
                    assert!((values[0] - 320.0).abs() < 1e-9);
                    assert!((values[1] - 240.0).abs() < 1e-9);
                }
                other => panic!("ожидался Reals, получено {other:?}"),
            },
            Err(e) => panic!("задача должна решаться: {e}"),
        }
    }

    #[test]
    fn camera_intrinsics_matches_fov_definition() {
        let mut g = graphics(GraphicsKind::CameraIntrinsics, [0, 0, 0], 0, [0, 0, 0]);
        g.fov_y_deg = 90.0;
        g.height_px = 480;
        let p = Problem::Graphics(g);
        // f = 240 / tan(45°) = 240
        match p.solve() {
            Ok(s) => match s.value {
                CheckValue::Scalar { value, .. } => assert!((value - 240.0).abs() < 1e-6),
                other => panic!("ожидался Scalar, получено {other:?}"),
            },
            Err(e) => panic!("задача должна решаться: {e}"),
        }
    }
}
