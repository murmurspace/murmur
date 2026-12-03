//! Эталонные решатели задач (перевычисление ответа по входным данным).
//!
//! Здесь нет ни одного «заглушечного» ответа: каждая функция считает ответ по
//! формулам из SPEC §6 и возвращает его вместе с шагами решения. Именно эти
//! функции вызывает [`super::verify`], поэтому проверка не зависит от того, как
//! генератор построил задачу.

use super::exact::{Rational, integer_sqrt};
use super::helpers::{components, exact, integer, scalar};
use super::problems::{
    LinearKind, LinearProblem, PlaneKind, PlaneProblem, SolidKind, SolidProblem, TrigKind,
    TrigProblem, VectorKind, VectorProblem, fmt_i128_triple, fmt_term, fmt_vec_r,
};
use super::{Solved, fmt_r};
use crate::error::{DataError, Result};

// ---------------------------------------------------------------------------
// Точные значения sin/cos для «школьных» углов
// ---------------------------------------------------------------------------

/// Точное значение `sin` для углов, кратных 30° и 45°.
///
/// Возвращает пару `(приближение, точная запись)`; `None` для остальных углов —
/// тогда генератор обязан выбрать другой угол, а не подставлять приближение.
pub fn special_sin(deg: i64) -> Option<(f64, String)> {
    fn table(k: i64) -> Option<(f64, &'static str)> {
        match k {
            0 => Some((0.0, "0")),
            30 => Some((0.5, "1/2")),
            45 => Some((std::f64::consts::FRAC_1_SQRT_2, "sqrt(2)/2")),
            60 => Some(((3.0f64).sqrt() / 2.0, "sqrt(3)/2")),
            90 => Some((1.0, "1")),
            _ => None,
        }
    }
    let d = deg.rem_euclid(360);
    let (value, symbol, negative) = if d <= 90 {
        let (v, s) = table(d)?;
        (v, s, false)
    } else if d <= 180 {
        let (v, s) = table(180 - d)?;
        (v, s, false)
    } else if d <= 270 {
        let (v, s) = table(d - 180)?;
        (v, s, true)
    } else {
        let (v, s) = table(360 - d)?;
        (v, s, true)
    };
    Some(if negative {
        (-value, format!("-{symbol}"))
    } else {
        (value, symbol.to_string())
    })
}

/// Точное значение `cos` для углов, кратных 30° и 45°.
pub fn special_cos(deg: i64) -> Option<(f64, String)> {
    special_sin(deg + 90)
}

/// Рациональное значение `cos` там, где оно рационально (для точного закона
/// косинусов).
pub fn rational_cos(deg: i64) -> Option<Rational> {
    match deg.rem_euclid(360) {
        0 => Some(Rational::ONE),
        60 | 300 => Rational::new(1, 2).ok(),
        90 | 270 => Some(Rational::ZERO),
        120 | 240 => Rational::new(-1, 2).ok(),
        180 => Some(Rational::int(-1)),
        _ => None,
    }
}

fn dot3(a: &[i64; 3], b: &[i64; 3]) -> i128 {
    a[0] as i128 * b[0] as i128 + a[1] as i128 * b[1] as i128 + a[2] as i128 * b[2] as i128
}

// ---------------------------------------------------------------------------
// Векторы
// ---------------------------------------------------------------------------

/// Решить задачу на векторы.
pub(crate) fn solve_vector(p: &VectorProblem) -> Result<Solved> {
    let a = [p.a[0] as i128, p.a[1] as i128, p.a[2] as i128];
    let b = [p.b[0] as i128, p.b[1] as i128, p.b[2] as i128];
    let dot: i128 = (0..3).map(|i| a[i] * b[i]).sum();
    let aa: i128 = (0..3).map(|i| a[i] * a[i]).sum();
    let bb: i128 = (0..3).map(|i| b[i] * b[i]).sum();

    match p.kind {
        VectorKind::Dot => Ok(Solved {
            target: "a · b".into(),
            answer: format!("a · b = {dot}"),
            value: integer(dot),
            steps: vec![
                format!("a = {}, b = {}", fmt_i128_triple(p.a), fmt_i128_triple(p.b)),
                format!(
                    "a · b = ({})·({}) + ({})·({}) + ({})·({}) = {dot}",
                    p.a[0], p.b[0], p.a[1], p.b[1], p.a[2], p.b[2]
                ),
            ],
            formulas: vec!["a · b = Σ_i a_i·b_i".into()],
            units: None,
        }),

        VectorKind::Cross => {
            let cross = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let comps: Vec<Rational> = cross.iter().map(|v| Rational::int(*v)).collect();
            Ok(Solved {
                target: "a × b".into(),
                answer: format!("a × b = {}", fmt_vec_r(&comps)),
                value: components(comps),
                steps: vec![
                    "a × b = (a₂b₃ − a₃b₂, a₃b₁ − a₁b₃, a₁b₂ − a₂b₁)".into(),
                    format!("= ({}, {}, {})", cross[0], cross[1], cross[2]),
                ],
                formulas: vec!["a × b = (a₂b₃−a₃b₂, a₃b₁−a₁b₃, a₁b₂−a₂b₁)".into()],
                units: None,
            })
        }

        VectorKind::Norm => match integer_sqrt(aa) {
            Some(root) => Ok(Solved {
                target: "‖a‖".into(),
                answer: format!("‖a‖ = {root}"),
                value: integer(root),
                steps: vec![format!("‖a‖² = {aa}"), format!("‖a‖ = sqrt({aa}) = {root}")],
                formulas: vec!["‖a‖ = sqrt(a · a)".into()],
                units: None,
            }),
            None => {
                let root = (aa as f64).sqrt();
                Ok(Solved {
                    target: "‖a‖".into(),
                    answer: format!("‖a‖ = sqrt({aa}) ≈ {root:.6}"),
                    value: scalar(root, 1e-9),
                    steps: vec![
                        format!("‖a‖² = {aa}"),
                        format!("‖a‖ = sqrt({aa}) ≈ {root:.6}"),
                    ],
                    formulas: vec!["‖a‖ = sqrt(a · a)".into()],
                    units: None,
                })
            }
        },

        VectorKind::Angle => {
            let na = (aa as f64).sqrt();
            let nb = (bb as f64).sqrt();
            if !(na > 0.0) || !(nb > 0.0) {
                return Err(DataError::MathGen(
                    "угол с нулевым вектором не определён".into(),
                ));
            }
            let cos = (dot as f64 / (na * nb)).clamp(-1.0, 1.0);
            let deg = cos.acos().to_degrees();
            Ok(Solved {
                target: "∠(a, b)".into(),
                answer: format!("∠(a, b) ≈ {deg:.4}°"),
                value: scalar(deg, 1e-6),
                steps: vec![
                    format!("a · b = {dot}"),
                    format!("‖a‖ ≈ {na:.6}, ‖b‖ ≈ {nb:.6}"),
                    format!("cos θ = {dot} / ({na:.6}·{nb:.6}) ≈ {cos:.6}"),
                    format!("θ ≈ {deg:.4}°"),
                ],
                formulas: vec!["cos θ = (a · b) / (‖a‖·‖b‖)".into()],
                units: Some("deg".into()),
            })
        }

        VectorKind::Projection => {
            if bb == 0 {
                return Err(DataError::MathGen(
                    "проекция на нулевой вектор не определена".into(),
                ));
            }
            let comps: Vec<Rational> = (0..3)
                .map(|i| Rational::new(b[i] * dot, bb))
                .collect::<Result<Vec<_>>>()?;
            Ok(Solved {
                target: "proj_b(a)".into(),
                answer: format!("proj_b(a) = {}", fmt_vec_r(&comps)),
                value: components(comps.clone()),
                steps: vec![
                    format!("a · b = {dot}, ‖b‖² = {bb}"),
                    format!(
                        "proj_b(a) = ((a · b)/‖b‖²)·b = ({dot}/{bb})·{}",
                        fmt_i128_triple(p.b)
                    ),
                    format!("= {}", fmt_vec_r(&comps)),
                ],
                formulas: vec!["proj_b(a) = ((a · b)/(b · b))·b".into()],
                units: None,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Тригонометрия
// ---------------------------------------------------------------------------

/// Решить тригонометрическую задачу.
pub(crate) fn solve_trig(p: &TrigProblem) -> Result<Solved> {
    match p.kind {
        TrigKind::SinCos => {
            // Точные значения берутся из таблицы «школьных» углов; выражение
            // `a·sin θ + b·cos θ` проверяется численно (погрешность — только
            // округление последнего знака), а каждый шаг показывает, откуда
            // взялось слагаемое.
            let (sin_v, sin_sym) = special_sin(p.angle_deg).ok_or_else(|| {
                DataError::MathGen(format!(
                    "angle {}° has no exact sin/cos value in the table",
                    p.angle_deg
                ))
            })?;
            let (cos_v, cos_sym) = special_cos(p.angle_deg).ok_or_else(|| {
                DataError::MathGen(format!(
                    "angle {}° has no exact cos value in the table",
                    p.angle_deg
                ))
            })?;
            let (a, b) = (p.a, p.b);
            let value = a as f64 * sin_v + b as f64 * cos_v;
            let (term, deg) = (fmt_term(b), p.angle_deg);
            Ok(Solved {
                target: format!("{a}·sin({deg}°) {term}·cos({deg}°)"),
                answer: format!(
                    "{a}·sin({deg}°) {term}·cos({deg}°) = {a}·({sin_sym}) {term}·({cos_sym}) ≈ \
                     {value:.6}"
                ),
                value: scalar(value, 1e-9),
                steps: vec![
                    format!("sin({deg}°) = {sin_sym} ≈ {sin_v:.6}"),
                    format!("cos({deg}°) = {cos_sym} ≈ {cos_v:.6}"),
                    format!("{a}·({sin_sym}) {term}·({cos_sym}) ≈ {value:.6}"),
                ],
                formulas: vec![
                    "sin²x + cos²x = 1".into(),
                    "exact sin/cos at 30°, 45°, 60° and the symmetric angles".into(),
                ],
                units: None,
            })
        }

        TrigKind::Tan => {
            let (sin_v, sin_sym) = special_sin(p.angle_deg).ok_or_else(|| {
                DataError::MathGen(format!(
                    "tan {}° is not in the exact-value table",
                    p.angle_deg
                ))
            })?;
            let (cos_v, cos_sym) = special_cos(p.angle_deg).ok_or_else(|| {
                DataError::MathGen(format!(
                    "tan {}° is not in the exact-value table",
                    p.angle_deg
                ))
            })?;
            if cos_v.abs() < 1e-12 {
                return Err(DataError::MathGen(format!(
                    "tan {}° is undefined (cos = 0)",
                    p.angle_deg
                )));
            }
            let tan_v = sin_v / cos_v;
            let (a, b) = (p.a, p.b);
            let value = a as f64 * tan_v + b as f64;
            let (term, deg) = (fmt_term(b), p.angle_deg);
            Ok(Solved {
                target: format!("{a}·tan({deg}°) {term}"),
                answer: format!(
                    "{a}·tan({deg}°) {term} = {a}·({sin_sym} / {cos_sym}) {term} ≈ {value:.6}"
                ),
                value: scalar(value, 1e-9),
                steps: vec![
                    format!("sin({deg}°) = {sin_sym} ≈ {sin_v:.6}"),
                    format!("cos({deg}°) = {cos_sym} ≈ {cos_v:.6}"),
                    format!("tan({deg}°) = sin / cos ≈ {tan_v:.6}"),
                    format!("{a}·{tan_v:.6} {term} ≈ {value:.6}"),
                ],
                formulas: vec!["tan x = sin x / cos x".into()],
                units: None,
            })
        }

        TrigKind::DegToRad => {
            // Второй параметр вида — минуты угла (0..59): «37° 45′» даёт
            // 21 600 различных углов вместо 24 «школьных».
            let deg = p.angle_deg;
            let min = p.b.clamp(0, 59);
            let total = deg as f64 + min as f64 / 60.0;
            let rad = total * std::f64::consts::PI / 180.0;
            Ok(Solved {
                target: "radians".into(),
                answer: format!("{deg}° {min}′ = {rad:.6} rad"),
                value: scalar(rad, 1e-12),
                steps: vec![
                    format!("{deg}° {min}′ = {total}°"),
                    format!("{total}·π/180 ≈ {rad:.6} rad"),
                ],
                formulas: vec!["d° = d·π/180 rad".into()],
                units: Some("rad".into()),
            })
        }

        TrigKind::LawOfCosines => {
            let a = p.a as i128;
            let b = p.b as i128;
            if a <= 0 || b <= 0 {
                return Err(DataError::MathGen("sides must be > 0".into()));
            }
            match rational_cos(p.angle_deg) {
                Some(cos) => {
                    let two_ab_cos = Rational::int(2 * a * b).mul(&cos)?;
                    let c2 = Rational::int(a * a)
                        .add(&Rational::int(b * b))?
                        .sub(&two_ab_cos)?;
                    Ok(Solved {
                        target: "c²".into(),
                        answer: format!("c² = {}", c2.format()),
                        value: exact(c2),
                        steps: vec![
                            "c² = a² + b² − 2ab·cos γ".into(),
                            format!("a² = {}, b² = {}", a * a, b * b),
                            format!(
                                "2ab·cos γ = 2·{a}·{b}·({}) = {}",
                                cos.format(),
                                two_ab_cos.format()
                            ),
                            format!("c² = {}", c2.format()),
                        ],
                        formulas: vec!["c² = a² + b² − 2ab·cos γ".into()],
                        units: Some("cm^2".into()),
                    })
                }
                None => {
                    // Угол не из таблицы точных значений — считаем в `f64` с
                    // допуском. Если угол всё же «школьный» (30°, 45°, …),
                    // берём табличное значение: так строка решения честнее.
                    let (cos_v, cos_sym) = match special_cos(p.angle_deg) {
                        Some((value, symbol)) => (value, symbol),
                        None => {
                            let value = (p.angle_deg as f64).to_radians().cos();
                            (value, format!("{value:.6}"))
                        }
                    };
                    let c2 = (a * a + b * b) as f64 - 2.0 * (a * b) as f64 * cos_v;
                    Ok(Solved {
                        target: "c²".into(),
                        answer: format!("c² ≈ {c2:.6}"),
                        value: scalar(c2, 1e-6),
                        steps: vec![
                            "c² = a² + b² − 2ab·cos γ".into(),
                            format!("cos {}° = {cos_sym} ≈ {cos_v:.6}", p.angle_deg),
                            format!("c² ≈ {c2:.6}"),
                        ],
                        formulas: vec!["c² = a² + b² − 2ab·cos γ".into()],
                        units: Some("cm^2".into()),
                    })
                }
            }
        }

        TrigKind::Pythagoras => {
            let a = p.a as i128;
            let b = p.b as i128;
            if a <= 0 || b <= 0 {
                return Err(DataError::MathGen("катеты должны быть > 0".into()));
            }
            let c2 = a * a + b * b;
            let root = integer_sqrt(c2);
            Ok(Solved {
                target: "c²".into(),
                answer: match root {
                    Some(c) => format!("c² = {c2}, c = {c}"),
                    None => format!("c² = {c2}, c ≈ {:.6}", (c2 as f64).sqrt()),
                },
                value: integer(c2),
                steps: vec![
                    format!("c² = {a}² + {b}² = {c2}"),
                    match root {
                        Some(c) => format!("c = sqrt({c2}) = {c}"),
                        None => format!("c = sqrt({c2}) ≈ {:.6}", (c2 as f64).sqrt()),
                    },
                ],
                formulas: vec!["c² = a² + b²".into()],
                units: Some("cm^2".into()),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Линейная алгебра
// ---------------------------------------------------------------------------

fn matrix_2x2(p: &LinearProblem) -> Result<[[i64; 2]; 2]> {
    if p.rows.len() != 2 || p.rows[0].len() != 2 || p.rows[1].len() != 2 {
        return Err(DataError::MathGen(format!(
            "ожидалась матрица 2×2, получено {} строк",
            p.rows.len()
        )));
    }
    Ok([[p.rows[0][0], p.rows[0][1]], [p.rows[1][0], p.rows[1][1]]])
}

fn matrix_3x3(p: &LinearProblem) -> Result<[[i64; 3]; 3]> {
    if p.rows.len() != 3 || p.rows.iter().any(|r| r.len() != 3) {
        return Err(DataError::MathGen(format!(
            "ожидалась матрица 3×3, получено {} строк",
            p.rows.len()
        )));
    }
    Ok([
        [p.rows[0][0], p.rows[0][1], p.rows[0][2]],
        [p.rows[1][0], p.rows[1][1], p.rows[1][2]],
        [p.rows[2][0], p.rows[2][1], p.rows[2][2]],
    ])
}

/// Решить задачу линейной алгебры.
pub(crate) fn solve_linear(p: &LinearProblem) -> Result<Solved> {
    match p.kind {
        LinearKind::Det2 => {
            let m = matrix_2x2(p)?;
            let det = m[0][0] as i128 * m[1][1] as i128 - m[0][1] as i128 * m[1][0] as i128;
            Ok(Solved {
                target: "det".into(),
                answer: format!("det = {det}"),
                value: integer(det),
                steps: vec![
                    format!(
                        "det = ({})·({}) − ({})·({})",
                        m[0][0], m[1][1], m[0][1], m[1][0]
                    ),
                    format!("det = {det}"),
                ],
                formulas: vec!["det [[a,b],[c,d]] = ad − bc".into()],
                units: None,
            })
        }
        LinearKind::Det3 => {
            let m = matrix_3x3(p)?;
            let (a, b, c) = (m[0][0] as i128, m[0][1] as i128, m[0][2] as i128);
            let (d, e, f) = (m[1][0] as i128, m[1][1] as i128, m[1][2] as i128);
            let (g, h, i) = (m[2][0] as i128, m[2][1] as i128, m[2][2] as i128);
            let minor1 = e * i - f * h;
            let minor2 = d * i - f * g;
            let minor3 = d * h - e * g;
            let det = a * minor1 - b * minor2 + c * minor3;
            Ok(Solved {
                target: "det".into(),
                answer: format!("det = {det}"),
                value: integer(det),
                steps: vec![
                    "det = a·M₁₁ − b·M₁₂ + c·M₁₃ (cofactor expansion along the first row)".into(),
                    format!("M₁₁ = {minor1}, M₁₂ = {minor2}, M₁₃ = {minor3}"),
                    format!("det = {a}·{minor1} − {b}·{minor2} + {c}·{minor3} = {det}"),
                ],
                formulas: vec!["det M = a(ei − fh) − b(di − fg) + c(dh − eg)".into()],
                units: None,
            })
        }
        LinearKind::Inverse2 => {
            let m = matrix_2x2(p)?;
            let det = m[0][0] as i128 * m[1][1] as i128 - m[0][1] as i128 * m[1][0] as i128;
            if det == 0 {
                return Err(DataError::MathGen(
                    "матрица вырождена: обратной не существует".into(),
                ));
            }
            let comps = vec![
                Rational::new(m[1][1] as i128, det)?,
                Rational::new(-(m[0][1] as i128), det)?,
                Rational::new(-(m[1][0] as i128), det)?,
                Rational::new(m[0][0] as i128, det)?,
            ];
            Ok(Solved {
                target: "M⁻¹".into(),
                answer: format!(
                    "M⁻¹ = [[{}, {}], [{}, {}]]",
                    fmt_r(&comps[0]),
                    fmt_r(&comps[1]),
                    fmt_r(&comps[2]),
                    fmt_r(&comps[3])
                ),
                value: components(comps),
                steps: vec![
                    format!("det = {det}"),
                    "M⁻¹ = (1/det)·[[d, −b], [−c, a]]".into(),
                    format!(
                        "M⁻¹ = (1/{det})·[[{}, {}], [{}, {}]]",
                        m[1][1], -m[0][1], -m[1][0], m[0][0]
                    ),
                ],
                formulas: vec!["M⁻¹ = (1/det M)·adj(M)".into()],
                units: None,
            })
        }
        LinearKind::Solve2 => {
            let m = matrix_2x2(p)?;
            if p.rhs.len() != 2 {
                return Err(DataError::MathGen(
                    "для Solve2 нужна правая часть длины 2".into(),
                ));
            }
            let det = m[0][0] as i128 * m[1][1] as i128 - m[0][1] as i128 * m[1][0] as i128;
            if det == 0 {
                return Err(DataError::MathGen(
                    "система вырождена: единственного решения нет".into(),
                ));
            }
            let e = p.rhs[0] as i128;
            let f = p.rhs[1] as i128;
            let x = Rational::new(e * m[1][1] as i128 - m[0][1] as i128 * f, det)?;
            let y = Rational::new(m[0][0] as i128 * f - e * m[1][0] as i128, det)?;
            Ok(Solved {
                target: "(x, y)".into(),
                answer: format!("(x, y) = ({}, {})", x.format(), y.format()),
                value: components(vec![x, y]),
                steps: vec![
                    format!("det = {det}"),
                    format!(
                        "x = (e·d − b·f)/det = ({e}·{} − {}·{f}) / {det}",
                        m[1][1], m[0][1]
                    ),
                    format!(
                        "y = (a·f − e·c)/det = ({}·{f} − {e}·{}) / {det}",
                        m[0][0], m[1][0]
                    ),
                    format!("(x, y) = ({}, {})", x.format(), y.format()),
                ],
                formulas: vec!["x = det Mₓ / det M, y = det M_y / det M (Cramer's rule)".into()],
                units: None,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Планиметрия
// ---------------------------------------------------------------------------

/// Решить планиметрическую задачу.
pub(crate) fn solve_plane(p: &PlaneProblem) -> Result<Solved> {
    match p.kind {
        PlaneKind::Shoelace => {
            if p.points.len() != 3 {
                return Err(DataError::MathGen(format!(
                    "шнуровка: нужно 3 вершины, получено {}",
                    p.points.len()
                )));
            }
            let pts = &p.points;
            let twice: i128 = (0..3)
                .map(|i| {
                    let a = pts[i];
                    let b = pts[(i + 1) % 3];
                    a[0] as i128 * b[1] as i128 - b[0] as i128 * a[1] as i128
                })
                .sum();
            if twice == 0 {
                return Err(DataError::MathGen(
                    "вершины коллинеарны: площадь равна нулю".into(),
                ));
            }
            let area = Rational::new(twice.abs(), 2)?;
            Ok(Solved {
                target: "area".into(),
                answer: format!("S = {} cm²", area.format()),
                value: exact(area),
                steps: vec![
                    format!("2S = |Σ (x_i·y_{{i+1}} − x_{{i+1}}·y_i)| = |{twice}|"),
                    format!("S = {} cm²", area.format()),
                ],
                formulas: vec!["S = ½·|Σ (x_i·y_{i+1} − x_{i+1}·y_i)|".into()],
                units: Some("cm^2".into()),
            })
        }
        PlaneKind::RightTriangleArea => {
            if p.a <= 0 || p.b <= 0 {
                return Err(DataError::MathGen("катеты должны быть > 0".into()));
            }
            let area = Rational::new(p.a as i128 * p.b as i128, 2)?;
            Ok(Solved {
                target: "area".into(),
                answer: format!("S = {} cm²", area.format()),
                value: exact(area),
                steps: vec![
                    format!("S = ½·a·b = ½·{}·{}", p.a, p.b),
                    format!("S = {} cm²", area.format()),
                ],
                formulas: vec!["S = ½·a·b".into()],
                units: Some("cm^2".into()),
            })
        }
        PlaneKind::CircleArea => {
            if p.a <= 0 {
                return Err(DataError::MathGen("радиус должен быть > 0".into()));
            }
            let r = p.a as f64;
            let area = std::f64::consts::PI * r * r;
            Ok(Solved {
                target: "area".into(),
                answer: format!("S = π·{r}² ≈ {area:.6} cm²"),
                value: scalar(area, 1e-9),
                steps: vec![format!("S = π·r² = π·{r}²"), format!("S ≈ {area:.6} cm²")],
                formulas: vec!["S = π·r²".into()],
                units: Some("cm^2".into()),
            })
        }
        PlaneKind::SimilarTriangle => {
            if p.a <= 0 || p.b <= 0 || p.c <= 0 {
                return Err(DataError::MathGen("стороны должны быть > 0".into()));
            }
            let x = Rational::new(p.b as i128 * p.c as i128, p.a as i128)?;
            Ok(Solved {
                target: "x".into(),
                answer: format!("x = {} cm", x.format()),
                value: exact(x),
                steps: vec![
                    format!("similarity ratio k = {} / {}", p.c, p.a),
                    format!("x = b·k = {}·{}/{} = {}", p.b, p.c, p.a, x.format()),
                ],
                formulas: vec!["a / c = b / x ⇒ x = b·c / a".into()],
                units: Some("cm".into()),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Стереометрия
// ---------------------------------------------------------------------------

/// Решить стереометрическую задачу.
pub(crate) fn solve_solid(p: &SolidProblem) -> Result<Solved> {
    match p.kind {
        SolidKind::BoxVolume => {
            if p.a <= 0 || p.b <= 0 || p.c <= 0 {
                return Err(DataError::MathGen("рёбра должны быть > 0".into()));
            }
            let volume = p.a as i128 * p.b as i128 * p.c as i128;
            Ok(Solved {
                target: "volume".into(),
                answer: format!("V = {volume} cm³"),
                value: integer(volume),
                steps: vec![
                    format!("V = a·b·c = {}·{}·{}", p.a, p.b, p.c),
                    format!("V = {volume} cm³"),
                ],
                formulas: vec!["V = a·b·c".into()],
                units: Some("cm^3".into()),
            })
        }
        SolidKind::BoxSurface => {
            if p.a <= 0 || p.b <= 0 || p.c <= 0 {
                return Err(DataError::MathGen("рёбра должны быть > 0".into()));
            }
            let (a, b, c) = (p.a as i128, p.b as i128, p.c as i128);
            let area = 2 * (a * b + b * c + a * c);
            Ok(Solved {
                target: "surface area".into(),
                answer: format!("S = {area} cm²"),
                value: integer(area),
                steps: vec![
                    format!(
                        "S = 2(ab + bc + ac) = 2({}·{} + {}·{} + {}·{})",
                        p.a, p.b, p.b, p.c, p.a, p.c
                    ),
                    format!("S = {area} cm²"),
                ],
                formulas: vec!["S = 2(ab + bc + ac)".into()],
                units: Some("cm^2".into()),
            })
        }
        SolidKind::BoxDiagonal => {
            if p.a <= 0 || p.b <= 0 || p.c <= 0 {
                return Err(DataError::MathGen("рёбра должны быть > 0".into()));
            }
            let sq = (p.a as i128).pow(2) + (p.b as i128).pow(2) + (p.c as i128).pow(2);
            let d = (sq as f64).sqrt();
            let root = integer_sqrt(sq);
            Ok(Solved {
                target: "diagonal".into(),
                answer: match root {
                    Some(root) => format!("d = {root} cm"),
                    None => format!("d = sqrt({sq}) ≈ {d:.6} cm"),
                },
                value: match root {
                    Some(root) => integer(root),
                    None => scalar(d, 1e-9),
                },
                steps: vec![
                    format!("d² = a² + b² + c² = {sq}"),
                    format!("d ≈ {d:.6} cm"),
                ],
                formulas: vec!["d = sqrt(a² + b² + c²)".into()],
                units: Some("cm".into()),
            })
        }
        SolidKind::SphereVolume => {
            if p.a <= 0 {
                return Err(DataError::MathGen("радиус должен быть > 0".into()));
            }
            let r = p.a as f64;
            let volume = 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
            Ok(Solved {
                target: "volume".into(),
                answer: format!("V = (4/3)·π·{r}³ ≈ {volume:.6} cm³"),
                value: scalar(volume, 1e-6),
                steps: vec![
                    format!("V = (4/3)·π·r³ = (4/3)·π·{r}³"),
                    format!("V ≈ {volume:.6} cm³"),
                ],
                formulas: vec!["V = (4/3)·π·r³".into()],
                units: Some("cm^3".into()),
            })
        }
        SolidKind::CylinderVolume => {
            if p.a <= 0 || p.b <= 0 {
                return Err(DataError::MathGen("радиус и высота должны быть > 0".into()));
            }
            let (r, h) = (p.a as f64, p.b as f64);
            let volume = std::f64::consts::PI * r * r * h;
            Ok(Solved {
                target: "volume".into(),
                answer: format!("V = π·r²·h = π·{r}²·{h} ≈ {volume:.6} cm³"),
                value: scalar(volume, 1e-6),
                steps: vec![
                    format!("V = π·r²·h = π·{r}²·{h}"),
                    format!("V ≈ {volume:.6} cm³"),
                ],
                formulas: vec!["V = π·r²·h".into()],
                units: Some("cm^3".into()),
            })
        }
        SolidKind::ConeVolume => {
            if p.a <= 0 || p.b <= 0 {
                return Err(DataError::MathGen("радиус и высота должны быть > 0".into()));
            }
            let (r, h) = (p.a as f64, p.b as f64);
            let volume = std::f64::consts::PI * r * r * h / 3.0;
            Ok(Solved {
                target: "volume".into(),
                answer: format!("V = (1/3)·π·r²·h ≈ {volume:.6} cm³"),
                value: scalar(volume, 1e-6),
                steps: vec![
                    format!("V = (1/3)·π·r²·h = (1/3)·π·{r}²·{h}"),
                    format!("V ≈ {volume:.6} cm³"),
                ],
                formulas: vec!["V = (1/3)·π·r²·h".into()],
                units: Some("cm^3".into()),
            })
        }
    }
}

/// Точка-вектор для проверки: сумма компонент (используется в тестах).
#[cfg(test)]
fn sum_components(value: &crate::mathgen::CheckValue) -> Option<Rational> {
    // Импорт локальный: тип нужен только этому тестовому хелперу, который живёт
    // вне `mod tests` и потому не видит импортов оттуда.
    use crate::mathgen::CheckValue;
    match value {
        CheckValue::Components { values } => {
            let mut acc = Rational::ZERO;
            for v in values {
                acc = acc.add(v).ok()?;
            }
            Some(acc)
        }
        _ => None,
    }
}

/// Проверка «длина dot3» используется в тестах модуля.
pub fn dot3_for_tests(a: [i64; 3], b: [i64; 3]) -> i128 {
    dot3(&a, &b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mathgen::CheckValue;
    use crate::mathgen::problems::Problem;

    fn solved(problem: &Problem) -> Solved {
        match problem.solve() {
            Ok(s) => s,
            Err(e) => panic!("задача должна решаться: {e}"),
        }
    }

    #[test]
    fn dot_and_cross_are_exact() {
        let p = Problem::Vector(VectorProblem {
            kind: VectorKind::Dot,
            a: [1, 2, 3],
            b: [4, -5, 6],
        });
        assert_eq!(solved(&p).answer, "a · b = 12");

        let p = Problem::Vector(VectorProblem {
            kind: VectorKind::Cross,
            a: [1, 0, 0],
            b: [0, 1, 0],
        });
        assert_eq!(solved(&p).answer, "a × b = (0, 0, 1)");
    }

    #[test]
    fn angle_of_orthogonal_vectors_is_90_degrees() {
        let p = Problem::Vector(VectorProblem {
            kind: VectorKind::Angle,
            a: [1, 0, 0],
            b: [0, 1, 0],
        });
        match solved(&p).value {
            CheckValue::Scalar { value, .. } => assert!((value - 90.0).abs() < 1e-9),
            other => panic!("ожидался Scalar, получено {other:?}"),
        }
    }

    #[test]
    fn norm_of_pythagorean_vector_is_integer() {
        let p = Problem::Vector(VectorProblem {
            kind: VectorKind::Norm,
            a: [3, 4, 0],
            b: [0, 0, 0],
        });
        match solved(&p).value {
            CheckValue::Integer { value } => assert_eq!(value, 5),
            other => panic!("ожидался Integer, получено {other:?}"),
        }
    }

    #[test]
    fn law_of_cosines_is_exact_for_60_degrees() {
        let p = Problem::Trig(TrigProblem {
            kind: TrigKind::LawOfCosines,
            angle_deg: 60,
            a: 5,
            b: 7,
        });
        // c² = 25 + 49 − 2·5·7·(1/2) = 74 − 35 = 39
        match solved(&p).value {
            CheckValue::Exact { value } => assert_eq!(value.format(), "39"),
            other => panic!("ожидался Exact, получено {other:?}"),
        }
    }

    #[test]
    fn sin_of_30_is_exactly_one_half() {
        // `SinCos` — выражение `a·sin θ + b·cos θ`: при `a = 2`, `b = 0` и θ = 30°
        // получается ровно 1, потому что в таблице sin 30° = 1/2, а не 0.4999…
        let p = Problem::Trig(TrigProblem {
            kind: TrigKind::SinCos,
            angle_deg: 30,
            a: 2,
            b: 0,
        });
        match solved(&p).value {
            CheckValue::Scalar { value, .. } => assert!((value - 1.0).abs() < 1e-12),
            other => panic!("ожидался Scalar, получено {other:?}"),
        }
        // Таблица точных значений — источник этого ответа.
        match special_sin(30) {
            Some((value, symbol)) => {
                assert!((value - 0.5).abs() < 1e-12);
                assert_eq!(symbol, "1/2");
            }
            None => panic!("sin 30° должен быть в таблице"),
        }
        match special_cos(30) {
            Some((value, symbol)) => {
                assert!((value - (3.0f64).sqrt() / 2.0).abs() < 1e-12);
                assert_eq!(symbol, "sqrt(3)/2");
            }
            None => panic!("cos 30° должен быть в таблице"),
        }
    }

    #[test]
    fn inverse_of_2x2_is_exact_fractions() {
        let p = Problem::Linear(LinearProblem {
            kind: LinearKind::Inverse2,
            rows: vec![vec![4, 7], vec![2, 6]],
            rhs: vec![],
        });
        // det = 24 − 14 = 10; inverse = (1/10)·[[6, −7], [−2, 4]]
        match solved(&p).value {
            CheckValue::Components { values } => {
                let rendered: Vec<String> = values.iter().map(|v| v.format()).collect();
                assert_eq!(rendered, vec!["3/5", "-7/10", "-1/5", "2/5"]);
            }
            other => panic!("ожидался Components, получено {other:?}"),
        }
    }

    #[test]
    fn degenerate_inverse_is_an_error() {
        let p = Problem::Linear(LinearProblem {
            kind: LinearKind::Inverse2,
            rows: vec![vec![1, 2], vec![2, 4]],
            rhs: vec![],
        });
        assert!(p.solve().is_err());
    }

    #[test]
    fn solve2_matches_hand_computation() {
        // 2x + 3y = 13; 4x − y = 5  ⇒  x = 2, y = 3
        let p = Problem::Linear(LinearProblem {
            kind: LinearKind::Solve2,
            rows: vec![vec![2, 3], vec![4, -1]],
            rhs: vec![13, 5],
        });
        match solved(&p).value {
            CheckValue::Components { values } => {
                assert_eq!(values[0].format(), "2");
                assert_eq!(values[1].format(), "3");
            }
            other => panic!("ожидался Components, получено {other:?}"),
        }
    }

    #[test]
    fn shoelace_area_matches_known_triangle() {
        let p = Problem::Plane(PlaneProblem {
            kind: PlaneKind::Shoelace,
            a: 0,
            b: 0,
            c: 0,
            points: vec![[0, 0], [4, 0], [0, 3]],
        });
        match solved(&p).value {
            CheckValue::Exact { value } => assert_eq!(value.format(), "6"),
            other => panic!("ожидался Exact, получено {other:?}"),
        }
    }

    #[test]
    fn box_surface_and_diagonal_are_consistent() {
        let p = Problem::Solid(SolidProblem {
            kind: SolidKind::BoxSurface,
            a: 2,
            b: 3,
            c: 4,
        });
        match solved(&p).value {
            CheckValue::Integer { value } => assert_eq!(value, 52),
            other => panic!("ожидался Integer, получено {other:?}"),
        }
        let d = Problem::Solid(SolidProblem {
            kind: SolidKind::BoxDiagonal,
            a: 2,
            b: 3,
            c: 6,
        });
        // 4 + 9 + 36 = 49 ⇒ d = 7
        match solved(&d).value {
            CheckValue::Integer { value } => assert_eq!(value, 7),
            other => panic!("ожидался Integer, получено {other:?}"),
        }
    }

    #[test]
    fn components_sum_roundtrip() {
        let v = CheckValue::Components {
            values: vec![Rational::new(1, 2).unwrap_or(Rational::ONE)],
        };
        assert!(sum_components(&v).is_some());
        assert_eq!(dot3_for_tests([1, 2, 3], [4, 5, 6]), 32);
    }
}
