//! Типы математических задач и их формулировки.
//!
//! Разделение обязанностей:
//!
//! * [`Problem`] — структура задачи, попадающая в `MathTask::given`;
//! * [`Problem::solve`] — **перевычисление** ответа по `given`, независимое от
//!   генератора (генератор выбирает параметры, решатель считает ответ);
//! * [`super::verify`] — сверяет результат `solve` с сохранённым эталоном.
//!
//! Такое разделение даёт то, что нужно для RLVR: даже если генератор ошибётся в
//! формулировке, проверка не «подыграет» ему — она пересчитает ответ с нуля по
//! тем же входным данным.
//!
//! SymPy здесь не используется: сверка с SymPy — оффлайн-процедура (см.
//! комментарий в [`super::verify`]).

use serde::{Deserialize, Serialize};

use super::MathCategory;
use super::Solved;
use super::exact::Rational;
use super::graphics::solve_graphics;
use super::solve::{solve_linear, solve_plane, solve_solid, solve_trig, solve_vector};
use crate::error::Result;

/// Форматирование целочисленной тройки.
pub(crate) fn fmt_i128_triple(v: [i64; 3]) -> String {
    format!("({}, {}, {})", v[0], v[1], v[2])
}

/// Форматирование набора рациональных компонент как `(a, b, c)`.
pub(crate) fn fmt_vec_r(values: &[Rational]) -> String {
    let inner: Vec<String> = values.iter().map(|v| v.format()).collect();
    format!("({})", inner.join(", "))
}

// ---------------------------------------------------------------------------
// Векторы
// ---------------------------------------------------------------------------

/// Операция над векторами.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorKind {
    /// Скалярное произведение.
    Dot,
    /// Векторное произведение.
    Cross,
    /// Длина вектора.
    Norm,
    /// Угол между векторами.
    Angle,
    /// Проекция `a` на `b`.
    Projection,
}

/// Задача на векторы в `Z³` (целые координаты дают точный ответ).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorProblem {
    /// Операция.
    pub kind: VectorKind,
    /// Первый вектор.
    pub a: [i64; 3],
    /// Второй вектор.
    pub b: [i64; 3],
}

// ---------------------------------------------------------------------------
// Тригонометрия
// ---------------------------------------------------------------------------

/// Тип тригонометрической задачи.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrigKind {
    /// `sin` и `cos` «школьного» угла.
    SinCos,
    /// `tan` «школьного» угла.
    Tan,
    /// Перевод градусов в радианы.
    DegToRad,
    /// Закон косинусов: `c² = a² + b² − 2ab·cos γ`.
    LawOfCosines,
    /// Теорема Пифагора: `c² = a² + b²`.
    Pythagoras,
}

/// Тригонометрическая задача.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrigProblem {
    /// Тип задачи.
    pub kind: TrigKind,
    /// Угол в градусах.
    pub angle_deg: i64,
    /// Первая сторона.
    pub a: i64,
    /// Вторая сторона.
    pub b: i64,
}

// ---------------------------------------------------------------------------
// Линейная алгебра
// ---------------------------------------------------------------------------

/// Тип задачи линейной алгебры.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearKind {
    /// Определитель 2×2.
    Det2,
    /// Определитель 3×3.
    Det3,
    /// Обратная матрица 2×2.
    Inverse2,
    /// Решение системы 2×2.
    Solve2,
}

/// Задача линейной алгебры: матрица по строкам и правая часть.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearProblem {
    /// Тип задачи.
    pub kind: LinearKind,
    /// Матрица по строкам (2×2 или 3×3 в зависимости от `kind`).
    pub rows: Vec<Vec<i64>>,
    /// Правая часть (для `Solve2`).
    #[serde(default)]
    pub rhs: Vec<i64>,
}

// ---------------------------------------------------------------------------
// Планиметрия
// ---------------------------------------------------------------------------

/// Тип планиметрической задачи.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaneKind {
    /// Площадь треугольника по формуле шнуровки.
    Shoelace,
    /// Площадь прямоугольного треугольника по катетам.
    RightTriangleArea,
    /// Площадь круга.
    CircleArea,
    /// Неизвестная сторона подобных треугольников.
    SimilarTriangle,
}

/// Планиметрическая задача (координаты и длины — целые сантиметры).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaneProblem {
    /// Тип задачи.
    pub kind: PlaneKind,
    /// Первый параметр (катет/радиус/сторона).
    pub a: i64,
    /// Второй параметр.
    pub b: i64,
    /// Третий параметр (коэффициент подобия и т.п.).
    pub c: i64,
    /// Точки для формулы шнуровки.
    #[serde(default)]
    pub points: Vec<[i64; 2]>,
}

// ---------------------------------------------------------------------------
// Стереометрия
// ---------------------------------------------------------------------------

/// Тип стереометрической задачи.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolidKind {
    /// Объём прямоугольного параллелепипеда.
    BoxVolume,
    /// Площадь поверхности параллелепипеда.
    BoxSurface,
    /// Диагональ параллелепипеда.
    BoxDiagonal,
    /// Объём шара.
    SphereVolume,
    /// Объём цилиндра.
    CylinderVolume,
    /// Объём конуса.
    ConeVolume,
}

/// Стереометрическая задача (длины — целые сантиметры).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolidProblem {
    /// Тип задачи.
    pub kind: SolidKind,
    /// Первый линейный размер.
    pub a: i64,
    /// Второй линейный размер.
    pub b: i64,
    /// Третий линейный размер.
    pub c: i64,
}

// ---------------------------------------------------------------------------
// 3D-графика
// ---------------------------------------------------------------------------

/// Тип задачи по 3D-графике.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphicsKind {
    /// Поворот точки на 90°/180°/270° вокруг координатной оси.
    RotationMatrix,
    /// Однородные координаты: поворот вокруг `Z`, затем перенос.
    Homogeneous,
    /// Перспективная проекция точки в пиксели.
    PerspectiveProjection,
    /// Фокус в пикселях по вертикальному FOV и разрешению.
    CameraIntrinsics,
    /// Произведение кватернионов (Гамильтон).
    QuaternionProduct,
    /// Поворот вектора на 90° вокруг координатной оси кватернионом.
    QuaternionRotate,
}

/// Задача по 3D-графике.
///
/// Поля переиспользуются между вариантами: `RotationMatrix`/`QuaternionRotate`
/// используют `axis`, `angle_deg`, `point`; `Homogeneous` — `angle_deg`,
/// `point`, `translate`; `PerspectiveProjection`/`CameraIntrinsics` — `point`,
/// `fov_y_deg`, `width_px`, `height_px`; `QuaternionProduct` — `q1`, `q2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphicsProblem {
    /// Тип задачи.
    pub kind: GraphicsKind,
    /// Ось поворота (для координатных осей — единичный вектор).
    #[serde(default)]
    pub axis: [i64; 3],
    /// Угол поворота в градусах (90/180/270).
    #[serde(default)]
    pub angle_deg: i64,
    /// Точка в пространстве камеры, мм.
    #[serde(default)]
    pub point: [i64; 3],
    /// Вектор переноса для однородных координат, мм.
    #[serde(default)]
    pub translate: [i64; 3],
    /// Первый кватернион `(w, x, y, z)`.
    #[serde(default)]
    pub q1: [i64; 4],
    /// Второй кватернион `(w, x, y, z)`.
    #[serde(default)]
    pub q2: [i64; 4],
    /// Вертикальный FOV камеры, градусы.
    #[serde(default)]
    pub fov_y_deg: f64,
    /// Ширина кадра, пиксели.
    #[serde(default)]
    pub width_px: u32,
    /// Высота кадра, пиксели.
    #[serde(default)]
    pub height_px: u32,
}

// ---------------------------------------------------------------------------
// Проблема как целое
// ---------------------------------------------------------------------------

/// Математическая задача в структурном виде.
///
/// Тег варианта называется `problem`: у каждого варианта уже есть собственное
/// поле `kind` (подвид задачи), и общий тег `kind` затирал бы его при
/// сериализации — `Problem::deserialize` тогда не находил бы вариант.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "problem", rename_all = "snake_case")]
pub enum Problem {
    /// Векторы.
    Vector(VectorProblem),
    /// Тригонометрия.
    Trig(TrigProblem),
    /// Линейная алгебра.
    Linear(LinearProblem),
    /// Планиметрия.
    Plane(PlaneProblem),
    /// Стереометрия.
    Solid(SolidProblem),
    /// 3D-графика.
    Graphics(GraphicsProblem),
}

impl Problem {
    /// Категория для балансировки корпуса (SPEC §6/§7.2).
    pub fn category(&self) -> MathCategory {
        match self {
            Problem::Vector(_) => MathCategory::Vectors,
            Problem::Trig(_) => MathCategory::Trigonometry,
            Problem::Linear(_) => MathCategory::LinearAlgebra,
            Problem::Plane(_) => MathCategory::Planimetry,
            Problem::Solid(_) => MathCategory::Stereometry,
            Problem::Graphics(_) => MathCategory::Graphics3D,
        }
    }

    /// Сложность 1..5 (растёт с размерностью и числом шагов решения).
    pub fn difficulty(&self) -> u8 {
        match self {
            Problem::Vector(p) => match p.kind {
                VectorKind::Dot | VectorKind::Norm => 1,
                VectorKind::Cross | VectorKind::Projection => 2,
                VectorKind::Angle => 3,
            },
            Problem::Trig(p) => match p.kind {
                TrigKind::DegToRad => 1,
                TrigKind::SinCos | TrigKind::Pythagoras => 2,
                TrigKind::Tan | TrigKind::LawOfCosines => 3,
            },
            Problem::Linear(p) => match p.kind {
                LinearKind::Det2 => 2,
                LinearKind::Solve2 | LinearKind::Det3 => 3,
                LinearKind::Inverse2 => 4,
            },
            Problem::Plane(p) => match p.kind {
                PlaneKind::RightTriangleArea | PlaneKind::CircleArea => 2,
                PlaneKind::Shoelace | PlaneKind::SimilarTriangle => 3,
            },
            Problem::Solid(p) => match p.kind {
                SolidKind::BoxVolume | SolidKind::BoxSurface => 2,
                SolidKind::BoxDiagonal | SolidKind::CylinderVolume => 3,
                SolidKind::SphereVolume | SolidKind::ConeVolume => 4,
            },
            Problem::Graphics(p) => match p.kind {
                GraphicsKind::CameraIntrinsics => 2,
                GraphicsKind::RotationMatrix | GraphicsKind::QuaternionProduct => 3,
                GraphicsKind::Homogeneous | GraphicsKind::PerspectiveProjection => 4,
                GraphicsKind::QuaternionRotate => 5,
            },
        }
    }

    /// Формулировка задачи (английский — язык корпуса).
    pub fn prompt(&self) -> String {
        match self {
            Problem::Vector(p) => {
                let (a, b) = (fmt_i128_triple(p.a), fmt_i128_triple(p.b));
                match p.kind {
                    VectorKind::Dot => format!("Given a = {a} and b = {b}, compute a · b."),
                    VectorKind::Cross => {
                        format!("Given a = {a} and b = {b}, compute the cross product a × b.")
                    }
                    VectorKind::Norm => format!("Given a = {a}, compute ‖a‖."),
                    VectorKind::Angle => format!(
                        "Given a = {a} and b = {b}, compute the angle between them in degrees."
                    ),
                    VectorKind::Projection => format!(
                        "Given a = {a} and b = {b}, compute the orthogonal projection of a onto b."
                    ),
                }
            }
            Problem::Trig(p) => match p.kind {
                TrigKind::SinCos => {
                    format!("Compute sin and cos of {} degrees, exactly.", p.angle_deg)
                }
                TrigKind::Tan => format!("Compute tan of {} degrees.", p.angle_deg),
                TrigKind::DegToRad => format!("Convert {} degrees to radians.", p.angle_deg),
                TrigKind::LawOfCosines => format!(
                    "A triangle has sides a = {} and b = {} with included angle γ = {} degrees. \
                     Compute c² by the law of cosines.",
                    p.a, p.b, p.angle_deg
                ),
                TrigKind::Pythagoras => {
                    format!("A right triangle has legs {} and {}. Compute c².", p.a, p.b)
                }
            },
            Problem::Linear(p) => {
                let m = p
                    .rows
                    .iter()
                    .map(|row| {
                        let inner: Vec<String> = row.iter().map(|v| v.to_string()).collect();
                        format!("[{}]", inner.join(", "))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                match p.kind {
                    LinearKind::Det2 | LinearKind::Det3 => format!("Compute det M for M = {m}."),
                    LinearKind::Inverse2 => {
                        format!("Compute the inverse of M = {m} (entries as fractions).")
                    }
                    LinearKind::Solve2 => {
                        let rhs = p
                            .rhs
                            .iter()
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("Solve M x = b for M = {m} and b = [{rhs}].")
                    }
                }
            }
            Problem::Plane(p) => match p.kind {
                PlaneKind::Shoelace => {
                    let pts = p
                        .points
                        .iter()
                        .map(|q| format!("({}, {})", q[0], q[1]))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!(
                        "A triangle has vertices {pts} in centimetres. Compute its area in cm²."
                    )
                }
                PlaneKind::RightTriangleArea => format!(
                    "A right triangle has legs {} cm and {} cm. Compute its area in cm².",
                    p.a, p.b
                ),
                PlaneKind::CircleArea => {
                    format!("A circle has radius {} cm. Compute its area in cm².", p.a)
                }
                PlaneKind::SimilarTriangle => format!(
                    "Two triangles are similar. The first has sides {} cm and {} cm; in the second \
                     the side corresponding to {} cm is {} cm. Find the side corresponding to \
                     {} cm, in cm.",
                    p.a, p.b, p.a, p.c, p.b
                ),
            },
            Problem::Solid(p) => match p.kind {
                SolidKind::BoxVolume => format!(
                    "A rectangular box has edge lengths {} cm, {} cm and {} cm. Compute its volume \
                     in cm³.",
                    p.a, p.b, p.c
                ),
                SolidKind::BoxSurface => format!(
                    "A rectangular box has edge lengths {} cm, {} cm and {} cm. Compute its total \
                     surface area in cm².",
                    p.a, p.b, p.c
                ),
                SolidKind::BoxDiagonal => format!(
                    "A rectangular box has edge lengths {} cm, {} cm and {} cm. Compute the length \
                     of its space diagonal in cm.",
                    p.a, p.b, p.c
                ),
                SolidKind::SphereVolume => {
                    format!("A sphere has radius {} cm. Compute its volume in cm³.", p.a)
                }
                SolidKind::CylinderVolume => format!(
                    "A right circular cylinder has radius {} cm and height {} cm. Compute its \
                     volume in cm³.",
                    p.a, p.b
                ),
                SolidKind::ConeVolume => format!(
                    "A right circular cone has radius {} cm and height {} cm. Compute its volume \
                     in cm³.",
                    p.a, p.b
                ),
            },
            Problem::Graphics(p) => match p.kind {
                GraphicsKind::RotationMatrix => format!(
                    "Rotate the point {} by {} degrees about the axis {}. Give the resulting point.",
                    fmt_i128_triple(p.point),
                    p.angle_deg,
                    fmt_i128_triple(p.axis)
                ),
                GraphicsKind::Homogeneous => format!(
                    "Apply the homogeneous transform T·R to the point {}: rotate by {} degrees \
                     about Z, then translate by {}. Give the resulting point.",
                    fmt_i128_triple(p.point),
                    p.angle_deg,
                    fmt_i128_triple(p.translate)
                ),
                GraphicsKind::PerspectiveProjection => format!(
                    "A pinhole camera has vertical FOV {:.2}° and image size {}×{} px. Where does \
                     the camera-space point {} project, in pixels (u, v)?",
                    p.fov_y_deg,
                    p.width_px,
                    p.height_px,
                    fmt_i128_triple(p.point)
                ),
                GraphicsKind::CameraIntrinsics => format!(
                    "A camera has vertical FOV {:.2}° and image height {} px. Compute the focal \
                     length in pixels.",
                    p.fov_y_deg, p.height_px
                ),
                GraphicsKind::QuaternionProduct => format!(
                    "Compute the Hamilton product q1 * q2 for q1 = ({}, {}, {}, {}) and \
                     q2 = ({}, {}, {}, {}).",
                    p.q1[0], p.q1[1], p.q1[2], p.q1[3], p.q2[0], p.q2[1], p.q2[2], p.q2[3]
                ),
                GraphicsKind::QuaternionRotate => format!(
                    "Rotate the vector {} by 90 degrees about the axis {} using quaternions. \
                     Give the resulting vector.",
                    fmt_i128_triple(p.point),
                    fmt_i128_triple(p.axis)
                ),
            },
        }
    }

    /// Эталонное решение задачи (перевычисление по `given`).
    pub fn solve(&self) -> Result<Solved> {
        match self {
            Problem::Vector(p) => solve_vector(p),
            Problem::Trig(p) => solve_trig(p),
            Problem::Linear(p) => solve_linear(p),
            Problem::Plane(p) => solve_plane(p),
            Problem::Solid(p) => solve_solid(p),
            Problem::Graphics(p) => solve_graphics(p),
        }
    }
}
