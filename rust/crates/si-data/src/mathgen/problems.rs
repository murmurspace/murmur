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

/// Слагаемое с явным знаком: `+ 12` или `− 12`.
///
/// В формулировках и шагах решения это даёт `2·sin(120°) − 9·cos(120°)` вместо
/// `2·sin(120°) + -9·cos(120°)` — так пишут в школьных учебниках. Знак выносится
/// в операцию, само число не меняется.
pub(crate) fn fmt_term(value: i64) -> String {
    if value < 0 {
        format!("− {}", value.unsigned_abs())
    } else {
        format!("+ {value}")
    }
}

// ---------------------------------------------------------------------------
// Хелперы ключа дедупликации
// ---------------------------------------------------------------------------

/// Каноническая запись набора целых чисел (`1,-2,3`).
fn key_ints(values: &[i64]) -> String {
    values
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Каноническая запись тройки.
fn key_triple(value: [i64; 3]) -> String {
    key_ints(&value)
}

/// Пара, приведённая к возрастанию (для симметричных формул).
fn ordered_pair(a: i64, b: i64) -> (i64, i64) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Две тройки, приведённые к лексикографическому возрастанию (для симметричных
/// операций над векторами).
fn ordered_triples(a: [i64; 3], b: [i64; 3]) -> ([i64; 3], [i64; 3]) {
    if a <= b { (a, b) } else { (b, a) }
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
                    let (deg, a, term) = (p.angle_deg, p.a, fmt_term(p.b));
                    format!(
                        "Evaluate the expression {a}·sin({deg}°) {term}·cos({deg}°) using exact \
                         values of sin and cos."
                    )
                }
                TrigKind::Tan => {
                    let (deg, a, term) = (p.angle_deg, p.a, fmt_term(p.b));
                    format!(
                        "Evaluate the expression {a}·tan({deg}°) {term} using the exact value of \
                         tan."
                    )
                }
                TrigKind::DegToRad => format!(
                    "Convert {}° {}′ to radians.",
                    p.angle_deg, p.b
                ),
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
                    format!("A triangle has vertices {pts} in cm. Compute its area in cm².")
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

    /// Имя шаблона задачи (`<категория>.<вид>`), 30 значений.
    ///
    /// Шаблон — это пара (категория, [`VectorKind`]/[`TrigKind`]/…); именно по
    /// нему считается уникальность задач в отчёте о дедупликации, поэтому
    /// строка стабильна и не зависит от параметров.
    pub fn template(&self) -> &'static str {
        match self {
            Problem::Vector(p) => match p.kind {
                VectorKind::Dot => "vectors.dot",
                VectorKind::Cross => "vectors.cross",
                VectorKind::Norm => "vectors.norm",
                VectorKind::Angle => "vectors.angle",
                VectorKind::Projection => "vectors.projection",
            },
            Problem::Trig(p) => match p.kind {
                TrigKind::SinCos => "trigonometry.sin_cos",
                TrigKind::Tan => "trigonometry.tan",
                TrigKind::DegToRad => "trigonometry.deg_to_rad",
                TrigKind::LawOfCosines => "trigonometry.law_of_cosines",
                TrigKind::Pythagoras => "trigonometry.pythagoras",
            },
            Problem::Linear(p) => match p.kind {
                LinearKind::Det2 => "linear_algebra.det2",
                LinearKind::Det3 => "linear_algebra.det3",
                LinearKind::Inverse2 => "linear_algebra.inverse2",
                LinearKind::Solve2 => "linear_algebra.solve2",
            },
            Problem::Plane(p) => match p.kind {
                PlaneKind::Shoelace => "planimetry.shoelace",
                PlaneKind::RightTriangleArea => "planimetry.right_triangle_area",
                PlaneKind::CircleArea => "planimetry.circle_area",
                PlaneKind::SimilarTriangle => "planimetry.similar_triangle",
            },
            Problem::Solid(p) => match p.kind {
                SolidKind::BoxVolume => "stereometry.box_volume",
                SolidKind::BoxSurface => "stereometry.box_surface",
                SolidKind::BoxDiagonal => "stereometry.box_diagonal",
                SolidKind::SphereVolume => "stereometry.sphere_volume",
                SolidKind::CylinderVolume => "stereometry.cylinder_volume",
                SolidKind::ConeVolume => "stereometry.cone_volume",
            },
            Problem::Graphics(p) => match p.kind {
                GraphicsKind::RotationMatrix => "graphics_3d.rotation_matrix",
                GraphicsKind::Homogeneous => "graphics_3d.homogeneous",
                GraphicsKind::PerspectiveProjection => "graphics_3d.perspective_projection",
                GraphicsKind::CameraIntrinsics => "graphics_3d.camera_intrinsics",
                GraphicsKind::QuaternionProduct => "graphics_3d.quaternion_product",
                GraphicsKind::QuaternionRotate => "graphics_3d.quaternion_rotate",
            },
        }
    }

    /// Ключ дедупликации: `(шаблон, нормализованные параметры)`.
    ///
    /// Нормализация убирает перестановки, которые дают **ту же самую** задачу,
    /// но другой текст: `a · b` и `b · a`, `a × b` и `b × a` — нет (векторное
    /// произведение меняет знак), `a² + b²` и `b² + a²` — да, вершины
    /// треугольника в любом порядке — да. Всё, что видно в формулировке
    /// (`a`, `b`, порядок слагаемых), остаётся в ключе: две задачи с разным
    /// текстом — разные задачи, даже если ответ у них совпал.
    ///
    /// Ключ — строка, а не хеш: он читаем в отчёте и не зависит от версии
    /// хешера. В памяти генератора он хранится как [`u64`]-хеш (FNV-1a), см.
    /// [`super::MathGenerator`].
    pub fn dedup_key(&self) -> String {
        match self {
            Problem::Vector(p) => match p.kind {
                // Скалярное произведение и угол симметричны по аргументам.
                VectorKind::Dot | VectorKind::Angle => {
                    let (a, b) = ordered_triples(p.a, p.b);
                    format!("{}/{}/{}", self.template(), key_triple(a), key_triple(b))
                }
                // `a × b` и `b × a` — разные задачи (знак ответа другой).
                // `proj_b(a)` зависит от порядка.
                VectorKind::Cross | VectorKind::Projection => format!(
                    "{}/{}/{}",
                    self.template(),
                    key_triple(p.a),
                    key_triple(p.b)
                ),
                VectorKind::Norm => format!("{}/{}", self.template(), key_triple(p.a)),
            },
            Problem::Trig(p) => match p.kind {
                // Коэффициенты `a`/`b` входят в формулировку у всех видов, кроме
                // перевода градусов, где `b` — минуты угла (тоже в формулировке).
                TrigKind::SinCos | TrigKind::Tan => {
                    format!("{}/{}/{}/{}", self.template(), p.angle_deg, p.a, p.b)
                }
                TrigKind::DegToRad => {
                    format!("{}/{}/{}", self.template(), p.angle_deg, p.b)
                }
                // Стороны равноправны: `a² + b²` от перестановки не меняется.
                TrigKind::LawOfCosines | TrigKind::Pythagoras => {
                    let (lo, hi) = ordered_pair(p.a, p.b);
                    format!("{}/{}/{}/{}", self.template(), p.angle_deg, lo, hi)
                }
            },
            Problem::Linear(p) => {
                let rows: Vec<String> = p.rows.iter().map(|row| key_ints(row)).collect();
                let rhs = key_ints(&p.rhs);
                format!("{}/[{rows:?}]/[{rhs}]", self.template())
            }
            Problem::Plane(p) => match p.kind {
                PlaneKind::Shoelace => {
                    // Вершины треугольника не упорядочены в формулировке.
                    let mut pts: Vec<[i64; 2]> = p.points.clone();
                    pts.sort_unstable();
                    let pts: Vec<String> = pts.iter().map(|q| key_ints(q)).collect();
                    format!("{}/[{}]", self.template(), pts.join(";"))
                }
                PlaneKind::RightTriangleArea => {
                    let (lo, hi) = ordered_pair(p.a, p.b);
                    format!("{}/{lo}/{hi}", self.template())
                }
                PlaneKind::CircleArea => format!("{}/{}", self.template(), p.a),
                // `a`, `b`, `c` играют разные роли (сторона, соответствие,
                // коэффициент подобия) — порядок значим.
                PlaneKind::SimilarTriangle => {
                    format!("{}/{}/{}/{}", self.template(), p.a, p.b, p.c)
                }
            },
            Problem::Solid(p) => match p.kind {
                // У прямоугольного параллелепипеда рёбра равноправны.
                SolidKind::BoxVolume | SolidKind::BoxSurface | SolidKind::BoxDiagonal => {
                    let mut edges = [p.a, p.b, p.c];
                    edges.sort_unstable();
                    format!("{}/{}", self.template(), key_ints(&edges))
                }
                SolidKind::SphereVolume => format!("{}/{}", self.template(), p.a),
                // Радиус и высота — разные величины.
                SolidKind::CylinderVolume | SolidKind::ConeVolume => {
                    format!("{}/{}/{}", self.template(), p.a, p.b)
                }
            },
            Problem::Graphics(p) => match p.kind {
                GraphicsKind::RotationMatrix => format!(
                    "{}/{}/{}/{}",
                    self.template(),
                    key_triple(p.axis),
                    p.angle_deg,
                    key_triple(p.point)
                ),
                GraphicsKind::Homogeneous => format!(
                    "{}/{}/{}/{}",
                    self.template(),
                    p.angle_deg,
                    key_triple(p.point),
                    key_triple(p.translate)
                ),
                // FOV печатается с двумя знаками (`{:.2}`), поэтому и в ключе он
                // округлён до сотых: иначе в корпусе окажутся текстуально
                // одинаковые задачи.
                GraphicsKind::PerspectiveProjection => format!(
                    "{}/{}/{}/{}/{}",
                    self.template(),
                    (p.fov_y_deg * 100.0).round() as i64,
                    p.width_px,
                    p.height_px,
                    key_triple(p.point)
                ),
                GraphicsKind::CameraIntrinsics => format!(
                    "{}/{}/{}",
                    self.template(),
                    (p.fov_y_deg * 100.0).round() as i64,
                    p.height_px
                ),
                GraphicsKind::QuaternionProduct => format!(
                    "{}/{}/{}",
                    self.template(),
                    key_ints(&p.q1),
                    key_ints(&p.q2)
                ),
                GraphicsKind::QuaternionRotate => format!(
                    "{}/{}/{}",
                    self.template(),
                    key_triple(p.axis),
                    key_triple(p.point)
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
