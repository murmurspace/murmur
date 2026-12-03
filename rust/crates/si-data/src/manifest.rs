//! Манифест синтетического датасета: схема, геометрия сцены, камера, QA и сплиты.
//!
//! Это **контракт** между тремя участниками пайплайна (SPEC §8, THEORY §3):
//!
//! 1. [`crate::blender`] сэмплирует сцены ([`crate::blender::SceneSpec`]) и рендерит их;
//! 2. рендер-скрипт выгружает ground truth в виде [`SceneGroundTruth`]
//!    (RGB + depth + instance segmentation + 3D-боксы + отношения);
//! 3. [`crate::tasks`] превращает ground truth в проверяемые [`QAItem`]
//!    с program-разметкой ([`TaskOp`]).
//!
//! Сплиты — **по сценам и семействам** (SPEC §8.5): сцены одного семейства
//! (одинаковая конфигурация + seed) никогда не попадают в разные сплиты, иначе
//! синтетика «протекает» и метрики на test завышаются. Распределение
//! 80/10/10 — [ГИПОТЕЗА] по аналогии с CLEVR (70/15/15, SPEC §7.3); доли
//! вынесены в константы, чтобы абляция сплитов была воспроизводимой.

use serde::{Deserialize, Serialize};
use si_core::rng::{SplitMix64, derive_seed};

use crate::error::{DataError, Result};
use crate::geometry as geo;
use crate::geometry::{Mat3, Mat4, Vec3};

/// Версия схемы манифеста. Меняется при любом несовместимом изменении полей.
pub const SCHEMA_VERSION: u32 = 1;

/// Канал [`derive_seed`] для выбора сплита по семейству сцены.
const SPLIT_SEED_CHANNEL: u64 = 0x5EED_5C17_0000_0001;

/// Доля train в сплите сцен. [ГИПОТЕЗА] 80/10/10.
pub const TRAIN_FRACTION: f64 = 0.80;
/// Доля val в сплите сцен. [ГИПОТЕЗА]
pub const VAL_FRACTION: f64 = 0.10;

/// Ширина сенсора по умолчанию (мм), 36 мм — полный кадр.
pub const DEFAULT_SENSOR_WIDTH_MM: f64 = 36.0;

/// Минимальная глубина точки, при которой перспективная проекция определена.
pub const MIN_DEPTH_M: f64 = 1e-6;

// ---------------------------------------------------------------------------
// Примитивы и материалы
// ---------------------------------------------------------------------------

/// Геометрический примитив сцены.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Primitive {
    /// Куб.
    Cube,
    /// Сфера (UV-сфера; для сцены важна только геометрия).
    Sphere,
    /// Цилиндр.
    Cylinder,
    /// Конус.
    Cone,
    /// Составной объект: несколько примитивов, объединённых булевой операцией.
    Compound,
}

impl Primitive {
    /// Полный список примитивов — для равномерного сэмплирования и подсчёта.
    pub const ALL: &'static [Primitive] = &[
        Primitive::Cube,
        Primitive::Sphere,
        Primitive::Cylinder,
        Primitive::Cone,
        Primitive::Compound,
    ];

    /// Имя для промптов, JSON и имён файлов.
    pub fn name(&self) -> &'static str {
        match self {
            Primitive::Cube => "cube",
            Primitive::Sphere => "sphere",
            Primitive::Cylinder => "cylinder",
            Primitive::Cone => "cone",
            Primitive::Compound => "compound",
        }
    }

    /// Полуразмеры единичного примитива (`physical_size` = 2·полуразмеры).
    ///
    /// Все примитивы задаются в единичном боксе: центр в начале координат,
    /// размер 1 по каждой оси. Для сферы это диаметр, для цилиндра/конуса —
    /// диаметр по `XY` и высота 1 по `Z`.
    pub fn unit_half_extent(&self) -> Vec3 {
        [0.5, 0.5, 0.5]
    }

    /// Изотропен ли примитив (масштаб по осям должен совпадать).
    ///
    /// Куб и сфера при неравном масштабе перестают быть собой (куб становится
    /// параллелепипедом, сфера — эллипсоидом), поэтому масштаб у них
    /// изотропный. Цилиндр/конус сохраняют осевую симметрию при равных `x`, `y`.
    pub fn is_isotropic(&self) -> bool {
        matches!(
            self,
            Primitive::Cube | Primitive::Sphere | Primitive::Compound
        )
    }

    /// Имеет ли примитив выделенную ось `Z` (цилиндр/конус).
    pub fn is_axial(&self) -> bool {
        matches!(self, Primitive::Cylinder | Primitive::Cone)
    }
}

/// Материал объекта (подмножество Principled BSDF, достаточное для синтетики).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialSpec {
    /// Уникальное имя внутри сцены.
    pub name: String,
    /// Базовый цвет в линейном пространстве, компоненты `[0, 1]`.
    pub base_color: Vec3,
    /// Металличность `[0, 1]`.
    pub metallic: f64,
    /// Шероховатость `(0, 1]`.
    pub roughness: f64,
    /// Сила эмиссии (`0` — материал не светится).
    #[serde(default)]
    pub emission_strength: f64,
}

impl MaterialSpec {
    /// Проверка диапазонов. Значения вне диапазонов — ошибка, а не повод
    /// молча зажать: зажатие меняет внешний вид сцены и ломает воспроизводимость.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(DataError::Manifest("пустое имя материала".into()));
        }
        geo::require_finite(self.base_color, "material.base_color")?;
        if self.base_color.iter().any(|c| !(0.0..=1.0).contains(c)) {
            return Err(DataError::Manifest(format!(
                "material {}: base_color вне [0,1]: {:?}",
                self.name, self.base_color
            )));
        }
        if !(0.0..=1.0).contains(&self.metallic) {
            return Err(DataError::Manifest(format!(
                "material {}: metallic вне [0,1]: {}",
                self.name, self.metallic
            )));
        }
        if !(self.roughness > 0.0 && self.roughness <= 1.0) {
            return Err(DataError::Manifest(format!(
                "material {}: roughness должна быть в (0,1]: {}",
                self.name, self.roughness
            )));
        }
        if !self.emission_strength.is_finite() || self.emission_strength < 0.0 {
            return Err(DataError::Manifest(format!(
                "material {}: emission_strength должна быть >= 0: {}",
                self.name, self.emission_strength
            )));
        }
        Ok(())
    }
}

/// Запись объекта сцены: всё, что нужно Blender-скрипту и ground truth.
///
/// Единицы — метры и радианы. `physical_size` — габариты **до** поворота
/// (по осям объекта), `scale` — множитель к единичному примитиву.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectRecord {
    /// Уникальный идентификатор внутри сцены (`0..n-1` после сортировки).
    pub id: u32,
    /// Примитив.
    pub kind: Primitive,
    /// Центр объекта в мировых координатах (метры).
    pub position: Vec3,
    /// Углы Эйлера `XYZ` в радианах.
    pub rotation_euler: Vec3,
    /// Масштаб к единичному примитиву.
    #[serde(default = "unit_scale")]
    pub scale: Vec3,
    /// Габариты по осям **объекта** (метры), `= scale ⊙ unit_extent · 2`.
    pub physical_size: Vec3,
    /// Имя материала из пула материалов сцены
    /// (ссылка по имени, а не копия: экономит место в манифесте).
    #[serde(default)]
    pub material: Option<String>,
}

fn unit_scale() -> Vec3 {
    [1.0, 1.0, 1.0]
}

impl ObjectRecord {
    /// Валидация: конечные числа, положительные габариты, совместимость масштаба
    /// с типом примитива.
    pub fn validate(&self) -> Result<()> {
        geo::require_finite(self.position, "object.position")?;
        geo::require_finite(self.rotation_euler, "object.rotation_euler")?;
        geo::require_finite(self.scale, "object.scale")?;
        geo::require_finite(self.physical_size, "object.physical_size")?;

        if self.physical_size.iter().any(|s| !(*s > 0.0)) {
            return Err(DataError::Manifest(format!(
                "объект {}: physical_size должен быть положительным: {:?}",
                self.id, self.physical_size
            )));
        }
        if self.scale.iter().any(|s| !(*s > 0.0)) {
            return Err(DataError::Manifest(format!(
                "объект {}: scale должен быть положительным: {:?}",
                self.id, self.scale
            )));
        }
        if self.kind.is_isotropic() {
            let s = self.scale;
            if (s[0] - s[1]).abs() > 1e-9 || (s[1] - s[2]).abs() > 1e-9 {
                return Err(DataError::Manifest(format!(
                    "объект {} ({}): неизотропный масштаб {:?} недопустим",
                    self.id,
                    self.kind.name(),
                    self.scale
                )));
            }
        }
        if self.kind.is_axial() && (self.scale[0] - self.scale[1]).abs() > 1e-9 {
            return Err(DataError::Manifest(format!(
                "объект {} ({}): масштаб по X и Y должен совпадать: {:?}",
                self.id,
                self.kind.name(),
                self.scale
            )));
        }
        Ok(())
    }

    /// Мировой AABB с учётом поворота:
    /// `half_i = Σ_j |R_ij| · h_j` — стандартное консервативное расширение.
    pub fn aabb(&self) -> Result<BBox3> {
        let r = geo::euler_xyz_mat(self.rotation_euler);
        let abs = geo::mat3_abs(r);
        let half = geo::scale(0.5, self.physical_size);
        let ext = geo::mat3_mul_vec(abs, half);
        let ext = [ext[0].abs(), ext[1].abs(), ext[2].abs()];
        BBox3::from_center_size(self.id, self.position, geo::scale(2.0, ext))
    }

    /// Радиус описанной вокруг AABB сферы (метры).
    pub fn bounding_radius_m(&self) -> f64 {
        0.5 * geo::norm(self.physical_size)
    }
}

// ---------------------------------------------------------------------------
// Камера
// ---------------------------------------------------------------------------

/// Модель проекции.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    /// Перспективная проекция (пинхол).
    Perspective,
    /// Ортографическая проекция.
    Orthographic,
}

impl Projection {
    /// Имя для JSON Blender (`camera.data.type`).
    pub fn name(&self) -> &'static str {
        match self {
            Projection::Perspective => "PERSP",
            Projection::Orthographic => "ORTHO",
        }
    }
}

/// Результат проекции точки в изображение.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Projected {
    /// Координата `u` в пикселях (от левого края; `NaN`, если точка за камерой).
    pub u: f64,
    /// Координата `v` в пикселях (от верхнего края; `NaN`, если точка за камерой).
    pub v: f64,
    /// Глубина вдоль оси взгляда (метры).
    pub depth_m: f64,
    /// Точка находится за камерой или на её плоскости.
    pub behind_camera: bool,
    /// Пиксель попал внутрь изображения.
    pub inside_image: bool,
}

/// Параметры камеры: поза, физический фокус и матрицы `K` (intrinsics) и
/// `M = [R | t]` (extrinsics, world → camera).
///
/// Соглашение (OpenCV/Blender, камера смотрит вдоль `+Z`):
/// * оси камеры: `x` вправо, `y` вниз, `z` вперёд;
/// * `extrinsics = [[r_x, -r_x·C], [r_y, -r_y·C], [r_z, -r_z·C], [0,0,0,1]]`,
///   где `r_x/r_y/r_z` — строки поворота (right/down/forward), `C` — позиция;
/// * `intrinsics = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`, `fx = f / sensor_w · W_px`.
///
/// Для ортографической проекции `[0][0]` и `[1][1]` интринсики хранят
/// **пиксели на метр**, а не пиксели фокуса (см. [`CameraParams::project`]).
/// `ortho_scale_m` — вертикальный размер кадра в метрах.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraParams {
    /// Позиция камеры (метры).
    pub position: Vec3,
    /// Точка, на которую смотрит камера.
    pub look_at: Vec3,
    /// Вектор «вверх» в мире (не обязан быть нормированным).
    pub up: Vec3,
    /// Вертикальный угол обзора (градусы) — **производная** величина от фокуса.
    pub fov_y_deg: f64,
    /// Физическое фокусное расстояние (мм).
    pub focal_len_mm: f64,
    /// Ширина сенсора (мм).
    #[serde(default = "default_sensor_width")]
    pub sensor_width_mm: f64,
    /// Модель проекции.
    pub projection: Projection,
    /// Разрешение `[width, height]` в пикселях.
    pub resolution: [u32; 2],
    /// Вертикальный охват кадра в метрах (только для `Orthographic`).
    #[serde(default)]
    pub ortho_scale_m: f64,
    /// Матрица `K`.
    pub intrinsics: [[f64; 3]; 3],
    /// Матрица `[R | t]`, world → camera.
    pub extrinsics: [[f64; 4]; 4],
}

fn default_sensor_width() -> f64 {
    DEFAULT_SENSOR_WIDTH_MM
}

impl CameraParams {
    /// Собрать камеру по позиции, точке взгляда и физическому фокусу.
    ///
    /// Для `Orthographic` масштаб выводится из `fov_y_deg` и расстояния до
    /// `look_at`, т.е. кадр на этой дистанции совпадает с перспективным.
    /// [ГИПОТЕЗА] Такое соответствие удобно для сравнения проекций, но
    /// физически ортокамера фокуса не имеет.
    pub fn from_look_at(
        position: Vec3,
        look_at: Vec3,
        up: Vec3,
        focal_len_mm: f64,
        projection: Projection,
        resolution: [u32; 2],
    ) -> Result<Self> {
        Self::build(
            position,
            look_at,
            up,
            focal_len_mm,
            DEFAULT_SENSOR_WIDTH_MM,
            projection,
            resolution,
            None,
        )
    }

    /// Собрать ортографическую камеру с явным вертикальным охватом (метры).
    pub fn from_look_at_ortho(
        position: Vec3,
        look_at: Vec3,
        up: Vec3,
        ortho_scale_m: f64,
        resolution: [u32; 2],
    ) -> Result<Self> {
        if !(ortho_scale_m > 0.0) {
            return Err(DataError::Manifest(format!(
                "ortho_scale_m должен быть > 0, получено {ortho_scale_m}"
            )));
        }
        // Фокус подбирается так, чтобы fov_y соответствовал ортокадру.
        let sensor_h = DEFAULT_SENSOR_WIDTH_MM * resolution[1] as f64 / resolution[0] as f64;
        let dist = geo::distance(position, look_at);
        let focal = if dist > 0.0 {
            sensor_h * dist / ortho_scale_m
        } else {
            DEFAULT_SENSOR_WIDTH_MM
        };
        Self::build(
            position,
            look_at,
            up,
            focal,
            DEFAULT_SENSOR_WIDTH_MM,
            Projection::Orthographic,
            resolution,
            Some(ortho_scale_m),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        position: Vec3,
        look_at: Vec3,
        up: Vec3,
        focal_len_mm: f64,
        sensor_width_mm: f64,
        projection: Projection,
        resolution: [u32; 2],
        ortho_scale_m: Option<f64>,
    ) -> Result<Self> {
        let [w, h] = resolution;
        if w == 0 || h == 0 {
            return Err(DataError::Manifest(format!(
                "разрешение должно быть ненулевым: {w}x{h}"
            )));
        }
        geo::require_finite(position, "camera.position")?;
        geo::require_finite(look_at, "camera.look_at")?;
        if !(focal_len_mm.is_finite() && focal_len_mm > 1.0) {
            return Err(DataError::Manifest(format!(
                "focal_len_mm должен быть > 1 мм, получено {focal_len_mm}"
            )));
        }
        if !(sensor_width_mm.is_finite() && sensor_width_mm > 0.0) {
            return Err(DataError::Manifest(format!(
                "sensor_width_mm должен быть > 0, получено {sensor_width_mm}"
            )));
        }

        let forward = geo::normalize(geo::sub(look_at, position)).map_err(|_| {
            DataError::Manifest("камера совпадает с look_at: направление не определено".into())
        })?;
        let up_n = geo::normalize(up)?;
        if geo::norm(geo::cross(forward, up_n)) < 1e-6 {
            return Err(DataError::Manifest(
                "вектор up коллинеарен направлению взгляда".into(),
            ));
        }
        let right = geo::normalize(geo::cross(forward, up_n))?;
        let down = geo::cross(forward, right);

        let pixel_w = w as f64;
        let pixel_h = h as f64;
        let sensor_h = sensor_width_mm * pixel_h / pixel_w;
        let fov_y_deg = geo::rad_to_deg(2.0 * (sensor_h / (2.0 * focal_len_mm)).atan());

        let cx = pixel_w / 2.0;
        let cy = pixel_h / 2.0;

        let ortho = match ortho_scale_m {
            Some(s) => s,
            None => {
                // Кадр на дистанции look_at совпадает с перспективным.
                let d = geo::distance(position, look_at);
                2.0 * (geo::deg_to_rad(fov_y_deg) / 2.0).tan() * d
            }
        };
        let ortho = if ortho > 0.0 {
            ortho
        } else {
            // Вырожденный случай (камера в look_at) — берём метровый кадр.
            1.0
        };

        let intrinsics = match projection {
            Projection::Perspective => {
                let fx = focal_len_mm / sensor_width_mm * pixel_w;
                let fy = fx;
                [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
            }
            Projection::Orthographic => {
                let s = pixel_h / ortho;
                [[s, 0.0, cx], [0.0, s, cy], [0.0, 0.0, 1.0]]
            }
        };

        let extrinsics: Mat4 = [
            [right[0], right[1], right[2], -geo::dot(right, position)],
            [down[0], down[1], down[2], -geo::dot(down, position)],
            [
                forward[0],
                forward[1],
                forward[2],
                -geo::dot(forward, position),
            ],
            [0.0, 0.0, 0.0, 1.0],
        ];

        let cam = Self {
            position,
            look_at,
            up,
            fov_y_deg,
            focal_len_mm,
            sensor_width_mm,
            projection,
            resolution,
            ortho_scale_m: ortho,
            intrinsics,
            extrinsics,
        };
        cam.validate()?;
        Ok(cam)
    }

    /// Проверка внутренней согласованности (матрицы конечны, фокус положителен,
    /// ортокадр задан).
    pub fn validate(&self) -> Result<()> {
        geo::require_finite(self.position, "camera.position")?;
        geo::require_finite(self.look_at, "camera.look_at")?;
        if !(self.focal_len_mm > 1.0) {
            return Err(DataError::Manifest(format!(
                "focal_len_mm = {} должен быть > 1",
                self.focal_len_mm
            )));
        }
        if !(self.fov_y_deg > 0.0 && self.fov_y_deg < 180.0) {
            return Err(DataError::Manifest(format!(
                "fov_y_deg = {} вне (0,180)",
                self.fov_y_deg
            )));
        }
        if self.resolution[0] == 0 || self.resolution[1] == 0 {
            return Err(DataError::Manifest("нулевое разрешение камеры".into()));
        }
        if self.projection == Projection::Orthographic && !(self.ortho_scale_m > 0.0) {
            return Err(DataError::Manifest(
                "для ортокамеры ortho_scale_m должен быть > 0".into(),
            ));
        }
        geo::require_finite_mat3(self.intrinsics, "camera.intrinsics")?;
        geo::require_finite_mat4(self.extrinsics, "camera.extrinsics")?;
        if self.intrinsics[2][2] <= 0.0 {
            return Err(DataError::Manifest(
                "intrinsics[2][2] должен быть положительным".into(),
            ));
        }
        Ok(())
    }

    /// Матрица поворота world → camera (3×3, без переноса).
    pub fn rotation(&self) -> Mat3 {
        let e = self.extrinsics;
        [
            [e[0][0], e[0][1], e[0][2]],
            [e[1][0], e[1][1], e[1][2]],
            [e[2][0], e[2][1], e[2][2]],
        ]
    }

    /// Направление взгляда в мире (единичный вектор).
    pub fn forward(&self) -> Result<Vec3> {
        geo::normalize(geo::sub(self.look_at, self.position))
    }

    /// Ось «вправо» камеры в мире.
    pub fn right(&self) -> Result<Vec3> {
        let r = self.rotation();
        Ok([r[0][0], r[0][1], r[0][2]])
    }

    /// Ось «вниз» камеры в мире.
    pub fn down(&self) -> Result<Vec3> {
        let r = self.rotation();
        Ok([r[1][0], r[1][1], r[1][2]])
    }

    /// Фокус в пикселях по оси `X` (`fx`). Для ортокамеры — пиксели на метр.
    pub fn fx_px(&self) -> f64 {
        self.intrinsics[0][0]
    }

    /// Фокус в пикселях по оси `Y` (`fy`).
    pub fn fy_px(&self) -> f64 {
        self.intrinsics[1][1]
    }

    /// Главная точка `(cx, cy)`.
    pub fn principal_point(&self) -> (f64, f64) {
        (self.intrinsics[0][2], self.intrinsics[1][2])
    }

    /// Перевод мировой точки в систему камеры.
    pub fn world_to_camera(&self, p: Vec3) -> Result<Vec3> {
        let h = geo::mat4_mul_vec4(self.extrinsics, geo::homogeneous(p));
        let out = [h[0], h[1], h[2]];
        geo::require_finite(out, "world_to_camera")?;
        Ok(out)
    }

    /// Перевод точки из системы камеры в мир (обратное к [`Self::world_to_camera`]).
    pub fn camera_to_world(&self, pc: Vec3) -> Result<Vec3> {
        // R — ортонормальная, поэтому обратная = транспонированная.
        let r_t = geo::mat3_transpose(self.rotation());
        Ok(geo::add(geo::mat3_mul_vec(r_t, pc), self.position))
    }

    /// Проекция мировой точки в пиксели.
    ///
    /// Точка за камерой даёт `behind_camera = true` и `NaN` в координатах:
    /// это не ошибка, а валидный факт о сцене (его нельзя «молча исправлять»).
    pub fn project(&self, p: Vec3) -> Result<Projected> {
        let pc = self.world_to_camera(p)?;
        let depth = pc[2];
        if depth <= MIN_DEPTH_M {
            return Ok(Projected {
                u: f64::NAN,
                v: f64::NAN,
                depth_m: depth,
                behind_camera: true,
                inside_image: false,
            });
        }
        let (u, v) = match self.projection {
            Projection::Perspective => {
                let k = self.intrinsics;
                let w = k[2][0] * pc[0] + k[2][1] * pc[1] + k[2][2] * pc[2];
                if w.abs() < MIN_DEPTH_M {
                    return Ok(Projected {
                        u: f64::NAN,
                        v: f64::NAN,
                        depth_m: depth,
                        behind_camera: true,
                        inside_image: false,
                    });
                }
                let u = (k[0][0] * pc[0] + k[0][1] * pc[1] + k[0][2] * pc[2]) / w;
                let v = (k[1][0] * pc[0] + k[1][1] * pc[1] + k[1][2] * pc[2]) / w;
                (u, v)
            }
            Projection::Orthographic => {
                let s = self.intrinsics[0][0];
                let (cx, cy) = self.principal_point();
                (cx + pc[0] * s, cy + pc[1] * s)
            }
        };
        let [w, h] = self.resolution;
        let inside = u >= 0.0 && u <= w as f64 && v >= 0.0 && v <= h as f64;
        Ok(Projected {
            u,
            v,
            depth_m: depth,
            behind_camera: false,
            inside_image: inside,
        })
    }

    /// Попадает ли точка в кадр с запасом `margin_px` по краям.
    pub fn in_frustum(&self, p: Vec3, margin_px: f64) -> Result<bool> {
        let pr = self.project(p)?;
        if pr.behind_camera {
            return Ok(false);
        }
        let [w, h] = self.resolution;
        Ok(pr.u >= margin_px
            && pr.u <= w as f64 - margin_px
            && pr.v >= margin_px
            && pr.v <= h as f64 - margin_px)
    }

    /// Горизонтальный угол обзора (градусы).
    pub fn fov_x_deg(&self) -> f64 {
        geo::rad_to_deg(2.0 * (self.resolution[0] as f64 / (2.0 * self.fx_px())).atan())
    }

    /// Размер кадра (ширина, высота) в метрах на глубине `depth_m`.
    pub fn frame_size_m(&self, depth_m: f64) -> (f64, f64) {
        match self.projection {
            Projection::Perspective => {
                let h = self.ortho_scale_at(depth_m);
                let w = h * self.resolution[0] as f64 / self.resolution[1] as f64;
                (w, h)
            }
            Projection::Orthographic => {
                let h = self.ortho_scale_m;
                let w = h * self.resolution[0] as f64 / self.resolution[1] as f64;
                (w, h)
            }
        }
    }

    /// Вертикальный охват кадра в метрах на глубине `depth_m`.
    ///
    /// `fov_y_deg` — полный вертикальный угол, поэтому охват равен
    /// `2 * depth * tan(fov_y / 2)`.
    pub fn ortho_scale_at(&self, depth_m: f64) -> f64 {
        2.0 * (geo::deg_to_rad(self.fov_y_deg) / 2.0).tan() * depth_m
    }
}

/// Расширение поворота 3×3 до матрицы 4×4 без переноса.
pub fn rotation4(r: Mat3) -> Mat4 {
    [
        [r[0][0], r[0][1], r[0][2], 0.0],
        [r[1][0], r[1][1], r[1][2], 0.0],
        [r[2][0], r[2][1], r[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Фокусное расстояние (мм) → вертикальный FOV (градусы) для сенсора `sensor_h`.
pub fn focal_to_fov_y_deg(focal_len_mm: f64, sensor_h_mm: f64) -> Result<f64> {
    if !(focal_len_mm > 0.0) || !(sensor_h_mm > 0.0) {
        return Err(DataError::Manifest(format!(
            "focal_to_fov_y_deg: focal = {focal_len_mm}, sensor_h = {sensor_h_mm}"
        )));
    }
    Ok(geo::rad_to_deg(
        2.0 * (sensor_h_mm / (2.0 * focal_len_mm)).atan(),
    ))
}

/// Вертикальный FOV (градусы) → фокусное расстояние (мм).
pub fn fov_y_to_focal_mm(fov_y_deg: f64, sensor_h_mm: f64) -> Result<f64> {
    if !(fov_y_deg > 0.0 && fov_y_deg < 180.0) || !(sensor_h_mm > 0.0) {
        return Err(DataError::Manifest(format!(
            "fov_y_to_focal_mm: fov = {fov_y_deg}, sensor_h = {sensor_h_mm}"
        )));
    }
    // Обратная к `focal_to_fov_y_deg`: fov — ПОЛНЫЙ вертикальный угол, поэтому
    // половина сенсора делится на тангенс ПОЛОВИННОГО угла.
    let half_fov = geo::deg_to_rad(fov_y_deg) / 2.0;
    Ok((sensor_h_mm / 2.0) / half_fov.tan())
}

// ---------------------------------------------------------------------------
// 3D-боксы
// ---------------------------------------------------------------------------

/// Осевой 3D-бокс объекта в мире (метры).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox3 {
    /// Идентификатор объекта, которому принадлежит бокс.
    pub object_id: u32,
    /// Минимальный угол (покомпонентно).
    pub min: Vec3,
    /// Максимальный угол (покомпонентно).
    pub max: Vec3,
}

impl BBox3 {
    /// Построить по центру и **полным** габаритам.
    pub fn from_center_size(object_id: u32, center: Vec3, size: Vec3) -> Result<Self> {
        if size.iter().any(|s| !(*s > 0.0) || !s.is_finite()) {
            return Err(DataError::Manifest(format!(
                "BBox3 для объекта {object_id}: неположительные габариты {size:?}"
            )));
        }
        let half = geo::scale(0.5, size);
        Ok(Self {
            object_id,
            min: geo::sub(center, half),
            max: geo::add(center, half),
        })
    }

    /// Построить по двум произвольным углам (порядок не важен).
    pub fn from_corners(object_id: u32, a: Vec3, b: Vec3) -> Result<Self> {
        let min = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
        let max = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];
        geo::require_finite(min, "bbox3.min")?;
        geo::require_finite(max, "bbox3.max")?;
        if min.iter().zip(max.iter()).any(|(lo, hi)| hi < lo) {
            return Err(DataError::Manifest(
                "BBox3: max меньше min после нормализации".into(),
            ));
        }
        Ok(Self {
            object_id,
            min,
            max,
        })
    }

    /// Геометрический центр.
    pub fn center(&self) -> Vec3 {
        geo::scale(0.5, geo::add(self.min, self.max))
    }

    /// Полные габариты.
    pub fn size(&self) -> Vec3 {
        geo::sub(self.max, self.min)
    }

    /// Длина диагонали (метры) — консервативная оценка «размера» объекта.
    pub fn diagonal_m(&self) -> f64 {
        geo::norm(self.size())
    }

    /// Восемь угловых точек.
    pub fn corners(&self) -> [Vec3; 8] {
        let (lo, hi) = (self.min, self.max);
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [lo[0], hi[1], hi[2]],
            [hi[0], hi[1], hi[2]],
        ]
    }

    /// Содержит ли бокс точку (с допуском).
    pub fn contains(&self, p: Vec3, eps: f64) -> bool {
        (0..3).all(|i| p[i] >= self.min[i] - eps && p[i] <= self.max[i] + eps)
    }

    /// Пересекаются ли боксы по объёму (с допуском `eps` по каждой оси).
    pub fn intersects(&self, other: &BBox3, eps: f64) -> bool {
        (0..3).all(|i| self.min[i] < other.max[i] - eps && other.min[i] < self.max[i] - eps)
    }

    /// Минимальный зазор между боксами (0, если они касаются/пересекаются).
    pub fn gap_m(&self, other: &BBox3) -> f64 {
        let mut acc = 0.0;
        for i in 0..3 {
            let d = if self.max[i] < other.min[i] {
                other.min[i] - self.max[i]
            } else if other.max[i] < self.min[i] {
                self.min[i] - other.max[i]
            } else {
                0.0
            };
            acc += d * d;
        }
        acc.sqrt()
    }

    /// Содержит ли один бокс другой целиком.
    pub fn encloses(&self, other: &BBox3, eps: f64) -> bool {
        (0..3).all(|i| self.min[i] <= other.min[i] + eps && self.max[i] >= other.max[i] - eps)
    }
}

// ---------------------------------------------------------------------------
// Видимость объектов в кадре
// ---------------------------------------------------------------------------

/// Признак видимости объекта в отрендеренном кадре.
///
/// «Видим» = **объект даёт хотя бы один пиксель** в кадре. Ни требование
/// «все восемь углов AABB в кадре», ни «не перекрыт целиком» больше не
/// участвуют: объект, срезанный краем кадра, на картинке есть, и вопрос
/// «сколько объектов видно» обязан считать его видимым.
///
/// Считается аналитической растеризацией примитивов
/// ([`crate::blender::raster::derive_visibility`]) и **проверяется по
/// instance-маске реального рендера** ([`crate::blender::validate`]):
/// расхождение — это отбраковка сцены, а не «повод поправить метку молча».
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObjectVisibility {
    /// Идентификатор объекта.
    pub object_id: u32,
    /// Объект даёт пиксели внутри кадра (не «целиком в кадре»).
    pub in_frame: bool,
    /// Доля видимого силуэта `visible_px / silhouette_px`, `[0, 1]`.
    ///
    /// Частичная видимость выражается числом: `0` — перекрыт целиком, `1` —
    /// виден весь силуэт.
    pub visible_fraction: f64,
    /// `visible_px > 0`: объект присутствует в изображении.
    pub visible: bool,
    /// Пиксели, где этот объект ближе всех (`0` — не видно).
    #[serde(default)]
    pub visible_px: u32,
    /// Пиксели силуэта без учёта перекрытий (`0` — объект вне кадра).
    #[serde(default)]
    pub silhouette_px: u32,
}

// ---------------------------------------------------------------------------
// Отношения
// ---------------------------------------------------------------------------

/// Пространственное отношение между двумя объектами.
///
/// Набор следует таксономии VSR (65 отношений, SPEC §7.3), но взят
/// минимальный замкнутый базис, который сцена реально может подтвердить
/// геометрией: 2D-порядок в изображении, 3D-порядок по глубине,
/// пересечение/касание/вложенность боксов.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    /// `A` левее `B` в изображении.
    LeftOf,
    /// `A` правее `B` в изображении.
    RightOf,
    /// `A` выше `B` в изображении.
    Above,
    /// `A` ниже `B` в изображении.
    Below,
    /// `A` ближе к камере, чем `B`.
    Closer,
    /// `A` дальше от камеры, чем `B`.
    Farther,
    /// `A` перед `B` по глубине (в направлении взгляда).
    InFrontOf,
    /// `A` за `B` по глубине.
    Behind,
    /// `A` перекрывает `B` в изображении и находится ближе.
    Occludes,
    /// `A` перекрывается `B`.
    OccludedBy,
    /// Границы объектов касаются (зазор не больше допуска).
    Touches,
    /// `A` целиком внутри `B`.
    Inside,
    /// Объёмы боксов пересекаются, но вложенности нет.
    Overlaps,
    /// Разница глубин в пределах допуска.
    SameDepth,
}

impl Relation {
    /// Полный список отношений.
    pub const ALL: &'static [Relation] = &[
        Relation::LeftOf,
        Relation::RightOf,
        Relation::Above,
        Relation::Below,
        Relation::Closer,
        Relation::Farther,
        Relation::InFrontOf,
        Relation::Behind,
        Relation::Occludes,
        Relation::OccludedBy,
        Relation::Touches,
        Relation::Inside,
        Relation::Overlaps,
        Relation::SameDepth,
    ];

    /// Имя в snake_case (совпадает с serde-представлением).
    pub fn name(&self) -> &'static str {
        match self {
            Relation::LeftOf => "left_of",
            Relation::RightOf => "right_of",
            Relation::Above => "above",
            Relation::Below => "below",
            Relation::Closer => "closer",
            Relation::Farther => "farther",
            Relation::InFrontOf => "in_front_of",
            Relation::Behind => "behind",
            Relation::Occludes => "occludes",
            Relation::OccludedBy => "occluded_by",
            Relation::Touches => "touches",
            Relation::Inside => "inside",
            Relation::Overlaps => "overlaps",
            Relation::SameDepth => "same_depth",
        }
    }

    /// Обратное отношение (симметричные возвращают себя).
    pub fn inverse(&self) -> Relation {
        match self {
            Relation::LeftOf => Relation::RightOf,
            Relation::RightOf => Relation::LeftOf,
            Relation::Above => Relation::Below,
            Relation::Below => Relation::Above,
            Relation::Closer => Relation::Farther,
            Relation::Farther => Relation::Closer,
            Relation::InFrontOf => Relation::Behind,
            Relation::Behind => Relation::InFrontOf,
            Relation::Occludes => Relation::OccludedBy,
            Relation::OccludedBy => Relation::Occludes,
            Relation::Touches => Relation::Touches,
            Relation::Inside => Relation::Inside,
            Relation::Overlaps => Relation::Overlaps,
            Relation::SameDepth => Relation::SameDepth,
        }
    }

    /// Является ли отношение 2D (в плоскости изображения).
    pub fn is_image_plane(&self) -> bool {
        matches!(
            self,
            Relation::LeftOf | Relation::RightOf | Relation::Above | Relation::Below
        )
    }
}

/// Экземпляр отношения с направлениями и числовой характеристикой.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Relationship {
    /// Субъект.
    pub subject: u32,
    /// Объект.
    pub object: u32,
    /// Тип отношения.
    pub relation: Relation,
    /// Числовая характеристика (расстояние в метрах, разница глубин и т.п.).
    #[serde(default)]
    pub value_m: Option<f64>,
}

impl Relationship {
    /// Текстовая формулировка в терминах `object_<id>` (английский — язык датасета).
    pub fn describe(&self) -> String {
        let v = match self.value_m {
            Some(v) => format!(" ({v:.3} m)"),
            None => String::new(),
        };
        format!(
            "object_{} {} object_{}{v}",
            self.subject,
            self.relation.name(),
            self.object
        )
    }
}

// ---------------------------------------------------------------------------
// Program-разметка QA
// ---------------------------------------------------------------------------

/// Элементарная операция program-разметки QA.
///
/// Программа — последовательность операций над объектами сцены; она
/// превращает ответ в проверяемое вычисление (§7.3: program-based GT).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TaskOp {
    /// Найти объект (2D-локализация по id).
    Locate {
        /// Идентификатор объекта.
        object: u32,
    },
    /// Евклидово расстояние между центрами.
    Distance {
        /// Первый объект.
        a: u32,
        /// Второй объект.
        b: u32,
    },
    /// Угол при вершине `vertex` между `a` и `b`.
    Angle {
        /// Первый объект.
        a: u32,
        /// Вершина угла.
        vertex: u32,
        /// Второй объект.
        b: u32,
    },
    /// Проекция мировой точки объекта в пиксели.
    Project {
        /// Идентификатор объекта.
        object: u32,
    },
    /// Угловой размер объекта с камеры.
    AngularSize {
        /// Идентификатор объекта.
        object: u32,
    },
    /// Физический (метрический) размер объекта.
    PhysicalSize {
        /// Идентификатор объекта.
        object: u32,
    },
    /// Сравнение физических/видимых размеров двух объектов.
    CompareSize {
        /// Первый объект.
        a: u32,
        /// Второй объект.
        b: u32,
    },
    /// Единичное направление из `from` в `to`.
    Direction {
        /// Начало.
        from: u32,
        /// Конец.
        to: u32,
    },
    /// Порядок по глубине (кто ближе).
    DepthOrder {
        /// Первый объект.
        a: u32,
        /// Второй объект.
        b: u32,
    },
    /// Перевод локальной точки объекта в мир.
    TransformPoint {
        /// Идентификатор объекта.
        object: u32,
        /// Локальная точка в осях объекта (метры).
        local: Vec3,
    },
    /// Подсчёт объектов заданного типа.
    Count {
        /// Тип примитива.
        kind: Primitive,
    },
    /// Параметры камеры (фокус, FOV, разрешение).
    CameraParam,
}

impl TaskOp {
    /// Короткое имя операции.
    pub fn name(&self) -> &'static str {
        match self {
            TaskOp::Locate { .. } => "locate",
            TaskOp::Distance { .. } => "distance",
            TaskOp::Angle { .. } => "angle",
            TaskOp::Project { .. } => "project",
            TaskOp::AngularSize { .. } => "angular_size",
            TaskOp::PhysicalSize { .. } => "physical_size",
            TaskOp::CompareSize { .. } => "compare_size",
            TaskOp::Direction { .. } => "direction",
            TaskOp::DepthOrder { .. } => "depth_order",
            TaskOp::TransformPoint { .. } => "transform_point",
            TaskOp::Count { .. } => "count",
            TaskOp::CameraParam => "camera_param",
        }
    }
}

/// Категории QA (SPEC §8.4): пять групп, по которым считается accuracy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QACategory {
    /// Объекты и отношения между ними.
    ObjectsRelations,
    /// Физический размер против видимого (угловой/пиксельный).
    SizePhysicalVsApparent,
    /// Расстояния, направления, углы.
    DistancesDirectionsAngles,
    /// Камера и перспектива (интринсики/экстринсики).
    CameraPerspective,
    /// Геометрические преобразования (local ↔ world).
    GeometricTransforms,
}

impl QACategory {
    /// Все категории в порядке SPEC §8.4.
    pub const ALL: &'static [QACategory] = &[
        QACategory::ObjectsRelations,
        QACategory::SizePhysicalVsApparent,
        QACategory::DistancesDirectionsAngles,
        QACategory::CameraPerspective,
        QACategory::GeometricTransforms,
    ];

    /// Имя категории в snake_case.
    pub fn name(&self) -> &'static str {
        match self {
            QACategory::ObjectsRelations => "objects_relations",
            QACategory::SizePhysicalVsApparent => "size_physical_vs_apparent",
            QACategory::DistancesDirectionsAngles => "distances_directions_angles",
            QACategory::CameraPerspective => "camera_perspective",
            QACategory::GeometricTransforms => "geometric_transforms",
        }
    }
}

/// Один вопрос-ответ с program-разметкой и проверяемым числом.
///
/// Поля `answer_value`, `units`, `tolerance` — расширение схемы: они позволяют
/// проверять ответ автоматически (RL/GRPO, SPEC §10 этап 5) без парсинга
/// свободного текста.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QAItem {
    /// Текст вопроса (английский — язык датасета).
    pub question: String,
    /// Текст эталонного ответа.
    pub answer: String,
    /// Программа вычисления ответа.
    #[serde(default)]
    pub program: Vec<TaskOp>,
    /// Категория.
    pub category: QACategory,
    /// Сложность 1..5 (растёт с числом объектов и глубиной программы).
    pub difficulty: u8,
    /// Ответ проверяем численно.
    pub verifiable: bool,
    /// Численное значение для автопроверки (если ответ — скаляр).
    #[serde(default)]
    pub answer_value: Option<f64>,
    /// Векторный эталон ответа (пиксели `u,v`, координаты `x,y,z`,
    /// единичные направления). Заполняется вместо `answer_value`, когда ответ
    /// по смыслу многокомпонентный.
    #[serde(default)]
    pub answer_vector: Option<Vec<f64>>,
    /// Единицы измерения ответа (`m`, `deg`, `px`, `mm`, `objects`).
    #[serde(default)]
    pub units: Option<String>,
    /// Допуск сравнения для `answer_value`.
    #[serde(default)]
    pub tolerance: Option<f64>,
}

impl QAItem {
    /// Сравнение численного ответа с допуском (для RL/GRPO-верификатора).
    pub fn matches_value(&self, value: f64) -> Result<bool> {
        let Some(expected) = self.answer_value else {
            return Err(DataError::Task(format!(
                "QAItem без answer_value: {}",
                self.question
            )));
        };
        if !value.is_finite() || !expected.is_finite() {
            return Ok(false);
        }
        let tol = self.tolerance.unwrap_or(1e-6).max(0.0);
        Ok((value - expected).abs() <= tol)
    }

    /// Сравнение векторного ответа поэлементно с одним допуском.
    pub fn matches_vector(&self, values: &[f64]) -> Result<bool> {
        let Some(expected) = self.answer_vector.as_ref() else {
            return Err(DataError::Task(format!(
                "QAItem без answer_vector: {}",
                self.question
            )));
        };
        if expected.len() != values.len() {
            return Ok(false);
        }
        let tol = self.tolerance.unwrap_or(1e-6).max(0.0);
        Ok(expected
            .iter()
            .zip(values.iter())
            .all(|(e, v)| v.is_finite() && e.is_finite() && (e - v).abs() <= tol))
    }
}

// ---------------------------------------------------------------------------
// Ground truth сцены
// ---------------------------------------------------------------------------

/// Ground truth одной отрендеренной сцены.
///
/// `bboxes` — 3D-боксы (используются для всех численных ответов),
/// `instance_ids` — id, реально видимые в instance-маске (а не все объекты:
/// часть может быть полностью перекрыта, и это существенно для вопросов об
/// окклюзиях).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneGroundTruth {
    /// Идентификатор сцены (совпадает с seed-производным id).
    pub scene_id: u64,
    /// Путь к RGB-рендеру.
    pub rgb_path: String,
    /// Путь к карте глубины (OpenEXR/npy, метры вдоль луча).
    pub depth_path: String,
    /// Путь к instance-сегментации (PNG 16-bit, значение = id + 1).
    pub seg_path: String,
    /// 3D-боксы объектов.
    pub bboxes: Vec<BBox3>,
    /// Идентификаторы, видимые в instance-маске.
    pub instance_ids: Vec<u32>,
    /// Признак видимости по каждому объекту (в кадре и не перекрыт целиком).
    ///
    /// Именно на него опираются вопросы «сколько объектов» и «что закрывает
    /// что»: считать по всем объектам сцены нельзя — полностью перекрытый
    /// объект на картинке не виден, и ответ противоречил бы изображению.
    #[serde(default)]
    pub visibility: Vec<ObjectVisibility>,
    /// Отношения между объектами.
    #[serde(default)]
    pub relationships: Vec<Relationship>,
    /// Полные записи объектов (нужны для local↔world и материалов).
    #[serde(default)]
    pub objects: Vec<ObjectRecord>,
    /// Камера, которой отрендерена сцена.
    pub camera: CameraParams,
}

impl SceneGroundTruth {
    /// Валидация: пути непустые, id уникальны, `instance_ids ⊆ bboxes`,
    /// камера согласована.
    pub fn validate(&self) -> Result<()> {
        for (name, path) in [
            ("rgb_path", &self.rgb_path),
            ("depth_path", &self.depth_path),
            ("seg_path", &self.seg_path),
        ] {
            if path.trim().is_empty() {
                return Err(DataError::Manifest(format!(
                    "сцена {}: пустой {name}",
                    self.scene_id
                )));
            }
        }
        self.camera.validate()?;

        let mut seen = std::collections::BTreeSet::new();
        for b in &self.bboxes {
            if !seen.insert(b.object_id) {
                return Err(DataError::Manifest(format!(
                    "сцена {}: дублирующийся bbox для объекта {}",
                    self.scene_id, b.object_id
                )));
            }
        }
        for id in &self.instance_ids {
            if !seen.contains(id) {
                return Err(DataError::Manifest(format!(
                    "сцена {}: instance_id {id} отсутствует среди bboxes",
                    self.scene_id
                )));
            }
        }
        for o in &self.objects {
            o.validate()?;
        }
        for r in &self.relationships {
            if !seen.contains(&r.subject) || !seen.contains(&r.object) {
                return Err(DataError::Manifest(format!(
                    "сцена {}: отношение ссылается на отсутствующий объект ({} -> {})",
                    self.scene_id, r.subject, r.object
                )));
            }
        }
        Ok(())
    }

    /// Бокс по id объекта.
    pub fn bbox(&self, id: u32) -> Option<&BBox3> {
        self.bboxes.iter().find(|b| b.object_id == id)
    }

    /// Запись объекта по id.
    pub fn object(&self, id: u32) -> Option<&ObjectRecord> {
        self.objects.iter().find(|o| o.id == id)
    }

    /// Бокс по id или ошибка (для путей исполнения без `Option`-жонглирования).
    pub fn require_bbox(&self, id: u32) -> Result<&BBox3> {
        self.bbox(id).ok_or_else(|| {
            DataError::Task(format!(
                "сцена {}: нет бокса для объекта {id}",
                self.scene_id
            ))
        })
    }

    /// Запись объекта по id или ошибка.
    pub fn require_object(&self, id: u32) -> Result<&ObjectRecord> {
        self.object(id).ok_or_else(|| {
            DataError::Task(format!(
                "сцена {}: нет записи объекта {id} (objects пуст?)",
                self.scene_id
            ))
        })
    }

    /// Все отношения, где участвует объект `id`.
    pub fn relationships_of(&self, id: u32) -> impl Iterator<Item = &Relationship> {
        self.relationships
            .iter()
            .filter(move |r| r.subject == id || r.object == id)
    }

    /// Видимые (по instance-маске) боксы.
    pub fn visible_bboxes(&self) -> Vec<&BBox3> {
        self.bboxes
            .iter()
            .filter(|b| self.instance_ids.contains(&b.object_id))
            .collect()
    }

    /// Идентификаторы видимых объектов — единственный источник счёта для QA.
    ///
    /// Приоритет источников: явный признак [`ObjectVisibility`] (его пишет
    /// [`crate::blender::SceneSpec::ground_truth`]), затем `instance_ids`
    /// (маска), затем все боксы — чтобы GT без признака видимости (например,
    /// собранный тестом или старым пайплайном) не терял вопросы целиком.
    pub fn visible_ids(&self) -> Vec<u32> {
        if !self.visibility.is_empty() {
            let mut ids: Vec<u32> = self
                .visibility
                .iter()
                .filter(|v| v.visible)
                .map(|v| v.object_id)
                .collect();
            ids.sort_unstable();
            ids
        } else if !self.instance_ids.is_empty() {
            let mut ids = self.instance_ids.clone();
            ids.sort_unstable();
            ids
        } else {
            let mut ids: Vec<u32> = self.bboxes.iter().map(|b| b.object_id).collect();
            ids.sort_unstable();
            ids
        }
    }

    /// Видим ли объект `id` (см. [`Self::visible_ids`]).
    pub fn is_visible(&self, id: u32) -> bool {
        self.visible_ids().contains(&id)
    }
}

// ---------------------------------------------------------------------------
// Сплиты
// ---------------------------------------------------------------------------

/// Сплит сцены.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Обучение.
    Train,
    /// Валидация (model selection).
    Val,
    /// Тест (трогать только для финальных метрик).
    Test,
}

impl Split {
    /// Все сплиты.
    pub const ALL: &'static [Split] = &[Split::Train, Split::Val, Split::Test];

    /// Имя для имён каталогов.
    pub fn name(&self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
            Split::Test => "test",
        }
    }

    /// Относится ли сплит к обучению.
    pub fn is_train(&self) -> bool {
        matches!(self, Split::Train)
    }
}

/// Детерминированное назначение сплита по **корневому seed эксперимента** и хешу
/// семейства сцены.
///
/// Важно: `seed` здесь — корневой seed прогона, а не seed отдельной сцены.
/// Именно поэтому все сцены одного семейства гарантированно попадают в один
/// сплит независимо от своего per-scene seed (SPEC §8.5).
///
/// Гарантии (SPEC §8.5):
/// * функция чистая: одинаковые `(seed, family_hash)` → одинаковый сплит;
/// * все сцены одного семейства попадают в один сплит, потому что выбор зависит
///   **только** от `family_hash` (seed смешивается как «соль» эксперимента);
/// * никакой утечки test → train при смене общего числа сцен.
pub fn assign_split(seed: u64, family_hash: u64) -> Split {
    let child = derive_seed(seed, SPLIT_SEED_CHANNEL, family_hash);
    let mut rng = SplitMix64::new(child);
    let x = rng.uniform01();
    if x < TRAIN_FRACTION {
        Split::Train
    } else if x < TRAIN_FRACTION + VAL_FRACTION {
        Split::Val
    } else {
        Split::Test
    }
}

/// Seed сцены и вытекающий из него сплит.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneSeed {
    /// Корневой seed эксперимента.
    pub seed: u64,
    /// Хеш семейства сцены (конфигурация + параметры генератора).
    pub family_hash: u64,
    /// Сплит, назначенный семейству.
    pub split: Split,
}

impl SceneSeed {
    /// Создать seed и назначить сплит по семейству.
    pub fn new(seed: u64, family_hash: u64) -> Self {
        Self {
            seed,
            family_hash,
            split: assign_split(seed, family_hash),
        }
    }

    /// Seed конкретной сцены внутри семейства (поток `index`).
    pub fn scene_seed(&self, index: u64) -> u64 {
        derive_seed(self.seed, self.family_hash, index)
    }
}

// ---------------------------------------------------------------------------
// Манифест
// ---------------------------------------------------------------------------

/// Запись о сцене в манифесте датасета.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneEntry {
    /// Идентификатор сцены.
    pub scene_id: u64,
    /// Seed, которым сцена сэмплирована (для воспроизведения рендера).
    pub seed: u64,
    /// Корневой seed эксперимента — от него и семейства зависит сплит.
    #[serde(default)]
    pub root_seed: u64,
    /// Семейство сцены.
    pub family_hash: u64,
    /// Сплит.
    pub split: Split,
    /// Каталог с артефактами сцены (относительно корня датасета).
    pub dir: String,
    /// Число QA-пар в сцене.
    pub n_qa: usize,
    /// Средняя сложность QA.
    #[serde(default)]
    pub mean_difficulty: f64,
}

/// Манифест синтетического датасета.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneManifest {
    /// Версия схемы.
    pub schema_version: u32,
    /// Генератор (`si-data <version>` + параметры сэмплера).
    #[serde(default)]
    pub generator: String,
    /// Сцены.
    pub scenes: Vec<SceneEntry>,
}

impl SceneManifest {
    /// Пустой манифест текущей версии схемы.
    pub fn new(generator: impl Into<String>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            generator: generator.into(),
            scenes: Vec::new(),
        }
    }

    /// Добавить сцену с проверкой уникальности `scene_id`.
    pub fn push(&mut self, entry: SceneEntry) -> Result<()> {
        if self.scenes.iter().any(|e| e.scene_id == entry.scene_id) {
            return Err(DataError::Manifest(format!(
                "дублирующийся scene_id {}",
                entry.scene_id
            )));
        }
        self.scenes.push(entry);
        Ok(())
    }

    /// Проверка версии схемы и целостности записей.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(DataError::SchemaVersion {
                found: self.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        let mut ids = std::collections::BTreeSet::new();
        for e in &self.scenes {
            if !ids.insert(e.scene_id) {
                return Err(DataError::Manifest(format!(
                    "дублирующийся scene_id {}",
                    e.scene_id
                )));
            }
            if e.dir.trim().is_empty() {
                return Err(DataError::Manifest(format!(
                    "сцена {}: пустой каталог",
                    e.scene_id
                )));
            }
            // Инвариант сплита: метка должна совпадать с детерминированным
            // правилом, вычисленным от корневого seed и семейства.
            let expected = assign_split(e.root_seed, e.family_hash);
            if e.split != expected {
                return Err(DataError::Manifest(format!(
                    "сцена {}: сплит {} не совпадает с детерминированным {} — \
                     это признак утечки через пересборку манифеста",
                    e.scene_id,
                    e.split.name(),
                    expected.name()
                )));
            }
        }
        Ok(())
    }

    /// Число сцен по сплитам.
    pub fn counts(&self) -> [(Split, usize); 3] {
        [Split::Train, Split::Val, Split::Test]
            .map(|s| (s, self.scenes.iter().filter(|e| e.split == s).count()))
    }

    /// Сериализация в pretty-JSON (манифест читается человеком и diff-абельными
    /// инструментами вроде Oxen, THEORY §1).
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Десериализация с проверкой схемы.
    pub fn from_json(text: &str) -> Result<Self> {
        let m: Self = serde_json::from_str(text)?;
        m.validate()?;
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam() -> CameraParams {
        let c = CameraParams::from_look_at(
            [0.0, -5.0, 2.0],
            [0.0, 0.0, 0.0],
            geo::UP_WORLD,
            35.0,
            Projection::Perspective,
            [640, 480],
        );
        match c {
            Ok(c) => c,
            Err(e) => panic!("камера должна собираться: {e}"),
        }
    }

    #[test]
    fn split_is_deterministic_and_family_stable() {
        let a = assign_split(42, 7);
        let b = assign_split(42, 7);
        assert_eq!(a, b);
        // 100 сцен одного семейства — один и тот же сплит: сплит берётся из
        // `SceneSeed` (корневой seed + `family_hash`) и не зависит от индекса
        // сцены, поэтому в набор попадает ровно один сплит.
        let mut splits = std::collections::BTreeSet::new();
        let mut scene_seeds = std::collections::BTreeSet::new();
        for i in 0..100u64 {
            let family = SceneSeed::new(42, 7);
            scene_seeds.insert(family.scene_seed(i));
            splits.insert(family.split);
        }
        // Не даём тесту стать вырожденным: seed'ы сцен внутри семейства разные,
        // а сплит у них всё равно общий.
        assert_eq!(scene_seeds.len(), 100);
        assert_eq!(splits.len(), 1);
    }

    #[test]
    fn split_ratios_are_close_to_target() {
        let n = 20_000u64;
        let mut train = 0usize;
        let mut val = 0usize;
        for f in 0..n {
            match assign_split(2026, f) {
                Split::Train => train += 1,
                Split::Val => val += 1,
                Split::Test => {}
            }
        }
        let tf = train as f64 / n as f64;
        let vf = val as f64 / n as f64;
        assert!((tf - TRAIN_FRACTION).abs() < 0.03, "train = {tf}");
        assert!((vf - VAL_FRACTION).abs() < 0.03, "val = {vf}");
    }

    #[test]
    fn camera_projects_look_at_to_principal_point() {
        let c = cam();
        let pr = c.project([0.0, 0.0, 0.0]);
        assert!(pr.is_ok());
        if let Ok(pr) = pr {
            let (cx, cy) = c.principal_point();
            assert!(!pr.behind_camera);
            assert!((pr.u - cx).abs() < 1e-6, "u = {}", pr.u);
            assert!((pr.v - cy).abs() < 1e-6, "v = {}", pr.v);
        }
    }

    #[test]
    fn camera_rejects_degenerate_up() {
        let r = CameraParams::from_look_at(
            [0.0, -5.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            35.0,
            Projection::Perspective,
            [64, 48],
        );
        assert!(r.is_err());
    }

    #[test]
    fn bbox_from_center_size_and_gap() {
        let a = BBox3::from_center_size(0, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        let b = BBox3::from_center_size(1, [3.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        assert!(a.is_ok() && b.is_ok());
        if let (Ok(a), Ok(b)) = (a, b) {
            // `a` занимает x ∈ [−1, 1], `b` — x ∈ [2, 4], по `y` и `z` они
            // совпадают ([−1, 1]), значит вклад в зазор даёт только `x`:
            // 2 − 1 = 1 м.
            assert!((a.gap_m(&b) - 1.0).abs() < 1e-9);
            assert!((b.gap_m(&a) - 1.0).abs() < 1e-9);
            assert!(!a.intersects(&b, 1e-9));
        }
    }

    #[test]
    fn relation_inverse_is_involution() {
        for r in Relation::ALL {
            assert_eq!(r.inverse().inverse(), *r);
        }
        assert_eq!(Relation::ALL.len(), 14);
    }
}
