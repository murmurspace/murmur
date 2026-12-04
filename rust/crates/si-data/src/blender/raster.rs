//! Программный ray-cast растеризатор сцены: **кто на самом деле виден в кадре**.
//!
//! Зачем это здесь. Раньше видимость считалась по 2D-рамкам спроецированных
//! AABB ([`crate::manifest::ObjectVisibility`] заполнялся пересечением
//! прямоугольников). Такой способ систематически завышает перекрытие: рамка
//! сферы покрывает ~78% её собственной площади (квадрат вокруг круга), поэтому
//! видимый объект объявлялся закрытым, а пустые углы рамки окклюдера
//! засчитывались как перекрытие. Порядок по глубине брался по центру AABB, что
//! для объектов разного размера даёт обратный порядок.
//!
//! Здесь вместо этого:
//!
//! 1. из камеры испускается луч через центр каждого пикселя (или через каждые
//!    `step` пикселей — см. [`RasterOptions`]);
//! 2. луч пересекается с **настоящими** примитивами объекта (куб, сфера,
//!    цилиндр, конус, compound) в его локальной системе координат;
//! 3. ближайшее попадание даёт владельца пикселя, попадание в объект вообще —
//!    его силуэт.
//!
//! Это та же модель, что и у Blender (пинхолл + осевой масштаб объекта), но
//! посчитанная аналитически, поэтому результат сравним с instance-маской из
//! EXR пиксель в пиксель — см. [`crate::blender::validate`].
//!
//! ## Что здесь считается «видимым»
//!
//! Объект **видим**, если он даёт хотя бы один пиксель (`visible_px > 0`), а не
//! «если целиком в кадре и не перекрыт целиком». Объект, обрезанный краем
//! кадра, на картинке есть — и вопрос «сколько объектов видно» должен отвечать
//! по картинке. Доля видимого силуэта (`visible_px / silhouette_px`) остаётся
//! как число для отчётов и для частичной видимости.
//!
//! ## Геометрия примитивов
//!
//! Единичный примитив у всех — центр в нуле, размер 1 (`unit_half_extent =
//! 0.5`), поэтому локальные координаты луча делятся на `ObjectRecord::scale`:
//!
//! | Примитив | Локальное тело |
//! |---|---|
//! | `cube` | `[-0.5, 0.5]³` |
//! | `sphere` | шар радиуса `0.5` |
//! | `cylinder` | `x² + y² ≤ 0.25`, `z ∈ [-0.5, 0.5]` |
//! | `cone` | радиус `0.5·(0.5 − z)` при `z ∈ [-0.5, 0.5]` |
//! | `compound` | `[-0.5,0.5]² × [-0.5,0]` ∪ `[-0.25,0.25]² × [0,0.5]` |
//!
//! Таблица обязана совпадать с `render_scene.py` (см.
//! [`super::render_script`]): если меш в Blender окажется больше объявленного
//! бокса, аналитическая маска разойдётся с рендером — и это ровно то, что
//! ловит [`super::validate`].

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};
use crate::geometry as geo;
use crate::geometry::Vec3;
use crate::manifest::{CameraParams, ObjectRecord, ObjectVisibility, Primitive, Projection};

/// Минимальный положительный параметр луча: попадания «за спиной» и в саму
/// камеру не считаются.
pub const MIN_RAY_T: f64 = 1e-6;

/// Пиксельные границы объекта (включительно).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelBounds {
    /// Минимальный `u`.
    pub min_u: u32,
    /// Минимальный `v`.
    pub min_v: u32,
    /// Максимальный `u`.
    pub max_u: u32,
    /// Максимальный `v`.
    pub max_v: u32,
}

impl PixelBounds {
    /// Пересечение двух прямоугольников; `None` — не пересекаются.
    pub fn intersect(&self, other: &PixelBounds) -> Option<PixelBounds> {
        let min_u = self.min_u.max(other.min_u);
        let min_v = self.min_v.max(other.min_v);
        let max_u = self.max_u.min(other.max_u);
        let max_v = self.max_v.min(other.max_v);
        if min_u > max_u || min_v > max_v {
            None
        } else {
            Some(PixelBounds {
                min_u,
                min_v,
                max_u,
                max_v,
            })
        }
    }

    /// Площадь в пикселях.
    pub fn area_px(&self) -> u64 {
        (self.max_u - self.min_u + 1) as u64 * (self.max_v - self.min_v + 1) as u64
    }

    /// Площадь пересечения с другим прямоугольником.
    pub fn intersection_area_px(&self, other: &PixelBounds) -> u64 {
        self.intersect(other).map(|b| b.area_px()).unwrap_or(0)
    }

    /// IoU двух прямоугольников, `[0, 1]`.
    pub fn iou(&self, other: &PixelBounds) -> f64 {
        let inter = self.intersection_area_px(other);
        if inter == 0 {
            return 0.0;
        }
        let union = self.area_px() + other.area_px() - inter;
        inter as f64 / union.max(1) as f64
    }
}

/// Параметры растеризации.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RasterOptions {
    /// Шаг сетки лучей в пикселях: `1` — каждый пиксель кадра.
    pub step: usize,
}

impl RasterOptions {
    /// Шаг по умолчанию для разрешения: не больше ~300K лучей на кадр.
    ///
    /// Полный перебор 640×480 (307K лучей) — это единицы миллисекунд на сцену
    /// (быстрее любого рендера), поэтому уменьшать шаг есть смысл только на
    /// больших разрешениях, где стоимость растёт квадратично.
    pub fn for_resolution(resolution: [u32; 2]) -> Self {
        let pixels = f64::from(resolution[0]) * f64::from(resolution[1]);
        let step = (pixels / 300_000.0).sqrt().ceil().max(1.0);
        Self {
            step: step as usize,
        }
    }

    /// Шаг ровно в один пиксель (для сверки с маской рендера).
    pub fn exact() -> Self {
        Self { step: 1 }
    }
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self::exact()
    }
}

/// Результат растеризации: кто владеет каждым сэмплом кадра.
///
/// Буферы индексируются номером **сэмпла** (`(v / step) * width_samples +
/// (u / step)`), а координаты сэмпла переводятся в пиксели через
/// [`SceneRaster::sample_center`].
#[derive(Debug, Clone, PartialEq)]
pub struct SceneRaster {
    /// Ширина кадра в пикселях.
    pub width: usize,
    /// Высота кадра в пикселях.
    pub height: usize,
    /// Шаг сетки лучей.
    pub step: usize,
    /// id объектов в порядке битов.
    ids: Vec<u32>,
    /// Ближайший объект на луче (`None` — фон).
    nearest: Vec<Option<u32>>,
    /// Битовая маска объектов, которых луч достиг: бит `i` — `ids[i]`.
    hits: Vec<u64>,
}

impl SceneRaster {
    /// Число сэмплов по горизонтали.
    pub fn samples_x(&self) -> usize {
        self.width.div_ceil(self.step)
    }

    /// Число сэмплов по вертикали.
    pub fn samples_y(&self) -> usize {
        self.height.div_ceil(self.step)
    }

    /// Число сэмплов (лучей).
    pub fn sample_count(&self) -> usize {
        self.samples_x() * self.samples_y()
    }

    /// Пиксельный центр сэмпла `(sx, sy)`.
    pub fn sample_center(&self, sx: usize, sy: usize) -> (f64, f64) {
        let u = (sx * self.step) as f64 + (self.step as f64) / 2.0;
        let v = (sy * self.step) as f64 + (self.step as f64) / 2.0;
        (u, v)
    }

    /// Сэмпл, в который попадает пиксель `(u, v)`.
    pub fn sample_of_pixel(&self, u: usize, v: usize) -> Option<usize> {
        if u >= self.width || v >= self.height {
            return None;
        }
        Some((v / self.step) * self.samples_x() + (u / self.step))
    }

    /// Ближайший объект в сэмпле `index`.
    pub fn nearest_at(&self, index: usize) -> Option<u32> {
        self.nearest.get(index).copied().flatten()
    }

    /// Битовая маска объектов, которых достиг луч `index`.
    pub fn hits_at(&self, index: usize) -> u64 {
        self.hits.get(index).copied().unwrap_or(0)
    }

    /// Бит объекта `id` в маске попаданий.
    pub fn bit_of(&self, id: u32) -> Option<u64> {
        self.ids
            .iter()
            .position(|&candidate| candidate == id)
            .map(|index| 1u64 << index)
    }

    /// Пиксели, где объект ближе всех (то, что видно на картинке).
    pub fn visible_px(&self, id: u32) -> u64 {
        self.nearest.iter().filter(|n| **n == Some(id)).count() as u64
    }

    /// Пиксели силуэта объекта без учёта перекрытий.
    pub fn silhouette_px(&self, id: u32) -> u64 {
        match self.bit_of(id) {
            Some(bit) => self.hits.iter().filter(|mask| *mask & bit != 0).count() as u64,
            None => 0,
        }
    }

    /// Доля видимого силуэта `visible_px / silhouette_px`, `[0, 1]`.
    ///
    /// `0.0`, если силуэта нет: у объекта вне кадра не бывает «частичной
    /// видимости».
    pub fn visible_fraction(&self, id: u32) -> f64 {
        let silhouette = self.silhouette_px(id);
        if silhouette == 0 {
            return 0.0;
        }
        self.visible_px(id) as f64 / silhouette as f64
    }

    /// Пиксельная доля объекта от всей площади кадра (в сэмплах).
    pub fn share_of_frame(&self, id: u32) -> f64 {
        let total = self.sample_count();
        if total == 0 {
            return 0.0;
        }
        self.visible_px(id) as f64 / total as f64
    }

    /// Границы силуэта объекта в пикселях (без учёта перекрытий).
    pub fn silhouette_bounds(&self, id: u32) -> Option<PixelBounds> {
        let bit = self.bit_of(id)?;
        self.bounds(|index| self.hits_at(index) & bit != 0)
    }

    /// Границы видимых пикселей объекта.
    pub fn visible_bounds(&self, id: u32) -> Option<PixelBounds> {
        self.bounds(|index| self.nearest_at(index) == Some(id))
    }

    fn bounds(&self, predicate: impl Fn(usize) -> bool) -> Option<PixelBounds> {
        let mut acc: Option<PixelBounds> = None;
        let mut index = 0usize;
        for sy in 0..self.samples_y() {
            for sx in 0..self.samples_x() {
                if predicate(index) {
                    let u = sx * self.step;
                    let v = sy * self.step;
                    let pixel = PixelBounds {
                        min_u: u as u32,
                        min_v: v as u32,
                        max_u: u as u32,
                        max_v: v as u32,
                    };
                    acc = Some(match acc {
                        None => pixel,
                        Some(current) => PixelBounds {
                            min_u: current.min_u.min(pixel.min_u),
                            min_v: current.min_v.min(pixel.min_v),
                            max_u: current.max_u.max(pixel.max_u),
                            max_v: current.max_v.max(pixel.max_v),
                        },
                    });
                }
                index += 1;
            }
        }
        acc
    }

    /// Кто занимает пиксели силуэта объекта: `id -> число пикселей`.
    ///
    /// Это ядро проверки запланированных окклюзий: если силуэт дальнего
    /// объекта занимает **не** запланированный ближний объект, значит в кадре
    /// перекрытие создал кто-то третий (ровно тот дефект, который был в
    /// `occlusion_pairs` без верификации).
    pub fn occluders_of(&self, id: u32) -> Vec<(u32, u64)> {
        let Some(bit) = self.bit_of(id) else {
            return Vec::new();
        };
        let mut counts: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
        for index in 0..self.sample_count() {
            if self.hits_at(index) & bit == 0 {
                continue;
            }
            let owner = self.nearest_at(index).filter(|owner| *owner != id);
            if let Some(owner) = owner {
                *counts.entry(owner).or_insert(0) += 1;
            }
        }
        counts.into_iter().collect()
    }
}

/// Растеризовать сцену: ближайший объект на каждый луч.
///
/// `objects` — записи объектов (положение, поворот, масштаб, примитив).
/// Сцена без объектов даёт полностью пустой растр — это валидный результат,
/// а не ошибка.
pub fn rasterize(
    cam: &CameraParams,
    objects: &[ObjectRecord],
    options: RasterOptions,
) -> Result<SceneRaster> {
    if options.step == 0 {
        return Err(DataError::Blender(
            "RasterOptions::step должен быть > 0".into(),
        ));
    }
    if objects.len() > 64 {
        return Err(DataError::Blender(format!(
            "растеризатор хранит до 64 объектов (битовая маска попаданий), получено {}",
            objects.len()
        )));
    }
    for object in objects {
        object.validate()?;
    }

    let width = cam.resolution[0] as usize;
    let height = cam.resolution[1] as usize;
    let samples_x = width.div_ceil(options.step);
    let samples_y = height.div_ceil(options.step);

    let forward = cam.forward()?;
    let right = cam.right()?;
    let down = cam.down()?;
    let (cx, cy) = cam.principal_point();

    let mut nearest = vec![None; samples_x * samples_y];
    let mut hits = vec![0u64; samples_x * samples_y];

    for sy in 0..samples_y {
        for sx in 0..samples_x {
            let u = (sx * options.step) as f64 + options.step as f64 / 2.0;
            let v = (sy * options.step) as f64 + options.step as f64 / 2.0;
            let (origin, dir) = match cam.projection {
                Projection::Perspective => {
                    let x = (u - cx) / cam.fx_px();
                    let y = (v - cy) / cam.fy_px();
                    let mut d = geo::add(forward, geo::scale(x, right));
                    d = geo::add(d, geo::scale(y, down));
                    (cam.position, geo::normalize(d)?)
                }
                Projection::Orthographic => {
                    // Ортокамера: `intrinsics[0][0]` — пиксели на метр.
                    let s = cam.fx_px();
                    let x = (u - cx) / s;
                    let y = (v - cy) / s;
                    let mut o = geo::add(cam.position, geo::scale(x, right));
                    o = geo::add(o, geo::scale(y, down));
                    (o, forward)
                }
            };
            let index = sy * samples_x + sx;
            let mut nearest_t = f64::INFINITY;
            let mut nearest_id = None;
            let mut hit_mask = 0u64;
            for (slot, object) in objects.iter().enumerate() {
                if let Some(t) = hit_object(object, origin, dir)? {
                    hit_mask |= 1u64 << slot;
                    if t < nearest_t {
                        nearest_t = t;
                        nearest_id = Some(object.id);
                    }
                }
            }
            hits[index] = hit_mask;
            nearest[index] = nearest_id;
        }
    }

    Ok(SceneRaster {
        width,
        height,
        step: options.step,
        ids: objects.iter().map(|o| o.id).collect(),
        nearest,
        hits,
    })
}

/// Видимость объектов сцены по аналитической растеризации.
///
/// Заменяет прежнюю оценку по пересечению 2D-рамок AABB: см. документацию
/// модуля. `cfg.eps_share` — минимальная пиксельная доля, при которой объект
/// считается видимым (по умолчанию `0.0`: достаточно одного пикселя).
pub fn derive_visibility(
    cam: &CameraParams,
    objects: &[ObjectRecord],
    cfg: &VisibilityConfig,
) -> Result<Vec<ObjectVisibility>> {
    let options = cfg.options(cam.resolution);
    let raster = rasterize(cam, objects, options)?;
    let mut out = Vec::with_capacity(objects.len());
    for object in objects {
        let silhouette_px = raster.silhouette_px(object.id);
        let visible_px = raster.visible_px(object.id);
        let visible_fraction = raster.visible_fraction(object.id);
        let pixel_share = raster.share_of_frame(object.id);
        out.push(ObjectVisibility {
            object_id: object.id,
            in_frame: silhouette_px > 0,
            visible_fraction,
            visible: pixel_share > cfg.eps_share && visible_px > 0,
            visible_px: visible_px.min(u64::from(u32::MAX)) as u32,
            silhouette_px: silhouette_px.min(u64::from(u32::MAX)) as u32,
        });
    }
    Ok(out)
}

/// Настройки аналитической видимости.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibilityConfig {
    /// Минимальная доля пикселей кадра, при которой объект видим.
    ///
    /// `0.0` — «есть хотя бы один пиксель». Ноль осмыслен: объект размером в
    /// пару пикселей на картинке существует, и вопрос «сколько объектов»
    /// обязан его считать.
    pub eps_share: f64,
    /// Шаг сетки лучей; `0` — выбрать по разрешению ([`RasterOptions::for_resolution`]).
    pub step: usize,
}

impl VisibilityConfig {
    /// Шаг сетки для конкретного разрешения.
    pub fn options(&self, resolution: [u32; 2]) -> RasterOptions {
        if self.step > 0 {
            RasterOptions { step: self.step }
        } else {
            RasterOptions::for_resolution(resolution)
        }
    }
}

impl Default for VisibilityConfig {
    fn default() -> Self {
        Self {
            eps_share: 0.0,
            step: 0,
        }
    }
}

/// Пересечение луча с объектом; `t` — параметр вдоль `dir` (в метрах, т.к.
/// `dir` нормирован).
fn hit_object(object: &ObjectRecord, origin: Vec3, dir: Vec3) -> Result<Option<f64>> {
    if !(object.scale[0] > 0.0 && object.scale[1] > 0.0 && object.scale[2] > 0.0) {
        return Err(DataError::Blender(format!(
            "объект {}: масштаб должен быть положительным, получено {:?}",
            object.id, object.scale
        )));
    }
    // Мир → локальная система объекта: q = S^{-1} · R^T · (p − position).
    let rot_t = geo::mat3_transpose(geo::euler_xyz_mat(object.rotation_euler));
    let rel = geo::sub(origin, object.position);
    let o = div_axis(geo::mat3_mul_vec(rot_t, rel), object.scale);
    let d = div_axis(geo::mat3_mul_vec(rot_t, dir), object.scale);

    let t = match object.kind {
        Primitive::Cube => hit_box(o, d, [-0.5; 3], [0.5; 3]),
        Primitive::Sphere => hit_sphere(o, d, 0.5),
        Primitive::Cylinder => hit_cylinder(o, d),
        Primitive::Cone => hit_cone(o, d),
        Primitive::Compound => {
            let lower = hit_box(o, d, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.0]);
            let upper = hit_box(o, d, [-0.25, -0.25, 0.0], [0.25, 0.25, 0.5]);
            match (lower, upper) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
        }
    };
    Ok(t.filter(|t| *t > MIN_RAY_T))
}

fn div_axis(v: Vec3, s: Vec3) -> Vec3 {
    [v[0] / s[0], v[1] / s[1], v[2] / s[2]]
}

/// Пересечение с осевым боксом (`slab`-метод).
fn hit_box(origin: Vec3, dir: Vec3, lo: Vec3, hi: Vec3) -> Option<f64> {
    let mut t_near = f64::NEG_INFINITY;
    let mut t_far = f64::INFINITY;
    for axis in 0..3 {
        let (o, d) = (origin[axis], dir[axis]);
        if d.abs() < 1e-12 {
            if o < lo[axis] || o > hi[axis] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let mut t0 = (lo[axis] - o) * inv;
        let mut t1 = (hi[axis] - o) * inv;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        t_near = t_near.max(t0);
        t_far = t_far.min(t1);
        if t_near > t_far {
            return None;
        }
    }
    if t_far < MIN_RAY_T {
        return None;
    }
    Some(if t_near > MIN_RAY_T { t_near } else { t_far })
}

/// Пересечение с шаром радиуса `radius` в начале координат.
fn hit_sphere(origin: Vec3, dir: Vec3, radius: f64) -> Option<f64> {
    let a = geo::dot(dir, dir);
    let b = 2.0 * geo::dot(origin, dir);
    let c = geo::dot(origin, origin) - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 || a.abs() < 1e-15 {
        return None;
    }
    let sqrt = disc.sqrt();
    let t0 = (-b - sqrt) / (2.0 * a);
    let t1 = (-b + sqrt) / (2.0 * a);
    if t0 > MIN_RAY_T {
        Some(t0)
    } else if t1 > MIN_RAY_T {
        Some(t1)
    } else {
        None
    }
}

/// Пересечение с цилиндром: радиус `0.5`, ось `Z`, `z ∈ [-0.5, 0.5]`.
fn hit_cylinder(origin: Vec3, dir: Vec3) -> Option<f64> {
    let radius = 0.5;
    let mut best: Option<f64> = None;
    // Боковая поверхность: x² + y² = r².
    let a = dir[0] * dir[0] + dir[1] * dir[1];
    let b = 2.0 * (origin[0] * dir[0] + origin[1] * dir[1]);
    let c = origin[0] * origin[0] + origin[1] * origin[1] - radius * radius;
    if a.abs() > 1e-15 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sqrt = disc.sqrt();
            for t in [(-b - sqrt) / (2.0 * a), (-b + sqrt) / (2.0 * a)] {
                if t > MIN_RAY_T {
                    let z = origin[2] + t * dir[2];
                    if (-0.5..=0.5).contains(&z) {
                        best = Some(best.map_or(t, |current: f64| current.min(t)));
                        break;
                    }
                }
            }
        }
    }
    // Крышки `z = ±0.5`.
    if dir[2].abs() > 1e-15 {
        for cap in [-0.5, 0.5] {
            let t = (cap - origin[2]) / dir[2];
            if t > MIN_RAY_T {
                let x = origin[0] + t * dir[0];
                let y = origin[1] + t * dir[1];
                if x * x + y * y <= radius * radius {
                    best = Some(best.map_or(t, |current: f64| current.min(t)));
                }
            }
        }
    }
    best
}

/// Пересечение с конусом: вершина в `z = 0.5`, основание радиуса `0.5` в `z = -0.5`.
fn hit_cone(origin: Vec3, dir: Vec3) -> Option<f64> {
    // Радиус как функция z: r(z) = 0.5 * (0.5 − z) = 0.25 − 0.5·z.
    // Уравнение поверхности: x² + y² = (0.25 − 0.5·z)².
    let (ox, oy, oz) = (origin[0], origin[1], origin[2]);
    let (dx, dy, dz) = (dir[0], dir[1], dir[2]);
    // Коэффициенты квадратного уравнения A·t² + B·t + C = 0, полученные
    // подстановкой z = oz + t·dz в (x² + y²) − (0.25 − 0.5·z)² = 0.
    let a_coef = dx * dx + dy * dy - 0.25 * dz * dz;
    let b_coef = 2.0 * (ox * dx + oy * dy) + 0.25 * dz - 0.5 * oz * dz;
    let c_coef = ox * ox + oy * oy - 0.0625 + 0.25 * oz - 0.25 * oz * oz;
    let mut best: Option<f64> = None;
    if a_coef.abs() > 1e-15 {
        let disc = b_coef * b_coef - 4.0 * a_coef * c_coef;
        if disc >= 0.0 {
            let sqrt = disc.sqrt();
            for t in [
                (-b_coef - sqrt) / (2.0 * a_coef),
                (-b_coef + sqrt) / (2.0 * a_coef),
            ] {
                if t > MIN_RAY_T {
                    let z = oz + t * dz;
                    if (-0.5..=0.5).contains(&z) {
                        best = Some(best.map_or(t, |current: f64| current.min(t)));
                        break;
                    }
                }
            }
        }
    }
    // Основание `z = -0.5` (диск радиуса 0.5).
    if dz.abs() > 1e-15 {
        let t = (-0.5 - oz) / dz;
        if t > MIN_RAY_T {
            let x = ox + t * dx;
            let y = oy + t * dy;
            if x * x + y * y <= 0.25 {
                best = Some(best.map_or(t, |current: f64| current.min(t)));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Projection;

    /// Камера, смотрящая строго вдоль `+Y`: оси кадра совпадают с `X` (вправо)
    /// и `−Z` (вниз), поэтому тестовые сцены считаются руками.
    fn camera(resolution: [u32; 2]) -> CameraParams {
        CameraParams::from_look_at(
            [0.0, -4.0, 1.0],
            [0.0, 0.0, 1.0],
            geo::UP_WORLD,
            35.0,
            Projection::Perspective,
            resolution,
        )
        .expect("камера собирается")
    }

    fn object(id: u32, kind: Primitive, position: Vec3, size: Vec3) -> ObjectRecord {
        ObjectRecord {
            id,
            kind,
            position,
            rotation_euler: [0.0, 0.0, 0.0],
            // `physical_size = scale` для единичного примитива (unit_half_extent = 0.5).
            scale: size,
            physical_size: size,
            material: None,
        }
    }

    fn visibility(objects: &[ObjectRecord], cam: &CameraParams) -> Vec<ObjectVisibility> {
        derive_visibility(cam, objects, &VisibilityConfig::default()).expect("видимость считается")
    }

    #[test]
    fn single_object_fills_its_own_silhouette() {
        let cam = camera([160, 120]);
        let objects = [object(0, Primitive::Cube, [0.0, 0.0, 1.0], [0.4; 3])];
        let vis = visibility(&objects, &cam);
        assert_eq!(vis.len(), 1);
        let v = vis[0];
        assert!(v.in_frame, "объект в кадре");
        assert!(v.visible, "объект видим");
        assert_eq!(v.visible_fraction, 1.0, "полностью виден");
        assert!(
            v.visible_px > 100,
            "куб занимает заметную площадь: {}",
            v.visible_px
        );
        assert_eq!(v.visible_px, v.silhouette_px, "перекрывать некому");
    }

    /// Дефект «перекрытие по рамкам»: пустые углы 2D-рамки сферы больше не
    /// считаются перекрытием. Куб стоит в углу рамки сферы — внутри её
    /// прямоугольника, но вне её диска — и остаётся видимым.
    #[test]
    fn sphere_rect_corner_does_not_occlude_neighbour() {
        let cam = camera([240, 180]);
        // Сфера радиуса 1 на дистанции 4: её диск — 0.258 в тангенсных
        // координатах кадра, а рамка (квадрат вокруг диска) доходит до 0.258 по
        // каждой оси, то есть до 0.365 по диагонали.
        let sphere = object(0, Primitive::Sphere, [0.0, 0.0, 1.0], [2.0; 3]);
        // Куб 0.2³ на дистанции 6: центр в (0.22, 0.22) тангенсных координат —
        // внутри рамки по каждой оси (0.22 + 0.017 < 0.258), но ближайший угол
        // на расстоянии 0.287 от оси, то есть вне диска сферы.
        let cube = object(1, Primitive::Cube, [1.32, 2.0, 2.32], [0.2; 3]);
        let vis = visibility(&[sphere, cube], &cam);
        let cube_vis = vis[1];
        assert!(cube_vis.in_frame, "куб в кадре");
        assert!(
            cube_vis.visible,
            "куб не за сферой, а в углу её рамки: visible_fraction = {}",
            cube_vis.visible_fraction
        );
        // Прежняя модель по рамкам дала бы ровно 0.0 («закрыт целиком»);
        // здесь допускаем единицы пикселей касания, но не перекрытие.
        assert!(
            cube_vis.visible_fraction > 0.95,
            "рамка сферы не должна перекрывать куб: {}",
            cube_vis.visible_fraction
        );
    }

    #[test]
    fn fully_hidden_object_has_zero_fraction() {
        let cam = camera([160, 120]);
        let near = object(0, Primitive::Cube, [0.0, 0.0, 1.0], [0.8; 3]);
        let far = object(1, Primitive::Cube, [0.0, 3.5, 1.0], [0.2; 3]);
        let vis = visibility(&[near, far], &cam);
        assert!(vis[0].visible, "ближний виден");
        assert_eq!(vis[0].visible_fraction, 1.0);
        assert!(
            vis[1].silhouette_px > 0,
            "силуэт дальнего существует, хотя он закрыт"
        );
        assert_eq!(vis[1].visible_px, 0, "дальний целиком закрыт ближним");
        assert!(!vis[1].visible, "закрытый целиком объект невидим");
    }

    /// Объект частично закрыт: не «всё или ничего».
    #[test]
    fn partial_occlusion_gives_fraction_between_zero_and_one() {
        let cam = camera([200, 150]);
        let near = object(0, Primitive::Cube, [-0.15, 0.0, 1.0], [0.5; 3]);
        let far = object(1, Primitive::Cube, [0.15, 1.2, 1.0], [0.5; 3]);
        let vis = visibility(&[near, far], &cam);
        let fraction = vis[1].visible_fraction;
        assert!(
            fraction > 0.0 && fraction < 1.0,
            "частичное перекрытие: fraction = {fraction}"
        );
        assert!(vis[1].visible, "частично видимый объект видим");
        assert!(vis[1].visible_px > 0 && vis[1].visible_px < vis[1].silhouette_px);
    }

    /// Объект перед большим объектом не закрывается им, хотя их 2D-рамки
    /// пересекаются: перекрытие решает попадание луча, а не рамки.
    #[test]
    fn object_in_front_of_larger_object_is_not_hidden_by_it() {
        let cam = camera([200, 150]);
        let behind = object(0, Primitive::Sphere, [0.0, 2.5, 1.0], [2.0; 3]);
        let front = object(1, Primitive::Sphere, [0.0, 0.2, 1.0], [0.4; 3]);
        let vis = visibility(&[behind, front], &cam);
        assert!(vis[0].visible, "дальняя сфера видна вокруг ближней");
        assert!(vis[1].visible, "передняя сфера видна");
        assert_eq!(
            vis[1].visible_fraction, 1.0,
            "передняя сфера ничем не закрыта: {}",
            vis[1].visible_fraction
        );
        assert!(
            vis[0].visible_fraction < 1.0,
            "дальняя сфера частично закрыта передней: {}",
            vis[0].visible_fraction
        );
    }

    /// Дефект «все 8 углов в кадре»: объект, срезанный краем кадра, на
    /// картинке есть, и признак `in_frame` больше не зависит от 8 углов.
    #[test]
    fn object_cut_by_frame_edge_is_visible() {
        let cam = camera([160, 120]);
        // Объект настолько велик и сдвинут, что вылезает за левый край.
        let big = object(0, Primitive::Cube, [-2.2, 0.0, 1.0], [1.2; 3]);
        let vis = visibility(&[big], &cam);
        assert!(vis[0].silhouette_px > 0, "силуэт в кадре");
        assert!(vis[0].in_frame, "обрезанный край кадра объект — в кадре");
        assert!(vis[0].visible, "и он виден");
        assert_eq!(
            vis[0].visible_fraction, 1.0,
            "перекрытий нет, доля видимого силуэта = 1"
        );
    }

    #[test]
    fn occluders_are_attributed_to_the_right_object() {
        let cam = camera([160, 120]);
        let near = object(0, Primitive::Cube, [0.0, 0.0, 1.0], [0.8; 3]);
        let far = object(1, Primitive::Cube, [0.0, 3.5, 1.0], [0.4; 3]);
        let raster = rasterize(
            &cam,
            &[near, far],
            RasterOptions {
                step: RasterOptions::for_resolution(cam.resolution).step,
            },
        )
        .expect("растр строится");
        let occluders = raster.occluders_of(1);
        assert_eq!(
            occluders.len(),
            1,
            "закрывает ровно один объект: {occluders:?}"
        );
        assert_eq!(occluders[0].0, 0, "закрывает ближний");
        assert!(occluders[0].1 > 0);
    }

    #[test]
    fn primitive_intersections_agree_with_known_points() {
        // Луч из (0, −3, 0) вдоль +Y должен попасть в куб 1×1×1 в нуле на t = 2.5.
        let t = hit_box([0.0, -3.0, 0.0], [0.0, 1.0, 0.0], [-0.5; 3], [0.5; 3]);
        assert!((t.expect("попадание") - 2.5).abs() < 1e-9);
        // Сфера радиуса 0.5 — на t = 2.5.
        let t = hit_sphere([0.0, -3.0, 0.0], [0.0, 1.0, 0.0], 0.5).expect("попадание");
        assert!((t - 2.5).abs() < 1e-9);
        // Цилиндр: боковая поверхность на том же расстоянии.
        let t = hit_cylinder([0.0, -3.0, 0.0], [0.0, 1.0, 0.0]).expect("попадание");
        assert!((t - 2.5).abs() < 1e-9);
        // Конус: луч вдоль оси −Z встречает вершину z = 0.5 на t = 2.5.
        let t = hit_cone([0.0, 0.0, 3.0], [0.0, 0.0, -1.0]).expect("попадание в вершину");
        assert!((t - 2.5).abs() < 1e-9, "получили {t}");
        // Луч в плоскости z = 0 идёт через сечение радиуса 0.25: боковая
        // поверхность на y = −0.25, то есть t = 2.75.
        let t = hit_cone([0.0, -3.0, 0.0], [0.0, 1.0, 0.0]).expect("попадание в бок");
        assert!((t - 2.75).abs() < 1e-9, "получили {t}");
        // Луч мимо куба — промах.
        assert!(hit_box([0.9, -3.0, 0.0], [0.0, 1.0, 0.0], [-0.5; 3], [0.5; 3]).is_none());
        // Луч в обратную сторону — попадания нет.
        assert!(hit_sphere([0.0, -3.0, 0.0], [0.0, -1.0, 0.0], 0.5).is_none());
    }

    #[test]
    fn too_many_objects_is_an_error_not_silent_truncation() {
        let cam = camera([32, 32]);
        let objects: Vec<ObjectRecord> = (0..65)
            .map(|id| object(id, Primitive::Cube, [0.0, 0.0, 1.0], [0.1; 3]))
            .collect();
        let error = rasterize(&cam, &objects, RasterOptions::exact()).expect_err("65 > 64");
        assert!(format!("{error}").contains("до 64 объектов"), "{error}");
    }
}
