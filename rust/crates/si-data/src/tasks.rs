//! Генерация проверяемых QA из ground truth сцены (SPEC §8.4, THEORY §3).
//!
//! Никакого Blender на этом этапе: всё считается из
//! [`crate::manifest::SceneGroundTruth`] и [`CameraParams`] — 3D-боксов, записей объектов, интринсиков/экстринсиков.
//! Каждый ответ — это либо число с единицами (`answer_value`), либо вектор
//! (`answer_vector`), поэтому пайплайн RL/GRPO может проверять ответ без
//! парсинга свободного текста (SPEC §10 этап 5).
//!
//! Пять категорий SPEC §8.4 и их математика:
//!
//! | Категория | Что считается |
//! |---|---|
//! | `objects_relations` | счётчики, порядок в изображении, окклюзии, касания |
//! | `size_physical_vs_apparent` | физический размер vs `2·atan(r/d)` vs пиксели |
//! | `distances_directions_angles` | расстояния, `atan2`-азимут, угол при вершине |
//! | `camera_perspective` | `K·[R\|t]·p`, глубина, FOV, `fx` в пикселях |
//! | `geometric_transforms` | local → world через `T·R·S` и обратно |
//!
//! Важное соглашение: «видимый размер» считается для **описанной сферы** AABB
//! объекта, а не для его точной силуэтной проекции. Это явная аппроксимация:
//! точный силуэт требует масок из instance-сегментации, а для сферы/куба с
//! известной позой этого достаточно, чтобы ответ был детерминированным и
//! проверяемым. `ГИПОТЕЗА` Для QA этого уровня точности достаточно; при
//! необходимости точный силуэт считается из `seg_path`.

use si_core::rng::{SplitMix64, derive_seed};

use crate::error::{DataError, Result};
use crate::geometry as geo;
use crate::geometry::Vec3;
use crate::manifest::{
    BBox3, CameraParams, ObjectRecord, Projected, QACategory, QAItem, Relation, Relationship,
    TaskOp,
};

/// Канал [`derive_seed`] для выбора вопросов внутри сцены.
const QA_SEED_CHANNEL: u64 = 0x5141_1100_0000_0001;

/// Параметры генерации QA.
#[derive(Debug, Clone, PartialEq)]
pub struct QaConfig {
    /// Максимум вопросов в каждой категории.
    pub max_per_category: usize,
    /// Допуск «касания»/«одной глубины» в метрах.
    pub size_tolerance_m: f64,
    /// Запас по краям изображения для вопросов «левее/выше» (пиксели).
    pub image_margin_px: f64,
    /// Соль эксперимента: меняет выбор объектов, не меняя математику.
    pub salt: u64,
}

impl Default for QaConfig {
    fn default() -> Self {
        Self {
            max_per_category: 12,
            // 1 см: объекты в синтетике имеют размеры 5–40 см.
            size_tolerance_m: 0.01,
            image_margin_px: 8.0,
            salt: 0,
        }
    }
}

impl QaConfig {
    /// Проверка параметров.
    pub fn validate(&self) -> Result<()> {
        if self.max_per_category == 0 {
            return Err(DataError::Task("max_per_category должен быть > 0".into()));
        }
        if !(self.size_tolerance_m >= 0.0) || !self.size_tolerance_m.is_finite() {
            return Err(DataError::Task(format!(
                "size_tolerance_m должен быть >= 0: {}",
                self.size_tolerance_m
            )));
        }
        if !(self.image_margin_px >= 0.0) || !self.image_margin_px.is_finite() {
            return Err(DataError::Task(format!(
                "image_margin_px должен быть >= 0: {}",
                self.image_margin_px
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Публичная математика (используется и тестами, и другими крейтами)
// ---------------------------------------------------------------------------

/// Угловой диаметр сферического объекта: `2·atan(r/d)` в градусах.
///
/// `radius_m` — радиус описанной сферы, `distance_m` — расстояние от центра
/// камеры до центра объекта. Требует `d > r`: иначе камера внутри объекта и
/// «угловой размер» теряет смысл (возвращаем ошибку, а не 180°).
pub fn angular_size_deg(radius_m: f64, distance_m: f64) -> Result<f64> {
    if !(radius_m > 0.0) || !radius_m.is_finite() {
        return Err(DataError::Task(format!(
            "угловой размер: радиус должен быть > 0, получено {radius_m}"
        )));
    }
    if !(distance_m > radius_m) {
        return Err(DataError::Task(format!(
            "угловой размер: расстояние {distance_m} должно быть больше радиуса {radius_m}"
        )));
    }
    Ok(2.0 * (radius_m / distance_m).atan().to_degrees())
}

/// Видимый размер (ширина, высота) в пикселях для описанной сферы радиуса
/// `radius_m` с центром в `center`: крайние точки сферы вдоль осей
/// `right`/`down` камеры проецируются в пиксели.
pub fn apparent_size_px(cam: &CameraParams, center: Vec3, radius_m: f64) -> Result<(f64, f64)> {
    if !(radius_m > 0.0) {
        return Err(DataError::Task(format!(
            "видимый размер: радиус должен быть > 0, получено {radius_m}"
        )));
    }
    let right = cam.right()?;
    let down = cam.down()?;
    let p_r = cam.project(geo::add(center, geo::scale(radius_m, right)))?;
    let p_l = cam.project(geo::sub(center, geo::scale(radius_m, right)))?;
    let p_d = cam.project(geo::add(center, geo::scale(radius_m, down)))?;
    let p_u = cam.project(geo::sub(center, geo::scale(radius_m, down)))?;
    if p_r.behind_camera || p_l.behind_camera || p_d.behind_camera || p_u.behind_camera {
        return Err(DataError::Task(
            "видимый размер: часть силуэта за камерой".into(),
        ));
    }
    Ok(((p_r.u - p_l.u).abs(), (p_d.v - p_u.v).abs()))
}

/// Азимут направления `from → to` в горизонтальной плоскости `XY`, градусы
/// против часовой стрелки от `+X`, в `[0, 360)`.
pub fn bearing_xy_deg(from: Vec3, to: Vec3) -> Result<f64> {
    let d = geo::sub(to, from);
    if geo::distance_xy(from, to) < 1e-9 {
        return Err(DataError::Task(
            "азимут не определён: точки совпадают по XY".into(),
        ));
    }
    let mut deg = d[1].atan2(d[0]).to_degrees();
    if deg < 0.0 {
        deg += 360.0;
    }
    Ok(deg)
}

/// Единичное направление `from → to`.
pub fn unit_direction(from: Vec3, to: Vec3) -> Result<Vec3> {
    geo::normalize(geo::sub(to, from))
}

/// Локальная точка объекта в мировых координатах: `world = T + R·(S ⊙ local)`.
///
/// `local` задаётся в **нормированных осях объекта**: `[-0.5, 0.5]` соответствует
/// габариту (ровно то, что хранит [`ObjectRecord::scale`] после рендера), а
/// результат — в метрах. Благодаря этому одна и та же локальная точка осмысленна
/// для объектов разного размера.
pub fn local_to_world(object: &ObjectRecord, local: Vec3) -> Result<Vec3> {
    let scaled = [
        object.scale[0] * local[0],
        object.scale[1] * local[1],
        object.scale[2] * local[2],
    ];
    let r = geo::euler_xyz_mat(object.rotation_euler);
    let rotated = geo::mat3_mul_vec(r, scaled);
    let world = geo::add(object.position, rotated);
    geo::require_finite(world, "local_to_world")?;
    Ok(world)
}

/// Обратное к [`local_to_world`]: `local = S⁻¹·Rᵀ·(world − T)` (нормированные оси).
pub fn world_to_local(object: &ObjectRecord, world: Vec3) -> Result<Vec3> {
    let r = geo::euler_xyz_mat(object.rotation_euler);
    let d = geo::sub(world, object.position);
    let rotated = geo::mat3_mul_vec(geo::mat3_transpose(r), d);
    if object.scale.iter().any(|s| s.abs() < 1e-12) {
        return Err(DataError::Task(format!(
            "объект {}: нулевой масштаб, обратное преобразование невозможно",
            object.id
        )));
    }
    let local = [
        rotated[0] / object.scale[0],
        rotated[1] / object.scale[1],
        rotated[2] / object.scale[2],
    ];
    geo::require_finite(local, "world_to_local")?;
    Ok(local)
}

// ---------------------------------------------------------------------------
// Отношения из геометрии
// ---------------------------------------------------------------------------

/// Проекция 2D-рамки объекта: AABB восьми углов 3D-бокса в пикселях.
fn projected_rect(cam: &CameraParams, bbox: &BBox3) -> Result<Option<[f64; 4]>> {
    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for corner in bbox.corners() {
        let p = cam.project(corner)?;
        if p.behind_camera {
            // Часть бокса за камерой: 2D-рамка недостоверна.
            return Ok(None);
        }
        min_u = min_u.min(p.u);
        min_v = min_v.min(p.v);
        max_u = max_u.max(p.u);
        max_v = max_v.max(p.v);
    }
    if !(min_u.is_finite() && min_v.is_finite() && max_u.is_finite() && max_v.is_finite()) {
        return Ok(None);
    }
    Ok(Some([min_u, min_v, max_u, max_v]))
}

/// Геометрический вывод отношений между объектами сцены.
///
/// 2D-отношения (`left_of`, `above`, ...) считаются по проекции центров с
/// запасом `margin_px`; отношения глубины — по глубине вдоль оси взгляда с
/// допуском `tol_m`; `occludes` — по пересечению **2D-рамок** и порядку
/// глубин (это приближение: настоящая окклюзия требует instance-маски);
/// `touches`/`inside`/`overlaps` — по 3D-AABB с допуском `tol_m`.
pub fn derive_relationships(
    gt: &crate::manifest::SceneGroundTruth,
    cam: &CameraParams,
    tol_m: f64,
    margin_px: f64,
) -> Result<Vec<Relationship>> {
    let mut out = Vec::new();
    let ids: Vec<u32> = gt.bboxes.iter().map(|b| b.object_id).collect();
    for i in 0..ids.len() {
        for j in (i + 1)..ids.len() {
            let a = gt.require_bbox(ids[i])?;
            let b = gt.require_bbox(ids[j])?;
            let (ca, cb) = (a.center(), b.center());

            // --- 3D: вложенность/пересечение/касание -----------------------
            if b.encloses(a, tol_m) {
                out.push(Relationship {
                    subject: ids[i],
                    object: ids[j],
                    relation: Relation::Inside,
                    value_m: None,
                });
            } else if a.encloses(b, tol_m) {
                out.push(Relationship {
                    subject: ids[j],
                    object: ids[i],
                    relation: Relation::Inside,
                    value_m: None,
                });
            } else if a.intersects(b, tol_m) {
                out.push(Relationship {
                    subject: ids[i],
                    object: ids[j],
                    relation: Relation::Overlaps,
                    value_m: None,
                });
            } else {
                let gap = a.gap_m(b);
                if gap <= tol_m {
                    out.push(Relationship {
                        subject: ids[i],
                        object: ids[j],
                        relation: Relation::Touches,
                        value_m: Some(gap),
                    });
                }
            }

            // --- 2D и глубина (нужны обе точки перед камерой) -------------
            let pa: Projected = cam.project(ca)?;
            let pb: Projected = cam.project(cb)?;
            if pa.behind_camera || pb.behind_camera {
                continue;
            }
            let rect_a = projected_rect(cam, a)?;
            let rect_b = projected_rect(cam, b)?;

            if pa.u + margin_px < pb.u {
                out.push(Relationship {
                    subject: ids[i],
                    object: ids[j],
                    relation: Relation::LeftOf,
                    value_m: None,
                });
            } else if pb.u + margin_px < pa.u {
                out.push(Relationship {
                    subject: ids[i],
                    object: ids[j],
                    relation: Relation::RightOf,
                    value_m: None,
                });
            }
            // Ось v изображения направлена вниз: меньшее v — выше объект.
            if pa.v + margin_px < pb.v {
                out.push(Relationship {
                    subject: ids[i],
                    object: ids[j],
                    relation: Relation::Above,
                    value_m: None,
                });
            } else if pb.v + margin_px < pa.v {
                out.push(Relationship {
                    subject: ids[i],
                    object: ids[j],
                    relation: Relation::Below,
                    value_m: None,
                });
            }

            let dd = pa.depth_m - pb.depth_m;
            if dd.abs() <= tol_m {
                out.push(Relationship {
                    subject: ids[i],
                    object: ids[j],
                    relation: Relation::SameDepth,
                    value_m: Some(dd.abs()),
                });
            } else {
                let (near, far) = if dd < 0.0 {
                    (ids[i], ids[j])
                } else {
                    (ids[j], ids[i])
                };
                out.push(Relationship {
                    subject: near,
                    object: far,
                    relation: Relation::Closer,
                    value_m: Some(dd.abs()),
                });
                out.push(Relationship {
                    subject: near,
                    object: far,
                    relation: Relation::InFrontOf,
                    value_m: Some(dd.abs()),
                });
                out.push(Relationship {
                    subject: far,
                    object: near,
                    relation: Relation::Farther,
                    value_m: Some(dd.abs()),
                });
                out.push(Relationship {
                    subject: far,
                    object: near,
                    relation: Relation::Behind,
                    value_m: Some(dd.abs()),
                });
            }

            if let (Some(ra), Some(rb)) = (rect_a, rect_b) {
                let overlap = ra[0] < rb[2] && rb[0] < ra[2] && ra[1] < rb[3] && rb[1] < ra[3];
                if overlap && dd.abs() > tol_m {
                    let occluder = if dd < 0.0 { ids[i] } else { ids[j] };
                    let hidden = if dd < 0.0 { ids[j] } else { ids[i] };
                    out.push(Relationship {
                        subject: occluder,
                        object: hidden,
                        relation: Relation::Occludes,
                        value_m: Some(dd.abs()),
                    });
                    out.push(Relationship {
                        subject: hidden,
                        object: occluder,
                        relation: Relation::OccludedBy,
                        value_m: Some(dd.abs()),
                    });
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Построители QAItem
// ---------------------------------------------------------------------------

// Семь осмысленных параметров вопроса читаются лучше, чем структура-обёртка,
// которая использовалась бы ровно в одном месте.
#[allow(clippy::too_many_arguments)]
fn scalar_item(
    question: String,
    answer: String,
    value: f64,
    units: &str,
    tol: f64,
    category: QACategory,
    program: Vec<TaskOp>,
    difficulty: u8,
) -> QAItem {
    QAItem {
        question,
        answer,
        program,
        category,
        difficulty,
        verifiable: true,
        answer_value: Some(value),
        answer_vector: None,
        units: Some(units.to_string()),
        tolerance: Some(tol),
    }
}

#[allow(clippy::too_many_arguments)]
fn vector_item(
    question: String,
    answer: String,
    values: Vec<f64>,
    units: &str,
    tol: f64,
    category: QACategory,
    program: Vec<TaskOp>,
    difficulty: u8,
) -> QAItem {
    QAItem {
        question,
        answer,
        program,
        category,
        difficulty,
        verifiable: true,
        answer_value: None,
        answer_vector: Some(values),
        units: Some(units.to_string()),
        tolerance: Some(tol),
    }
}

fn flag_item(
    question: String,
    yes: bool,
    units: &str,
    category: QACategory,
    program: Vec<TaskOp>,
    difficulty: u8,
) -> QAItem {
    scalar_item(
        question,
        if yes { "yes" } else { "no" }.to_string(),
        if yes { 1.0 } else { 0.0 },
        units,
        0.0,
        category,
        program,
        difficulty,
    )
}

/// Программная разметка счётчика: какие примитивы реально встречаются среди
/// **видимых** объектов (по ним проверяется ответ «сколько ... объектов»).
fn kind_program(gt: &crate::manifest::SceneGroundTruth, visible: &[u32]) -> Vec<TaskOp> {
    let mut ops = Vec::new();
    for kind in crate::manifest::Primitive::ALL {
        if gt
            .objects
            .iter()
            .any(|o| o.kind == *kind && visible.contains(&o.id))
        {
            ops.push(TaskOp::Count { kind: *kind });
        }
    }
    ops
}

/// Строковое представление числа с фиксированной точностью.
fn fmt(value: f64, decimals: usize) -> String {
    format!("{value:.decimals$}")
}

fn fmt_vec3(v: Vec3) -> String {
    format!("({}, {}, {})", fmt(v[0], 3), fmt(v[1], 3), fmt(v[2], 3))
}

// ---------------------------------------------------------------------------
// Категория 1: объекты и отношения
// ---------------------------------------------------------------------------

fn qa_objects_relations(
    gt: &crate::manifest::SceneGroundTruth,
    cam: &CameraParams,
    rng: &mut SplitMix64,
    cfg: &QaConfig,
) -> Result<Vec<QAItem>> {
    let mut items = Vec::new();
    let n = gt.bboxes.len();
    if n == 0 {
        return Err(DataError::Task(format!(
            "сцена {}: нет объектов для вопросов",
            gt.scene_id
        )));
    }
    // Считаем только видимые объекты: полностью перекрытого объекта на картинке
    // нет, и вопрос «сколько объектов» с ответом по всей сцене учил бы модель
    // отвечать против изображения.
    let visible_ids = gt.visible_ids();
    let visible = visible_ids.len();
    if visible == 0 {
        return Err(DataError::Task(format!(
            "сцена {}: нет видимых объектов — считать нечего",
            gt.scene_id
        )));
    }

    items.push(scalar_item(
        "How many objects are visible in the rendered image \
         (in frame and not fully occluded)?"
            .to_string(),
        format!("{visible} objects"),
        visible as f64,
        "objects",
        0.0,
        QACategory::ObjectsRelations,
        kind_program(gt, &visible_ids),
        1,
    ));

    // Вопрос «сколько объектов в сцене» имеет смысл только когда он не
    // противоречит картинке: все объекты видимы.
    if visible == n {
        items.push(scalar_item(
            "How many objects are in the scene?".to_string(),
            format!("{n} objects"),
            n as f64,
            "objects",
            0.0,
            QACategory::ObjectsRelations,
            kind_program(gt, &visible_ids),
            1,
        ));
    }

    // Счётчики по типам — только если есть полные записи объектов; тоже по
    // видимым объектам.
    if !gt.objects.is_empty() {
        for kind in crate::manifest::Primitive::ALL {
            let count = gt
                .objects
                .iter()
                .filter(|o| o.kind == *kind && visible_ids.contains(&o.id))
                .count();
            if count == 0 {
                continue;
            }
            items.push(scalar_item(
                format!("How many {} objects are visible in the image?", kind.name()),
                format!("{count} objects"),
                count as f64,
                "objects",
                0.0,
                QACategory::ObjectsRelations,
                vec![TaskOp::Count { kind: *kind }],
                1,
            ));
        }
    }

    // Отношения: используем разметку сцены, а если её нет — выводим геометрией.
    // Для вопросов об изображении («что закрывает что») оставляем только пары
    // видимых объектов: отношение с невидимым участником на картинке не
    // наблюдается.
    let relationships: Vec<_> = if gt.relationships.is_empty() {
        derive_relationships(gt, cam, cfg.size_tolerance_m, cfg.image_margin_px)?
    } else {
        gt.relationships.clone()
    }
    .into_iter()
    .filter(|r| visible_ids.contains(&r.subject) && visible_ids.contains(&r.object))
    .collect();

    if !relationships.is_empty() {
        // Положительные примеры: отношение действительно выполняется.
        for rel in relationships.iter().take(cfg.max_per_category / 2) {
            items.push(flag_item(
                format!(
                    "In the rendered image, is object_{} {} object_{}?",
                    rel.subject,
                    rel.relation.name(),
                    rel.object
                ),
                true,
                "boolean",
                QACategory::ObjectsRelations,
                vec![
                    TaskOp::Locate {
                        object: rel.subject,
                    },
                    TaskOp::Locate { object: rel.object },
                    TaskOp::DepthOrder {
                        a: rel.subject,
                        b: rel.object,
                    },
                ],
                2,
            ));
        }

        // Отрицательные примеры: отношение заведомо не выполняется
        // (пара существует, но такого отношения между ней нет).
        let pairs: Vec<(u32, u32)> = {
            let mut set = std::collections::BTreeSet::new();
            for r in &relationships {
                set.insert((r.subject.min(r.object), r.subject.max(r.object)));
            }
            set.into_iter().collect()
        };
        let mut added = 0usize;
        let mut attempts = 0usize;
        while added < cfg.max_per_category / 2 && attempts < 64 && !pairs.is_empty() {
            attempts += 1;
            let p = pairs[rng.below(pairs.len() as u64) as usize];
            let rel = Relation::ALL[rng.below(Relation::ALL.len() as u64) as usize];
            let holds = relationships.iter().any(|r| {
                r.relation == rel
                    && ((r.subject == p.0 && r.object == p.1)
                        || (r.subject == p.1 && r.object == p.0))
            });
            if holds {
                continue;
            }
            items.push(flag_item(
                format!(
                    "In the rendered image, is object_{} {} object_{}?",
                    p.0,
                    rel.name(),
                    p.1
                ),
                false,
                "boolean",
                QACategory::ObjectsRelations,
                vec![
                    TaskOp::Locate { object: p.0 },
                    TaskOp::Locate { object: p.1 },
                    TaskOp::DepthOrder { a: p.0, b: p.1 },
                ],
                3,
            ));
            added += 1;
        }

        // Число пар объектов, которые касаются.
        let touching = relationships
            .iter()
            .filter(|r| r.relation == Relation::Touches)
            .count();
        items.push(scalar_item(
            "How many object pairs touch each other?".to_string(),
            format!("{touching} pairs"),
            touching as f64,
            "pairs",
            0.0,
            QACategory::ObjectsRelations,
            Vec::new(),
            3,
        ));
    }

    // Кто ближе всех к камере — числом (глубина), среди видимых объектов.
    let mut nearest: Option<(u32, f64)> = None;
    for b in gt
        .bboxes
        .iter()
        .filter(|b| visible_ids.contains(&b.object_id))
    {
        let p = cam.project(b.center())?;
        if p.behind_camera {
            continue;
        }
        if nearest.map(|(_, d)| p.depth_m < d).unwrap_or(true) {
            nearest = Some((b.object_id, p.depth_m));
        }
    }
    if let Some((id, depth)) = nearest {
        items.push(scalar_item(
            "What is the depth (distance along the camera view axis) of the closest object, \
             in metres?"
                .to_string(),
            format!("{} m (closest object is object_{id})", fmt(depth, 4)),
            depth,
            "m",
            1e-6,
            QACategory::ObjectsRelations,
            vec![TaskOp::DepthOrder { a: id, b: id }],
            2,
        ));
    }

    items.truncate(cfg.max_per_category.max(1));
    Ok(items)
}

// ---------------------------------------------------------------------------
// Категория 2: физический размер против видимого
// ---------------------------------------------------------------------------

fn qa_size(
    gt: &crate::manifest::SceneGroundTruth,
    cam: &CameraParams,
    cfg: &QaConfig,
) -> Result<Vec<QAItem>> {
    let mut items = Vec::new();
    // Только видимые объекты: про невидимый объект нельзя спросить «сколько
    // пикселей занимает его силуэт».
    let ids: Vec<u32> = gt.visible_ids();

    for id in ids.iter().take(cfg.max_per_category.max(1)) {
        let b = gt.require_bbox(*id)?;
        let size = b.size();
        let center = b.center();
        let radius = 0.5 * b.diagonal_m();
        let dist = geo::distance(cam.position, center);

        // (a) физический габарит по X в миллиметрах
        items.push(scalar_item(
            format!(
                "What is the physical extent of object_{id} along its local X axis, in millimetres?"
            ),
            format!("{} mm", fmt(size[0] * 1000.0, 1)),
            size[0] * 1000.0,
            "mm",
            1e-3,
            QACategory::SizePhysicalVsApparent,
            vec![TaskOp::PhysicalSize { object: *id }],
            2,
        ));

        // (b) угловой диаметр описанной сферы: 2·atan(r/d)
        if let Ok(ang) = angular_size_deg(radius, dist) {
            items.push(scalar_item(
                format!(
                    "How many degrees does object_{id} subtend (angular diameter of its \
                     bounding sphere) from the camera?"
                ),
                format!("{} deg", fmt(ang, 3)),
                ang,
                "deg",
                1e-3,
                QACategory::SizePhysicalVsApparent,
                vec![TaskOp::AngularSize { object: *id }],
                3,
            ));
        }

        // (c) видимый размер в пикселях
        if let Ok((du, dv)) = apparent_size_px(cam, center, radius) {
            let px = du.max(dv);
            items.push(scalar_item(
                format!(
                    "How many pixels wide is the silhouette of object_{id} in the rendered \
                     image (larger of the two axes)?"
                ),
                format!("{} px", fmt(px, 2)),
                px,
                "px",
                0.05,
                QACategory::SizePhysicalVsApparent,
                vec![
                    TaskOp::AngularSize { object: *id },
                    TaskOp::Project { object: *id },
                ],
                3,
            ));
        }
    }

    // Сравнение: два объекта, у которых больше физический размер, но меньше
    // угловой (или наоборот) — ключевой вопрос «physical vs apparent».
    if ids.len() >= 2 {
        let a = gt.require_bbox(ids[0])?;
        let b = gt.require_bbox(ids[1])?;
        let ra = 0.5 * a.diagonal_m();
        let rb = 0.5 * b.diagonal_m();
        let da = geo::distance(cam.position, a.center());
        let db = geo::distance(cam.position, b.center());
        let aa = angular_size_deg(ra, da);
        let ab = angular_size_deg(rb, db);
        if let (Ok(aa), Ok(ab)) = (aa, ab) {
            let bigger = if aa > ab { a.object_id } else { b.object_id };
            items.push(scalar_item(
                format!(
                    "object_{} has physical radius {} m and object_{} has {} m. Which of them \
                     subtends the larger angle from the camera? Answer with its angular \
                     diameter in degrees.",
                    a.object_id,
                    fmt(ra, 3),
                    b.object_id,
                    fmt(rb, 3)
                ),
                format!("object_{bigger}: {} deg", fmt(aa.max(ab), 3)),
                aa.max(ab),
                "deg",
                1e-3,
                QACategory::SizePhysicalVsApparent,
                vec![TaskOp::CompareSize {
                    a: a.object_id,
                    b: b.object_id,
                }],
                4,
            ));
        }
    }

    Ok(items)
}

// ---------------------------------------------------------------------------
// Категория 3: расстояния, направления, углы
// ---------------------------------------------------------------------------

fn qa_distances(
    gt: &crate::manifest::SceneGroundTruth,
    _cam: &CameraParams,
    rng: &mut SplitMix64,
    cfg: &QaConfig,
) -> Result<Vec<QAItem>> {
    let mut items = Vec::new();
    // Пары и углы — только между видимыми объектами (см. `visible_ids`).
    let ids: Vec<u32> = gt.visible_ids();
    if ids.len() < 2 {
        return Ok(items);
    }

    for _ in 0..cfg.max_per_category.max(1) {
        let i = rng.below(ids.len() as u64) as usize;
        let mut j = rng.below(ids.len() as u64) as usize;
        if i == j {
            j = (j + 1) % ids.len();
        }
        let (a, b) = (ids[i], ids[j]);
        let ca = gt.require_bbox(a)?.center();
        let cb = gt.require_bbox(b)?.center();

        let dist = geo::distance(ca, cb);
        if dist <= 1e-9 {
            continue;
        }
        items.push(scalar_item(
            format!(
                "What is the Euclidean distance between the centres of object_{a} and \
                 object_{b}, in metres?"
            ),
            format!("{} m", fmt(dist, 4)),
            dist,
            "m",
            1e-6,
            QACategory::DistancesDirectionsAngles,
            vec![TaskOp::Distance { a, b }],
            2,
        ));

        let dxy = geo::distance_xy(ca, cb);
        items.push(scalar_item(
            format!(
                "What is the horizontal (XY-plane) distance between object_{a} and \
                 object_{b}, in metres?"
            ),
            format!("{} m", fmt(dxy, 4)),
            dxy,
            "m",
            1e-6,
            QACategory::DistancesDirectionsAngles,
            vec![TaskOp::Distance { a, b }],
            2,
        ));

        // Высотное смещение в сантиметрах (знак важен: выше/ниже).
        let dz_cm = (cb[2] - ca[2]) * 100.0;
        items.push(scalar_item(
            format!(
                "How many centimetres higher than object_{a} is object_{b}? \
                 (Use a negative number if it is lower.)"
            ),
            format!("{} cm", fmt(dz_cm, 2)),
            dz_cm,
            "cm",
            1e-3,
            QACategory::DistancesDirectionsAngles,
            vec![
                TaskOp::Distance { a, b },
                TaskOp::Direction { from: a, to: b },
            ],
            3,
        ));

        // Азимут в горизонтальной плоскости.
        if let Ok(bearing) = bearing_xy_deg(ca, cb) {
            items.push(scalar_item(
                format!(
                    "What is the horizontal bearing from object_{a} to object_{b}, in degrees \
                     counter-clockwise from the +X axis (range [0, 360))?"
                ),
                format!("{} deg", fmt(bearing, 2)),
                bearing,
                "deg",
                1e-2,
                QACategory::DistancesDirectionsAngles,
                vec![TaskOp::Direction { from: a, to: b }],
                3,
            ));
        }

        // Единичный вектор направления.
        if let Ok(dir) = unit_direction(ca, cb) {
            items.push(vector_item(
                format!(
                    "Give the unit direction vector from object_{a} to object_{b} \
                     as (x, y, z)."
                ),
                format!(
                    "({}, {}, {})",
                    fmt(dir[0], 4),
                    fmt(dir[1], 4),
                    fmt(dir[2], 4)
                ),
                dir.to_vec(),
                "unit vector",
                1e-4,
                QACategory::DistancesDirectionsAngles,
                vec![TaskOp::Direction { from: a, to: b }],
                3,
            ));
        }

        // Угол при вершине b между a и третьим объектом.
        if ids.len() >= 3 {
            let k = (j + 1) % ids.len();
            if k != i && k != j {
                let c = ids[k];
                let cc = gt.require_bbox(c)?.center();
                if let Ok(angle) = geo::angle_deg(ca, cb, cc) {
                    items.push(scalar_item(
                        format!(
                            "What is the angle at object_{b} between object_{a} and object_{c}, \
                             in degrees?"
                        ),
                        format!("{} deg", fmt(angle, 3)),
                        angle,
                        "deg",
                        1e-3,
                        QACategory::DistancesDirectionsAngles,
                        vec![TaskOp::Angle { a, vertex: b, b: c }],
                        4,
                    ));
                }
            }
        }
    }

    items.truncate(cfg.max_per_category.max(1) * 6);
    Ok(items)
}

// ---------------------------------------------------------------------------
// Категория 4: камера и перспектива
// ---------------------------------------------------------------------------

fn qa_camera(
    gt: &crate::manifest::SceneGroundTruth,
    cam: &CameraParams,
    cfg: &QaConfig,
) -> Result<Vec<QAItem>> {
    let mut items = Vec::new();
    let [w, h] = cam.resolution;
    let (cx, _cy) = cam.principal_point();

    items.push(scalar_item(
        format!(
            "The camera has focal length {} mm, sensor width {} mm and image width {w} px. \
             What is fx in pixels?",
            fmt(cam.focal_len_mm, 1),
            fmt(cam.sensor_width_mm, 1)
        ),
        format!("{} px", fmt(cam.fx_px(), 3)),
        cam.fx_px(),
        "px",
        1e-3,
        QACategory::CameraPerspective,
        vec![TaskOp::CameraParam],
        3,
    ));

    items.push(scalar_item(
        "What is the vertical field of view of the camera, in degrees?".to_string(),
        format!("{} deg", fmt(cam.fov_y_deg, 3)),
        cam.fov_y_deg,
        "deg",
        1e-3,
        QACategory::CameraPerspective,
        vec![TaskOp::CameraParam],
        2,
    ));

    items.push(scalar_item(
        format!("The principal point of a {w}x{h} image is at which u coordinate, in pixels?"),
        format!("{} px", fmt(cx, 3)),
        cx,
        "px",
        1e-6,
        QACategory::CameraPerspective,
        vec![TaskOp::CameraParam],
        1,
    ));

    // Проекции и глубины — только для видимых объектов.
    for id in gt
        .visible_ids()
        .into_iter()
        .take(cfg.max_per_category.max(1))
    {
        let b = gt.require_bbox(id)?;
        let c = b.center();
        let p = cam.project(c)?;
        if p.behind_camera {
            continue;
        }
        items.push(scalar_item(
            format!(
                "Where does the centre of object_{id} project in the image? \
                 Give the u coordinate in pixels."
            ),
            format!("({}, {}) px", fmt(p.u, 3), fmt(p.v, 3)),
            p.u,
            "px",
            1e-3,
            QACategory::CameraPerspective,
            vec![TaskOp::Project { object: id }],
            3,
        ));
        items.push(scalar_item(
            format!(
                "Where does the centre of object_{id} project in the image? \
                 Give the v coordinate in pixels (measured from the top)."
            ),
            format!("({}, {}) px", fmt(p.u, 3), fmt(p.v, 3)),
            p.v,
            "px",
            1e-3,
            QACategory::CameraPerspective,
            vec![TaskOp::Project { object: id }],
            3,
        ));
        items.push(scalar_item(
            format!("What is the depth of object_{id} along the camera view axis, in metres?"),
            format!("{} m", fmt(p.depth_m, 4)),
            p.depth_m,
            "m",
            1e-6,
            QACategory::CameraPerspective,
            vec![TaskOp::Project { object: id }],
            2,
        ));

        // Полностью ли объект в кадре: проверяем все 8 углов 3D-бокса.
        let mut all_inside = true;
        for corner in b.corners() {
            if !cam.in_frustum(corner, 0.0)? {
                all_inside = false;
                break;
            }
        }
        items.push(flag_item(
            format!("Is object_{id} entirely inside the image frame?"),
            all_inside,
            "boolean",
            QACategory::CameraPerspective,
            vec![
                TaskOp::Locate { object: id },
                TaskOp::Project { object: id },
            ],
            3,
        ));
    }

    items.truncate(cfg.max_per_category.max(1) * 4);
    Ok(items)
}

// ---------------------------------------------------------------------------
// Категория 5: геометрические преобразования
// ---------------------------------------------------------------------------

fn qa_transforms(gt: &crate::manifest::SceneGroundTruth, cfg: &QaConfig) -> Result<Vec<QAItem>> {
    let mut items = Vec::new();
    if gt.objects.is_empty() {
        // Без записей объектов (позиция + поворот + масштаб) восстановить
        // локальную систему координат нельзя: AABB её не содержит.
        // Это не ошибка сцены, просто у неё нет таких вопросов.
        return Ok(items);
    }

    let visible = gt.visible_ids();
    for object in gt
        .objects
        .iter()
        .filter(|o| visible.contains(&o.id))
        .take(cfg.max_per_category.max(1))
    {
        let local = [0.1, 0.0, 0.0];
        let world = local_to_world(object, local)?;
        items.push(vector_item(
            format!(
                "object_{} is located at {} with Euler rotation (XYZ) ({}, {}, {}) rad and \
                 scale ({}, {}, {}). Where is its normalised local point {} (range [-0.5, 0.5] \
                 per axis) in world coordinates, in metres?",
                object.id,
                fmt_vec3(object.position),
                fmt(object.rotation_euler[0], 4),
                fmt(object.rotation_euler[1], 4),
                fmt(object.rotation_euler[2], 4),
                fmt(object.scale[0], 3),
                fmt(object.scale[1], 3),
                fmt(object.scale[2], 3),
                fmt_vec3(local)
            ),
            format!(
                "{} m == {} + R(scale * local)",
                fmt_vec3(world),
                fmt_vec3(object.position)
            ),
            world.to_vec(),
            "m",
            1e-6,
            QACategory::GeometricTransforms,
            vec![TaskOp::TransformPoint {
                object: object.id,
                local,
            }],
            4,
        ));

        if let Ok(back) = world_to_local(object, world) {
            items.push(vector_item(
                format!(
                    "For object_{} at {} with the rotation and scale above, what are the local \
                     coordinates (in metres, object frame) of the world point {}?",
                    object.id,
                    fmt_vec3(object.position),
                    fmt_vec3(world)
                ),
                format!("{} m", fmt_vec3(back)),
                back.to_vec(),
                "m",
                1e-6,
                QACategory::GeometricTransforms,
                vec![TaskOp::TransformPoint {
                    object: object.id,
                    local,
                }],
                5,
            ));
        }

        // Направление локальной оси X в мире (первый столбец R).
        let r = geo::euler_xyz_mat(object.rotation_euler);
        let axis_x = [r[0][0], r[1][0], r[2][0]];
        items.push(vector_item(
            format!(
                "What is the world-space direction of object_{}'s local X axis (unit vector)?",
                object.id
            ),
            format!(
                "({}, {}, {})",
                fmt(axis_x[0], 4),
                fmt(axis_x[1], 4),
                fmt(axis_x[2], 4)
            ),
            axis_x.to_vec(),
            "unit vector",
            1e-4,
            QACategory::GeometricTransforms,
            vec![TaskOp::TransformPoint {
                object: object.id,
                local: [1.0, 0.0, 0.0],
            }],
            3,
        ));
    }

    items.truncate(cfg.max_per_category.max(1) * 3);
    Ok(items)
}

// ---------------------------------------------------------------------------
// Точка входа
// ---------------------------------------------------------------------------

/// Сгенерировать QA для сцены: все пять категорий SPEC §8.4.
///
/// Детерминированно: выбор объектов и пар зависит только от `scene_id` и
/// [`QaConfig::salt`], поэтому повторный запуск даёт те же вопросы и ответы.
pub fn generate_qa(gt: &crate::manifest::SceneGroundTruth, cfg: &QaConfig) -> Result<Vec<QAItem>> {
    cfg.validate()?;
    gt.validate()?;
    let cam = &gt.camera;
    if gt.bboxes.is_empty() {
        return Err(DataError::Task(format!(
            "сцена {}: пустой ground truth",
            gt.scene_id
        )));
    }
    // Без видимых объектов вопросы об изображении были бы противоречивы:
    // такую сцену нужно отбрасывать, а не писать с пустым/неверным QA.
    if gt.visible_ids().is_empty() {
        return Err(DataError::Task(format!(
            "сцена {}: нет видимых объектов (в кадре и не перекрытых целиком)",
            gt.scene_id
        )));
    }

    let seed = derive_seed(gt.scene_id, QA_SEED_CHANNEL, cfg.salt);
    let mut rng = SplitMix64::new(seed);

    let mut items = Vec::new();
    items.extend(qa_objects_relations(gt, cam, &mut rng, cfg)?);
    items.extend(qa_size(gt, cam, cfg)?);
    items.extend(qa_distances(gt, cam, &mut rng, cfg)?);
    items.extend(qa_camera(gt, cam, cfg)?);
    items.extend(qa_transforms(gt, cfg)?);

    // Самопроверка: каждый ответ должен быть проверяемым числом/вектором.
    for item in &items {
        if !item.verifiable {
            return Err(DataError::Task(format!(
                "сцена {}: непроверяемый ответ на вопрос «{}»",
                gt.scene_id, item.question
            )));
        }
        if item.answer_value.is_none() && item.answer_vector.is_none() {
            return Err(DataError::Task(format!(
                "сцена {}: у вопроса «{}» нет численного эталона",
                gt.scene_id, item.question
            )));
        }
    }
    tracing::debug!(
        scene_id = gt.scene_id,
        n_qa = items.len(),
        "QA сгенерированы"
    );
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{ObjectVisibility, Primitive, Projection, SceneGroundTruth};

    fn camera() -> CameraParams {
        let c = CameraParams::from_look_at(
            [0.0, -3.0, 1.0],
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

    fn scene() -> SceneGroundTruth {
        let a = BBox3::from_center_size(0, [0.0, 0.0, 0.0], [0.2, 0.2, 0.2]);
        // Второй объект смещён и вбок, и «в глубину», чтобы порядок по глубине
        // был строгим (иначе отношение SameDepth, а не Closer/Farther).
        let b = BBox3::from_center_size(1, [0.5, 0.3, 0.0], [0.2, 0.2, 0.2]);
        assert!(a.is_ok() && b.is_ok());
        let (a, b) = match (a, b) {
            (Ok(a), Ok(b)) => (a, b),
            _ => panic!("боксы должны строиться"),
        };
        SceneGroundTruth {
            scene_id: 7,
            rgb_path: "rgb.png".into(),
            depth_path: "depth.exr".into(),
            seg_path: "seg.png".into(),
            bboxes: vec![a, b],
            instance_ids: vec![0, 1],
            // Признак видимости пуст: `visible_ids()` тогда опирается на
            // `instance_ids` (оба объекта видимы).
            visibility: Vec::new(),
            relationships: Vec::new(),
            objects: vec![
                ObjectRecord {
                    id: 0,
                    kind: Primitive::Cube,
                    position: [0.0, 0.0, 0.0],
                    rotation_euler: [0.0, 0.0, 0.0],
                    scale: [0.2, 0.2, 0.2],
                    physical_size: [0.2, 0.2, 0.2],
                    material: None,
                },
                ObjectRecord {
                    id: 1,
                    kind: Primitive::Cube,
                    position: [0.5, 0.3, 0.0],
                    rotation_euler: [0.0, 0.0, std::f64::consts::FRAC_PI_2],
                    scale: [0.2, 0.2, 0.2],
                    physical_size: [0.2, 0.2, 0.2],
                    material: None,
                },
            ],
            camera: camera(),
        }
    }

    #[test]
    fn angular_size_matches_known_value() {
        // r = 0.1 м на d = 1 м: 2*atan(0.1) = 11.4212...°
        let deg = angular_size_deg(0.1, 1.0);
        assert!(deg.is_ok());
        if let Ok(deg) = deg {
            assert!((deg - 11.4212).abs() < 1e-3, "получили {deg}");
        }
        // Камера внутри объекта — ошибка, а не 180°.
        assert!(angular_size_deg(0.5, 0.2).is_err());
    }

    #[test]
    fn apparent_size_is_monotone_in_distance() {
        let cam = camera();
        let near = apparent_size_px(&cam, [0.0, 0.0, 0.0], 0.1);
        let far = apparent_size_px(&cam, [0.0, 0.5, 0.0], 0.1);
        assert!(near.is_ok() && far.is_ok());
        if let (Ok((nu, _)), Ok((fu, _))) = (near, far) {
            assert!(nu > fu, "ближе должно быть крупнее: {nu} vs {fu}");
        }
    }

    #[test]
    fn projection_matches_pinhole_formula() {
        let cam = camera();
        // Точка на оси взгляда проецируется в главную точку.
        let p = cam.project([0.0, 0.0, 0.0]);
        assert!(p.is_ok());
        if let Ok(p) = p {
            let (cx, cy) = cam.principal_point();
            assert!((p.u - cx).abs() < 1e-6);
            assert!((p.v - cy).abs() < 1e-6);
        }
        // Смещение вправо по оси X камеры увеличивает u.
        let right = cam.right();
        assert!(right.is_ok());
        if let Ok(right) = right {
            let q = cam.project(geo::add([0.0, 0.0, 0.0], geo::scale(0.1, right)));
            assert!(q.is_ok());
            if let Ok(q) = q {
                assert!(q.u > cam.principal_point().0);
            }
        }
    }

    #[test]
    fn bearing_is_ccw_from_plus_x() {
        let b = bearing_xy_deg([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(b.is_ok());
        if let Ok(b) = b {
            assert!((b - 90.0).abs() < 1e-9);
        }
    }

    #[test]
    fn local_world_roundtrip() {
        let gt = scene();
        let object = gt.require_object(1);
        assert!(object.is_ok());
        if let Ok(object) = object {
            let local = [0.1, 0.05, 0.0];
            let w = local_to_world(object, local);
            assert!(w.is_ok());
            if let Ok(w) = w {
                let back = world_to_local(object, w);
                assert!(back.is_ok());
                if let Ok(back) = back {
                    for i in 0..3 {
                        assert!((back[i] - local[i]).abs() < 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn generated_qa_is_deterministic_and_verifiable() {
        let gt = scene();
        let cfg = QaConfig::default();
        let a = generate_qa(&gt, &cfg);
        let b = generate_qa(&gt, &cfg);
        assert!(a.is_ok() && b.is_ok());
        if let (Ok(a), Ok(b)) = (a, b) {
            assert_eq!(a, b, "выбор вопросов должен быть детерминированным");
            assert!(!a.is_empty());
            for item in &a {
                assert!(item.verifiable);
                assert!(item.answer_value.is_some() || item.answer_vector.is_some());
            }
            // Проверка, что эталоны действительно проходят сравнение сами с собой.
            for item in &a {
                if let Some(v) = item.answer_value {
                    assert!(item.matches_value(v).unwrap_or(false));
                }
                if let Some(vec) = item.answer_vector.as_ref() {
                    assert!(item.matches_vector(vec).unwrap_or(false));
                }
            }
        }
    }

    /// Видимость считается по пикселям и живёт в `blender::raster` (там же её
    /// тесты на реальных примитивах). Здесь проверяется только то, ради чего
    /// она нужна слою задач: **счёт объектов в QA** идёт по видимым, а не по
    /// всей сцене, и вопрос «сколько в сцене» при частично видимой сцене не
    /// задаётся.
    ///
    /// Прежний тест сверял аналитическую модель с вручную собранными боксами —
    /// то есть сам с собой, и ничего не говорил о картинке. Заменён на этот.
    /// Вопрос «сколько объектов» считается по видимым, а не по всей сцене.
    #[test]
    fn qa_counts_only_visible_objects() {
        let mut gt = scene();
        gt.visibility = vec![
            ObjectVisibility {
                object_id: 0,
                in_frame: true,
                visible_fraction: 1.0,
                visible: true,
                visible_px: 900,
                silhouette_px: 900,
            },
            ObjectVisibility {
                object_id: 1,
                in_frame: true,
                visible_fraction: 0.0,
                visible: false,
                visible_px: 0,
                silhouette_px: 120,
            },
        ];
        gt.instance_ids = vec![0];
        assert_eq!(gt.visible_ids(), vec![0]);

        let qa = generate_qa(&gt, &QaConfig::default());
        let qa = match qa {
            Ok(q) => q,
            Err(e) => panic!("QA должна генерироваться: {e}"),
        };

        let count = qa
            .iter()
            .find(|q| q.question.contains("visible in the rendered image"));
        let count = match count {
            Some(q) => q,
            None => panic!("нет вопроса о числе видимых объектов"),
        };
        assert_eq!(count.answer_value, Some(1.0), "ответ: {}", count.answer);

        // Вопрос «сколько в сцене» не задаётся: он противоречил бы картинке.
        assert!(
            !qa.iter()
                .any(|q| q.question == "How many objects are in the scene?"),
            "при невидимом объекте нельзя спрашивать «сколько в сцене»"
        );
        // Ни один вопрос не адресован невидимому объекту.
        assert!(
            !qa.iter().any(|q| q.question.contains("object_1")),
            "вопросы не должны ссылаться на невидимый объект"
        );
    }

    #[test]
    fn derived_relations_are_depth_consistent() {
        let gt = scene();
        let cam = &gt.camera;
        let rels = derive_relationships(&gt, cam, 1e-6, 1.0);
        assert!(rels.is_ok());
        if let Ok(rels) = rels {
            // Объект 1 ближе или дальше — ровно одно из двух, не оба.
            let closer_01 = rels
                .iter()
                .any(|r| r.relation == Relation::Closer && r.subject == 0 && r.object == 1);
            let closer_10 = rels
                .iter()
                .any(|r| r.relation == Relation::Closer && r.subject == 1 && r.object == 0);
            assert!(
                closer_01 ^ closer_10,
                "порядок по глубине должен быть строгим"
            );
        }
    }
}
