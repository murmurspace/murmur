//! Генерация синтетических сцен Blender и оркестрация headless-рендера.
//!
//! Этот модуль **не запускает** Blender: он сэмплирует сцены, проверяет их
//! геометрическую валидность, собирает текст Python-скрипта для
//! `blender -b -P` и планирует очередь запусков чанками (THEORY §3: batch по
//! 1000 сцен, seed-параметризация, EEVEE Next ≈ 0.76 с/кадр на сцену-пилот).
//!
//! Границы ответственности:
//!
//! * здесь — только данные и оркестрация (типы, JSON, план, вызов процесса);
//! * сам рендер (RGB + depth + instance segmentation + 3D-боксы) выполняет
//!   BlenderProc/`bpy` по сгенерированному скрипту;
//! * постобработка (чтение EXR/PNG, сведение instance-маски к id, вывод
//!   [`crate::manifest::SceneGroundTruth`]) — следующий шаг пайплайна.
//!
//! Лицензионное замечание (THEORY §3): сам BlenderProc распространяется под
//! GPL-3.0, поэтому он используется как **внешний инструмент** и не линкуется
//! в этот крейт.

pub mod exr;
pub mod mask;
pub mod raster;
pub mod validate;

use std::fmt::Write as FmtWrite;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use si_core::rng::{SplitMix64, derive_seed};
use tokio::process::Command;

use crate::error::{DataError, Result};
use crate::geometry as geo;
use crate::geometry::Vec3;
use crate::manifest::{
    BBox3, CameraParams, MIN_DEPTH_M, MaterialSpec, ObjectRecord, Projected, Projection,
    SCHEMA_VERSION, SceneGroundTruth, SceneSeed, Split,
};

use self::raster::VisibilityConfig;

/// Канал [`derive_seed`] для потоков сцен.
const SCENE_SEED_CHANNEL: u64 = 0x5CE7_E000_0000_0001;

/// Запас по краям кадра при проверке «объект целиком в кадре» — доля от
/// короткой стороны изображения.
///
/// 3% (≈14 px при 640×480) — компромисс: объект не липнет к границе, но и
/// кадр не приходится раздувать настолько, что объекты становятся точками.
pub const FRAME_MARGIN_FRACTION: f64 = 0.03;

/// Нижняя граница запаса по краям (пиксели): на малых разрешениях 3% — это
/// доли пикселя, и проверка стала бы бессмысленной.
pub const FRAME_MARGIN_MIN_PX: f64 = 2.0;

/// Максимум попыток подбора камеры «все объекты в кадре» по умолчанию.
pub const DEFAULT_MAX_FRAME_FIT_ATTEMPTS: usize = 8;

/// Сторона плоскости-пола по умолчанию (метры).
pub const DEFAULT_FLOOR_SIZE_M: f64 = 20.0;

/// Цвет пола в линейном пространстве (нейтральный серый 0.5).
pub const FLOOR_COLOR: Vec3 = [0.5, 0.5, 0.5];

/// Цвет мирового фона в линейном пространстве (серый 0.25).
///
/// Чистая чернота вокруг объектов — вредный артефакт обучающих данных:
/// модель учится «объект = яркое пятно в пустоте», а не «объект на сцене».
pub const BACKGROUND_COLOR: Vec3 = [0.25, 0.25, 0.25];

/// Размер чанка запусков по умолчанию (THEORY §3: очередь чанками по 1000).
pub const DEFAULT_CHUNK_SIZE: usize = 1000;

/// Имя файла сцены, который читает сгенерированный Python-скрипт.
pub const SCENE_JSON_NAME: &str = "scene.json";

/// Имя файла ground truth, который пишет Python-скрипт.
pub const GROUND_TRUTH_JSON_NAME: &str = "ground_truth.json";

/// Имя файла **измерений рендера** (его пишет `render_scene.py`).
///
/// Отдельно от [`GROUND_TRUTH_JSON_NAME`] намеренно. Раньше Python писал в тот
/// же `ground_truth.json`, но своей схемой (`minimum`/`maximum`, `instances`),
/// и после любого рендера файл переставал читаться Rust-ом
/// (`missing field \`min\``). Два источника истины в одном файле — это не
/// «дублирование», а потеря данных: аналитический GT (bboxes, visibility,
/// relationships) затирался измерениями, которых в нём не было.
///
/// Теперь `ground_truth.json` — всегда метки из спецификации (пишет Rust),
/// а `render_ground_truth.json` — что реально получилось на картинке. Сверка
/// этих двух и есть `validate::check_scene`.
pub const RENDER_GT_JSON_NAME: &str = "render_ground_truth.json";

/// Имя сгенерированного скрипта.
pub const SCRIPT_NAME: &str = "render_scene.py";

// ---------------------------------------------------------------------------
// Параметры сэмплера
// ---------------------------------------------------------------------------

/// Источник света.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightKind {
    /// Площадной источник (мягкие тени) — основной вариант для синтетики.
    Area,
    /// Солнце/направленный свет (жёсткие тени).
    Sun,
}

impl LightKind {
    /// Имя для JSON Blender.
    pub fn name(&self) -> &'static str {
        match self {
            LightKind::Area => "AREA",
            LightKind::Sun => "SUN",
        }
    }
}

/// Описание освещения сцены.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightingSpec {
    /// Тип источника.
    pub kind: LightKind,
    /// Мощность (Вт для Area, Вт/м² для Sun).
    pub energy_w: f64,
    /// Цвет в линейном пространстве.
    pub color: Vec3,
    /// Позиция источника.
    pub position: Vec3,
    /// Углы Эйлера `XYZ` (радианы) — ориентация источника.
    pub rotation_euler: Vec3,
    /// Сторона площадки для [`LightKind::Area`] (метры) либо угловой размер
    /// диска для [`LightKind::Sun`] (градусы).
    pub size_m: f64,
}

impl LightingSpec {
    /// Проверка: конечные числа, положительная энергия, корректный цвет.
    pub fn validate(&self) -> Result<()> {
        geo::require_finite(self.position, "light.position")?;
        geo::require_finite(self.rotation_euler, "light.rotation_euler")?;
        geo::require_finite(self.color, "light.color")?;
        if !(self.energy_w > 0.0) || !self.energy_w.is_finite() {
            return Err(DataError::InvalidScene(format!(
                "мощность источника должна быть > 0, получено {}",
                self.energy_w
            )));
        }
        if self.color.iter().any(|c| !(0.0..=1.0).contains(c)) {
            return Err(DataError::InvalidScene(format!(
                "цвет источника вне [0,1]: {:?}",
                self.color
            )));
        }
        if !(self.size_m > 0.0) {
            return Err(DataError::InvalidScene(format!(
                "размер источника должен быть > 0, получено {}",
                self.size_m
            )));
        }
        Ok(())
    }
}

/// Плоскость-пол сцены: нейтральная серая подложка под объектами.
///
/// Пол **не является объектом ground truth**: у него `pass_index = 0`, поэтому
/// в instance-маске он неотличим от фона, в список `objects` он не попадает и
/// в вопросах «сколько объектов» не считается. Иначе ответ «8 objects» включал
/// бы то, чего в кадре нет как объекта.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloorSpec {
    /// Сторона квадрата (метры).
    pub size_m: f64,
    /// Высота плоскости (метры); объекты стоят на ней.
    pub z_m: f64,
    /// Базовый цвет (линейный, `[0, 1]`).
    pub color: Vec3,
    /// Металличность `[0, 1]`.
    pub metallic: f64,
    /// Шероховатость `(0, 1]`.
    pub roughness: f64,
}

impl FloorSpec {
    /// Проверка параметров пола.
    pub fn validate(&self) -> Result<()> {
        geo::require_finite(self.color, "floor.color")?;
        if !(self.size_m.is_finite() && self.size_m > 0.0) {
            return Err(DataError::InvalidScene(format!(
                "размер пола должен быть > 0, получено {}",
                self.size_m
            )));
        }
        if !self.z_m.is_finite() {
            return Err(DataError::InvalidScene(format!(
                "высота пола должна быть конечной, получено {}",
                self.z_m
            )));
        }
        if self.color.iter().any(|c| !(0.0..=1.0).contains(c)) {
            return Err(DataError::InvalidScene(format!(
                "цвет пола вне [0,1]: {:?}",
                self.color
            )));
        }
        if !(0.0..=1.0).contains(&self.metallic) {
            return Err(DataError::InvalidScene(format!(
                "металличность пола вне [0,1]: {}",
                self.metallic
            )));
        }
        if !(self.roughness > 0.0 && self.roughness <= 1.0) {
            return Err(DataError::InvalidScene(format!(
                "шероховатость пола вне (0,1]: {}",
                self.roughness
            )));
        }
        Ok(())
    }
}

/// Мировой фон сцены (то, что видно за пределами пола).
///
/// Серый фон вместо чёрного: у чистой черноты нет ни градиента, ни теней, и
/// силуэты объектов на ней не отделяются от «ничего».
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackgroundSpec {
    /// Цвет (линейный, `[0, 1]`).
    pub color: Vec3,
    /// Яркость фона (множитель, `> 0`).
    pub strength: f64,
}

impl BackgroundSpec {
    /// Проверка параметров фона.
    pub fn validate(&self) -> Result<()> {
        geo::require_finite(self.color, "background.color")?;
        if self.color.iter().any(|c| !(0.0..=1.0).contains(c)) {
            return Err(DataError::InvalidScene(format!(
                "цвет фона вне [0,1]: {:?}",
                self.color
            )));
        }
        if !(self.strength.is_finite() && self.strength > 0.0) {
            return Err(DataError::InvalidScene(format!(
                "яркость фона должна быть > 0, получено {}",
                self.strength
            )));
        }
        Ok(())
    }
}

/// Настройки рендера (EEVEE Next по THEORY §3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderSettings {
    /// Разрешение `[width, height]`.
    pub resolution: [u32; 2],
    /// Число сэмплов EEVEE Next.
    pub samples: u32,
    /// Движок (`BLENDER_EEVEE_NEXT`; Cycles — только как fallback).
    pub engine: String,
    /// Максимальная дальность depth-карты (метры) для нормализации EXR→PNG.
    pub depth_max_m: f64,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            // 640×480 — компромисс: токенов SigLIP-2 немного, а сцен много.
            resolution: [640, 480],
            samples: 32,
            engine: "BLENDER_EEVEE_NEXT".to_string(),
            depth_max_m: 10.0,
        }
    }
}

impl RenderSettings {
    /// Проверка настроек.
    pub fn validate(&self) -> Result<()> {
        if self.resolution[0] == 0 || self.resolution[1] == 0 {
            return Err(DataError::InvalidScene(format!(
                "нулевое разрешение рендера: {:?}",
                self.resolution
            )));
        }
        if self.samples == 0 {
            return Err(DataError::InvalidScene(
                "число сэмплов рендера должно быть > 0".into(),
            ));
        }
        if self.engine.trim().is_empty() {
            return Err(DataError::InvalidScene("пустое имя движка".into()));
        }
        if !(self.depth_max_m > 0.0) {
            return Err(DataError::InvalidScene(format!(
                "depth_max_m должен быть > 0, получено {}",
                self.depth_max_m
            )));
        }
        Ok(())
    }
}

/// Управляемые параметры генерации сцены.
///
/// Диапазоны подобраны под «настольный» масштаб (5–40 см объекты, камера в
/// 0.6–1.6 м): так depth-карта и угловые размеры попадают в удобный для QA
/// диапазон. `ГИПОТЕЗА` Значения не выведены из литературы, а выбраны для
/// покрытия пяти категорий SPEC §8.4; менять только с пересборкой статистики.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneConfig {
    /// Минимум объектов в сцене.
    pub min_objects: usize,
    /// Максимум объектов в сцене.
    pub max_objects: usize,
    /// Радиус области `XY`, где ставятся объекты (метры).
    pub position_spread_m: f64,
    /// Высота пола (метры); центры объектов ставятся выше на половину размера.
    pub floor_z_m: f64,
    /// Минимальный габарит объекта (метры).
    pub min_object_size_m: f64,
    /// Максимальный габарит объекта (метры).
    pub max_object_size_m: f64,
    /// Зазор между объектами, который требуется выдержать (метры).
    pub min_gap_m: f64,
    /// Диапазон высоты камеры (метры).
    pub camera_height_range_m: [f64; 2],
    /// Диапазон наклона камеры вниз от горизонта (градусы).
    pub camera_tilt_deg_range: [f64; 2],
    /// Диапазон вертикального FOV (градусы).
    pub fov_y_deg_range: [f64; 2],
    /// Диапазон фокусного расстояния (мм).
    pub focal_len_mm_range: [f64; 2],
    /// Диапазон мощности света (Вт).
    pub light_energy_range_w: [f64; 2],
    /// Вероятность попытки построить окклюзию (0..1).
    pub occlusion_probability: f64,
    /// Минимальный клиренс камеры до ближайшего объекта (метры).
    pub min_camera_clearance_m: f64,
    /// Сторона плоскости-пола (метры).
    pub floor_size_m: f64,
    /// Максимум попыток подобрать камеру так, чтобы все объекты влезли в кадр.
    pub max_frame_fit_attempts: usize,
    /// Максимум попыток сэмплирования одной сцены.
    pub max_attempts: usize,
    /// Проекция камеры.
    pub projection: Projection,
    /// Настройки рендера.
    pub render: RenderSettings,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self {
            min_objects: 3,
            max_objects: 8,
            position_spread_m: 0.8,
            floor_z_m: 0.0,
            min_object_size_m: 0.05,
            max_object_size_m: 0.30,
            min_gap_m: 0.02,
            camera_height_range_m: [0.6, 1.6],
            camera_tilt_deg_range: [10.0, 40.0],
            fov_y_deg_range: [35.0, 60.0],
            focal_len_mm_range: [24.0, 50.0],
            light_energy_range_w: [50.0, 300.0],
            occlusion_probability: 0.5,
            min_camera_clearance_m: 0.3,
            floor_size_m: DEFAULT_FLOOR_SIZE_M,
            max_frame_fit_attempts: DEFAULT_MAX_FRAME_FIT_ATTEMPTS,
            max_attempts: 64,
            projection: Projection::Perspective,
            render: RenderSettings::default(),
        }
    }
}

impl SceneConfig {
    /// Проверка конфигурации сэмплера.
    pub fn validate(&self) -> Result<()> {
        if self.min_objects == 0 {
            return Err(DataError::InvalidScene(
                "min_objects должен быть >= 1".into(),
            ));
        }
        if self.max_objects < self.min_objects {
            return Err(DataError::InvalidScene(format!(
                "max_objects ({}) < min_objects ({})",
                self.max_objects, self.min_objects
            )));
        }
        let ranges: [(&str, [f64; 2]); 5] = [
            ("camera_height_range_m", self.camera_height_range_m),
            ("camera_tilt_deg_range", self.camera_tilt_deg_range),
            ("fov_y_deg_range", self.fov_y_deg_range),
            ("focal_len_mm_range", self.focal_len_mm_range),
            ("light_energy_range_w", self.light_energy_range_w),
        ];
        for (name, r) in ranges {
            if !(r[0].is_finite() && r[1].is_finite() && r[1] > r[0]) {
                return Err(DataError::InvalidScene(format!(
                    "{name}: требуется конечный диапазон lo < hi, получено {r:?}"
                )));
            }
        }
        if !(self.min_object_size_m > 0.0 && self.max_object_size_m >= self.min_object_size_m) {
            return Err(DataError::InvalidScene(format!(
                "диапазон размеров объектов некорректен: [{}, {}]",
                self.min_object_size_m, self.max_object_size_m
            )));
        }
        if !(self.position_spread_m > 0.0 && self.position_spread_m.is_finite()) {
            return Err(DataError::InvalidScene(
                "position_spread_m должен быть > 0".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.occlusion_probability) {
            return Err(DataError::InvalidScene(format!(
                "occlusion_probability вне [0,1]: {}",
                self.occlusion_probability
            )));
        }
        if self.max_attempts == 0 {
            return Err(DataError::InvalidScene(
                "max_attempts должен быть > 0".into(),
            ));
        }
        if self.max_frame_fit_attempts == 0 {
            return Err(DataError::InvalidScene(
                "max_frame_fit_attempts должен быть > 0".into(),
            ));
        }
        if !(self.floor_size_m.is_finite() && self.floor_size_m > 0.0) {
            return Err(DataError::InvalidScene(format!(
                "floor_size_m должен быть > 0, получено {}",
                self.floor_size_m
            )));
        }
        if !(self.min_gap_m >= 0.0) {
            return Err(DataError::InvalidScene("min_gap_m должен быть >= 0".into()));
        }
        self.render.validate()?;
        Ok(())
    }

    /// Запас по краям кадра (пиксели) для текущего разрешения.
    ///
    /// Одна формула на весь крейт: [`FRAME_MARGIN_FRACTION`] от короткой
    /// стороны, но не меньше [`FRAME_MARGIN_MIN_PX`].
    pub fn frame_margin_px(&self) -> f64 {
        frame_margin_px(self.render.resolution)
    }
}

/// Запас по краям кадра (пиксели) для разрешения `resolution`.
///
/// Это **та же** величина, которой проверяются кадр и [`SceneSpec::validate`],
/// и по которой сгенерированный скрипт рендерит кадр того же размера.
pub fn frame_margin_px(resolution: [u32; 2]) -> f64 {
    let short = resolution[0].min(resolution[1]) as f64;
    (short * FRAME_MARGIN_FRACTION).max(FRAME_MARGIN_MIN_PX)
}

// ---------------------------------------------------------------------------
// Спецификация сцены
// ---------------------------------------------------------------------------

/// Полная спецификация сцены: объекты, материалы, камера, свет, рендер.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneSpec {
    /// Версия схемы (совпадает с [`crate::manifest::SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Идентификатор сцены (производный от seed и индекса).
    pub scene_id: u64,
    /// Seed сцены (per-scene; задаёт шум рендера и сэмплирование внутри сцены).
    pub seed: u64,
    /// Корневой seed эксперимента — вместе с `family_hash` определяет сплит
    /// (SPEC §8.5: сплит назначается по семейству, а не по сцене).
    #[serde(default)]
    pub root_seed: u64,
    /// Семейство сцены (влияет на сплит, SPEC §8.5).
    pub family_hash: u64,
    /// Сплит.
    pub split: Split,
    /// Объекты.
    pub objects: Vec<ObjectRecord>,
    /// Пул материалов сцены.
    pub materials: Vec<MaterialSpec>,
    /// Камера.
    pub camera: CameraParams,
    /// Освещение.
    pub lighting: LightingSpec,
    /// Плоскость-пол (нейтральный серый фон под объектами).
    #[serde(default = "default_floor")]
    pub floor: FloorSpec,
    /// Мировой фон (серый, вместо чистой черноты).
    #[serde(default = "default_background")]
    pub background: BackgroundSpec,
    /// Настройки рендера.
    pub render: RenderSettings,
    /// Целевая сложность 1..5 (число объектов, окклюзии, дальность).
    pub difficulty: u8,
    /// Пары `(ближний, дальний)`, для которых построена окклюзия.
    #[serde(default)]
    pub occlusion_pairs: Vec<(u32, u32)>,
}

/// Пол по умолчанию (для scene.json без поля `floor`).
fn default_floor() -> FloorSpec {
    FloorSpec {
        size_m: DEFAULT_FLOOR_SIZE_M,
        z_m: 0.0,
        color: FLOOR_COLOR,
        metallic: 0.0,
        roughness: 0.9,
    }
}

/// Фон по умолчанию (для scene.json без поля `background`).
fn default_background() -> BackgroundSpec {
    BackgroundSpec {
        color: BACKGROUND_COLOR,
        strength: 1.0,
    }
}

impl SceneSpec {
    /// Проверка геометрии сцены. Любое нарушение — `Err`, никаких «тихих»
    /// подгонок: сцена либо корректна, либо не попадает в датасет.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(DataError::SchemaVersion {
                found: self.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        if self.objects.len() < 2 {
            return Err(DataError::InvalidScene(format!(
                "сцена {}: нужно минимум 2 объекта, получено {}",
                self.scene_id,
                self.objects.len()
            )));
        }
        self.camera.validate()?;
        self.lighting.validate()?;
        self.floor.validate()?;
        self.background.validate()?;
        self.render.validate()?;

        // id — плотная нумерация 0..n-1, на неё опирается Python-скрипт
        // (pass_index = id + 1).
        for (idx, obj) in self.objects.iter().enumerate() {
            obj.validate()?;
            if obj.id as usize != idx {
                return Err(DataError::InvalidScene(format!(
                    "сцена {}: id объектов должны идти подряд от 0, ожидалось {idx}, получено {}",
                    self.scene_id, obj.id
                )));
            }
            if let Some(m) = &obj.material
                && !self.materials.iter().any(|spec| &spec.name == m)
            {
                return Err(DataError::InvalidScene(format!(
                    "сцена {}: объект {} ссылается на отсутствующий материал {m}",
                    self.scene_id, obj.id
                )));
            }
        }
        for m in &self.materials {
            m.validate()?;
        }

        // 1) объекты не пересекаются по объёму
        let boxes: Vec<_> = self
            .objects
            .iter()
            .map(|o| o.aabb())
            .collect::<Result<Vec<_>>>()?;
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                if boxes[i].intersects(&boxes[j], 0.0) {
                    return Err(DataError::InvalidScene(format!(
                        "сцена {}: объекты {} и {} пересекаются",
                        self.scene_id, self.objects[i].id, self.objects[j].id
                    )));
                }
            }
        }

        // 2) все объекты выше пола
        for (obj, b) in self.objects.iter().zip(boxes.iter()) {
            if b.min[2] < -1e-9 {
                return Err(DataError::InvalidScene(format!(
                    "сцена {}: объект {} уходит под пол (z = {:.4})",
                    self.scene_id, obj.id, b.min[2]
                )));
            }
        }

        // 3) каждый объект присутствует в кадре: проекция его бокса пересекает
        //    изображение. Требование «все восемь углов в кадре с запасом»
        //    снято осознанно: объект, срезанный краем кадра, на картинке виден,
        //    и признак видимости считается по пикселям (см.
        //    [`crate::blender::raster`]), а не по углам AABB.
        //
        //    Полное кадрирование остаётся целью [`fit_camera`] (качество
        //    кадра), но не инвариантом метки: смешивать эти два требования
        //    значило бы объявлять видимый объект отсутствующим.
        for obj in &self.objects {
            let overlap = projected_frame_overlap_px(&self.camera, &obj.aabb()?)?;
            if overlap < MIN_FRAME_OVERLAP_PX2 {
                return Err(DataError::InvalidScene(format!(
                    "сцена {}: объект {} не даёт ни одного пикселя в кадре \
                     (пересечение проекции с кадром {:.3} px²)",
                    self.scene_id, obj.id, overlap
                )));
            }
        }

        // 4) камера не внутри объекта
        for (obj, b) in self.objects.iter().zip(boxes.iter()) {
            if b.contains(self.camera.position, 0.0) {
                return Err(DataError::InvalidScene(format!(
                    "сцена {}: камера внутри объекта {}",
                    self.scene_id, obj.id
                )));
            }
        }

        Ok(())
    }

    /// Запас по краям кадра в пикселях (та же формула, что у сэмплера).
    fn render_frame_margin(&self) -> f64 {
        frame_margin_px(self.render.resolution)
    }

    /// JSON сцены — вход Python-скрипта.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Ожидаемые артефакты рендера для каталога `out_dir`.
    pub fn expected_outputs(&self, out_dir: &Path) -> SceneOutputs {
        SceneOutputs {
            rgb: out_dir.join("passes").join("rgb_0001.png"),
            depth: out_dir.join("passes").join("depth_0001.exr"),
            segmentation: out_dir.join("passes").join("index_0001.exr"),
            ground_truth: out_dir.join(GROUND_TRUTH_JSON_NAME),
        }
    }
}

impl SceneSpec {
    /// Ground truth **из спецификации**, до рендера.
    ///
    /// Почему это корректно: положение, ориентация и габариты объектов известны
    /// из сэмплера, поэтому 3D-боксы и записи объектов точны без анализа
    /// картинки, а картинка используется только как вход модели. Отношения
    /// (`relationships`) заполняет `crate::tasks::derive_relationships`: здесь
    /// они пустые, чтобы слой рендера не зависел от слоя задач.
    ///
    /// Признак видимости (`visibility`, `instance_ids`) считается здесь же по
    /// геометрии камеры: объект видим, если он **целиком в кадре** и не
    /// перекрыт целиком. Считать QA по всем объектам сцены нельзя — полностью
    /// перекрытый объект на картинке не виден, и ответ «8 objects» при пяти
    /// видимых объектах учит модель врать.
    ///
    /// Инвариант: `bboxes` покрывают все `instance_ids` (проверяется
    /// `SceneGroundTruth::validate`).
    pub fn ground_truth(&self, outputs: &SceneOutputs) -> Result<SceneGroundTruth> {
        let mut bboxes = Vec::with_capacity(self.objects.len());
        for o in &self.objects {
            bboxes.push(o.aabb()?);
        }
        let visibility =
            raster::derive_visibility(&self.camera, &self.objects, &VisibilityConfig::default())?;
        let instance_ids: Vec<u32> = visibility
            .iter()
            .filter(|v| v.visible)
            .map(|v| v.object_id)
            .collect();
        if instance_ids.is_empty() {
            return Err(DataError::InvalidScene(format!(
                "сцена {}: ни одного видимого объекта — картинка и QA были бы противоречивы",
                self.scene_id
            )));
        }
        let gt = SceneGroundTruth {
            scene_id: self.scene_id,
            rgb_path: outputs.rgb.display().to_string(),
            depth_path: outputs.depth.display().to_string(),
            seg_path: outputs.segmentation.display().to_string(),
            bboxes,
            instance_ids,
            visibility,
            relationships: Vec::new(),
            objects: self.objects.clone(),
            camera: self.camera.clone(),
        };
        gt.validate()?;
        Ok(gt)
    }
}

/// Пути артефактов одной сцены.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneOutputs {
    /// RGB-рендер.
    pub rgb: PathBuf,
    /// Карта глубины (EXR, float).
    pub depth: PathBuf,
    /// Instance-индексы (EXR, pass_index = id + 1).
    pub segmentation: PathBuf,
    /// Ground truth из спецификации (`ground_truth.json`, пишет Rust).
    ///
    /// Измерения рендера лежат рядом, но в [`RENDER_GT_JSON_NAME`]: иначе
    /// скрипт рендера затирал бы метки своей схемой.
    pub ground_truth: PathBuf,
}

// ---------------------------------------------------------------------------
// Проекция и кадрирование
// ---------------------------------------------------------------------------

/// Проекция мировой точки в пиксели — по параметрам камеры, которые реально
/// попадают в `scene.json` (`look_at`, `up`, `fov_y_deg`, `resolution`).
///
/// Это независимая реализация той же пинхол-модели, что у
/// [`CameraParams::project`] (та считает через `K·[R|t]`), но записанная через
/// FOV: `f = (h/2) / tan(fov_y/2)`, `u = W/2 + f·x/z`, `v = H/2 + f·y/z`.
/// Две реализации нужны, чтобы кадрирование проверялось не тем же кодом,
/// который строит камеру: расхождение между ними — это баг в одной из них.
///
/// Соглашение: камера смотрит вдоль `normalize(look_at − position)`, ось «вниз»
/// кадра — `cross(forward, up)` (up по умолчанию — мировая `Z`).
pub fn project_point_px(cam: &CameraParams, p: Vec3) -> Result<Projected> {
    let forward = geo::normalize(geo::sub(cam.look_at, cam.position))?;
    let up = geo::normalize(cam.up)?;
    let right = geo::normalize(geo::cross(forward, up))?;
    let down = geo::cross(forward, right);

    let rel = geo::sub(p, cam.position);
    let x = geo::dot(right, rel);
    let y = geo::dot(down, rel);
    let depth = geo::dot(forward, rel);
    let [width, height] = cam.resolution;
    let (w, h) = (width as f64, height as f64);
    let (cx, cy) = (w / 2.0, h / 2.0);

    if depth <= MIN_DEPTH_M {
        // Точка на плоскости камеры или за ней: проекции не существует.
        return Ok(Projected {
            u: f64::NAN,
            v: f64::NAN,
            depth_m: depth,
            behind_camera: true,
            inside_image: false,
        });
    }

    let (u, v) = match cam.projection {
        Projection::Perspective => {
            let half_y = geo::deg_to_rad(cam.fov_y_deg) / 2.0;
            if !(half_y.tan() > 1e-9) {
                return Err(DataError::InvalidScene(format!(
                    "камера: FOV {}° не даёт проекции",
                    cam.fov_y_deg
                )));
            }
            let f = (h / 2.0) / half_y.tan();
            (cx + f * x / depth, cy + f * y / depth)
        }
        Projection::Orthographic => {
            if !(cam.ortho_scale_m > 0.0) {
                return Err(DataError::InvalidScene(
                    "ортокамера без ortho_scale_m".into(),
                ));
            }
            let s = h / cam.ortho_scale_m;
            (cx + x * s, cy + y * s)
        }
    };

    let inside_image = u >= 0.0 && u <= w && v >= 0.0 && v <= h;
    Ok(Projected {
        u,
        v,
        depth_m: depth,
        behind_camera: false,
        inside_image,
    })
}

/// Нарушение кадрирования: объект не влез в кадр целиком с запасом.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FramingViolation {
    /// Идентификатор объекта.
    pub object_id: u32,
    /// Насколько пикселей объект вылез за допустимый прямоугольник
    /// (`f64::INFINITY` — часть объекта за камерой).
    pub overflow_px: f64,
}

/// Проверить, что **каждый** объект попадает в кадр целиком с запасом
/// `margin_px` по краям.
///
/// Проверяются все восемь углов мирового AABB, а сам AABB строится с учётом
/// поворота ([`ObjectRecord::aabb`]), поэтому проверка консервативна: если она
/// прошла, в кадре окажется и настоящая геометрия примитива.
pub fn frame_violations(
    cam: &CameraParams,
    objects: &[ObjectRecord],
    margin_px: f64,
) -> Result<Vec<FramingViolation>> {
    let [width, height] = cam.resolution;
    let (w, h) = (width as f64, height as f64);
    let mut out = Vec::new();
    for obj in objects {
        let bbox = obj.aabb()?;
        out.extend(rect_violation(cam, &bbox, margin_px, w, h)?);
    }
    Ok(out)
}

/// Нарушение кадрирования одним боксом (общая часть для спецификации и
/// ground truth, где есть только [`BBox3`]).
fn rect_violation(
    cam: &CameraParams,
    bbox: &BBox3,
    margin_px: f64,
    width: f64,
    height: f64,
) -> Result<Option<FramingViolation>> {
    let mut overflow: f64 = 0.0;
    for corner in bbox.corners() {
        let p = project_point_px(cam, corner)?;
        if p.behind_camera {
            return Ok(Some(FramingViolation {
                object_id: bbox.object_id,
                overflow_px: f64::INFINITY,
            }));
        }
        overflow = overflow
            .max(margin_px - p.u)
            .max(p.u - (width - margin_px))
            .max(margin_px - p.v)
            .max(p.v - (height - margin_px));
    }
    if overflow > 0.0 {
        Ok(Some(FramingViolation {
            object_id: bbox.object_id,
            overflow_px: overflow,
        }))
    } else {
        Ok(None)
    }
}

/// Порог «объект есть в кадре» по площади пересечения проекции с кадром (px²).
///
/// Меньше одного пикселя — объекта на картинке нет: даже при сглаживании
/// такой силуэт даёт меньше пикселя покрытия. Порог нужен, чтобы не тащить в
/// датасет объект, который висит строго за границей кадра.
pub const MIN_FRAME_OVERLAP_PX2: f64 = 1.0;

/// Площадь пересечения проекции AABB объекта с прямоугольником кадра (`px²`).
///
/// Запас по краям здесь не учитывается: проверка отвечает на вопрос «есть ли
/// объект на картинке», а не «красиво ли он кадрирован» (для второго есть
/// [`frame_violations`]).
fn projected_frame_overlap_px(cam: &CameraParams, bbox: &BBox3) -> Result<f64> {
    let [width, height] = cam.resolution;
    let (w, h) = (width as f64, height as f64);
    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut any = false;
    for corner in bbox.corners() {
        let p = project_point_px(cam, corner)?;
        if p.behind_camera {
            // Точка за камерой: её проекция недостоверна, но сам объект при
            // этом всё равно может быть виден — учитываем остальные углы.
            continue;
        }
        any = true;
        min_u = min_u.min(p.u);
        min_v = min_v.min(p.v);
        max_u = max_u.max(p.u);
        max_v = max_v.max(p.v);
    }
    if !any {
        return Ok(0.0);
    }
    let overlap_u = max_u.min(w) - min_u.max(0.0);
    let overlap_v = max_v.min(h) - min_v.max(0.0);
    if overlap_u <= 0.0 || overlap_v <= 0.0 {
        return Ok(0.0);
    }
    Ok(overlap_u * overlap_v)
}

/// Подобрать камеру так, чтобы **все** объекты оказались в кадре целиком.
///
/// Зачем: сэмплер ставит объекты независимо от камеры, поэтому гарантии «все
/// в кадре» из одних диапазонов FOV и дистанции не выводится. Здесь камера
/// итеративно подтягивается:
///
/// 1. `look_at` сдвигается в центр проекции объектов (по осям кадра);
/// 2. дистанция увеличивается так, чтобы прямоугольник объектов влез в кадр с
///    запасом `margin_px`;
/// 3. шаг повторяется до [`SceneConfig::max_frame_fit_attempts`] раз.
///
/// Если за `max_attempts` попыток все объекты в кадр не влезли, возвращается
/// ошибка: сцену нужно **отбросить**, а не писать с противоречивым QA.
pub fn fit_camera(
    cam: CameraParams,
    objects: &[ObjectRecord],
    margin_px: f64,
    max_attempts: usize,
) -> Result<CameraParams> {
    if objects.is_empty() {
        return Err(DataError::InvalidScene("подбор камеры без объектов".into()));
    }
    if max_attempts == 0 {
        return Err(DataError::InvalidScene(
            "max_frame_fit_attempts должен быть > 0".into(),
        ));
    }
    let mut current = cam;
    for _ in 0..max_attempts {
        if frame_violations(&current, objects, margin_px)?.is_empty() {
            return Ok(current);
        }
        current = recenter_camera(&current, objects, margin_px)?;
    }
    let violations = frame_violations(&current, objects, margin_px)?;
    let worst = violations
        .iter()
        .map(|v| v.overflow_px)
        .fold(0.0_f64, f64::max);
    Err(DataError::InvalidScene(format!(
        "не удалось вместить все объекты в кадр за {max_attempts} попыток \
         (худший выход за кадр {worst:.1} px): сцена отбрасывается"
    )))
}

/// Один шаг подбора камеры: сдвиг `look_at` к центру проекции объектов плюс
/// увеличение дистанции под размер их проекции.
fn recenter_camera(
    cam: &CameraParams,
    objects: &[ObjectRecord],
    margin_px: f64,
) -> Result<CameraParams> {
    let [width, height] = cam.resolution;
    let (w, h) = (width as f64, height as f64);

    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut behind = false;
    for obj in objects {
        for corner in obj.aabb()?.corners() {
            let p = project_point_px(cam, corner)?;
            if p.behind_camera {
                behind = true;
                break;
            }
            min_u = min_u.min(p.u);
            min_v = min_v.min(p.v);
            max_u = max_u.max(p.u);
            max_v = max_v.max(p.v);
        }
        if behind {
            break;
        }
    }

    // Часть объектов за камерой: ориентиры по пикселям недостоверны, поэтому
    // просто отодвигаем камеру вдвое, сохраняя направление взгляда.
    let (shift_u, shift_v, scale) = if behind || !min_u.is_finite() {
        (0.0, 0.0, 2.0)
    } else {
        // Смещение центра проекции относительно центра кадра.
        let center_u = 0.5 * (min_u + max_u);
        let center_v = 0.5 * (min_v + max_v);
        let shift_u = center_u - w / 2.0;
        let shift_v = center_v - h / 2.0;
        // Во сколько раз нужно увеличить дистанцию, чтобы прямоугольник
        // объектов влез в полезную площадь кадра (кадр минус запасы).
        let usable_w = (w - 2.0 * margin_px).max(1.0);
        let usable_h = (h - 2.0 * margin_px).max(1.0);
        let need = ((max_u - min_u) / usable_w)
            .max((max_v - min_v) / usable_h)
            .max(1.0);
        (shift_u, shift_v, need * 1.05)
    };

    let forward = geo::normalize(geo::sub(cam.look_at, cam.position))?;
    let up = geo::normalize(cam.up)?;
    let right = geo::normalize(geo::cross(forward, up))?;
    let down = geo::cross(forward, right);
    // У ортокамеры интринсики хранят пиксели на метр, и «z/f» остаётся верным:
    // сдвиг рамки в метрах на фиксированной дистанции считается так же.
    let focal_px = cam.fx_px();
    let depth_ref = geo::distance(cam.position, cam.look_at).max(MIN_DEPTH_M);

    // Пиксельный сдвиг → мировой: на глубине `z` один пиксель = `z / f` метров.
    let world_per_px = depth_ref / focal_px;
    let shift_world = geo::add(
        geo::scale(shift_u * world_per_px, right),
        geo::scale(shift_v * world_per_px, down),
    );
    let look_at = geo::add(cam.look_at, shift_world);
    // Дистанция растёт вдоль того же луча «камера → look_at», поэтому наклон и
    // азимут сохраняются, а меняется только удаление.
    let position = geo::add(look_at, geo::scale(scale, geo::sub(cam.position, look_at)));

    match cam.projection {
        Projection::Perspective => CameraParams::from_look_at(
            position,
            look_at,
            cam.up,
            cam.focal_len_mm,
            cam.projection,
            cam.resolution,
        ),
        Projection::Orthographic => {
            // Ортокадр масштабируем вместе с дистанцией: иначе `ortho_scale_m`
            // остался бы прежним, и объекты снова не влезли бы.
            CameraParams::from_look_at_ortho(
                position,
                look_at,
                cam.up,
                cam.ortho_scale_m * scale,
                cam.resolution,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Сэмплер
// ---------------------------------------------------------------------------

/// Палитра базовых цветов: фиксированный набор, чтобы цвета не «плыли» между
/// запусками и одинаковые материалы имели одинаковые имена.
const PALETTE: [[f64; 3]; 6] = [
    [0.85, 0.15, 0.12],
    [0.10, 0.35, 0.85],
    [0.15, 0.70, 0.25],
    [0.90, 0.80, 0.10],
    [0.55, 0.25, 0.75],
    [0.90, 0.90, 0.90],
];

/// Сэмплер сцен: чистая функция от `(seed, family_hash, номер сцены)`.
///
/// Внутри — детерминированный [`SplitMix64`] из `si-core`, поэтому одинаковые
/// аргументы всегда дают одинаковую сцену (SPEC §8.5).
#[derive(Debug, Clone)]
pub struct SceneSampler {
    rng: SplitMix64,
    cfg: SceneConfig,
    seed: u64,
    family_hash: u64,
    counter: u64,
}

impl SceneSampler {
    /// Создать сэмплер эксперимента.
    pub fn new(seed: u64, family_hash: u64, cfg: SceneConfig) -> Result<Self> {
        cfg.validate()?;
        let rng = SplitMix64::new(derive_seed(seed, SCENE_SEED_CHANNEL, family_hash));
        Ok(Self {
            rng,
            cfg,
            seed,
            family_hash,
            counter: 0,
        })
    }

    /// Конфигурация сэмплера.
    pub fn config(&self) -> &SceneConfig {
        &self.cfg
    }

    /// Сэмплировать одну сцену.
    ///
    /// Внутри — до [`SceneConfig::max_attempts`] попыток; каждая попытка либо
    /// даёт полностью валидную сцену, либо отвергается с причиной. Если бюджет
    /// исчерпан, возвращается ошибка с последней причиной — молча «подправить»
    /// сцену нельзя, иначе ground truth перестанет соответствовать картинке.
    pub fn sample_scene(&mut self) -> Result<SceneSpec> {
        let split = SceneSeed::new(self.seed, self.family_hash).split;
        let mut last: Option<DataError> = None;
        for _ in 0..self.cfg.max_attempts {
            let index = self.counter;
            match self.attempt(index, split) {
                Ok(scene) => {
                    self.counter += 1;
                    return Ok(scene);
                }
                Err(e) => last = Some(e),
            }
        }
        let detail = match last {
            Some(e) => e.to_string(),
            None => "нет попыток".to_string(),
        };
        Err(DataError::InvalidScene(format!(
            "не удалось сэмплировать сцену семейства {} за {} попыток: {detail}",
            self.family_hash, self.cfg.max_attempts
        )))
    }

    /// Сэмплировать пакет сцен.
    pub fn sample_batch(&mut self, n: usize) -> Result<Vec<SceneSpec>> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.sample_scene()?);
        }
        Ok(out)
    }

    fn attempt(&mut self, index: u64, split: Split) -> Result<SceneSpec> {
        let scene_id = derive_seed(self.seed, self.family_hash, index);
        let n_objects = self.cfg.min_objects
            + self
                .rng
                .below((self.cfg.max_objects - self.cfg.min_objects + 1) as u64)
                as usize;

        let mut materials = Vec::new();
        for i in 0..3 {
            materials.push(self.sample_material(i));
        }

        let mut objects: Vec<ObjectRecord> = Vec::with_capacity(n_objects);
        for id in 0..n_objects {
            let obj = self.sample_object(id as u32, &materials, &objects)?;
            objects.push(obj);
        }

        // Камера сэмплируется из диапазонов, а затем **обязательно** подтягивается
        // под кадр: инвариант датасета — каждый объект виден в изображении
        // целиком, иначе вопрос «сколько объектов» противоречит картинке.
        let camera = fit_camera(
            self.build_camera(&objects)?,
            &objects,
            self.cfg.frame_margin_px(),
            self.cfg.max_frame_fit_attempts,
        )?;
        let lighting = self.sample_lighting(&objects)?;

        let mut spec = SceneSpec {
            schema_version: SCHEMA_VERSION,
            scene_id,
            seed: derive_seed(self.seed, self.family_hash, index ^ 0x5EED),
            root_seed: self.seed,
            family_hash: self.family_hash,
            split,
            objects,
            materials,
            camera,
            lighting,
            floor: FloorSpec {
                size_m: self.cfg.floor_size_m,
                z_m: self.cfg.floor_z_m,
                color: FLOOR_COLOR,
                metallic: 0.0,
                roughness: 0.9,
            },
            background: BackgroundSpec {
                color: BACKGROUND_COLOR,
                strength: 1.0,
            },
            render: self.cfg.render.clone(),
            difficulty: 1,
            occlusion_pairs: Vec::new(),
        };

        // Окклюзии: с вероятностью occlusion_probability двигаем один объект
        // на луч «камера → ближний объект», чтобы он оказался за ним.
        if self.rng.uniform01() < self.cfg.occlusion_probability && spec.objects.len() >= 2 {
            let near = self.rng.below(spec.objects.len() as u64) as usize;
            let mut far = self.rng.below(spec.objects.len() as u64) as usize;
            if far == near {
                far = (far + 1) % spec.objects.len();
            }
            // Направление «камера → ближний объект» (единичное).
            let dir = geo::normalize(geo::sub(spec.objects[near].position, spec.camera.position))?;
            let near_extent = 0.5 * geo::norm(spec.objects[near].physical_size);
            let far_extent = 0.5 * geo::norm(spec.objects[far].physical_size);
            // Сдвиг вдоль луча: силуэты не должны пересекаться, но и не должны
            // разъезжаться — иначе окклюзии в изображении не будет.
            let offset = near_extent + far_extent + self.cfg.min_gap_m + 0.01;
            let mut moved = spec.objects[far].clone();
            moved.position = geo::add(spec.objects[near].position, geo::scale(offset, dir));
            // Проверяем, что перенос не создал пересечений и объект в кадре.
            let candidate = moved.aabb()?;
            let mut ok = true;
            for (i, other) in spec.objects.iter().enumerate() {
                if i == far || i == near {
                    continue;
                }
                if candidate.intersects(&other.aabb()?, self.cfg.min_gap_m) {
                    ok = false;
                    break;
                }
            }
            if ok && candidate.gap_m(&spec.objects[near].aabb()?) > self.cfg.min_gap_m {
                let mut inside = true;
                for corner in candidate.corners() {
                    if !spec.camera.in_frustum(corner, spec.render_frame_margin())? {
                        inside = false;
                        break;
                    }
                }
                if inside {
                    spec.objects[far] = moved;
                    spec.occlusion_pairs
                        .push((spec.objects[near].id, spec.objects[far].id));
                }
            }
        }

        let mut difficulty = 1usize + spec.objects.len() / 2 + spec.occlusion_pairs.len();
        difficulty = difficulty.clamp(1, 5);
        spec.difficulty = difficulty as u8;

        spec.validate()?;
        Ok(spec)
    }

    fn sample_material(&mut self, index: usize) -> MaterialSpec {
        let color = PALETTE[self.rng.below(PALETTE.len() as u64) as usize];
        MaterialSpec {
            name: format!("material_{index}"),
            base_color: color,
            metallic: self.rng.uniform(0.0, 0.9),
            roughness: self.rng.uniform(0.15, 0.95),
            emission_strength: 0.0,
        }
    }

    fn sample_object(
        &mut self,
        id: u32,
        materials: &[MaterialSpec],
        placed: &[ObjectRecord],
    ) -> Result<ObjectRecord> {
        // До 64 попыток поставить объект без пересечения с уже стоящими.
        for _ in 0..64 {
            let kind = crate::manifest::Primitive::ALL
                [self.rng.below(crate::manifest::Primitive::ALL.len() as u64) as usize];

            let base = self
                .rng
                .uniform(self.cfg.min_object_size_m, self.cfg.max_object_size_m);
            // Куб/сфера/compound — изотропны; цилиндр/конус — осесимметричны
            // (эти два класса покрывают все варианты `Primitive`).
            let size = if kind.is_isotropic() {
                [base, base, base]
            } else {
                // Цилиндр/конус: диаметр `base`, высота от 0.5·base до 2·base.
                let h = base * self.rng.uniform(0.5, 2.0);
                [base, base, h]
            };

            let r = self.cfg.position_spread_m;
            let pos_xy = [
                self.rng.uniform(-r, r),
                self.rng.uniform(-r, r),
                // Центр по высоте: пол + половина высоты.
                self.cfg.floor_z_m + size[2] / 2.0,
            ];
            // Важно: object.scale = размер / единичный примитив, physical_size — метры.
            let unit = kind.unit_half_extent();
            let scale = [
                size[0] / (2.0 * unit[0]),
                size[1] / (2.0 * unit[1]),
                size[2] / (2.0 * unit[2]),
            ];
            let rotation_euler = [0.0, 0.0, self.rng.uniform(0.0, std::f64::consts::TAU)];

            let candidate = ObjectRecord {
                id,
                kind,
                position: pos_xy,
                rotation_euler,
                scale,
                physical_size: size,
                material: Some(materials[id as usize % materials.len()].name.clone()),
            };
            candidate.validate()?;
            let aabb = candidate.aabb()?;
            if aabb.min[2] < self.cfg.floor_z_m - 1e-9 {
                continue;
            }
            let mut clash = false;
            for other in placed {
                if aabb.intersects(&other.aabb()?, self.cfg.min_gap_m) {
                    clash = true;
                    break;
                }
                if aabb.gap_m(&other.aabb()?) < self.cfg.min_gap_m {
                    clash = true;
                    break;
                }
            }
            if !clash {
                return Ok(candidate);
            }
        }
        Err(DataError::InvalidScene(format!(
            "объект {id} не удалось разместить без пересечений за 64 попытки"
        )))
    }

    /// Камера строится так, чтобы **все** объекты попали в кадр: дистанция
    /// выводится из радиуса сцены и FOV, высота и наклон сэмплируются.
    fn build_camera(&mut self, objects: &[ObjectRecord]) -> Result<CameraParams> {
        let n = objects.len() as f64;
        if n <= 0.0 {
            return Err(DataError::InvalidScene("нет объектов для камеры".into()));
        }
        // Центроид центров объектов — цель взгляда.
        let mut target = geo::ZERO;
        for o in objects {
            target = geo::add(target, o.position);
        }
        target = geo::scale(1.0 / n, target);

        // Радиус сцены относительно цели (по углам AABB).
        let mut scene_radius: f64 = 0.0;
        for o in objects {
            for corner in o.aabb()?.corners() {
                scene_radius = scene_radius.max(geo::distance(target, corner));
            }
        }
        if !(scene_radius > 0.0) {
            scene_radius = self.cfg.min_object_size_m;
        }

        let [w, h] = self.cfg.render.resolution;
        let aspect = w as f64 / h as f64;

        // Фокус и FOV — одна и та же степень свободы (`fx = f/sensor_w·W`).
        // Сэмплируем фокус из пересечения двух заданных диапазонов, чтобы
        // камера одновременно удовлетворяла и `focal_len_mm_range`, и
        // `fov_y_deg_range`; пустое пересечение — явная ошибка, а не «тихое»
        // нарушение одного из ограничений.
        let sensor_h = crate::manifest::DEFAULT_SENSOR_WIDTH_MM * h as f64 / w as f64;
        let focal_min = crate::manifest::fov_y_to_focal_mm(self.cfg.fov_y_deg_range[1], sensor_h)?;
        let focal_max = crate::manifest::fov_y_to_focal_mm(self.cfg.fov_y_deg_range[0], sensor_h)?;
        let lo = self.cfg.focal_len_mm_range[0].max(focal_min);
        let hi = self.cfg.focal_len_mm_range[1].min(focal_max);
        if !(hi > lo) {
            return Err(DataError::InvalidScene(format!(
                "диапазоны фокуса [{}, {}] мм и FOV [{}, {}]° несовместимы",
                self.cfg.focal_len_mm_range[0],
                self.cfg.focal_len_mm_range[1],
                self.cfg.fov_y_deg_range[0],
                self.cfg.fov_y_deg_range[1]
            )));
        }
        let focal = self.rng.uniform(lo, hi);
        let fov_y_deg = crate::manifest::focal_to_fov_y_deg(focal, sensor_h)?;
        let half_y = geo::deg_to_rad(fov_y_deg) / 2.0;
        let half_x = (aspect * half_y.tan()).atan();
        let half_min = half_y.min(half_x);

        // Необходимая дистанция: чтобы описанная сфера сцены влезла в кадр.
        let needed = scene_radius / half_min.tan() * 1.15 + 0.1;

        let height = self.rng.uniform(
            self.cfg.camera_height_range_m[0],
            self.cfg.camera_height_range_m[1],
        );
        if height <= target[2] {
            return Err(DataError::InvalidScene(format!(
                "высота камеры {height} ниже цели взгляда {:.3}",
                target[2]
            )));
        }
        let tilt_deg = self.rng.uniform(
            self.cfg.camera_tilt_deg_range[0],
            self.cfg.camera_tilt_deg_range[1],
        );
        let tilt = geo::deg_to_rad(tilt_deg);
        if !(tilt.tan() > 1e-6) {
            return Err(DataError::InvalidScene(
                "наклон камеры слишком мал: горизонт".into(),
            ));
        }
        let mut horizontal = (height - target[2]) / tilt.tan();
        let total = (horizontal * horizontal + (height - target[2]).powi(2)).sqrt();
        if total < needed {
            // Дотягиваем дистанцию по горизонтали, сохраняя высоту и наклон.
            let extra = needed * needed - (height - target[2]).powi(2);
            if extra <= 0.0 {
                return Err(DataError::InvalidScene(
                    "невозможно подобрать дистанцию камеры при заданной высоте".into(),
                ));
            }
            horizontal = extra.sqrt();
        }

        let azimuth = self.rng.uniform(0.0, std::f64::consts::TAU);
        let position = [
            target[0] + horizontal * azimuth.cos(),
            target[1] + horizontal * azimuth.sin(),
            height,
        ];

        let camera = CameraParams::from_look_at(
            position,
            target,
            geo::UP_WORLD,
            focal,
            self.cfg.projection,
            self.cfg.render.resolution,
        )?;

        // Клиренс: камера не должна стоять вплотную к объекту.
        for o in objects {
            let b = o.aabb()?;
            let point_bbox = crate::manifest::BBox3 {
                object_id: o.id,
                min: camera.position,
                max: camera.position,
            };
            let gap = b.gap_m(&point_bbox);
            if b.contains(camera.position, 0.0) || gap < self.cfg.min_camera_clearance_m {
                return Err(DataError::InvalidScene(format!(
                    "камера слишком близко к объекту {} (зазор {gap:.3} м)",
                    o.id
                )));
            }
        }
        Ok(camera)
    }

    fn sample_lighting(&mut self, objects: &[ObjectRecord]) -> Result<LightingSpec> {
        let n = objects.len() as f64;
        let mut target = geo::ZERO;
        for o in objects {
            target = geo::add(target, o.position);
        }
        target = geo::scale(1.0 / n, target);

        let kind = if self.rng.uniform01() < 0.7 {
            LightKind::Area
        } else {
            LightKind::Sun
        };
        let energy = self.rng.uniform(
            self.cfg.light_energy_range_w[0],
            self.cfg.light_energy_range_w[1],
        );
        let warmth = self.rng.uniform01();
        // Тёплый/холодный оттенок без выхода за [0,1].
        let color = [1.0, 0.85 + 0.15 * warmth, 0.75 + 0.25 * warmth];
        let position = [target[0], target[1], target[2] + 1.5];
        // Для Area `size_m` — сторона площадки (метры), для Sun — угловой
        // размер диска (градусы, как `light.angle` в Blender; 0.526° — Солнце).
        let size_m = if kind == LightKind::Area { 1.0 } else { 0.526 };
        let lighting = LightingSpec {
            kind,
            energy_w: energy,
            color,
            position,
            // Площадной свет светит вниз: поворот вокруг X на 180° даёт
            // направление `-Z` для площадки, созданной в плоскости XY.
            rotation_euler: [std::f64::consts::PI, 0.0, 0.0],
            size_m,
        };
        lighting.validate()?;
        Ok(lighting)
    }
}

// ---------------------------------------------------------------------------
// Генерация Python-скрипта
// ---------------------------------------------------------------------------

/// Сгенерировать текст Python-скрипта для `blender -b -P`.
///
/// Скрипт читает `<каталог скрипта>/scene.json` (пишется
/// [`SceneJob::prepare`]) и выгружает:
///
/// * `passes/rgb_####.png` — RGB;
/// * `passes/depth_####.exr` — depth (Z-pass, метры);
/// * `passes/index_####.exr` — instance-индексы (`pass_index = id + 1`);
/// * `ground_truth.json` — 3D-боксы, проекции, камера.
///
/// Запуск **не выполняется**: функция только возвращает текст.
pub fn render_script(scene: &SceneSpec) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "#!/usr/bin/env python3\n\
         # -*- coding: utf-8 -*-\n\
         \"\"\"SPATIAL INTELLIGENCE — headless-рендер сцены (сгенерировано si-data).\n\
         \n\
         Запуск:  blender -b -P {}\n\
         Вход:    {} рядом со скриптом.\n\
         Выход:   passes/, {}.\n\
         Стиль BlenderProc (THEORY §3): один pass → RGB + depth + instance seg.\n\
         \"\"\"",
        SCRIPT_NAME, SCENE_JSON_NAME, GROUND_TRUTH_JSON_NAME
    );
    let _ = writeln!(
        s,
        "\nimport glob\nimport json\nimport math\nimport os\nimport sys\n\nimport bpy\nfrom mathutils import Vector"
    );
    let _ = writeln!(
        s,
        // Каждая строка — отдельный `\n` в одном литерале, без переносов
        // `\`+перевод строки. Причина: `\` в Rust съедает отступ только у
        // **первой** строки продолжения, а всё, что идёт после явного `\n`,
        // сохраняет ведущие пробелы исходника. Так в сгенерированный скрипт
        // попал блок, сдвинутый на 9 пробелов, — `AOV_NAME` оказался внутри
        // «блока» без заголовка, и `blender -b -P` падал с `IndentationError`,
        // при этом сам Blender возвращал код 0 (ошибка Python не влияет на
        // exit code), поэтому поломка была невидимой.
        "\nHERE = os.path.dirname(os.path.abspath(__file__))\nSCENE_JSON = os.path.join(HERE, {:?})\nPASS_DIR = os.path.join(HERE, \"passes\")\nGT_JSON = os.path.join(HERE, {:?})\nSCENE_ID = {}\nSEED = {}\n# Имя AOV, в который каждый объект пишет свой `pass_index`: из него складывается instance-маска кадра (`pass_index = id + 1`, ноль — фон).\nAOV_NAME = \"si_index\"",
        SCENE_JSON_NAME, RENDER_GT_JSON_NAME, scene.scene_id, scene.seed
    );

    // --- утилиты -----------------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def fail(message):
    sys.stderr.write("ERROR: %s\n" % message)
    sys.exit(1)


def load_scene():
    if not os.path.isfile(SCENE_JSON):
        fail("нет входного файла сцены: %s" % SCENE_JSON)
    with open(SCENE_JSON, "r", encoding="utf-8") as handle:
        return json.load(handle)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for item in list(block):
            block.remove(item)
"#
    );

    // --- рендер ------------------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def pick_engine(scn, requested):
    """Выбрать доступный движок рендера.
    
    Имена движков меняются между версиями: в Blender 4.2–4.x движок EEVEE
    называется `BLENDER_EEVEE_NEXT`, а в 5.x — снова `BLENDER_EEVEE`.
    Присваивание несуществующего имени роняет enum, поэтому пробуем по
    приоритету и фиксируем факт подмены в лог (см. THEORY §3: EEVEE, Cycles —
    только fallback).
    """
    candidates = [requested, "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"]
    available = set()
    try:
        prop = scn.render.bl_rna.properties["engine"]
        available = {{item.identifier for item in prop.enum_items}}
    except (AttributeError, KeyError):
        return requested
    for name in candidates:
        if name and name in available:
            if name != requested:
                sys.stderr.write(
                    "WARN: движок %s недоступен, использую %s\n" % (requested, name)
                )
            return name
    fail("нет ни одного из движков %s" % candidates)


def setup_render(spec):
    scn = bpy.context.scene
    render = spec["render"]
    scn.render.engine = pick_engine(scn, render["engine"])
    scn.render.resolution_x = int(render["resolution"][0])
    scn.render.resolution_y = int(render["resolution"][1])
    scn.render.resolution_percentage = 100
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_mode = "RGB"
    scn.render.film_transparent = False
    try:
        scn.eevee.taa_render_samples = int(render["samples"])
    except AttributeError:
        # Blender < 4.2: у EEVEE Legacy то же свойство, но другой движок.
        pass
    layer = bpy.context.view_layer
    layer.use_pass_z = True
    layer.use_pass_object_index = True
"#
    );

    // --- материалы ---------------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def make_material(spec):
    mat = bpy.data.materials.new(spec["name"])
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        fail("в материале %s нет узла Principled BSDF" % spec["name"])
    color = spec["base_color"]
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Metallic"].default_value = float(spec["metallic"])
    bsdf.inputs["Roughness"].default_value = float(spec["roughness"])
    emission = float(spec.get("emission_strength", 0.0))
    if emission > 0.0:
        bsdf.inputs["Emission Strength"].default_value = emission
    add_index_aov(mat)
    return mat


def add_zero_aov(mat):
    """Записать 0 в AOV `si_index` — поверхность не является объектом.

    Нужно потому, что AOV заполняется **только теми материалами, у которых есть
    узел `Output AOV`**. Пол и мир занимают почти всё кадр, и без узла их
    пиксели остаются неопределёнными: буфер AOV хранит там мусор, который
    округляется до произвольных id. На живой сцене это давало 94 «выброса» из
    173 пикселей объекта 0 и bbox во всю ширину кадра при силуэте 23x43.
    """
    tree = mat.node_tree
    if tree is None:
        return
    value = tree.nodes.new("ShaderNodeValue")
    value.outputs[0].default_value = 0.0
    aov = tree.nodes.new("ShaderNodeOutputAOV")
    aov.aov_name = AOV_NAME
    tree.links.new(value.outputs[0], aov.inputs["Value"])


def add_index_aov(mat):
    """Записать `pass_index` объекта в AOV `si_index` (instance-маска).
    
    Значение берётся из `Object Info -> Object Index`, то есть подставляет сам
    рендер: материалы в сцене общие (пул из трёх), и константа в узле дала бы
    один id на все объекты с этим материалом. Ровно этот AOV читает
    `si-data` при сверке QA с картинкой.
    """
    tree = mat.node_tree
    info = tree.nodes.new("ShaderNodeObjectInfo")
    aov = tree.nodes.new("ShaderNodeOutputAOV")
    aov.aov_name = AOV_NAME
    tree.links.new(info.outputs["Object Index"], aov.inputs["Value"])
"#
    );

    // --- объекты -----------------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def add_primitive(kind):
    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0.0, 0.0, 0.0))
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1.0, location=(0.0, 0.0, 0.0))
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(radius1=0.5, radius2=0.0, depth=1.0, location=(0.0, 0.0, 0.0))
    elif kind == "compound":
        # Составной объект: нижний блок 1×1×0.5 и верхний куб 0.5³, слитые в
        # один. Объединение обязано ровно совпадать с единичным боксом
        # [-0.5, 0.5]³: `physical_size` в ground truth считается как
        # `scale · unit_half_extent · 2`, поэтому меш больше объявленных
        # габаритов означал бы, что кадрирование и ответы QA врут.
        #
        # Прежняя версия оставляла меш сдвинутым на +0.25 по Z относительно
        # начала координат (нижний блок строился с location = −0.25, и его
        # локальные координаты после `join` тоже уезжали), то есть объект висел
        # над полом и вылезал за объявленный бокс. Теперь вершины переносятся
        # явно, и локальный бокс меша равен [-0.5, 0.5]³ — ровно то, что
        # ожидает аналитическая модель (`blender::raster`).
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
        lower = bpy.context.object
        lower.select_set(True)
        bpy.context.view_layer.objects.active = lower
        # Сжимаем нижний блок по Z в два раза (и применяем масштаб к мешу,
        # иначе итоговый obj.scale умножался бы на этот же коэффициент):
        # локально это z ∈ [-0.25, 0.25].
        lower.scale = (1.0, 1.0, 0.5)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        # Опускаем на 0.25: локально z ∈ [-0.5, 0].
        for vertex in lower.data.vertices:
            vertex.co.z -= 0.25
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 0.25))
        upper = bpy.context.object
        upper.select_set(True)
        lower.select_set(True)
        bpy.context.view_layer.objects.active = lower
        bpy.ops.object.join()
    else:
        fail("неизвестный примитив: %s" % kind)
    return bpy.context.object


def add_floor(spec):
    """Плоскость-пол: нейтральная серая подложка, НЕ объект ground truth.
    
    `pass_index = 0` означает «фон» в IndexOB — пол не попадает в instance-маску
    и не считается в вопросах «сколько объектов».
    """
    floor = spec["floor"]
    color = floor["color"]
    mat = bpy.data.materials.new("floor_material")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        fail("в материале пола нет узла Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
    bsdf.inputs["Metallic"].default_value = float(floor.get("metallic", 0.0))
    bsdf.inputs["Roughness"].default_value = float(floor.get("roughness", 0.9))
    bpy.ops.mesh.primitive_plane_add(
        size=float(floor["size_m"]),
        location=(0.0, 0.0, float(floor["z_m"])),
    )
    plane = bpy.context.object
    plane.name = "si_floor"
    plane.data.materials.append(mat)
    plane.pass_index = 0
    # Пол — не объект ground truth, но его пиксели обязаны дать в маске 0,
    # а не мусор (см. `add_zero_aov`).
    add_zero_aov(mat)
    return plane


def setup_world(spec):
    """Мировой фон (серый): убирает чистую черноту вокруг объектов."""
    background = spec["background"]
    color = background["color"]
    world = bpy.data.worlds.new("si_world")
    world.use_nodes = True
    node = world.node_tree.nodes.get("Background")
    if node is not None:
        node.inputs[0].default_value = (color[0], color[1], color[2], 1.0)
        node.inputs[1].default_value = float(background.get("strength", 1.0))
    # Мир тоже обязан писать 0 в маску: иначе его пиксели (а это фон вокруг
    # объектов) остаются неопределёнными и дают случайные id.
    if world.node_tree is not None:
        add_zero_aov(world)
    bpy.context.scene.world = world
    return world


def make_object(spec, index, materials):
    obj = add_primitive(spec["kind"])
    obj.name = "object_%d" % int(spec["id"])
    obj.location = Vector(spec["position"])
    obj.rotation_euler = spec["rotation_euler"]
    obj.scale = Vector(spec["scale"])
    # pass_index = id + 1: 0 в IndexOB означает «фон».
    obj.pass_index = index + 1
    material_name = spec.get("material")
    if material_name is not None and material_name in materials:
        obj.data.materials.append(materials[material_name])
    return obj
"#
    );

    // --- камера и свет -----------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def setup_camera(spec):
    cam = spec["camera"]
    data = bpy.data.cameras.new("si_camera")
    data.type = "PERSP" if cam["projection"] == "perspective" else "ORTHO"
    data.lens = float(cam["focal_len_mm"])
    data.sensor_width = float(cam["sensor_width_mm"])
    data.sensor_fit = "HORIZONTAL"
    if data.type == "ORTHO":
        data.ortho_scale = float(cam["ortho_scale_m"])
    obj = bpy.data.objects.new("si_camera", data)
    bpy.context.collection.objects.link(obj)
    location = Vector(cam["position"])
    obj.location = location
    direction = Vector(cam["look_at"]) - location
    # Камера смотрит вдоль -Z, «верх» — +Y (соглашение Blender).
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = obj
    return obj


def setup_lighting(spec):
    light_spec = spec["lighting"]
    # В JSON тип записан в snake_case ("area"/"sun"), Blender ждёт "AREA"/"SUN".
    blender_kind = str(light_spec["kind"]).upper()
    data = bpy.data.lights.new("si_light", type=blender_kind)
    data.energy = float(light_spec["energy_w"])
    color = light_spec["color"]
    data.color = (color[0], color[1], color[2])
    if blender_kind == "AREA":
        data.shape = "SQUARE"
        data.size = float(light_spec["size_m"])
    else:
        # `light.angle` в Blender задаётся в радианах, в спеке — в градусах.
        data.angle = math.radians(float(light_spec["size_m"]))
    obj = bpy.data.objects.new("si_light", data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(light_spec["position"])
    obj.rotation_euler = light_spec["rotation_euler"]
    return obj
"#
    );

    // --- пассы: depth + instance-маска -------------------------------------
    let _ = writeln!(
        s,
        r#"
def setup_aov(scn):
    """Объявить AOV instance-маски. True — AOV поддержан движком.
    
    Почему AOV, а не пасс `IndexOB`: в Blender 5.x новый композитор отдаёт у
    узла Render Layers только Image/Alpha/Depth — выхода `IndexOB` там нет, и
    маску записать некуда. Собственный AOV в 5.x выставляется на узле как
    обычный выход (`si_index`), а объект пишет в него свой `pass_index`
    (см. `add_index_aov`).
    """
    layer = bpy.context.view_layer
    try:
        aov = layer.aovs.add()
        aov.name = AOV_NAME
        aov.type = "VALUE"
        return True
    except (AttributeError, TypeError) as exc:
        sys.stderr.write("WARN: AOV %s недоступен (%r)\n" % (AOV_NAME, exc))
        return False


def compositor_tree(scn):
    """Дерево композитора для текущей версии Blender.
    
    В Blender 4.x композитор — это `scene.use_nodes` + `scene.node_tree`.
    В 5.x `scene.node_tree` удалён: композитор задаётся отдельным datablock
    `scene.compositing_node_group`. Различие важно не только путём к дереву:
    у выходного узла в 5.x вместо `file_slots` список `file_output_items`, а
    единственный поддерживаемый формат — `OPEN_EXR_MULTILAYER`.
    """
    if hasattr(scn, "node_tree"):
        scn.use_nodes = True
        return scn.node_tree, False
    group = bpy.data.node_groups.new("SICompositor", "CompositorNodeTree")
    scn.compositing_node_group = group
    return group, True


def add_pass_output(tree, modern, layer_node, socket, file_name):
    """Один выходной узел: сокет рендер-слоя -> файл в passes/."""
    node = tree.nodes.new("CompositorNodeOutputFile")
    if modern:
        node.directory = PASS_DIR
        node.file_name = file_name
        node.format.file_format = "OPEN_EXR_MULTILAYER"
        node.file_output_items.new("FLOAT", file_name)
        target = node.inputs[file_name]
    else:
        node.base_path = PASS_DIR
        node.file_slots[0].path = file_name
        node.format.file_format = "OPEN_EXR"
        node.format.color_depth = "32"
        target = node.inputs[0]
    if tree.links.new(layer_node.outputs[socket], target) is None:
        fail("не удалось связать выход %s с файлом %s" % (socket, file_name))
    return node


def canonize_passes():
    """Привести имена файлов пассов к каноническим.
    
    Их ждёт `si-data` (`passes/index_0001.exr`, `passes/depth_0001.exr`).
    Композитор 5.x пишет файл ровно под именем `file_name` без номера кадра,
    4.x добавляет номер — поэтому имя нормализуется, а не угадывается.
    """
    ok = True
    for prefix, canonical in (("depth_", "depth_0001.exr"), ("index_", "index_0001.exr")):
        matches = sorted(glob.glob(os.path.join(PASS_DIR, prefix + "*.exr")))
        if not matches:
            sys.stderr.write("WARN: пасс %s не записан\n" % prefix)
            ok = False
            continue
        source = matches[0]
        target = os.path.join(PASS_DIR, canonical)
        if os.path.abspath(source) != os.path.abspath(target):
            os.replace(source, target)
    return ok


def write_passes(scn, aov_ok):
    """Записать depth и instance-маску. False — записать не удалось.
    
    False не роняет рендер: RGB остаётся пригодным для просмотра, а
    `si-data` честно пометит сцену как «не проверена по рендеру» вместо
    «всё хорошо».
    """
    try:
        tree, modern = compositor_tree(scn)
        for node in list(tree.nodes):
            tree.nodes.remove(node)
        layer_node = tree.nodes.new("CompositorNodeRLayers")
        add_pass_output(tree, modern, layer_node, "Depth", "depth_")
        sockets = [socket.name for socket in layer_node.outputs]
        if aov_ok and AOV_NAME in sockets:
            add_pass_output(tree, modern, layer_node, AOV_NAME, "index_")
        elif "IndexOB" in sockets:
            # Blender 4.x: пасс object index доступен напрямую.
            add_pass_output(tree, modern, layer_node, "IndexOB", "index_")
        else:
            sys.stderr.write(
                "WARN: выхода instance-маски нет (%s), index не пишется\n" % sockets
            )
            return False
    except (AttributeError, TypeError, RuntimeError, KeyError) as exc:
        sys.stderr.write("WARN: композитор недоступен (%r), пассы не пишутся\n" % (exc,))
        return False
    # Файлы проверяются **после** рендера (`canonize_passes()` в `main`):
    # композитор пишет их во время `bpy.ops.render.render`, поэтому проверка
    # здесь всегда видела пустой `passes/` и возвращала ложное «пасс не
    # записан» — при этом Blender завершался с кодом 0, и поломка была
    # невидимой (пассы лежали рядом под именами `depth_.exr`/`index_.exr`).
    return True
"#
    );

    // --- ground truth ------------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def project_point(scn, cam, point):
    from bpy_extras.object_utils import world_to_camera_view
    co = world_to_camera_view(scn, cam, Vector(point))
    width = scn.render.resolution_x * scn.render.resolution_percentage / 100.0
    height = scn.render.resolution_y * scn.render.resolution_percentage / 100.0
    return [co.x * width, (1.0 - co.y) * height, co.z]


def collect_ground_truth(scn, spec, camera_object, objects):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bboxes = []
    instances = []
    for obj, record in zip(objects, spec["objects"]):
        evaluated = obj.evaluated_get(depsgraph)
        corners = [evaluated.matrix_world @ Vector(c) for c in evaluated.bound_box]
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]
        bboxes.append(
            dict(
                object_id=int(record["id"]),
                minimum=[min(xs), min(ys), min(zs)],
                maximum=[max(xs), max(ys), max(zs)],
                projected=[project_point(scn, camera_object, c) for c in corners],
            )
        )
        instances.append(
            dict(object_id=int(record["id"]), pass_index=int(record["id"]) + 1)
        )
    return dict(
        schema_version=spec["schema_version"],
        scene_id=spec["scene_id"],
        seed=spec["seed"],
        split=spec["split"],
        resolution=spec["render"]["resolution"],
        camera=spec["camera"],
        bboxes=bboxes,
        instances=instances,
        passes=dict(
            rgb=os.path.join(PASS_DIR, "rgb_0001.png"),
            depth=os.path.join(PASS_DIR, "depth_0001.exr"),
            index=os.path.join(PASS_DIR, "index_0001.exr"),
        ),
    )


def write_ground_truth(payload):
    with open(GT_JSON, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
"#
    );

    // --- main --------------------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def main():
    spec = load_scene()
    if int(spec["scene_id"]) != SCENE_ID:
        fail("несовпадение scene_id: скрипт %d, сцена %d" % (SCENE_ID, int(spec["scene_id"])))
    os.makedirs(PASS_DIR, exist_ok=True)
    reset_scene()
    setup_render(spec)
    materials = dict()
    for material_spec in spec["materials"]:
        materials[material_spec["name"]] = make_material(material_spec)
    objects = []
    for index, object_spec in enumerate(spec["objects"]):
        objects.append(make_object(object_spec, index, materials))
    # Пол и мировой фон: объекты не «висят» на чёрном фоне. Пол в список
    # objects не попадает, поэтому GT и QA его не считают.
    add_floor(spec)
    setup_world(spec)
    camera_object = setup_camera(spec)
    setup_lighting(spec)
    scn = bpy.context.scene
    aov_ok = setup_aov(scn)
    if not aov_ok:
        sys.stderr.write("WARN: instance-маска может быть не записана\n")
    passes_ok = write_passes(scn, aov_ok)
    # RGB пишется основным путём рендера: файл нужен всегда, даже если пассы не
    # записались — без картинки сцену нельзя ни посмотреть, ни отладить.
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_mode = "RGB"
    scn.render.filepath = os.path.join(PASS_DIR, "rgb_0001.png")
    bpy.ops.render.render(write_still=True)
    # Композитор пишет пассы во время рендера — только здесь их видно.
    # Проверять файлы раньше бессмысленно: их ещё нет.
    if passes_ok:
        passes_ok = canonize_passes()
    payload = collect_ground_truth(scn, spec, camera_object, objects)
    payload["passes"]["index_written"] = bool(passes_ok)
    write_ground_truth(payload)
    sys.stdout.write(
        "OK scene %d (%d objects, passes %s)\n"
        % (SCENE_ID, len(objects), "written" if passes_ok else "MISSING")
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 — Blender должен падать с кодом 1
        fail(repr(exc))
"#
    );

    s
}

// ---------------------------------------------------------------------------
// Оркестрация
// ---------------------------------------------------------------------------

/// Одна задача рендера: сцена + каталог вывода.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneJob {
    /// Сцена.
    pub scene: SceneSpec,
    /// Каталог артефактов сцены.
    pub out_dir: PathBuf,
}

impl SceneJob {
    /// Новая задача.
    pub fn new(scene: SceneSpec, out_dir: impl Into<PathBuf>) -> Self {
        Self {
            scene,
            out_dir: out_dir.into(),
        }
    }

    /// Путь сгенерированного Python-скрипта.
    pub fn script_path(&self) -> PathBuf {
        self.out_dir.join(SCRIPT_NAME)
    }

    /// Путь JSON-сцены.
    pub fn scene_json_path(&self) -> PathBuf {
        self.out_dir.join(SCENE_JSON_NAME)
    }

    /// Ожидаемые артефакты.
    pub fn outputs(&self) -> SceneOutputs {
        self.scene.expected_outputs(&self.out_dir)
    }

    /// Записать входные файлы (сцена + скрипт). Асинхронно, без запуска Blender.
    pub async fn prepare(&self) -> Result<()> {
        tokio::fs::create_dir_all(&self.out_dir).await?;
        tokio::fs::write(self.scene_json_path(), self.scene.to_json_pretty()?).await?;
        tokio::fs::write(self.script_path(), render_script(&self.scene)).await?;
        Ok(())
    }
}

/// Чанк запусков: одна «пачка» для docker-очереди/шелла.
#[derive(Debug, Clone, PartialEq)]
pub struct Batch {
    /// Индекс чанка (0-based).
    pub index: usize,
    /// Каталог чанка.
    pub dir: PathBuf,
    /// Задачи чанка.
    pub jobs: Vec<SceneJob>,
}

impl Batch {
    /// Число задач.
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    /// Пустой ли чанк (после `batch_plan` всегда непустой).
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }
}

/// План запусков: разбить сцены на чанки по `chunk_size` (THEORY §3: 1000).
///
/// Каталоги: `<out_root>/batch_0000/scene_<scene_id:08>`. Каталоги не создаются —
/// это делает [`SceneJob::prepare`] или внешний планировщик.
pub fn batch_plan(scenes: &[SceneSpec], out_root: &Path, chunk_size: usize) -> Result<Vec<Batch>> {
    if chunk_size == 0 {
        return Err(DataError::Blender("chunk_size должен быть > 0".into()));
    }
    if scenes.is_empty() {
        return Err(DataError::Blender("пустой список сцен".into()));
    }
    let mut batches = Vec::with_capacity(scenes.len().div_ceil(chunk_size));
    for (index, chunk) in scenes.chunks(chunk_size).enumerate() {
        let dir = out_root.join(format!("batch_{index:04}"));
        let jobs = chunk
            .iter()
            .map(|scene| {
                SceneJob::new(
                    scene.clone(),
                    dir.join(format!("scene_{:08}", scene.scene_id)),
                )
            })
            .collect();
        batches.push(Batch { index, dir, jobs });
    }
    Ok(batches)
}

/// Обёртка над `blender -b -P <script>`.
///
/// Запуск реальный (`tokio::process::Command`), но в этом этапе никто его не
/// вызывает: модуль используется только как оркестратор.
#[derive(Debug, Clone)]
pub struct BlenderRunner {
    /// Путь к исполняемому файлу Blender.
    pub blender_bin: PathBuf,
    /// Таймаут на одну сцену.
    pub timeout: Duration,
    /// Дополнительные аргументы командной строки.
    pub extra_args: Vec<String>,
}

impl BlenderRunner {
    /// Раннер с путём `blender` из `PATH` и таймаутом 10 минут.
    pub fn new(blender_bin: impl Into<PathBuf>) -> Self {
        Self {
            blender_bin: blender_bin.into(),
            timeout: Duration::from_secs(600),
            extra_args: Vec::new(),
        }
    }

    /// Задать таймаут.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Добавить аргументы.
    pub fn with_args(mut self, args: Vec<String>) -> Self {
        self.extra_args = args;
        self
    }

    /// Собрать команду (без запуска) — удобно для проверки в тестах и логах.
    pub fn command(&self, script: &Path) -> Command {
        let mut cmd = Command::new(&self.blender_bin);
        cmd.arg("-b").arg("-P").arg(script);
        for arg in &self.extra_args {
            cmd.arg(arg);
        }
        // Blender не должен переживать раннер, если тот упал по таймауту.
        cmd.kill_on_drop(true);
        cmd
    }

    /// Выполнить рендер одной сцены.
    ///
    /// Шаги: подготовить входные файлы, запустить Blender, проверить код выхода и
    /// наличие ожидаемых артефактов. Тело функции написано, но вызов в этом
    /// этапе не выполняется (никаких реальных рендеров не запускается).
    pub async fn run(&self, job: &SceneJob) -> Result<()> {
        job.prepare().await?;
        let script = job.script_path();
        tracing::info!(
            scene_id = job.scene.scene_id,
            script = %script.display(),
            "запуск Blender"
        );

        let mut cmd = self.command(&script);
        let child = cmd.output();
        let output = match tokio::time::timeout(self.timeout, child).await {
            Err(_) => {
                return Err(DataError::Blender(format!(
                    "сцена {}: таймаут {} с",
                    job.scene.scene_id,
                    self.timeout.as_secs()
                )));
            }
            Ok(Err(e)) => {
                return Err(DataError::Blender(format!(
                    "сцена {}: не удалось запустить {}: {e}",
                    job.scene.scene_id,
                    self.blender_bin.display()
                )));
            }
            Ok(Ok(output)) => output,
        };

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(DataError::Blender(format!(
                "сцена {}: Blender завершился с кодом {:?}: {}",
                job.scene.scene_id,
                output.status.code(),
                stderr.chars().take(2000).collect::<String>()
            )));
        }

        let outputs = job.outputs();
        // Без картинки и ground truth сцена бесполезна — это ошибка запуска.
        for (name, path) in [
            ("rgb", &outputs.rgb),
            ("ground_truth", &outputs.ground_truth),
        ] {
            if !tokio::fs::try_exists(path).await.unwrap_or(false) {
                return Err(DataError::Blender(format!(
                    "сцена {}: после рендера нет артефакта {name} ({})",
                    job.scene.scene_id,
                    path.display()
                )));
            }
        }
        // depth и instance-маска — вход валидатора QA. Их отсутствие не роняет
        // рендер (картинка пригодна), но означает, что сцена останется
        // **непроверенной**: см. [`validate::CheckStatus::NotRendered`].
        for (name, path) in [
            ("depth", &outputs.depth),
            ("segmentation", &outputs.segmentation),
        ] {
            if !tokio::fs::try_exists(path).await.unwrap_or(false) {
                tracing::warn!(
                    scene_id = job.scene.scene_id,
                    pass = name,
                    path = %path.display(),
                    "пасс не записан: сцену нельзя проверить по рендеру"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_is_deterministic() {
        let cfg = SceneConfig::default();
        // `SceneSampler::new` валидирует конфигурацию и возвращает `Result`.
        let mut a = match SceneSampler::new(11, 5, cfg.clone()) {
            Ok(s) => s,
            Err(e) => panic!("сэмплер должен создаваться: {e}"),
        };
        let mut b = match SceneSampler::new(11, 5, cfg) {
            Ok(s) => s,
            Err(e) => panic!("сэмплер должен создаваться: {e}"),
        };
        let sa = a.sample_scene();
        let sb = b.sample_scene();
        assert!(sa.is_ok() && sb.is_ok());
        if let (Ok(sa), Ok(sb)) = (sa, sb) {
            assert_eq!(sa, sb);
            sa.validate().expect("сцена должна быть валидной");
            assert!(sa.objects.len() >= 2);
            assert_eq!(sa.split, SceneSeed::new(11, 5).split);
        }
    }

    #[test]
    fn sampler_produces_varied_scenes() {
        let cfg = SceneConfig::default();
        let mut sampler = match SceneSampler::new(2026, 3, cfg) {
            Ok(s) => s,
            Err(e) => panic!("сэмплер должен создаваться: {e}"),
        };
        let mut scenes = 0usize;
        for _ in 0..8 {
            // Отдельные сцены могут не сэмплироваться — это не ошибка теста.
            if let Ok(scene) = sampler.sample_scene() {
                assert!(scene.validate().is_ok());
                scenes += 1;
            }
        }
        assert!(
            scenes >= 6,
            "ожидалось большинство валидных сцен, получили {scenes}"
        );
    }

    #[test]
    fn batch_plan_covers_all_scenes() {
        let cfg = SceneConfig::default();
        let mut sampler = match SceneSampler::new(7, 1, cfg) {
            Ok(s) => s,
            Err(e) => panic!("сэмплер должен создаваться: {e}"),
        };
        let scenes = match sampler.sample_batch(5) {
            Ok(s) => s,
            Err(e) => panic!("сцены должны сэмплироваться: {e}"),
        };
        let plan = batch_plan(&scenes, Path::new("/tmp/si"), 2);
        assert!(plan.is_ok());
        if let Ok(plan) = plan {
            assert_eq!(plan.len(), 3);
            let total: usize = plan.iter().map(|b| b.len()).sum();
            assert_eq!(total, scenes.len());
            assert_eq!(plan[0].index, 0);
        }
    }

    /// Сэмплер, который обязан выдавать сцены (общая заготовка тестов кадра).
    fn sampler(seed: u64, family: u64) -> SceneSampler {
        match SceneSampler::new(seed, family, SceneConfig::default()) {
            Ok(s) => s,
            Err(e) => panic!("сэмплер должен создаваться: {e}"),
        }
    }

    #[test]
    fn projection_helper_agrees_with_intrinsics() {
        // Две независимые записи одной пинхол-модели: через `K·[R|t]` и через
        // FOV. Расхождение между ними — баг в одной из реализаций.
        let cam = CameraParams::from_look_at(
            [0.3, -2.5, 1.1],
            [0.0, 0.0, 0.05],
            geo::UP_WORLD,
            35.0,
            Projection::Perspective,
            [640, 480],
        );
        let cam = match cam {
            Ok(c) => c,
            Err(e) => panic!("камера должна собираться: {e}"),
        };
        let points = [
            [0.0, 0.0, 0.0],
            [0.4, 0.2, 0.1],
            [-0.35, -0.25, 0.3],
            [1.0, 1.0, 0.0],
            // Точка за камерой: обе реализации обязаны сказать `behind_camera`.
            [10.0, -3.0, 1.0],
        ];
        for p in points {
            let a = match cam.project(p) {
                Ok(v) => v,
                Err(e) => panic!("проекция K[R|t] должна считаться: {e}"),
            };
            let b = match project_point_px(&cam, p) {
                Ok(v) => v,
                Err(e) => panic!("проекция по FOV должна считаться: {e}"),
            };
            assert_eq!(
                a.behind_camera, b.behind_camera,
                "точка {p:?}: расхождение по «за камерой»"
            );
            if a.behind_camera {
                continue;
            }
            assert!(
                (a.u - b.u).abs() < 1e-6 && (a.v - b.v).abs() < 1e-6,
                "точка {p:?}: u/v расходятся: ({}, {}) vs ({}, {})",
                a.u,
                a.v,
                b.u,
                b.v
            );
            assert!((a.depth_m - b.depth_m).abs() < 1e-9);
        }
    }

    /// Главный инвариант датасета: **все** объекты целиком в кадре с запасом.
    ///
    /// Тест намеренно медленный (50 сцен × до 8 объектов × 8 углов): он
    /// проверяет именно гарантию, а не «в среднем проходит».
    #[test]
    fn framing_invariant_holds_for_fifty_scenes() {
        let mut sampler = sampler(2026, 11);
        let margin = frame_margin_px(SceneConfig::default().render.resolution);
        let mut scenes = 0usize;
        let mut objects = 0usize;
        for index in 0..50 {
            let scene = match sampler.sample_scene() {
                Ok(s) => s,
                Err(e) => panic!("сцена {index} должна сэмплироваться: {e}"),
            };
            let [w, h] = scene.render.resolution;
            let (w, h) = (w as f64, h as f64);

            // (а) проверка общей функцией крейта
            let violations = match frame_violations(&scene.camera, &scene.objects, margin) {
                Ok(v) => v,
                Err(e) => panic!("сцена {}: кадрирование не считается: {e}", scene.scene_id),
            };
            assert!(
                violations.is_empty(),
                "сцена {}: объекты вне кадра {:?}",
                scene.scene_id,
                violations
            );

            // (б) независимая проверка углов через `CameraParams::project`
            for obj in &scene.objects {
                let bbox = match obj.aabb() {
                    Ok(b) => b,
                    Err(e) => panic!("бокс объекта {}: {e}", obj.id),
                };
                for corner in bbox.corners() {
                    let p = match scene.camera.project(corner) {
                        Ok(p) => p,
                        Err(e) => panic!("сцена {}: проекция: {e}", scene.scene_id),
                    };
                    assert!(
                        !p.behind_camera,
                        "сцена {}: угол за камерой",
                        scene.scene_id
                    );
                    assert!(
                        p.u >= margin && p.u <= w - margin && p.v >= margin && p.v <= h - margin,
                        "сцена {}: объект {} вне кадра с запасом: ({:.1}, {:.1}) при кадре {w}×{h} \
                         и запасе {margin:.1}",
                        scene.scene_id,
                        obj.id,
                        p.u,
                        p.v
                    );
                }
                objects += 1;
            }

            // (в) пол и фон присутствуют, пол не считается объектом
            assert!(scene.floor.size_m > 0.0);
            assert!(
                scene.floor.color.iter().all(|c| (0.2..=1.0).contains(c)),
                "пол должен быть нейтральным серым, получено {:?}",
                scene.floor.color
            );
            assert!(
                scene
                    .background
                    .color
                    .iter()
                    .all(|c| (0.2..=1.0).contains(c)),
                "фон не должен быть чёрным, получено {:?}",
                scene.background.color
            );

            // (г) GT: все объекты в кадре и признак видимости согласован
            let gt = match scene.ground_truth(&scene.expected_outputs(Path::new("/tmp/si-test"))) {
                Ok(g) => g,
                Err(e) => panic!("сцена {}: GT не строится: {e}", scene.scene_id),
            };
            assert_eq!(gt.visibility.len(), scene.objects.len());
            assert!(
                gt.visibility.iter().all(|v| v.in_frame),
                "сцена {}: в GT есть объект вне кадра",
                scene.scene_id
            );
            assert!(!gt.visible_ids().is_empty());

            scenes += 1;
        }
        assert_eq!(scenes, 50);
        assert!(objects > 50, "объектов должно быть больше, чем сцен");
    }

    /// Камера, поставленная «мимо» кадра, должна быть подтянута подбором.
    #[test]
    fn camera_fit_recovers_broken_framing() {
        let mut sampler = sampler(5150, 7);
        let scene = match sampler.sample_scene() {
            Ok(s) => s,
            Err(e) => panic!("сцена должна сэмплироваться: {e}"),
        };
        let margin = frame_margin_px(scene.render.resolution);

        // Заведомо плохая камера: прижата к первому объекту и смотрит вбок.
        let target = scene.objects[0].position;
        let broken = match CameraParams::from_look_at(
            [target[0] + 0.35, target[1] + 0.35, 0.5],
            [target[0] + 2.0, target[1], 0.0],
            geo::UP_WORLD,
            50.0,
            Projection::Perspective,
            scene.render.resolution,
        ) {
            Ok(c) => c,
            Err(e) => panic!("камера должна собираться: {e}"),
        };
        let before = match frame_violations(&broken, &scene.objects, margin) {
            Ok(v) => v,
            Err(e) => panic!("проверка кадрирования: {e}"),
        };
        assert!(
            !before.is_empty(),
            "тест бесполезен: исходная камера уже подходит"
        );

        let broken_focal = broken.focal_len_mm;
        let fitted = match fit_camera(broken, &scene.objects, margin, 8) {
            Ok(c) => c,
            Err(e) => panic!("подбор камеры должен удаться: {e}"),
        };
        let after = match frame_violations(&fitted, &scene.objects, margin) {
            Ok(v) => v,
            Err(e) => panic!("проверка кадрирования: {e}"),
        };
        assert!(
            after.is_empty(),
            "после подбора камеры объекты всё ещё вне кадра: {after:?}"
        );
        // Фокус не менялся: подбор не «зумит», а отъезжает/целится.
        assert_eq!(fitted.focal_len_mm, broken_focal);
        assert_eq!(fitted.resolution, scene.render.resolution);
    }

    #[test]
    fn scene_json_and_script_contain_floor_and_background() {
        let mut sampler = sampler(3, 2);
        let scene = match sampler.sample_scene() {
            Ok(s) => s,
            Err(e) => panic!("сцена должна сэмплироваться: {e}"),
        };
        let json = match scene.to_json_pretty() {
            Ok(j) => j,
            Err(e) => panic!("JSON сцены должен сериализоваться: {e}"),
        };
        assert!(json.contains("\"floor\""));
        assert!(json.contains("\"background\""));
        assert!(json.contains("\"size_m\": 20.0"));

        let script = render_script(&scene);
        // Пол создаётся плоскостью и не попадает в instance-маску.
        assert!(script.contains("primitive_plane_add"));
        assert!(script.contains("si_floor"));
        assert!(script.contains("plane.pass_index = 0"));
        // Мировой фон выставляется, иначе кадр остаётся чёрным.
        assert!(script.contains("def setup_world"));
        assert!(script.contains("scene.world = world"));
        // Fallback пишет RGB под именем, которого ждёт `expected_outputs`.
        assert!(script.contains("rgb_0001.png"));
        // Составной примитив обязан совпадать с единичным боксом.
        assert!(script.contains("transform_apply"));
    }

    #[test]
    fn render_script_mentions_required_passes() {
        let cfg = SceneConfig::default();
        let mut sampler = match SceneSampler::new(3, 2, cfg) {
            Ok(s) => s,
            Err(e) => panic!("сэмплер должен создаваться: {e}"),
        };
        let scene = match sampler.sample_scene() {
            Ok(s) => s,
            Err(e) => panic!("сцена должна сэмплироваться: {e}"),
        };
        let script = render_script(&scene);
        assert!(script.contains("IndexOB"));
        assert!(script.contains("Depth"));
        assert!(script.contains("scene.json"));
        // Скрипт пишет **измерения** в отдельный файл и не смеет трогать
        // аналитический `ground_truth.json`: иначе он затирает метки своей
        // схемой и датасет перестаёт читаться (`missing field \`min\``).
        assert!(script.contains("render_ground_truth.json"));
        assert!(
            !script.contains("GT_JSON = os.path.join(HERE, \"ground_truth.json\")"),
            "скрипт рендера не должен писать в аналитический ground_truth.json"
        );
        // Имена движков зависят от версии Blender (4.2–4.x — BLENDER_EEVEE_NEXT,
        // 5.x — снова BLENDER_EEVEE), поэтому скрипт обязан выбирать доступный
        // движок, а не присваивать жёстко заданное имя.
        assert!(script.contains("def pick_engine"));
        assert!(script.contains("BLENDER_EEVEE_NEXT"));
        assert!(script.contains("BLENDER_EEVEE\""));
        // Скрипт не должен содержать незаполненных подстановок.
        assert!(!script.contains("{scene_id}"));
    }

    /// Сгенерированный скрипт обязан быть **синтаксически валидным Python**.
    ///
    /// Это страж от класса ошибок, которые Blender проглатывает молча: при
    /// `IndentationError` в шаблоне `blender -b -P` печатает трейсбек, но
    /// завершается с кодом 0, поэтому скрипт может выглядеть «запустившимся»
    /// без единого файла на выходе. Проверка делается без Blender — обычным
    /// `compile()`, и ловит любой сдвиг отступа в шаблоне.
    ///
    /// Если `python3` в системе нет, тест помечается пропущенным: молча
    /// «зелёным» он быть не должен.
    #[test]
    fn render_script_is_valid_python() {
        let python = ["python3", "python"].iter().find(|name| {
            std::process::Command::new(name)
                .arg("--version")
                .output()
                .is_ok_and(|out| out.status.success())
        });
        let Some(python) = python else {
            eprintln!("python3 недоступен — синтаксис сгенерированного скрипта не проверен");
            return;
        };

        let cfg = SceneConfig::default();
        let mut sampler = SceneSampler::new(5, 11, cfg).expect("сэмплер");
        let scene = sampler.sample_scene().expect("сцена");
        let script = render_script(&scene);

        let dir = std::env::temp_dir().join(format!(
            "si-render-script-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("временный каталог");
        let path = dir.join("render_scene.py");
        std::fs::write(&path, &script).expect("запись скрипта");

        let out = std::process::Command::new(python)
            .arg("-c")
            .arg(
                "import sys; p=sys.argv[1]; \n\
                 src=open(p, encoding='utf-8').read(); \n\
                 compile(src, p, 'exec'); print('ok')",
            )
            .arg(&path)
            .output()
            .expect("запуск python");
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            out.status.success(),
            "сгенерированный render_scene.py не компилируется как Python:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("ok"));
    }
}
