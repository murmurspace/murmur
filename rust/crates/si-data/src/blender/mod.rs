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
    CameraParams, MaterialSpec, ObjectRecord, Projection, SCHEMA_VERSION, SceneGroundTruth,
    SceneSeed, Split,
};

/// Канал [`derive_seed`] для потоков сцен.
const SCENE_SEED_CHANNEL: u64 = 0x5CE7_E000_0000_0001;

/// Размер чанка запусков по умолчанию (THEORY §3: очередь чанками по 1000).
pub const DEFAULT_CHUNK_SIZE: usize = 1000;

/// Имя файла сцены, который читает сгенерированный Python-скрипт.
pub const SCENE_JSON_NAME: &str = "scene.json";

/// Имя файла ground truth, который пишет Python-скрипт.
pub const GROUND_TRUTH_JSON_NAME: &str = "ground_truth.json";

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
/// диапазон. [ГИПОТЕЗА] Значения не выведены из литературы, а выбраны для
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
    /// Запас по краям кадра при проверке «все объекты в кадре» (пиксели).
    pub frame_margin_px: f64,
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
            frame_margin_px: 4.0,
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
        if !(self.min_gap_m >= 0.0) {
            return Err(DataError::InvalidScene("min_gap_m должен быть >= 0".into()));
        }
        self.render.validate()?;
        Ok(())
    }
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
    /// Настройки рендера.
    pub render: RenderSettings,
    /// Целевая сложность 1..5 (число объектов, окклюзии, дальность).
    pub difficulty: u8,
    /// Пары `(ближний, дальний)`, для которых построена окклюзия.
    #[serde(default)]
    pub occlusion_pairs: Vec<(u32, u32)>,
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
            if let Some(m) = &obj.material {
                if !self.materials.iter().any(|spec| &spec.name == m) {
                    return Err(DataError::InvalidScene(format!(
                        "сцена {}: объект {} ссылается на отсутствующий материал {m}",
                        self.scene_id, obj.id
                    )));
                }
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

        // 3) все объекты в кадре целиком
        for (obj, b) in self.objects.iter().zip(boxes.iter()) {
            for corner in b.corners() {
                if !self.camera.in_frustum(corner, self.render_frame_margin())? {
                    return Err(DataError::InvalidScene(format!(
                        "сцена {}: угол объекта {} вне кадра (проверьте FOV/дистанцию)",
                        self.scene_id, obj.id
                    )));
                }
            }
            let _ = obj;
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

    fn render_frame_margin(&self) -> f64 {
        // Запас по краям — доля от короткой стороны кадра (не меньше 1 px).
        let short = self.render.resolution[0].min(self.render.resolution[1]) as f64;
        (short * 0.01).max(1.0)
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
    /// Инвариант: `bboxes` покрывают все `instance_ids` (проверяется
    /// `SceneGroundTruth::validate`).
    pub fn ground_truth(&self, outputs: &SceneOutputs) -> Result<SceneGroundTruth> {
        let mut bboxes = Vec::with_capacity(self.objects.len());
        let mut instance_ids = Vec::with_capacity(self.objects.len());
        for o in &self.objects {
            bboxes.push(o.aabb()?);
            instance_ids.push(o.id);
        }
        let gt = SceneGroundTruth {
            scene_id: self.scene_id,
            rgb_path: outputs.rgb.display().to_string(),
            depth_path: outputs.depth.display().to_string(),
            seg_path: outputs.segmentation.display().to_string(),
            bboxes,
            instance_ids,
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
    /// Ground truth в JSON (пишет Python-скрипт).
    pub ground_truth: PathBuf,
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

        let camera = self.build_camera(&objects)?;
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
        "\nimport json\nimport math\nimport os\nimport sys\n\nimport bpy\nfrom mathutils import Vector"
    );
    let _ = writeln!(
        s,
        "\nHERE = os.path.dirname(os.path.abspath(__file__))\n\
         SCENE_JSON = os.path.join(HERE, {:?})\n\
         PASS_DIR = os.path.join(HERE, \"passes\")\n\
         GT_JSON = os.path.join(HERE, {:?})\n\
         SCENE_ID = {}\n\
         SEED = {}",
        SCENE_JSON_NAME, GROUND_TRUTH_JSON_NAME, scene.scene_id, scene.seed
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
def setup_render(spec):
    scn = bpy.context.scene
    render = spec["render"]
    scn.render.engine = render["engine"]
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
    return mat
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
        # Составной объект: нижний куб 1×1×0.5 и верхний куб 0.5³, слитые в один.
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.25))
        lower = bpy.context.object
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 0.25))
        upper = bpy.context.object
        upper.select_set(True)
        lower.select_set(True)
        bpy.context.view_layer.objects.active = lower
        bpy.ops.object.join()
    else:
        fail("неизвестный примитив: %s" % kind)
    return bpy.context.object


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

    // --- композитор --------------------------------------------------------
    let _ = writeln!(
        s,
        r#"
def setup_compositor():
    scn = bpy.context.scene
    scn.use_nodes = True
    tree = scn.node_tree
    for node in list(tree.nodes):
        tree.nodes.remove(node)
    layer = tree.nodes.new("CompositorNodeRLayers")

    def output(name, socket, file_format):
        node = tree.nodes.new("CompositorNodeOutputFile")
        node.base_path = PASS_DIR
        node.file_slots[0].path = name
        node.format.file_format = file_format
        if file_format == "OPEN_EXR":
            node.format.color_depth = "32"
        ans = tree.links.new(layer.outputs[socket], node.inputs[0])
        if ans is None:
            fail("не удалось связать выход %s с файлом %s" % (socket, name))
        return node

    output("rgb_", "Image", "PNG")
    output("depth_", "Depth", "OPEN_EXR")
    output("index_", "IndexOB", "OPEN_EXR")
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
    camera_object = setup_camera(spec)
    setup_lighting(spec)
    setup_compositor()
    scn = bpy.context.scene
    bpy.ops.render.render(write_still=False)
    payload = collect_ground_truth(scn, spec, camera_object, objects)
    write_ground_truth(payload)
    sys.stdout.write("OK scene %d (%d objects)\n" % (SCENE_ID, len(objects)))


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
        for (name, path) in [
            ("rgb", &outputs.rgb),
            ("depth", &outputs.depth),
            ("segmentation", &outputs.segmentation),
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
            match sampler.sample_scene() {
                Ok(scene) => {
                    assert!(scene.validate().is_ok());
                    scenes += 1;
                }
                Err(_) => {}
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
        assert!(script.contains("ground_truth.json"));
        assert!(script.contains("BLENDER_EEVEE_NEXT") || script.contains("engine"));
        // Скрипт не должен содержать незаполненных подстановок.
        assert!(!script.contains("{scene_id}"));
    }
}
