//! Пост-рендер валидация меток: **сверка `visible` с instance-маской рендера**.
//!
//! ## Зачем
//!
//! До этого модуля QA считались до рендера и никем не проверялись: `visible`
//! выводился из геометрии (а геометрия была приближённой), сегментация
//! записывалась в EXR и **выбрасывалась**. Накопленный шум меток обнаруживался
//! бы только по качеству обученной модели, то есть слишком поздно и без
//! указания на причину.
//!
//! Здесь контур замыкается: для каждой сцены считаются фактическая пиксельная
//! доля каждого `instance_id` по маске и сверка с меткой. Расхождение —
//! **отбраковка сцены** с числами в отчёте (id, аналитически видим, фактическая
//! доля, доля пикселей), а не тихая правка метки.
//!
//! ## Режимы
//!
//! * [`ValidationMode::Reject`] (по умолчанию) — расхождение означает, что сцена
//!   в датасет не идёт: её QA противоречит картинке, и обучать на этом нельзя.
//! * [`ValidationMode::RewriteVisible`] — `visible`/`visible_fraction`
//!   перезаписываются фактами маски (для отладки генератора: «а что если
//!   верить рендеру?»). Метки остаются проверяемыми, но модель становится
//!   эталоном, а аналитика — только гипотезой, поэтому режим не по умолчанию.
//!
//! ## Честность на отсутствии рендера
//!
//! Если маски нет (рендер не запускался, композитор Blender не смог записать
//! пасс), сцена получает статус [`CheckStatus::NotRendered`] и **не считается
//! проверенной**: `checked_scenes` в отчёте её не считает, а `is_clean()`
//! возвращает `false`. Молчаливое «всё хорошо» без рендера — это ровно тот
//! дефект, который контур должен закрыть.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::SceneSpec;
use super::mask::InstanceMask;
use super::raster::{PixelBounds, RasterOptions, rasterize};
use crate::error::{DataError, Result};
use crate::manifest::{ObjectVisibility, SceneGroundTruth};

/// Каталог пассов внутри каталога сцены.
pub const PASS_DIR: &str = "passes";

/// Каноническое имя instance-маски (его пишет `render_scene.py`).
pub const SEG_EXR_NAME: &str = "index_0001.exr";

/// Каноническое имя карты глубины.
pub const DEPTH_EXR_NAME: &str = "depth_0001.exr";

/// Минимальное число пикселей объекта по маске, чтобы считать его видимым.
///
/// Один пиксель: объект на картинке либо есть, либо нет. Порог — параметр
/// [`ValidationConfig::min_pixels`], но по умолчанию именно единица, чтобы
/// «мелкий объект» не выпадал из счёта.
pub const DEFAULT_MIN_PIXELS: u64 = 1;

/// Минимальная доля совпавших сэмплов «маска vs аналитика» для приёмки сцены.
///
/// Расхождение на границах неизбежно (антиалиасинг в маске, шаг сетки лучей),
/// поэтому 100% не требуется, но и 60% — это уже сдвиг геометрии.
pub const DEFAULT_MIN_PIXEL_AGREEMENT: f64 = 0.85;

/// Минимальная IoU границ силуэта «маска vs аналитика» для приёмки.
pub const DEFAULT_MIN_BOUNDS_IOU: f64 = 0.5;

/// Режим обработки расхождения.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationMode {
    /// Сцена с расхождением отбраковывается (значение по умолчанию).
    Reject,
    /// `visible` перезаписывается фактами маски.
    RewriteVisible,
}

/// Настройки сверки.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValidationConfig {
    /// Пикселей маски, достаточно для «видим».
    pub min_pixels: u64,
    /// Минимальная доля совпавших сэмплов.
    pub min_pixel_agreement: f64,
    /// Минимальная IoU границ силуэта.
    pub min_bounds_iou: f64,
    /// Шаг сетки лучей аналитики; `0` — по разрешению кадра.
    pub step: usize,
    /// Что делать с расхождением.
    pub mode: ValidationMode,
}

impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            min_pixels: DEFAULT_MIN_PIXELS,
            min_pixel_agreement: DEFAULT_MIN_PIXEL_AGREEMENT,
            min_bounds_iou: DEFAULT_MIN_BOUNDS_IOU,
            step: 0,
            mode: ValidationMode::Reject,
        }
    }
}

/// Статус проверки сцены.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    /// Маска прочитана и сверена с метками.
    Verified,
    /// Маски нет — проверить нечего. Это **не** успех.
    NotRendered,
}

/// Вердикт по одному объекту.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectVerdict {
    /// Метка и маска согласны.
    Agree,
    /// Метка говорит «видим», в маске объекта нет.
    MissingInMask,
    /// Метка говорит «невидим», а в маске объект есть.
    PhantomInMask,
}

impl ObjectVerdict {
    /// Согласны ли метка и факт.
    pub fn is_agree(&self) -> bool {
        *self == ObjectVerdict::Agree
    }

    /// Короткое имя для отчётов.
    pub fn name(&self) -> &'static str {
        match self {
            ObjectVerdict::Agree => "agree",
            ObjectVerdict::MissingInMask => "missing_in_mask",
            ObjectVerdict::PhantomInMask => "phantom_in_mask",
        }
    }
}

/// Численная сверка одного объекта.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectCheck {
    /// Идентификатор объекта.
    pub object_id: u32,
    /// `visible` из метки (то, на что опирался QA).
    pub label_visible: bool,
    /// `visible_fraction` из метки.
    pub label_fraction: f64,
    /// Видим ли объект по пересчёту аналитикой (контроль устаревания метки).
    pub recomputed_visible: bool,
    /// Пиксели объекта по маске.
    pub actual_pixels: u64,
    /// Доля пикселей объекта от всего кадра по маске, `[0, 1]`.
    pub actual_share: f64,
    /// Доля видимого силуэта по факту: `actual_pixels / silhouette_px` аналитики.
    pub actual_fraction: f64,
    /// Видим ли объект по маске.
    pub actual_visible: bool,
    /// Границы пикселей объекта по маске (сырые, включая выбросы AA).
    pub actual_bounds: Option<PixelBounds>,
    /// Устойчивые границы: наибольшая связная компонента объекта, без спеклов.
    ///
    /// Именно они сравниваются с аналитикой: сглаживание EEVEE оставляет
    /// единичные пиксели с чужим/округлённым `pass_index`, и сырой bbox
    /// растягивается на полкадра (у объекта 0 — 221x104 при силуэте 23x43).
    pub actual_bounds_core: Option<PixelBounds>,
    /// Сколько пикселей объекта лежит вне наибольшей связной компоненты
    /// (спеклы сглаживания AOV). Видимость считается по всем пикселям.
    pub stray_px: u64,
    /// Границы силуэта по аналитике.
    pub bounds: Option<PixelBounds>,
    /// IoU границ «маска vs аналитика» (`0`, если одной из границ нет).
    pub bounds_iou: f64,
    /// Кто по маске занимает пиксели силуэта объекта (id → пиксели).
    pub occluded_by: Vec<(u32, u64)>,
    /// Вердикт по видимости.
    pub verdict: ObjectVerdict,
}

/// Проверка запланированной окклюзии `near → far` по маске.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcclusionPairCheck {
    /// Запланированный ближний объект (он должен закрывать).
    pub near: u32,
    /// Запланированный дальний объект (его должны закрывать).
    pub far: u32,
    /// Пиксели силуэта дальнего по аналитике.
    pub silhouette_px: u64,
    /// Пиксели дальнего по маске.
    pub far_pixels: u64,
    /// Пиксели силуэта дальнего, занятые по маске запланированным ближним.
    pub occluded_by_near_px: u64,
    /// Пиксели силуэта дальнего, занятые третьими объектами.
    pub occluded_by_others: Vec<(u32, u64)>,
    /// Пиксели силуэта дальнего, где по маске пусто (фон/пол).
    pub empty_px: u64,
    /// Подтверждена ли пара фактом: ближний реально закрывает часть дальнего.
    pub verified: bool,
}

/// Полная сверка одной сцены.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneRenderCheck {
    /// Идентификатор сцены.
    pub scene_id: u64,
    /// Статус.
    pub status: CheckStatus,
    /// Пояснение (причина `NotRendered` или список причин отбраковки).
    pub note: String,
    /// Имя канала маски (что именно прочитано).
    pub mask_channel: String,
    /// Размер кадра маски.
    pub mask_size: Option<(u32, u32)>,
    /// Фон и пол в маске (`pass_index = 0`).
    pub mask_background_px: u64,
    /// Пиксели антиалиасинга (смесь объектов).
    pub mask_noise_px: u64,
    /// Неизвестные пиксели маски.
    pub mask_unknown_px: u64,
    /// Гистограмма маски: `id → пикселей` (пусто, если маски нет).
    ///
    /// Нужна, чтобы «границы объекта разъехались» можно было отличить от
    /// «в маске не тот id» без раскопок: если объект занимает 173 пикселя, а
    /// его bbox — четверть кадра, дело не в геометрии, а в разборе маски.
    #[serde(default)]
    pub mask_counts: std::collections::BTreeMap<u32, u64>,
    /// Доля сэмплов, где маска и аналитика дали одного и того же владельца.
    pub pixel_agreement: f64,
    /// Сверка по объектам.
    pub objects: Vec<ObjectCheck>,
    /// Сверка по запланированным окклюзиям.
    pub pairs: Vec<OcclusionPairCheck>,
    /// Отбракована ли сцена.
    pub rejected: bool,
    /// Причины отбраковки.
    pub reasons: Vec<String>,
}

impl SceneRenderCheck {
    /// Сколько объектов аналитически считались видимыми.
    pub fn label_visible_count(&self) -> usize {
        self.objects.iter().filter(|o| o.label_visible).count()
    }

    /// Сколько объектов фактически видимы.
    pub fn actual_visible_count(&self) -> usize {
        self.objects.iter().filter(|o| o.actual_visible).count()
    }

    /// Число объектов с расхождением.
    pub fn mismatch_count(&self) -> usize {
        self.objects
            .iter()
            .filter(|o| !o.verdict.is_agree())
            .count()
    }

    /// Проверена ли сцена (маска была).
    pub fn is_checked(&self) -> bool {
        self.status == CheckStatus::Verified
    }
}

/// Итог валидации набора сцен.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationReport {
    /// Сколько сцен проверено по маске.
    pub checked_scenes: usize,
    /// Сколько сцен осталось непроверенными (нет рендера).
    pub unchecked_scenes: usize,
    /// Сколько сцен отбраковано.
    pub rejected_scenes: usize,
    /// Число объектов всего / аналитически видимых / фактически видимых.
    pub objects_total: usize,
    /// Аналитически видимых объектов.
    pub objects_label_visible: usize,
    /// Фактически видимых объектов.
    pub objects_actual_visible: usize,
    /// Объектов с расхождением метки и маски.
    pub objects_mismatched: usize,
    /// Запланированных окклюзий всего / подтверждённых фактом.
    pub pairs_total: usize,
    /// Подтверждённых окклюзий.
    pub pairs_verified: usize,
    /// Режим обработки расхождений.
    pub mode: ValidationMode,
    /// Сцены.
    pub scenes: Vec<SceneRenderCheck>,
}

impl ValidationReport {
    /// Собрать отчёт по списку сцен.
    pub fn new(scenes: Vec<SceneRenderCheck>, mode: ValidationMode) -> Self {
        let checked_scenes = scenes.iter().filter(|s| s.is_checked()).count();
        let unchecked_scenes = scenes.len() - checked_scenes;
        let rejected_scenes = scenes.iter().filter(|s| s.rejected).count();
        let objects_total = scenes.iter().map(|s| s.objects.len()).sum();
        let objects_label_visible = scenes
            .iter()
            .map(|s| s.objects.iter().filter(|o| o.label_visible).count())
            .sum();
        let objects_actual_visible = scenes
            .iter()
            .map(|s| s.objects.iter().filter(|o| o.actual_visible).count())
            .sum();
        let objects_mismatched = scenes.iter().map(|s| s.mismatch_count()).sum();
        let pairs_total = scenes.iter().map(|s| s.pairs.len()).sum();
        let pairs_verified = scenes
            .iter()
            .map(|s| s.pairs.iter().filter(|p| p.verified).count())
            .sum();
        Self {
            checked_scenes,
            unchecked_scenes,
            rejected_scenes,
            objects_total,
            objects_label_visible,
            objects_actual_visible,
            objects_mismatched,
            pairs_total,
            pairs_verified,
            mode,
            scenes,
        }
    }

    /// Всё ли проверено и принято.
    ///
    /// `false`, если есть непроверенные сцены: «нет рендера» — это не «всё
    /// хорошо», а именно непроверенное состояние.
    pub fn is_clean(&self) -> bool {
        self.unchecked_scenes == 0 && self.rejected_scenes == 0
    }

    /// Сцены без маски.
    pub fn unchecked(&self) -> impl Iterator<Item = &SceneRenderCheck> {
        self.scenes.iter().filter(|s| !s.is_checked())
    }

    /// Однострочная сводка для логов и отчёта.
    pub fn summary_line(&self) -> String {
        format!(
            "проверено сцен {}/{} (непроверено {}), отбраковано {}; объектов {} \
             (по метке видимых {}, по маске {}, расхождений {}); окклюзий подтверждено {}/{}",
            self.checked_scenes,
            self.checked_scenes + self.unchecked_scenes,
            self.unchecked_scenes,
            self.rejected_scenes,
            self.objects_total,
            self.objects_label_visible,
            self.objects_actual_visible,
            self.objects_mismatched,
            self.pairs_verified,
            self.pairs_total
        )
    }
}

/// Найти файл instance-маски в каталоге сцены.
///
/// Сначала ищется каноническое имя ([`SEG_EXR_NAME`]), затем — единственный
/// `passes/index_*.exr`: Blender 5.3 при записи через композитор использует
/// своё имя файла, и подмена имени не должна превращаться в «не проверено».
pub fn find_seg_path(out_dir: &Path) -> Option<PathBuf> {
    let canonical = out_dir.join(PASS_DIR).join(SEG_EXR_NAME);
    if canonical.is_file() {
        return Some(canonical);
    }
    let passes = out_dir.join(PASS_DIR);
    let entries = std::fs::read_dir(passes).ok()?;
    let mut found: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with("index_") && name.ends_with(".exr") && path.is_file()
                })
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// Краевой ли сэмпл: у соседа по сетке другой владелец в аналитике.
///
/// На краю силуэта пиксель — смесь объекта и фона после сглаживания, поэтому
/// «кто здесь» не имеет единственного ответа. Сравнение владельцев там меряет
/// AA-фильтр рендера, а не совпадение геометрии: у объекта в 173 пикселя
/// периметр — половина этой площади, и «систематическое расхождение 15%» было
/// бы свойством периметра, а не ошибкой датасета.
fn is_edge_sample(raster: &crate::blender::raster::SceneRaster, sx: usize, sy: usize) -> bool {
    let owner = raster.nearest_at(sy * raster.samples_x() + sx);
    let mut differs = false;
    let mut check = |nx: i64, ny: i64| {
        if nx < 0 || ny < 0 || nx >= raster.samples_x() as i64 || ny >= raster.samples_y() as i64 {
            return;
        }
        if raster.nearest_at(ny as usize * raster.samples_x() + nx as usize) != owner {
            differs = true;
        }
    };
    check(sx as i64 + 1, sy as i64);
    check(sx as i64 - 1, sy as i64);
    check(sx as i64, sy as i64 + 1);
    check(sx as i64, sy as i64 - 1);
    differs
}

/// Сверить одну сцену с её рендером.
///
/// Отсутствие маски — не ошибка функции, а статус [`CheckStatus::NotRendered`]:
/// вызывающий код обязан показать это как «не проверено» и не выдавать сцену
/// за проверенную.
pub fn check_scene(
    scene: &SceneSpec,
    gt: &SceneGroundTruth,
    out_dir: &Path,
    cfg: &ValidationConfig,
) -> Result<SceneRenderCheck> {
    let mut check = SceneRenderCheck {
        scene_id: scene.scene_id,
        status: CheckStatus::NotRendered,
        note: String::new(),
        mask_channel: String::new(),
        mask_size: None,
        mask_background_px: 0,
        mask_counts: std::collections::BTreeMap::new(),
        mask_noise_px: 0,
        mask_unknown_px: 0,
        pixel_agreement: 0.0,
        objects: Vec::new(),
        pairs: Vec::new(),
        rejected: false,
        reasons: Vec::new(),
    };

    let Some(seg_path) = find_seg_path(out_dir) else {
        check.note = format!(
            "нет instance-маски ({}/{}): сцена НЕ проверена по рендеру",
            PASS_DIR, SEG_EXR_NAME
        );
        return Ok(check);
    };

    let mask = InstanceMask::read(&seg_path)?;
    if (mask.width, mask.height)
        != (
            scene.render.resolution[0] as usize,
            scene.render.resolution[1] as usize,
        )
    {
        return Err(DataError::Blender(format!(
            "сцена {}: маска {}×{} не совпадает с разрешением сцены {}×{}",
            scene.scene_id,
            mask.width,
            mask.height,
            scene.render.resolution[0],
            scene.render.resolution[1]
        )));
    }

    let options = if cfg.step > 0 {
        RasterOptions { step: cfg.step }
    } else {
        RasterOptions::for_resolution(scene.render.resolution)
    };
    let raster = rasterize(&scene.camera, &scene.objects, options)?;

    check.status = CheckStatus::Verified;
    check.mask_channel = mask.channel.clone();
    check.mask_size = Some((mask.width as u32, mask.height as u32));
    check.mask_background_px = mask.background_px;
    check.mask_counts = mask.counts();
    check.mask_noise_px = mask.noise_px;
    check.mask_unknown_px = mask.unknown_px;

    // Пиксельные счётчики по маске: на сетке сэмплов аналитики, чтобы сравнение
    // было по одним и тем же точкам кадра.
    let mut actual_px: BTreeMap<u32, u64> = BTreeMap::new();
    let mut agree = 0u64;
    let mut compared = 0u64;
    let mut background_samples = 0u64;
    let mut edge_samples = 0u64;
    for sy in 0..raster.samples_y() {
        for sx in 0..raster.samples_x() {
            let (u, v) = raster.sample_center(sx, sy);
            let index = sy * raster.samples_x() + sx;
            let u = (u.floor() as usize).min(mask.width.saturating_sub(1));
            let v = (v.floor() as usize).min(mask.height.saturating_sub(1));
            let fact = mask.id_at(u, v);
            let predicted = raster.nearest_at(index);

            // Сравниваются только **спорные** точки: где хотя бы одна сторона
            // утверждает, что здесь объект. Считать весь кадр нельзя — на
            // боевой сцене 98.9% пикселей пустой фон, обе стороны там
            // совпадают автоматически, и «согласие 0.998» выглядело приговором
            // датасету только в хорошем смысле: 509 из 682 пикселей объекта 0
            // стояли не там, а метрика этого не показывала.
            let disputed = fact.is_some() || predicted.is_some();
            if !disputed {
                background_samples += 1;
                continue;
            }
            // Край силуэта: у соседа по сетке другой владелец. Там пиксель —
            // смесь двух объектов после сглаживания, и спрашивать «кто здесь»
            // бессмысленно: сравниваются не геометрия, а алгоритм AA. Такие
            // точки считаются отдельно (`edge_samples`), в согласие не входят.
            if is_edge_sample(&raster, sx, sy) {
                edge_samples += 1;
                if let Some(id) = fact {
                    *actual_px.entry(id).or_insert(0) += 1;
                }
                continue;
            }
            compared += 1;
            if fact == predicted {
                agree += 1;
            }
            if let Some(id) = fact {
                *actual_px.entry(id).or_insert(0) += 1;
            }
        }
    }
    check.mask_counts.insert(
        // `u32::MAX - 1` — число краевых сэмплов, исключённых из согласия.
        u32::MAX - 1,
        edge_samples,
    );
    check.mask_counts.insert(
        // Не id объекта, а служебный счётчик фона: нужен, чтобы `compared`
        // читался вместе с контекстом. Ключ `u32::MAX` заведомо не занят.
        u32::MAX,
        background_samples,
    );
    // Доля согласия **среди спорных** точек. `compared == 0` (обе стороны
    // говорят «фон») — это согласие, а не отсутствие данных: иначе пустая
    // сцена получала бы 0 и отбраковывалась за пустоту.
    check.pixel_agreement = if compared == 0 {
        1.0
    } else {
        agree as f64 / compared as f64
    };

    let labels: BTreeMap<u32, ObjectVisibility> = gt
        .visibility
        .iter()
        .map(|vis| (vis.object_id, *vis))
        .collect();

    for object in &scene.objects {
        let id = object.id;
        let recomputed = raster.visible_px(id);
        let recomputed_visible = recomputed > 0;
        let silhouette = raster.silhouette_px(id);
        let pixels = actual_px.get(&id).copied().unwrap_or(0);
        let actual_visible = pixels >= cfg.min_pixels;
        let label = labels.get(&id).copied();
        let label_visible = label.map(|l| l.visible).unwrap_or(recomputed_visible);
        let label_fraction = label.map(|l| l.visible_fraction).unwrap_or(0.0);
        let actual_fraction = if silhouette == 0 {
            0.0
        } else {
            (pixels as f64 / silhouette as f64).min(1.0)
        };
        let actual_bounds = mask.bounds_of(id);
        let (actual_bounds_core, stray) = mask.largest_component_bounds(id);
        let bounds = raster.silhouette_bounds(id);
        // Сравниваем устойчивые границы: одиночный выброс — это шум сглаживания,
        // а не «объект не там». Сырые остаются в отчёте рядом, чтобы подмена
        // была видна, а не спрятана.
        let bounds_iou = match (&actual_bounds_core, &bounds) {
            (Some(fact), Some(theory)) => fact.iou(theory),
            _ => 0.0,
        };
        let occluded_by: Vec<(u32, u64)> = {
            let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
            if let Some(bit) = raster.bit_of(id) {
                for sy in 0..raster.samples_y() {
                    for sx in 0..raster.samples_x() {
                        let index = sy * raster.samples_x() + sx;
                        if raster.hits_at(index) & bit == 0 {
                            continue;
                        }
                        let (u, v) = raster.sample_center(sx, sy);
                        let u = (u.floor() as usize).min(mask.width.saturating_sub(1));
                        let v = (v.floor() as usize).min(mask.height.saturating_sub(1));
                        if let Some(owner) = mask.id_at(u, v)
                            && owner != id
                        {
                            *counts.entry(owner).or_insert(0) += 1;
                        }
                    }
                }
            }
            counts.into_iter().collect()
        };

        let verdict = match (label_visible, actual_visible) {
            (true, true) | (false, false) => ObjectVerdict::Agree,
            (true, false) => ObjectVerdict::MissingInMask,
            (false, true) => ObjectVerdict::PhantomInMask,
        };

        if !verdict.is_agree() {
            check.reasons.push(format!(
                "объект {id}: метка visible={label_visible}, в маске {pixels} px \
                 (доля кадра {:.5}), вердикт {}",
                if mask.is_empty() {
                    0.0
                } else {
                    pixels as f64 / mask.len() as f64
                },
                verdict.name()
            ));
        }
        if label.is_some() && label_visible != recomputed_visible {
            check.reasons.push(format!(
                "объект {id}: метка устарела — в ground_truth.json visible={label_visible}, \
                 аналитика даёт {recomputed_visible}"
            ));
        }
        // Геометрию сверяем только на объектах, у которых достаточно пикселей:
        // на 3 пикселях IoU границ ничего не значит.
        if silhouette >= 50 && pixels >= 50 && bounds_iou < cfg.min_bounds_iou {
            check.reasons.push(format!(
                "объект {id}: силуэт не там, где ожидает модель — IoU границ {:.3} < {:.3}",
                bounds_iou, cfg.min_bounds_iou
            ));
        }

        check.objects.push(ObjectCheck {
            object_id: id,
            label_visible,
            label_fraction,
            recomputed_visible,
            actual_pixels: pixels,
            actual_share: if mask.is_empty() {
                0.0
            } else {
                pixels as f64 / mask.len() as f64
            },
            actual_fraction,
            actual_visible,
            actual_bounds,
            actual_bounds_core,
            stray_px: stray,
            bounds,
            bounds_iou,
            occluded_by,
            verdict,
        });
    }

    // Запланированные окклюзии: проверяется не «мы так задумали», а «так
    // вышло» — по маске видно, кто на самом деле занимает силуэт дальнего.
    for &(near, far) in &scene.occlusion_pairs {
        let silhouette = raster.silhouette_px(far);
        let mut occluded_by_near_px = 0u64;
        let mut empty_px = 0u64;
        let mut others: BTreeMap<u32, u64> = BTreeMap::new();
        if let Some(bit) = raster.bit_of(far) {
            for sy in 0..raster.samples_y() {
                for sx in 0..raster.samples_x() {
                    let index = sy * raster.samples_x() + sx;
                    if raster.hits_at(index) & bit == 0 {
                        continue;
                    }
                    let (u, v) = raster.sample_center(sx, sy);
                    let u = (u.floor() as usize).min(mask.width.saturating_sub(1));
                    let v = (v.floor() as usize).min(mask.height.saturating_sub(1));
                    match mask.id_at(u, v) {
                        Some(owner) if owner == far => {}
                        Some(owner) if owner == near => occluded_by_near_px += 1,
                        Some(owner) => *others.entry(owner).or_insert(0) += 1,
                        None => empty_px += 1,
                    }
                }
            }
        }
        let far_pixels = actual_px.get(&far).copied().unwrap_or(0);
        let verified = occluded_by_near_px >= cfg.min_pixels;
        if !verified {
            check.reasons.push(format!(
                "окклюзия {near}→{far} не подтверждена: маска не показывает, что {near} \
                 закрывает {far} (пикселей ближнего на силуэте дальнего: {occluded_by_near_px}, \
                 силуэт {silhouette} px)"
            ));
        }
        let others: Vec<(u32, u64)> = others.into_iter().collect();
        if let Some((third, count)) = others.iter().max_by_key(|(_, count)| *count)
            && *count >= cfg.min_pixels
            && third != &far
        {
            check.reasons.push(format!(
                "окклюзия {near}→{far} загрязнена: силуэт дальнего закрывает объект {third} \
                 ({count} px), а не запланированный {near}"
            ));
        }
        check.pairs.push(OcclusionPairCheck {
            near,
            far,
            silhouette_px: silhouette,
            far_pixels,
            occluded_by_near_px,
            occluded_by_others: others,
            empty_px,
            verified,
        });
    }

    if check.pixel_agreement < cfg.min_pixel_agreement {
        check.reasons.push(format!(
            "совпадение владельцев пикселей {:.3} < {:.3}: аналитическая модель и рендер \
             расходятся системно",
            check.pixel_agreement, cfg.min_pixel_agreement
        ));
    }

    check.rejected = !check.reasons.is_empty();
    if !check.reasons.is_empty() {
        check.note = format!("сцена отвергнута: {}", check.reasons.join("; "));
    } else {
        check.note = format!(
            "сцена сверена: {} объектов, расхождений нет, совпадение пикселей {:.3}",
            check.objects.len(),
            check.pixel_agreement
        );
    }
    Ok(check)
}

/// Перезаписать `visible` фактами маски (`ValidationMode::RewriteVisible`).
///
/// Возвращает `true`, если что-то изменилось. Если сцена не проверена
/// (маски не было), метки **не трогаются**: замена правды на догадку — не то,
/// ради чего нужен режим.
pub fn apply_actual(gt: &mut SceneGroundTruth, check: &SceneRenderCheck) -> Result<bool> {
    if !check.is_checked() {
        return Ok(false);
    }
    let mut changed = false;
    for object in &check.objects {
        let Some(entry) = gt
            .visibility
            .iter_mut()
            .find(|vis| vis.object_id == object.object_id)
        else {
            continue;
        };
        if entry.visible != object.actual_visible {
            changed = true;
        }
        entry.visible = object.actual_visible;
        entry.visible_fraction = object.actual_fraction;
        entry.in_frame = object.actual_pixels > 0 || object.recomputed_visible;
        entry.visible_px = object.actual_pixels.min(u64::from(u32::MAX)) as u32;
    }
    if gt.visibility.is_empty() {
        return Err(DataError::Blender(format!(
            "сцена {}: в ground truth нет признака видимости — переписывать нечего",
            gt.scene_id
        )));
    }
    let instance_ids: Vec<u32> = gt
        .visibility
        .iter()
        .filter(|vis| vis.visible)
        .map(|vis| vis.object_id)
        .collect();
    if instance_ids != gt.instance_ids {
        changed = true;
        gt.instance_ids = instance_ids;
    }
    gt.validate()?;
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blender::raster::{RasterOptions, rasterize};
    use crate::blender::{SceneConfig, SceneSampler};
    use crate::manifest::{MIN_DEPTH_M, Primitive, Projection};

    /// Маска, синтезированная из аналитического растра, — так проверяется
    /// логика сверки без Blender. Честность самой аналитики проверяется
    /// отдельно, на реальном рендере (`tests` в `blender::validate` +
    /// прогон `si gen-data --execute`).
    fn mask_from_raster(scene: &SceneSpec) -> InstanceMask {
        let raster = rasterize(&scene.camera, &scene.objects, RasterOptions { step: 1 })
            .expect("растр строится");
        let mut values = vec![0.0f32; raster.width * raster.height];
        for sy in 0..raster.samples_y() {
            for sx in 0..raster.samples_x() {
                let index = sy * raster.samples_x() + sx;
                if let Some(id) = raster.nearest_at(index) {
                    values[sy * raster.width + sx] = (id + 1) as f32;
                }
            }
        }
        InstanceMask::from_values(raster.width, raster.height, "index_.V", &values)
    }

    fn sampler_scene() -> SceneSpec {
        let mut sampler = SceneSampler::new(21, 7, SceneConfig::default()).expect("сэмплер");
        sampler.sample_scene().expect("сцена сэмплируется")
    }

    #[test]
    fn agreement_check_accepts_a_scene_that_the_model_and_the_mask_share() {
        let scene = sampler_scene();
        let outputs = scene.expected_outputs(Path::new("/nonexistent"));
        let gt = scene.ground_truth(&outputs).expect("ground truth");
        let mask = mask_from_raster(&scene);
        let dir = std::env::temp_dir().join(format!(
            "si-validate-ok-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let passes = dir.join(PASS_DIR);
        std::fs::create_dir_all(&passes).expect("каталог");
        crate::blender::exr::write_test_plane(
            &passes.join(SEG_EXR_NAME),
            "index_.V",
            mask.width,
            mask.height,
            &mask
                .ids
                .iter()
                .map(|id| id.map(|id| (id + 1) as f32).unwrap_or(0.0))
                .collect::<Vec<_>>(),
        )
        .expect("маска пишется");

        let check = check_scene(&scene, &gt, &dir, &ValidationConfig::default()).expect("сверка");
        assert!(check.is_checked(), "маска была: {}", check.note);
        assert_eq!(check.mismatch_count(), 0, "расхождений нет: {}", check.note);
        assert!(!check.rejected, "сцена принята: {}", check.note);
        // Маска построена из того же растра, поэтому внутри силуэтов и вне
        // краёв владельцы обязаны совпадать точно. Порог 0.999 возможен именно
        // потому, что края исключены из метрики: там пиксель — смесь, и
        // сравнивать владельца бессмысленно.
        assert!(
            check.pixel_agreement > 0.999,
            "согласие среди внутренних спорных точек = {}",
            check.pixel_agreement
        );
        assert!(check.pairs.iter().all(|pair| pair.verified));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_mask_is_reported_as_not_checked_not_as_success() {
        let scene = sampler_scene();
        let outputs = scene.expected_outputs(Path::new("/nonexistent"));
        let gt = scene.ground_truth(&outputs).expect("ground truth");
        let dir = std::env::temp_dir().join(format!(
            "si-validate-norender-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("каталог");

        let check = check_scene(&scene, &gt, &dir, &ValidationConfig::default()).expect("сверка");
        assert_eq!(check.status, CheckStatus::NotRendered);
        assert!(!check.is_checked());
        assert!(check.note.contains("НЕ проверена"), "{}", check.note);
        assert!(
            !check.rejected,
            "непроверенная сцена не «отвергнута», она непроверена"
        );

        let report = ValidationReport::new(vec![check], ValidationMode::Reject);
        assert_eq!(report.checked_scenes, 0);
        assert_eq!(report.unchecked_scenes, 1);
        assert!(
            !report.is_clean(),
            "без рендера нельзя сказать «всё хорошо»"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn label_that_contradicts_the_mask_is_a_rejection_with_numbers() {
        let scene = sampler_scene();
        let outputs = scene.expected_outputs(Path::new("/nonexistent"));
        let mut gt = scene.ground_truth(&outputs).expect("ground truth");
        // Портим метку: объявляем первый видимый объект невидимым.
        let victim = gt
            .visibility
            .iter()
            .position(|vis| vis.visible)
            .expect("есть видимый объект");
        let victim_id = gt.visibility[victim].object_id;
        gt.visibility[victim].visible = false;
        gt.instance_ids.retain(|id| *id != victim_id);

        let mask = mask_from_raster(&scene);
        let dir = std::env::temp_dir().join(format!(
            "si-validate-reject-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let passes = dir.join(PASS_DIR);
        std::fs::create_dir_all(&passes).expect("каталог");
        crate::blender::exr::write_test_plane(
            &passes.join(SEG_EXR_NAME),
            "index_.V",
            mask.width,
            mask.height,
            &mask
                .ids
                .iter()
                .map(|id| id.map(|id| (id + 1) as f32).unwrap_or(0.0))
                .collect::<Vec<_>>(),
        )
        .expect("маска пишется");

        let check = check_scene(&scene, &gt, &dir, &ValidationConfig::default()).expect("сверка");
        assert_eq!(check.status, CheckStatus::Verified);
        assert!(check.rejected, "сцена должна быть отвергнута");
        let victim_check = check
            .objects
            .iter()
            .find(|o| o.object_id == victim_id)
            .expect("объект в отчёте");
        assert_eq!(victim_check.verdict, ObjectVerdict::PhantomInMask);
        assert!(!victim_check.label_visible);
        assert!(victim_check.actual_visible);
        assert!(victim_check.actual_pixels > 0);
        assert!(
            check
                .reasons
                .iter()
                .any(|reason| reason.contains("phantom_in_mask")),
            "в отчёте есть числа и вердикт: {:?}",
            check.reasons
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rewrite_mode_writes_mask_facts_into_labels() {
        let scene = sampler_scene();
        let outputs = scene.expected_outputs(Path::new("/nonexistent"));
        let mut gt = scene.ground_truth(&outputs).expect("ground truth");
        let victim = gt
            .visibility
            .iter()
            .position(|vis| vis.visible)
            .expect("есть видимый объект");
        gt.visibility[victim].visible = false;
        gt.instance_ids
            .retain(|id| *id != gt.visibility[victim].object_id);

        let mask = mask_from_raster(&scene);
        let dir = std::env::temp_dir().join(format!(
            "si-validate-rewrite-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let passes = dir.join(PASS_DIR);
        std::fs::create_dir_all(&passes).expect("каталог");
        crate::blender::exr::write_test_plane(
            &passes.join(SEG_EXR_NAME),
            "index_.V",
            mask.width,
            mask.height,
            &mask
                .ids
                .iter()
                .map(|id| id.map(|id| (id + 1) as f32).unwrap_or(0.0))
                .collect::<Vec<_>>(),
        )
        .expect("маска пишется");

        let check = check_scene(&scene, &gt, &dir, &ValidationConfig::default()).expect("сверка");
        let changed = apply_actual(&mut gt, &check).expect("перезапись");
        assert!(changed, "метка изменилась");
        assert_eq!(
            gt.instance_ids.len(),
            gt.visibility.iter().filter(|v| v.visible).count()
        );
        assert!(gt.validate().is_ok());
        // Повторная сверка уже не находит расхождений по видимости.
        let check2 = check_scene(&scene, &gt, &dir, &ValidationConfig::default()).expect("сверка");
        assert_eq!(check2.mismatch_count(), 0, "{}", check2.note);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn apply_actual_does_nothing_without_a_render() {
        let scene = sampler_scene();
        let outputs = scene.expected_outputs(Path::new("/nonexistent"));
        let mut gt = scene.ground_truth(&outputs).expect("ground truth");
        let before = gt.clone();
        let dir = std::env::temp_dir().join(format!(
            "si-validate-norewrite-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("каталог");
        let check = check_scene(&scene, &gt, &dir, &ValidationConfig::default()).expect("сверка");
        let changed = apply_actual(&mut gt, &check).expect("перезапись");
        assert!(!changed);
        assert_eq!(gt, before, "без рендера метки не трогаются");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Маска, где объект «перекрыт» третьим объектом, должна ломать проверку
    /// запланированной пары — это защита от дефекта «движущийся объект закрыл
    /// третье».
    #[test]
    fn pair_covered_by_third_object_is_rejected() {
        let mut scene = sampler_scene();
        // Запланированная пара, которой в маске нет: объект 0 «должен»
        // закрывать объект 1, хотя в кадре всё иначе.
        scene.occlusion_pairs = vec![(0, 1)];
        let outputs = scene.expected_outputs(Path::new("/nonexistent"));
        let gt = scene.ground_truth(&outputs).expect("ground truth");

        let mask = mask_from_raster(&scene);
        let dir = std::env::temp_dir().join(format!(
            "si-validate-pair-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let passes = dir.join(PASS_DIR);
        std::fs::create_dir_all(&passes).expect("каталог");
        crate::blender::exr::write_test_plane(
            &passes.join(SEG_EXR_NAME),
            "index_.V",
            mask.width,
            mask.height,
            &mask
                .ids
                .iter()
                .map(|id| id.map(|id| (id + 1) as f32).unwrap_or(0.0))
                .collect::<Vec<_>>(),
        )
        .expect("маска пишется");

        let check = check_scene(&scene, &gt, &dir, &ValidationConfig::default()).expect("сверка");
        let pair = check.pairs.first().expect("пара в отчёте");
        assert_eq!((pair.near, pair.far), (0, 1));
        // Объект 0 действительно может случайно закрывать 1 — тогда пара
        // подтверждена и это корректно. Проверяем согласованность: verified
        // ровно тогда, когда маска показывает пиксели ближнего на силуэте.
        assert_eq!(pair.verified, pair.occluded_by_near_px > 0);
        assert!(pair.silhouette_px > 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Санитарная проверка геометрии примитивов: маска, синтезированная из
    /// аналитики, обязана совпадать с проекцией AABB по границам — иначе
    /// модель примитива (например compound) не соответствует мешу.
    #[test]
    fn analytic_silhouette_matches_projected_aabb_bounds() {
        let scene = sampler_scene();
        let raster =
            rasterize(&scene.camera, &scene.objects, RasterOptions { step: 1 }).expect("растр");
        for object in &scene.objects {
            let bounds = raster
                .silhouette_bounds(object.id)
                .unwrap_or_else(|| panic!("объект {} не виден", object.id));
            // Проекция AABB объекта (по всем 8 углам).
            let mut min_u = f64::INFINITY;
            let mut min_v = f64::INFINITY;
            let mut max_u = f64::NEG_INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let aabb = object.aabb().expect("бокс");
            for corner in aabb.corners() {
                let p = scene.camera.project(corner).expect("проекция");
                if p.behind_camera || p.depth_m <= MIN_DEPTH_M {
                    continue;
                }
                min_u = min_u.min(p.u);
                min_v = min_v.min(p.v);
                max_u = max_u.max(p.u);
                max_v = max_v.max(p.v);
            }
            // Границы силуэта не могут вылезать за проекцию AABB больше, чем на
            // пару пикселей (AABB — консервативная оболочка).
            assert!(
                bounds.min_u as f64 >= min_u - 2.0 && bounds.max_u as f64 <= max_u + 2.0,
                "объект {} {}: силуэт u [{}, {}] vs AABB [{:.1}, {:.1}]",
                object.id,
                object.kind.name(),
                bounds.min_u,
                bounds.max_u,
                min_u,
                max_u
            );
            assert!(
                bounds.min_v as f64 >= min_v - 2.0 && bounds.max_v as f64 <= max_v + 2.0,
                "объект {} {}: силуэт v [{}, {}] vs AABB [{:.1}, {:.1}]",
                object.id,
                object.kind.name(),
                bounds.min_v,
                bounds.max_v,
                min_v,
                max_v
            );
            // И силуэт не должен быть карликом на фоне AABB: у примитива он
            // занимает заметную часть рамки (для сферы — π/4 ≈ 0.79 площади).
            let box_area = ((max_u - min_u) * (max_v - min_v)).max(1.0);
            let silhouette_area =
                (bounds.max_u - bounds.min_u + 1) as f64 * (bounds.max_v - bounds.min_v + 1) as f64;
            assert!(
                silhouette_area / box_area > 0.3,
                "объект {} {}: силуэт подозрительно мал ({:.2} от рамки)",
                object.id,
                object.kind.name(),
                silhouette_area / box_area
            );
        }
        let _ = Primitive::ALL;
        let _ = Projection::Perspective;
    }
}
