//! `gen-data` — синтетический датасет (SPEC §8).
//!
//! ## Разделение ответственности
//!
//! Вся математика сцены живёт в `si-data` — это **единственный** источник
//! истины:
//!
//! | Что | Где |
//! |---|---|
//! | параметры и сэмплирование сцены | `si_data::blender::{SceneConfig, SceneSampler}` |
//! | ground truth из спецификации | `SceneSpec::ground_truth` |
//! | отношения между объектами | `si_data::tasks::derive_relationships` |
//! | вопросы/ответы по 5 категориям | `si_data::tasks::generate_qa` |
//! | Python-скрипт рендера | `si_data::blender::render_script` |
//! | чанки запусков и сам запуск | `si_data::blender::{batch_plan, BlenderRunner}` |
//! | сверка рендера с метками | `si_data::blender::validate` |
//!
//! Команда здесь только оркестрирует: разрешает аргументы, раскладывает файлы
//! по каталогам, ведёт манифест, запускает Blender и сверяет рендер с метками.
//! Дублировать генератор в CLI нельзя: два источника истины для ground truth
//! означают, что ответы модели перестанут соответствовать картинке, и это не
//! будет заметно.
//!
//! ## Что создаётся
//!
//! ```text
//! <out>/
//! ├── manifest.json                  SceneManifest (сплиты, QA-счётчики)
//! ├── gen_data_report.json           GenDataReport (числа прогона)
//! ├── render_validation.json         ValidationReport (если --validate)
//! ├── render/batch_0000/scene_<id>/  рендер (passes/index_*.exr, depth, rgb)
//! └── scenes/
//!     └── scene_<id:08>/
//!         ├── scene.json             вход рендера (si-data схема)
//!         ├── render_scene.py        headless-скрипт Blender
//!         ├── ground_truth.json      bboxes, объекты, камера, отношения
//!         └── qa.jsonl               вопросы с проверяемыми ответами
//! ```
//!
//! ## Почему сверка рендера обязательна
//!
//! Метки видимости считаются **аналитически** (ray-cast по геометрии), а
//! картинку рисует Blender. Пока рендер не сверен с метками, датасет — это
//! набор утверждений о пространстве, которые никто не проверял: расхождение
//! в окклюзиях даёт модели ровно противоположные правильные ответы. Поэтому
//! `--validate` включает сверку по instance-маске, а `--validate-only`
//! позволяет прогнать её по уже существующему датасету, не перегенерируя его.
//!
//! Ключевое свойство: **отсутствие маски — это «не проверено», а не «хорошо»**
//! ([`ValidationReport::is_clean`] требует `unchecked_scenes == 0`).
//!
//! ## Чего команда не делает
//!
//! Не рендерит без `--execute`, не скачивает датасеты, не пиксельную
//! постобработку: тональная композиция и кодирование PASS'ов — в `.py`-скрипте
//! (THEORY §3). Без `--execute` команда полностью оффлайн и не требует Blender.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use si_core::rng::derive_seed;
use si_data::blender::validate::{
    ValidationConfig, ValidationMode, ValidationReport, apply_actual, check_scene,
};
use si_data::blender::{
    BlenderRunner, DEFAULT_CHUNK_SIZE, SCENE_JSON_NAME, SCRIPT_NAME, SceneConfig, SceneSampler,
    SceneSpec, batch_plan, render_script,
};
use si_data::manifest::{SceneEntry, SceneGroundTruth, SceneManifest, Split};
use si_data::tasks::{QaConfig, derive_relationships, generate_qa};
use tracing::{info, warn};

use super::write_json;

/// Канал [`derive_seed`] для идентификаторов семейств сцен.
const CHANNEL_FAMILY: u64 = 0xF00D_5CE7;

/// Имя отчёта сверки рендера с метками.
pub const VALIDATION_REPORT_NAME: &str = "render_validation.json";

/// Объём датасета (SPEC §8.5: пилот 10K → 50K → 150K сцен).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Profile {
    /// Пилотная версия: 10 000 сцен.
    Pilot,
    /// Первая полноценная: 50 000 сцен.
    Medium,
    /// Расширенная: 150 000 сцен.
    Large,
}

impl Profile {
    /// Число сцен профиля.
    pub fn scenes(self) -> usize {
        match self {
            Self::Pilot => 10_000,
            Self::Medium => 50_000,
            Self::Large => 150_000,
        }
    }
}

/// Аргументы `gen-data`.
#[derive(Debug, Clone, Args)]
pub struct GenDataArgs {
    /// Число сцен (игнорируется, если задан `--profile`).
    #[arg(long, default_value_t = 1_000)]
    pub scenes: usize,

    /// Профиль объёма из SPEC §8.5.
    #[arg(long, value_enum)]
    pub profile: Option<Profile>,

    /// Корневой seed эксперимента (детерминизм сцен, сплитов и QA).
    #[arg(long, default_value_t = 0x5EED_C0DE)]
    pub seed: u64,

    /// Число семейств конфигураций (SPEC §8.5: сплит по семействам).
    #[arg(long, default_value_t = 8)]
    pub families: usize,

    /// Каталог датасета.
    #[arg(long, default_value = "data/synthetic")]
    pub out: PathBuf,

    /// Максимум вопросов в каждой из 5 категорий на сцену.
    #[arg(long, default_value_t = 2)]
    pub qa_per_category: usize,

    /// Размер чанка запусков (THEORY §3: 1000).
    #[arg(long, default_value_t = DEFAULT_CHUNK_SIZE)]
    pub chunk_size: usize,

    /// Сторона изображения (квадрат); 0 — оставить дефолт `si-data`.
    #[arg(long, default_value_t = 0)]
    pub resolution: u32,

    /// Реально запускать Blender (иначе только манифест и входные файлы).
    #[arg(long)]
    pub execute: bool,

    /// Исполняемый файл Blender.
    #[arg(long, default_value = "blender")]
    pub blender: String,

    /// Таймаут на одну сцену, секунды.
    #[arg(long, default_value_t = 600)]
    pub timeout_secs: u64,

    // ----------------------------------------------------------------------
    // Сверка рендера с метками
    // ----------------------------------------------------------------------
    /// Сверить рендер с метками видимости (`render_validation.json`).
    ///
    /// Без этого флага датасет остаётся набором непроверенных утверждений о
    /// пространстве: метки считаются аналитически, а картинку рисует Blender.
    #[arg(long)]
    pub validate: bool,

    /// Только сверка уже существующего датасета: ничего не генерируется.
    ///
    /// Нужно, чтобы проверять рендер, не перегенерируя сцены (рендер дорогой).
    /// Читает `manifest.json`, `scene.json` и `ground_truth.json` из `--out`.
    #[arg(long)]
    pub validate_only: bool,

    /// Применить вердикт сверки к датасету при `--validate-only`.
    ///
    /// Без этого флага `--validate-only` **ничего не меняет**: только читает и
    /// пишет отчёт. Иначе проверка оказывалась разрушающей — первый же запуск
    /// в режиме `reject` выкидывал сцены из манифеста, и повторная сверка
    /// падала с «в манифесте нет сцен».
    #[arg(long)]
    pub apply_validation: bool,

    /// При расхождении переписать `visible` фактами маски вместо отбраковки.
    ///
    /// При этом `qa.jsonl` сцены **перегенерируется**: вопросы про окклюзию
    /// строятся из меток, и оставить старые — значит оставить вопросы, которые
    /// противоречат картинке.
    #[arg(long)]
    pub rewrite_visible: bool,

    /// Минимальная доля совпавших пикселей для приёмки сцены.
    #[arg(long, default_value_t = si_data::blender::validate::DEFAULT_MIN_PIXEL_AGREEMENT)]
    pub min_pixel_agreement: f64,

    /// Минимальная IoU границ силуэта для приёмки сцены.
    #[arg(long, default_value_t = si_data::blender::validate::DEFAULT_MIN_BOUNDS_IOU)]
    pub min_bounds_iou: f64,

    /// Корень рендера (`<out>/render` по умолчанию).
    #[arg(long)]
    pub render_root: Option<PathBuf>,
}

/// Итог генерации (печатается и возвращается для тестов).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenDataReport {
    /// Число сгенерированных сцен.
    pub scenes: usize,
    /// Число QA-пар.
    pub qa: usize,
    /// Распределение по сплитам.
    pub per_split: SplitCounts,
    /// Каталог датасета.
    pub out_dir: String,
    /// Запускался ли Blender.
    pub rendered: bool,
    /// Итог сверки рендера с метками (если она запрошена).
    pub validation: Option<ValidationSummary>,
}

/// Краткая сводка сверки для [`GenDataReport`].
///
/// Полный отчёт (по сценам и объектам) лежит в `render_validation.json`;
/// здесь — только числа, по которым принимается решение «датасет годен».
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationSummary {
    /// Сцен проверено по маске.
    pub checked_scenes: usize,
    /// Сцен без маски (это НЕ «хорошо», это «не проверено»).
    pub unchecked_scenes: usize,
    /// Сцен отбраковано.
    pub rejected_scenes: usize,
    /// Объектов всего / с расхождением метки и маски.
    pub objects_total: usize,
    /// Объектов с расхождением.
    pub objects_mismatched: usize,
    /// Окклюзий запланировано / подтверждено рендером.
    pub pairs_total: usize,
    /// Подтверждённых окклюзий.
    pub pairs_verified: usize,
    /// Режим обработки расхождений.
    pub mode: String,
    /// Путь к полному отчёту.
    pub report: String,
}

impl ValidationSummary {
    /// Собрать сводку по полному отчёту.
    fn new(report: &ValidationReport, path: &Path) -> Self {
        Self {
            checked_scenes: report.checked_scenes,
            unchecked_scenes: report.unchecked_scenes,
            rejected_scenes: report.rejected_scenes,
            objects_total: report.objects_total,
            objects_mismatched: report.objects_mismatched,
            pairs_total: report.pairs_total,
            pairs_verified: report.pairs_verified,
            mode: match report.mode {
                ValidationMode::Reject => "reject".to_string(),
                ValidationMode::RewriteVisible => "rewrite_visible".to_string(),
            },
            report: path.display().to_string(),
        }
    }
}

/// Счётчики сплитов.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SplitCounts {
    /// Train.
    pub train: usize,
    /// Val.
    pub val: usize,
    /// Test.
    pub test: usize,
}

impl SplitCounts {
    fn add(&mut self, split: Split) {
        match split {
            Split::Train => self.train += 1,
            Split::Val => self.val += 1,
            Split::Test => self.test += 1,
        }
    }

    fn remove(&mut self, split: Split) {
        match split {
            Split::Train => self.train = self.train.saturating_sub(1),
            Split::Val => self.val = self.val.saturating_sub(1),
            Split::Test => self.test = self.test.saturating_sub(1),
        }
    }
}

/// Выполнить команду.
pub fn run(args: GenDataArgs) -> Result<()> {
    if args.validate_only {
        return run_validate_only(&args);
    }

    let n_scenes = args.profile.map(Profile::scenes).unwrap_or(args.scenes);
    if n_scenes == 0 {
        bail!("gen-data: число сцен должно быть > 0");
    }
    if args.families == 0 {
        bail!("gen-data: число семейств должно быть > 0 (сплит идёт по семействам)");
    }
    if args.qa_per_category == 0 {
        bail!("gen-data: --qa-per-category должен быть > 0");
    }

    // Конфигурация сцены: единственная копия живёт в si-data.
    let mut scene_cfg = SceneConfig::default();
    if args.resolution != 0 {
        scene_cfg.render.resolution = [args.resolution, args.resolution];
    }
    scene_cfg
        .validate()
        .context("SceneConfig::validate (si-data)")?;

    let qa_cfg = qa_config(&args);
    qa_cfg.validate().context("QaConfig::validate")?;

    std::fs::create_dir_all(&args.out)
        .with_context(|| format!("не создаётся каталог {}", args.out.display()))?;

    let scenes_root = args.out.join("scenes");
    let mut manifest = SceneManifest::new(format!(
        "si-data {} (seed {:#x}, families {}, chunk {})",
        env!("CARGO_PKG_VERSION"),
        args.seed,
        args.families,
        args.chunk_size
    ));

    let mut specs: Vec<SceneSpec> = Vec::with_capacity(n_scenes);
    let mut gts: Vec<SceneGroundTruth> = Vec::with_capacity(n_scenes);
    let mut counts = SplitCounts::default();
    let mut qa_total = 0usize;
    // Сцены, отброшенные инвариантом кадра (см. `SceneConfig::max_frame_fit_attempts`).
    let mut skipped = 0usize;

    // Сцены берутся поровну из семейств: семейство определяет сплит, поэтому
    // ровное покрытие семейств даёт сбалансированные train/val/test без
    // перемешивания постфактум (SPEC §8.5).
    let per_family = n_scenes.div_ceil(args.families);
    for fam in 0..args.families {
        let remaining = n_scenes.saturating_sub(specs.len());
        if remaining == 0 {
            break;
        }
        let take = per_family.min(remaining);
        let family_hash = derive_seed(args.seed, CHANNEL_FAMILY, fam as u64);
        let mut sampler = SceneSampler::new(args.seed, family_hash, scene_cfg.clone())
            .with_context(|| format!("SceneSampler семьи {family_hash:#x}"))?;

        for _ in 0..take {
            // Сцена, которую не удалось привести к инварианту «все объекты в
            // кадре», **отбрасывается**: писать её с QA, противоречащим
            // картинке, нельзя. Сэмплер уже потратил свой бюджет попыток
            // (`max_attempts`), поэтому здесь остаётся только пропуск.
            let scene = match sampler.sample_scene() {
                Ok(scene) => scene,
                Err(error) => {
                    warn!(
                        family = format!("{family_hash:#x}"),
                        error = %error,
                        "сцена отброшена: не удалось выполнить инвариант кадра"
                    );
                    skipped += 1;
                    continue;
                }
            };

            let rel_dir = Path::new("scenes").join(format!("scene_{:08}", scene.scene_id));
            let abs_dir = scenes_root.join(format!("scene_{:08}", scene.scene_id));
            std::fs::create_dir_all(&abs_dir)
                .with_context(|| format!("не создаётся {}", abs_dir.display()))?;

            // 1. Вход рендера: спецификация сцены + Python-скрипт.
            let scene_json = abs_dir.join(SCENE_JSON_NAME);
            std::fs::write(&scene_json, scene.to_json_pretty()?)
                .with_context(|| format!("не пишется {}", scene_json.display()))?;
            let script = abs_dir.join(SCRIPT_NAME);
            std::fs::write(&script, render_script(&scene))
                .with_context(|| format!("не пишется {}", script.display()))?;

            // 2. Ground truth: боксы и объекты из спецификации, отношения — из
            //    геометрии (та же математика, что пойдёт в вопросы).
            let outputs = scene.expected_outputs(&abs_dir);
            let mut gt = scene.ground_truth(&outputs)?;
            gt.relationships = derive_relationships(
                &gt,
                &scene.camera,
                qa_cfg.size_tolerance_m,
                qa_cfg.image_margin_px,
            )?;
            write_json(&abs_dir.join("ground_truth.json"), &gt)?;

            // 3. Вопросы с проверяемыми ответами.
            let qa = generate_qa(&gt, &qa_cfg)
                .with_context(|| format!("генерация QA для сцены {}", scene.scene_id))?;
            write_qa_jsonl(&abs_dir.join("qa.jsonl"), &qa)?;

            let mean_difficulty = mean_difficulty(&qa);

            manifest
                .push(SceneEntry {
                    scene_id: scene.scene_id,
                    seed: scene.seed,
                    root_seed: scene.root_seed,
                    family_hash: scene.family_hash,
                    split: scene.split,
                    dir: rel_dir.display().to_string(),
                    n_qa: qa.len(),
                    mean_difficulty,
                })
                .with_context(|| format!("манифест: сцена {}", scene.scene_id))?;

            counts.add(scene.split);
            qa_total += qa.len();
            specs.push(scene);
            gts.push(gt);
        }
    }

    info!(
        scenes = specs.len(),
        skipped,
        qa = qa_total,
        train = counts.train,
        val = counts.val,
        test = counts.test,
        "сцены и ground truth готовы"
    );
    if skipped > 0 {
        warn!(
            skipped,
            "часть сцен отброшена: объекты не удалось вместить в кадр целиком"
        );
    }

    // 4. Рендер — только по явному запросу.
    let render_root = render_root(&args);
    let mut rendered = false;
    if args.execute {
        if specs.is_empty() {
            warn!("рендер пропущен: нет сцен");
        } else {
            render_all(&specs, &args, render_root.clone())?;
            rendered = true;
        }
    } else {
        info!("рендер не запускался (нужен --execute); входные файлы готовы");
    }

    // 5. Сверка рендера с метками — ПОСЛЕ рендера и ДО записи манифеста:
    //    отбракованные сцены не должны попасть в манифест вовсе.
    let mut validation = None;
    if args.validate {
        let scene_root = args.out.join("scenes");
        let report = validate_scenes(
            &specs,
            &gts,
            &render_root,
            &scene_root,
            &validation_cfg(&args),
        )?;
        let report_path = args.out.join(VALIDATION_REPORT_NAME);
        write_json(&report_path, &report)?;
        info!(
            report = %report_path.display(),
            "сверка рендера с метками: {}", report.summary_line()
        );
        if !report.is_clean() {
            warn!(
                unchecked = report.unchecked_scenes,
                rejected = report.rejected_scenes,
                "датасет НЕ признан чистым: есть непроверенные или отбракованные сцены"
            );
        }

        let mut summary = ValidationSummary::new(&report, &report_path);
        if report.mode == ValidationMode::RewriteVisible {
            let (rewritten, dropped) =
                apply_rewrites(&report, &specs, &mut gts, &mut manifest, &args, &mut counts)?;
            info!(rewritten, dropped, "visible перезаписан фактами маски");
            summary.rejected_scenes = dropped;
        } else {
            let dropped = drop_rejected(&report, &mut manifest, &mut counts);
            summary.rejected_scenes = dropped;
            if dropped > 0 {
                warn!(
                    dropped,
                    "сцены с расхождением метки и маски убраны из манифеста (--rewrite-visible \
                     переписал бы метки вместо отбраковки)"
                );
            }
        }
        // После отбраковки/перезаписи пересчитываем QA-итог по манифесту.
        qa_total = manifest.scenes.iter().map(|entry| entry.n_qa).sum();
        validation = Some(summary);
    } else if rendered {
        warn!(
            "рендер выполнен, но --validate не задан: датасет останется непроверенным \
             (метки видимости никто не сверил с картинкой)"
        );
    } else {
        info!("сверка не запрашивалась (--validate); метки видимости не проверены по рендеру");
    }

    let manifest_path = args.out.join("manifest.json");
    write_json(&manifest_path, &manifest)?;
    info!(
        scenes = manifest.scenes.len(),
        qa = qa_total,
        manifest = %manifest_path.display(),
        "манифест сформирован"
    );

    let report = GenDataReport {
        scenes: manifest.scenes.len(),
        qa: qa_total,
        per_split: counts,
        out_dir: args.out.display().to_string(),
        rendered,
        validation,
    };
    write_json(&args.out.join("gen_data_report.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Сверка уже существующего датасета: `--validate-only`.
///
/// Ничего не генерирует и не рендерит. Читает манифест, `scene.json` и
/// `ground_truth.json`, сверяет с тем, что лежит в `render/`, и обновляет
/// `ground_truth.json`/`qa.jsonl`/`manifest.json` **только** в режиме
/// `--rewrite-visible`.
fn run_validate_only(args: &GenDataArgs) -> Result<()> {
    if args.execute {
        bail!("--validate-only не рендерит: уберите --execute (это разные проходы)");
    }
    let manifest_path = args.out.join("manifest.json");
    let text = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("не читается {}", manifest_path.display()))?;
    let mut manifest: SceneManifest =
        serde_json::from_str(&text).context("разбор manifest.json (не наш формат?)")?;
    if manifest.scenes.is_empty() {
        bail!("--validate-only: в манифесте нет сцен");
    }

    let mut specs = Vec::with_capacity(manifest.scenes.len());
    let mut gts = Vec::with_capacity(manifest.scenes.len());
    for entry in &manifest.scenes {
        let dir = args.out.join(&entry.dir);
        let scene_json = dir.join(SCENE_JSON_NAME);
        let gt_json = dir.join("ground_truth.json");
        specs.push(
            serde_json::from_str::<SceneSpec>(
                &std::fs::read_to_string(&scene_json)
                    .with_context(|| format!("не читается {}", scene_json.display()))?,
            )
            .with_context(|| format!("разбор {}", scene_json.display()))?,
        );
        gts.push(
            serde_json::from_str::<SceneGroundTruth>(
                &std::fs::read_to_string(&gt_json)
                    .with_context(|| format!("не читается {}", gt_json.display()))?,
            )
            .with_context(|| format!("разбор {}", gt_json.display()))?,
        );
    }

    let render_root = render_root(args);
    let mut cfg = validation_cfg(args);
    if args.rewrite_visible {
        cfg.mode = ValidationMode::RewriteVisible;
    }
    let scene_root = args.out.join("scenes");
    let report = validate_scenes(&specs, &gts, &render_root, &scene_root, &cfg)?;
    let report_path = args.out.join(VALIDATION_REPORT_NAME);
    write_json(&report_path, &report)?;
    info!(
        report = %report_path.display(),
        "сверка рендера с метками: {}", report.summary_line()
    );

    let mut counts = SplitCounts::default();
    for entry in &manifest.scenes {
        counts.add(entry.split);
    }
    let mut summary = ValidationSummary::new(&report, &report_path);
    if !args.apply_validation {
        // Проверка не разрушает: манифест, ground truth и QA остаются как были.
        // Отбракованные сцены перечислены в отчёте — решение принимает человек.
        if report.rejected_scenes > 0 {
            warn!(
                rejected = report.rejected_scenes,
                apply = "--apply-validation",
                "сцены с расхождением НЕ убраны: сверка только отчиталась"
            );
        }
    } else if cfg.mode == ValidationMode::RewriteVisible {
        let (rewritten, dropped) =
            apply_rewrites(&report, &specs, &mut gts, &mut manifest, args, &mut counts)?;
        info!(rewritten, dropped, "visible перезаписан фактами маски");
        summary.rejected_scenes = dropped;
        write_json(&manifest_path, &manifest)?;
    } else {
        let dropped = drop_rejected(&report, &mut manifest, &mut counts);
        summary.rejected_scenes = dropped;
        info!(dropped, "сцены с расхождением убраны из манифеста");
        write_json(&manifest_path, &manifest)?;
    }

    let out = GenDataReport {
        scenes: manifest.scenes.len(),
        qa: manifest.scenes.iter().map(|e| e.n_qa).sum(),
        per_split: counts,
        out_dir: args.out.display().to_string(),
        rendered: true,
        validation: Some(summary),
    };
    write_json(&args.out.join("gen_data_report.json"), &out)?;
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

/// QA-конфигурация из аргументов.
fn qa_config(args: &GenDataArgs) -> QaConfig {
    QaConfig {
        max_per_category: args.qa_per_category,
        ..QaConfig::default()
    }
}

/// Настройки сверки из аргументов.
fn validation_cfg(args: &GenDataArgs) -> ValidationConfig {
    ValidationConfig {
        min_pixel_agreement: args.min_pixel_agreement,
        min_bounds_iou: args.min_bounds_iou,
        mode: if args.rewrite_visible {
            ValidationMode::RewriteVisible
        } else {
            ValidationMode::Reject
        },
        ..ValidationConfig::default()
    }
}

/// Корень рендера: `--render-root` либо `<out>/render`.
fn render_root(args: &GenDataArgs) -> PathBuf {
    args.render_root
        .clone()
        .unwrap_or_else(|| args.out.join("render"))
}

/// Карта `scene_id → каталог рендера`.
///
/// Раскладку задаёт [`batch_plan`] (`render/batch_0000/scene_<id>`), но
/// привязываться к ней жёстко нельзя: чанковка может измениться, а рендер —
/// переехать. Поэтому каталоги ищутся, а не конструируются.
fn scene_render_dirs(root: &Path) -> BTreeMap<u64, PathBuf> {
    let mut map = BTreeMap::new();
    walk_scene_dirs(root, 0, &mut map);
    map
}

/// Глубина обхода: `render/batch_XXXX/scene_<id>` — два уровня,
/// `scenes/scene_<id>` — один. Больше не нужно.
const MAX_SCENE_DEPTH: usize = 3;

fn walk_scene_dirs(dir: &Path, depth: usize, map: &mut BTreeMap<u64, PathBuf>) {
    if depth > MAX_SCENE_DEPTH {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        match name
            .strip_prefix("scene_")
            .and_then(|rest| rest.parse::<u64>().ok())
        {
            // Имя сцены: дальше не спускаемся — внутри только `passes/`.
            Some(id) => {
                map.insert(id, path);
            }
            // Промежуточный каталог (чанк): смотрим глубже.
            None => walk_scene_dirs(&path, depth + 1, map),
        }
    }
}

/// Сверить набор сцен с рендером.
///
/// Сцены без маски попадают в отчёт как [`ValidationReport::unchecked`] —
/// «не проверено», а не «принято».
fn validate_scenes(
    specs: &[SceneSpec],
    gts: &[SceneGroundTruth],
    render_root: &Path,
    scene_root: &Path,
    cfg: &ValidationConfig,
) -> Result<ValidationReport> {
    assert_eq!(
        specs.len(),
        gts.len(),
        "validate_scenes: сцены и ground truth должны быть параллельны"
    );
    // Два места: `render/batch_XXXX/scene_<id>` (раскладка `--execute`) и
    // `scenes/scene_<id>` — там же лежит `render_scene.py`, если его запускали
    // руками (`blender -b -P scenes/scene_X/render_scene.py`). Искать только
    // первое значило бы объявлять «не проверено» любой датасет, отрендеренный
    // вручную, — а именно так и проверяют новую версию скрипта.
    let mut dirs = scene_render_dirs(render_root);
    for (id, dir) in scene_render_dirs(scene_root) {
        dirs.entry(id).or_insert(dir);
    }
    if dirs.is_empty() {
        warn!(
            render_root = %render_root.display(),
            scene_root = %scene_root.display(),
            "рендера нет: все сцены останутся непроверенными (это НЕ приёмка)"
        );
    }
    let mut checks = Vec::with_capacity(specs.len());
    for (spec, gt) in specs.iter().zip(gts.iter()) {
        let dir = dirs
            .get(&spec.scene_id)
            .cloned()
            .unwrap_or_else(|| render_root.join(format!("scene_{:08}", spec.scene_id)));
        checks.push(
            check_scene(spec, gt, &dir, cfg)
                .with_context(|| format!("сверка сцены {}", spec.scene_id))?,
        );
    }
    Ok(ValidationReport::new(checks, cfg.mode))
}

/// Убрать из манифеста отбракованные сцены (`ValidationMode::Reject`).
///
/// Возвращает число убранных сцен.
fn drop_rejected(
    report: &ValidationReport,
    manifest: &mut SceneManifest,
    counts: &mut SplitCounts,
) -> usize {
    let rejected: std::collections::BTreeSet<u64> = report
        .scenes
        .iter()
        .filter(|scene| scene.rejected)
        .map(|scene| scene.scene_id)
        .collect();
    if rejected.is_empty() {
        return 0;
    }
    let mut dropped = 0;
    manifest.scenes.retain(|entry| {
        if rejected.contains(&entry.scene_id) {
            counts.remove(entry.split);
            dropped += 1;
            false
        } else {
            true
        }
    });
    dropped
}

/// Перезаписать `visible` фактами маски и пересобрать зависимые артефакты
/// (`ValidationMode::RewriteVisible`).
///
/// Отбраковки здесь нет: расхождение считается ошибкой **метки**, а не сцены.
/// Поэтому после перезаписи обязательны два шага — иначе датасет станет
/// противоречивым:
///
/// 1. `ground_truth.json` переписывается (там `visibility` и `instance_ids`);
/// 2. `qa.jsonl` **перегенерируется** — вопросы про окклюзию строятся из
///    `visibility`, и старые вопросы описывали бы уже несуществующую сцену;
/// 3. `manifest.json` получает новые `n_qa`/`mean_difficulty`.
///
/// Возвращает `(сколько сцен переписано, сколько отброшено)`.
fn apply_rewrites(
    report: &ValidationReport,
    specs: &[SceneSpec],
    gts: &mut [SceneGroundTruth],
    manifest: &mut SceneManifest,
    args: &GenDataArgs,
    counts: &mut SplitCounts,
) -> Result<(usize, usize)> {
    let qa_cfg = qa_config(args);
    let mut rewritten = 0usize;
    let mut dropped = 0usize;

    for check in &report.scenes {
        if check.rejected || !check.is_checked() {
            continue;
        }
        let Some(pos) = specs.iter().position(|s| s.scene_id == check.scene_id) else {
            continue;
        };
        let gt = &mut gts[pos];
        if !apply_actual(gt, check)? {
            continue;
        }
        let dir = args
            .out
            .join("scenes")
            .join(format!("scene_{:08}", check.scene_id));
        write_json(&dir.join("ground_truth.json"), gt)?;

        let qa = generate_qa(gt, &qa_cfg)
            .with_context(|| format!("перегенерация QA для сцены {}", check.scene_id))?;
        write_qa_jsonl(&dir.join("qa.jsonl"), &qa)?;

        let mean = mean_difficulty(&qa);
        match manifest
            .scenes
            .iter_mut()
            .find(|entry| entry.scene_id == check.scene_id)
        {
            Some(entry) => {
                entry.n_qa = qa.len();
                entry.mean_difficulty = mean;
            }
            None => {
                warn!(
                    scene = check.scene_id,
                    "сцены нет в манифесте: правки записаны на диск, но в манифест не попали"
                );
            }
        }
        rewritten += 1;
    }

    // Даже в режиме перезаписи есть расхождения, которые перезаписью не
    // лечатся: маска не прочиталась или геометрия разъехалась настолько, что
    // сверка не сошлась. Такие сцены отбраковываются.
    dropped += drop_rejected(report, manifest, counts);
    Ok((rewritten, dropped))
}

/// Средняя сложность QA сцены.
fn mean_difficulty(qa: &[si_data::manifest::QAItem]) -> f64 {
    if qa.is_empty() {
        0.0
    } else {
        qa.iter().map(|q| q.difficulty as f64).sum::<f64>() / qa.len() as f64
    }
}

/// Запуск рендера чанками (THEORY §3: очередь по 1000 сцен).
///
/// `main` у CLI синхронный, поэтому рантайм создаётся здесь и только здесь:
/// асинхронность нужна исключительно для `tokio::process` в `si-data`.
fn render_all(specs: &[SceneSpec], args: &GenDataArgs, render_root: PathBuf) -> Result<()> {
    let batches = batch_plan(specs, &render_root, args.chunk_size)
        .context("batch_plan (si-data): чанки запусков")?;
    let runner = BlenderRunner::new(args.blender.clone())
        .with_timeout(Duration::from_secs(args.timeout_secs));

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("не создаётся tokio runtime для Blender")?;

    for batch in &batches {
        info!(
            chunk = batch.index,
            scenes = batch.len(),
            dir = %batch.dir.display(),
            "рендер чанка"
        );
        for job in &batch.jobs {
            runtime
                .block_on(runner.run(job))
                .with_context(|| format!("Blender упал на сцене {}", job.scene.scene_id))?;
        }
    }
    info!(chunks = batches.len(), "рендер завершён");
    Ok(())
}

/// Запись вопросов в JSONL (по одному `QAItem` на строку).
fn write_qa_jsonl(path: &Path, qa: &[si_data::manifest::QAItem]) -> Result<()> {
    let file =
        std::fs::File::create(path).with_context(|| format!("не создаётся {}", path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    for item in qa {
        let line = serde_json::to_string(item).context("сериализация QAItem")?;
        writeln!(writer, "{line}").with_context(|| format!("не пишется {}", path.display()))?;
    }
    writer.flush().context("flush qa.jsonl")?;
    Ok(())
}

/// Проверка, что каталог принадлежит нашему формату (используется тестами
/// и задумана для префлайта `--execute`).
#[cfg_attr(not(test), allow(dead_code))]
pub fn looks_like_dataset(root: &Path) -> bool {
    root.join("manifest.json").is_file()
}

/// Проверка существования сцены (используется тестами и `--execute`-префлайтом).
#[cfg_attr(not(test), allow(dead_code))]
pub fn scene_dir(root: &Path, scene_id: u64) -> PathBuf {
    root.join("scenes").join(format!("scene_{scene_id:08}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_matches_spec_volumes() {
        assert_eq!(Profile::Pilot.scenes(), 10_000);
        assert_eq!(Profile::Medium.scenes(), 50_000);
        assert_eq!(Profile::Large.scenes(), 150_000);
    }

    #[test]
    fn split_counts_are_separate() {
        let mut c = SplitCounts::default();
        c.add(Split::Train);
        c.add(Split::Train);
        c.add(Split::Test);
        assert_eq!(c.train, 2);
        assert_eq!(c.val, 0);
        assert_eq!(c.test, 1);
        c.remove(Split::Train);
        assert_eq!(c.train, 1);
        // Снятие пустого сплита не уходит в минус.
        c.remove(Split::Val);
        assert_eq!(c.val, 0);
    }

    #[test]
    fn scene_dir_is_zero_padded() {
        let p = scene_dir(Path::new("d"), 42);
        assert!(p.ends_with("scenes/scene_00000042"));
    }

    /// Формат датасета узнаётся по `manifest.json`; каталога без него
    /// (и вообще несуществующего) — не узнаётся.
    #[test]
    fn looks_like_dataset_requires_manifest() {
        assert!(!looks_like_dataset(Path::new(
            "/nonexistent/si-dataset-for-test"
        )));
    }

    /// Каталоги рендера находятся поиском, а не по жёсткой раскладке чанков:
    /// имя батча может быть любым.
    #[test]
    fn scene_render_dirs_finds_any_batch_layout() {
        let root = std::env::temp_dir().join(format!(
            "si-gen-data-render-dirs-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("batch_0000/scene_00000007")).unwrap();
        std::fs::create_dir_all(root.join("whatever/scene_00000009")).unwrap();
        std::fs::create_dir_all(root.join("batch_0001/not-a-scene")).unwrap();

        let map = scene_render_dirs(&root);
        assert_eq!(map.len(), 2, "{map:?}");
        assert!(map[&7].ends_with("batch_0000/scene_00000007"));
        assert!(map[&9].ends_with("whatever/scene_00000009"));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Нет рендера — нет приёмки: отчёт обязан говорить «не проверено», а не
    /// «чисто». Это главное свойство сверки: датасет без картинки нельзя
    /// выдавать за проверенный.
    #[test]
    fn missing_render_is_never_clean() {
        let root = std::env::temp_dir().join(format!(
            "si-gen-data-no-render-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let cfg = SceneConfig::default();
        let mut sampler = SceneSampler::new(7, 0xABCD, cfg).expect("сэмплер");
        let mut specs = Vec::new();
        let mut gts = Vec::new();
        // Берём первую сцену, которую сэмплер смог привести к инварианту кадра.
        for _ in 0..64 {
            if let Ok(scene) = sampler.sample_scene() {
                let dir = root
                    .join("scenes")
                    .join(format!("scene_{:08}", scene.scene_id));
                std::fs::create_dir_all(&dir).unwrap();
                let gt = scene
                    .ground_truth(&scene.expected_outputs(&dir))
                    .expect("gt");
                specs.push(scene);
                gts.push(gt);
                break;
            }
        }
        assert_eq!(specs.len(), 1, "сэмплер не выдал ни одной сцены");

        let report = validate_scenes(
            &specs,
            &gts,
            &root.join("render"),
            &root.join("scenes"),
            &ValidationConfig::default(),
        )
        .expect("сверка без рендера не должна падать");
        assert_eq!(report.checked_scenes, 0, "маски нет — проверять нечего");
        assert_eq!(report.unchecked_scenes, 1);
        assert!(
            !report.is_clean(),
            "отчёт без рендера не имеет права быть чистым"
        );
        assert!(report.summary_line().contains("непроверено 1"));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `--validate-only` и `--execute` взаимоисключающи: первый ничего не
    /// рендерит, второй рендерит. Молча проигнорировать флаг нельзя.
    #[test]
    fn validate_only_rejects_execute() {
        let args = GenDataArgs {
            validate_only: true,
            execute: true,
            ..test_args()
        };
        let err = run(args).expect_err("--validate-only и --execute вместе — ошибка");
        assert!(format!("{err}").contains("--validate-only"), "{err}");
    }

    fn test_args() -> GenDataArgs {
        GenDataArgs {
            scenes: 1,
            profile: None,
            seed: 1,
            families: 1,
            out: std::env::temp_dir().join("si-gen-data-test-out"),
            qa_per_category: 1,
            chunk_size: 1,
            resolution: 0,
            execute: false,
            blender: "blender".to_string(),
            timeout_secs: 1,
            validate: false,
            validate_only: false,
            apply_validation: false,
            rewrite_visible: false,
            min_pixel_agreement: si_data::blender::validate::DEFAULT_MIN_PIXEL_AGREEMENT,
            min_bounds_iou: si_data::blender::validate::DEFAULT_MIN_BOUNDS_IOU,
            render_root: None,
        }
    }
}
