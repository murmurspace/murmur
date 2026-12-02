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
//!
//! Команда здесь только оркестрирует: разрешает аргументы, раскладывает файлы
//! по каталогам, ведёт манифест и (по `--execute`) запускает Blender. Дублировать
//! генератор в CLI нельзя: два источника истины для ground truth означают, что
//! ответы модели перестанут соответствовать картинке, и это не будет заметно.
//!
//! ## Что создаётся
//!
//! ```text
//! <out>/
//! ├── manifest.json                  SceneManifest (сплиты, QA-счётчики)
//! └── scenes/
//!     └── scene_<id:08>/
//!         ├── scene.json             вход рендера (si-data схема)
//!         ├── render_scene.py        headless-скрипт Blender
//!         ├── ground_truth.json      bboxes, объекты, камера, отношения
//!         └── qa.jsonl               вопросы с проверяемыми ответами
//! ```
//!
//! ## Чего команда не делает
//!
//! Не рендерит без `--execute`, не скачивает датасеты, не пиксельную
//! постобработку: тональная композиция и кодирование PASS'ов — в `.py`-скрипте
//! (THEORY §3). Без `--execute` команда полностью оффлайн и не требует Blender.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use si_core::rng::derive_seed;
use si_data::blender::{
    BlenderRunner, DEFAULT_CHUNK_SIZE, SCENE_JSON_NAME, SCRIPT_NAME, SceneConfig,
    SceneSampler, batch_plan, render_script,
};
use si_data::manifest::{SceneEntry, SceneManifest, Split};
use si_data::tasks::{QaConfig, derive_relationships, generate_qa};
use tracing::{info, warn};

use super::write_json;

/// Канал [`derive_seed`] для идентификаторов семейств сцен.
const CHANNEL_FAMILY: u64 = 0xF00D_5CE7;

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
}

/// Выполнить команду.
pub fn run(args: GenDataArgs) -> Result<()> {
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

    let qa_cfg = QaConfig {
        max_per_category: args.qa_per_category,
        ..QaConfig::default()
    };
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

    let mut specs: Vec<si_data::blender::SceneSpec> = Vec::with_capacity(n_scenes);
    let mut counts = SplitCounts::default();
    let mut qa_total = 0usize;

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
            let scene = sampler
                .sample_scene()
                .with_context(|| format!("сэмплирование сцены семьи {family_hash:#x}"))?;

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

            let mean_difficulty = if qa.is_empty() {
                0.0
            } else {
                qa.iter().map(|q| q.difficulty as f64).sum::<f64>() / qa.len() as f64
            };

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
        }
    }

    let manifest_path = args.out.join("manifest.json");
    write_json(&manifest_path, &manifest)?;

    info!(
        scenes = specs.len(),
        qa = qa_total,
        train = counts.train,
        val = counts.val,
        test = counts.test,
        manifest = %manifest_path.display(),
        "манифест сформирован"
    );

    // 4. Рендер — только по явному запросу.
    let mut rendered = false;
    if args.execute {
        if specs.is_empty() {
            warn!("рендер пропущен: нет сцен");
        } else {
            render_all(&specs, &args, args.out.join("render"))?;
            rendered = true;
        }
    } else {
        info!("рендер не запускался (нужен --execute); входные файлы готовы");
    }

    let report = GenDataReport {
        scenes: specs.len(),
        qa: qa_total,
        per_split: counts,
        out_dir: args.out.display().to_string(),
        rendered,
    };
    write_json(&args.out.join("gen_data_report.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Запуск рендера чанками (THEORY §3: очередь по 1000 сцен).
///
/// `main` у CLI синхронный, поэтому рантайм создаётся здесь и только здесь:
/// асинхронность нужна исключительно для `tokio::process` в `si-data`.
fn render_all(
    specs: &[si_data::blender::SceneSpec],
    args: &GenDataArgs,
    render_root: PathBuf,
) -> Result<()> {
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
    let file = std::fs::File::create(path)
        .with_context(|| format!("не создаётся {}", path.display()))?;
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
}
