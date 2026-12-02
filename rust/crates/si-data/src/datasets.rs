//! Дескрипторы реальных датасетов и лицензионно-политические проверки.
//!
//! Источник чисел — `SPEC.md` §7 (текст, визуальное, математика) и §10 (этапы
//! обучения). Здесь нет загрузчиков: это **каталог** того, что и на каком этапе
//! используется, с лицензией и ограничениями. Причина, по которой каталог
//! живёт в коде, а не в README: лицензии и размеры должны быть частью
//! проверяемого пайплайна, иначе открытая публикация результатов упирается в
//! `CC BY-NC-SA 4.0` (MathSpatial) уже после обучения.
//!
//! Соглашение о достоверности: если лицензия **не подтверждена** в SPEC,
//! это явно написано в поле [`DatasetDescriptor::notes`] с пометкой
//! `[ПРОВЕРИТЬ]`; такой датасет нельзя помечать как готовый к коммерческому
//! релизу без сверки первоисточника.

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};
use crate::manifest::Split;

// ---------------------------------------------------------------------------
// Этапы и модальности
// ---------------------------------------------------------------------------

/// Этап обучения, на котором используется датасет (SPEC §10, шаги 1–5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainStage {
    /// Этап 1: текстовый претрейн.
    TextPretrain,
    /// Этап 1: математический претрейн.
    MathPretrain,
    /// Этап 2: визуальное выравнивание (SigLIP-2 + проектор).
    VisionAlignment,
    /// Этап 3: пространственное обучение на синтетике.
    SpatialTraining,
    /// Этап 4: SFT.
    Sft,
    /// Этап 5: RL/GRPO с проверяемыми наградами.
    Rl,
    /// Оценка (benchmark), не обучение.
    Benchmark,
}

impl TrainStage {
    /// Все этапы.
    pub const ALL: &'static [TrainStage] = &[
        TrainStage::TextPretrain,
        TrainStage::MathPretrain,
        TrainStage::VisionAlignment,
        TrainStage::SpatialTraining,
        TrainStage::Sft,
        TrainStage::Rl,
        TrainStage::Benchmark,
    ];

    /// Имя этапа.
    pub fn name(&self) -> &'static str {
        match self {
            TrainStage::TextPretrain => "text_pretrain",
            TrainStage::MathPretrain => "math_pretrain",
            TrainStage::VisionAlignment => "vision_alignment",
            TrainStage::SpatialTraining => "spatial_training",
            TrainStage::Sft => "sft",
            TrainStage::Rl => "rl",
            TrainStage::Benchmark => "benchmark",
        }
    }

    /// Является ли этап обучением (а не оценкой).
    pub fn is_training(&self) -> bool {
        !matches!(self, TrainStage::Benchmark)
    }
}

/// Модальность данных.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    /// Текст.
    Text,
    /// Изображение (фото/рендер).
    Image,
    /// Диаграмма/чертёж/схема.
    Diagram,
    /// Карта глубины или 3D-геометрия.
    Depth3d,
    /// Видео.
    Video,
}

impl Modality {
    /// Имя модальности.
    pub fn name(&self) -> &'static str {
        match self {
            Modality::Text => "text",
            Modality::Image => "image",
            Modality::Diagram => "diagram",
            Modality::Depth3d => "depth_3d",
            Modality::Video => "video",
        }
    }
}

// ---------------------------------------------------------------------------
// Лицензии
// ---------------------------------------------------------------------------

/// Лицензия датасета.
///
/// Значения вынесены в код, потому что от них зависит юридическая возможность
/// публикации: `CcByNcSa4` запрещает коммерческое использование и требует
/// распространять производные на тех же условиях (SPEC §16, вопрос 9).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum License {
    /// CC BY 4.0: свободно, с указанием авторства.
    CcBy4,
    /// CC BY-SA 4.0: как CC BY, но производные — под той же лицензией.
    CcBySa4,
    /// CC BY-NC-SA 4.0: **non-commercial** + share-alike.
    CcByNcSa4,
    /// Apache 2.0.
    Apache2,
    /// MIT.
    Mit,
    /// ODC-BY 1.0 (открытые данные).
    OdcBy,
    /// Смешанная лицензия (например, аннотации и изображения под разными).
    Mixed {
        /// Пояснение.
        detail: String,
    },
    /// Лицензия не подтверждена первоисточником.
    Unverified {
        /// Что именно нужно проверить.
        detail: String,
    },
}

impl License {
    /// Human-readable имя.
    pub fn name(&self) -> &'static str {
        match self {
            License::CcBy4 => "CC BY 4.0",
            License::CcBySa4 => "CC BY-SA 4.0",
            License::CcByNcSa4 => "CC BY-NC-SA 4.0",
            License::Apache2 => "Apache 2.0",
            License::Mit => "MIT",
            License::OdcBy => "ODC-BY 1.0",
            License::Mixed { .. } => "mixed",
            License::Unverified { .. } => "unverified",
        }
    }

    /// Разрешено ли коммерческое использование.
    ///
    /// Для [`License::Mixed`] и [`License::Unverified`] ответ `false`: политика
    /// проекта — «не подтверждено ⇒ нельзя», а не наоборот.
    pub fn allows_commercial(&self) -> bool {
        matches!(
            self,
            License::CcBy4 | License::CcBySa4 | License::Apache2 | License::Mit | License::OdcBy
        )
    }

    /// Требует ли лицензия распространять производные на тех же условиях.
    pub fn is_share_alike(&self) -> bool {
        matches!(
            self,
            License::CcBySa4 | License::CcByNcSa4
        )
    }

    /// Годится ли лицензия для открытого релиза датасета/модели.
    pub fn is_release_safe(&self) -> bool {
        match self {
            License::Unverified { .. } => false,
            License::CcByNcSa4 => false,
            _ => true,
        }
    }

    /// Пояснение для отчёта.
    pub fn note(&self) -> String {
        match self {
            License::CcBy4 => "требуется указание авторства".into(),
            License::CcBySa4 => "share-alike: производные под CC BY-SA 4.0".into(),
            License::CcByNcSa4 => {
                "non-commercial + share-alike: нельзя в коммерческом продукте".into()
            }
            License::Apache2 => "требуется сохранение NOTICE".into(),
            License::Mit => "требуется сохранение копирайта".into(),
            License::OdcBy => "требуется указание источника данных".into(),
            License::Mixed { detail } => format!("смешанная лицензия: {detail}"),
            License::Unverified { detail } => format!("лицензия не подтверждена: {detail}"),
        }
    }
}

/// Объём датасета: заполняются только известные счётчики.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DatasetSize {
    /// Число документов (текст).
    #[serde(default)]
    pub documents: Option<u64>,
    /// Число токенов (текст).
    #[serde(default)]
    pub tokens: Option<u64>,
    /// Число изображений.
    #[serde(default)]
    pub images: Option<u64>,
    /// Число вопросов/пар QA.
    #[serde(default)]
    pub questions: Option<u64>,
    /// Число диаграмм.
    #[serde(default)]
    pub diagrams: Option<u64>,
}

impl DatasetSize {
    /// Число изображений или `0`.
    pub fn images_or_zero(&self) -> u64 {
        self.images.unwrap_or(0)
    }

    /// Токенов или `0`.
    pub fn tokens_or_zero(&self) -> u64 {
        self.tokens.unwrap_or(0)
    }
}

/// Дескриптор реального датасета.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetDescriptor {
    /// Короткий идентификатор (`clevr`, `mathspatial`, ...).
    pub id: String,
    /// Полное имя для отчётов.
    pub name: String,
    /// Первоисточник (URL/arXiv).
    pub source_url: String,
    /// Лицензия.
    pub license: License,
    /// Объём.
    pub size: DatasetSize,
    /// Назначение (зачем он проекту).
    pub purpose: String,
    /// Этапы обучения.
    pub stages: Vec<TrainStage>,
    /// Модальности.
    pub modalities: Vec<Modality>,
    /// Ограничения и предостережения.
    pub restrictions: Vec<String>,
    /// Свободные заметки (в том числе `[ПРОВЕРИТЬ]`).
    #[serde(default)]
    pub notes: String,
}

impl DatasetDescriptor {
    /// Используется ли датасет на данном этапе.
    pub fn used_at(&self, stage: TrainStage) -> bool {
        self.stages.contains(&stage)
    }

    /// Годится ли датасет для открытого (в том числе коммерческого) релиза.
    pub fn release_safe(&self) -> bool {
        self.license.is_release_safe()
    }
}

// ---------------------------------------------------------------------------
// Каталог
// ---------------------------------------------------------------------------

/// Полный каталог датасетов из SPEC §7.
///
/// Все числа взяты из SPEC; там, где SPEC лицензию не фиксирует, стоит
/// [`License::Unverified`] с явной пометкой `[ПРОВЕРИТЬ]`.
pub fn catalogue() -> Vec<DatasetDescriptor> {
    vec![
        DatasetDescriptor {
            id: "fineweb2".into(),
            name: "FineWeb-2".into(),
            source_url: "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2".into(),
            license: License::OdcBy,
            size: DatasetSize {
                documents: Some(5_000_000_000),
                tokens: None,
                ..DatasetSize::default()
            },
            purpose: "Основной многоязычный текстовый претрейн, включая русский".into(),
            stages: vec![TrainStage::TextPretrain],
            modalities: vec![Modality::Text],
            restrictions: vec![
                "~5 млрд документов, >3 трлн слов — берём подвыборку по бюджету токенов".into(),
                "нужна дедупликация и фильтрация по языку до обучения".into(),
            ],
            notes: "[ПРОВЕРИТЬ] точная версия лицензии и правила атрибуции на странице датасета"
                .into(),
        },
        DatasetDescriptor {
            id: "fineweb_edu".into(),
            name: "FineWeb-Edu".into(),
            source_url: "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu".into(),
            license: License::OdcBy,
            size: DatasetSize {
                tokens: Some(1_300_000_000_000),
                ..DatasetSize::default()
            },
            purpose: "Образовательный срез текста: учебные объяснения и пошаговые решения".into(),
            stages: vec![TrainStage::TextPretrain, TrainStage::Sft],
            modalities: vec![Modality::Text],
            restrictions: vec![
                "~1.3 трлн токенов: в бюджет 20–200M токенов входит только узкая выборка".into(),
            ],
            notes: "[ПРОВЕРИТЬ] атрибуция ODC-BY при публикации подвыборки".into(),
        },
        DatasetDescriptor {
            id: "openwebmath".into(),
            name: "OpenWebMath".into(),
            source_url: "https://arxiv.org/abs/2310.06786".into(),
            license: License::OdcBy,
            size: DatasetSize {
                documents: Some(6_300_000),
                tokens: Some(14_700_000_000),
                ..DatasetSize::default()
            },
            purpose: "Математический претрейн: 6.3M документов, 14.7B токенов".into(),
            stages: vec![TrainStage::MathPretrain],
            modalities: vec![Modality::Text],
            restrictions: vec![
                "LaTeX/разметка требует нормализации перед токенизацией".into(),
                "риск переобучения на математику при высокой доле в смеси".into(),
            ],
            notes: String::new(),
        },
        DatasetDescriptor {
            id: "coco_captions".into(),
            name: "COCO Captions".into(),
            source_url: "https://cocodataset.org/".into(),
            license: License::Mixed {
                detail: "аннотации — CC BY 4.0; изображения — Flickr, условия у каждого свои"
                    .into(),
            },
            size: DatasetSize {
                images: Some(123_000),
                questions: Some(1_030_000),
                ..DatasetSize::default()
            },
            purpose: "Визуальное выравнивание: ~1.03M подписей к изображениям".into(),
            stages: vec![TrainStage::VisionAlignment],
            modalities: vec![Modality::Image, Modality::Text],
            restrictions: vec![
                "лицензия изображений неоднородна: для коммерческого релиза нужен аудит".into(),
            ],
            notes: "[ПРОВЕРИТЬ] перечень файлов с несовместимыми условиями".into(),
        },
        DatasetDescriptor {
            id: "visual_genome".into(),
            name: "Visual Genome".into(),
            source_url: "https://huggingface.co/datasets/ranjaykrishna/visual_genome".into(),
            license: License::Mixed {
                detail: "аннотации CC BY 4.0; изображения — Flickr".into(),
            },
            size: DatasetSize {
                images: Some(108_000),
                ..DatasetSize::default()
            },
            purpose: "Плотные аннотации сцен: ~35 объектов, 26 атрибутов, 21 отношение на \
                      изображение — основной корпус отношений (30–60K отобранных)"
                .into(),
            stages: vec![TrainStage::VisionAlignment, TrainStage::SpatialTraining],
            modalities: vec![Modality::Image, Modality::Text],
            restrictions: vec![
                "аннотации шумные: нужна фильтрация отношений по согласованности".into(),
                "21 отношение на изображение — прокси-разметка, не эталон геометрии".into(),
            ],
            notes: String::new(),
        },
        DatasetDescriptor {
            id: "clevr".into(),
            name: "CLEVR".into(),
            source_url: "https://arxiv.org/abs/1612.06890".into(),
            license: License::CcBy4,
            size: DatasetSize {
                images: Some(100_000),
                questions: Some(853_000),
                ..DatasetSize::default()
            },
            purpose: "Эталон пространственных/счётных вопросов на синтетике: 100K изображений \
                      (70K/15K/15K), ~1M вопросов (853K уникальных)"
                .into(),
            stages: vec![TrainStage::SpatialTraining, TrainStage::Benchmark],
            modalities: vec![Modality::Image, Modality::Text],
            restrictions: vec![
                "сплиты фиксированы авторами: test нельзя переносить в train".into(),
                "синтетика CoGenT проверяет обобщение по композиции атрибутов".into(),
            ],
            notes: "CC BY 4.0 (SPEC §7.3), CVPR 2017.".into(),
        },
        DatasetDescriptor {
            id: "vsr".into(),
            name: "VSR (Visual Spatial Reasoning)".into(),
            source_url: "https://arxiv.org/abs/2205.00363".into(),
            license: License::Unverified {
                detail: "условия публикации набора изображений требуют сверки".into(),
            },
            // Объём VSR в SPEC §7.3 не зафиксирован (указаны только 65 типов
            // отношений), поэтому счётчики не выдумываем.
            size: DatasetSize::default(),
            purpose: "Оценка 65 типов пространственных отношений (TACL'23)".into(),
            stages: vec![TrainStage::Benchmark],
            modalities: vec![Modality::Image, Modality::Text],
            restrictions: vec![
                "используется только как бенчмарк: обучение на нём запрещено методикой".into(),
            ],
            notes: "[ПРОВЕРИТЬ] лицензию перед публикацией таблиц с примерами".into(),
        },
        DatasetDescriptor {
            id: "mathspatial".into(),
            name: "MathSpatial (Corpus + Bench)".into(),
            source_url: "https://arxiv.org/abs/2602.11635".into(),
            license: License::CcByNcSa4,
            size: DatasetSize {
                questions: Some(10_000),
                diagrams: Some(26_000),
                ..DatasetSize::default()
            },
            purpose: "MathSpatial-Corpus 8 000 задач (тренировка) + MathSpatial-Bench 2 000 \
                      (оценка), 26K диаграмм".into(),
            stages: vec![
                TrainStage::SpatialTraining,
                TrainStage::Sft,
                TrainStage::Benchmark,
            ],
            modalities: vec![Modality::Diagram, Modality::Text],
            restrictions: vec![
                "CC BY-NC-SA 4.0: non-commercial — в коммерческом продукте использовать нельзя"
                    .into(),
                "share-alike: производные (в том числе дообученные веса) требуют той же лицензии"
                    .into(),
                "Corpus и Bench разделены авторами; смешивать нельзя".into(),
            ],
            notes: "Findings of EMNLP 2026 (aclanthology.org/2026.findings-emnlp.1292).".into(),
        },
        DatasetDescriptor {
            id: "solidgeo".into(),
            name: "SolidGeo".into(),
            source_url: "https://huggingface.co/datasets/SolidGeo/SolidGeo".into(),
            license: License::Unverified {
                detail: "лицензия не зафиксирована в SPEC §7.2 — проверить на HF".into(),
            },
            size: DatasetSize {
                questions: Some(3_113),
                ..DatasetSize::default()
            },
            purpose: "Стереометрия: 3 113 задач (NeurIPS 2025 Datasets & Benchmarks)".into(),
            stages: vec![TrainStage::SpatialTraining, TrainStage::Benchmark],
            modalities: vec![Modality::Diagram, Modality::Text],
            restrictions: vec![
                "малый объём: годится как eval и как источник стиля формулировок".into(),
            ],
            notes: "[ПРОВЕРИТЬ] лицензию и правила цитирования.".into(),
        },
        DatasetDescriptor {
            id: "mechvqa".into(),
            name: "MechVQA".into(),
            source_url: "https://arxiv.org/abs/2605.30794".into(),
            license: License::Unverified {
                detail: "публичный релиз 13 515 QA / 3 371 изображений, лицензия требует сверки"
                    .into(),
            },
            size: DatasetSize {
                images: Some(3_371),
                questions: Some(13_515),
                ..DatasetSize::default()
            },
            purpose: "Инженерное понимание: механические узлы, чертежи (ICML 2026)".into(),
            stages: vec![TrainStage::SpatialTraining, TrainStage::Benchmark],
            modalities: vec![Modality::Diagram, Modality::Image, Modality::Text],
            restrictions: vec![
                "малый объём изображений: перенос с синтетики проверяется, а не «добирается» \
                 этим набором".into(),
            ],
            notes: "github.com/xiaofengShi/MechVQA.".into(),
        },
        DatasetDescriptor {
            id: "ai2d".into(),
            name: "AI2D".into(),
            source_url: "https://allenai.org/data/diagrams".into(),
            license: License::Unverified {
                detail: "условия использования диаграмм AI2D нужно подтвердить".into(),
            },
            size: DatasetSize {
                diagrams: Some(5_000),
                questions: Some(15_000),
                ..DatasetSize::default()
            },
            purpose: "Диаграммы с вопросами: ~4.8–5K диаграмм, >15K вопросов".into(),
            stages: vec![TrainStage::SpatialTraining, TrainStage::Benchmark],
            modalities: vec![Modality::Diagram, Modality::Text],
            restrictions: vec![
                "диаграммы нарисованы людьми: стиль отличается от нашей синтетики".into(),
            ],
            notes: "[ПРОВЕРИТЬ] лицензию перед публикацией примеров.".into(),
        },
        DatasetDescriptor {
            id: "mathvista".into(),
            name: "MathVista".into(),
            source_url: "https://arxiv.org/abs/2310.02255".into(),
            license: License::Mixed {
                detail: "составной набор из 31 источника с разными лицензиями".into(),
            },
            size: DatasetSize {
                questions: Some(6_141),
                ..DatasetSize::default()
            },
            purpose: "Оценка математического и визуального рассуждения (6 141 пример, 31 \
                      источник)"
                .into(),
            stages: vec![TrainStage::Benchmark],
            modalities: vec![Modality::Diagram, Modality::Image, Modality::Text],
            restrictions: vec![
                "только benchmark: смешивание с train искажает сравнение с литературой".into(),
            ],
            notes: "Смешанные лицензии источников — публиковать только агрегированные метрики."
                .into(),
        },
    ]
}

/// Найти дескриптор по идентификатору.
pub fn find(id: &str) -> Option<DatasetDescriptor> {
    catalogue().into_iter().find(|d| d.id == id)
}

/// Датасеты, которые можно использовать на данном этапе.
pub fn for_stage(stage: TrainStage) -> Vec<DatasetDescriptor> {
    catalogue()
        .into_iter()
        .filter(|d| d.used_at(stage))
        .collect()
}

// ---------------------------------------------------------------------------
// Политика: утечки и лицензии
// ---------------------------------------------------------------------------

/// Ключ примера для проверки утечек.
///
/// `family` — идентификатор семейства (для синтетики — хеш семейства сцены,
/// SPEC §8.5): примеры одного семейства обязаны лежать в одном сплите.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExampleKey {
    /// Идентификатор датасета (`clevr`, `synthetic-blender`, ...).
    pub dataset: String,
    /// Идентификатор примера внутри датасета.
    pub id: u64,
    /// Признак семейства (сцена/шаблон/генератор).
    #[serde(default)]
    pub family: Option<u64>,
    /// Сплит, в котором пример реально находится.
    pub split: Split,
}

impl ExampleKey {
    /// Новый ключ.
    pub fn new(dataset: impl Into<String>, id: u64, split: Split) -> Self {
        Self {
            dataset: dataset.into(),
            id,
            family: None,
            split,
        }
    }

    /// Задать семейство.
    pub fn with_family(mut self, family: u64) -> Self {
        self.family = Some(family);
        self
    }
}

/// Запрет попадания test-примеров (и целых семейств) в train.
///
/// Почему семейства, а не только id: синтетика генерируется семействами сцен, и
/// даже разные `id` при одном семействе — это почти один и тот же пример
/// (SPEC §8.5). Проверка идёт по трём правилам:
///
/// 1. ни один `(dataset, id)` не встречается одновременно в train и eval;
/// 2. ни одно `(dataset, family)` не встречается одновременно в train и eval;
/// 3. внутри eval допустимы val и test вместе (это не утечка).
pub fn check_no_leakage(train: &[ExampleKey], eval: &[ExampleKey]) -> Result<()> {
    // Правило 1: пересечение по (dataset, id).
    let mut train_ids = std::collections::BTreeSet::new();
    for key in train {
        train_ids.insert((key.dataset.clone(), key.id));
    }
    let mut dupes = Vec::new();
    for key in eval {
        if train_ids.contains(&(key.dataset.clone(), key.id)) {
            dupes.push(format!("{}#{}", key.dataset, key.id));
        }
    }
    if !dupes.is_empty() {
        return Err(DataError::Leakage(format!(
            "примеры одновременно в train и eval: {}",
            dupes.join(", ")
        )));
    }

    // Правило 2: пересечение по (dataset, family).
    let mut train_families = std::collections::BTreeSet::new();
    for key in train {
        if let Some(family) = key.family {
            train_families.insert((key.dataset.clone(), family));
        }
    }
    let mut family_dupes = Vec::new();
    for key in eval {
        if let Some(family) = key.family {
            if train_families.contains(&(key.dataset.clone(), family)) {
                family_dupes.push(format!("{}/family={family}", key.dataset));
            }
        }
    }
    if !family_dupes.is_empty() {
        let mut unique = family_dupes.clone();
        unique.sort();
        unique.dedup();
        return Err(DataError::Leakage(format!(
            "семейства примеров разорваны между train и eval: {} \
             (SPEC §8.5: сплит назначается по семейству, а не по примеру)",
            unique.join(", ")
        )));
    }

    // Правило 3: сплиты внутри eval не должны маркироваться как train.
    if eval.iter().any(|k| k.split == Split::Train) {
        return Err(DataError::Leakage(
            "в списке eval есть примеры с маркером train".into(),
        ));
    }
    Ok(())
}

/// Режим релиза: от него зависит, какие лицензии допустимы.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseKind {
    /// Внутреннее исследование (можно всё, кроме нарушения NC в продукте).
    ResearchOnly,
    /// Открытая публикация датасета/весов.
    OpenRelease,
    /// Коммерческий продукт.
    Commercial,
}

impl ReleaseKind {
    /// Имя режима.
    pub fn name(&self) -> &'static str {
        match self {
            ReleaseKind::ResearchOnly => "research_only",
            ReleaseKind::OpenRelease => "open_release",
            ReleaseKind::Commercial => "commercial",
        }
    }
}

/// Набор политических проверок пайплайна.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyChecks;

impl PolicyChecks {
    /// Проверить, что test-примеры не попали в train.
    pub fn ensure_no_leakage(train: &[ExampleKey], eval: &[ExampleKey]) -> Result<()> {
        check_no_leakage(train, eval)
    }

    /// Проверить допустимость датасетов для выбранного режима релиза.
    ///
    /// Возвращает список предупреждений (не блокирующих), а блокирующие случаи
    /// отдаёт как ошибку: смешивать «нельзя» и «осторожно» в одном списке —
    /// значит потерять различие.
    pub fn check_licenses(
        datasets: &[DatasetDescriptor],
        release: ReleaseKind,
    ) -> Result<Vec<String>> {
        let mut warnings = Vec::new();
        let mut blockers = Vec::new();
        for dataset in datasets {
            let license = &dataset.license;
            match release {
                ReleaseKind::ResearchOnly => {
                    if matches!(license, License::Unverified { .. }) {
                        warnings.push(format!(
                            "{}: {} — для исследовательского прогона допустимо, \
                             но лицензию нужно подтвердить",
                            dataset.id,
                            license.note()
                        ));
                    }
                }
                ReleaseKind::OpenRelease => {
                    if !license.is_release_safe() {
                        blockers.push(format!("{}: {}", dataset.id, license.note()));
                    } else if license.is_share_alike() {
                        warnings.push(format!(
                            "{}: share-alike — производные придётся открыть под той же лицензией",
                            dataset.id
                        ));
                    }
                }
                ReleaseKind::Commercial => {
                    if !license.allows_commercial() {
                        blockers.push(format!(
                            "{}: {} — нельзя в коммерческом продукте",
                            dataset.id,
                            license.note()
                        ));
                    }
                }
            }
        }
        if !blockers.is_empty() {
            return Err(DataError::Dataset(format!(
                "режим {} запрещает: {}",
                release.name(),
                blockers.join("; ")
            )));
        }
        Ok(warnings)
    }

    /// Сводка по каталогу: сколько датасетов пригодно для каждого режима.
    pub fn summary(datasets: &[DatasetDescriptor]) -> Vec<(ReleaseKind, usize)> {
        [ReleaseKind::ResearchOnly, ReleaseKind::OpenRelease, ReleaseKind::Commercial]
            .into_iter()
            .map(|release| {
                let allowed = datasets
                    .iter()
                    .filter(|d| match release {
                        ReleaseKind::ResearchOnly => true,
                        ReleaseKind::OpenRelease => d.release_safe(),
                        ReleaseKind::Commercial => d.license.allows_commercial(),
                    })
                    .count();
                (release, allowed)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogue_ids_are_unique_and_sizes_are_set() {
        let catalog = catalogue();
        assert!(catalog.len() >= 10);
        let mut ids = std::collections::BTreeSet::new();
        for dataset in &catalog {
            assert!(ids.insert(dataset.id.clone()), "дубль id: {}", dataset.id);
            assert!(!dataset.purpose.trim().is_empty());
            assert!(!dataset.stages.is_empty());
            assert!(!dataset.modalities.is_empty());
            let size = &dataset.size;
            let total = size.images_or_zero()
                + size.tokens_or_zero()
                + size.questions.unwrap_or(0)
                + size.documents.unwrap_or(0)
                + size.diagrams.unwrap_or(0);
            // Для обучающих датасетов объём обязателен (иначе нельзя спланировать
            // бюджет), для benchmark-онли он может быть неизвестен.
            if dataset.stages.iter().any(|s| s.is_training()) {
                assert!(total > 0, "у {} нет ни одного счётчика объёма", dataset.id);
            }
        }
    }

    #[test]
    fn mathspatial_is_noncommercial() {
        let descriptor = find("mathspatial");
        assert!(descriptor.is_some());
        if let Some(descriptor) = descriptor {
            assert_eq!(descriptor.license, License::CcByNcSa4);
            assert!(!descriptor.license.allows_commercial());
            assert!(descriptor.license.is_share_alike());
            assert!(!descriptor.release_safe());
            let checks = PolicyChecks::check_licenses(&[descriptor], ReleaseKind::Commercial);
            assert!(checks.is_err());
        }
    }

    #[test]
    fn clevr_is_ok_for_open_release() {
        let descriptor = find("clevr");
        assert!(descriptor.is_some());
        if let Some(descriptor) = descriptor {
            let warnings = PolicyChecks::check_licenses(&[descriptor], ReleaseKind::OpenRelease);
            assert!(warnings.is_ok());
            if let Ok(warnings) = warnings {
                assert!(warnings.is_empty());
            }
        }
    }

    #[test]
    fn leakage_by_id_is_detected() {
        let train = vec![ExampleKey::new("clevr", 1, Split::Train).with_family(9)];
        let eval = vec![ExampleKey::new("clevr", 1, Split::Test).with_family(9)];
        assert!(check_no_leakage(&train, &eval).is_err());
    }

    #[test]
    fn leakage_by_family_is_detected_even_with_other_ids() {
        let train = vec![ExampleKey::new("synthetic-blender", 10, Split::Train).with_family(77)];
        let eval = vec![ExampleKey::new("synthetic-blender", 11, Split::Test).with_family(77)];
        assert!(check_no_leakage(&train, &eval).is_err());
    }

    #[test]
    fn disjoint_splits_pass() {
        let train = vec![
            ExampleKey::new("clevr", 1, Split::Train).with_family(1),
            ExampleKey::new("clevr", 2, Split::Train).with_family(2),
        ];
        let eval = vec![
            ExampleKey::new("clevr", 3, Split::Val).with_family(3),
            ExampleKey::new("clevr", 4, Split::Test).with_family(4),
        ];
        assert!(check_no_leakage(&train, &eval).is_ok());
    }

    #[test]
    fn eval_marked_as_train_is_rejected() {
        let train: Vec<ExampleKey> = Vec::new();
        let eval = vec![ExampleKey::new("clevr", 5, Split::Train)];
        assert!(check_no_leakage(&train, &eval).is_err());
    }
}
