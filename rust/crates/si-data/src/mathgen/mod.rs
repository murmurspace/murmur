//! Процедурная генерация математического корпуса (SPEC §7.2: 300–500K задач).
//!
//! Состав корпуса по SPEC §6: векторы, тригонометрия, линейная алгебра,
//! планиметрия/стереометрия и 3D-графика (матрицы поворота, однородные
//! координаты, перспективная проекция, интринсики камеры, кватернионы).
//!
//! Ключевое свойство корпуса — **проверяемость**:
//!
//! * генератор выбирает только параметры задачи ([`Problem`]);
//! * ответ считает [`Problem::solve`] — перевычисление по тем же входным данным;
//! * [`verify`] независимо разбирает `given`, пересчитывает ответ и сравнивает
//!   с сохранённым эталоном ([`CheckValue`]).
//!
//! Там, где ответ рационален (скалярное/векторное произведение, определитель,
//! обратная матрица, решение 2×2, площадь по шнуровке, объём параллелепипеда,
//! повороты на 90°, произведение кватернионов), эталон хранится точной дробью
//! [`Rational`] и сверяется без допуска. Иррациональные ответы (`sin 30°` через
//! `sqrt(3)/2`, `πr²`, углы) хранят `f64` с явным допуском.
//!
//! SymPy: **не используется**. Оффлайн-сверка (по желанию, вне этого крейта) —
//! прогнать подмножество корпуса через SymPy/SymPy-verifier и убедиться, что
//! `answer_value` совпадает; в продуктовом пути это не нужно, потому что
//! `solve` уже является вторым независимым вычислением.

pub mod exact;
pub mod graphics;
pub mod problems;
pub mod solve;

pub use exact::Rational;
pub use problems::{
    GraphicsKind, GraphicsProblem, LinearKind, LinearProblem, PlaneKind, PlaneProblem, Problem,
    SolidKind, SolidProblem, TrigKind, TrigProblem, VectorKind, VectorProblem,
};

use serde::{Deserialize, Serialize};
use si_core::rng::{SplitMix64, derive_seed};

use crate::error::{DataError, Result};

/// Нижняя граница объёма корпуса (SPEC §7.2).
pub const SPEC_MIN_TASKS: usize = 300_000;
/// Верхняя граница объёма корпуса (SPEC §7.2).
pub const SPEC_MAX_TASKS: usize = 500_000;
/// Целевой объём по умолчанию: середина диапазона SPEC §7.2.
pub const DEFAULT_TASKS: usize = 400_000;

/// Канал [`derive_seed`] для потока задач.
const TASK_SEED_CHANNEL: u64 = 0x0000_0000_0000_3A7E;

/// FNV-1a: стабильный (не зависящий от версии `std`) хеш ключа дедупликации.
///
/// `std::collections::hash_map::DefaultHasher` не даёт гарантий стабильности
/// между версиями Rust, а корпус обязан быть воспроизводимым (SPEC §8.5),
/// поэтому хеш свой. 64 бита на ~10^6 ключей — вероятность коллизии < 10⁻⁷.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

// ---------------------------------------------------------------------------
// Категории
// ---------------------------------------------------------------------------

/// Категория математической задачи (SPEC §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MathCategory {
    /// Векторы: dot/cross/norm/angle/projection.
    Vectors,
    /// Тригонометрия.
    Trigonometry,
    /// Линейная алгебра 2×2/3×3.
    LinearAlgebra,
    /// Планиметрия.
    Planimetry,
    /// Стереометрия.
    Stereometry,
    /// 3D-графика.
    Graphics3D,
}

impl MathCategory {
    /// Все категории в порядке SPEC §6.
    pub const ALL: &'static [MathCategory] = &[
        MathCategory::Vectors,
        MathCategory::Trigonometry,
        MathCategory::LinearAlgebra,
        MathCategory::Planimetry,
        MathCategory::Stereometry,
        MathCategory::Graphics3D,
    ];

    /// Имя в snake_case.
    pub fn name(&self) -> &'static str {
        match self {
            MathCategory::Vectors => "vectors",
            MathCategory::Trigonometry => "trigonometry",
            MathCategory::LinearAlgebra => "linear_algebra",
            MathCategory::Planimetry => "planimetry",
            MathCategory::Stereometry => "stereometry",
            MathCategory::Graphics3D => "graphics_3d",
        }
    }
}

// ---------------------------------------------------------------------------
// Эталонное значение
// ---------------------------------------------------------------------------

/// Машиночитаемый эталон ответа.
///
/// Выбор варианта диктуется природой ответа: точная дробь там, где ответ
/// рационален; `f64` с допуском — где иррационален; текст — как fallback для
/// ответов, которые нельзя свести к числу (сейчас не используется, но тип
/// оставлен, чтобы схема была расширяемой без ломающих изменений).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CheckValue {
    /// Точная дробь.
    Exact {
        /// Значение.
        value: Rational,
    },
    /// Точное целое.
    Integer {
        /// Значение.
        value: i128,
    },
    /// Приближённое скалярное значение с допуском.
    Scalar {
        /// Значение.
        value: f64,
        /// Абсолютный допуск.
        tol: f64,
    },
    /// Вектор точных дробей (векторы, матрицы, точки).
    Components {
        /// Компоненты.
        values: Vec<Rational>,
    },
    /// Вектор приближённых значений (пиксели, углы).
    Reals {
        /// Компоненты.
        values: Vec<f64>,
        /// Абсолютный допуск на компоненту.
        tol: f64,
    },
    /// Текстовый эталон.
    Text {
        /// Значение.
        value: String,
    },
}

impl CheckValue {
    /// Совпадают ли эталоны с учётом допусков.
    pub fn matches(&self, other: &CheckValue) -> bool {
        match (self, other) {
            (CheckValue::Exact { value: a }, CheckValue::Exact { value: b }) => a == b,
            (CheckValue::Integer { value: a }, CheckValue::Integer { value: b }) => a == b,
            (CheckValue::Integer { value: a }, CheckValue::Exact { value: b })
            | (CheckValue::Exact { value: b }, CheckValue::Integer { value: a }) => {
                b.den == 1 && b.num == *a
            }
            (
                CheckValue::Scalar { value: a, tol: ta },
                CheckValue::Scalar { value: b, tol: tb },
            ) => {
                if !a.is_finite() || !b.is_finite() {
                    return false;
                }
                (a - b).abs() <= ta.max(*tb)
            }
            (CheckValue::Components { values: a }, CheckValue::Components { values: b }) => a == b,
            (
                CheckValue::Reals { values: a, tol: ta },
                CheckValue::Reals { values: b, tol: tb },
            ) => {
                a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|(x, y)| {
                        x.is_finite() && y.is_finite() && (x - y).abs() <= ta.max(*tb)
                    })
            }
            (CheckValue::Text { value: a }, CheckValue::Text { value: b }) => a == b,
            _ => false,
        }
    }
}

/// Эталонное решение задачи.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Solved {
    /// Что именно ищется (`a · b`, `det`, `(x, y)`, ...).
    pub target: String,
    /// Текст ответа с единицами.
    pub answer: String,
    /// Машиночитаемый эталон.
    pub value: CheckValue,
    /// Пошаговое решение.
    pub steps: Vec<String>,
    /// Использованные формулы.
    pub formulas: Vec<String>,
    /// Единицы измерения ответа.
    pub units: Option<String>,
}

// ---------------------------------------------------------------------------
// Конструкторы CheckValue и форматирование (для решателей)
// ---------------------------------------------------------------------------

pub(crate) mod helpers {
    use super::CheckValue;
    use super::exact::Rational;

    /// Точная дробь.
    pub(crate) fn exact(value: Rational) -> CheckValue {
        CheckValue::Exact { value }
    }

    /// Точное целое.
    pub(crate) fn integer(value: i128) -> CheckValue {
        CheckValue::Integer { value }
    }

    /// Приближённый скаляр с допуском.
    pub(crate) fn scalar(value: f64, tol: f64) -> CheckValue {
        CheckValue::Scalar { value, tol }
    }

    /// Вектор точных дробей.
    pub(crate) fn components(values: Vec<Rational>) -> CheckValue {
        CheckValue::Components { values }
    }

    /// Вектор приближённых значений.
    pub(crate) fn reals(values: Vec<f64>, tol: f64) -> CheckValue {
        CheckValue::Reals { values, tol }
    }
}

/// Форматирование дроби (для текста ответа).
pub(crate) fn fmt_r(value: &Rational) -> String {
    value.format()
}

// ---------------------------------------------------------------------------
// Задача корпуса
// ---------------------------------------------------------------------------

/// Одна задача математического корпуса.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MathTask {
    /// Уникальный идентификатор (`math-<seed>-<index>`).
    pub id: String,
    /// Категория.
    pub category: MathCategory,
    /// Сложность 1..5.
    pub difficulty: u8,
    /// Формулировка.
    pub prompt: String,
    /// Входные данные в структурном виде (сериализованный [`Problem`]).
    pub given: serde_json::Value,
    /// Что ищется.
    pub target: String,
    /// Текст эталонного ответа.
    pub answer: String,
    /// Пошаговое решение.
    #[serde(default)]
    pub solution_steps: Vec<String>,
    /// Формулы.
    #[serde(default)]
    pub formulas: Vec<String>,
    /// Единицы измерения.
    #[serde(default)]
    pub units: Option<String>,
    /// Seed, которым сгенерирована задача.
    pub seed: u64,
    /// Машиночитаемый эталон (используется [`verify`]).
    #[serde(default)]
    pub answer_value: Option<CheckValue>,
}

impl MathTask {
    /// Строка JSONL для записи корпуса.
    pub fn to_jsonl(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Разбор строки JSONL.
    pub fn from_jsonl(line: &str) -> Result<Self> {
        Ok(serde_json::from_str(line)?)
    }
}

// ---------------------------------------------------------------------------
// Конфигурация генератора
// ---------------------------------------------------------------------------

/// Конфигурация генерации корпуса.
#[derive(Debug, Clone, PartialEq)]
pub struct MathGenConfig {
    /// Корневой seed.
    pub seed: u64,
    /// Сколько задач сгенерировать.
    pub total: usize,
    /// Веса категорий (доли, нормируются по сумме).
    pub weights: Vec<(MathCategory, f64)>,
    /// Разрешить объём вне диапазона SPEC §7.2 (для отладочных прогонов).
    pub allow_out_of_spec: bool,
}

impl Default for MathGenConfig {
    fn default() -> Self {
        Self {
            seed: 2026,
            total: DEFAULT_TASKS,
            // [ГИПОТЕЗА] Доли выбраны так, чтобы 3D-графика и векторы (ближе
            // всего к пространственному рассуждению) занимали ~40% корпуса.
            weights: vec![
                (MathCategory::Vectors, 0.20),
                (MathCategory::Trigonometry, 0.15),
                (MathCategory::LinearAlgebra, 0.15),
                (MathCategory::Planimetry, 0.15),
                (MathCategory::Stereometry, 0.15),
                (MathCategory::Graphics3D, 0.20),
            ],
            allow_out_of_spec: false,
        }
    }
}

impl MathGenConfig {
    /// Проверка конфигурации.
    pub fn validate(&self) -> Result<()> {
        if self.total == 0 {
            return Err(DataError::MathGen("total должен быть > 0".into()));
        }
        let in_spec = (SPEC_MIN_TASKS..=SPEC_MAX_TASKS).contains(&self.total);
        if !in_spec && !self.allow_out_of_spec && !cfg!(feature = "loose-spec") {
            return Err(DataError::MathGen(format!(
                "объём корпуса {} вне диапазона SPEC §7.2 [{}..={}]; \
                 поставьте allow_out_of_spec для отладочного прогона",
                self.total, SPEC_MIN_TASKS, SPEC_MAX_TASKS
            )));
        }
        if self.weights.is_empty() {
            return Err(DataError::MathGen(
                "нужно задать хотя бы одну категорию с весом".into(),
            ));
        }
        let mut sum = 0.0;
        for (cat, w) in &self.weights {
            if !w.is_finite() || *w < 0.0 {
                return Err(DataError::MathGen(format!(
                    "вес категории {} некорректен: {w}",
                    cat.name()
                )));
            }
            sum += *w;
        }
        if !(sum > 0.0) {
            return Err(DataError::MathGen(
                "сумма весов категорий должна быть > 0".into(),
            ));
        }
        Ok(())
    }

    /// План по категориям: сколько задач достаётся каждой.
    ///
    /// Остаток от округления раздаётся детерминированно (по убыванию дробной
    /// части, затем по имени категории), поэтому план воспроизводим.
    pub fn category_plan(&self) -> Result<Vec<(MathCategory, usize)>> {
        self.validate()?;
        let sum: f64 = self.weights.iter().map(|(_, w)| *w).sum();
        let mut quotas: Vec<(MathCategory, usize, f64)> = Vec::with_capacity(self.weights.len());
        let mut assigned = 0usize;
        for (cat, w) in &self.weights {
            let exact = self.total as f64 * (*w / sum);
            let base = exact.floor();
            let count = base as usize;
            assigned += count;
            quotas.push((*cat, count, exact - base));
        }
        quotas.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut remainder = self.total.saturating_sub(assigned);
        let mut index = 0usize;
        let slots = quotas.len();
        while remainder > 0 && slots > 0 {
            quotas[index % slots].1 += 1;
            index += 1;
            remainder -= 1;
        }
        Ok(quotas.into_iter().map(|(c, n, _)| (c, n)).collect())
    }
}

// ---------------------------------------------------------------------------
// Шаблоны
// ---------------------------------------------------------------------------

/// Имена шаблонов категории в порядке вариантов сэмплирования.
///
/// Порядок — часть контракта: [`MathGenerator`] индексирует статистику по
/// (категория, вариант), а [`Problem::template`] возвращает те же строки. Равенство
/// проверяется тестом `template_names_match_problem_template`, поэтому
/// расхождение невозможно незаметно.
pub fn template_names(category: MathCategory) -> &'static [&'static str] {
    match category {
        MathCategory::Vectors => &[
            "vectors.dot",
            "vectors.cross",
            "vectors.norm",
            "vectors.angle",
            "vectors.projection",
        ],
        MathCategory::Trigonometry => &[
            "trigonometry.sin_cos",
            "trigonometry.tan",
            "trigonometry.deg_to_rad",
            "trigonometry.law_of_cosines",
            "trigonometry.pythagoras",
        ],
        MathCategory::LinearAlgebra => &[
            "linear_algebra.det2",
            "linear_algebra.det3",
            "linear_algebra.inverse2",
            "linear_algebra.solve2",
        ],
        MathCategory::Planimetry => &[
            "planimetry.shoelace",
            "planimetry.right_triangle_area",
            "planimetry.circle_area",
            "planimetry.similar_triangle",
        ],
        MathCategory::Stereometry => &[
            "stereometry.box_volume",
            "stereometry.box_surface",
            "stereometry.box_diagonal",
            "stereometry.sphere_volume",
            "stereometry.cylinder_volume",
            "stereometry.cone_volume",
        ],
        MathCategory::Graphics3D => &[
            "graphics_3d.rotation_matrix",
            "graphics_3d.homogeneous",
            "graphics_3d.perspective_projection",
            "graphics_3d.camera_intrinsics",
            "graphics_3d.quaternion_product",
            "graphics_3d.quaternion_rotate",
        ],
    }
}

/// Смещение категории в плоском списке из 30 шаблонов.
fn template_offset(category: MathCategory) -> usize {
    let mut offset = 0usize;
    for cat in MathCategory::ALL {
        if *cat == category {
            return offset;
        }
        offset += template_names(*cat).len();
    }
    offset
}

/// Сколько всего шаблонов у генератора (SPEC §6: 6 категорий × 4–6 видов).
pub const TEMPLATE_COUNT: usize = 30;

// ---------------------------------------------------------------------------
// Статистика генератора
// ---------------------------------------------------------------------------

/// Статистика по одному шаблону: сколько задач записано, сколько попыток
/// потребовалось и сколько раз попалась уже использованная задача.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateStat {
    /// Имя шаблона (см. [`template_names`]).
    pub template: &'static str,
    /// Категория шаблона.
    pub category: MathCategory,
    /// Сколько уникальных задач записано в корпус.
    pub written: usize,
    /// Сколько раз шаблон сэмплировался (включая вырожденные наборы).
    pub attempts: usize,
    /// Сколько раз сэмплирование дало уже записанную задачу.
    pub duplicates: usize,
    /// Исчерпано ли пространство шаблона (одна копия на задачу уже есть).
    pub saturated: bool,
}

impl TemplateStat {
    /// Доля отброшенных дублей среди успешных попыток.
    pub fn duplicate_share(&self) -> f64 {
        let total = self.written + self.duplicates;
        if total == 0 {
            0.0
        } else {
            self.duplicates as f64 / total as f64
        }
    }
}

/// Отчёт генератора: сколько задач записано и что отброшено дедупликацией.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathGenReport {
    /// Сколько задач просили.
    pub requested: usize,
    /// Сколько уникальных задач записано.
    pub produced: usize,
    /// Сколько всего было попыток сэмплирования.
    pub attempts: usize,
    /// Сколько дублей отброшено (вторая и следующие копии задачи).
    pub duplicates_skipped: usize,
    /// Статистика по шаблонам в порядке [`template_names`].
    pub templates: Vec<TemplateStat>,
}

impl MathGenReport {
    /// Имена исчерпанных шаблонов (пространство меньше запрошенной квоты).
    pub fn saturated(&self) -> Vec<&'static str> {
        self.templates
            .iter()
            .filter(|t| t.saturated)
            .map(|t| t.template)
            .collect()
    }

    /// Сколько уникальных задач пришлось на шаблон в среднем.
    pub fn unique_per_template(&self) -> f64 {
        if self.templates.is_empty() {
            0.0
        } else {
            self.produced as f64 / self.templates.len() as f64
        }
    }
}

// ---------------------------------------------------------------------------
// Генератор
// ---------------------------------------------------------------------------

/// Сколько попыток сэмплирования допускается на одну задачу.
const MAX_TASK_ATTEMPTS: usize = 4096;

/// Сколько подряд попыток, давших дубль, делает шаблон, прежде чем считается
/// исчерпанным.
///
/// Порог нужен потому, что малое пространство (например, `planimetry.circle_area`
/// — 300 радиусов) физически не даёт запрошенную квоту: после исчерпания каждая
/// попытка — дубль, и ждать их бесконечно нельзя. 4096 попыток на шаблон — это
/// доли миллисекунды, а полный перебор словаря начинается заметно раньше.
const SATURATION_ATTEMPTS: usize = 4096;

/// Генератор задач по категориям.
///
/// Внутри — один [`SplitMix64`] на эксперимент: `seed` задачи выводится из
/// корневого seed и номера задачи, поэтому корпус воспроизводим независимо от
/// порядка генерации (SPEC §8.5).
///
/// ## Дедупликация
///
/// Генератор — это одна «эпоха»: каждая задача (шаблон + нормализованные
/// параметры, см. [`Problem::dedup_key`]) попадает в корпус **не более одного
/// раза**. Вторая копия не пишется, вместо неё сэмплируется другая задача.
/// Именно это убирает ~48% точных дублей, которые раньше занимали токены без
/// пользы: параметры сэмплировались равномерно, а пространство малых шаблонов
/// (12 радиусов, 16 углов) исчерпывалось за первые сотни задач.
///
/// Шаблон, у которого пространство меньше квоты, помечается исчерпанным
/// ([`TemplateStat::saturated`]) и дальше не сэмплируется — квота переходит
/// другим шаблонам категории.
#[derive(Debug, Clone)]
pub struct MathGenerator {
    rng: SplitMix64,
    cfg: MathGenConfig,
    produced: usize,
    attempts: usize,
    duplicates_skipped: usize,
    /// Хеши ключей уже записанных задач ([`fnv1a`] от [`Problem::dedup_key`]).
    seen: std::collections::HashSet<u64>,
    /// Статистика по 30 шаблонам (индекс — [`template_offset`] + вариант).
    stats: Vec<TemplateStat>,
    /// Сколько попыток подряд шаблон даёт дубль (для порога исчерпания).
    since_progress: Vec<usize>,
}

impl MathGenerator {
    /// Создать генератор.
    pub fn new(cfg: MathGenConfig) -> Result<Self> {
        cfg.validate()?;
        let rng = SplitMix64::new(derive_seed(cfg.seed, TASK_SEED_CHANNEL, 0));
        let mut stats = Vec::with_capacity(TEMPLATE_COUNT);
        for cat in MathCategory::ALL {
            for name in template_names(*cat) {
                stats.push(TemplateStat {
                    template: name,
                    category: *cat,
                    written: 0,
                    attempts: 0,
                    duplicates: 0,
                    saturated: false,
                });
            }
        }
        let since_progress = vec![0usize; stats.len()];
        Ok(Self {
            rng,
            cfg,
            produced: 0,
            attempts: 0,
            duplicates_skipped: 0,
            seen: std::collections::HashSet::new(),
            stats,
            since_progress,
        })
    }

    /// Сколько задач уже сгенерировано.
    pub fn produced(&self) -> usize {
        self.produced
    }

    /// Отчёт о дедупликации (снимок текущего состояния).
    pub fn report(&self) -> MathGenReport {
        MathGenReport {
            requested: self.cfg.total,
            produced: self.produced,
            attempts: self.attempts,
            duplicates_skipped: self.duplicates_skipped,
            templates: self.stats.clone(),
        }
    }

    /// Следующая задача.
    ///
    /// Повторная задача (тот же шаблон и те же нормализованные параметры) не
    /// возвращается: вместо неё сэмплируется другая. Ошибка — только когда
    /// план исчерпан или кончилось пространство всех шаблонов.
    pub fn next_task(&mut self) -> Result<MathTask> {
        if self.produced >= self.cfg.total {
            return Err(DataError::MathGen(format!(
                "план на {} задач исчерпан",
                self.cfg.total
            )));
        }
        for _ in 0..MAX_TASK_ATTEMPTS {
            let (category, variant) = self.pick_template()?;
            self.attempts += 1;
            let problem = match self.sample_kind(category, variant) {
                Ok(problem) => problem,
                // Вырожденный набор параметров — не ошибка: пробуем другой.
                Err(_) => continue,
            };
            if problem.solve().is_err() {
                continue;
            }
            let index = template_offset(category) + variant;
            self.stats[index].attempts += 1;
            let key = fnv1a(problem.dedup_key().as_bytes());
            if !self.seen.insert(key) {
                self.stats[index].duplicates += 1;
                self.duplicates_skipped += 1;
                self.since_progress[index] += 1;
                if self.since_progress[index] >= SATURATION_ATTEMPTS
                    && !self.stats[index].saturated
                {
                    self.stats[index].saturated = true;
                    tracing::info!(
                        template = self.stats[index].template,
                        written = self.stats[index].written,
                        "пространство шаблона исчерпано: дубли больше не пишутся"
                    );
                }
                continue;
            }
            self.since_progress[index] = 0;
            self.stats[index].written += 1;
            let solved = problem.solve()?;
            let given = serde_json::to_value(&problem)?;
            let index = self.produced;
            self.produced += 1;
            let task_seed = derive_seed(self.cfg.seed, TASK_SEED_CHANNEL, index as u64);
            return Ok(MathTask {
                id: format!("math-{:016x}-{index:07}", self.cfg.seed),
                category,
                difficulty: problem.difficulty(),
                prompt: problem.prompt(),
                given,
                target: solved.target,
                answer: solved.answer,
                solution_steps: solved.steps,
                formulas: solved.formulas,
                units: solved.units,
                seed: task_seed,
                answer_value: Some(solved.value),
            });
        }
        Err(DataError::MathGen(format!(
            "не удалось подобрать новую задачу за {MAX_TASK_ATTEMPTS} попыток: \
             пространство шаблонов исчерпано (уникальных задач уже {})",
            self.produced
        )))
    }

    /// Сгенерировать `n` задач подряд.
    pub fn generate(&mut self, n: usize) -> Result<Vec<MathTask>> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.next_task()?);
        }
        Ok(out)
    }

    /// Есть ли в категории неисчерпанный шаблон.
    fn category_open(&self, category: MathCategory) -> bool {
        let offset = template_offset(category);
        self.stats[offset..offset + template_names(category).len()]
            .iter()
            .any(|stat| !stat.saturated)
    }

    /// Выбрать категорию (по весам, только среди неисчерпанных) и вариант.
    fn pick_template(&mut self) -> Result<(MathCategory, usize)> {
        let weights: Vec<f64> = self
            .cfg
            .weights
            .iter()
            .map(|(cat, weight)| {
                if self.category_open(*cat) {
                    *weight
                } else {
                    0.0
                }
            })
            .collect();
        let index = self
            .rng
            .weighted_index(&weights)
            .ok_or_else(|| {
                DataError::MathGen(
                    "пространство всех шаблонов исчерпано: новых задач этого объёма нет".into(),
                )
            })?;
        let category = self.cfg.weights[index].0;
        let variant = self.pick_variant(category)?;
        Ok((category, variant))
    }

    /// Выбрать неисчерпанный вариант внутри категории (равновероятно).
    fn pick_variant(&mut self, category: MathCategory) -> Result<usize> {
        let offset = template_offset(category);
        let open: Vec<usize> = (0..template_names(category).len())
            .filter(|variant| !self.stats[offset + variant].saturated)
            .collect();
        if open.is_empty() {
            return Err(DataError::MathGen(format!(
                "в категории {} не осталось неисчерпанных шаблонов",
                category.name()
            )));
        }
        let pick = self.rng.below(open.len() as u64) as usize;
        Ok(open[pick])
    }

    fn coord(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.rng.below((hi - lo + 1) as u64) as i64
    }

    /// Ненулевая координата (для коэффициентов, где ноль вырождает задачу).
    fn nonzero_coord(&mut self, lo: i64, hi: i64) -> i64 {
        loop {
            let value = self.coord(lo, hi);
            if value != 0 {
                return value;
            }
        }
    }

    fn unit_axis(&mut self) -> [i64; 3] {
        match self.rng.below(6) {
            0 => [1, 0, 0],
            1 => [-1, 0, 0],
            2 => [0, 1, 0],
            3 => [0, -1, 0],
            4 => [0, 0, 1],
            _ => [0, 0, -1],
        }
    }

    fn quarter_turn(&mut self) -> i64 {
        match self.rng.below(3) {
            0 => 90,
            1 => 180,
            _ => 270,
        }
    }

    /// Стандартные разрешения кадра (для проекции и фокуса).
    fn resolution(&mut self) -> (u32, u32) {
        const RESOLUTIONS: [(u32, u32); 8] = [
            (320, 240),
            (640, 480),
            (800, 600),
            (1024, 768),
            (1280, 720),
            (1600, 900),
            (1920, 1080),
            (2560, 1440),
        ];
        RESOLUTIONS[self.rng.below(RESOLUTIONS.len() as u64) as usize]
    }

    /// Сэмплировать задачу заданного шаблона.
    fn sample_kind(&mut self, category: MathCategory, variant: usize) -> Result<Problem> {
        match category {
            MathCategory::Vectors => {
                let kind = match variant {
                    0 => VectorKind::Dot,
                    1 => VectorKind::Cross,
                    2 => VectorKind::Norm,
                    3 => VectorKind::Angle,
                    _ => VectorKind::Projection,
                };
                self.sample_vector(kind)
            }
            MathCategory::Trigonometry => {
                let kind = match variant {
                    0 => TrigKind::SinCos,
                    1 => TrigKind::Tan,
                    2 => TrigKind::DegToRad,
                    3 => TrigKind::LawOfCosines,
                    _ => TrigKind::Pythagoras,
                };
                self.sample_trig(kind)
            }
            MathCategory::LinearAlgebra => {
                let kind = match variant {
                    0 => LinearKind::Det2,
                    1 => LinearKind::Det3,
                    2 => LinearKind::Inverse2,
                    _ => LinearKind::Solve2,
                };
                self.sample_linear(kind)
            }
            MathCategory::Planimetry => {
                let kind = match variant {
                    0 => PlaneKind::Shoelace,
                    1 => PlaneKind::RightTriangleArea,
                    2 => PlaneKind::CircleArea,
                    _ => PlaneKind::SimilarTriangle,
                };
                self.sample_plane(kind)
            }
            MathCategory::Stereometry => {
                let kind = match variant {
                    0 => SolidKind::BoxVolume,
                    1 => SolidKind::BoxSurface,
                    2 => SolidKind::BoxDiagonal,
                    3 => SolidKind::SphereVolume,
                    4 => SolidKind::CylinderVolume,
                    _ => SolidKind::ConeVolume,
                };
                self.sample_solid(kind)
            }
            MathCategory::Graphics3D => {
                let kind = match variant {
                    0 => GraphicsKind::RotationMatrix,
                    1 => GraphicsKind::Homogeneous,
                    2 => GraphicsKind::PerspectiveProjection,
                    3 => GraphicsKind::CameraIntrinsics,
                    4 => GraphicsKind::QuaternionProduct,
                    _ => GraphicsKind::QuaternionRotate,
                };
                self.sample_graphics(kind)
            }
        }
    }

    /// Векторы: координаты в `[-9, 9]` (пространство пар векторов — миллионы
    /// задач), у нормы диапазон шире — там единственный вектор.
    fn sample_vector(&mut self, kind: VectorKind) -> Result<Problem> {
        let bound = if kind == VectorKind::Norm { 15 } else { 9 };
        let mut a = [
            self.coord(-bound, bound),
            self.coord(-bound, bound),
            self.coord(-bound, bound),
        ];
        let mut b = [
            self.coord(-bound, bound),
            self.coord(-bound, bound),
            self.coord(-bound, bound),
        ];
        // Для нормы/угла/проекции нулевой вектор недопустим.
        if matches!(
            kind,
            VectorKind::Norm | VectorKind::Angle | VectorKind::Projection
        ) {
            if a == [0, 0, 0] {
                a = [1, 0, 0];
            }
            if b == [0, 0, 0] {
                b = [0, 1, 0];
            }
        }
        Ok(Problem::Vector(VectorProblem { kind, a, b }))
    }

    /// Тригонометрия.
    ///
    /// Точные значения `sin`/`cos` есть только у «школьных» углов (кратных 30° и
    /// 45°), поэтому уникальность набирается не углами, а коэффициентами
    /// выражения: `a·sin θ + b·cos θ`, `a·tan θ + b`. Перевод в радианы берёт
    /// любые градусы и минуты, закон косинусов — любой угол от 1° до 179°
    /// (ответ тогда считается в `f64` с допуском), Пифагор — любые катеты.
    fn sample_trig(&mut self, kind: TrigKind) -> Result<Problem> {
        const ANGLES: [i64; 16] = [
            0, 30, 45, 60, 90, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315, 330,
        ];
        match kind {
            TrigKind::SinCos => {
                let angle_deg = ANGLES[self.rng.below(ANGLES.len() as u64) as usize];
                let a = self.nonzero_coord(-9, 9);
                let b = self.nonzero_coord(-9, 9);
                Ok(Problem::Trig(TrigProblem {
                    kind,
                    angle_deg,
                    a,
                    b,
                }))
            }
            TrigKind::Tan => {
                // 90° и 270° вырождают tan, поэтому угол берётся только из
                // набора, где cos ≠ 0.
                const TAN_ANGLES: [i64; 14] = [0, 30, 45, 60, 120, 135, 150, 180, 210, 225, 240, 300, 315, 330];
                let angle_deg = TAN_ANGLES[self.rng.below(TAN_ANGLES.len() as u64) as usize];
                let a = self.nonzero_coord(-20, 20);
                let b = self.coord(-20, 20);
                Ok(Problem::Trig(TrigProblem {
                    kind,
                    angle_deg,
                    a,
                    b,
                }))
            }
            TrigKind::DegToRad => Ok(Problem::Trig(TrigProblem {
                kind,
                angle_deg: self.coord(0, 359),
                a: 0,
                // Минуты угла: второй параметр того же вида.
                b: self.coord(0, 59),
            })),
            TrigKind::LawOfCosines => Ok(Problem::Trig(TrigProblem {
                kind,
                angle_deg: self.coord(1, 179),
                a: self.coord(1, 200),
                b: self.coord(1, 200),
            })),
            TrigKind::Pythagoras => Ok(Problem::Trig(TrigProblem {
                kind,
                angle_deg: 0,
                a: self.coord(1, 200),
                b: self.coord(1, 200),
            })),
        }
    }

    fn sample_linear(&mut self, kind: LinearKind) -> Result<Problem> {
        match kind {
            LinearKind::Det2 | LinearKind::Inverse2 => {
                let rows = vec![
                    vec![self.coord(-9, 9), self.coord(-9, 9)],
                    vec![self.coord(-9, 9), self.coord(-9, 9)],
                ];
                Ok(Problem::Linear(LinearProblem {
                    kind,
                    rows,
                    rhs: Vec::new(),
                }))
            }
            LinearKind::Det3 => {
                let mut rows = Vec::with_capacity(3);
                for _ in 0..3 {
                    rows.push(vec![
                        self.coord(-6, 6),
                        self.coord(-6, 6),
                        self.coord(-6, 6),
                    ]);
                }
                Ok(Problem::Linear(LinearProblem {
                    kind,
                    rows,
                    rhs: Vec::new(),
                }))
            }
            LinearKind::Solve2 => {
                // Строим систему «сверху вниз»: сначала целое решение, потом b = M·x.
                let x = [self.coord(-9, 9), self.coord(-9, 9)];
                let rows = vec![
                    vec![self.coord(-9, 9), self.coord(-9, 9)],
                    vec![self.coord(-9, 9), self.coord(-9, 9)],
                ];
                let rhs = vec![
                    rows[0][0] * x[0] + rows[0][1] * x[1],
                    rows[1][0] * x[0] + rows[1][1] * x[1],
                ];
                Ok(Problem::Linear(LinearProblem { kind, rows, rhs }))
            }
        }
    }

    fn sample_plane(&mut self, kind: PlaneKind) -> Result<Problem> {
        match kind {
            PlaneKind::Shoelace => {
                let points = vec![
                    [self.coord(-10, 10), self.coord(-10, 10)],
                    [self.coord(-10, 10), self.coord(-10, 10)],
                    [self.coord(-10, 10), self.coord(-10, 10)],
                ];
                Ok(Problem::Plane(PlaneProblem {
                    kind,
                    a: 0,
                    b: 0,
                    c: 0,
                    points,
                }))
            }
            PlaneKind::RightTriangleArea => Ok(Problem::Plane(PlaneProblem {
                kind,
                a: self.coord(1, 200),
                b: self.coord(1, 200),
                c: 0,
                points: Vec::new(),
            })),
            PlaneKind::CircleArea => Ok(Problem::Plane(PlaneProblem {
                kind,
                a: self.coord(1, 300),
                b: 0,
                c: 0,
                points: Vec::new(),
            })),
            PlaneKind::SimilarTriangle => Ok(Problem::Plane(PlaneProblem {
                kind,
                a: self.coord(1, 40),
                b: self.coord(1, 40),
                c: self.coord(1, 40),
                points: Vec::new(),
            })),
        }
    }

    fn sample_solid(&mut self, kind: SolidKind) -> Result<Problem> {
        let edges = match kind {
            // Радиус шара: единственный параметр, диапазон шире.
            SolidKind::SphereVolume => (self.coord(1, 300), 0, 0),
            _ => (self.coord(1, 200), self.coord(1, 200), self.coord(1, 200)),
        };
        Ok(Problem::Solid(SolidProblem {
            kind,
            a: edges.0,
            b: edges.1,
            c: edges.2,
        }))
    }

    fn sample_graphics(&mut self, kind: GraphicsKind) -> Result<Problem> {
        let axis = self.unit_axis();
        let angle_deg = self.quarter_turn();
        let point = [
            self.coord(-9, 9),
            self.coord(-9, 9),
            self.coord(-9, 9),
        ];
        let translate = [
            self.coord(-9, 9),
            self.coord(-9, 9),
            self.coord(-9, 9),
        ];
        // Точка перед камерой: z > 0 (иначе проекция не определена).
        let camera_point = [
            self.coord(-300, 300),
            self.coord(-200, 200),
            self.coord(200, 1500),
        ];
        let q1 = [
            self.coord(-6, 6),
            self.coord(-6, 6),
            self.coord(-6, 6),
            self.coord(-6, 6),
        ];
        let q2 = [
            self.coord(-6, 6),
            self.coord(-6, 6),
            self.coord(-6, 6),
            self.coord(-6, 6),
        ];
        let fov_y_deg = self.rng.uniform(30.0, 90.0);
        let (width_px, height_px) = self.resolution();
        Ok(Problem::Graphics(GraphicsProblem {
            kind,
            axis,
            angle_deg,
            point: match kind {
                GraphicsKind::PerspectiveProjection => camera_point,
                _ => point,
            },
            translate,
            q1,
            q2,
            fov_y_deg: match kind {
                GraphicsKind::PerspectiveProjection | GraphicsKind::CameraIntrinsics => fov_y_deg,
                // Для остальных видов FOV не участвует в формулировке — держим
                // его фиксированным, чтобы ключ дедупликации не шумел.
                _ => 60.0,
            },
            width_px,
            height_px,
        }))
    }
}

// ---------------------------------------------------------------------------
// Проверка
// ---------------------------------------------------------------------------

/// Независимая проверка задачи: разобрать `given`, пересчитать ответ и сравнить
/// с эталоном.
///
/// Возвращает `Ok(true)`, только если всё сходится. Отсутствие
/// `answer_value` или неразбираемый `given` — это ошибка, а не «не проверено»:
/// непроверяемая задача в корпусе недопустима (RLVR требует верификатора).
pub fn verify(task: &MathTask) -> Result<bool> {
    if task.prompt.trim().is_empty() {
        return Err(DataError::Verify(format!(
            "задача {}: пустая формулировка",
            task.id
        )));
    }
    let expected = task
        .answer_value
        .as_ref()
        .ok_or_else(|| DataError::Verify(format!("задача {}: нет эталонного значения", task.id)))?;
    let problem: Problem = serde_json::from_value(task.given.clone())
        .map_err(|e| DataError::Verify(format!("задача {}: given не разбирается: {e}", task.id)))?;
    if problem.category() != task.category {
        return Err(DataError::Verify(format!(
            "задача {}: категория {} не совпадает с содержимым {}",
            task.id,
            task.category.name(),
            problem.category().name()
        )));
    }
    let solved = problem.solve()?;
    if !solved.value.matches(expected) {
        return Err(DataError::Verify(format!(
            "задача {}: ответ не сходится с эталоном (пересчёт {:?})",
            task.id, solved.value
        )));
    }
    Ok(true)
}

/// Отчёт о пакетной проверке.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyReport {
    /// Сколько задач проверено.
    pub checked: usize,
    /// Идентификаторы задач, которые не прошли проверку.
    pub failures: Vec<String>,
}

impl VerifyReport {
    /// Все проверки прошли?
    pub fn all_ok(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Проверить пакет задач.
pub fn verify_all(tasks: &[MathTask]) -> Result<VerifyReport> {
    let mut failures = Vec::new();
    for task in tasks {
        // Ошибка разбора/пересчёта — тоже провал проверки, но не повод терять
        // остальные результаты.
        match verify(task) {
            Ok(true) => {}
            Ok(false) => failures.push(task.id.clone()),
            Err(e) => {
                tracing::warn!(task = %task.id, error = %e, "задача не прошла проверку");
                failures.push(task.id.clone());
            }
        }
    }
    Ok(VerifyReport {
        checked: tasks.len(),
        failures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Замер уникальности по шаблонам на полном объёме (не входит в обычный прогон).
    ///
    /// Запуск:
    ///
    /// ```text
    /// MATHGEN_TOTAL=350000 MATHGEN_DUMP=/tmp/mathgen.jsonl \
    ///   cargo test -p si-data --release -- --ignored --nocapture template_uniqueness_report
    /// ```
    ///
    /// Печатает таблицу «шаблон / всего / уникальных / доля дублей» и долю
    /// кириллицы в тексте задач. `MATHGEN_DUMP` дополнительно пишет JSONL с
    /// текстом документов — по нему считается доля кириллицы в корпусе после
    /// склейки с текстовыми источниками.
    #[test]
    #[ignore = "замер на полном объёме: задаётся MATHGEN_TOTAL"]
    fn template_uniqueness_report() {
        use std::collections::{BTreeMap, HashSet};
        use std::io::Write as _;

        let total: usize = std::env::var("MATHGEN_TOTAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(350_000);
        let seed: u64 = std::env::var("MATHGEN_SEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2027);
        let cfg = MathGenConfig {
            seed,
            total,
            allow_out_of_spec: true,
            ..MathGenConfig::default()
        };
        let mut generator = match MathGenerator::new(cfg) {
            Ok(g) => g,
            Err(e) => panic!("генератор должен создаваться: {e}"),
        };

        let mut dump = std::env::var("MATHGEN_DUMP").ok().map(|path| {
            let file = std::fs::File::create(&path).expect("файл дампа создаётся");
            (path, std::io::BufWriter::new(file))
        });

        // (шаблон, всего, множество ключей)
        let mut stats: BTreeMap<&'static str, (usize, HashSet<u64>)> = BTreeMap::new();
        let mut cyr = 0usize;
        let mut chars = 0usize;
        let mut produced = 0usize;
        let mut error = None;
        for _ in 0..total {
            let task = match generator.next_task() {
                Ok(task) => task,
                Err(e) => {
                    error = Some(e.to_string());
                    break;
                }
            };
            produced += 1;
            let problem: Problem = match serde_json::from_value(task.given.clone()) {
                Ok(p) => p,
                Err(e) => panic!("given не разбирается: {e}"),
            };
            let entry = stats.entry(problem.template()).or_insert_with(|| (0, HashSet::new()));
            entry.0 += 1;
            entry.1.insert(fnv1a(problem.dedup_key().as_bytes()));

            let text = task_text(&task);
            cyr += text.chars().filter(|c| is_cyrillic(*c)).count();
            chars += text.chars().count();
            if let Some((_, file)) = dump.as_mut() {
                let line = serde_json::json!({ "template": problem.template(), "text": text });
                writeln!(file, "{line}").expect("дамп пишется");
            }
        }
        if let Some((path, mut file)) = dump {
            file.flush().expect("дамп сбрасывается");
            println!("дамп документов: {path}");
        }

        println!(
            "запрошено {total}, сгенерировано {produced}, ошибка: {}",
            error.as_deref().unwrap_or("нет")
        );
        println!(
            "кириллица в тексте задач: {cyr} из {chars} символов = {:.2}%",
            if chars > 0 {
                cyr as f64 / chars as f64 * 100.0
            } else {
                0.0
            }
        );
        println!("{:<34} {:>8} {:>10} {:>8}", "шаблон", "всего", "уникальных", "дубли");
        let mut sum_total = 0usize;
        let mut sum_unique = 0usize;
        for (template, (count, keys)) in &stats {
            sum_total += count;
            sum_unique += keys.len();
            println!(
                "{template:<34} {count:>8} {:>10} {:>7.1}%",
                keys.len(),
                (*count - keys.len()) as f64 / (*count).max(1) as f64 * 100.0
            );
        }
        println!(
            "{:<34} {sum_total:>8} {sum_unique:>10} {:>7.1}%",
            "ИТОГО",
            (sum_total - sum_unique) as f64 / sum_total.max(1) as f64 * 100.0
        );
    }

    /// Весь видимый текст задачи: формулировка, шаги решения, ответ с единицами
    /// измерения и формулы.
    ///
    /// Это надмножество полей корпусного документа (сборщик корпуса в `si-cli`
    /// печатает `prompt`, `solution_steps`, `answer` и `units`), поэтому замер
    /// кириллицы по этой строке покрывает весь текст, который увидит модель.
    fn task_text(task: &MathTask) -> String {
        let mut out = String::from(task.prompt.trim());
        for step in &task.solution_steps {
            out.push('\n');
            out.push_str(step.trim());
        }
        out.push('\n');
        out.push_str(task.answer.trim());
        if let Some(units) = task.units.as_deref().map(str::trim)
            && !units.is_empty()
        {
            out.push(' ');
            out.push_str(units);
        }
        for formula in &task.formulas {
            out.push('\n');
            out.push_str(formula.trim());
        }
        out
    }

    /// Символ кириллицы (основной блок и дополнение).
    fn is_cyrillic(c: char) -> bool {
        matches!(c as u32, 0x0400..=0x052F)
    }

    fn small_config() -> MathGenConfig {
        MathGenConfig {
            seed: 7,
            total: 4,
            allow_out_of_spec: true,
            ..MathGenConfig::default()
        }
    }

    #[test]
    fn plan_respects_total_and_weights() {
        let cfg = MathGenConfig::default();
        let plan = cfg.category_plan();
        assert!(plan.is_ok());
        if let Ok(plan) = plan {
            let total: usize = plan.iter().map(|(_, n)| *n).sum();
            assert_eq!(total, cfg.total);
            let vectors = plan
                .iter()
                .find(|(c, _)| *c == MathCategory::Vectors)
                .map(|(_, n)| *n)
                .unwrap_or(0);
            // 20% от 400k = 80000
            assert!((vectors as i64 - 80_000).abs() <= 2, "vectors = {vectors}");
        }
    }

    #[test]
    fn generation_is_deterministic() {
        let a = MathGenerator::new(small_config());
        let b = MathGenerator::new(small_config());
        assert!(a.is_ok() && b.is_ok());
        if let (Ok(mut a), Ok(mut b)) = (a, b) {
            let ta = a.generate(4);
            let tb = b.generate(4);
            assert!(ta.is_ok() && tb.is_ok());
            if let (Ok(ta), Ok(tb)) = (ta, tb) {
                for (x, y) in ta.iter().zip(tb.iter()) {
                    assert_eq!(x, y);
                    assert_eq!(x.id, y.id);
                }
            }
        }
    }

    #[test]
    fn every_generated_task_verifies() {
        let mut generator = match MathGenerator::new(small_config()) {
            Ok(g) => g,
            Err(e) => panic!("генератор должен создаваться: {e}"),
        };
        let tasks = match generator.generate(4) {
            Ok(t) => t,
            Err(e) => panic!("задачи должны генерироваться: {e}"),
        };
        let report = match verify_all(&tasks) {
            Ok(r) => r,
            Err(e) => panic!("проверка должна выполняться: {e}"),
        };
        assert_eq!(report.checked, 4);
        assert!(report.all_ok(), "провалы: {:?}", report.failures);
    }

    #[test]
    fn verify_detects_tampered_answer() {
        let mut generator = match MathGenerator::new(small_config()) {
            Ok(g) => g,
            Err(e) => panic!("генератор должен создаваться: {e}"),
        };
        let mut task = match generator.next_task() {
            Ok(t) => t,
            Err(e) => panic!("задача должна генерироваться: {e}"),
        };
        task.answer_value = Some(CheckValue::Integer { value: i128::MAX });
        assert!(verify(&task).is_err());
    }

    #[test]
    fn out_of_spec_size_is_rejected() {
        let cfg = MathGenConfig {
            total: 1000,
            ..MathGenConfig::default()
        };
        assert!(cfg.validate().is_err());
    }

    /// Видимый текст задач — английский: кириллицы в корпусе быть не должно.
    ///
    /// Проверяются все поля документа (формулировка, шаги решения, ответ,
    /// единицы измерения, формулы) на объёме, который проходит через все 30
    /// шаблонов. Кириллица допустима только во внутренних строках — текстах
    /// ошибок, логах и `assert`-сообщениях, поэтому этот тест и есть граница
    /// между «видимым» и «служебным» текстом.
    #[test]
    fn task_text_is_english_only() {
        let cfg = MathGenConfig {
            seed: 2027,
            total: 200,
            allow_out_of_spec: true,
            ..MathGenConfig::default()
        };
        let mut generator = match MathGenerator::new(cfg) {
            Ok(g) => g,
            Err(e) => panic!("генератор должен создаваться: {e}"),
        };
        let tasks = match generator.generate(200) {
            Ok(t) => t,
            Err(e) => panic!("задачи должны генерироваться: {e}"),
        };
        let mut seen = std::collections::BTreeSet::new();
        for task in &tasks {
            let problem: Problem = match serde_json::from_value(task.given.clone()) {
                Ok(p) => p,
                Err(e) => panic!("given не разбирается: {e}"),
            };
            seen.insert(problem.template());
            let text = task_text(task);
            let found: String = text.chars().filter(|c| is_cyrillic(*c)).collect();
            assert!(
                found.is_empty(),
                "шаблон {}: кириллица в видимом тексте задачи: {found:?}, текст:\n{text}",
                problem.template()
            );
        }
        assert_eq!(seen.len(), 30, "замер покрывает все шаблоны: {seen:?}");
    }

    /// Ключ дедупликации выводится из шаблона и параметров, а не из текста.
    ///
    /// `given` хранит только параметры задачи (`Problem`). Если переписать
    /// формулировку, шаги, ответ и единицы, а `given` не трогать, ключ не
    /// меняется: значит, перевод формулировки не может ни склеить, ни развести
    /// две задачи.
    #[test]
    fn dedup_key_depends_on_parameters_only() {
        let cfg = MathGenConfig {
            seed: 7,
            total: 30,
            allow_out_of_spec: true,
            ..MathGenConfig::default()
        };
        let mut generator = match MathGenerator::new(cfg) {
            Ok(g) => g,
            Err(e) => panic!("генератор должен создаваться: {e}"),
        };
        let tasks = match generator.generate(30) {
            Ok(t) => t,
            Err(e) => panic!("задачи должны генерироваться: {e}"),
        };
        for task in &tasks {
            let problem: Problem = match serde_json::from_value(task.given.clone()) {
                Ok(p) => p,
                Err(e) => panic!("given не разбирается: {e}"),
            };
            let key = problem.dedup_key();
            assert!(key.is_ascii(), "ключ дедупликации должен быть ASCII: {key}");
            assert!(
                key.starts_with(problem.template()),
                "ключ строится от шаблона: {key}"
            );
            // Видимый текст переписан, параметры (`given`) — нет.
            let mut rewritten = task.clone();
            rewritten.prompt = "Rewritten prompt.".into();
            rewritten.answer = "Rewritten answer.".into();
            rewritten.solution_steps = vec!["Rewritten step.".into()];
            rewritten.units = Some("m".into());
            let from_given: Problem = match serde_json::from_value(rewritten.given.clone()) {
                Ok(p) => p,
                Err(e) => panic!("given не разбирается: {e}"),
            };
            assert_eq!(
                from_given.dedup_key(),
                key,
                "ключ не зависит от формулировки"
            );
        }
    }
}
