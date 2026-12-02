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
                CheckValue::Scalar {
                    value: a,
                    tol: ta,
                },
                CheckValue::Scalar {
                    value: b,
                    tol: tb,
                },
            ) => {
                if !a.is_finite() || !b.is_finite() {
                    return false;
                }
                (a - b).abs() <= ta.max(*tb)
            }
            (CheckValue::Components { values: a }, CheckValue::Components { values: b }) => a == b,
            (
                CheckValue::Reals {
                    values: a,
                    tol: ta,
                },
                CheckValue::Reals {
                    values: b,
                    tol: tb,
                },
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
// Генератор
// ---------------------------------------------------------------------------

/// Генератор задач по категориям.
///
/// Внутри — один [`SplitMix64`] на эксперимент: `seed` задачи выводится из
/// корневого seed и номера задачи, поэтому корпус воспроизводим независимо от
/// порядка генерации (SPEC §8.5).
#[derive(Debug, Clone)]
pub struct MathGenerator {
    rng: SplitMix64,
    cfg: MathGenConfig,
    produced: usize,
    weights: Vec<f64>,
}

impl MathGenerator {
    /// Создать генератор.
    pub fn new(cfg: MathGenConfig) -> Result<Self> {
        cfg.validate()?;
        let rng = SplitMix64::new(derive_seed(cfg.seed, TASK_SEED_CHANNEL, 0));
        let weights = cfg.weights.iter().map(|(_, w)| *w).collect();
        Ok(Self {
            rng,
            cfg,
            produced: 0,
            weights,
        })
    }

    /// Сколько задач уже сгенерировано.
    pub fn produced(&self) -> usize {
        self.produced
    }

    /// Следующая задача.
    pub fn next_task(&mut self) -> Result<MathTask> {
        if self.produced >= self.cfg.total {
            return Err(DataError::MathGen(format!(
                "план на {} задач исчерпан",
                self.cfg.total
            )));
        }
        let category = self.pick_category()?;
        let problem = self.sample(category)?;
        let solved = problem.solve()?;
        let given = serde_json::to_value(&problem)?;
        let index = self.produced;
        self.produced += 1;
        let task_seed = derive_seed(self.cfg.seed, TASK_SEED_CHANNEL, index as u64);
        Ok(MathTask {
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
        })
    }

    /// Сгенерировать `n` задач подряд.
    pub fn generate(&mut self, n: usize) -> Result<Vec<MathTask>> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.next_task()?);
        }
        Ok(out)
    }

    fn pick_category(&mut self) -> Result<MathCategory> {
        let index = self
            .rng
            .weighted_index(&self.weights)
            .ok_or_else(|| DataError::MathGen("все веса категорий нулевые".into()))?;
        self.cfg
            .weights
            .get(index)
            .map(|(cat, _)| *cat)
            .ok_or_else(|| DataError::MathGen(format!("нет категории с индексом {index}")))
    }

    fn sample(&mut self, category: MathCategory) -> Result<Problem> {
        // До 32 попыток: часть случайных наборов параметров даёт вырожденные
        // конфигурации (нулевой вектор, det = 0, коллинеарные вершины) —
        // такие задачи отбрасываются, а не «чинятся».
        for _ in 0..32 {
            let problem = match category {
                MathCategory::Vectors => self.sample_vector(),
                MathCategory::Trigonometry => self.sample_trig(),
                MathCategory::LinearAlgebra => self.sample_linear(),
                MathCategory::Planimetry => self.sample_plane(),
                MathCategory::Stereometry => self.sample_solid(),
                MathCategory::Graphics3D => self.sample_graphics(),
            }?;
            if problem.solve().is_ok() {
                return Ok(problem);
            }
        }
        Err(DataError::MathGen(format!(
            "не удалось сгенерировать невырожденную задачу категории {}",
            category.name()
        )))
    }

    fn coord(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.rng.below((hi - lo + 1) as u64) as i64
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

    fn sample_vector(&mut self) -> Result<Problem> {
        let kind = match self.rng.below(5) {
            0 => VectorKind::Dot,
            1 => VectorKind::Cross,
            2 => VectorKind::Norm,
            3 => VectorKind::Angle,
            _ => VectorKind::Projection,
        };
        let mut a = [self.coord(-5, 5), self.coord(-5, 5), self.coord(-5, 5)];
        let mut b = [self.coord(-5, 5), self.coord(-5, 5), self.coord(-5, 5)];
        // Для нормы/угла/проекции нулевой вектор недопустим.
        if matches!(kind, VectorKind::Norm | VectorKind::Angle | VectorKind::Projection) {
            if a == [0, 0, 0] {
                a = [1, 0, 0];
            }
            if b == [0, 0, 0] {
                b = [0, 1, 0];
            }
        }
        Ok(Problem::Vector(VectorProblem { kind, a, b }))
    }

    fn sample_trig(&mut self) -> Result<Problem> {
        const ANGLES: [i64; 16] = [
            0, 30, 45, 60, 90, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315, 330,
        ];
        let kind = match self.rng.below(5) {
            0 => TrigKind::SinCos,
            1 => TrigKind::Tan,
            2 => TrigKind::DegToRad,
            3 => TrigKind::LawOfCosines,
            _ => TrigKind::Pythagoras,
        };
        let angle_deg = ANGLES[self.rng.below(ANGLES.len() as u64) as usize];
        let a = self.coord(1, 12);
        let b = self.coord(1, 12);
        Ok(Problem::Trig(TrigProblem {
            kind,
            angle_deg,
            a,
            b,
        }))
    }

    fn sample_linear(&mut self) -> Result<Problem> {
        let kind = match self.rng.below(4) {
            0 => LinearKind::Det2,
            1 => LinearKind::Det3,
            2 => LinearKind::Inverse2,
            _ => LinearKind::Solve2,
        };
        match kind {
            LinearKind::Det2 | LinearKind::Inverse2 => {
                let rows = vec![
                    vec![self.coord(-6, 6), self.coord(-6, 6)],
                    vec![self.coord(-6, 6), self.coord(-6, 6)],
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
                    rows.push(vec![self.coord(-4, 4), self.coord(-4, 4), self.coord(-4, 4)]);
                }
                Ok(Problem::Linear(LinearProblem {
                    kind,
                    rows,
                    rhs: Vec::new(),
                }))
            }
            LinearKind::Solve2 => {
                // Строим систему «сверху вниз»: сначала целое решение, потом b = M·x.
                let x = [self.coord(-5, 5), self.coord(-5, 5)];
                let rows = vec![
                    vec![self.coord(-5, 5), self.coord(-5, 5)],
                    vec![self.coord(-5, 5), self.coord(-5, 5)],
                ];
                let rhs = vec![
                    rows[0][0] * x[0] + rows[0][1] * x[1],
                    rows[1][0] * x[0] + rows[1][1] * x[1],
                ];
                Ok(Problem::Linear(LinearProblem { kind, rows, rhs }))
            }
        }
    }

    fn sample_plane(&mut self) -> Result<Problem> {
        let kind = match self.rng.below(4) {
            0 => PlaneKind::Shoelace,
            1 => PlaneKind::RightTriangleArea,
            2 => PlaneKind::CircleArea,
            _ => PlaneKind::SimilarTriangle,
        };
        let a = self.coord(1, 12);
        let b = self.coord(1, 12);
        let c = self.coord(1, 12);
        let points = if kind == PlaneKind::Shoelace {
            vec![
                [self.coord(-6, 6), self.coord(-6, 6)],
                [self.coord(-6, 6), self.coord(-6, 6)],
                [self.coord(-6, 6), self.coord(-6, 6)],
            ]
        } else {
            Vec::new()
        };
        Ok(Problem::Plane(PlaneProblem {
            kind,
            a,
            b,
            c,
            points,
        }))
    }

    fn sample_solid(&mut self) -> Result<Problem> {
        let kind = match self.rng.below(6) {
            0 => SolidKind::BoxVolume,
            1 => SolidKind::BoxSurface,
            2 => SolidKind::BoxDiagonal,
            3 => SolidKind::SphereVolume,
            4 => SolidKind::CylinderVolume,
            _ => SolidKind::ConeVolume,
        };
        Ok(Problem::Solid(SolidProblem {
            kind,
            a: self.coord(1, 12),
            b: self.coord(1, 12),
            c: self.coord(1, 12),
        }))
    }

    fn sample_graphics(&mut self) -> Result<Problem> {
        let kind = match self.rng.below(6) {
            0 => GraphicsKind::RotationMatrix,
            1 => GraphicsKind::Homogeneous,
            2 => GraphicsKind::PerspectiveProjection,
            3 => GraphicsKind::CameraIntrinsics,
            4 => GraphicsKind::QuaternionProduct,
            _ => GraphicsKind::QuaternionRotate,
        };
        let axis = self.unit_axis();
        let angle_deg = self.quarter_turn();
        let point = [self.coord(-5, 5), self.coord(-5, 5), self.coord(-5, 5)];
        let translate = [self.coord(-5, 5), self.coord(-5, 5), self.coord(-5, 5)];
        // Точка перед камерой: z > 0 (иначе проекция не определена).
        let camera_point = [
            self.coord(-300, 300),
            self.coord(-200, 200),
            self.coord(200, 1500),
        ];
        let q1 = [
            self.coord(-4, 4),
            self.coord(-4, 4),
            self.coord(-4, 4),
            self.coord(-4, 4),
        ];
        let q2 = [
            self.coord(-4, 4),
            self.coord(-4, 4),
            self.coord(-4, 4),
            self.coord(-4, 4),
        ];
        let fov_y_deg = self.rng.uniform(30.0, 90.0);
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
            fov_y_deg,
            width_px: 640,
            height_px: 480,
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
    let expected = task.answer_value.as_ref().ok_or_else(|| {
        DataError::Verify(format!("задача {}: нет эталонного значения", task.id))
    })?;
    let problem: Problem = serde_json::from_value(task.given.clone()).map_err(|e| {
        DataError::Verify(format!("задача {}: given не разбирается: {e}", task.id))
    })?;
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
}
