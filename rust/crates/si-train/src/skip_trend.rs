//! Скользящее окно пропущенных шагов: тренд, а не поштучные предупреждения.
//!
//! ## Зачем
//!
//! Тренер уже предупреждает о каждом пропущенном шаге отдельно
//! (`шаг пропущен: свободной VRAM меньше порога предохранителя`,
//! `нефинитные градиенты: шаг пропущен`), а `TrainSummary::skipped_steps`
//! даёт накопительный счётчик за прогон. Оба сигнала не годятся для решения
//! «пора вмешаться»:
//!
//! * одиночный `WARN` уходит в лог 403 МБ и тонет в нём;
//! * накопительный счётчик к утру всегда «большой» и не различает «10
//!   пропусков за первую минуту, потом всё чисто» и «пропускаем каждый третий
//!   шаг уже три часа».
//!
//! Ноночной прогон должен уметь сказать: **за последние `W` шагов пропущено
//! `k`, и это хуже, чем за предыдущие `W`**. Такой сигнал приходит один раз на
//! окно (не на шаг) и несёт числа, по которым видно, что делать.
//!
//! ## Что считается трендом
//!
//! Окна **неперекрывающиеся**: набрали `W` шагов — закрыли окно, посчитали
//! `k/W`, обнулили счётчики. Перекрывающееся (скользящее) окно выдавало бы
//! вердикт на каждом шаге после заполнения, то есть ровно тот спам, от
//! которого мы уходим.
//!
//! Две границы:
//!
//! * [`WARN_FRACTION`] — доля пропусков в окне, выше которой это уже не
//!   случайная рябь (пишем `WARN`);
//! * [`ALARM_FRACTION`] — доля, при которой прогон фактически не учится
//!   (пишем `ERROR`).
//!
//! Плюс сравнение с предыдущим окном: рост доли пропусков при уже превышенном
//! `WARN` — это отдельный вердикт `SkipVerdict::Worsening`, потому что
//! «стало хуже» требует вмешательства раньше, чем «плохо».
//!
//! ## Почему именно окно, а не EMA
//!
//! У пропуска два режима: почти нулевой фон и обрыв (VRAM/NaN). EMA сгладила
//! бы обрыв до «слегка повышенной доли»; окно же даёт честную долю `k/W`,
//! которую можно проверить арифметикой в логе. `k/W` и сообщается.

/// Длина окна по умолчанию, шагов.
///
/// 50 шагов при боевой скорости (~0.9 с/шаг) — это меньше минуты: достаточно,
/// чтобы отличить случайный пропуск от режима, и достаточно коротко, чтобы
/// успеть среагировать внутри ночи.
pub const DEFAULT_WINDOW: usize = 50;

/// Доля пропусков в окне, начиная с которой пишется `WARN`.
pub const WARN_FRACTION: f64 = 0.10;

/// Доля пропусков в окне, начиная с которой пишется `ERROR`.
///
/// Каждый третий шаг — это уже не «обучение с помехами»: за 8 часов набежит
/// треть бюджета мимо, и продолжать бессмысленно без смены `micro_batch`,
/// `seq_len` или политики рекомпьюта.
pub const ALARM_FRACTION: f64 = 0.30;

/// Уровень вердикта; соответствует уровню записи в лог.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SkipLevel {
    /// Ниже [`WARN_FRACTION`] — молчим.
    Quiet,
    /// Выше [`WARN_FRACTION`] — предупреждение с числами.
    Warn,
    /// Выше [`ALARM_FRACTION`] — прогон не учится, нужен человек.
    Alarm,
}

impl SkipLevel {
    /// Имя уровня для логов и отчётов.
    pub fn name(self) -> &'static str {
        match self {
            SkipLevel::Quiet => "quiet",
            SkipLevel::Warn => "warn",
            SkipLevel::Alarm => "alarm",
        }
    }
}

/// Вердикт по завершившемуся окну.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkipVerdict {
    /// Номер последнего шага окна (по счётчику тренера, `0`-based).
    pub last_step: u64,
    /// Сколько шагов в окне пропущено.
    pub skipped: usize,
    /// Сколько шагов в окне всего.
    pub window: usize,
    /// `skipped / window`.
    pub fraction: f64,
    /// Доля в предыдущем окне (`None` — предыдущего окна не было).
    pub previous_fraction: Option<f64>,
    /// Уровень.
    pub level: SkipLevel,
    /// Стало ли хуже, чем в предыдущем окне (при уже превышенном `WARN`).
    pub worsening: bool,
}

impl SkipVerdict {
    /// Значим ли вердикт (есть что писать в лог).
    pub fn is_notable(&self) -> bool {
        self.level != SkipLevel::Quiet || self.worsening
    }

    /// Однострочная сводка с числами: «пропущено 3/50 = 6.0%, было 0.0%».
    pub fn summary_line(&self) -> String {
        let prev = match self.previous_fraction {
            Some(p) => format!("{:.1}%", 100.0 * p),
            None => "—".to_string(),
        };
        format!(
            "пропущено {}/{} = {:.1}% за окно (предыдущее окно {prev}){}",
            self.skipped,
            self.window,
            100.0 * self.fraction,
            if self.worsening {
                ", тренд ухудшается"
            } else {
                ""
            }
        )
    }
}

/// Скользящее окно пропущенных шагов.
///
/// Кормится одним битом на шаг ([`SkipTrend::observe`]) и выдаёт вердикт ровно
/// один раз на завершившееся окно — иначе лог за ночь вырастет в том же
/// порядке, от которого мы уходим.
#[derive(Debug, Clone)]
pub struct SkipTrend {
    capacity: usize,
    /// Сколько шагов в текущем (незакрытом) окне.
    in_window: usize,
    skipped_in_window: usize,
    /// Доля в предыдущем завершившемся окне.
    previous_fraction: Option<f64>,
    /// Лучший (наибольший) уровень за всё наблюдение.
    worst_level: SkipLevel,
    /// Сколько окон завершилось.
    windows: u64,
    /// Сколько окон дали `Warn` или хуже.
    alarmed_windows: u64,
    /// Шагов всего пронаблюдали.
    steps: u64,
}

impl Default for SkipTrend {
    fn default() -> Self {
        Self::new(DEFAULT_WINDOW)
    }
}

impl SkipTrend {
    /// Новое окно длины `capacity` (минимум 1: окно нулевой длины бессмысленно).
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            in_window: 0,
            skipped_in_window: 0,
            previous_fraction: None,
            worst_level: SkipLevel::Quiet,
            windows: 0,
            alarmed_windows: 0,
            steps: 0,
        }
    }

    /// Учесть шаг. `step` — номер шага тренера (для логов).
    ///
    /// Возвращает `Some(verdict)` только когда окно заполнилось целиком: до
    /// этого доля `k/W` не определена (делить на неполное окно — значит
    /// выдавать `1/1 = 100%` на первом же пропуске).
    pub fn observe(&mut self, step: u64, skipped: bool) -> Option<SkipVerdict> {
        self.steps = self.steps.saturating_add(1);
        self.in_window = self.in_window.saturating_add(1);
        if skipped {
            self.skipped_in_window = self.skipped_in_window.saturating_add(1);
        }

        if self.in_window < self.capacity {
            return None;
        }

        // Окно закрылось: считаем долю и обнуляем счётчики. Окна
        // неперекрывающиеся — иначе вердикт приходил бы на **каждом** шаге
        // после заполнения, и это ровно тот спам, от которого мы уходим.
        let window = self.capacity;
        let fraction = self.skipped_in_window as f64 / window as f64;
        self.in_window = 0;
        let previous_fraction = self.previous_fraction;
        let level = if fraction >= ALARM_FRACTION {
            SkipLevel::Alarm
        } else if fraction >= WARN_FRACTION {
            SkipLevel::Warn
        } else {
            SkipLevel::Quiet
        };
        let worsening = level != SkipLevel::Quiet
            && previous_fraction.is_some_and(|prev| fraction > prev + f64::EPSILON);

        self.previous_fraction = Some(fraction);
        self.windows = self.windows.saturating_add(1);
        if level != SkipLevel::Quiet || worsening {
            self.alarmed_windows = self.alarmed_windows.saturating_add(1);
        }
        if level > self.worst_level {
            self.worst_level = level;
        }

        let verdict = SkipVerdict {
            last_step: step,
            skipped: self.skipped_in_window,
            window,
            fraction,
            previous_fraction,
            level,
            worsening,
        };
        self.skipped_in_window = 0;
        Some(verdict)
    }

    /// Длина окна.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Сколько шагов пронаблюдали.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Сколько окон завершилось.
    pub fn windows(&self) -> u64 {
        self.windows
    }

    /// Сколько окон дали `Warn`/`Alarm` или ухудшение.
    pub fn alarmed_windows(&self) -> u64 {
        self.alarmed_windows
    }

    /// Худший уровень за всё наблюдение.
    pub fn worst_level(&self) -> SkipLevel {
        self.worst_level
    }

    /// Доля пропусков в текущем (возможно, неполном) окне.
    pub fn current_fraction(&self) -> f64 {
        if self.in_window == 0 {
            0.0
        } else {
            self.skipped_in_window as f64 / self.in_window as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// До заполнения окна вердикта нет: `1/1` — это не «100% пропусков».
    #[test]
    fn no_verdict_before_window_is_full() {
        let mut trend = SkipTrend::new(4);
        for step in 0..3 {
            assert!(trend.observe(step, step == 0).is_none());
        }
        assert_eq!(trend.steps(), 3);
        assert_eq!(trend.windows(), 0);
        // Но текущая доля уже считается для отчёта.
        assert!((trend.current_fraction() - 1.0 / 3.0).abs() < 1e-12);
        let verdict = trend.observe(3, false).expect("окно заполнилось");
        assert_eq!(verdict.window, 4);
        assert_eq!(verdict.skipped, 1);
        assert_eq!(verdict.last_step, 3);
    }

    /// Ровный редкий фон (1 пропуск на окно из 20 = 5%) — тишина: такой фон
    /// штатный, и будить человека из-за него нельзя.
    #[test]
    fn quiet_background_stays_quiet() {
        let mut trend = SkipTrend::new(20);
        let mut last = None;
        for step in 0..40u64 {
            last = trend.observe(step, step % 30 == 7);
        }
        let verdict = last.expect("окна завершились");
        assert_eq!(verdict.skipped, 1);
        assert_eq!(verdict.level, SkipLevel::Quiet);
        assert!(!verdict.is_notable());
        assert_eq!(trend.windows(), 2);
        assert_eq!(trend.alarmed_windows(), 0);
        assert_eq!(trend.worst_level(), SkipLevel::Quiet);
    }

    /// Границы включительные: ровно `WARN_FRACTION` — уже `Warn`, ровно
    /// `ALARM_FRACTION` — уже `Alarm`. Иначе «10% пропусков» молчало бы.
    #[test]
    fn thresholds_are_inclusive() {
        let mut warn = SkipTrend::new(10);
        let mut last = None;
        for step in 0..10u64 {
            last = warn.observe(step, step < 1);
        }
        assert_eq!(last.unwrap().level, SkipLevel::Warn);

        let mut alarm = SkipTrend::new(10);
        let mut last = None;
        for step in 0..10u64 {
            last = alarm.observe(step, step < 3);
        }
        assert_eq!(last.unwrap().level, SkipLevel::Alarm);
    }

    /// Тотальный пропуск = `Alarm` и рост относительно пустого окна.
    #[test]
    fn all_skipped_is_alarm() {
        let mut trend = SkipTrend::new(5);
        let mut last = None;
        for step in 0..10u64 {
            last = trend.observe(step, true);
        }
        let verdict = last.expect("окно");
        assert_eq!(verdict.level, SkipLevel::Alarm);
        assert_eq!(verdict.fraction, 1.0);
        assert!(verdict.is_notable());
        // Второе окно сравнивается с первым, и роста нет: было 100%, стало 100%.
        assert_eq!(verdict.previous_fraction, Some(1.0));
        assert!(!verdict.worsening, "100% → 100% — это не ухудшение");
        assert_eq!(trend.worst_level(), SkipLevel::Alarm);
        assert_eq!(trend.alarmed_windows(), 2);
    }

    /// Ухудшение распознаётся отдельно от уровня: 0/10 → 2/10 — это `Warn`
    /// и рост, то есть повод вмешаться до того, как станет `Alarm`.
    #[test]
    fn worsening_is_flagged_while_still_at_warn() {
        let mut trend = SkipTrend::new(10);
        // Окно 1: чисто.
        for step in 0..10u64 {
            trend.observe(step, false);
        }
        // Окно 2: два пропуска из десяти = 20% — ещё не `Alarm`, но уже рост.
        let mut last = None;
        for step in 10..20u64 {
            last = trend.observe(step, step < 12);
        }
        let verdict = last.expect("второе окно");
        assert_eq!(verdict.skipped, 2);
        assert_eq!(verdict.level, SkipLevel::Warn);
        assert!(verdict.worsening, "рост доли обязан быть замечен");
        assert_eq!(verdict.previous_fraction, Some(0.0));
        assert!(verdict.summary_line().contains("ухудшается"));
    }

    /// Улучшение — тоже вердикт окна, но без ложного «ухудшается».
    #[test]
    fn improvement_is_not_worsening() {
        let mut trend = SkipTrend::new(10);
        for step in 0..10u64 {
            trend.observe(step, step < 5);
        }
        let mut last = None;
        for step in 10..20u64 {
            last = trend.observe(step, false);
        }
        let verdict = last.expect("второе окно");
        assert_eq!(verdict.skipped, 0);
        assert_eq!(verdict.level, SkipLevel::Quiet);
        assert!(!verdict.worsening);
        assert_eq!(trend.worst_level(), SkipLevel::Alarm, "худшее помним");
    }

    /// Окна не перекрываются: пропуски закрытого окна не тянутся в следующее,
    /// и «было плохо, стало чисто» видно сразу, а не через `W` шагов.
    #[test]
    fn windows_do_not_carry_skips_over() {
        let mut trend = SkipTrend::new(4);
        // 4 пропуска подряд → окно закрывается на 100%.
        let mut verdict = None;
        for step in 0..4u64 {
            verdict = trend.observe(step, true);
        }
        let first = verdict.expect("первое окно закрылось");
        assert_eq!(first.fraction, 1.0);
        assert_eq!(first.level, SkipLevel::Alarm);
        // Счётчики обнулены: текущая доля — 0, а не 100%.
        assert_eq!(trend.current_fraction(), 0.0);

        // Ещё 4 чистых шага — новое окно, ноль пропусков.
        let mut last = None;
        for step in 4..8u64 {
            last = trend.observe(step, false);
        }
        let second = last.expect("второе окно");
        assert_eq!(second.skipped, 0);
        assert_eq!(second.fraction, 0.0);
        assert_eq!(second.previous_fraction, Some(1.0));
        assert!(!second.worsening, "улучшение — не ухудшение");
    }

    /// Вердикт приходит ровно раз в окно, а не на каждом шаге после
    /// заполнения: иначе лог ночи вырос бы от того самого спама.
    #[test]
    fn one_verdict_per_window() {
        let mut trend = SkipTrend::new(5);
        let mut verdicts = 0;
        for step in 0..23u64 {
            if trend.observe(step, false).is_some() {
                verdicts += 1;
            }
        }
        assert_eq!(verdicts, 4, "23 шага / окно 5 = 4 закрытых окна");
        assert_eq!(trend.windows(), 4);
        assert_eq!(trend.steps(), 23);
    }

    /// Нулевая длина окна не превращается в деление на ноль.
    #[test]
    fn zero_window_is_clamped_to_one() {
        let mut trend = SkipTrend::new(0);
        assert_eq!(trend.capacity(), 1);
        let verdict = trend.observe(0, true).expect("окно длины 1");
        assert_eq!(verdict.fraction, 1.0);
        assert_eq!(verdict.level, SkipLevel::Alarm);
    }
}
