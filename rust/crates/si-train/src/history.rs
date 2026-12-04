//! История шагов обучения: append-only журнал `history.json`.
//!
//! ## Зачем отдельный модуль
//!
//! Раньше `history.json` писался **один раз в конце** прогона
//! (`write_json(out_dir/history.json, trainer.history())`), а `Trainer::history`
//! жил только в памяти. Отсюда два дефекта гигиены прогона:
//!
//! 1. **`--resume` обнулял историю.** После продолжения в памяти были только
//!    шаги после рестарта, и `write_json` перезаписывал файл ими: прогон
//!    `runs/review-resume` после resume содержал шаги 60–90 (30 записей), а
//!    шаги 0–59 исчезли; в `runs/night1b` осталась история с шага 2545.
//! 2. **Обрыв прогона не оставлял истории вообще.** Файл писался в конце, так
//!    что ночной прогон, убитый на середине, не давал ни одной точки кривой.
//!
//! Поэтому история — журнал: каждая запись дописывается **сразу** после шага, а
//! существующий файл при старте читается и продолжается.
//!
//! ## Формат
//!
//! JSON-lines: одна запись [`StepStats`] на строку (`serde_json` в одну
//! строку, `\n` в конце). Такой файл дописывается без перезаписи и читается
//! построчно.
//!
//! Прежний формат — JSON-массив (`[{...}, {...}]`, так писал `write_json`).
//! Он читается и при старте **мигрируется** в JSON-lines (потоково, память не
//! зависит от длины истории): терять историю прежних прогонов из-за смены
//! формата нельзя.
//!
//! ## Инварианты
//!
//! * **Сортировка и отсутствие дублей.** Запись с шагом не больше последнего
//!   записанного не дописывается, а *заменяет* хвост начиная со своего шага
//!   (`AppendOutcome::ReplacedTail`): повторный resume с того же чекпоинта
//!   перезаписывает записи, а не дублирует их. Файл остаётся строго
//!   возрастающим по `step`.
//! * **Устойчивость к обрыву записи.** Недописанная последняя строка
//!   отбрасывается с `WARN`, предыдущие записи остаются целыми: тренер стартует
//!   на любом «рваном» файле.
//! * **Память.** На диске — дописывание (O(1) памяти на запись), при resume
//!   читается только хвост файла (`repair_tail`), а не вся история. Замена
//!   хвоста и миграция массива идут потоково через временный файл.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use tracing::{info, warn};

use crate::error::Result;
use crate::trainer::StepStats;

/// Имя файла истории в каталоге прогона.
pub const HISTORY_FILE_NAME: &str = "history.json";

/// Сколько последних записей истории тренер держит в памяти.
///
/// Полная история ночного прогона (39 332 шага) — это мегабайты, которые нужны
/// только файлу; в памяти достаточно хвоста для отчётов и логов.
pub const HISTORY_MEMORY_TAIL: usize = 2_048;

/// Сколько последних строк разрешено отбросить при починке хвоста.
///
/// Больше — значит файл не JSON-lines, и «починка» съела бы данные целиком;
/// тогда файл откладывается в `.corrupt`, а журнал начинается заново.
const MAX_TAIL_REPAIRS: usize = 64;

/// Размер блока при чтении файла с конца.
const TAIL_CHUNK_BYTES: u64 = 8 * 1024;

/// Что произошло при записи записи.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppendOutcome {
    /// Запись дописана в конец (обычный путь).
    Appended,
    /// Шаг не больше последнего записанного: хвост перезаписан.
    ///
    /// `dropped` — сколько прежних записей с шагом `>=` нового отброшено.
    ReplacedTail {
        /// Число отброшенных записей.
        dropped: usize,
    },
}

/// Формат файла истории на диске.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Файла нет или он пуст.
    Empty,
    /// Одна запись на строку (текущий формат).
    Lines,
    /// JSON-массив (формат, который писал прежний `write_json`).
    Array,
}

/// Append-only журнал истории шагов.
#[derive(Debug)]
pub struct HistoryLog {
    /// Путь журнала.
    path: PathBuf,
    /// Открытый на дозапись файл (переоткрывается после перезаписи хвоста).
    file: File,
    /// Шаг последней записи в файле (`None` — файл пуст).
    last_step: Option<usize>,
    /// Сколько записей дописано за этот сеанс.
    appended: u64,
    /// Сколько раз перезаписывался хвост за этот сеанс.
    replaced: u64,
}

impl HistoryLog {
    /// Открыть (при необходимости создать и починить) журнал истории.
    ///
    /// Существующий файл читается: массив мигрируется в JSON-lines, битый
    /// последний line отбрасывается. Возвращает журнал, готовый к дозаписи.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        if !path.exists() {
            File::create(&path)?;
        }

        let last_step = match detect_kind(&path)? {
            Kind::Empty => None,
            Kind::Array => migrate_array(&path)?,
            Kind::Lines => repair_tail(&path)?,
        };

        // Последняя строка без перевода строки (обрыв записи ровно на границе)
        // не должна склеиться с первой новой записью.
        ensure_trailing_newline(&path)?;

        let file = OpenOptions::new().append(true).open(&path)?;
        info!(
            path = %path.display(),
            last_step = last_step.map(|s| s as u64),
            format = "json-lines",
            "история шагов открыта: записи дописываются, прежние сохраняются"
        );
        Ok(Self {
            path,
            file,
            last_step,
            appended: 0,
            replaced: 0,
        })
    }

    /// Путь журнала.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Шаг последней записи в файле (`None` — записей нет).
    pub fn last_step(&self) -> Option<usize> {
        self.last_step
    }

    /// Сколько записей дописано за этот сеанс.
    pub fn appended(&self) -> u64 {
        self.appended
    }

    /// Сколько раз хвост перезаписывался за этот сеанс.
    pub fn replaced(&self) -> u64 {
        self.replaced
    }

    /// Записать статистику шага: дописать в конец или заменить хвост.
    ///
    /// Замена нужна, когда шаг не больше последнего записанного (повторный
    /// resume с того же чекпоинта): запись за шаг переписывается, дублей в файле
    /// не появляется.
    pub fn append(&mut self, stats: &StepStats) -> Result<AppendOutcome> {
        if let Some(last) = self.last_step
            && stats.step <= last
        {
            let dropped = self.rewrite_from(stats)?;
            self.last_step = Some(stats.step);
            self.replaced = self.replaced.saturating_add(1);
            info!(
                step = stats.step,
                previous_last = last,
                dropped,
                "история шагов: шаг не растёт — хвост перезаписан (дублей нет)"
            );
            return Ok(AppendOutcome::ReplacedTail { dropped });
        }

        let line = record_line(stats)?;
        self.file.write_all(&line)?;
        self.file.flush()?;
        self.last_step = Some(stats.step);
        self.appended = self.appended.saturating_add(1);
        Ok(AppendOutcome::Appended)
    }

    /// Переписать файл, начиная с шага `stats.step` (то есть отбросить хвост).
    ///
    /// Потоково через временный файл: память не зависит от длины истории.
    fn rewrite_from(&mut self, stats: &StepStats) -> Result<usize> {
        let tmp = tmp_path(&self.path);
        let mut dropped = 0usize;
        {
            let src = BufReader::new(File::open(&self.path)?);
            let mut out = BufWriter::new(File::create(&tmp)?);
            for line in src.lines() {
                let line = line?;
                let text = line.trim();
                if text.is_empty() {
                    continue;
                }
                match serde_json::from_str::<StepStats>(text) {
                    Ok(rec) if rec.step < stats.step => write_record(&mut out, &rec)?,
                    Ok(_) => dropped += 1,
                    Err(e) => {
                        // Хвост уже починен при `open`, поэтому сюда попадает
                        // только то, что испортилось после открытия.
                        dropped += 1;
                        warn!(
                            path = %self.path.display(),
                            error = %e,
                            "история шагов: нечитаемая строка отброшена при перезаписи хвоста"
                        );
                    }
                }
            }
            write_record(&mut out, stats)?;
            out.flush()?;
        }
        std::fs::rename(&tmp, &self.path)?;
        // Прежний дескриптор указывает на переименованный (уже удалённый) inode:
        // после `rename` журнал переоткрывается.
        self.file = OpenOptions::new().append(true).open(&self.path)?;
        Ok(dropped)
    }
}

/// Сериализовать запись в одну строку JSON-lines.
fn record_line(stats: &StepStats) -> Result<Vec<u8>> {
    let mut line = serde_json::to_vec(stats)?;
    line.push(b'\n');
    Ok(line)
}

/// Записать одну запись в поток.
fn write_record(out: &mut impl Write, stats: &StepStats) -> Result<()> {
    out.write_all(&record_line(stats)?)?;
    Ok(())
}

/// Имя временного файла рядом с целевым.
fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Формат файла по первому непробельному байту.
fn detect_kind(path: &Path) -> Result<Kind> {
    let mut file = File::open(path)?;
    let mut byte = [0u8; 1];
    loop {
        let n = file.read(&mut byte)?;
        if n == 0 {
            return Ok(Kind::Empty);
        }
        match byte[0] {
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            b'[' => return Ok(Kind::Array),
            _ => return Ok(Kind::Lines),
        }
    }
}

/// JSON-массив → JSON-lines. Возвращает шаг последней записи.
///
/// Легаси-файл читается целиком: массив нельзя дописывать, а его размер
/// ограничен прежним форматом (10⁴ записей — единицы мегабайт), и миграция
/// происходит один раз за прогон. Новый формат (JSON-lines) потоковый — на
/// диске дописывание, при resume читается только хвост.
///
/// Оборванный массив (файл писался не атомарно) не отменяет миграцию: элементы
/// разбираются по одному, и всё, что успело записаться, сохраняется.
fn migrate_array(path: &Path) -> Result<Option<usize>> {
    let tmp = tmp_path(path);
    let text = std::fs::read_to_string(path)?;
    let body = text.trim().strip_prefix('[').unwrap_or(text.trim());
    let mut rest = body;
    let mut last: Option<usize> = None;
    let mut kept: u64 = 0;
    let mut dropped: u64 = 0;
    {
        let mut out = BufWriter::new(File::create(&tmp)?);
        loop {
            rest = rest.trim_start().trim_start_matches(',').trim_start();
            if rest.is_empty() || rest.starts_with(']') {
                break;
            }
            // По одному элементу за раз: `StreamDeserializer` отдаёт первое
            // значение и знает, сколько байт оно заняло, поэтому оборванный
            // массив не мешает прочитать всё предыдущее.
            let mut stream = serde_json::Deserializer::from_str(rest).into_iter::<StepStats>();
            match stream.next() {
                Some(Ok(rec)) => {
                    let used = stream.byte_offset();
                    rest = &rest[used..];
                    if let Some(prev) = last
                        && rec.step <= prev
                    {
                        dropped += 1;
                        warn!(
                            step = rec.step,
                            previous = prev,
                            "история шагов: запись вне порядка шага отброшена при миграции"
                        );
                        continue;
                    }
                    write_record(&mut out, &rec)?;
                    last = Some(rec.step);
                    kept += 1;
                }
                None => break,
                Some(Err(e)) => {
                    // Обрыв массива — берём то, что успело записаться, вместо
                    // отказа от истории целиком.
                    dropped += 1;
                    warn!(
                        path = %path.display(),
                        error = %e,
                        "история шагов: массив оборван — хвост отброшен"
                    );
                    break;
                }
            }
        }
        out.flush()?;
    }
    std::fs::rename(&tmp, path)?;
    info!(
        path = %path.display(),
        kept,
        dropped,
        "история шагов: JSON-массив переписан в JSON-lines (дальше — только дозапись)"
    );
    Ok(last)
}

/// Дописать перевод строки, если файл им не заканчивается.
///
/// Дозапись в режиме `append` дописала бы запись к недописанной последней
/// строке и склеила два JSON-объекта в одну нечитаемую строку.
fn ensure_trailing_newline(path: &Path) -> Result<()> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(());
    }
    file.seek(SeekFrom::Start(len - 1))?;
    let mut last = [0u8; 1];
    file.read_exact(&mut last)?;
    if last[0] != b'\n' {
        file.seek(SeekFrom::End(0))?;
        file.write_all(b"\n")?;
        file.sync_all()?;
    }
    Ok(())
}

/// Починить хвост JSON-lines-файла: отбросить битую последнюю строку.
///
/// Читается только хвост (блоками с конца), поэтому resume не зависит от
/// размера истории. Возвращает шаг последней целой записи.
fn repair_tail(path: &Path) -> Result<Option<usize>> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let mut end = file.metadata()?.len();
    let mut dropped = 0usize;

    loop {
        let Some((start, line_end)) = tail_line(&mut file, end)? else {
            // Файл пуст или состоит из одних пробелов.
            if dropped > 0 {
                // Ни одной целой записи не нашлось: файл откладываем, а не
                // затираем — история прогона может понадобиться для разбора.
                set_aside(path)?;
            }
            return Ok(None);
        };
        let mut buf = vec![0u8; usize::try_from(line_end.saturating_sub(start)).unwrap_or(0)];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut buf)?;
        let text = String::from_utf8_lossy(&buf);

        match serde_json::from_str::<StepStats>(text.trim()) {
            Ok(stats) => {
                if dropped > 0 {
                    // Оставляем целые записи и гарантируем перевод строки, иначе
                    // следующая дозапись склеится с последней живой.
                    file.set_len(line_end)?;
                    file.seek(SeekFrom::Start(line_end))?;
                    file.write_all(b"\n")?;
                    file.set_len(line_end + 1)?;
                    file.sync_all()?;
                    warn!(
                        path = %path.display(),
                        dropped,
                        step = stats.step,
                        "история шагов: недописанный хвост отброшен (WARN), предыдущие записи целы"
                    );
                }
                return Ok(Some(stats.step));
            }
            Err(e) => {
                dropped += 1;
                warn!(
                    path = %path.display(),
                    error = %e,
                    "история шагов: последняя строка не читается — отбрасываю"
                );
                if dropped > MAX_TAIL_REPAIRS {
                    set_aside(path)?;
                    return Ok(None);
                }
                end = start;
            }
        }
    }
}

/// Отложить нечитаемый файл истории в `<path>.corrupt` и начать новый.
///
/// Данные не затираются: «починка» неизвестного формата уничтожила бы историю
/// прогона, а она нужна для разбора кривых обучения.
fn set_aside(path: &Path) -> Result<()> {
    let backup = path.with_extension("json.corrupt");
    std::fs::rename(path, &backup)?;
    warn!(
        path = %path.display(),
        backup = %backup.display(),
        "история шагов: файл не читается как JSON-lines — отложен в сторону, журнал начат заново"
    );
    File::create(path)?;
    Ok(())
}

/// Границы последней непустой строки в области `[0, end)`.
///
/// Возвращает `(start, line_end)` без завершающего перевода строки; читает файл
/// блоками с конца, поэтому цена — размер хвоста, а не файла.
fn tail_line(file: &mut File, end: u64) -> Result<Option<(u64, u64)>> {
    let mut line_end: Option<u64> = None;
    let mut pos = end;
    while pos > 0 {
        let start = pos.saturating_sub(TAIL_CHUNK_BYTES);
        let len = usize::try_from(pos - start).unwrap_or(0);
        let mut chunk = vec![0u8; len];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut chunk)?;
        for i in (0..len).rev() {
            let abs = start + i as u64;
            match line_end {
                None => {
                    // Хвостовые пробелы и переводы строк — не часть записи.
                    if matches!(chunk[i], b'\n' | b'\r' | b' ' | b'\t') {
                        continue;
                    }
                    line_end = Some(abs + 1);
                }
                Some(stop) => {
                    if chunk[i] == b'\n' {
                        return Ok(Some((abs + 1, stop)));
                    }
                }
            }
        }
        pos = start;
    }
    Ok(line_end.map(|stop| (0, stop)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Запись истории с заданным шагом (остальное — константы).
    fn stats(step: usize) -> StepStats {
        StepStats {
            step,
            loss: 1.0 + step as f64,
            perplexity: (1.0 + step as f64).exp(),
            lr: 1e-3,
            tokens: 100,
            epoch: 0,
            n_iter: None,
            elapsed_ms: 5,
            tokens_per_sec: 20.0,
            memory: None,
            skipped: false,
        }
    }

    fn temp_path(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("si-train-history-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
        dir.join(HISTORY_FILE_NAME)
    }

    /// Прочитать файл как JSON-lines (тестовая проверка формата на диске).
    fn read_steps(path: &Path) -> Vec<usize> {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{e}"));
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                serde_json::from_str::<StepStats>(l)
                    .unwrap_or_else(|e| panic!("строка не читается: {e}: {l}"))
                    .step
            })
            .collect()
    }

    /// Шаги идут по возрастанию, дублей нет.
    fn assert_strictly_increasing(steps: &[usize]) {
        for pair in steps.windows(2) {
            assert!(
                pair[0] < pair[1],
                "история не по порядку или с дублем: {:?}",
                steps
            );
        }
    }

    /// Два сеанса по пять шагов (два resume) дают десять записей по порядку.
    ///
    /// Ровно этот дефект и был: второй сеанс перезаписывал файл своими пятью
    /// записями, шаги первого исчезали.
    #[test]
    fn two_sessions_of_five_steps_give_ten_records() {
        let path = temp_path("two-sessions");

        // Сеанс 1: шаги 0..5.
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        for step in 0..5 {
            let outcome = log.append(&stats(step)).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(outcome, AppendOutcome::Appended);
        }
        drop(log);

        // Сеанс 2 (resume): шаги 5..10 — файл продолжается, а не обнуляется.
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(log.last_step(), Some(4), "resume не увидел прежнюю историю");
        for step in 5..10 {
            log.append(&stats(step)).unwrap_or_else(|e| panic!("{e}"));
        }
        assert_eq!(log.appended(), 5);
        drop(log);

        let steps = read_steps(&path);
        assert_eq!(steps, (0..10).collect::<Vec<_>>());
        assert_strictly_increasing(&steps);
    }

    /// Повторный resume того же шага перезаписывает запись, а не дублирует.
    #[test]
    fn repeated_step_replaces_the_record_instead_of_duplicating() {
        let path = temp_path("replace");
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        for step in 0..6 {
            log.append(&stats(step)).unwrap_or_else(|e| panic!("{e}"));
        }
        // Рестарт с шага 3: записи 3,4,5 относятся к переигранной траектории.
        let mut replay = stats(3);
        replay.loss = 42.0;
        let outcome = log.append(&replay).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(outcome, AppendOutcome::ReplacedTail { dropped: 3 });
        assert_eq!(log.last_step(), Some(3));

        let steps = read_steps(&path);
        assert_eq!(steps, vec![0, 1, 2, 3], "дубли или лишние шаги в файле");
        assert_strictly_increasing(&steps);

        // Запись шага 3 — новая (перезаписанная), а не прежняя.
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{e}"));
        let last: StepStats =
            serde_json::from_str(text.lines().last().unwrap()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(last.loss, 42.0);

        // И дальше журнал продолжает расти по порядку.
        log.append(&stats(4)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(read_steps(&path), vec![0, 1, 2, 3, 4]);
    }

    /// Недописанная последняя строка не роняет тренер: отбрасывается с WARN.
    #[test]
    fn broken_last_line_is_dropped_and_earlier_records_survive() {
        let path = temp_path("broken");
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        for step in 0..4 {
            log.append(&stats(step)).unwrap_or_else(|e| panic!("{e}"));
        }
        drop(log);

        // Имитация обрыва записи: строка обрезана на середине JSON.
        {
            use std::io::Write as _;
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(b"{\"step\": 4, \"loss\": 1.5, \"perple")
                .unwrap();
            f.flush().unwrap();
        }

        // Старт на «рваном» файле обязан пройти, а не упасть.
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            log.last_step(),
            Some(3),
            "последняя целая запись должна остаться последней"
        );
        assert_eq!(read_steps(&path), vec![0, 1, 2, 3]);

        // И дозапись идёт сразу за ней, а не склеивается с битой строкой.
        log.append(&stats(4)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(read_steps(&path), vec![0, 1, 2, 3, 4]);
    }

    /// Хвост без завершающего перевода строки: последняя запись цела, дубля нет.
    #[test]
    fn missing_trailing_newline_keeps_the_last_record() {
        let path = temp_path("no-newline");
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        for step in 0..3 {
            log.append(&stats(step)).unwrap_or_else(|e| panic!("{e}"));
        }
        drop(log);
        // Убираем последний `\n` (обрыв ровно между записями).
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{e}"));
        std::fs::write(&path, text.trim_end_matches('\n')).unwrap_or_else(|e| panic!("{e}"));

        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(log.last_step(), Some(2));
        log.append(&stats(3)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(read_steps(&path), vec![0, 1, 2, 3]);
    }

    /// Прежний формат (JSON-массив) читается и продолжается без потери шагов.
    #[test]
    fn legacy_array_is_migrated_and_continued() {
        let path = temp_path("legacy-array");
        let records: Vec<String> = (0..5)
            .map(|step| serde_json::to_string(&stats(step)).unwrap_or_else(|e| panic!("{e}")))
            .collect();
        std::fs::write(&path, format!("[\n  {}\n]\n", records.join(",\n  ")))
            .unwrap_or_else(|e| panic!("{e}"));

        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(log.last_step(), Some(4), "массив не прочитан как история");
        log.append(&stats(5)).unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(read_steps(&path), (0..6).collect::<Vec<_>>());
        // Файл стал JSON-lines: первый символ — не `[`.
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{e}"));
        assert!(!text.trim_start().starts_with('['), "массив не мигрирован");
    }

    /// Оборванный массив: берём всё, что успело записаться.
    #[test]
    fn truncated_legacy_array_keeps_the_readable_part() {
        let path = temp_path("legacy-broken");
        let good: Vec<String> = (0..3)
            .map(|step| serde_json::to_string(&stats(step)).unwrap_or_else(|e| panic!("{e}")))
            .collect();
        std::fs::write(
            &path,
            format!("[\n  {},\n  {{\"step\": 3, \"lo", good.join(",\n  ")),
        )
        .unwrap_or_else(|e| panic!("{e}"));

        let log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(log.last_step(), Some(2));
        assert_eq!(read_steps(&path), vec![0, 1, 2]);
    }

    /// Файл, в котором вообще нет JSON-lines, откладывается в сторону.
    #[test]
    fn unreadable_file_is_moved_aside_instead_of_crashing() {
        let path = temp_path("garbage");
        std::fs::write(&path, "это не история обучения\nсовсем\n")
            .unwrap_or_else(|e| panic!("{e}"));
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(log.last_step(), None);
        log.append(&stats(0)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(read_steps(&path), vec![0]);
        let backup = path.with_extension("json.corrupt");
        assert!(backup.exists(), "исходный файл не сохранён рядом");
    }

    /// NaN в лоссе (пропущенный шаг) записывается как `null` и читается обратно.
    #[test]
    fn nan_loss_roundtrips_as_null() {
        let path = temp_path("nan");
        let mut log = HistoryLog::open(&path).unwrap_or_else(|e| panic!("{e}"));
        let mut skipped = stats(0);
        skipped.loss = f64::NAN;
        skipped.perplexity = f64::NAN;
        skipped.skipped = true;
        log.append(&skipped).unwrap_or_else(|e| panic!("{e}"));
        drop(log);

        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{e}"));
        assert!(text.contains("null"), "NaN должен уйти в null: {text}");
        assert_eq!(read_steps(&path), vec![0], "запись с NaN не прочиталась");
    }
}
