//! Фильтры мусорных документов корпуса.
//!
//! Аудит корпуса показал, что 0.3–0.6% документов — это не текст, а мусор:
//! hex-дампы (`xxd`, `hexdump`), выгрузки сайтов-решебников, html-фрагменты и
//! cookie-баннеры. Такие документы портят BPE (в словарь лезут последовательности
//! вроде `5c 78` и `&nbsp`) и воруют бюджет обучения.
//!
//! Модуль чистый: никакого ввода-вывода, только решение по тексту. Счётчики и
//! логирование — на стороне вызывающего (`si-cli prepare-data`).
//!
//! Правила намеренно узкие: лучше пропустить мусор, чем выкинуть математику.
//! Поэтому ни одно правило не срабатывает по одному случайному признаку — везде
//! нужно либо несколько строк, либо большое число вхождений.

/// Почему документ признан мусором.
///
/// Варианты совпадают с шестью правилами аудита; по ним же ведётся статистика
/// отбросов, поэтому перечисление не «просто причина», а идентификатор правила.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Garbage {
    /// ≥3 строк в формате hex-дампа (`00000000: 7f 45 4c 46 …`, `xxd`/`hexdump`).
    HexDump,
    /// ≥20 вхождений экранированного hex вида `\x41`.
    EscapedHex,
    /// ≥85% символов — из hex-алфавита (цифры, `a`–`f`, пробелы, переводы строк).
    HexAlphabet,
    /// Маркеры сайтов-решебников: `vedantu`, `doubtnut`, `UPLOAD PHOTO`.
    ScraperMarkers,
    /// ≥5 вхождений html-шума: `&nbsp;` или `<div`.
    HtmlNoise,
    /// Cookie-баннер: стандартные формулировки согласия на cookies.
    CookieBanner,
}

impl Garbage {
    /// Короткое имя правила — для логов и метрик.
    pub fn as_str(self) -> &'static str {
        match self {
            Garbage::HexDump => "hex_dump",
            Garbage::EscapedHex => "escaped_hex",
            Garbage::HexAlphabet => "hex_alphabet",
            Garbage::ScraperMarkers => "scraper_markers",
            Garbage::HtmlNoise => "html_noise",
            Garbage::CookieBanner => "cookie_banner",
        }
    }
}

/// Порог правила «hex-дамп»: сколько строк в формате дампа нужно, чтобы считать
/// документ мусором. Одна такая строка встречается и в нормальных текстах про
/// отладку, три подряд — уже дамп.
const HEX_DUMP_LINES: usize = 3;

/// Порог правила «экранированный hex».
const ESCAPED_HEX_COUNT: usize = 20;

/// Порог правила «hex-алфавит» (доля символов).
const HEX_ALPHABET_SHARE: f64 = 0.85;

/// Минимальная длина для правила «hex-алфавит»: короткий документ из цифр — это
/// не дамп, а, например, таблица значений.
const HEX_ALPHABET_MIN_CHARS: usize = 200;

/// Порог правила «html-шум».
const HTML_NOISE_COUNT: usize = 5;

/// Маркеры сайтов-решебников (в нижнем регистре).
const SCRAPER_MARKERS: [&str; 3] = ["vedantu", "doubtnut", "upload photo"];

/// Маркеры cookie-баннеров (в нижнем регистре).
const COOKIE_MARKERS: [&str; 5] = [
    "we use cookies",
    "this website uses cookies",
    "accept all cookies",
    "cookie settings",
    "by continuing to use this site you agree",
];

/// Проверить документ по всем правилам.
///
/// Возвращает первое сработавшее правило (порядок — от самого надёжного к
/// самому мягкому: дамп и экранированный hex почти не встречаются в живом
/// тексте, cookie-баннеры — чаще). `None` значит «документ чистый».
pub fn classify(text: &str) -> Option<Garbage> {
    if hex_dump_lines(text) >= HEX_DUMP_LINES {
        return Some(Garbage::HexDump);
    }
    if escaped_hex_count(text) >= ESCAPED_HEX_COUNT {
        return Some(Garbage::EscapedHex);
    }
    let lower = text.to_ascii_lowercase();
    if has_any(&lower, &SCRAPER_MARKERS) {
        return Some(Garbage::ScraperMarkers);
    }
    if html_noise_count(&lower) >= HTML_NOISE_COUNT {
        return Some(Garbage::HtmlNoise);
    }
    if hex_alphabet_share(text) >= HEX_ALPHABET_SHARE
        && text.chars().count() >= HEX_ALPHABET_MIN_CHARS
    {
        return Some(Garbage::HexAlphabet);
    }
    if has_any(&lower, &COOKIE_MARKERS) {
        return Some(Garbage::CookieBanner);
    }
    None
}

/// Удобная обёртка: документ чистый?
pub fn is_clean(text: &str) -> bool {
    classify(text).is_none()
}

fn has_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

/// Число строк в формате hex-дампа.
///
/// Строка считается дампом, если она начинается с hex-смещения, затем `:`,
/// затем хотя бы одна пара hex-байтов. Так выглядят и `xxd`, и `hexdump -C`:
/// `00000000: 7f 45 4c 46 02 01 01 00  .ELF....`.
fn hex_dump_lines(text: &str) -> usize {
    text.lines().filter(|line| is_hex_dump_line(line)).count()
}

fn is_hex_dump_line(line: &str) -> bool {
    let line = line.trim_start();
    let (offset, rest) = match line.split_once(':') {
        Some(pair) => pair,
        None => return false,
    };
    // Смещение: 4–16 hex-символов.
    if !(4..=16).contains(&offset.len()) || !offset.chars().all(|c| c.is_ascii_hexdigit()) {
        return false;
    }
    // После двоеточия — минимум две пары байтов через пробел.
    let mut pairs = 0;
    for token in rest.split_whitespace() {
        if token.len() == 2 && token.chars().all(|c| c.is_ascii_hexdigit()) {
            pairs += 1;
        } else {
            break;
        }
    }
    pairs >= 2
}

/// Число вхождений `\xNN` (экранированный hex, как в выводе `xxd -p` или Python).
fn escaped_hex_count(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0;
    let mut i = 0;
    while i + 3 < bytes.len() {
        if bytes[i] == b'\\'
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
            && bytes[i + 2].is_ascii_hexdigit()
            && bytes[i + 3].is_ascii_hexdigit()
        {
            count += 1;
            i += 4;
        } else {
            i += 1;
        }
    }
    count
}

/// Число вхождений html-шума (`&nbsp;`, `<div`).
fn html_noise_count(lower: &str) -> usize {
    lower.matches("&nbsp;").count() + lower.matches("<div").count()
}

/// Доля символов из hex-алфавита: цифры, `a`–`f`, пробельные символы.
fn hex_alphabet_share(text: &str) -> f64 {
    let mut total = 0usize;
    let mut hex = 0usize;
    for ch in text.chars() {
        total += 1;
        if ch.is_ascii_hexdigit() || ch.is_whitespace() {
            hex += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    hex as f64 / total as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_dump_is_rejected() {
        let text = "00000000: 7f 45 4c 46 02 01 01 00  .ELF....\n\
                    00000010: 03 00 3e 00 01 00 00 00  ..>.....\n\
                    00000020: 40 00 00 00 00 00 00 00  @.......";
        assert_eq!(classify(text), Some(Garbage::HexDump));
    }

    #[test]
    fn single_hex_line_is_not_a_dump() {
        // Одна строка дампа в статье про отладку — ещё не мусор.
        let text = "Пример вывода xxd:\n\
                    00000000: 7f 45 4c 46 02 01 01 00\n\
                    Первые четыре байта — магическое число ELF.";
        assert_eq!(classify(text), None);
    }

    #[test]
    fn escaped_hex_is_rejected() {
        let text = "байты: ".to_string()
            + &(0..25)
                .map(|i| format!("\\x{i:02x}"))
                .collect::<Vec<_>>()
                .join(" ");
        assert_eq!(classify(&text), Some(Garbage::EscapedHex));
    }

    #[test]
    fn few_escapes_are_fine() {
        let text = "в C строковый литерал \\x41 — это буква A";
        assert_eq!(classify(text), None);
    }

    #[test]
    fn hex_alphabet_document_is_rejected() {
        let text = "deadbeef 0123456789 abcdef 0011 2233 4455 6677 8899 aabb ccdd eeff\n".repeat(6);
        assert_eq!(classify(&text), Some(Garbage::HexAlphabet));
    }

    #[test]
    fn short_numeric_table_is_not_rejected() {
        // Короткая таблица значений — не дамп, порог по длине не пройден.
        let text = "1 2 3\n4 5 6\n7 8 9";
        assert_eq!(classify(text), None);
    }

    #[test]
    fn scraper_markers_are_rejected() {
        let text = "Solve this question on Doubtnut. UPLOAD PHOTO AND GET THE ANSWER.";
        assert_eq!(classify(text), Some(Garbage::ScraperMarkers));
    }

    #[test]
    fn html_noise_is_rejected() {
        let text = "<div class=\"x\">&nbsp;</div><div>&nbsp;</div><div>&nbsp;</div>";
        assert_eq!(classify(text), Some(Garbage::HtmlNoise));
    }

    #[test]
    fn cookie_banner_is_rejected() {
        let text = "We use cookies to improve your experience on our site.";
        assert_eq!(classify(text), Some(Garbage::CookieBanner));
    }

    #[test]
    fn clean_math_is_kept() {
        let text = "Question: A box has edges 3, 4 and 5. Find its space diagonal.\n\
                    Solution: d = sqrt(9 + 16 + 25) = sqrt(50).\n\
                    Answer: 5 sqrt(2)";
        assert_eq!(classify(text), None);
    }

    #[test]
    fn language_statement_about_cookies_is_kept() {
        // Упоминание cookies в научном тексте не должно выкидывать документ:
        // нужны точные формулировки баннера.
        let text = "Cookies are small text files that a browser stores per domain.";
        assert_eq!(classify(text), None);
    }

    #[test]
    fn stateless_classify_is_deterministic() {
        let text = "00000000: 7f 45 4c 46 02 01 01 00\n".repeat(3);
        assert_eq!(classify(&text), classify(&text));
    }
}
