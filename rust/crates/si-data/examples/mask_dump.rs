//! Дамп instance-маски в ASCII: посмотреть на маску, а не спорить о ней.
//!
//! ## Зачем
//!
//! Сверка рендера с метками упиралась в вопрос, на который числа не отвечают:
//! у объекта 0 маска даёт 682 пикселя (столько же, сколько ожидает аналитика),
//! но bbox 221×104 вместо 23×43. Это может быть шум по всему кадру, сдвиг
//! содержимого или правильный силуэт в неожиданном месте — и каждое требует
//! своего исправления.
//!
//! Печатать сотни чисел бессмысленно; картинка отвечает сразу. Каждый символ —
//! блок пикселей: `.` — фон, цифра/буква — id (0-9, дальше A..Z).
//!
//! ## Запуск
//!
//! ```text
//! cargo run -q -p si-data --example mask_dump -- <путь к index_0001.exr> [ширина]
//! ```

use std::path::PathBuf;

use si_data::blender::mask::InstanceMask;

/// Символ для id: `0..9`, затем `A..Z`, дальше `*`.
fn symbol(id: u32) -> char {
    match id {
        0..=9 => (b'0' + id as u8) as char,
        10..=35 => (b'A' + (id - 10) as u8) as char,
        _ => '*',
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .map(PathBuf::from)
        .ok_or("укажите путь к EXR с instance-маской")?;
    let cols: usize = args
        .next()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(80);

    let mask = InstanceMask::read(&path)?;
    let rows = (cols * mask.height / mask.width).max(1);
    let bw = mask.width.div_ceil(cols).max(1);
    let bh = mask.height.div_ceil(rows).max(1);

    println!(
        "{}: {}x{}, канал {}, фон {} px, шум {}, неизвестных {}",
        path.display(),
        mask.width,
        mask.height,
        mask.channel,
        mask.background_px,
        mask.noise_px,
        mask.unknown_px
    );
    println!("блок {bw}x{bh} пикселей; '.' — фон, символ — id");
    println!("{}", "=".repeat(cols));

    // В каждом блоке берём самый частый id: это отвечает на вопрос «что здесь
    // нарисовано», не теряясь на отдельных выбросах.
    for ry in 0..rows {
        let mut line = String::with_capacity(cols);
        for rx in 0..cols {
            let mut counts: std::collections::BTreeMap<u32, usize> = Default::default();
            for v in (ry * bh)..((ry + 1) * bh).min(mask.height) {
                for u in (rx * bw)..((rx + 1) * bw).min(mask.width) {
                    if let Some(id) = mask.id_at(u, v) {
                        *counts.entry(id).or_insert(0) += 1;
                    }
                }
            }
            // Мода, но только если она занимает хотя бы четверть блока:
            // иначе это не «здесь объект», а рябь.
            let total = bw * bh;
            let best = counts.iter().max_by_key(|(_, n)| **n);
            line.push(match best {
                Some((id, n)) if *n * 4 >= total => symbol(*id),
                _ => '.',
            });
        }
        println!("{line}");
    }

    println!("--- границы при разных порогах связности ---");
    for (id, _) in mask.counts() {
        let mut line = format!("id {id}:");
        for threshold in 0..=4usize {
            let (b, dropped) = mask.core_bounds_of(id, threshold);
            match b {
                Some(b) => line.push_str(&format!(
                    "  t{threshold} {}x{} (отброшено {dropped})",
                    b.max_u - b.min_u + 1,
                    b.max_v - b.min_v + 1
                )),
                None => line.push_str(&format!("  t{threshold} нет (отброшено {dropped})")),
            }
        }
        println!("{line}");
    }

    let mut counts = mask.counts();
    let ids: Vec<String> = counts
        .iter()
        .map(|(id, px)| format!("{id}:{px}"))
        .collect();
    counts.clear();
    println!("{}", "=".repeat(cols));
    println!("id → пикселей: {}", ids.join(" "));
    Ok(())
}
