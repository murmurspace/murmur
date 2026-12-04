//! Instance-маска кадра: `id` объекта на каждый пиксель, прочитанный из EXR.
//!
//! Единственное место, где значение `pass_index` превращается в `id` объекта:
//! Blender пишет `pass_index = id + 1` (ноль — фон и пол, см.
//! [`super::render_script`]), здесь смещение снимается ровно один раз.
//!
//! ## Что делать с дробными значениями
//!
//! EEVEE считает пасс с временным сглаживанием, поэтому на границах объектов
//! в маске лежат **смеси**: пиксель, покрытый объектом 1 на 60% и объектом 2 на
//! 40%, даёт `1.4`. Такие пиксели:
//!
//! * относятся к ближайшему целому (`1.4 → 1`, то есть «доминирующий объект»),
//!   потому что маска нужна для счёта пикселей, а не для юридической точности;
//! * **считаются** отдельно (`noise_px`), чтобы отчёт показывал шум маски, а не
//!   прятал его.
//!
//! Если значение ушло дальше [`PASS_INDEX_TOLERANCE`] от целого, пиксель
//! объявляется неизвестным (`None`): лучше честная дырка в счёте, чем
//! приписанный «объект 174832».
//!
//! ## Чего здесь нет
//!
//! Порогов «видим/не видим»: маска сообщает только числа. Решение о годности
//! сцены принимает [`super::validate`], чтобы порог нельзя было незаметно
//! подкрутить в пользу «всё хорошо».

use std::collections::BTreeMap;
use std::path::Path;

use super::exr::{ChannelPlane, read_plane};
use super::raster::PixelBounds;
use crate::error::Result;

/// Допуск на «ступеньку» антиалиасинга: значение дальше этого от целого
/// считается неизвестным пикселем, а не объектом.
pub const PASS_INDEX_TOLERANCE: f64 = 0.5;

/// Допуск, после которого пиксель считается «шумным» (смесь двух объектов).
pub const PASS_INDEX_NOISE: f64 = 0.02;

/// Верхняя граница `pass_index`, которую вообще можно считать индексом.
///
/// Сцены содержат единицы объектов, поэтому всё, что больше, — мусор в маске
/// (например `1e10` из фона depth-пасса или NaN-замена). Приписывать такой
/// пиксель «объекту 4294967294» нельзя: это была бы выдуманная метка.
pub const PASS_INDEX_MAX: f64 = 65_535.0;

/// Подсказки имени канала с instance-маской, по приоритету.
///
/// Первым идёт `index` — так канал называется при записи через композитор
/// (`index_.V`), затем `IndexOB` — имя пасса в Blender 4.x.
pub const SEG_CHANNEL_HINTS: [&str; 4] = ["index", "IndexOB", "pass_index", "id"];

/// Instance-маска одного кадра.
#[derive(Debug, Clone, PartialEq)]
pub struct InstanceMask {
    /// Ширина в пикселях.
    pub width: usize,
    /// Высота в пикселях.
    pub height: usize,
    /// Имя канала, из которого прочитана маска (для отчёта).
    pub channel: String,
    /// `id` объекта на пиксель (`None` — фон или неизвестный пиксель).
    pub ids: Vec<Option<u32>>,
    /// Пиксели `pass_index = 0` (фон и пол).
    pub background_px: u64,
    /// Пиксели с дробным значением (смесь объектов на границе).
    pub noise_px: u64,
    /// Пиксели, значение которых не приводится к `pass_index` (мусор в маске).
    pub unknown_px: u64,
}

impl InstanceMask {
    /// Прочитать маску из EXR-файла, который пишет `render_scene.py`.
    pub fn read(path: &Path) -> Result<Self> {
        let plane = read_plane(path, &SEG_CHANNEL_HINTS)?;
        Self::from_plane(&plane)
    }

    /// Разобрать канал в маску.
    pub fn from_plane(plane: &ChannelPlane) -> Result<Self> {
        Ok(Self::from_values(
            plane.width,
            plane.height,
            &plane.name,
            &plane.values,
        ))
    }

    /// Разобрать сырые значения `pass_index` в маску.
    ///
    /// Отдельная функция — чтобы проверять разбор без EXR-файла и чтобы
    /// Blender не был единственным источником тестовых данных.
    pub fn from_values(width: usize, height: usize, channel: &str, values: &[f32]) -> Self {
        let mut ids = Vec::with_capacity(width * height);
        let mut background_px = 0u64;
        let mut noise_px = 0u64;
        let mut unknown_px = 0u64;
        for &value in values.iter().take(width * height) {
            let value = f64::from(value);
            if !value.is_finite() {
                unknown_px += 1;
                ids.push(None);
                continue;
            }
            let nearest = value.round();
            if (value - nearest).abs() > PASS_INDEX_NOISE {
                noise_px += 1;
            }
            if (value - nearest).abs() > PASS_INDEX_TOLERANCE {
                unknown_px += 1;
                ids.push(None);
                continue;
            }
            if nearest <= 0.0 {
                background_px += 1;
                ids.push(None);
                continue;
            }
            if nearest > PASS_INDEX_MAX {
                unknown_px += 1;
                ids.push(None);
                continue;
            }
            ids.push(Some(nearest as u32 - 1));
        }
        // Недобор значений — это битый файл, а не «пустое место в кадре»:
        // помечаем остаток неизвестным, чтобы счёт не оказался заниженным.
        while ids.len() < width * height {
            ids.push(None);
            unknown_px += 1;
        }
        Self {
            width,
            height,
            channel: channel.to_string(),
            ids,
            background_px,
            noise_px,
            unknown_px,
        }
    }

    /// Число пикселей в кадре.
    pub fn len(&self) -> usize {
        self.width * self.height
    }

    /// Пустая ли маска.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Идентификатор в пикселе `(u, v)`; `None` — фон, мусор или выход за кадр.
    pub fn id_at(&self, u: usize, v: usize) -> Option<u32> {
        if u >= self.width || v >= self.height {
            return None;
        }
        self.ids.get(v * self.width + u).copied().flatten()
    }

    /// Число пикселей по каждому `id`.
    pub fn counts(&self) -> BTreeMap<u32, u64> {
        let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
        for id in self.ids.iter().flatten() {
            *counts.entry(*id).or_insert(0) += 1;
        }
        counts
    }

    /// Число пикселей объекта.
    pub fn pixels_of(&self, id: u32) -> u64 {
        self.ids
            .iter()
            .filter(|current| **current == Some(id))
            .count() as u64
    }

    /// Доля пикселей объекта от всей площади кадра, `[0, 1]`.
    pub fn share_of_frame(&self, id: u32) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.pixels_of(id) as f64 / self.len() as f64
    }

    /// Идентификаторы, у которых есть хотя бы один пиксель (по маске).
    pub fn present_ids(&self) -> Vec<u32> {
        self.counts().into_keys().collect()
    }

    /// Границы пикселей объекта в кадре.
    pub fn bounds_of(&self, id: u32) -> Option<PixelBounds> {
        let mut acc: Option<PixelBounds> = None;
        for v in 0..self.height {
            for u in 0..self.width {
                if self.id_at(u, v) == Some(id) {
                    let pixel = PixelBounds {
                        min_u: u as u32,
                        min_v: v as u32,
                        max_u: u as u32,
                        max_v: v as u32,
                    };
                    acc = Some(match acc {
                        None => pixel,
                        Some(current) => PixelBounds {
                            min_u: current.min_u.min(pixel.min_u),
                            min_v: current.min_v.min(pixel.min_v),
                            max_u: current.max_u.max(pixel.max_u),
                            max_v: current.max_v.max(pixel.max_v),
                        },
                    });
                }
            }
        }
        acc
    }

    /// Устойчивые границы: пиксели объекта, у которых есть хотя бы
    /// `min_neighbours` соседей (4-связность) с тем же id.
    ///
    /// Зачем отдельно от [`Self::bounds_of`]. Рендер в EEVEE пишет AOV через
    /// сглаживание, и по краям силуэта остаются **одиночные** пиксели, где
    /// значение `pass_index` округлилось до соседнего объекта. Их единицы, но
    /// bbox они растягивают катастрофически: у объекта 0 на живой сцене 173
    /// пикселя дали bbox 221x104 при настоящем силуэте 23x43.
    ///
    /// Такие пиксели нельзя выбрасывать из подсчёта видимости (они — часть
    /// покрытия объекта), но нельзя и позволять им определять границы. Здесь
    /// они отфильтрованы ровно как шум: одиночный пиксель без соседей того же
    /// id — не силуэт.
    ///
    /// Возвращает `(границы, сколько пикселей объекта отброшено)`.
    pub fn core_bounds_of(&self, id: u32, min_neighbours: usize) -> (Option<PixelBounds>, u64) {
        let mut acc: Option<PixelBounds> = None;
        let mut dropped = 0u64;
        for v in 0..self.height {
            for u in 0..self.width {
                if self.id_at(u, v) != Some(id) {
                    continue;
                }
                let mut neighbours = 0usize;
                for (du, dv) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                    let nu = u as i64 + du;
                    let nv = v as i64 + dv;
                    if nu < 0 || nv < 0 || nu >= self.width as i64 || nv >= self.height as i64 {
                        continue;
                    }
                    if self.id_at(nu as usize, nv as usize) == Some(id) {
                        neighbours += 1;
                    }
                }
                if neighbours < min_neighbours {
                    dropped += 1;
                    continue;
                }
                let pixel = PixelBounds {
                    min_u: u as u32,
                    min_v: v as u32,
                    max_u: u as u32,
                    max_v: v as u32,
                };
                acc = Some(match acc {
                    None => pixel,
                    Some(current) => PixelBounds {
                        min_u: current.min_u.min(pixel.min_u),
                        min_v: current.min_v.min(pixel.min_v),
                        max_u: current.max_u.max(pixel.max_u),
                        max_v: current.max_v.max(pixel.max_v),
                    },
                });
            }
        }
        (acc, dropped)
    }

    /// Границы **наибольшей связной компоненты** объекта (4-связность) и число
    /// его пикселей вне неё.
    ///
    /// ## Почему именно так
    ///
    /// Рендер EEVEE оставляет по краям силуэта и вокруг него редкие одиночные
    /// пиксели с чужим `pass_index` — сглаживание AOV. На живой сцене у объекта
    /// 0 их 94 из 682, и они растягивали bbox до 221x104 при настоящем силуэте
    /// 23x43. Порог «сколько соседей у пикселя» это лечит лишь частично: у
    /// спеклов бывает 1–2 соседа, и границы остаются раздутыми до порога 3, а
    /// порог 3 на мелком объекте выбросит сам объект.
    ///
    /// Объект — это **одна связная область**. Спеклы — отдельные мелкие
    /// компоненты. Поэтому границы берутся по наибольшей компоненте, а сколько
    /// пикселей осталось вне неё — возвращается отдельным числом, чтобы шум не
    /// исчезал из отчёта, а был виден.
    ///
    /// Если у объекта несколько настоящих частей (составной примитив — единый
    /// меш, но бывают силуэты из двух долей), берётся большая: она и определяет,
    /// где объект. Расхождение всё равно всплывёт — по `outside` и по IoU.
    pub fn largest_component_bounds(&self, id: u32) -> (Option<PixelBounds>, u64) {
        let (w, h) = (self.width, self.height);
        let mut seen = vec![false; w * h];
        let mut best: Option<(u64, PixelBounds)> = None;
        let mut total = 0u64;

        for v in 0..h {
            for u in 0..w {
                let start = v * w + u;
                if seen[start] || self.id_at(u, v) != Some(id) {
                    continue;
                }
                // Обход в ширину по связной компоненте.
                let mut stack = vec![start];
                seen[start] = true;
                let mut size = 0u64;
                let mut bounds: Option<PixelBounds> = None;
                while let Some(index) = stack.pop() {
                    let (cu, cv) = (index % w, index / w);
                    size += 1;
                    let pixel = PixelBounds {
                        min_u: cu as u32,
                        min_v: cv as u32,
                        max_u: cu as u32,
                        max_v: cv as u32,
                    };
                    bounds = Some(match bounds {
                        None => pixel,
                        Some(current) => PixelBounds {
                            min_u: current.min_u.min(pixel.min_u),
                            min_v: current.min_v.min(pixel.min_v),
                            max_u: current.max_u.max(pixel.max_u),
                            max_v: current.max_v.max(pixel.max_v),
                        },
                    });
                    for (du, dv) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                        let nu = cu as i64 + du;
                        let nv = cv as i64 + dv;
                        if nu < 0 || nv < 0 || nu >= w as i64 || nv >= h as i64 {
                            continue;
                        }
                        let neighbour = nv as usize * w + nu as usize;
                        if seen[neighbour] || self.id_at(nu as usize, nv as usize) != Some(id) {
                            continue;
                        }
                        seen[neighbour] = true;
                        stack.push(neighbour);
                    }
                }
                total += size;
                if best.as_ref().is_none_or(|(best_size, _)| size > *best_size) {
                    best = Some((size, bounds.expect("компонента непуста")));
                }
            }
        }

        match best {
            Some((size, bounds)) => (Some(bounds), total.saturating_sub(size)),
            None => (None, 0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_index_is_shifted_back_to_object_id() {
        // 0 — фон, 1..3 — объекты, то есть id 0..2.
        let mask = InstanceMask::from_values(3, 2, "index_.V", &[0.0, 1.0, 2.0, 3.0, 1.0, 0.0]);
        assert_eq!(mask.id_at(0, 0), None);
        assert_eq!(mask.id_at(1, 0), Some(0));
        assert_eq!(mask.id_at(2, 0), Some(1));
        assert_eq!(mask.id_at(0, 1), Some(2));
        assert_eq!(mask.id_at(2, 1), None);
        assert_eq!(mask.background_px, 2);
        assert_eq!(mask.noise_px, 0);
        assert_eq!(mask.unknown_px, 0);
        // Значение 1 (id 0) встречается дважды: (1, 0) и (0, 1).
        assert_eq!(mask.pixels_of(0), 2);
        assert_eq!(mask.counts().len(), 3);
    }

    #[test]
    fn antialiased_boundary_goes_to_dominant_object_and_is_counted_as_noise() {
        // 1.4 — смесь объекта 1 (60%) и 2 (40%): доминирует первый.
        // 1.5 — ровно пополам, округление даёт 2.
        let mask = InstanceMask::from_values(4, 1, "index_.V", &[1.0, 1.4, 1.5, 1.9]);
        assert_eq!(mask.pixels_of(0), 2, "1.0 и 1.4 → id 0");
        assert_eq!(mask.pixels_of(1), 2, "1.5 и 1.9 → id 1");
        assert_eq!(mask.noise_px, 3, "всё, что дальше 0.02 от целого");
        assert_eq!(mask.unknown_px, 0);
    }

    #[test]
    fn garbage_value_is_unknown_rather_than_invented_object() {
        let mask = InstanceMask::from_values(3, 1, "index_.V", &[1.0, f32::NAN, 1.0e10]);
        assert_eq!(mask.id_at(0, 0), Some(0));
        assert_eq!(mask.id_at(1, 0), None, "NaN — не объект");
        assert_eq!(mask.id_at(2, 0), None, "1e10 — не объект");
        assert_eq!(mask.unknown_px, 2);
    }

    #[test]
    fn short_buffer_is_not_silently_treated_as_background() {
        let mask = InstanceMask::from_values(4, 1, "index_.V", &[1.0, 1.0]);
        assert_eq!(mask.pixels_of(0), 2);
        assert_eq!(mask.unknown_px, 2, "недостающие пиксели — неизвестны");
    }

    #[test]
    fn bounds_and_shares_are_computed_from_pixels() {
        // Кадр 4×3: объект 0 занимает пиксели (1,1) и (2,1).
        let mut values = vec![0.0f32; 12];
        values[4 + 1] = 1.0; // вторая строка кадра
        values[4 + 2] = 1.0;
        let mask = InstanceMask::from_values(4, 3, "index_.V", &values);
        let bounds = mask.bounds_of(0).expect("границы есть");
        assert_eq!((bounds.min_u, bounds.min_v), (1, 1));
        assert_eq!((bounds.max_u, bounds.max_v), (2, 1));
        assert!((mask.share_of_frame(0) - 2.0 / 12.0).abs() < 1e-12);
        assert_eq!(mask.present_ids(), vec![0]);
    }

    /// Границы объекта — именно границы его пикселей, а не «где-то рядом».
    ///
    /// Страж от путаницы в разборе маски: если объект занимает маленький блок,
    /// `bounds_of` обязан вернуть этот блок. На реальном рендере мы получили
    /// 173 пикселя в bbox 221x104 — такой результат этот тест исключает для
    /// **разбора**, значит причина в том, что пишет AOV, а не в чтении.
    #[test]
    fn mask_bounds_are_tight_around_the_block() {
        let (w, h) = (16usize, 12usize);
        let mut values = vec![0.0f32; w * h];
        // Объект 0 (`pass_index = 1`) — блок 3x2 в (4, 5).
        for v in 5..7 {
            for u in 4..7 {
                values[v * w + u] = 1.0;
            }
        }
        // Объект 1 (`pass_index = 2`) — одиночный пиксель в (12, 2).
        values[2 * w + 12] = 2.0;

        let mask = InstanceMask::from_values(w, h, "index_.V", &values);
        let b0 = mask.bounds_of(0).expect("объект 0 есть в маске");
        assert_eq!((b0.min_u, b0.min_v, b0.max_u, b0.max_v), (4, 5, 6, 6));
        let b1 = mask.bounds_of(1).expect("объект 1 есть в маске");
        assert_eq!((b1.min_u, b1.min_v, b1.max_u, b1.max_v), (12, 2, 12, 2));
        assert!(mask.bounds_of(2).is_none(), "объекта 2 в маске нет");
        assert_eq!(mask.background_px, (w * h - 7) as u64);
        assert_eq!(mask.counts().get(&0).copied(), Some(6));
        assert_eq!(mask.counts().get(&1).copied(), Some(1));
    }

    /// Устойчивые границы не дают одиночному пикселю-выбросу растянуть bbox.
    #[test]
    fn core_bounds_ignore_isolated_outliers() {
        use crate::blender::raster::PixelBounds;
        let (w, h) = (20usize, 20usize);
        let mut values = vec![0.0f32; w * h];
        // Плотный блок 4x4 объекта 0 в (2..6, 2..6).
        for v in 2..6 {
            for u in 2..6 {
                values[v * w + u] = 1.0;
            }
        }
        // Одиночный выброс того же объекта далеко справа.
        values[15 * w + 17] = 1.0;

        let mask = InstanceMask::from_values(w, h, "index_.V", &values);
        let raw = mask.bounds_of(0).expect("границы есть");
        assert_eq!((raw.min_u, raw.max_u), (2, 17), "сырые границы растянуты");

        let (core, dropped) = mask.core_bounds_of(0, 1);
        let core: PixelBounds = core.expect("ядро есть");
        assert_eq!(
            (core.min_u, core.min_v, core.max_u, core.max_v),
            (2, 2, 5, 5),
            "выброс не должен влиять на устойчивые границы"
        );
        assert_eq!(dropped, 1, "отброшен ровно один выброс");
        // Счётчик пикселей при этом не меняется: видимость считается по всем.
        assert_eq!(mask.counts().get(&0).copied(), Some(17));
    }

    /// Границы берутся по наибольшей связной компоненте: спеклы рядом с
    /// силуэтом их не растягивают, но их количество видно.
    #[test]
    fn largest_component_bounds_ignore_speckles() {
        let (w, h) = (24usize, 24usize);
        let mut values = vec![0.0f32; w * h];
        // Силуэт объекта 0: блок 5x5 в (3..8, 3..8).
        for v in 3..8 {
            for u in 3..8 {
                values[v * w + u] = 1.0;
            }
        }
        // Спеклы: пара в (18, 2) и одиночка в (20, 20).
        values[2 * w + 18] = 1.0;
        values[2 * w + 19] = 1.0;
        values[20 * w + 20] = 1.0;

        let mask = InstanceMask::from_values(w, h, "index_.V", &values);
        let (bounds, outside) = mask.largest_component_bounds(0);
        let bounds = bounds.expect("компонента есть");
        assert_eq!(
            (bounds.min_u, bounds.min_v, bounds.max_u, bounds.max_v),
            (3, 3, 7, 7),
            "границы обязаны быть границами силуэта"
        );
        assert_eq!(outside, 3, "три спекла вне компоненты");
        assert_eq!(
            mask.counts().get(&0).copied(),
            Some(28),
            "всего 28 пикселей"
        );
        // Сырые границы при этом растянуты — тест фиксирует, зачем нужен метод.
        let raw = mask.bounds_of(0).expect("сырые");
        assert_eq!((raw.min_u, raw.max_u), (3, 20));
    }
}
