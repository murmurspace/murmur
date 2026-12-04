//! Чтение EXR-пассов, которые пишет Blender (`depth_0001.exr`, `index_0001.exr`).
//!
//! Модуль намеренно узкий: он умеет **только читать плоские (не deep) каналы**
//! и приводить их к `f32`. Вся интерпретация значений (что `0` — фон, что
//! `pass_index = id + 1`, что глубина в метрах) живёт выше — в
//! [`crate::blender::validate`] и [`crate::blender::mask`], чтобы читатель
//! формата не знал о QA и не мог «подогнать» данные под ожидаемый ответ.
//!
//! ## Почему каналы выбираются по имени, а не по индексу
//!
//! Blender пишет пассы по-разному в зависимости от версии и от того, чем
//! пасс записан:
//!
//! | Путь записи | Имя файла | Канал |
//! |---|---|---|
//! | композитор 5.x, AOV `si_index` → `file_output_items` | `index_0001.exr` | `index_.V` |
//! | композитор 4.x, `IndexOB` → `file_slots` | `index_0001.exr` | `index_.R` / `IndexOB` |
//! | depth-пасс (`use_pass_z`) | `depth_0001.exr` | `depth_.V` / `depth_.Z` |
//!
//! Индекс канала в этих вариантах разный, поэтому [`read_plane`] матчит
//! подсказки по **подстроке** имени канала, а если канал в файле ровно один —
//! берёт его, как бы он ни назывался (одноканальный файл не оставляет выбора,
//! и молча падать на нём было бы вредно).
//!
//! ## Ограничения
//!
//! * deep-данные и мип-уровни не поддерживаются (Blender их сюда не пишет);
//! * берётся первый валидный слой файла (Blender пишет один слой на пасс;
//!   `OPEN_EXR_MULTILAYER` с несколькими слоями отрендеренных пассов этим
//!   читателем не разбирается — для него нужен явный выбор слоя).

use std::path::Path;

use exr::image::read::read_first_flat_layer_from_file;
use exr::image::{FlatSamples, Layer};

use crate::error::{DataError, Result};

/// Плоский канал EXR: построчный массив значений `f32`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelPlane {
    /// Имя канала в файле (например `index_.V`) — попадает в отчёты, чтобы
    /// было видно, что именно прочитано.
    pub name: String,
    /// Ширина в пикселях.
    pub width: usize,
    /// Высота в пикселях.
    pub height: usize,
    /// Значения в порядке строк сверху вниз, внутри строки — слева направо.
    pub values: Vec<f32>,
}

impl ChannelPlane {
    /// Значение пикселя `(u, v)`; `None` — вне изображения.
    pub fn get(&self, u: usize, v: usize) -> Option<f32> {
        if u >= self.width || v >= self.height {
            return None;
        }
        self.values.get(v * self.width + u).copied()
    }

    /// Число пикселей.
    pub fn len(&self) -> usize {
        self.width * self.height
    }

    /// Пустой ли канал (изображение нулевого размера).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Прочитать первый плоский слой EXR и вернуть все его каналы.
///
/// Ошибка — не «тихий ноль»: отсутствующий или битый пасс должен останавливать
/// валидацию, иначе расхождение с рендером выглядело бы как «всё совпало».
pub fn read_planes(path: &Path) -> Result<Vec<ChannelPlane>> {
    let image = read_first_flat_layer_from_file(path).map_err(|error| {
        DataError::Blender(format!("не читается EXR {}: {error}", path.display()))
    })?;
    let layer: Layer<exr::image::AnyChannels<FlatSamples>> = image.layer_data;

    let width = layer.size.0;
    let height = layer.size.1;
    let expected = width * height;

    let mut planes = Vec::with_capacity(layer.channel_data.list.len());
    for channel in &layer.channel_data.list {
        let values = samples_to_f32(&channel.sample_data);
        if values.len() != expected {
            return Err(DataError::Blender(format!(
                "{}: канал {} имеет {} значений, ожидалось {} ({}x{})",
                path.display(),
                channel.name,
                values.len(),
                expected,
                width,
                height
            )));
        }
        planes.push(ChannelPlane {
            name: channel.name.to_string(),
            width,
            height,
            values,
        });
    }
    if planes.is_empty() {
        return Err(DataError::Blender(format!(
            "{}: в файле нет каналов",
            path.display()
        )));
    }
    Ok(planes)
}

/// Прочитать EXR и выбрать канал по подсказкам.
///
/// `preferred` — подсказки в порядке приоритета (`["index", "IndexOB"]`).
/// Сравнение регистронезависимое, по подстроке. Если ни одна подсказка не
/// совпала:
///
/// * в файле один канал — возвращается он (выбор отсутствует);
/// * каналов несколько — ошибка: угадывать, какой из них маска, нельзя.
pub fn read_plane(path: &Path, preferred: &[&str]) -> Result<ChannelPlane> {
    let mut planes = read_planes(path)?;
    if planes.len() == 1 {
        return Ok(planes.remove(0));
    }
    let mut best: Option<(usize, ChannelPlane)> = None;
    for hints in preferred.iter().enumerate() {
        let (priority, hint) = (hints.0, hints.1);
        let needle = hint.to_ascii_lowercase();
        for plane in &planes {
            let name = plane.name.to_ascii_lowercase();
            if name.contains(&needle) {
                // Чем раньше подсказка в списке, тем выше приоритет.
                let score = 1000 - priority;
                if best.as_ref().is_none_or(|(current, _)| score > *current) {
                    best = Some((score, plane.clone()));
                }
                break;
            }
        }
    }
    match best {
        Some((_, plane)) => Ok(plane),
        None => Err(DataError::Blender(format!(
            "{}: ни один канал не подошёл под {:?} (в файле: {:?})",
            path.display(),
            preferred,
            planes.iter().map(|p| &p.name).collect::<Vec<_>>()
        ))),
    }
}

/// Привести сэмплы любого типа EXR (`f16`/`f32`/`u32`) к `f32`.
fn samples_to_f32(samples: &FlatSamples) -> Vec<f32> {
    match samples {
        FlatSamples::F16(values) => values.iter().map(|v| v.to_f32()).collect(),
        FlatSamples::F32(values) => values.clone(),
        FlatSamples::U32(values) => values.iter().map(|&v| v as f32).collect(),
    }
}

/// Записать одноканальный `f32` EXR — **только для тестов**.
///
/// Нужен, чтобы проверять читатель без Blender: фикстура пишется тем же
/// крейтом, что и читается, но через независимый путь (запись), поэтому
/// ошибка в разборе заголовка/строк всё равно ловится.
#[cfg(test)]
pub(crate) fn write_test_plane(
    path: &Path,
    name: &str,
    width: usize,
    height: usize,
    values: &[f32],
) -> Result<()> {
    use exr::image::{AnyChannel, AnyChannels, Encoding, Image};
    use exr::math::Vec2;
    use exr::meta::header::LayerAttributes;
    use exr::prelude::WritableImage;

    assert_eq!(values.len(), width * height, "тестовая плоскость неполная");
    let channel = AnyChannel::new(name, FlatSamples::F32(values.to_vec()));
    let channels = AnyChannels {
        list: vec![channel].into(),
    };
    let layer = Layer::new(
        Vec2(width, height),
        LayerAttributes::default(),
        Encoding::UNCOMPRESSED,
        channels,
    );
    let image = Image::from_layer(layer);
    image
        .write()
        .to_file(path)
        .map_err(|error| DataError::Blender(format!("не пишется EXR {}: {error}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "si-data-exr-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("временный каталог создаётся");
        dir
    }

    #[test]
    fn reads_single_channel_float_plane() {
        let dir = temp_dir("single");
        let path = dir.join("index_.exr");
        let values = [0.0, 1.0, 2.0, 2.0, 1.0, 0.0];
        write_test_plane(&path, "index_.V", 3, 2, &values).expect("EXR пишется");

        let plane = read_plane(&path, &["index"]).expect("канал читается");
        assert_eq!(plane.name, "index_.V");
        assert_eq!((plane.width, plane.height), (3, 2));
        assert_eq!(plane.values, values.to_vec());
        assert_eq!(plane.get(0, 0), Some(0.0));
        assert_eq!(plane.get(2, 1), Some(0.0));
        assert_eq!(plane.get(3, 0), None, "за границей кадра значения нет");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prefers_hinted_channel_and_rejects_guessing() {
        let dir = temp_dir("multi");
        let path = dir.join("multi.exr");
        // Файл из нескольких каналов: `Z` и `index_.V`.
        {
            use exr::image::{AnyChannel, AnyChannels, Encoding, Image};
            use exr::math::Vec2;
            use exr::meta::header::LayerAttributes;
            use exr::prelude::WritableImage;
            let size = Vec2(2_usize, 2_usize);
            let channels: Vec<AnyChannel<FlatSamples>> = vec![
                AnyChannel::new("Z", FlatSamples::F32(vec![1.0, 2.0, 3.0, 4.0])),
                AnyChannel::new("index_.V", FlatSamples::F32(vec![5.0, 6.0, 7.0, 8.0])),
            ];
            // AnyChannels требует алфавитного порядка каналов.
            let mut channels = channels;
            channels.sort_by(|a, b| a.name.cmp(&b.name));
            let layer = Layer::new(
                size,
                LayerAttributes::default(),
                Encoding::UNCOMPRESSED,
                AnyChannels {
                    list: channels.into(),
                },
            );
            Image::from_layer(layer)
                .write()
                .to_file(&path)
                .expect("многоканальный EXR пишется");
        }

        let plane = read_plane(&path, &["index"]).expect("нужный канал найден");
        assert_eq!(plane.name, "index_.V");
        assert_eq!(plane.values, vec![5.0, 6.0, 7.0, 8.0]);

        // Без подсказки многоканальный файл — ошибка, а не «первый попавшийся».
        let error = read_plane(&path, &["depth"]).expect_err("угадывать нельзя");
        assert!(
            format!("{error}").contains("ни один канал не подошёл"),
            "получили {error}"
        );

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn missing_file_is_an_error_not_empty_plane() {
        let dir = temp_dir("missing");
        let path = dir.join("absent.exr");
        let error = read_plane(&path, &["index"]).expect_err("нет файла — ошибка");
        assert!(format!("{error}").contains("не читается EXR"), "{error}");
    }
}
