//! Чекпоинты: атомарная запись, resume с проверкой `cfg_hash`.
//!
//! Требование SPEC §13.1 («checkpoint/resume — обязательно») и SPEC §14.9
//! («воспроизводимый чекпоинт/resume-пайплайн») выполняется здесь тремя
//! инвариантами:
//!
//! 1. **Атомарность.** Модель пишется в `.tmp`-файл и переименовывается
//!    (`rename` в пределах одной ФС атомарен). Обрыв процесса не оставляет
//!    полузаписанный чекпоинт, который потом «успешно» загрузится мусором.
//!    Метаданные (`*.meta.json`) пишутся так же и **после** модели: наличие
//!    меты — признак завершённой записи.
//! 2. **Идентичность конфигурации.** `cfg_hash` — детерминированный хэш
//!    канонической JSON-сериализации [`RunConfig`]. Resume на другой
//!    архитектуре/данных/seq_len запрещён: числа абляций (SPEC §11) перестают
//!    быть сравнимыми, если «продолжить» обучение с изменённым конфигом.
//! 3. **Воспроизводимость ГПСЧ.** Случайность в тренере счётная
//!    (counter-based): состояние — это пара `(seed, step)`, поэтому в мету
//!    достаточно записать `rng_state = derive_seed(seed, канал, step)`, а не
//!    внутреннее состояние потока.
//!
//! ## Требование к `si-model`
//!
//! Веса сохраняются через `burn::record::Recorder`, поэтому от модели
//! требуется `SpatialIntel<B>: burn::record::Record`. В коде это записано явными
//! `where`-условиями (а не скрыто в трейте), чтобы требование было видно на
//! границе: если `Record` не выводится вместе с `Module`, достаточно добавить
//! его в `#[derive(..)]` у `SpatialIntel` — менять здесь ничего не придётся.
//!
//! ## Ограничение, которое приходится признать
//!
//! AdamW из Burn 0.20 (@ `burn::nn::optim`) не реализует `Record`: его моменты
//! `m`/`v` не сериализуются. Поэтому [`OptimizerState`] — это **описание
//! гиперпараметров и номера шага**, а не полное состояние оптимизатора:
//! после resume AdamW стартует с нулевыми моментами. Это честно фиксируется в
//! мете (`optimizer_moments: "rebooted"`) и в логе, чтобы это не выглядело как
//! бесшовный resume. Для коротких прогонов (SPEC §13.3: 2–3 дня) расхождение
//! ограничено первыми ~1–2k шагами после resume; для строгого сравнения
//! абляций используется один непрерывный прогон.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use burn::record::{DefaultFileRecorder, FullPrecisionSettings, Record, Recorder};
use burn::tensor::backend::Backend;
use serde::{Deserialize, Serialize};
use si_core::config::RunConfig;
use si_model::SpatialIntel;
use tracing::warn;

use crate::error::{Result, TrainError};

/// Версия формата чекпоинта (меняется при несовместимом изменении меты).
pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;

/// Суффикс файла метаданных. Наличие файла = запись завершена.
pub const META_SUFFIX: &str = ".meta.json";

/// Суффикс файла состояния оптимизатора.
pub const OPT_SUFFIX: &str = ".opt.json";

/// Суффикс файла весов модели (расширение рекордера `.mpk`).
pub const MODEL_SUFFIX: &str = ".model.mpk";

/// Полный чекпоинт: веса + позиция в обучении + идентичность конфигурации.
///
/// Модель хранится **по значению**: запись чекпоинта — это передача владения
/// рекордеру (так устроен `burn::record::Recorder`). Тренер после записи
/// возвращает модель из файла (см. `Trainer::save_checkpoint`), что заодно
/// проверяет, что чекпоинт читается.
///
/// `Debug` не выводится: `SpatialIntel<B>` не обязан его реализовывать, а
/// печатать веса бессмысленно. Диагностика идёт через [`CheckpointMeta`].
pub struct Checkpoint<B: Backend> {
    /// Номер оптимизационного шага (0-based, «сколько уже сделано»).
    pub step: usize,
    /// Сколько токенов модель видела (для сравнения matched-data, SPEC §11).
    pub tokens_seen: u64,
    /// Веса модели.
    pub model: SpatialIntel<B>,
    /// Путь к файлу состояния оптимизатора (пустая строка — не сохранялось).
    pub optimizer_state_path: String,
    /// Счётное состояние ГПСЧ (`derive_seed(seed, канал, step)`).
    pub rng_state: u64,
    /// Хэш [`RunConfig`] на момент записи.
    pub cfg_hash: String,
}

/// Метаданные чекпоинта — то, что можно прочитать без загрузки весов.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointMeta {
    /// Версия формата (см. [`CHECKPOINT_FORMAT_VERSION`]).
    pub version: u32,
    /// Номер шага.
    pub step: usize,
    /// Токенов просмотрено.
    pub tokens_seen: u64,
    /// Счётное состояние ГПСЧ.
    pub rng_state: u64,
    /// Хэш конфигурации.
    pub cfg_hash: String,
    /// Имя файла весов внутри каталога чекпоинтов.
    pub model_file: String,
    /// Путь к состоянию оптимизатора (относительно каталога или абсолютный).
    pub optimizer_state_path: String,
    /// Unix-время записи (секунды).
    pub created_unix_s: u64,
    /// Свободные заметки (например, «adam moments rebooted»).
    pub notes: Vec<String>,
}

impl CheckpointMeta {
    /// Имя чекпоинта (без суффикса), полученное из шага.
    pub fn name_for_step(step: usize) -> String {
        format!("step-{step:08}")
    }
}

/// Состояние оптимизатора: оглавление гиперпараметров и номер шага.
///
/// Моменты AdamW не сохраняются (см. модульную документацию).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizerState {
    /// Идентификатор оптимизатора (`adamw`).
    pub kind: String,
    /// Номер шага, к которому относится состояние.
    pub step: usize,
    /// Learning rate на этом шаге.
    pub lr: f64,
    /// AdamW beta1.
    pub beta1: f64,
    /// AdamW beta2.
    pub beta2: f64,
    /// AdamW eps.
    pub eps: f64,
    /// AdamW weight decay.
    pub weight_decay: f64,
    /// Что именно сохранено (`hyperparams_only`).
    pub contents: String,
}

impl OptimizerState {
    /// Состояние «только гиперпараметры» для текущего шага.
    pub fn hyperparams_only(cfg: &si_core::config::TrainConfig, step: usize, lr: f64) -> Self {
        Self {
            kind: "adamw".to_string(),
            step,
            lr,
            beta1: cfg.beta1,
            beta2: cfg.beta2,
            eps: cfg.eps,
            weight_decay: cfg.weight_decay,
            contents: "hyperparams_only".to_string(),
        }
    }
}

/// Детерминированный 64-битный хэш конфигурации запуска (FNV-1a по канонической JSON).
///
/// Криптостойкость не нужна: задача — отличить «та же конфигурация» от «другая».
/// FNV-1a выбран, потому что он реализуется в 5 строк без зависимостей и не
/// меняется между версиями (в отличие от `DefaultHasher`).
pub fn cfg_hash(cfg: &RunConfig) -> Result<String> {
    let bytes = serde_json::to_vec(cfg)?;
    Ok(format!("{:016x}", fnv1a64(&bytes)))
}

/// FNV-1a 64-bit.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Атомарная запись байтов: `<path>.tmp` → `rename`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = tmp_path(path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&tmp, bytes)?;
    // `fsync` файла: без него `rename` может опередить данные при потере питания.
    if let Ok(file) = std::fs::File::open(&tmp) {
        let _ = file.sync_all();
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Имя временного файла рядом с целевым.
fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().map(|s| s.to_os_string()).unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Менеджер каталога чекпоинтов.
///
/// Один экземпляр = один каталог + один рекордер. Создаётся тренером при
/// необходимости; дешёв, поэтому можно создавать перед каждой записью.
pub struct CheckpointManager<B: Backend> {
    dir: PathBuf,
    recorder: DefaultFileRecorder<FullPrecisionSettings>,
    marker: PhantomData<fn() -> B>,
}

impl<B: Backend> std::fmt::Debug for CheckpointManager<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckpointManager")
            .field("dir", &self.dir)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CheckpointManager<B> {
    /// Открыть (создать при необходимости) каталог чекпоинтов.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            recorder: DefaultFileRecorder::<FullPrecisionSettings>::new(),
            marker: PhantomData,
        })
    }

    /// Каталог чекпоинтов.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Путь к мете чекпоинта `name`.
    pub fn meta_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}{META_SUFFIX}"))
    }

    /// Записать чекпоинт (веса + мета) атомарно.
    ///
    /// Возвращает метаданные записанного чекпоинта.
    pub fn save(&self, ckpt: Checkpoint<B>) -> Result<CheckpointMeta>
    where
        SpatialIntel<B>: Record,
    {
        let Checkpoint {
            step,
            tokens_seen,
            model,
            optimizer_state_path,
            rng_state,
            cfg_hash,
        } = ckpt;

        let name = CheckpointMeta::name_for_step(step);
        let model_file = format!("{name}{MODEL_SUFFIX}");
        let model_path = self.dir.join(&model_file);
        let model_tmp = tmp_path(&model_path);

        // 1) веса во временный файл
        self.recorder
            .record(model, model_tmp.clone())
            .map_err(|e| TrainError::Checkpoint(format!("запись весов: {e:?}")))?;
        std::fs::rename(&model_tmp, &model_path)?;

        let mut notes = Vec::new();
        if optimizer_state_path.is_empty() {
            notes.push("optimizer_state: not saved (adam moments rebooted on resume)".to_string());
            warn!(
                step,
                "чекпоинт без состояния оптимизатора: моменты AdamW будут сброшены"
            );
        }

        let meta = CheckpointMeta {
            version: CHECKPOINT_FORMAT_VERSION,
            step,
            tokens_seen,
            rng_state,
            cfg_hash,
            model_file,
            optimizer_state_path,
            created_unix_s: unix_now(),
            notes,
        };
        // 2) мета — последней: её наличие означает завершённую запись
        write_atomic(&self.meta_path(&name), &serde_json::to_vec_pretty(&meta)?)?;
        Ok(meta)
    }

    /// Записать состояние оптимизатора (гиперпараметры + шаг) и вернуть путь.
    pub fn save_optimizer_state(&self, state: &OptimizerState) -> Result<String> {
        let name = CheckpointMeta::name_for_step(state.step);
        let file = format!("{name}{OPT_SUFFIX}");
        let path = self.dir.join(&file);
        write_atomic(&path, &serde_json::to_vec_pretty(state)?)?;
        Ok(file)
    }

    /// Прочитать метаданные по имени чекпоинта.
    pub fn read_meta(&self, name: &str) -> Result<CheckpointMeta> {
        let path = self.meta_path(name);
        let bytes = std::fs::read(&path).map_err(|e| {
            TrainError::Checkpoint(format!("нет меты {}: {e}", path.display()))
        })?;
        let meta: CheckpointMeta = serde_json::from_slice(&bytes)?;
        if meta.version != CHECKPOINT_FORMAT_VERSION {
            return Err(TrainError::Checkpoint(format!(
                "версия формата {} не поддерживается (ожидается {})",
                meta.version, CHECKPOINT_FORMAT_VERSION
            )));
        }
        Ok(meta)
    }

    /// Все завершённые чекпоинты каталога, по возрастанию шага.
    pub fn list(&self) -> Result<Vec<CheckpointMeta>> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if !name.ends_with(META_SUFFIX) {
                continue;
            }
            let stem = &name[..name.len() - META_SUFFIX.len()];
            match self.read_meta(stem) {
                Ok(meta) => out.push(meta),
                // Битые меты пропускаем: незавершённая запись не должна ломать resume.
                Err(e) => warn!(file = %entry.path().display(), error = %e, "пропуск меты"),
            }
        }
        out.sort_by_key(|m| m.step);
        Ok(out)
    }

    /// Последний завершённый чекпоинт (по максимальному шагу).
    pub fn latest(&self) -> Result<Option<CheckpointMeta>> {
        Ok(self.list()?.pop())
    }

    /// Загрузить чекпоинт по имени.
    ///
    /// `expect_cfg_hash = Some(h)` требует точного совпадения хэша; `None` —
    /// загрузка без проверки (используется в `si-cli export`, где конфиг берётся
    /// из чекпоинта, а не наоборот).
    pub fn load(
        &self,
        name: &str,
        device: &B::Device,
        expect_cfg_hash: Option<&str>,
    ) -> Result<(SpatialIntel<B>, CheckpointMeta)>
    where
        SpatialIntel<B>: Record,
    {
        let meta = self.read_meta(name)?;
        if let Some(expected) = expect_cfg_hash {
            if expected != meta.cfg_hash {
                return Err(TrainError::CfgHashMismatch {
                    expected: meta.cfg_hash.clone(),
                    got: expected.to_string(),
                });
            }
        }
        let path = self.dir.join(&meta.model_file);
        let model: SpatialIntel<B> = self
            .recorder
            .load(path, device)
            .map_err(|e| TrainError::Checkpoint(format!("чтение весов: {e:?}")))?;
        Ok((model, meta))
    }
}

/// Unix-время в секундах (`0`, если системные часы недоступны).
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use si_core::config::{LrSchedule, ModelConfig, TrainConfig};

    fn run_cfg(name: &str) -> RunConfig {
        RunConfig {
            name: name.to_string(),
            model: ModelConfig::prototype(),
            train: TrainConfig::default(),
            rl: None,
            out_dir: format!("/tmp/{name}"),
        }
    }

    #[test]
    fn cfg_hash_is_deterministic_and_sensitive() {
        let a = run_cfg("a");
        let b = run_cfg("a");
        let mut c = run_cfg("a");
        c.train.schedule = LrSchedule::InvSqrt;
        let ha = cfg_hash(&a).unwrap_or_default();
        let hb = cfg_hash(&b).unwrap_or_default();
        let hc = cfg_hash(&c).unwrap_or_default();
        assert_eq!(ha, hb);
        assert_ne!(ha, hc);
        assert_eq!(ha.len(), 16);
    }

    #[test]
    fn name_for_step_is_zero_padded() {
        assert_eq!(CheckpointMeta::name_for_step(7), "step-00000007");
    }

    #[test]
    fn atomic_write_creates_target_only() {
        let dir = std::env::temp_dir().join("si-train-test-atomic");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_default();
        let path = dir.join("x.json");
        write_atomic(&path, b"{\"a\":1}").unwrap_or_default();
        assert!(path.exists());
        assert!(!tmp_path(&path).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fnv1a_known_vector() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    }
}
