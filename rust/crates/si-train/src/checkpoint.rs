//! Чекпоинты: атомарная запись, полное состояние AdamW, resume с проверкой `cfg_hash`.
//!
//! Требование SPEC §13.1 («checkpoint/resume — обязательно») и SPEC §14.9
//! («воспроизводимый чекпоинт/resume-пайплайн») выполняется здесь четырьмя
//! инвариантами:
//!
//! 1. **Атомарность.** Каждый файл пишется в `<path>.tmp` и переименовывается
//!    (`rename` в пределах одной ФС атомарен). Обрыв процесса не оставляет
//!    полузаписанный чекпоинт, который потом «успешно» загрузится мусором.
//!    Метаданные (`*.meta.json`) пишутся **последними**: наличие меты —
//!    признак завершённой записи.
//! 2. **Идентичность конфигурации.** `cfg_hash` — детерминированный хэш
//!    канонической JSON-сериализации [`RunConfig`]. Resume на другой
//!    архитектуре/данных/seq_len запрещён: числа абляций (SPEC §11) перестают
//!    быть сравнимыми, если «продолжить» обучение с изменённым конфигом.
//! 3. **Воспроизводимость ГПСЧ.** Случайность в тренере счётная
//!    (counter-based): состояние — это пара `(seed, step)`, поэтому в мету
//!    достаточно записать `rng_state = derive_seed(seed, канал, step)`, а не
//!    внутреннее состояние потока.
//! 4. **Полное состояние оптимизатора.** В Burn 0.22 `ModuleOptimizer`
//!    сериализуем (`TRAIN` §3.3, §5.5): моменты AdamW `m`/`v` пишутся в
//!    `.opt.bpk` и восстанавливаются на resume. Это решение D5 плана
//!    миграции — адամ-моменты больше не «перезапускаются с нуля».
//!
//! ## Формат файлов (версия [`CHECKPOINT_FORMAT_VERSION`] = 2)
//!
//! | Файл | Что внутри | Как пишется |
//! |---|---|---|
//! | `<name>.model.bpk` | веса модели, burnpack | `ModuleRecord::into_bytes` + [`write_atomic`] |
//! | `<name>.opt.bpk` | полное состояние `ModuleOptimizer` (в т.ч. моменты AdamW) | `ModuleOptimizer::into_bytes` + [`write_atomic`] |
//! | `<name>.meta.json` | `cfg_hash`, шаг, позиция потока данных, `rng_state`, `ModelConfig`, дескриптор оптимизатора | [`write_atomic`], **последней** |
//!
//! ## Позиция в потоке данных
//!
//! `.meta.json` несёт `position = (epoch, cursor)` — место в источнике батчей
//! (см. [`crate::data_loader::BatchPosition`]). Без него resume восстанавливал
//! веса, оптимизатор и номер шага, но начинал **другую** эпоху с нулевого окна:
//! обучение продолжалось на других данных, и все сравнения «до/после рестарта»
//! (SPEC §14.9) были недействительны. Поле `Option` с `#[serde(default)]`,
//! поэтому чекпоинты, записанные до его появления, читаются как прежде
//! (`position = None` — resume честно предупреждает, что окна не совпадут).
//!
//! **Несовместимость.** В версии 1 (Burn 0.21) веса писались MessagePack-ом
//! (`.model.mpk`) через файловый рекордер, а состояние оптимизатора было только
//! «оглавлением гиперпараметров» (`hyperparams_only`): моментов AdamW в файле
//! не было. В Burn 0.22 рекордеров не существует (`TRAIN` §5.1) и `.mpk`
//! не читается, поэтому чекпоинты v1
//! несовместимы: [`CheckpointManager::read_meta`] отвергает чужую версию
//! формата с явной ошибкой, а не пытается их «как-то» прочитать. Продовых
//! чекпоинтов на момент миграции нет (план §9.10), так что миграция старых
//! каталогов не реализуется.
//!
//! ## Retention (чистка каталога)
//!
//! Один чекпоинт — тройка `meta + model + opt`, на модели проекта это ~550 МБ.
//! Ночной прогон `runs/night2` накопил 16 ГБ на 29 чекпоинтах, а прогон на
//! 39 332 шага при `ckpt_every = 1000` дал бы ~22 ГБ. Поэтому у каталога есть
//! правило хранения ([`CheckpointManager::prune`]):
//!
//! * «последние `n` по шагу» (`TrainConfig::ckpt_keep`) **плюс** лучший по
//!   валидации — [`CheckpointManager::write_best`] кладёт маркер `best.json`,
//!   и такой чекпоинт не удаляется никогда;
//! * удаляются только **целые тройки** файлов шага (если хоть одного файла нет,
//!   шаг пропускается с `WARN`: полуудалённое состояние не создаётся);
//! * шаг, который сейчас читается ([`CheckpointManager::hold_read`]), не
//!   удаляется (в пределах процесса: чужой процесс виден только по `flock`,
//!   которого здесь нет);
//! * чистка идёт **после** успешной записи нового чекпоинта, а не до;
//! * `keep = None`/`0` — ничего не удаляется (прежнее поведение).
//!
//! Мета удаляется первой: наличие `.meta.json` — признак завершённой записи,
//! поэтому прерванная чистка не оставляет мету без весов.
//!
//! ## Почему мета несёт `ModelConfig`
//!
//! В 0.22 загрузка идёт через [`Module::try_load_record`], то есть **в уже
//! существующий модуль**: `ModuleRecord` не умеет конструировать модель из
//! ничего. Поэтому мета содержит `model_config` (JSON), и
//! [`CheckpointManager::load`] строит скелет `SpatialIntel::init(&cfg, device)`
//! и накладывает на него запись. Побочный плюс: чекпоинт самодокументирован —
//! `si export`/`si eval` не обязаны иметь рядом конфиг запуска.
//!
//! Важно для resume: `ModuleRecord` восстанавливает **те же** `ParamId`
//! (`TRAIN` §10.6), поэтому состояние оптимизатора, ключёванное по `ParamId`,
//! после пары `load` (веса) + `load_optimizer` (моменты) остаётся валидным.
//! Копирование тензоров в свежесозданную модель вместо загрузки дало бы новые
//! `ParamId` и потерю моментов — так делать нельзя.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::store::{ModuleRecord, RecordError};
use burn::tensor::{Bytes, Device};
use serde::{Deserialize, Serialize};
use si_core::config::{ModelConfig, RunConfig};
use si_model::SpatialIntel;
use tracing::{info, warn};

use crate::data_loader::BatchPosition;
use crate::error::{Result, TrainError};

/// Версия формата чекпоинта (меняется при несовместимом изменении файлов/меты).
///
/// * `1` — Burn 0.21: веса в MessagePack (`.model.mpk`), состояние
///   оптимизатора — только гиперпараметры (`hyperparams_only`).
/// * `2` — Burn 0.22: веса и состояние AdamW в burnpack (`.bpk`), полное
///   состояние оптимизатора (`contents = "full"`).
pub const CHECKPOINT_FORMAT_VERSION: u32 = 2;

/// Суффикс файла метаданных. Наличие файла = запись завершена.
pub const META_SUFFIX: &str = ".meta.json";

/// Суффикс файла состояния оптимизатора (burnpack: моменты AdamW).
pub const OPT_SUFFIX: &str = ".opt.bpk";

/// Суффикс файла весов модели (burnpack).
pub const MODEL_SUFFIX: &str = ".model.bpk";

/// Файл-маркер лучшего по валидации чекпоинта (лежит в каталоге чекпоинтов).
///
/// Отдельный файл, а не поле меты: лучший шаг может быть признан лучшим позже
/// (после валидации), и переписывать ради этого 550-МБ чекпоинт нельзя.
pub const BEST_MARKER_FILE: &str = "best.json";

/// Полный чекпоинт: веса + состояние оптимизатора + позиция в обучении.
///
/// Модель хранится **по значению**: `Module::into_record` потребляет модуль
/// (так устроен Burn 0.22). Тренер после записи возвращает модель из файла
/// (см. `Trainer::save_checkpoint`) — это заодно проверяет, что чекпоинт
/// читается.
///
/// Оптимизатор — по ссылке: `ModuleOptimizer::into_bytes(&self)` не потребляет
/// состояние, поэтому тренеру не нужно ни клонировать его, ни изымать.
///
/// `Debug` не выводится: `SpatialIntel` его не реализует, а печатать веса
/// бессмысленно. Диагностика идёт через [`CheckpointMeta`].
pub struct Checkpoint<'a> {
    /// Номер оптимизационного шага (0-based, «сколько уже сделано»).
    pub step: usize,
    /// Сколько токенов модель видела (для сравнения matched-data, SPEC §11).
    pub tokens_seen: u64,
    /// Позиция в потоке данных: эпоха и курсор окон на момент записи.
    ///
    /// `None` — источник позицию не сообщает (прочие провайдеры); тогда resume
    /// продолжит с начала потока, и мета честно это фиксирует.
    pub position: Option<BatchPosition>,
    /// Веса модели.
    pub model: SpatialIntel,
    /// Полное состояние AdamW; `None` — чекпоинт только с весами.
    pub optimizer: Option<&'a ModuleOptimizer>,
    /// Дескриптор гиперпараметров оптимизатора (попадает в мету).
    pub optimizer_state: Option<OptimizerState>,
    /// Счётное состояние ГПСЧ (`derive_seed(seed, канал, step)`).
    pub rng_state: u64,
    /// Хэш [`RunConfig`] на момент записи.
    pub cfg_hash: String,
    /// Конфигурация модели: по ней строится скелет при загрузке.
    pub model_config: ModelConfig,
}

impl std::fmt::Debug for Checkpoint<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint")
            .field("step", &self.step)
            .field("tokens_seen", &self.tokens_seen)
            .field("position", &self.position)
            .field("cfg_hash", &self.cfg_hash)
            .field("optimizer", &self.optimizer.is_some())
            .field("rng_state", &self.rng_state)
            .finish_non_exhaustive()
    }
}

/// Метаданные чекпоинта — то, что можно прочитать без загрузки весов.
///
/// `Eq` не выводится: дескриптор оптимизатора содержит `f64`-гиперпараметры.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointMeta {
    /// Версия формата (см. [`CHECKPOINT_FORMAT_VERSION`]).
    pub version: u32,
    /// Номер шага.
    pub step: usize,
    /// Токенов просмотрено.
    pub tokens_seen: u64,
    /// Позиция в потоке данных (эпоха + курсор окон) на момент записи.
    ///
    /// `None` в чекпоинтах, записанных до появления поля: resume обязан
    /// предупредить, что окна после рестарта совпадать не обязаны.
    #[serde(default)]
    pub position: Option<BatchPosition>,
    /// Счётное состояние ГПСЧ.
    pub rng_state: u64,
    /// Хэш конфигурации.
    pub cfg_hash: String,
    /// Имя файла весов внутри каталога чекпоинтов.
    pub model_file: String,
    /// Имя файла состояния оптимизатора (пустая строка — не сохранялось).
    pub optimizer_file: String,
    /// Гиперпараметры AdamW на момент записи.
    pub optimizer: Option<OptimizerState>,
    /// `ModelConfig` в JSON: по нему строится скелет модели при загрузке.
    pub model_config: String,
    /// Unix-время записи (секунды).
    pub created_unix_s: u64,
    /// Свободные заметки (например, «optimizer state not saved»).
    pub notes: Vec<String>,
}

impl CheckpointMeta {
    /// Имя чекпоинта (без суффикса), полученное из шага.
    pub fn name_for_step(step: usize) -> String {
        format!("step-{step:08}")
    }

    /// Конфигурация модели, восстановленная из меты.
    pub fn model_config(&self) -> Result<ModelConfig> {
        if self.model_config.is_empty() {
            return Err(TrainError::Checkpoint(
                "в мете нет model_config: чекпоинт не самодостаточен".into(),
            ));
        }
        serde_json::from_str(&self.model_config)
            .map_err(|e| TrainError::Checkpoint(format!("model_config в мете не читается: {e}")))
    }

    /// Сохранено ли полное состояние оптимизатора (моменты AdamW).
    pub fn has_optimizer_state(&self) -> bool {
        !self.optimizer_file.is_empty()
    }

    /// Позиция в потоке данных, если она сохранена.
    pub fn position(&self) -> Option<BatchPosition> {
        self.position
    }
}

/// Состояние оптимизатора: гиперпараметры и номер шага.
///
/// Моменты AdamW (`m`/`v`) лежат в файле `.opt.bpk` рядом с метой; здесь —
/// только оглавление, по которому можно понять, с какими гиперпараметрами
/// снят чекпоинт. Поле [`OptimizerState::contents`] честно фиксирует, что
/// сохранено: в формате v2 — `"full"`.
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
    /// Что именно сохранено (`full` — гиперпараметры + моменты в `.opt.bpk`).
    pub contents: String,
}

impl OptimizerState {
    /// Полное состояние для текущего шага (`contents = "full"`).
    pub fn full(cfg: &si_core::config::TrainConfig, step: usize, lr: f64) -> Self {
        Self {
            kind: "adamw".to_string(),
            step,
            lr,
            beta1: cfg.beta1,
            beta2: cfg.beta2,
            eps: cfg.eps,
            weight_decay: cfg.weight_decay,
            contents: "full".to_string(),
        }
    }
}

/// Лучший по валидации чекпоинт (маркер [`BEST_MARKER_FILE`]).
///
/// Хранится один маркер на каталог: «лучший» — свойство текущего прогона.
/// Когда появляется новый лучший, прежний перестаёт быть особенным и живёт по
/// общему правилу (`ckpt_keep`) — иначе каталог рос бы вместе с числом
/// улучшений валидации.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BestCheckpoint {
    /// Шаг лучшего чекпоинта.
    pub step: usize,
    /// Валидационная perplexity на этом шаге.
    pub val_ppl: f64,
    /// Unix-время, когда шаг был признан лучшим (секунды).
    #[serde(default)]
    pub created_unix_s: u64,
}

/// Что сделала чистка каталога ([`CheckpointManager::prune`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruneReport {
    /// Шаги, которые оставлены (последние `n` и лучший).
    pub kept: Vec<usize>,
    /// Шаги, чьи тройки файлов удалены.
    pub removed: Vec<usize>,
    /// Шаг, помеченный лучшим по валидации (`None` — маркера нет).
    pub best_step: Option<usize>,
    /// Шаги, не удалённые из-за открытого чтения.
    pub kept_open_reads: Vec<usize>,
    /// Шаги, не удалённые из-за неполной тройки файлов.
    pub kept_incomplete: Vec<usize>,
    /// Освобождено байт (по размеру удалённых файлов).
    pub bytes_freed: u64,
}

impl PruneReport {
    /// Ничего не удалено (чистка выключена или удалять было нечего).
    pub fn is_empty(&self) -> bool {
        self.removed.is_empty()
    }
}

/// Реестр открытых чтений чекпоинтов (пути мет) в пределах процесса.
///
/// Retention обязан пропускать шаг, который читают прямо сейчас: удаление файла
/// из-под читателя — гонка, из-за которой `resume`/`eval` падают на середине.
static ACTIVE_READS: LazyLock<Mutex<BTreeSet<PathBuf>>> =
    LazyLock::new(|| Mutex::new(BTreeSet::new()));

/// Хранитель открытого чтения: пока жив, чекпоинт не удаляется чисткой.
#[derive(Debug)]
pub struct CheckpointReadGuard {
    /// Путь меты читаемого чекпоинта.
    path: PathBuf,
}

impl Drop for CheckpointReadGuard {
    fn drop(&mut self) {
        if let Ok(mut set) = ACTIVE_READS.lock() {
            set.remove(&self.path);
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
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Прочитать burnpack-файл в `Bytes` (общий код весов и состояния AdamW).
fn read_burnpack(path: &Path, what: &str) -> Result<Bytes> {
    let bytes = std::fs::read(path).map_err(|e| {
        TrainError::Checkpoint(format!("{what}: не читается {}: {e}", path.display()))
    })?;
    Ok(Bytes::from_bytes_vec(bytes))
}

/// Менеджер каталога чекпоинтов.
///
/// Один экземпляр = один каталог. Не-generic: в 0.22 бэкенд не является
/// параметром типа, а рекордера больше нет. Дешёв — можно создавать перед
/// каждой записью.
#[derive(Debug)]
pub struct CheckpointManager {
    dir: PathBuf,
}

impl CheckpointManager {
    /// Открыть (создать при необходимости) каталог чекпоинтов.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    /// Каталог чекпоинтов.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Путь к мете чекпоинта `name`.
    pub fn meta_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}{META_SUFFIX}"))
    }

    /// Путь к файлу весов чекпоинта `name`.
    pub fn model_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}{MODEL_SUFFIX}"))
    }

    /// Путь к файлу состояния оптимизатора чекпоинта `name`.
    pub fn optimizer_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}{OPT_SUFFIX}"))
    }

    /// Записать чекпоинт (веса + состояние AdamW + мета) атомарно.
    ///
    /// Порядок важен: сначала веса, затем состояние оптимизатора, последней —
    /// мета. Наличие меты означает, что пара файлов уже на диске.
    pub fn save(&self, ckpt: Checkpoint<'_>) -> Result<CheckpointMeta> {
        let Checkpoint {
            step,
            tokens_seen,
            position,
            model,
            optimizer,
            optimizer_state,
            rng_state,
            cfg_hash,
            model_config,
        } = ckpt;

        let name = CheckpointMeta::name_for_step(step);
        let model_file = format!("{name}{MODEL_SUFFIX}");

        // 1) веса: запись → burnpack-байты → атомарная замена файла.
        let model_bytes = model
            .into_record()
            .into_bytes()
            .map_err(|e| TrainError::Checkpoint(format!("сериализация весов: {e}")))?;
        write_atomic(&self.dir.join(&model_file), &model_bytes)?;

        // 2) состояние оптимизатора: моменты AdamW в отдельном burnpack-файле.
        let mut notes = Vec::new();
        let optimizer_file = match optimizer {
            Some(opt) => {
                let bytes = opt.into_bytes().map_err(|e| {
                    TrainError::Checkpoint(format!("сериализация оптимизатора: {e}"))
                })?;
                let file = format!("{name}{OPT_SUFFIX}");
                write_atomic(&self.dir.join(&file), &bytes)?;
                file
            }
            None => {
                notes.push(
                    "optimizer_state: not saved (adam moments rebooted on resume)".to_string(),
                );
                warn!(
                    step,
                    "чекпоинт без состояния оптимизатора: моменты AdamW будут сброшены"
                );
                String::new()
            }
        };

        let meta = CheckpointMeta {
            version: CHECKPOINT_FORMAT_VERSION,
            step,
            tokens_seen,
            position,
            rng_state,
            cfg_hash,
            model_file,
            optimizer_file,
            optimizer: optimizer_state,
            model_config: serde_json::to_string(&model_config)?,
            created_unix_s: unix_now(),
            notes,
        };
        // 3) мета — последней: её наличие означает завершённую запись.
        write_atomic(&self.meta_path(&name), &serde_json::to_vec_pretty(&meta)?)?;
        Ok(meta)
    }

    /// Прочитать метаданные по имени чекпоинта.
    pub fn read_meta(&self, name: &str) -> Result<CheckpointMeta> {
        let path = self.meta_path(name);
        let bytes = std::fs::read(&path)
            .map_err(|e| TrainError::Checkpoint(format!("нет меты {}: {e}", path.display())))?;
        let meta: CheckpointMeta = serde_json::from_slice(&bytes)?;
        if meta.version != CHECKPOINT_FORMAT_VERSION {
            return Err(TrainError::Checkpoint(format!(
                "версия формата {} не поддерживается (ожидается {}): чекпоинты v1 \
                 (Burn 0.21, MessagePack `.mpk`, без моментов AdamW) миграцией не читаются",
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
    /// загрузка без проверки (используется в `si-cli export/eval`, где конфиг
    /// берётся из чекпоинта, а не наоборот).
    ///
    /// Скелет модели строится по `model_config` из меты и заполняется записью:
    /// `ModuleRecord` восстанавливает `ParamId` из файла, поэтому состояние
    /// оптимизатора остаётся валидным (см. модульную документацию).
    pub fn load(
        &self,
        name: &str,
        device: &Device,
        expect_cfg_hash: Option<&str>,
    ) -> Result<(SpatialIntel, CheckpointMeta)> {
        let meta = self.read_meta(name)?;
        // Пока живёт хранитель, retention не удалит файлы этого шага.
        let _reading = self.hold_meta(self.meta_path(name));
        if let Some(expected) = expect_cfg_hash
            && expected != meta.cfg_hash
        {
            return Err(TrainError::CfgHashMismatch {
                expected: meta.cfg_hash.clone(),
                got: expected.to_string(),
            });
        }
        let model_cfg = meta.model_config()?;
        let path = self.dir.join(&meta.model_file);
        let record = ModuleRecord::from_bytes(read_burnpack(&path, "веса")?)
            .map_err(|e| TrainError::Checkpoint(format!("чтение весов {}: {e}", path.display())))?;
        let model = SpatialIntel::init(&model_cfg, device)
            .try_load_record(record)
            .map_err(|e| {
                TrainError::Checkpoint(format!(
                    "веса не применяются к модели {}: {e}",
                    path.display()
                ))
            })?;
        Ok((model, meta))
    }

    /// Путь к маркеру лучшего по валидации чекпоинта.
    pub fn best_path(&self) -> PathBuf {
        self.dir.join(BEST_MARKER_FILE)
    }

    /// Записать маркер «лучший по валидации» для шага `step`.
    ///
    /// Маркер пишется **после** чекпоинта: retention читает его и не удаляет
    /// помеченный шаг (см. [`Self::prune`]).
    pub fn write_best(&self, step: usize, val_ppl: f64) -> Result<BestCheckpoint> {
        let best = BestCheckpoint {
            step,
            val_ppl,
            created_unix_s: unix_now(),
        };
        write_atomic(&self.best_path(), &serde_json::to_vec_pretty(&best)?)?;
        info!(
            step,
            val_ppl,
            path = %self.best_path().display(),
            "чекпоинт помечен лучшим по валидации: retention его не удалит"
        );
        Ok(best)
    }

    /// Прочитать маркер лучшего чекпоинта (`None` — маркера нет или он битый).
    pub fn read_best(&self) -> Option<BestCheckpoint> {
        let path = self.best_path();
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => {
                warn!(path = %path.display(), error = %e, "маркер лучшего чекпоинта не читается");
                return None;
            }
        };
        match serde_json::from_slice::<BestCheckpoint>(&bytes) {
            Ok(best) => Some(best),
            Err(e) => {
                warn!(
                    path = %path.display(),
                    error = %e,
                    "маркер лучшего чекпоинта битый: лучший шаг считается неизвестным"
                );
                None
            }
        }
    }

    /// Отметить чтение чекпоинта шага `step`: пока хранитель жив, чистка его не
    /// тронет.
    pub fn hold_read(&self, step: usize) -> CheckpointReadGuard {
        self.hold_meta(self.meta_path(&CheckpointMeta::name_for_step(step)))
    }

    /// То же по пути меты (в [`Self::load`] известен `name`, а не шаг).
    fn hold_meta(&self, path: PathBuf) -> CheckpointReadGuard {
        if let Ok(mut set) = ACTIVE_READS.lock() {
            set.insert(path.clone());
        }
        CheckpointReadGuard { path }
    }

    /// Читается ли чекпоинт шага `step` прямо сейчас (в этом процессе).
    pub fn is_reading(&self, step: usize) -> bool {
        let path = self.meta_path(&CheckpointMeta::name_for_step(step));
        ACTIVE_READS
            .lock()
            .map(|set| set.contains(&path))
            .unwrap_or(false)
    }

    /// Почистить каталог: оставить последние `keep` шагов и лучший по валидации.
    ///
    /// Правила (см. документацию модуля):
    ///
    /// * `keep = None`/`Some(0)` — ничего не удаляется, прежнее поведение;
    /// * шаг с маркером [`BEST_MARKER_FILE`] не удаляется никогда;
    /// * удаляется только целая тройка `meta + model + opt`; неполная тройка
    ///   пропускается с `WARN` (полуудалённое состояние не создаётся);
    /// * шаг с открытым чтением ([`Self::hold_read`]) пропускается;
    /// * мета удаляется первой — прерванная чистка не оставляет мету без весов.
    ///
    /// Вызывать **после** успешной записи нового чекпоинта: иначе каталог на
    /// мгновение остался бы без самого свежего шага.
    pub fn prune(&self, keep: Option<usize>) -> Result<PruneReport> {
        let mut report = PruneReport {
            best_step: self.read_best().map(|b| b.step),
            ..PruneReport::default()
        };
        let Some(keep_n) = keep.filter(|n| *n > 0) else {
            info!(
                dir = %self.dir.display(),
                "retention выключен (ckpt_keep = None/0): чекпоинты не удаляются"
            );
            return Ok(report);
        };

        let metas = self.list()?;
        let total = metas.len();
        // Последние `n` по шагу: `list()` уже отсортирован по возрастанию.
        let mut keep_steps: BTreeSet<usize> =
            metas.iter().rev().take(keep_n).map(|m| m.step).collect();
        if let Some(best) = report.best_step
            && metas.iter().any(|m| m.step == best)
        {
            keep_steps.insert(best);
        }

        for meta in &metas {
            if keep_steps.contains(&meta.step) {
                report.kept.push(meta.step);
                continue;
            }
            if self.is_reading(meta.step) {
                warn!(
                    step = meta.step,
                    "retention: чекпоинт читается прямо сейчас — не удаляю"
                );
                report.kept_open_reads.push(meta.step);
                continue;
            }

            // Тройка файлов шага: без меты чекпоинт не загрузить, без весов —
            // тем более, поэтому неполную тройку не трогаем.
            let mut files = vec![self.meta_path(&CheckpointMeta::name_for_step(meta.step))];
            for file in [&meta.model_file, &meta.optimizer_file] {
                if !file.is_empty() {
                    files.push(self.dir.join(file));
                }
            }
            if let Some(missing) = files.iter().find(|p| !p.exists()) {
                warn!(
                    step = meta.step,
                    missing = %missing.display(),
                    "retention: тройка файлов неполная — шаг оставлен как есть"
                );
                report.kept_incomplete.push(meta.step);
                continue;
            }

            let bytes: u64 = files
                .iter()
                .filter_map(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
                .sum();
            // Мета — первой: наличие `.meta.json` означает завершённую запись.
            let mut removed_files = 0usize;
            for path in &files {
                match std::fs::remove_file(path) {
                    Ok(()) => removed_files += 1,
                    Err(e) => {
                        // Ночной прогон не должен падать из-за чистки, но
                        // молчать об этом нельзя: иначе диск кончится тихо.
                        warn!(
                            step = meta.step,
                            path = %path.display(),
                            error = %e,
                            "retention: файл чекпоинта не удалился"
                        );
                    }
                }
            }
            if removed_files == files.len() {
                report.removed.push(meta.step);
                report.bytes_freed = report.bytes_freed.saturating_add(bytes);
                info!(
                    step = meta.step,
                    keep = keep_n,
                    best_step = report.best_step,
                    bytes_freed = bytes,
                    reason = "шаг не входит в последние N и не лучший по валидации",
                    "retention: чекпоинт удалён"
                );
            }
        }

        info!(
            dir = %self.dir.display(),
            keep = keep_n,
            total_before = total,
            best_step = report.best_step,
            kept = ?report.kept,
            removed = ?report.removed,
            kept_open_reads = ?report.kept_open_reads,
            kept_incomplete = ?report.kept_incomplete,
            bytes_freed = report.bytes_freed,
            "retention: каталог чекпоинтов почищен"
        );
        Ok(report)
    }

    /// Восстановить состояние оптимизатора из чекпоинта `name`.
    ///
    /// `optimizer` — текущий оптимизатор тренера: `ModuleOptimizer::from_bytes`
    /// потребляет его и возвращает с восстановленным состоянием. Если
    /// состояние не сохранялось, возвращается исходный оптимизатор и пишется
    /// предупреждение (моменты AdamW начнутся с нуля — это видно в мете).
    pub fn load_optimizer(
        &self,
        name: &str,
        optimizer: ModuleOptimizer,
    ) -> Result<ModuleOptimizer> {
        let meta = self.read_meta(name)?;
        let _reading = self.hold_meta(self.meta_path(name));
        if !meta.has_optimizer_state() {
            warn!(
                step = meta.step,
                "в чекпоинте нет состояния оптимизатора: моменты AdamW перезапущены с нуля"
            );
            return Ok(optimizer);
        }
        let path = self.dir.join(&meta.optimizer_file);
        optimizer
            .from_bytes(read_burnpack(&path, "состояние оптимизатора")?)
            .map_err(|e| {
                TrainError::Checkpoint(format!(
                    "состояние оптимизатора не читается {}: {e}",
                    path.display()
                ))
            })
    }
}

/// Unix-время в секундах (`0`, если системные часы недоступны).
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Привести `RecordError` к [`TrainError`] (для мест, где удобен `?`).
impl From<RecordError> for TrainError {
    fn from(e: RecordError) -> Self {
        TrainError::Checkpoint(format!("burnpack: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::AdamWConfig;
    use si_core::config::{LrSchedule, TrainConfig};

    fn run_cfg(name: &str) -> RunConfig {
        RunConfig {
            name: name.to_string(),
            model: ModelConfig::prototype(),
            train: TrainConfig::default(),
            rl: None,
            out_dir: format!("/tmp/{name}"),
        }
    }

    /// Уменьшенная модель для roundtrip-теста: реальная запись весов
    /// (burnpack) на десятки мегабайт в unit-тесте не нужна.
    fn tiny_model_cfg() -> ModelConfig {
        let mut cfg = ModelConfig::prototype();
        cfg.vocab_size = 64;
        cfg.d_model = 32;
        cfg.max_seq_len = 64;
        cfg.n_layers = 2;
        cfg.full_attention_interval = 2;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 1;
        cfg.head_dim = 16;
        cfg.mlp.hidden = 64;
        cfg.dca.enabled = false;
        cfg.dca.k_first = 0;
        cfg.dca.k_last = 0;
        cfg.rec.core_start = 1;
        cfg.rec.core_end = 2;
        cfg.vision = None;
        cfg.gdn.n_heads = 2;
        cfg.gdn.head_k_dim = 16;
        cfg.gdn.head_v_dim = 16;
        cfg
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("si-train-ckpt-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Сохранить крошечный чекпоинт шага `step` (модель + состояние AdamW).
    ///
    /// Retention работает с файлами, а не с весами, поэтому модель берётся
    /// минимальная: цель теста — состав тройки `meta + model + opt`.
    fn save_tiny(
        manager: &CheckpointManager,
        model_cfg: &ModelConfig,
        device: &Device,
        optimizer: &ModuleOptimizer,
        step: usize,
    ) {
        let model = SpatialIntel::init(model_cfg, device);
        let train = TrainConfig::default();
        let ckpt = Checkpoint {
            step,
            tokens_seen: step as u64,
            position: Some(BatchPosition {
                epoch: 0,
                cursor: step,
            }),
            model,
            optimizer: Some(optimizer),
            optimizer_state: Some(OptimizerState::full(&train, step, 1e-3)),
            rng_state: 0,
            cfg_hash: "00000000000000ab".to_string(),
            model_config: model_cfg.clone(),
        };
        manager.save(ckpt).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Шаги завершённых чекпоинтов каталога (по возрастанию).
    fn steps_in(manager: &CheckpointManager) -> Vec<usize> {
        manager
            .list()
            .unwrap_or_else(|e| panic!("{e}"))
            .iter()
            .map(|m| m.step)
            .collect()
    }

    /// `keep = 2` и лучший шаг 3: остаются лучший и два последних, старые
    /// удаляются целиком (мета + веса + состояние оптимизатора).
    #[test]
    fn prune_keeps_last_two_plus_best_and_removes_whole_triples() {
        let dir = temp_dir("prune-keep2");
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::flex().autodiff();
        let model_cfg = tiny_model_cfg();
        let optimizer = AdamWConfig::new().init();
        for step in 1..=6 {
            save_tiny(&manager, &model_cfg, &device, &optimizer, step);
        }
        manager
            .write_best(3, 12.5)
            .unwrap_or_else(|e| panic!("{e}"));

        let report = manager.prune(Some(2)).unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(
            steps_in(&manager),
            vec![3, 5, 6],
            "состав каталога после чистки"
        );
        assert_eq!(report.best_step, Some(3));
        assert_eq!(report.removed, vec![1, 2, 4], "удалены не те шаги");
        assert!(report.bytes_freed > 0, "освобождение не посчитано");

        // Удалённые шаги исчезли тройками: меты без весов не остаётся.
        for step in [1usize, 2, 4] {
            let name = CheckpointMeta::name_for_step(step);
            assert!(!manager.meta_path(&name).exists(), "мета шага {step} цела");
            assert!(!manager.model_path(&name).exists(), "веса шага {step} целы");
            assert!(
                !manager.optimizer_path(&name).exists(),
                "состояние AdamW шага {step} цело"
            );
        }
        // Оставленные шаги целы целиком (загружаемы).
        for step in [3usize, 5, 6] {
            let name = CheckpointMeta::name_for_step(step);
            assert!(manager.meta_path(&name).exists());
            assert!(manager.model_path(&name).exists());
            assert!(manager.optimizer_path(&name).exists());
            manager
                .load(&name, &device, Some("00000000000000ab"))
                .unwrap_or_else(|e| panic!("чекпоинт шага {step} не читается: {e}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Лучший по валидации не удаляется, даже когда он самый старый.
    #[test]
    fn best_checkpoint_survives_every_prune_even_when_old() {
        let dir = temp_dir("prune-best-old");
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::flex().autodiff();
        let model_cfg = tiny_model_cfg();
        let optimizer = AdamWConfig::new().init();
        for step in 1..=3 {
            save_tiny(&manager, &model_cfg, &device, &optimizer, step);
        }
        manager
            .write_best(1, 7.25)
            .unwrap_or_else(|e| panic!("{e}"));

        // Дальше — ещё семь записей с чисткой на каждой (как ночной прогон).
        for step in 4..=10 {
            save_tiny(&manager, &model_cfg, &device, &optimizer, step);
            manager.prune(Some(2)).unwrap_or_else(|e| panic!("{e}"));
            assert!(
                manager
                    .meta_path(&CheckpointMeta::name_for_step(1))
                    .exists(),
                "лучший шаг 1 удалён на шаге {step}"
            );
        }
        assert_eq!(steps_in(&manager), vec![1, 9, 10]);
        // Маркер перечитывается и после чисток.
        assert_eq!(manager.read_best().map(|b| b.step), Some(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `keep = None` и `keep = 0` — прежнее поведение: ничего не удаляется.
    #[test]
    fn prune_disabled_keeps_everything() {
        let dir = temp_dir("prune-off");
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::flex().autodiff();
        let model_cfg = tiny_model_cfg();
        let optimizer = AdamWConfig::new().init();
        for step in 1..=4 {
            save_tiny(&manager, &model_cfg, &device, &optimizer, step);
        }
        for keep in [None, Some(0)] {
            let report = manager.prune(keep).unwrap_or_else(|e| panic!("{e}"));
            assert!(report.is_empty(), "при keep = {keep:?} что-то удалено");
            assert_eq!(steps_in(&manager), vec![1, 2, 3, 4]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Тройка файлов неполная — шаг не трогаем (иначе остался бы мусор).
    #[test]
    fn prune_skips_incomplete_triple() {
        let dir = temp_dir("prune-incomplete");
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::flex().autodiff();
        let model_cfg = tiny_model_cfg();
        let optimizer = AdamWConfig::new().init();
        for step in 1..=3 {
            save_tiny(&manager, &model_cfg, &device, &optimizer, step);
        }
        // Имитация оборванной записи: весов первого шага нет.
        let name = CheckpointMeta::name_for_step(1);
        std::fs::remove_file(manager.model_path(&name)).unwrap_or_else(|e| panic!("{e}"));

        let report = manager.prune(Some(1)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(report.kept_incomplete, vec![1]);
        assert!(report.removed.is_empty() || report.removed == vec![2]);
        assert!(
            manager.meta_path(&name).exists(),
            "мета неполной тройки удалена — шаг стал нечитаемым молча"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Пока чекпоинт читается, retention его не удаляет.
    #[test]
    fn prune_does_not_delete_checkpoint_under_open_read() {
        let dir = temp_dir("prune-open-read");
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::flex().autodiff();
        let model_cfg = tiny_model_cfg();
        let optimizer = AdamWConfig::new().init();
        for step in 1..=3 {
            save_tiny(&manager, &model_cfg, &device, &optimizer, step);
        }

        let guard = manager.hold_read(1);
        assert!(manager.is_reading(1), "чтение не отмечено");
        let report = manager.prune(Some(1)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(report.kept_open_reads, vec![1]);
        assert!(
            manager
                .meta_path(&CheckpointMeta::name_for_step(1))
                .exists(),
            "чекпоинт удалён из-под читателя"
        );
        drop(guard);

        // Чтение закрыто — шаг снова подлежит чистке.
        assert!(!manager.is_reading(1));
        manager.prune(Some(1)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(steps_in(&manager), vec![3]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Битый маркер лучшего чекпоинта не роняет чистку: считаем, что лучшего нет.
    #[test]
    fn broken_best_marker_is_tolerated() {
        let dir = temp_dir("prune-broken-best");
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::flex().autodiff();
        let model_cfg = tiny_model_cfg();
        let optimizer = AdamWConfig::new().init();
        for step in 1..=2 {
            save_tiny(&manager, &model_cfg, &device, &optimizer, step);
        }
        std::fs::write(manager.best_path(), b"{ not json").unwrap_or_else(|e| panic!("{e}"));
        assert!(manager.read_best().is_none());
        let report = manager.prune(Some(1)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(report.best_step, None);
        assert_eq!(report.removed, vec![1]);
        assert_eq!(steps_in(&manager), vec![2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Старый `config.json` (записанный до появления `ckpt_keep`) читается, а
    /// его сериализация байт-в-байт прежняя — значит `cfg_hash` чужих
    /// чекпоинтов не меняется и `--resume` проходит.
    ///
    /// Фикстура — реальный `runs/night1b/config.json` прогона ночи (1833 байта).
    #[test]
    fn old_config_json_still_deserializes_and_hashes_identically() {
        const OLD_CONFIG: &str = include_str!("../tests/fixtures/config-night1b-old.json");
        let cfg: RunConfig = serde_json::from_str(OLD_CONFIG)
            .unwrap_or_else(|e| panic!("старый config.json не читается: {e}"));
        assert_eq!(
            cfg.train.ckpt_keep, None,
            "в старом конфиге нет ключа — retention обязан быть выключен"
        );
        assert_eq!(cfg.train.ckpt_keep_effective(), None);

        let pretty = serde_json::to_string_pretty(&cfg).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            pretty,
            OLD_CONFIG.trim_end(),
            "сериализация старого config.json изменилась: cfg_hash поедет и resume \
             на прежних чекпоинтах сломается"
        );
        assert!(
            !serde_json::to_string(&cfg.train)
                .unwrap_or_else(|e| panic!("{e}"))
                .contains("ckpt_keep"),
            "при ckpt_keep = None ключ не должен попадать в канонический JSON"
        );
        assert_eq!(
            cfg_hash(&cfg).unwrap_or_else(|e| panic!("{e}")),
            "f237965004717257",
            "cfg_hash старого прогона изменился"
        );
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

    /// Обратная совместимость: мета, записанная до появления `position`,
    /// читается без паники, а отсутствие позиции видно вызывающему коду.
    #[test]
    fn old_meta_without_position_is_still_readable() {
        let dir = temp_dir("old-meta");
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));
        // Ровно формат v2 без поля `position` (так писали до фикса).
        let old_meta = r#"{
  "version": 2,
  "step": 5,
  "tokens_seen": 1024,
  "rng_state": 7,
  "cfg_hash": "00000000000000aa",
  "model_file": "step-00000005.model.bpk",
  "optimizer_file": "",
  "optimizer": null,
  "model_config": "{}",
  "created_unix_s": 0,
  "notes": []
}"#;
        write_atomic(&manager.meta_path("step-00000005"), old_meta.as_bytes())
            .unwrap_or_else(|e| panic!("{e}"));
        let meta = manager
            .read_meta("step-00000005")
            .unwrap_or_else(|e| panic!("старая мета обязана читаться: {e}"));
        assert_eq!(meta.step, 5);
        assert_eq!(
            meta.position, None,
            "без поля позиция неизвестна — resume обязан предупредить"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_creates_target_only() {
        let dir = temp_dir("atomic");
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

    /// Roundtrip: записали чекпоинт (веса + мета) → прочитали обратно.
    ///
    /// Проверяется не только «файл есть», но и что веса совпали: сравнение
    /// делается по норме разности тензоров, без перечисления путей.
    #[test]
    fn save_load_roundtrip_preserves_weights() {
        let dir = temp_dir("roundtrip");
        std::fs::create_dir_all(&dir).unwrap_or_default();
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));

        let model_cfg = tiny_model_cfg();
        let device = Device::flex();
        let model = SpatialIntel::init(&model_cfg, &device);
        let before: Vec<f32> = collect_params(&model, &device);

        let train = TrainConfig::default();
        let ckpt = Checkpoint {
            step: 3,
            tokens_seen: 4_096,
            position: Some(BatchPosition {
                epoch: 2,
                cursor: 17,
            }),
            model,
            optimizer: None,
            optimizer_state: Some(OptimizerState::full(&train, 3, 1e-3)),
            rng_state: 0xDEAD_BEEF,
            cfg_hash: "00000000000000aa".to_string(),
            model_config: model_cfg.clone(),
        };
        let meta = manager.save(ckpt).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(meta.version, CHECKPOINT_FORMAT_VERSION);
        assert_eq!(meta.model_file, "step-00000003.model.bpk");
        assert_eq!(
            meta.position,
            Some(BatchPosition {
                epoch: 2,
                cursor: 17
            }),
            "позиция потока данных обязана попасть в мету"
        );
        assert!(manager.model_path("step-00000003").exists());
        assert!(!meta.has_optimizer_state(), "оптимизатор не передавался");

        let name = CheckpointMeta::name_for_step(3);
        let (loaded, meta2) = manager
            .load(&name, &device, Some("00000000000000aa"))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(meta, meta2);
        assert_eq!(
            meta2.model_config().unwrap_or_else(|e| panic!("{e}")),
            model_cfg
        );
        let after = collect_params(&loaded, &device);
        assert_eq!(before.len(), after.len(), "число параметров изменилось");
        for (a, b) in before.iter().zip(after.iter()) {
            assert!((a - b).abs() <= 1e-6, "вес изменился: {a} != {b}");
        }

        // Чужой cfg_hash отвергается, а не «загружается молча».
        let err = manager
            .load(&name, &device, Some("00000000000000bb"))
            .err()
            .map(|e| e.code());
        assert_eq!(err, Some("cfg_hash_mismatch"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Roundtrip **полного** состояния AdamW (решение D5b) — проверка resume-а.
    ///
    /// Смысл: после «сохранил → загрузил» следующий шаг оптимизатора обязан
    /// дать те же веса, что и непрерывный прогон. Если бы моменты `m`/`v` не
    /// попадали в файл (формат v1), второй шаг пошёл бы из нулевых моментов и
    /// веса разошлись бы. Сравниваются именно веса после второго шага, а не
    /// байты файла: порядок тензоров в burnpack-записи не гарантирован
    /// (состояние хранится в `HashMap` по `ParamId`).
    #[test]
    fn optimizer_state_roundtrip_keeps_adam_moments() {
        use burn::optim::{AdamWConfig, ModuleOptimizer};

        let dir = temp_dir("optim");
        std::fs::create_dir_all(&dir).unwrap_or_default();
        let manager = CheckpointManager::new(&dir).unwrap_or_else(|e| panic!("{e}"));

        let model_cfg = tiny_model_cfg();
        let device = Device::flex().autodiff();
        let mut optimizer = AdamWConfig::new().init();

        // Шаг 1: у AdamW появляются моменты.
        let model = SpatialIntel::init(&model_cfg, &device);
        let model = train_once(model, &mut optimizer, &model_cfg, &device);

        let train = TrainConfig::default();
        let ckpt = Checkpoint {
            step: 1,
            tokens_seen: 4,
            position: Some(BatchPosition {
                epoch: 1,
                cursor: 5,
            }),
            model,
            optimizer: Some(&optimizer),
            optimizer_state: Some(OptimizerState::full(&train, 1, 1e-3)),
            rng_state: 7,
            cfg_hash: "00000000000000cc".to_string(),
            model_config: model_cfg.clone(),
        };
        let meta = manager.save(ckpt).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            meta.has_optimizer_state(),
            "моменты AdamW должны быть в файле"
        );
        assert_eq!(meta.optimizer_file, "step-00000001.opt.bpk");
        assert_eq!(
            meta.optimizer.as_ref().map(|o| o.contents.as_str()),
            Some("full")
        );

        let name = CheckpointMeta::name_for_step(1);
        let (loaded_model, _) = manager
            .load(&name, &device, Some("00000000000000cc"))
            .unwrap_or_else(|e| panic!("{e}"));
        let loaded_optimizer: ModuleOptimizer = manager
            .load_optimizer(&name, AdamWConfig::new().init())
            .unwrap_or_else(|e| panic!("{e}"));

        // Непрерывный прогон (шаг 2) против прогона из чекпоинта.
        let mut optim_a = optimizer;
        let mut optim_b = loaded_optimizer;
        let a = train_once(loaded_model.clone(), &mut optim_a, &model_cfg, &device);
        let b = train_once(loaded_model, &mut optim_b, &model_cfg, &device);
        let wa = collect_params(&a, &device);
        let wb = collect_params(&b, &device);
        assert_eq!(wa.len(), wb.len());
        for (x, y) in wa.iter().zip(wb.iter()) {
            assert!(
                (x - y).abs() <= 1e-6,
                "шаг из чекпоинта разошёлся с непрерывным: {x} != {y}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Один шаг SGD-AdamW по фиксированному входу (детерминированно).
    fn train_once(
        model: SpatialIntel,
        optimizer: &mut burn::optim::ModuleOptimizer,
        cfg: &ModelConfig,
        device: &Device,
    ) -> SpatialIntel {
        use burn::optim::GradientsParams;

        let input = crate::data_loader::int_tensor_2d(vec![1, 2, 3, 4], 1, 4, device);
        let logits = model.forward_logits(input, None, None, cfg);
        let loss = logits.sum();
        let grads = loss.backward();
        let params = GradientsParams::from_grads(grads, &model);
        optimizer.step(1e-3, model, params)
    }

    /// Прочитать все float-параметры модели на хост (порядок обхода стабилен).
    fn collect_params(model: &SpatialIntel, device: &Device) -> Vec<f32> {
        struct Collector {
            out: Vec<f32>,
            device: Device,
        }
        impl burn::module::ModuleVisitor for Collector {
            fn visit_float<const D: usize>(
                &mut self,
                param: &burn::module::Param<burn::tensor::Tensor<D>>,
            ) {
                let values = param.val().to_device(&self.device).into_data();
                self.out.extend(
                    values
                        .try_to_vec_as::<f32>()
                        .unwrap_or_else(|e| panic!("чтение параметра: {e}")),
                );
            }
        }
        let mut collector = Collector {
            out: Vec::new(),
            device: device.clone(),
        };
        model.visit(&mut collector);
        collector.out
    }
}
