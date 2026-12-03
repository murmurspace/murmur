//! Батчи для SFT: упаковка токенов, детерминированные эпохи, padding-маска.
//!
//! ## Граница ответственности с `si-data`
//!
//! `si-data` владеет корпусами и токенизацией (SPEC §7), `si-train` — формой
//! тензоров и порядком обхода. Чтобы тренер не зависел от конкретной версии
//! `si-data`, граница описана типами этого модуля:
//!
//! * [`Document`] — уже токенизированный документ (`Vec<u32>`) плюс, возможно,
//!   пред-декодированное изображение `CHW f32` (декодирование и ресайз —
//!   задача `si-data`, здесь нет ни PNG/JPEG-декодера, ни ресайзера);
//! * [`read_flat_tokens`] — сырой поток `tokens.bin` (`u32` little-endian),
//!   который пишет подготовка данных.
//!
//! Адаптер «корпус `si-data` → [`Document`]» пишется в `si-data` (или тонким
//! impl-ом в CLI) и не содержит логики обучения. Если бы тренер импортировал
//! типы `si-data` напрямую, любое изменение схемы корпуса ломало бы тренер —
//! этого избегаем.
//!
//! ## Детерминизм
//!
//! Порядок документов в эпохе — чистая функция `(seed, epoch)`:
//! `SplitMix64::new(derive_seed(seed, КАНАЛ, epoch))` + Fisher–Yates. Значит,
//! resume с любого шага и воспроизведение абляции не требуют сохранения
//! состояния источника данных — достаточно `(seed, epoch, cursor)`.
//!
//! ## Режимы упаковки
//!
//! * [`PackingMode::Concat`] — документы конкатенируются через EOS, окна
//!   режутся сплошняком (максимальная загрузка токенов, для текста/математики).
//! * [`PackingMode::DocumentAligned`] — одно окно на документ с паддингом до
//!   `seq_len` (нужно для мультимодальных примеров: изображение привязано к
//!   документу). Паддинг помечается нулём в `loss_mask`.
//!
//! ## Границы документов и служебные id
//!
//! Id `eos` и `pad` **не угадываются**: они приходят в [`BatchSpec`] из
//! `meta.json` (его пишет `si prepare-data`) или из самого `tokenizer.json`.
//! Прежние константы (`pad = 0`, `eos = 1`) были дефектом: у byte-level BPE
//! `EOS` (`<|endoftext|>`) занимает id 0, а id 1 — это печатный `!`, поэтому
//! упаковка вставляла между документами настоящий восклицательный знак.
//!
//! Маска лосса в [`PackingMode::Concat`] обнуляет ровно те позиции, где
//! предсказание пересекает границу документа: позиция `j` предсказывает
//! `tokens[j + 1]`, и если `tokens[j] == eos`, то целью был бы первый токен
//! следующего документа. Такое предсказание невозможно (предыдущий документ
//! о нём ничего не знает) и только портит лосс, поэтому `loss_mask[j] = 0`.
//!
//! ## Позиция в потоке
//!
//! Пара `(epoch, cursor)` из [`BatchPosition`] полностью описывает место в
//! потоке: порядок документов в эпохе — чистая функция `(seed, epoch)`, значит
//! [`BatchProvider::seek`] восстанавливает ровно те окна, что были до
//! перезапуска.

use std::path::Path;

use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use si_core::rng::{SplitMix64, derive_seed};

use crate::error::{Result, TrainError};

/// Канал `derive_seed` для перемешивания эпох.
const CHANNEL_EPOCH_ORDER: u64 = 0x0E;

/// Как формируются окна фиксированной длины.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackingMode {
    /// Сплошная конкатенация документов через EOS (без паддинга).
    Concat,
    /// Один документ на окно, паддинг до `seq_len` (`loss_mask = 0`).
    DocumentAligned,
}

/// Спецификация нарезки батчей.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchSpec {
    /// Длина окна (число предсказываемых позиций).
    pub seq_len: usize,
    /// Размер батча.
    pub batch: usize,
    /// Токен паддинга (не участвует в лоссе).
    ///
    /// `None` — свободного id в словаре модели нет (`tokenizer_vocab ==
    /// model_vocab`), и подставлять символ из словаря под паддинг нельзя:
    /// тогда работает [`PackingMode::Concat`] без паддинга и с честной маской.
    pub pad_token: Option<u32>,
    /// Токен конца документа (разделитель документов в `tokens.bin`).
    pub eos_token: u32,
    /// Выбрасывать ли последний неполный батч эпохи.
    pub drop_last: bool,
    /// Режим упаковки.
    pub mode: PackingMode,
}

impl BatchSpec {
    /// Спецификация из конфигурации обучения и **фактических** id токенизатора.
    ///
    /// `eos_token` и `pad_token` обязаны приходить снаружи (`meta.json` каталога
    /// данных → `eos_token`/`pad_token`, иначе `tokenizer.json` →
    /// [`free_pad_token`]): угадывать их нельзя. У byte-level BPE `EOS`
    /// (`<|endoftext|>`) занимает id 0, а id 1 — печатный `!`, поэтому прежние
    /// константы `pad = 0`, `eos = 1` портили границы документов.
    ///
    /// Режим по умолчанию — [`PackingMode::Concat`]: он не нуждается в паддинге
    /// вовсе, поэтому работает и при `pad_token = None`.
    pub fn from_train(
        train: &si_core::config::TrainConfig,
        eos_token: u32,
        pad_token: Option<u32>,
    ) -> Self {
        Self {
            seq_len: train.seq_len,
            batch: train.micro_batch,
            pad_token,
            eos_token,
            drop_last: false,
            mode: PackingMode::Concat,
        }
    }

    /// Проверка внутренней согласованности.
    pub fn validate(&self) -> Result<()> {
        if self.seq_len == 0 {
            return Err(TrainError::Data("seq_len должен быть > 0".into()));
        }
        if self.batch == 0 {
            return Err(TrainError::Data("batch должен быть > 0".into()));
        }
        if self.pad_token == Some(self.eos_token) {
            return Err(TrainError::Data(
                "pad_token и eos_token должны различаться: паддинг, совпавший с \
                 разделителем документов, делает границу неотличимой от конца окна"
                    .into(),
            ));
        }
        if self.mode == PackingMode::DocumentAligned && self.pad_token.is_none() {
            return Err(TrainError::Data(
                "PackingMode::DocumentAligned требует pad_token: дописывать окно до \
                 seq_len нечем; используйте Concat (паддинг не нужен)"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Свободный id для паддинга или `None`, если его нет.
///
/// Паддинг обязан быть id, которого **не производит** токенизация: иначе
/// паддинг — осмысленный символ и модель учится его предсказывать. Свободные
/// id лежат в `[tokenizer_vocab, model_vocab)` — это «хвост» embedding'а,
/// зарезервированный под служебные токены. Если такого хвоста нет (словарь
/// токенизатора занимает весь embedding), возвращается `None`: упаковка идёт
/// без паддинга ([`PackingMode::Concat`]).
pub fn free_pad_token(eos_token: u32, tokenizer_vocab: usize, model_vocab: usize) -> Option<u32> {
    if tokenizer_vocab >= model_vocab {
        return None;
    }
    let pad = u32::try_from(tokenizer_vocab).ok()?;
    // Свободный id не может совпасть с eos (eos < tokenizer_vocab), но проверка
    // дешёвая и защищает от рассогласованных аргументов.
    if pad == eos_token { None } else { Some(pad) }
}

/// Пред-декодированное изображение в порядке `CHW`, `f32`.
///
/// Нормировка (mean/std SigLIP-2), ресайз до `VisionConfig::image_size` и
/// conversion из байтов — ответственность `si-data`; здесь только перенос в
/// тензор. Это сознательная граница: иначе тренер тянул бы декодеры
/// изображений и повторял бы предобработку eval-пайплайна.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageTensor {
    /// Каналов (3 для RGB).
    pub channels: usize,
    /// Высота.
    pub height: usize,
    /// Ширина.
    pub width: usize,
    /// Плоские `CHW` значения длиной `channels * height * width`.
    pub data: Vec<f32>,
}

impl ImageTensor {
    /// Проверить, что длина буфера соответствует объявленным размерам.
    pub fn validate(&self) -> Result<()> {
        let expect = self
            .channels
            .checked_mul(self.height)
            .and_then(|x| x.checked_mul(self.width))
            .ok_or_else(|| TrainError::Data("переполнение размеров изображения".into()))?;
        if self.data.len() != expect {
            return Err(TrainError::Data(format!(
                "изображение {}x{}x{} требует {} значений, получено {}",
                self.channels,
                self.height,
                self.width,
                expect,
                self.data.len()
            )));
        }
        Ok(())
    }
}

/// Документ корпуса: токены + (опционально) изображение.
#[derive(Debug, Clone, PartialEq)]
pub struct Document {
    /// Токены документа (без EOS — EOS добавляется при упаковке).
    pub tokens: Vec<u32>,
    /// Изображение, к которому относится документ (мультимодальный этап 2–3).
    pub image: Option<ImageTensor>,
}

impl Document {
    /// Текстовый документ.
    pub fn text(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            image: None,
        }
    }

    /// Документ с изображением.
    pub fn multimodal(tokens: Vec<u32>, image: ImageTensor) -> Self {
        Self {
            tokens,
            image: Some(image),
        }
    }
}

/// Одно окно, готовое к сборке в тензоры.
///
/// `tokens.len() == seq_len + 1`: вход — `[0..seq_len]`, цель — `[1..]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedSample {
    /// `seq_len + 1` токенов.
    pub tokens: Vec<u32>,
    /// Маска лосса по предсказываемым позициям (`seq_len` значений).
    pub mask: Vec<f32>,
    /// Изображение примера (только для [`PackingMode::DocumentAligned`]).
    pub image: Option<ImageTensor>,
}

/// Упаковать документы в окна для эпохи `epoch`.
pub fn pack_documents(
    docs: &[Document],
    spec: &BatchSpec,
    seed: u64,
    epoch: u64,
) -> Result<Vec<PackedSample>> {
    spec.validate()?;
    if docs.is_empty() {
        return Ok(Vec::new());
    }
    let mut order: Vec<usize> = (0..docs.len()).collect();
    let mut rng = SplitMix64::new(derive_seed(seed, CHANNEL_EPOCH_ORDER, epoch));
    rng.shuffle(&mut order);

    match spec.mode {
        PackingMode::Concat => pack_concat(docs, &order, spec),
        PackingMode::DocumentAligned => pack_document_aligned(docs, &order, spec),
    }
}

/// Сплошная упаковка: буфер токенов режется окнами `seq_len + 1`.
///
/// После каждого документа в буфер кладётся **один** `eos` — это и есть
/// размеченная граница. Позиции окна, где предсказание пересекало бы такую
/// границу (`tokens[j] == eos` → цель — первый токен следующего документа),
/// обнуляются в маске: предсказывать первый токен документа по предыдущему
/// нельзя, это не «продолжение текста», а утечка границы.
fn pack_concat(docs: &[Document], order: &[usize], spec: &BatchSpec) -> Result<Vec<PackedSample>> {
    let window = spec.seq_len + 1;
    let mut out = Vec::new();
    let mut buffer: Vec<u32> = Vec::with_capacity(window * 4);
    for &idx in order {
        let doc = docs
            .get(idx)
            .ok_or_else(|| TrainError::Data(format!("индекс документа {idx} вне корпуса")))?;
        if doc.image.is_some() {
            return Err(TrainError::Data(
                "PackingMode::Concat не поддерживает изображения: \
                 используйте DocumentAligned, иначе картинка теряет привязку к документу"
                    .into(),
            ));
        }
        if doc.tokens.is_empty() {
            continue;
        }
        buffer.extend_from_slice(&doc.tokens);
        buffer.push(spec.eos_token);
        while buffer.len() >= window {
            let tokens = buffer.drain(..window).collect::<Vec<u32>>();
            // Последний токен — цель последней позиции; он не входит во вход.
            if tokens.len() != window {
                return Err(TrainError::Data("окно собрано неверной длины".into()));
            }
            // `j` предсказывает `tokens[j + 1]`; граница документа проходит там,
            // где входом служит EOS. Ровно эти позиции и обнуляются.
            let mask = tokens[..spec.seq_len]
                .iter()
                .map(|t| if *t == spec.eos_token { 0.0 } else { 1.0 })
                .collect();
            out.push(PackedSample {
                tokens,
                mask,
                image: None,
            });
        }
    }
    // Хвост короче окна отбрасывается: паддинг в Concat-режиме только испортил бы
    // плотность (SPEC §9: бюджет токенов — узкое место).
    Ok(out)
}

/// Один документ на окно, паддинг до `seq_len + 1`, маска — по реальным токенам.
fn pack_document_aligned(
    docs: &[Document],
    order: &[usize],
    spec: &BatchSpec,
) -> Result<Vec<PackedSample>> {
    let window = spec.seq_len + 1;
    // Проверено в `validate`; здесь — чтобы не полагаться на порядок вызовов.
    let pad = spec.pad_token.ok_or_else(|| {
        TrainError::Data(
            "PackingMode::DocumentAligned требует pad_token (свободного id в словаре нет)"
                .into(),
        )
    })?;
    let mut out = Vec::with_capacity(order.len());
    for &idx in order {
        let doc = docs
            .get(idx)
            .ok_or_else(|| TrainError::Data(format!("индекс документа {idx} вне корпуса")))?;
        if doc.tokens.is_empty() {
            continue;
        }
        if let Some(image) = &doc.image {
            image.validate()?;
        }
        let mut tokens = Vec::with_capacity(window);
        tokens.extend(doc.tokens.iter().copied().take(window - 1));
        tokens.push(spec.eos_token);
        let real = tokens.len(); // включая EOS
        tokens.resize(window, pad);

        // Позиция `j` предсказывает `tokens[j + 1]`; реальны те, где цель — не паддинг.
        // Граница документа здесь не пересекается (в окне ровно один документ),
        // а позиция `real - 1` (EOS как вход) уже обнулена условием `j + 1 < real`.
        let mut mask = vec![0.0f32; spec.seq_len];
        for (j, m) in mask.iter_mut().enumerate() {
            if j + 1 < real {
                *m = 1.0;
            }
        }
        out.push(PackedSample {
            tokens,
            mask,
            image: doc.image.clone(),
        });
    }
    Ok(out)
}

/// Один батч в тензорной форме.
///
/// Не-generic: в Burn 0.22 бэкенд не является параметром типа, устройство
/// выбирается в рантайме через [`Device`], который держит батчер.
///
/// `Debug` реализован вручную: печатать тензоры целиком бессмысленно.
pub struct Batch {
    /// Входные токены `[batch, seq]`.
    pub input: Tensor<2, Int>,
    /// Цели (сдвиг на одну позицию) `[batch, seq]`.
    pub targets: Tensor<2, Int>,
    /// Маска лосса `[batch, seq]` (0.0 — паддинг/нецелевая позиция).
    pub loss_mask: Tensor<2>,
    /// Изображения `[batch, C, H, W]`, если батч мультимодальный.
    pub images: Option<Tensor<4>>,
    /// Число токенов, реально участвующих в лоссе.
    pub n_tokens: usize,
    /// Номер эпохи, к которой относится батч.
    pub epoch: u64,
}

/// Позиция в потоке данных: эпоха и курсор окон внутри неё.
///
/// Этого достаточно для точного восстановления: порядок документов в эпохе —
/// чистая функция `(seed, epoch)` (см. док модуля), а `cursor` — номер
/// следующего невыданного окна. Пара пишется в мету чекпоинта
/// (`CheckpointMeta::position`), иначе resume молча подаёт **другие** окна.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchPosition {
    /// Номер эпохи (с нуля).
    pub epoch: u64,
    /// Номер следующего окна в эпохе (`0..=окон в эпохе`).
    pub cursor: usize,
}

impl BatchPosition {
    /// Начало потока — состояние `Batcher::new` и прогона «с нуля».
    pub const START: Self = Self { epoch: 0, cursor: 0 };
}

/// Источник батчей — то, что видит тренер.
///
/// Трейт объекто-безопасен намеренно: тренер не должен быть параметризован
/// типом корпуса (иначе `si-cli` тянул бы тип источника в сигнатуры всех команд).
/// В 0.22 из трейта ушёл параметр-бэкенд: устройство живёт внутри реализации
/// [`Batcher`], а не в типе.
///
/// Позиция (`epoch`, `cursor`) — часть контракта, а не удобство: без неё
/// `--resume` продолжает обучение на других окнах, и любое сравнение
/// «до/после рестарта» (SPEC §14.9) недействительно.
pub trait BatchProvider {
    /// Следующий батч. `None` — корпус пуст (обучение невозможно).
    fn next_batch(&mut self) -> Result<Option<Batch>>;

    /// Текущая эпоха.
    fn epoch(&self) -> u64;

    /// Номер следующего невыданного окна в текущей эпохе.
    fn cursor(&self) -> usize;

    /// Встать на позицию `(epoch, cursor)`, пересобрав окна эпохи.
    ///
    /// Гарантия: после `seek(epoch, cursor)` следующие батчи побитово совпадают
    /// с теми, что выдавались бы при непрерывной работе с этой позиции.
    /// `cursor == окнам_в_эпохе` допустим — следующий `next_batch` перейдёт к
    /// следующей эпохе (как и при непрерывном прогоне).
    fn seek(&mut self, epoch: u64, cursor: usize) -> Result<()>;

    /// Сколько токенов выдано с начала работы провайдера.
    fn tokens_emitted(&self) -> u64;
}

/// Детерминированный батчер по in-memory корпусу документов.
pub struct Batcher {
    spec: BatchSpec,
    docs: Vec<Document>,
    samples: Vec<PackedSample>,
    cursor: usize,
    epoch: u64,
    seed: u64,
    device: Device,
    tokens_emitted: u64,
    image_dims: Option<(usize, usize, usize)>,
}

impl Batcher {
    /// Создать батчер и упаковать первую эпоху.
    pub fn new(
        spec: BatchSpec,
        docs: Vec<Document>,
        seed: u64,
        device: Device,
    ) -> Result<Self> {
        spec.validate()?;
        if docs.is_empty() {
            return Err(TrainError::Data("корпус пуст: нечего обучать".into()));
        }
        let image_dims = docs.iter().find_map(|d| {
            d.image
                .as_ref()
                .map(|i| (i.channels, i.height, i.width))
        });
        let mut this = Self {
            spec,
            docs,
            samples: Vec::new(),
            cursor: 0,
            epoch: 0,
            seed,
            device,
            tokens_emitted: 0,
            image_dims,
        };
        this.rebuild_epoch()?;
        if this.samples.is_empty() {
            return Err(TrainError::Data(
                "после упаковки не осталось ни одного полного окна: увеличьте корпус \
                 или уменьшите seq_len"
                    .into(),
            ));
        }
        Ok(this)
    }

    /// Спецификация нарезки.
    pub fn spec(&self) -> &BatchSpec {
        &self.spec
    }

    /// Число окон в текущей эпохе.
    pub fn windows_per_epoch(&self) -> usize {
        self.samples.len()
    }

    /// Пересобрать окна для следующей эпохи (детерминированно по `(seed, epoch)`).
    fn rebuild_epoch(&mut self) -> Result<()> {
        self.samples = pack_documents(&self.docs, &self.spec, self.seed, self.epoch)?;
        self.cursor = 0;
        Ok(())
    }

    /// Перейти к следующей эпохе.
    fn advance_epoch(&mut self) -> Result<()> {
        self.epoch = self.epoch.wrapping_add(1);
        self.rebuild_epoch()?;
        if self.samples.is_empty() {
            return Err(TrainError::Data(
                "эпоха не содержит окон: данные вырождены".into(),
            ));
        }
        Ok(())
    }

    /// Встать на позицию `(epoch, cursor)` — восстановление после resume.
    ///
    /// Окна эпохи пересобираются из `(seed, epoch)` (порядок не хранится — он
    /// вычислим), затем курсор ставится на нужное место. Состояние меняется
    /// только при успехе: при ошибке провайдер остаётся на прежней позиции,
    /// иначе неудачный resume тихо испортил бы траекторию.
    ///
    /// `cursor > окон_в_эпохе` — ошибка, а не «обрезать»: это значит, что корпус
    /// или `seq_len` не те, что при записи чекпоинта, и продолжать нельзя.
    pub fn seek(&mut self, epoch: u64, cursor: usize) -> Result<()> {
        let samples = pack_documents(&self.docs, &self.spec, self.seed, epoch)?;
        if samples.is_empty() {
            return Err(TrainError::Data(format!(
                "эпоха {epoch} не содержит окон: данные вырождены"
            )));
        }
        if cursor > samples.len() {
            return Err(TrainError::Data(format!(
                "cursor {cursor} вне эпохи {epoch}: в ней {} окон; чекпоинт снят на \
                 другом корпусе или другом seq_len",
                samples.len()
            )));
        }
        self.samples = samples;
        self.epoch = epoch;
        self.cursor = cursor;
        Ok(())
    }

    /// Собрать батч из окон `[start, start + take)`.
    fn build_batch(&self, start: usize, take: usize) -> Result<Batch> {
        let end = start + take;
        let slice = self
            .samples
            .get(start..end)
            .ok_or_else(|| TrainError::Data("окна батча выходят за пределы эпохи".into()))?;

        let seq = self.spec.seq_len;
        // Индексы словаря — `i32` (burn `Int` = i32, см. `nn::loop_core` si-model).
        let mut inputs: Vec<i32> = Vec::with_capacity(take * seq);
        let mut targets: Vec<i32> = Vec::with_capacity(take * seq);
        let mut masks: Vec<f32> = Vec::with_capacity(take * seq);
        let mut n_tokens = 0usize;

        for sample in slice {
            if sample.tokens.len() != seq + 1 {
                return Err(TrainError::Data(format!(
                    "окно длиной {} вместо {}",
                    sample.tokens.len(),
                    seq + 1
                )));
            }
            for j in 0..seq {
                inputs.push(sample.tokens[j] as i32);
                targets.push(sample.tokens[j + 1] as i32);
                let m = sample.mask.get(j).copied().unwrap_or(0.0);
                masks.push(m);
                if m > 0.0 {
                    n_tokens += 1;
                }
            }
        }

        let images = self.stack_images(slice)?;

        Ok(Batch {
            input: int_tensor_2d(inputs, take, seq, &self.device),
            targets: int_tensor_2d(targets, take, seq, &self.device),
            loss_mask: float_tensor_2d(masks, take, seq, &self.device),
            images,
            n_tokens,
            epoch: self.epoch,
        })
    }

    /// Сложить изображения батча в `[batch, C, H, W]`.
    fn stack_images(&self, slice: &[PackedSample]) -> Result<Option<Tensor<4>>> {
        let with_image = slice.iter().filter(|s| s.image.is_some()).count();
        if with_image == 0 {
            return Ok(None);
        }
        if with_image != slice.len() {
            return Err(TrainError::Data(format!(
                "в батче {with_image} изображений из {}: смешанный мультимодальный \
                 и текстовый батчи недопустимы (форма тензора должна быть стабильной)",
                slice.len()
            )));
        }
        let (c, h, w) = self.image_dims.ok_or_else(|| {
            TrainError::Data("размеры изображений не зафиксированы при создании батчера".into())
        })?;
        let per_image = c * h * w;
        let mut data = Vec::with_capacity(slice.len() * per_image);
        for sample in slice {
            let image = sample
                .image
                .as_ref()
                .ok_or_else(|| TrainError::Data("изображение отсутствует в мультимодальном батче".into()))?;
            if (image.channels, image.height, image.width) != (c, h, w) {
                return Err(TrainError::Data(format!(
                    "размер изображения {}x{}x{} не совпадает с первым {}x{}x{} батча",
                    image.channels, image.height, image.width, c, h, w
                )));
            }
            data.extend_from_slice(&image.data);
        }
        Ok(Some(Tensor::<4>::from_data(
            TensorData::new(data, [slice.len(), c, h, w]),
            &self.device,
        )))
    }
}

impl std::fmt::Debug for Batch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [batch, seq] = self.input.dims();
        f.debug_struct("Batch")
            .field("batch", &batch)
            .field("seq", &seq)
            .field("n_tokens", &self.n_tokens)
            .field("multimodal", &self.images.is_some())
            .field("epoch", &self.epoch)
            .finish()
    }
}

impl std::fmt::Debug for Batcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Batcher")
            .field("spec", &self.spec)
            .field("epoch", &self.epoch)
            .field("samples", &self.samples.len())
            .field("cursor", &self.cursor)
            .field("tokens_emitted", &self.tokens_emitted)
            .finish_non_exhaustive()
    }
}

impl BatchProvider for Batcher {
    fn next_batch(&mut self) -> Result<Option<Batch>> {
        if self.samples.is_empty() {
            return Ok(None);
        }
        let remaining = self.samples.len().saturating_sub(self.cursor);
        let take = remaining.min(self.spec.batch);
        if take == 0 || (take < self.spec.batch && self.spec.drop_last) {
            self.advance_epoch()?;
        }
        let remaining = self.samples.len().saturating_sub(self.cursor);
        let take = remaining.min(self.spec.batch);
        let batch = self.build_batch(self.cursor, take)?;
        self.cursor += take;
        self.tokens_emitted = self.tokens_emitted.saturating_add(batch.n_tokens as u64);
        Ok(Some(batch))
    }

    fn epoch(&self) -> u64 {
        self.epoch
    }

    fn cursor(&self) -> usize {
        self.cursor
    }

    fn seek(&mut self, epoch: u64, cursor: usize) -> Result<()> {
        Batcher::seek(self, epoch, cursor)
    }

    fn tokens_emitted(&self) -> u64 {
        self.tokens_emitted
    }
}

/// Прочитать плоский поток токенов (`u32`, little-endian).
///
/// Формат намеренно примитивен: это выход подготовки данных (`si-data`),
/// проверяемый на длину и остаток. Любое несоответствие — ошибка, а не
/// «обрезать и продолжить»: иначе бюджет токенов (SPEC §9) поедет молча.
pub fn read_flat_tokens(path: &Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path)
        .map_err(|e| TrainError::Data(format!("не читается {}: {e}", path.display())))?;
    if bytes.len() % 4 != 0 {
        return Err(TrainError::Data(format!(
            "{}: длина {} не кратна 4 байтам (u32 LE)",
            path.display(),
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    // `as_chunks` вместо `chunks_exact(4)`: та же нарезка, но без повторной
    // проверки длины слайса в массиве (длина уже проверена выше).
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// `[rows, cols]` целочисленный тензор.
pub(crate) fn int_tensor_2d(
    values: Vec<i32>,
    rows: usize,
    cols: usize,
    device: &Device,
) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(values, [rows, cols]), device)
}

/// `[rows, cols]` float-тензор (f32).
pub(crate) fn float_tensor_2d(
    values: Vec<f32>,
    rows: usize,
    cols: usize,
    device: &Device,
) -> Tensor<2> {
    Tensor::<2>::from_data(TensorData::new(values, [rows, cols]), device)
}

/// Перенести значения тензора на хост как `Vec<f32>`.
///
/// Единственное место, где значения тензора покидают устройство: нужно для
/// сэмплирования в GRPO (`Sampler` работает по срезу `f32`) и для сверки
/// размеров. Для GPU это синхронизация — вызывать пореже.
///
/// Burn 0.22: `TensorData::try_to_vec_as::<f32>()` возвращает значения в
/// row-major порядке. Метод падающий (`Result`), поэтому ошибка чтения идёт
/// вверх как [`TrainError::Model`], а не превращается в пустой срез: молчаливо
/// «пустые логиты» в GRPO дали бы нулевые логвероятности и испорченный KL.
pub(crate) fn host_f32<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .try_to_vec_as::<f32>()
        .map_err(|e| TrainError::Model(format!("чтение значений тензора на хост: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(seq_len: usize, batch: usize, mode: PackingMode) -> BatchSpec {
        BatchSpec {
            seq_len,
            batch,
            pad_token: Some(0),
            eos_token: 1,
            drop_last: false,
            mode,
        }
    }

    /// Маска обязана обнулять ровно позиции «вход = EOS» (граница документа).
    fn assert_boundaries_masked(samples: &[PackedSample], eos: u32) {
        for (index, sample) in samples.iter().enumerate() {
            assert_eq!(sample.mask.len(), sample.tokens.len() - 1);
            for (j, m) in sample.mask.iter().enumerate() {
                let expected = if sample.tokens[j] == eos { 0.0 } else { 1.0 };
                assert_eq!(
                    *m, expected,
                    "окно {index}, позиция {j}: маска {m} при входе {} (eos = {eos})",
                    sample.tokens[j]
                );
            }
        }
    }

    /// Значения батча на хосте: вход, цели, маска лосса.
    type HostBatch = (Vec<i32>, Vec<i32>, Vec<f32>);

    /// Значения батча на хосте — для побитового сравнения окон.
    fn batch_values(batch: &Batch) -> HostBatch {
        let read_i32 = |t: Tensor<2, Int>| {
            t.into_data()
                .try_to_vec_as::<i32>()
                .unwrap_or_else(|e| panic!("чтение целочисленного тензора: {e}"))
        };
        let input = read_i32(batch.input.clone());
        let targets = read_i32(batch.targets.clone());
        let mask = batch
            .loss_mask
            .clone()
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|e| panic!("чтение маски: {e}"));
        (input, targets, mask)
    }

    #[test]
    fn concat_packs_without_padding() {
        let docs = vec![
            Document::text((10..20).collect()),
            Document::text((20..30).collect()),
        ];
        let s = spec(4, 2, PackingMode::Concat);
        let samples = pack_documents(&docs, &s, 7, 0).unwrap_or_default();
        // 2 документа × (10 токенов + EOS) = 22 токена → 4 окна по 5.
        assert_eq!(samples.len(), 4);
        for sample in &samples {
            assert_eq!(sample.tokens.len(), 5);
            assert_eq!(sample.mask.len(), 4);
        }
        assert_boundaries_masked(&samples, s.eos_token);
        // Границы двух документов: EOS на позиции 10 и 21 буфера. Первый попал
        // внутрь окна (позиция 0), второй — в отброшенный хвост, поэтому
        // обнулена ровно одна позиция.
        let masked: Vec<usize> = samples
            .iter()
            .flat_map(|s| s.mask.iter().enumerate())
            .filter(|(_, m)| **m == 0.0)
            .map(|(j, _)| j)
            .collect();
        assert_eq!(masked, vec![0], "обнуляется только пересечение границы");
    }

    /// B1: два документа дают **ровно один** разделитель, маска на границе
    /// нулевая, и в окно не попадает посторонний id (в реальном токенизаторе
    /// id 1 — печатный `!`, который прежний `eos = 1` и вставлял).
    #[test]
    fn two_documents_give_one_separator_and_zero_mask_at_the_boundary() {
        let docs = vec![
            Document::text(vec![7, 8]),
            Document::text(vec![9, 10]),
        ];
        // eos = 0 — как в реальном `runs/*/data/meta.json` (byte-level BPE).
        let s = BatchSpec {
            seq_len: 5,
            batch: 1,
            pad_token: None,
            eos_token: 0,
            drop_last: false,
            mode: PackingMode::Concat,
        };
        let samples = pack_documents(&docs, &s, 7, 0).unwrap_or_default();
        assert_eq!(samples.len(), 1, "6 токенов = ровно одно окно из 6");
        let sample = samples.first().unwrap_or_else(|| panic!("нет окон"));

        // В окне два EOS: один — граница между документами (позиция 2), второй —
        // конец последнего документа (позиция 5). Лишних разделителей нет.
        let separators = sample.tokens.iter().filter(|t| **t == 0).count();
        assert_eq!(separators, 2, "ровно по одному EOS на документ");
        assert_eq!(sample.tokens[2], 0, "EOS стоит на стыке документов");
        assert_eq!(sample.tokens[5], 0, "EOS закрывает последний документ");
        assert!(
            !sample.tokens.contains(&1),
            "id 1 (печатный `!`) не должен появляться: {:?}",
            sample.tokens
        );
        assert_eq!(sample.mask, vec![1.0, 1.0, 0.0, 1.0, 1.0]);
        assert_boundaries_masked(&samples, s.eos_token);
    }

    #[test]
    fn concat_rejects_images() {
        let image = ImageTensor {
            channels: 1,
            height: 1,
            width: 1,
            data: vec![0.5],
        };
        let docs = vec![Document::multimodal(vec![5, 6, 7], image)];
        let s = spec(2, 1, PackingMode::Concat);
        assert!(pack_documents(&docs, &s, 1, 0).is_err());
    }

    #[test]
    fn document_aligned_masks_padding() {
        let docs = vec![Document::text(vec![5, 6, 7])];
        let s = spec(8, 1, PackingMode::DocumentAligned);
        let samples = pack_documents(&docs, &s, 1, 0).unwrap_or_default();
        let sample = samples.first().unwrap_or_else(|| panic!("нет окон"));
        assert_eq!(sample.tokens.len(), 9);
        assert_eq!(sample.tokens[3], 1, "EOS должен закрывать документ");
        assert_eq!(sample.tokens[4], 0, "дальше — паддинг");
        assert_eq!(sample.mask.iter().filter(|m| **m > 0.0).count(), 3);
        let expected: Vec<f32> = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(sample.mask, expected);
    }

    #[test]
    fn document_aligned_without_pad_token_is_rejected() {
        let docs = vec![Document::text(vec![5, 6, 7])];
        let s = BatchSpec {
            seq_len: 8,
            batch: 1,
            pad_token: None,
            eos_token: 0,
            drop_last: false,
            mode: PackingMode::DocumentAligned,
        };
        let err = pack_documents(&docs, &s, 1, 0).err().map(|e| e.code());
        assert_eq!(err, Some("data"), "паддинг обязателен для DocumentAligned");
    }

    #[test]
    fn free_pad_token_prefers_the_unused_tail_of_the_embedding() {
        // Словарь токенизатора занимает весь embedding — свободного id нет.
        assert_eq!(free_pad_token(0, 16_384, 16_384), None);
        // Есть запас: первый свободный id — сразу за словарём токенизатора.
        assert_eq!(free_pad_token(0, 16_000, 16_384), Some(16_000));
        // Совпадение с eos невозможно (свободный id >= tokenizer_vocab > eos),
        // но проверка на всякий случай остаётся.
        assert_eq!(free_pad_token(20, 20, 32), None);
    }

    #[test]
    fn seek_restores_the_same_windows() {
        let docs: Vec<Document> = (0..24)
            .map(|i| Document::text(vec![i as u32 + 100, i as u32 + 200, i as u32 + 300]))
            .collect();
        let s = spec(4, 2, PackingMode::Concat);
        let device = Device::flex();
        let mut direct = Batcher::new(s.clone(), docs.clone(), 11, device.clone())
            .unwrap_or_else(|e| panic!("{e}"));

        // Прямой прогон: все батчи эпохи 0 с их позициями «до выдачи».
        let mut expected: Vec<((u64, usize), HostBatch)> = Vec::new();
        loop {
            let position = (direct.epoch(), direct.cursor());
            let Some(batch) = direct.next_batch().unwrap_or_else(|e| panic!("{e}")) else {
                panic!("провайдер не выдал батч");
            };
            expected.push((position, batch_values(&batch)));
            if direct.epoch() != 0 || expected.len() >= 6 {
                break;
            }
        }
        assert!(expected.len() >= 3, "нужно хотя бы три окна");

        // Восстановление на каждой позиции даёт побитово тот же батч.
        for (epoch, cursor) in [(0u64, 0usize), (0, 2), (0, 4)] {
            let mut resumed = Batcher::new(s.clone(), docs.clone(), 11, device.clone())
                .unwrap_or_else(|e| panic!("{e}"));
            resumed
                .seek(epoch, cursor)
                .unwrap_or_else(|e| panic!("seek({epoch}, {cursor}): {e}"));
            assert_eq!((resumed.epoch(), resumed.cursor()), (epoch, cursor));
            let batch = resumed
                .next_batch()
                .unwrap_or_else(|e| panic!("{e}"))
                .unwrap_or_else(|| panic!("провайдер не выдал батч"));
            let found = expected
                .iter()
                .find(|(pos, _)| *pos == (epoch, cursor))
                .unwrap_or_else(|| panic!("позиция ({epoch}, {cursor}) не встречалась"));
            assert_eq!(
                batch_values(&batch),
                found.1,
                "окна после seek({epoch}, {cursor}) разошлись с прямым прогоном"
            );
        }
    }

    #[test]
    fn seek_beyond_the_epoch_is_an_error_and_keeps_state() {
        let docs: Vec<Document> = (0..8)
            .map(|i| Document::text(vec![i as u32 + 100; 3]))
            .collect();
        let s = spec(2, 2, PackingMode::Concat);
        let device = Device::flex();
        let mut batcher = Batcher::new(s, docs, 5, device).unwrap_or_else(|e| panic!("{e}"));
        let windows = batcher.windows_per_epoch();
        let err = batcher.seek(0, windows + 1).err().map(|e| e.code());
        assert_eq!(err, Some("data"), "курсор вне эпохи — ошибка");
        // Состояние не поехало: после неудачного seek выдаётся то же окно.
        assert_eq!((batcher.epoch(), batcher.cursor()), (0, 0));
        assert!(batcher.next_batch().unwrap_or_else(|e| panic!("{e}")).is_some());
    }

    #[test]
    fn epochs_differ_but_are_deterministic() {
        let docs: Vec<Document> = (0..16)
            .map(|i| Document::text(vec![i as u32 + 100; 3]))
            .collect();
        let s = spec(2, 2, PackingMode::Concat);
        let a = pack_documents(&docs, &s, 42, 0).unwrap_or_default();
        let b = pack_documents(&docs, &s, 42, 0).unwrap_or_default();
        assert_eq!(a, b, "одинаковый (seed, epoch) обязан давать одно и то же");
        let c = pack_documents(&docs, &s, 42, 1).unwrap_or_default();
        let order_a: Vec<u32> = a.iter().map(|s| s.tokens[0]).collect();
        let order_c: Vec<u32> = c.iter().map(|s| s.tokens[0]).collect();
        assert_ne!(order_a, order_c, "эпохи должны перемешиваться по-разному");
    }

    #[test]
    fn spec_validation_rejects_pad_equal_eos() {
        let mut s = spec(4, 1, PackingMode::Concat);
        s.pad_token = Some(s.eos_token);
        assert!(s.validate().is_err());
    }

    #[test]
    fn from_train_takes_token_ids_from_outside() {
        let train = si_core::config::TrainConfig {
            seq_len: 8,
            micro_batch: 3,
            ..si_core::config::TrainConfig::default()
        };
        // EOS = 0 и свободного id нет — ровно ситуация реального `meta.json`.
        let s = BatchSpec::from_train(&train, 0, None);
        assert_eq!(s.eos_token, 0);
        assert_eq!(s.pad_token, None);
        assert_eq!(s.seq_len, 8);
        assert_eq!(s.batch, 3);
        assert_eq!(s.mode, PackingMode::Concat, "Concat не требует паддинга");
        assert!(s.validate().is_ok());

        let with_pad = BatchSpec::from_train(&train, 0, Some(16_000));
        assert_eq!(with_pad.pad_token, Some(16_000));
        assert!(with_pad.validate().is_ok());
    }
}
