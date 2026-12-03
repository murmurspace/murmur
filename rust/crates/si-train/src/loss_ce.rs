//! Chunked cross-entropy с суррогатным (линеаризованным) backward — решение R-T1.
//!
//! Задача (`rust/docs/perf-plan.md` §2.1-b, строка **R-T1** §6): убрать клиф памяти
//! `[B·S, vocab]`, который сейчас создаёт `masked_cross_entropy` вместе с головой
//! (`perf-brief` P1, `perf-mem-ce` §5.2). Математика уже доказана в Lean
//! (`lean/spatial_intel/SpatialIntel/CE.lean`, `Recompute.lean`), здесь — её
//! перенос в Rust без кастомных операций автодиффа.
//!
//! ## Формулы
//!
//! Обозначения (`CE.lean`, раздел «L5»): `h_i ∈ ℝ^d` — скрытое состояние
//! **до** проекции в словарь, `E ∈ ℝ^{V×d}` — связанная матрица эмбеддинга
//! (weight tying: она же `lm_head`), `z_i = E·h_i ∈ ℝ^V`, `y_i` — цель,
//! `m_i` — вес маски позиции, `N = Σ_i m_i` — нормировка. Тогда
//!
//! ```text
//! L        = (1/N) · Σ_i m_i · ℓ_i
//! ℓ_i      = logZ_i − z_{i,y_i},  logZ_i = log Σ_v exp(z_{i,v})
//! ∇_h L    = (1/N) · Σ_i m_i · (p_i − δ_i) Eᵀ          ← CE.ce_grad
//! ∂L/∂E    = (1/N) · Σ_i m_i · (p_i − δ_i) h_iᵀ        ← CE.ce_grad_E
//! p_i      = softmax z_i,  δ_i = onehot y_i
//! ```
//!
//! Обе формулы вычисляются **чанками по токенам** (`chunk_tokens` строк,
//! полный словарь на чанк). Ни значение лосса, ни градиенты от разбиения не
//! зависят: **`CE.chunked_ce_eq`** (сумма по чанкам = сумма по склеенному списку
//! токенов) и **`CE.sum_map_flatten`** для внешней суммы. Порядок фиксирован
//! контрактом из Lean/`plan.rs`: чанки по возрастанию `t0`, вклад чанка в `dE`
//! прибавляется слева направо, словарь внутри чанка не дробится.
//!
//! ## Почему суррогат, а не «просто цикл по чанкам»
//!
//! Чистый Burn-цикл по чанкам под автодиффом память **не** экономит
//! (`perf-mem-ce` §2.2): `float_matmul` помечен `compute_bound()`, его операнды
//! сохраняются в тейпе всегда, а `exp`/`sub`/`sum_dim` (memory-bound) держат вход
//! как `CheckpointingAction::Computed{..}` — все `[chunk, vocab]`-блоки остались
//! бы живыми до backward, и пик снова стал бы `O(T·V)`.
//!
//! Поэтому схема (i) пересчитывает лосс и градиенты **вне графа** на копиях,
//! снятых с устройства автодиффа (`Tensor::without_autodiff` — это не `detach()`:
//! он снимает саму привязку к автодиффу, поэтому узлы графа не создаются вовсе и
//! «сиротских» подграфов в глобальном `STATE` не остаётся), и (ii) возвращает
//! **скалярный суррогат**, backward по которому даёт ровно `∂L/∂θ`.
//!
//! Суррогат — линеаризация лосса в текущей точке (первый порядок ряда Тейлора):
//!
//! ```text
//! L_surr(h, E) = L(h₀, E₀) + ⟨h − h₀, ĝ_h⟩ + ⟨E − E₀, dE⟩,   h₀ = h, E₀ = E (заморожены)
//! ```
//!
//! * значение `L_surr(h₀, E₀) = L(h₀, E₀)` — **истинный CE** (оба линейных члена
//!   тождественно нулевые: `h − h₀ = 0`), поэтому возвращаемый тензор годится и
//!   как лосс для логов и проверки на `NaN`, а не только как носитель градиента;
//! * дифференциал `dL_surr = ⟨·, ĝ_h⟩ + ⟨·, dE⟩` совпадает с `dL` —
//!   **`Recompute.surrogate_grad_eq`** (L1): суррогат `⟨φ θ, g⟩` и сам лосс
//!   `ℓ ∘ φ` имеют один и тот же `fderiv`. Слагаемые `L(h₀,E₀)`, `⟨h₀, ĝ⟩`,
//!   `⟨E₀, dE⟩` — константы с нулевым дифференциалом, поэтому вычет точки
//!   оценки производную не меняет; форма без них — ровно `⟨h, ĝ_h⟩ + ⟨E, dE⟩`
//!   из `perf-plan` §2.1-b.
//!
//! ## Tied embedding: куда попадает `dE`
//!
//! `dE` обязан сложиться в **тот же** `ParamId`, что и `embed.weight`
//! (weight tying, SPEC §9). Здесь это получается без `register`:
//! `embed_weight` принимается как **живой тензор параметра**
//! (`model.embed.weight.val()`, не детачнутый), поэтому член `⟨E − E₀, dE⟩`
//! проходит через диспетчер автодиффа, и автодифф **суммирует** этот вклад с
//! вкладом look-up-пути (эмбеддинг участвует в графе дважды: как таблица и как
//! матрица головы — так же, как в `model.rs:182` при weight tying).
//! `GradientsParams::from_grads` собирает итог по `ParamId`, отдельная
//! регистрация не нужна.
//!
//! Если `E` по каким-то причинам приходит детачнутым (например, CE считается
//! полностью на inner-устройстве), используйте [`register_embedding_grad`]:
//! `GradientsParams::register` в burn 0.22 **заменяет** тензор по `ParamId`,
//! поэтому складывать нужно явно (`acc + dE`), а не «регистрировать дважды».
//!
//! ## Память
//!
//! Живые буферы чанка — не больше трёх–четырёх `[chunk, vocab]` f32 (`z`, `p`,
//! `δ`, `(p − δ)·w`); при `chunk = 256`, `vocab = 16384` это ≈ 16 MiB на буфер и
//! ≈ 48–64 MiB пика вместо `T·vocab` (320 MiB при `T = 1024`, 1.28 GiB при
//! `T = 4096`); цифры — `perf-mem-ce` §4.4 и §7.2. Остальные вне-графовые
//! тензоры — `[tokens, d]` (градиент по `h`) и `[vocab, d]` (градиент по `E`;
//! он же результат, меньше он быть не может). Точные размеры отдаёт
//! [`ChunkedCeStats`].
//!
//! ## Включение
//!
//! Модуль и фича `ce_chunked` **выключены по умолчанию** (см. `si-train/Cargo.toml`,
//! `default = []`): старый путь остаётся рабочим, откат — не включать фичу.
//! Подключение в `trainer.rs` (3 строки) и остаток работ — в отчёте задачи.
//!
//! ## Lean-ссылки
//!
//! * `CE.chunked_ce_eq` — CE не зависит от разбиения по токенам и словарю;
//! * `CE.ce_grad` — `∇_h CE = (softmax(Eh) − onehot y)ᵀ E`;
//! * `CE.ce_grad_E` — `∂L/∂E_{ij} = (p_j − δ_j) h_i`;
//! * `Recompute.surrogate_grad_eq` — суррогат имеет тот же дифференциал, что и
//!   настоящий лосс, значит backward через него точен.

use burn::module::ParamId;
use burn::optim::GradientsParams;
use burn::prelude::*;

use crate::error::{Result, TrainError};

/// Сколько токенов обрабатывается за один чанк головы по умолчанию.
///
/// 256 — из `perf-plan` §2.1-b: буфер `[256, 16384]` f32 ≈ 16 MiB, три–четыре
/// живых копии ≈ 48–64 MiB против 320 MiB у монолитного `[T, V]` при `T = 1024`.
/// Чанк меньше 128 начинает упираться в launch overhead (`perf-mem-ce` §7.3),
/// больше 512 — возвращает клиф памяти при `T ≥ 2048`.
pub const CE_CHUNK_TOKENS: usize = 256;

/// Результат [`chunked_cross_entropy`].
pub struct ChunkedCe {
    /// Средний masked CE по позициям с `mask > 0` (f64, посчитан на host).
    ///
    /// Ровно то число, которое вернул бы [`crate::trainer::masked_cross_entropy`]
    /// (с точностью до порядка суммирования), — Lean `CE.chunked_ce_eq`.
    pub loss: f64,
    /// Суррогатный скаляр: `.backward()` по нему даёт градиенты настоящего лосса.
    ///
    /// Значение тензора равно [`Self::loss`] (линеаризация в текущей точке),
    /// дифференциал — `⟨·, ĝ_h⟩ + ⟨·, dE⟩` (`Recompute.surrogate_grad_eq`).
    pub surrogate: Tensor<1>,
    /// Структурная статистика пути: какие буферы он держит.
    pub stats: ChunkedCeStats,
}

impl core::fmt::Debug for ChunkedCe {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChunkedCe")
            .field("loss", &self.loss)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

/// Структурная статистика chunked-пути.
///
/// Пик VRAM на CPU-бэкенде (`flex`) не измеряется — пул не отчитывается
/// (`perf-mem-ce` §3). Поэтому критерий приёмки R-T1 «не материализуем `[T, V]`»
/// проверяется структурно: самый большой буфер, который путь создаёт **на
/// чанк**, — `[chunk, vocab]`, и он умирает до начала следующего чанка
/// (`perf-mem-ce` §2.2). Эти числа возвращает сам путь, а не догадка теста.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkedCeStats {
    /// Токенов в батче (`B · S`).
    pub tokens: usize,
    /// Предсказываемых токенов (`Σ mask`, то есть `N` в нормировке лосса).
    pub predicted: f64,
    /// Размер словаря.
    pub vocab: usize,
    /// Ширина скрытого состояния (`d_model`).
    pub hidden: usize,
    /// Фактический максимум строк на чанк (`min(chunk_tokens, tokens)`).
    pub chunk_tokens: usize,
    /// Сколько чанков прошло цикл (ровно `⌈tokens / chunk_tokens⌉`).
    pub chunks: usize,
    /// Самый большой буфер головы на чанк, элементов: `chunk_tokens · vocab`.
    pub max_head_buffer_elems: usize,
    /// Сколько элементов заняла бы монолитная голова: `tokens · vocab`.
    ///
    /// Именно столько **не** материализуется; для research-конфигурации при
    /// `T = 1024` это 16.7 M элементов (64 MiB на один тензор f32).
    pub full_head_elems: usize,
    /// Аккумулятор `dE` (`vocab · hidden` элементов) — он неизбежен: это и есть
    /// градиент весов связанного эмбеддинга.
    pub grad_head_elems: usize,
}

impl ChunkedCeStats {
    /// Сколько байт занял бы монолитный `[T, V]` в f32.
    pub fn full_head_bytes(&self) -> usize {
        self.full_head_elems.saturating_mul(4)
    }

    /// Сколько байт занимает самый большой буфер чанка в f32.
    pub fn max_head_buffer_bytes(&self) -> usize {
        self.max_head_buffer_elems.saturating_mul(4)
    }
}

/// Masked cross-entropy по чанкам токенов с суррогатным backward.
///
/// Входы повторяют [`crate::trainer::masked_cross_entropy`] по смыслу (те же
/// `targets`/`loss_mask` `[B, S]` и та же нормировка по маске), но вместо
/// готовых логитов принимает **скрытые состояния до головы** и матрицу
/// эмбеддинга: только так `[chunk, vocab]` можно не материализовать целиком.
///
/// * `hidden` — `[B, S, d]`, **на графе** (внутри автодиффа);
/// * `embed_weight` — `[V, d]`, живой тензор параметра `embed.weight`
///   (не детачнутый, иначе `dE` не попадёт в его `ParamId` — см. док модуля);
/// * `targets` — `[B, S]`, индексы того же словаря;
/// * `loss_mask` — `[B, S]`, вес позиции в лоссе (`0` — позиция не входит);
/// * `chunk_tokens` — строк на чанк (обычно [`CE_CHUNK_TOKENS`]).
///
/// Возвращает суррогат: его **значение** — средний CE, а `.backward()` даёт
/// `∂L/∂θ` для всех параметров выше по графу, включая связанный эмбеддинг
/// (`Recompute.surrogate_grad_eq` + `CE.ce_grad` + `CE.ce_grad_E`). Нужны ещё
/// статистика памяти и `loss` как `f64` — используйте [`chunked_cross_entropy`].
pub fn masked_cross_entropy_chunked(
    hidden: Tensor<3>,
    embed_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
    chunk_tokens: usize,
) -> Result<Tensor<1>> {
    Ok(chunked_cross_entropy(hidden, embed_weight, targets, loss_mask, chunk_tokens)?.surrogate)
}

/// Полная версия [`masked_cross_entropy_chunked`]: лосс как `f64`, суррогат и
/// статистика буферов.
///
/// Тело — та схема, что описана в доке модуля:
///
/// 1. `h` и `E` снимаются с автодиффа (`without_autodiff`), входы и маска
///    читаются на host (это `[tokens]` значений, не `[tokens, vocab]`);
/// 2. по чанкам (по возрастанию `t0`): `z = h_c · Eᵀ`, `m = max_v z`,
///    `s = Σ_v exp(z − m)` (стабилизированный `lse`, `CE.lse_blocks`),
///    `p = exp(z − m)/s`, `(p − δ)` с one-hot цели;
/// 3. `ĝ_h` — конкатенация `(p − δ)·E` по чанкам (порядок строк = порядок
///    токенов), `dE = Σ_chunks (p − δ)ᵀ·h_c` — накопление в f32 слева направо;
/// 4. суррогат `L + ⟨h − h₀, ĝ_h⟩ + ⟨E − E₀, dE⟩` — см. док модуля.
pub fn chunked_cross_entropy(
    hidden: Tensor<3>,
    embed_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    loss_mask: Tensor<2>,
    chunk_tokens: usize,
) -> Result<ChunkedCe> {
    let [batch, seq, dim] = hidden.dims();
    let [vocab, weight_dim] = embed_weight.dims();
    let [target_batch, target_seq] = targets.dims();
    let [mask_batch, mask_seq] = loss_mask.dims();

    if (target_batch, target_seq) != (batch, seq) {
        return Err(TrainError::Model(format!(
            "targets [{target_batch}, {target_seq}] не совпадают со скрытыми состояниями [{batch}, {seq}]"
        )));
    }
    if (mask_batch, mask_seq) != (batch, seq) {
        return Err(TrainError::Model(format!(
            "loss_mask [{mask_batch}, {mask_seq}] не совпадает со скрытыми состояниями [{batch}, {seq}]"
        )));
    }
    if weight_dim != dim {
        return Err(TrainError::Model(format!(
            "эмбеддинг [{vocab}, {weight_dim}] не согласован со скрытыми состояниями (d = {dim})"
        )));
    }
    if vocab == 0 {
        return Err(TrainError::Model("vocab_size = 0".into()));
    }
    if chunk_tokens == 0 {
        return Err(TrainError::Config(
            "chunk_tokens = 0: чанк головы обязан быть непустым".into(),
        ));
    }
    let tokens = batch.saturating_mul(seq);
    if tokens == 0 {
        return Err(TrainError::Model("пустой батч в лоссе".into()));
    }

    // ---------------------------------------------------------------- host-входы
    // Читаем цели и маску один раз: это `[B·S]` чисел, а не `[B·S, V]`. Цели
    // зажимаются в словарь так же, как в `masked_cross_entropy` (паддинг-индекс
    // может выйти за `vocab − 1` при рассинхронизации конфигурации — позиция всё
    // равно обнулена маской).
    let targets_host: Vec<i32> = targets
        .try_into_vec_as::<i32>()
        .map_err(|err| TrainError::Model(format!("чтение targets: {err}")))?;
    let mask_host: Vec<f32> = loss_mask
        .try_into_vec_as::<f32>()
        .map_err(|err| TrainError::Model(format!("чтение loss_mask: {err}")))?;
    if targets_host.len() != tokens || mask_host.len() != tokens {
        return Err(TrainError::Model(format!(
            "после сплющивания ожидалось {tokens} целей и весов, получено {} и {}",
            targets_host.len(),
            mask_host.len()
        )));
    }

    // Нормировка: как `mask.sum().clamp_min(1.0)` в старом пути, но в f64 —
    // ошибка суммы по токенам не должна попадать в лосс.
    let predicted: f64 = mask_host.iter().map(|m| f64::from(*m)).sum();
    let denominator = if predicted > 0.0 { predicted } else { 1.0 };
    // Вес позиции в лоссе: `m_i / N` — сразу та нормировка, которая нужна и
    // для `(p − δ)`, и для вклада в значение лосса.
    let weights: Vec<f32> = mask_host
        .iter()
        .map(|m| (f64::from(*m) / denominator) as f32)
        .collect();

    // ------------------------------------------------------ вне-графовые операнды
    // `without_autodiff` (а не `detach`): путь целиком идёт по inner-устройству,
    // поэтому ни один узел тейпа не создаётся — иначе `[chunk, vocab]` снова
    // остался бы живым до backward (`perf-mem-ce` §2.2).
    let autodiff_device = hidden.device();
    let h = hidden.clone().without_autodiff();
    let e = embed_weight.clone().without_autodiff();
    let work = h.device();

    let h_flat = h.reshape([tokens, dim]);
    // `Eᵀ`: `[d, V]`. Транспонирование — view, копии нет.
    let e_t = e.clone().transpose();

    // Индексы словаря `[1, V]` — нужны для one-hot цели (сравнение «индекс ==
    // метка» даёт `[chunk, V]` Bool, что в 4 раза дешевле f32-матрицы).
    let vocab_row = Tensor::<2, Int>::from_data(
        TensorData::new(
            (0..vocab).map(|v| v as i32).collect::<Vec<i32>>(),
            [1, vocab],
        ),
        &work,
    );

    let chunk_rows = chunk_tokens.min(tokens);
    let n_chunks = tokens.div_ceil(chunk_rows);
    let mut gradient_chunks: Vec<Tensor<2>> = Vec::with_capacity(n_chunks);
    let mut weight_gradient: Option<Tensor<2>> = None;
    let mut loss_sum = 0.0f64;

    let mut start = 0usize;
    while start < tokens {
        let len = chunk_rows.min(tokens - start);
        let slice = start..start + len;

        // `[len, d]` — срез скрытых состояний (view, копии нет).
        let h_chunk = h_flat.clone().narrow(0, start, len);
        // Цели чанка: и как индекс `[len, 1]` для gather/one-hot, и как срез.
        let labels: Vec<i32> = targets_host[slice.clone()]
            .iter()
            .map(|y| (*y).clamp(0, vocab as i32 - 1))
            .collect();
        let label = Tensor::<2, Int>::from_data(TensorData::new(labels, [len, 1]), &work);
        let weight = Tensor::<2>::from_data(
            TensorData::new(weights[slice.clone()].to_vec(), [len, 1]),
            &work,
        );

        // --- прямой ход одного чанка: только `[len, V]`, ничего больше --------
        let z = h_chunk.clone().matmul(e_t.clone());
        let m = z.clone().max_dim(1);
        let exponent = z.clone().sub(m.clone()).exp();
        let total = exponent.clone().sum_dim(1);
        let picked = z.gather(1, label.clone());

        // Один readback на чанк: `[m | s | z_y]` упакованы в `[len, 3]`, чтобы не
        // делать три синхронизации. `logZ = m + ln s` считается в f64 на host
        // (`perf-mem-ce` §4.3: сумму по словарю нельзя накапливать в f32 «как
        // получится»).
        let packed = Tensor::cat(vec![m, total.clone(), picked], 1)
            .try_into_vec_as::<f32>()
            .map_err(|err| TrainError::Model(format!("чтение статистики чанка: {err}")))?;
        if packed.len() != len * 3 {
            return Err(TrainError::Model(format!(
                "чанк {start}: ожидалось {} значений lse, получено {}",
                len * 3,
                packed.len()
            )));
        }
        for row in 0..len {
            let row_weight = f64::from(weights[start + row]);
            // Позиция вне лосса (`m_i = 0`) не даёт вклада **по определению**
            // (`CE.chunked_ce_eq`: сумма по маске). Считать её всё равно нельзя:
            // при мусорных логитах (`±inf` от переполнения) `log_z − z_y` даёт
            // `inf − inf = NaN`, и `0 · NaN = NaN` утащил бы в NaN ВЕСЬ лосс
            // батча — ровно та же ловушка `0 · inf`, что и в плотном
            // `masked_cross_entropy` (`trainer.rs`), только на уровне строки.
            // Пропуск строки — это тождественное `+0.0` в f64, а не «примерно
            // ноль»: сумма не меняется ни на бит.
            if row_weight == 0.0 {
                continue;
            }
            let shift = f64::from(packed[row * 3]);
            let sum_exp = f64::from(packed[row * 3 + 1]).max(f64::MIN_POSITIVE);
            let log_z = shift + sum_exp.ln();
            let target_logit = f64::from(packed[row * 3 + 2]);
            loss_sum += row_weight * (log_z - target_logit);
        }

        // --- `(p − δ)`, взвешенное маской и нормировкой ------------------------
        // `p = exp(z − m) / s = exp(z − logZ)` — ровно softmax, но без второго
        // `exp` по `logZ` (`CE.softmax`).
        let probability = exponent.div(total);
        // one-hot цели: `[len, 1]` против `[1, V]` с трансляцией в `[len, V]`.
        let target_mask = label
            .expand([len, vocab])
            .equal(vocab_row.clone().expand([len, vocab]));
        let one_hot = Tensor::<2>::zeros([len, vocab], &work).mask_fill(target_mask, 1.0f32);
        // `(p − δ) · m_i / N` — масштаб применяется один раз, до обоих matmul,
        // поэтому и `ĝ_h`, и `dE` уже нормированы по маске и по `N`.
        let centred = probability.sub(one_hot).mul(weight.clone());
        // Замаскированные строки обнуляются **до** matmul, а не гасятся
        // умножением на ноль после: `(p − δ)` такой строки — `NaN` (в `z` уже
        // был `±inf`), а `NaN · 0 = NaN` утёк бы и в `ĝ_h`, и в `dE`, то есть
        // в градиенты всех параметров. `mask_fill` даёт ровно ноль.
        let dead_rows = weight.equal_elem(0.0);
        let centred = centred.mask_fill(dead_rows.clone().expand([len, vocab]), 0.0f32);

        // `∂L/∂h_i = Σ_v (p − δ)_v E_v` (`CE.ce_grad`): `[len, V] × [V, d]`.
        gradient_chunks.push(centred.clone().matmul(e.clone()));
        // `∂L/∂E = Σ (p − δ) hᵀ` (`CE.ce_grad_E`): `[V, len] × [len, d]`.
        //
        // Скрытые состояния замаскированных строк тоже обнуляются: их вклад в
        // `dE` равен нулю по определению (`centred = 0`), но `0 · inf = NaN`,
        // если в активации уже был `inf`. Обнуление меняет только этот
        // недостижимый в математике случай — сумму по живым строкам оно не
        // трогает (её слагаемые не изменились).
        let h_chunk_safe = h_chunk.mask_fill(dead_rows.expand([len, dim]), 0.0f32);
        let chunk_gradient = centred.transpose().matmul(h_chunk_safe);
        // Порядок суммирования: чанки по возрастанию `t0`, слева направо.
        weight_gradient = Some(match weight_gradient {
            Some(acc) => acc.add(chunk_gradient),
            None => chunk_gradient,
        });

        start += len;
    }

    // ---------------------------------------------------------------- суррогат
    // `ĝ_h` — конкатенация по строкам: порядок строк = порядок токенов, никакой
    // переассоциации (Lean `CE.sum_map_flatten`).
    let gradient_hidden = Tensor::cat(gradient_chunks, 0).reshape([batch, seq, dim]);
    let gradient_weight = weight_gradient
        .ok_or_else(|| TrainError::Model("chunked CE не обработал ни одной позиции".into()))?;
    let stats = ChunkedCeStats {
        tokens,
        predicted,
        vocab,
        hidden: dim,
        chunk_tokens: chunk_rows,
        chunks: n_chunks,
        max_head_buffer_elems: chunk_rows.saturating_mul(vocab),
        full_head_elems: tokens.saturating_mul(vocab),
        grad_head_elems: vocab.saturating_mul(dim),
    };

    // Вне-графовые результаты возвращаются на устройство автодиффа: там живут
    // `hidden` и `embed_weight`, и только там скалярное произведение построит
    // узел, через который пройдёт backward.
    let gradient_hidden = gradient_hidden.to_device(&autodiff_device);
    let gradient_weight = gradient_weight.to_device(&autodiff_device);

    // Линеаризация в точке (`Recompute.surrogate_grad_eq`): значение = истинный
    // лосс, дифференциал = `⟨·, ĝ_h⟩ + ⟨·, dE⟩`. `detach()` здесь уместен: он
    // нужен, чтобы вычесть «замороженную» точку, а не чтобы резать граф — сам
    // граф идёт через `hidden` и `embed_weight`.
    let loss_constant = Tensor::<1>::from_data(
        TensorData::new(vec![loss_sum as f32], [1]),
        &autodiff_device,
    );
    let hidden_shift = hidden.clone().sub(hidden.clone().detach());
    let weight_shift = embed_weight.clone().sub(embed_weight.clone().detach());
    let surrogate = loss_constant
        .add(hidden_shift.mul(gradient_hidden).sum())
        .add(weight_shift.mul(gradient_weight).sum());

    Ok(ChunkedCe {
        loss: loss_sum,
        surrogate,
        stats,
    })
}

/// Прибавить `dE` chunked-CE к градиенту связанного эмбеддинга по `ParamId`.
///
/// **Основной путь этого не требует** (`см. док модуля`): если `embed_weight`
/// передан живым тензором параметра, `⟨E − E₀, dE⟩` сама пройдёт через автодифф
/// и `GradientsParams::from_grads` соберёт сумму по `ParamId`.
///
/// Функция нужна для «полностью вне-графового» варианта (CE считается на
/// inner-устройстве, `E` детачнут) и как страховка: `GradientsParams::register`
/// в burn 0.22 **заменяет** значение по `ParamId`, поэтому наивный второй
/// `register` потерял бы вклад look-up-пути. Здесь сложение явное, как в
/// `trainer::accumulate_grads`.
///
/// `dE` должен быть на том же устройстве, что и остальные градиенты: тензоры из
/// `Tensor::backward` в 0.22 приходят **без** привязки к автодиффу (внутреннее
/// устройство), и chunked-путь считает `dE` там же — приводить ничего не нужно.
pub fn register_embedding_grad(
    params: &mut GradientsParams,
    embed_weight_id: ParamId,
    gradient: Tensor<2>,
) {
    let sum = match params.get::<2>(embed_weight_id) {
        Some(existing) => existing.add(gradient),
        None => gradient,
    };
    params.register(embed_weight_id, sum);
}

// ===========================================================================
// Тесты (R-T1, критерии приёмки §6 плана)
// ===========================================================================

/// Аллокатор-зонд: измеряет **самую большую одиночную аллокацию** процесса.
///
/// Зачем: пик VRAM на `flex` не измеряется (пул не отчитывается, `perf-mem-ce`
/// §3), а критерий R-T1 звучит как «путь не материализует `[B·S, vocab]`».
/// Самый большой промежуточный тензор виден именно так: `burn-flex` хранит
/// данные тензора одним `Bytes`-буфером на CPU-куче, поэтому материализация
/// `[T, V]` — это одна аллокация `T·V·4` байт.
///
/// Оговорки (важно для честности теста):
/// * счётчик глобальный, поэтому тесты, идущие параллельно в этом же бинарнике,
///   могут его увеличить; пороги в тесте разнесены на порядок, чтобы шум
///   соседних (мелких) тестов не влиял;
/// * `realloc` не переопределяется: `System::realloc` по умолчанию идёт через
///   `alloc`/`copy`/`dealloc`, то есть крупные «растущие» буферы тоже попадают в
///   счётчик.
#[cfg(test)]
mod mem_probe {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MAX_SINGLE: AtomicUsize = AtomicUsize::new(0);

    /// Обёртка над системным аллокатором со счётчиком крупнейшей аллокации.
    pub struct Probe;

    // SAFETY: `Probe` только пробрасывает вызовы в `System` (контракт
    // `GlobalAlloc` не меняется) и атомарно записывает размер запроса; никаких
    // обращений к памяти по чужим указателям здесь нет.
    unsafe impl GlobalAlloc for Probe {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                MAX_SINGLE.fetch_max(layout.size(), Ordering::Relaxed);
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static PROBE: Probe = Probe;

    /// Обнулить счётчик перед измеряемым участком.
    pub fn reset() {
        MAX_SINGLE.store(0, Ordering::Relaxed);
    }

    /// Самая большая одиночная аллокация с момента [`reset`].
    pub fn max_single_alloc() -> usize {
        MAX_SINGLE.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::masked_cross_entropy;
    use burn::module::{ModuleVisitor, Param};
    use burn::tensor::Device;
    use si_core::config::ModelConfig;
    use si_core::rng::SplitMix64;
    use si_model::SpatialIntel;

    /// Допуск эквивалентности из плана (`perf-plan` §6, R-T1): rel 1e-4.
    const TOL: f64 = 1e-4;

    /// Проверка «относительно 1e-4» с абсолютным полом единицы (как в тестах
    /// `trainer.rs`): иначе значения у нуля сравнивались бы по абсолютной шкале
    /// fp32 и тест стал бы ложно-отрицательным.
    fn assert_close(what: &str, got: f64, want: f64, tol: f64) {
        let diff = (got - want).abs();
        let bound = tol * want.abs().max(1.0);
        assert!(
            diff <= bound,
            "{what}: |{got} − {want}| = {diff:e} > {bound:e} (rel {tol})"
        );
    }

    /// Крошечная модель для сквозной сверки градиентов: 2 блока, словарь 96,
    /// `d_model = 32`, loop и DCA выключены — считается на CPU за миллисекунды.
    ///
    /// Формы те же, что в фикстуре `trainer.rs::tests::tiny_model`: forward
    /// обязан быть дешёвым, иначе сверка «все параметры × два пути × backward»
    /// станет минутной.
    fn tiny_model_cfg() -> ModelConfig {
        let mut cfg = ModelConfig::prototype();
        cfg.vocab_size = 96;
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
        cfg.rec.enabled = false;
        cfg.rec.core_start = 1;
        cfg.rec.core_end = 2;
        cfg.vision = None;
        cfg.gdn.n_heads = 2;
        cfg.gdn.head_k_dim = 16;
        cfg.gdn.head_v_dim = 16;
        cfg
    }

    /// Скрытые состояния **до** проекции в словарь — зеркало
    /// `si_model::SpatialIntel::forward_logits` (`model.rs:126–180`) без головы.
    ///
    /// Так тест достаёт `h` без правки `si-model`: `forward_logits` отдаёт уже
    /// спроецированные логиты, а chunked-пути нужен именно вход головы. Когда в
    /// модели появится `forward_hidden` (см. «что осталось» в отчёте), тест
    /// заменится на один вызов.
    fn hidden_before_head(
        model: &SpatialIntel,
        cfg: &ModelConfig,
        tokens: Tensor<2, Int>,
    ) -> Tensor<3> {
        let device = tokens.device();
        let mut h = model.embed.forward(tokens);
        let mask = si_model::nn::attention::causal_mask(h.dims()[1], &device);

        let mut history: Vec<Tensor<3>> = Vec::with_capacity(cfg.n_layers);
        for block in &model.pre {
            h = block.forward(h, cfg, mask.clone(), &history, None);
            history.push(h.clone());
        }

        let (mut h, _exits) = model.core.forward(
            h,
            cfg,
            mask.clone(),
            history,
            SpatialIntel::default_iterations(cfg),
        );
        for block in &model.post {
            h = block.forward(h, cfg, mask.clone(), &[], None);
        }
        model.final_norm.forward(h, None)
    }

    /// Голова целиком — ровно то, что делает `model.rs:182` при weight tying.
    fn head_logits(model: &SpatialIntel, h: Tensor<3>) -> Tensor<3> {
        let w: Tensor<3> = model.embed.weight.val().transpose().unsqueeze_dim::<3>(0);
        h.matmul(w)
    }

    /// Градиенты в порядке обхода параметров модели, вместе с `ParamId`.
    fn grad_values(model: &SpatialIntel, grads: &GradientsParams) -> Vec<(ParamId, Vec<f32>)> {
        struct Collect<'a> {
            grads: &'a GradientsParams,
            out: Vec<(ParamId, Vec<f32>)>,
        }
        impl ModuleVisitor for Collect<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let Some(grad) = self.grads.get::<D>(param.id) else {
                    return;
                };
                let values = grad
                    .into_data()
                    .try_to_vec_as::<f32>()
                    .unwrap_or_else(|err| panic!("чтение градиента {:?}: {err}", param.id));
                self.out.push((param.id, values));
            }
        }
        let mut collect = Collect {
            grads,
            out: Vec::new(),
        };
        model.visit(&mut collect);
        collect.out
    }

    /// Итог сверки градиентов: сколько значений сверено и насколько сильно
    /// разошлось (для отчёта — тест печатает эти числа).
    #[derive(Debug, Clone)]
    struct GradDiff {
        /// Число сверенных значений.
        checked: usize,
        /// Число сверенных параметров.
        params: usize,
        /// Максимальное абсолютное расхождение.
        max_abs: f64,
        /// Максимальное расхождение в норме `|Δ| / max(1, |эталон|)`
        /// (при `|эталон| < 1` это абсолютная шкала — пол единицы).
        max_rel: f64,
        /// Форма параметра, на котором расхождение максимально (для отчёта).
        worst_dims: Vec<usize>,
    }

    /// Поэлементная сверка двух наборов градиентов по `ParamId`.
    ///
    /// Паникует на первом расхождении больше `rel 1e-4`; возвращает сводку
    /// расхождений для печати в отчёте.
    /// Форма параметра модели по `ParamId` — нужна только для отчёта о худшем
    /// расхождении (у `GradientsParams` нет имён параметров).
    fn shape_dims(model: &SpatialIntel, id: ParamId) -> Vec<usize> {
        struct Dims {
            wanted: ParamId,
            dims: Vec<usize>,
        }
        impl ModuleVisitor for Dims {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if param.id == self.wanted {
                    self.dims = param.val().shape().to_vec();
                }
            }
        }
        let mut visit = Dims {
            wanted: id,
            dims: Vec::new(),
        };
        model.visit(&mut visit);
        visit.dims
    }

    fn assert_grads_close(
        model: &SpatialIntel,
        left: &[(ParamId, Vec<f32>)],
        right: &[(ParamId, Vec<f32>)],
    ) -> GradDiff {
        assert_eq!(
            left.len(),
            right.len(),
            "разное число параметров с градиентом: {} против {}",
            left.len(),
            right.len()
        );
        assert!(!left.is_empty(), "градиентов нет вовсе");
        let mut diff = GradDiff {
            checked: 0,
            params: left.len(),
            max_abs: 0.0,
            max_rel: 0.0,
            worst_dims: Vec::new(),
        };
        for ((left_id, got), (right_id, want)) in left.iter().zip(right.iter()) {
            assert_eq!(left_id, right_id, "порядок/набор параметров разошёлся");
            assert_eq!(got.len(), want.len(), "параметр {left_id:?}: разная форма");
            let dims = shape_dims(model, *left_id);
            for (index, (a, b)) in got.iter().zip(want.iter()).enumerate() {
                assert_close(
                    &format!("параметр {left_id:?}, элемент {index}"),
                    f64::from(*a),
                    f64::from(*b),
                    TOL,
                );
                let abs = f64::from((a - b).abs());
                let rel = abs / f64::from(b.abs()).max(1.0);
                if abs >= diff.max_abs {
                    diff.worst_dims = dims.clone();
                }
                diff.max_abs = diff.max_abs.max(abs);
                diff.max_rel = diff.max_rel.max(rel);
                diff.checked += 1;
            }
        }
        diff
    }

    /// Детерминированные входы: фиксированный seed + проектный ГПСЧ, чтобы тест
    /// был воспроизводим и не зависел от инициализации весов Burn.
    fn random_ints(rng: &mut SplitMix64, len: usize, bound: usize) -> Vec<i32> {
        (0..len).map(|_| rng.below(bound as u64) as i32).collect()
    }

    /// **Главный критерий приёмки R-T1 (а, б).**
    ///
    /// Один и тот же forward модели, две реализации лосса:
    ///
    /// * эталон — `head_logits` + [`masked_cross_entropy`] (путь тренера сейчас);
    /// * новый — [`chunked_cross_entropy`] от тех же скрытых состояний.
    ///
    /// Сверяются (rel 1e-4): значение лосса, значение суррогата (оно обязано
    /// совпасть с лоссом — это линеаризация в точке) и градиенты **всех**
    /// параметров модели, включая `embed.weight` (tied-embedding: в эталоне он
    /// получает вклад головы, в новом — `dE` из суррогата, плюс в обоих вклад
    /// look-up-пути). Lean: `CE.ce_grad`, `CE.ce_grad_E`,
    /// `Recompute.surrogate_grad_eq`.
    #[test]
    fn chunked_ce_matches_reference_loss_and_all_param_grads() {
        let device = Device::flex().autodiff();
        let cfg = tiny_model_cfg();
        let model = SpatialIntel::init(&cfg, &device);
        let (batch, seq) = (2usize, 16usize);

        let mut rng = SplitMix64::new(0xC0FFEE);
        let token_ids = random_ints(&mut rng, batch * seq, cfg.vocab_size);
        let label_ids = random_ints(&mut rng, batch * seq, cfg.vocab_size);
        // Маска с «дырками»: проверяется и нормировка, и обнуление вклада.
        let mask_values: Vec<f32> = (0..batch * seq)
            .map(|i| if i % 7 == 3 { 0.0 } else { 1.0 })
            .collect();

        let input = Tensor::<2, Int>::from_data(TensorData::new(token_ids, [batch, seq]), &device);
        let targets =
            Tensor::<2, Int>::from_data(TensorData::new(label_ids, [batch, seq]), &device);
        let loss_mask = Tensor::<2>::from_data(TensorData::new(mask_values, [batch, seq]), &device);

        // --- эталон: монолитная голова + masked CE -------------------------
        let logits = head_logits(&model, hidden_before_head(&model, &cfg, input.clone()));
        let reference = masked_cross_entropy(logits, targets.clone(), loss_mask.clone())
            .unwrap_or_else(|err| panic!("эталонный лосс: {err}"));
        let reference_value = f64::from(
            reference
                .clone()
                .try_into_scalar::<f32>()
                .unwrap_or_else(|err| panic!("чтение эталонного лосса: {err}")),
        );
        let reference_grads = GradientsParams::from_grads(reference.backward(), &model);

        // --- новый путь: chunked CE с суррогатным backward -----------------
        let hidden = hidden_before_head(&model, &cfg, input);
        let ce = chunked_cross_entropy(hidden, model.embed.weight.val(), targets, loss_mask, 8)
            .unwrap_or_else(|err| panic!("chunked CE: {err}"));
        let surrogate_value = f64::from(
            ce.surrogate
                .clone()
                .try_into_scalar::<f32>()
                .unwrap_or_else(|err| panic!("чтение суррогата: {err}")),
        );
        let new_grads = GradientsParams::from_grads(ce.surrogate.backward(), &model);

        // (а) значение лосса.
        assert_close("лосс", ce.loss, reference_value, TOL);
        // Значение суррогата — это и есть лосс (линеаризация в точке).
        assert_close("значение суррогата", surrogate_value, ce.loss, TOL);
        assert!(
            reference_value.is_finite(),
            "эталонный лосс нефинитен: {reference_value}"
        );

        // (б) градиенты всех параметров.
        let left = grad_values(&model, &new_grads);
        let right = grad_values(&model, &reference_grads);
        let diff = assert_grads_close(&model, &left, &right);
        assert!(
            diff.checked > 100,
            "слишком мало сверенных значений градиента: {}",
            diff.checked
        );
        println!(
            "R-T1: loss эталон = {reference_value:.8}, chunked = {:.8} (Δ = {:.2e}), \
             суррогат = {surrogate_value:.8}; градиенты: {} параметров, {} значений, \
             max|Δ| = {:.3e} (параметр {:?}), max отн. = {:.3e}",
            ce.loss,
            (ce.loss - reference_value).abs(),
            diff.params,
            diff.checked,
            diff.max_abs,
            diff.worst_dims,
            diff.max_rel
        );

        // Tied embedding: градиент веса эмбеддинга обязан быть и совпасть.
        let embed_id = model.embed.weight.id;
        let got = new_grads
            .get::<2>(embed_id)
            .unwrap_or_else(|| panic!("в новом пути нет градиента embed.weight"));
        let want = reference_grads
            .get::<2>(embed_id)
            .unwrap_or_else(|| panic!("в эталоне нет градиента embed.weight"));
        let [rows, cols] = got.dims();
        assert_eq!([rows, cols], [cfg.vocab_size, cfg.d_model]);
        let diff = got.sub(want).abs().max().into_scalar::<f32>();
        let scale = reference_grads
            .get::<2>(embed_id)
            .map(|grad| grad.abs().max().into_scalar::<f32>())
            .unwrap_or(0.0);
        assert!(
            f64::from(diff) <= TOL * f64::from(scale).max(1.0),
            "градиент embed.weight разошёлся: |Δ|max = {diff:e} при |g|max = {scale:e}"
        );
    }

    /// **Устойчивость к разбиению на чанки** (`CE.chunked_ce_eq`).
    ///
    /// Значение и градиенты по `h`/`E` не должны зависеть от `chunk_tokens`:
    /// словарь внутри чанка не дробится, переассоциация возможна только по
    /// внешней сумме `dE` (порядок фиксирован — чанки по возрастанию `t0`),
    /// поэтому расхождение ограничено округлением fp32.
    #[test]
    fn chunk_size_does_not_change_value_or_gradients() {
        let device = Device::flex().autodiff();
        let (batch, seq, vocab, dim) = (1usize, 48usize, 96usize, 24usize);
        let mut rng = SplitMix64::new(0x5EED);

        let hidden_values: Vec<f32> = (0..batch * seq * dim)
            .map(|_| rng.normal_with(0.0, 0.5) as f32)
            .collect();
        let weight_values: Vec<f32> = (0..vocab * dim)
            .map(|_| rng.normal_with(0.0, 0.2) as f32)
            .collect();
        let label_ids = random_ints(&mut rng, batch * seq, vocab);
        let mask_values: Vec<f32> = (0..batch * seq)
            .map(|i| if i < 3 { 0.0 } else { 1.0 })
            .collect();

        let targets =
            Tensor::<2, Int>::from_data(TensorData::new(label_ids, [batch, seq]), &device);
        let loss_mask = Tensor::<2>::from_data(TensorData::new(mask_values, [batch, seq]), &device);

        // Эталон разбиения — чанк побольше всей последовательности (одна голова).
        let mut baseline: Option<(f64, Vec<f32>, Vec<f32>)> = None;
        for chunk in [seq, 1usize, 7, 16] {
            let hidden = Tensor::<3>::from_data(
                TensorData::new(hidden_values.clone(), [batch, seq, dim]),
                &device,
            )
            .require_grad();
            let embed = Tensor::<2>::from_data(
                TensorData::new(weight_values.clone(), [vocab, dim]),
                &device,
            )
            .require_grad();

            let ce = chunked_cross_entropy(
                hidden.clone(),
                embed.clone(),
                targets.clone(),
                loss_mask.clone(),
                chunk,
            )
            .unwrap_or_else(|err| panic!("chunked CE (chunk = {chunk}): {err}"));
            let grads = ce.surrogate.backward();
            let grad_hidden = hidden
                .grad(&grads)
                .unwrap_or_else(|| panic!("нет градиента по h (chunk = {chunk})"))
                .into_data()
                .try_to_vec_as::<f32>()
                .unwrap_or_else(|err| panic!("чтение dL/dh: {err}"));
            let grad_embed = embed
                .grad(&grads)
                .unwrap_or_else(|| panic!("нет градиента по E (chunk = {chunk})"))
                .into_data()
                .try_to_vec_as::<f32>()
                .unwrap_or_else(|err| panic!("чтение dL/dE: {err}"));

            match &baseline {
                None => baseline = Some((ce.loss, grad_hidden, grad_embed)),
                Some((loss, base_hidden, base_embed)) => {
                    assert_close(&format!("лосс (chunk = {chunk})"), ce.loss, *loss, TOL);
                    assert_eq!(grad_hidden.len(), base_hidden.len());
                    for (index, (got, want)) in grad_hidden.iter().zip(base_hidden).enumerate() {
                        assert_close(
                            &format!("dL/dh[{index}] (chunk = {chunk})"),
                            f64::from(*got),
                            f64::from(*want),
                            TOL,
                        );
                    }
                    assert_eq!(grad_embed.len(), base_embed.len());
                    for (index, (got, want)) in grad_embed.iter().zip(base_embed).enumerate() {
                        assert_close(
                            &format!("dL/dE[{index}] (chunk = {chunk})"),
                            f64::from(*got),
                            f64::from(*want),
                            TOL,
                        );
                    }
                }
            }
        }
    }

    /// **Критерий приёмки R-T1 (в): путь не материализует `[B·S, vocab]`.**
    ///
    /// Проверка структурная и в двух частях:
    ///
    /// 1. что путь **сам** сообщает о своих буферах ([`ChunkedCeStats`]):
    ///    самый большой буфер чанка `= chunk · vocab`, монолитная голова была бы
    ///    `tokens · vocab`;
    /// 2. что это правда на уровне аллокатора: самая большая одиночная
    ///    аллокация нового пути меньше `tokens · vocab · 4` байт и укладывается в
    ///    четыре буфера чанка, а у эталонного пути (голова целиком) она
    ///    `≥ tokens · vocab · 4` — то есть счётчик действительно видит клиф.
    ///
    /// Пороги разнесены на порядок: счётчик глобальный, и мелкие аллокации
    /// параллельно идущих тестов этого же бинарника в него попадают.
    #[test]
    fn chunked_path_never_materialises_the_full_head() {
        let device = Device::flex().autodiff();
        // Формы специально «широкие по словарю»: 2048 · 1024 · 4 B = 8 MiB на
        // монолитную голову против 64 · 1024 · 4 B = 256 KiB на буфер чанка.
        let (seq, vocab, dim, chunk) = (2048usize, 1024usize, 32usize, 64usize);
        let mut rng = SplitMix64::new(0xA11CE);

        let hidden_values: Vec<f32> = (0..seq * dim)
            .map(|_| rng.normal_with(0.0, 0.5) as f32)
            .collect();
        let weight_values: Vec<f32> = (0..vocab * dim)
            .map(|_| rng.normal_with(0.0, 0.2) as f32)
            .collect();
        let label_ids = random_ints(&mut rng, seq, vocab);
        let mask_values = vec![1.0f32; seq];

        let targets = Tensor::<2, Int>::from_data(TensorData::new(label_ids, [1, seq]), &device);
        let loss_mask = Tensor::<2>::from_data(TensorData::new(mask_values, [1, seq]), &device);
        let full_bytes = seq * vocab * 4;
        let chunk_buffer_bytes = chunk * vocab * 4;

        // --- эталон: голова [1, T, V] целиком ------------------------------
        mem_probe::reset();
        let hidden_ref = Tensor::<3>::from_data(
            TensorData::new(hidden_values.clone(), [1, seq, dim]),
            &device,
        )
        .require_grad();
        let embed_ref = Tensor::<2>::from_data(
            TensorData::new(weight_values.clone(), [vocab, dim]),
            &device,
        )
        .require_grad();
        let logits = head_logits_tensor(hidden_ref.clone(), embed_ref.clone());
        assert_eq!(logits.dims(), [1, seq, vocab]);
        let reference = masked_cross_entropy(logits, targets.clone(), loss_mask.clone())
            .unwrap_or_else(|err| panic!("эталонный лосс: {err}"));
        let reference_peak = mem_probe::max_single_alloc();
        let _ = reference.backward();

        // --- новый путь ----------------------------------------------------
        let hidden = Tensor::<3>::from_data(TensorData::new(hidden_values, [1, seq, dim]), &device)
            .require_grad();
        let embed = Tensor::<2>::from_data(TensorData::new(weight_values, [vocab, dim]), &device)
            .require_grad();

        mem_probe::reset();
        let ce = chunked_cross_entropy(hidden, embed, targets, loss_mask, chunk)
            .unwrap_or_else(|err| panic!("chunked CE: {err}"));
        let new_peak = mem_probe::max_single_alloc();
        let _ = ce.surrogate.backward();

        // (1) структурная статистика самого пути.
        assert_eq!(ce.stats.tokens, seq);
        assert_eq!(ce.stats.vocab, vocab);
        assert_eq!(ce.stats.hidden, dim);
        assert_eq!(ce.stats.chunk_tokens, chunk);
        assert_eq!(ce.stats.chunks, seq / chunk);
        assert_eq!(ce.stats.max_head_buffer_elems, chunk * vocab);
        assert_eq!(ce.stats.full_head_elems, seq * vocab);
        assert_eq!(ce.stats.grad_head_elems, vocab * dim);
        assert!(
            ce.stats.max_head_buffer_bytes() < ce.stats.full_head_bytes(),
            "буфер чанка {} B не меньше монолитной головы {} B",
            ce.stats.max_head_buffer_bytes(),
            ce.stats.full_head_bytes()
        );

        println!(
            "R-T1 память: монолитная голова = {full_bytes} B, буфер чанка = {chunk_buffer_bytes} B, \
             пик эталона = {reference_peak} B, пик chunked = {new_peak} B (×{:.1} меньше)",
            reference_peak as f64 / new_peak as f64
        );

        // (2) фактические аллокации.
        assert!(
            reference_peak >= full_bytes,
            "эталон не материализовал [T, V]: пик {reference_peak} B < {full_bytes} B — \
             счётчик аллокатора не видит клиф, тест был бы ложно-положительным"
        );
        assert!(
            new_peak < full_bytes,
            "chunked-путь материализовал [T, V]: пик {new_peak} B ≥ {full_bytes} B"
        );
        assert!(
            new_peak <= 4 * chunk_buffer_bytes,
            "буферов чанка больше четырёх: пик {new_peak} B > {} B",
            4 * chunk_buffer_bytes
        );
    }

    /// Голова `[1, T, V]` из явных `h` и `E` (без `SpatialIntel`): то же, что
    /// `model.rs:182`, но на готовых тензорах — для теста памяти.
    fn head_logits_tensor(h: Tensor<3>, e: Tensor<2>) -> Tensor<3> {
        let w: Tensor<3> = e.transpose().unsqueeze_dim::<3>(0);
        h.matmul(w)
    }

    /// Полностью замаскированный батч: лосс `0`, градиенты нулевые.
    ///
    /// Так же ведёт себя старый путь (`mask.sum().clamp_min(1.0)`), и это
    /// единственный случай, когда `Σ mask = 0`: нормировка не должна делить на
    /// ноль и «выдумывать» лосс из непредсказанных позиций.
    #[test]
    fn fully_masked_batch_gives_zero_loss_and_zero_grads() {
        let device = Device::flex().autodiff();
        let (seq, vocab, dim) = (8usize, 32usize, 12usize);
        let hidden = Tensor::<3>::zeros([1, seq, dim], &device).require_grad();
        let embed = Tensor::<2>::zeros([vocab, dim], &device).require_grad();
        let targets = Tensor::<2, Int>::zeros([1, seq], &device);
        let loss_mask = Tensor::<2>::zeros([1, seq], &device);

        let ce = chunked_cross_entropy(hidden.clone(), embed.clone(), targets, loss_mask, 4)
            .unwrap_or_else(|err| panic!("chunked CE: {err}"));
        assert_eq!(ce.loss, 0.0);
        assert_eq!(ce.stats.predicted, 0.0);

        let grads = ce.surrogate.backward();
        let grad_embed = embed
            .grad(&grads)
            .unwrap_or_else(|| panic!("нет градиента по E"))
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|err| panic!("чтение dL/dE: {err}"));
        assert!(
            grad_embed.iter().all(|value| *value == 0.0),
            "при пустой маске градиент эмбеддинга обязан быть нулевым"
        );
    }

    /// Мусорные (`±inf`) логиты в **замаскированной** строке не портят лосс и
    /// градиенты chunked-пути.
    ///
    /// Та же ловушка, что в плотном `masked_cross_entropy`: позиция с `m_i = 0`
    /// не входит в лосс по определению, но `0 · (inf − inf) = NaN` утащил бы в
    /// NaN и значение лосса, и `ĝ_h`/`dE` (то есть градиенты всех параметров).
    /// Здесь строка 1 имеет `m = 0` и `±inf` в скрытом состоянии.
    #[test]
    fn chunked_ce_ignores_nonfinite_masked_rows() {
        let device = Device::flex().autodiff();
        let (seq, vocab, dim) = (2usize, 4usize, 2usize);
        // Строка 0 — нули (CE = ln 4), строка 1 — `inf` (маска 0).
        let hidden = Tensor::<3>::from_data(
            TensorData::new(
                vec![0.0f32, 0.0, f32::INFINITY, 0.0],
                [1, seq, dim],
            ),
            &device,
        )
        .require_grad();
        let embed = Tensor::<2>::from_data(
            TensorData::new(vec![0.0f32; vocab * dim], [vocab, dim]),
            &device,
        )
        .require_grad();
        let targets = Tensor::<2, Int>::from_ints([[0i32, 1]], &device);
        let loss_mask = Tensor::<2>::from_floats([[1.0f32, 0.0]], &device);

        let ce = chunked_cross_entropy(hidden.clone(), embed.clone(), targets, loss_mask, 2)
            .unwrap_or_else(|err| panic!("chunked CE: {err}"));
        let expected = f64::from(4.0f32.ln());
        assert!(
            ce.loss.is_finite(),
            "0 · (inf − inf) в маскированной строке убил chunked-лосс: {}",
            ce.loss
        );
        assert!(
            (ce.loss - expected).abs() < 1e-6,
            "chunked-лосс {} != ln 4 = {expected}: маскированная строка дала вклад",
            ce.loss
        );

        let grads = ce.surrogate.backward();
        let grad_h: Vec<f32> = hidden
            .grad(&grads)
            .unwrap_or_else(|| panic!("нет градиента по h"))
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|err| panic!("чтение dL/dh: {err}"));
        assert!(
            grad_h.iter().all(|v| v.is_finite()),
            "нефинитный градиент по h: {grad_h:?}"
        );
        let grad_e: Vec<f32> = embed
            .grad(&grads)
            .unwrap_or_else(|| panic!("нет градиента по E"))
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|err| panic!("чтение dL/dE: {err}"));
        assert!(
            grad_e.iter().all(|v| v.is_finite()),
            "нефинитный градиент по E: {grad_e:?}"
        );
    }

    /// [`register_embedding_grad`] **складывает** с уже накопленным градиентом.
    ///
    /// Это ровно тот случай, где `GradientsParams::register` в burn 0.22 сам по
    /// себе не годится: он заменяет значение по `ParamId`, поэтому наивный
    /// второй `register` потерял бы вклад look-up-пути у связанного эмбеддинга.
    #[test]
    fn embedding_grad_helper_sums_instead_of_replacing() {
        let device = Device::flex().autodiff();
        let id = ParamId::new();
        let mut params = GradientsParams::new();

        register_embedding_grad(&mut params, id, Tensor::<2>::ones([2, 3], &device));
        register_embedding_grad(
            &mut params,
            id,
            Tensor::<2>::ones([2, 3], &device).mul_scalar(2.0),
        );

        let sum = params
            .get::<2>(id)
            .unwrap_or_else(|| panic!("градиент не зарегистрирован"))
            .into_data()
            .try_to_vec_as::<f32>()
            .unwrap_or_else(|err| panic!("чтение градиента: {err}"));
        assert_eq!(sum.len(), 6);
        assert!(
            sum.iter().all(|value| (*value - 3.0).abs() < f32::EPSILON),
            "ожидалась сумма 1 + 2 = 3 (register заменяет, а не складывает): {sum:?}"
        );
    }

    /// Контракт входов: формы, `chunk_tokens = 0`, ширина эмбеддинга.
    #[test]
    fn invalid_inputs_are_rejected() {
        let device = Device::flex().autodiff();
        let hidden = Tensor::<3>::zeros([1, 4, 8], &device);
        let embed = Tensor::<2>::zeros([16, 8], &device);
        let targets = Tensor::<2, Int>::zeros([1, 4], &device);
        let loss_mask = Tensor::<2>::ones([1, 4], &device);

        let zero_chunk = chunked_cross_entropy(
            hidden.clone(),
            embed.clone(),
            targets.clone(),
            loss_mask.clone(),
            0,
        );
        assert!(
            matches!(zero_chunk, Err(TrainError::Config(_))),
            "chunk_tokens = 0 обязан быть ошибкой конфигурации"
        );

        let bad_targets = Tensor::<2, Int>::zeros([1, 5], &device);
        let mismatch = chunked_cross_entropy(
            hidden.clone(),
            embed.clone(),
            bad_targets,
            loss_mask.clone(),
            4,
        );
        assert!(
            matches!(mismatch, Err(TrainError::Model(_))),
            "несовпадение форм targets обязано быть ошибкой контракта модели"
        );

        let narrow_embed = Tensor::<2>::zeros([16, 4], &device);
        let mismatch = chunked_cross_entropy(hidden, narrow_embed, targets, loss_mask, 4);
        assert!(
            matches!(mismatch, Err(TrainError::Model(_))),
            "несовпадение ширины эмбеддинга обязано быть ошибкой контракта модели"
        );
    }
}
