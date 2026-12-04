//! Состояние модели для инференса (декодирование токен за токеном).
//!
//! Этот модуль — **инкрементальный путь** модели: вместо полного forward по
//! всей последовательности на каждый новый токен (`O(S)` работы и `O(S)`
//! памяти на каждом шаге) state несёт в себе ровно то, что зависит от прошлого,
//! и шаг декода читает/пишет только его.
//!
//! ## Что именно переносится между токенами
//!
//! | слой | состояние | размер |
//! |------|-----------|--------|
//! | GDN-2 | `ssm [H, dK, dV]` + кэши свёрток `[k−1, ·]` | **не зависит от `S`** |
//! | full attention | K/V-кэш `[H_kv, S, d_head]` | `O(S)` |
//!
//! Первая строка — причина, по которой GDN-2 дёшев на длинном контексте
//! (SPEC §3.1): рекуррентный путь хранит **сжатую** историю (`[dK × dV]` на
//! голову), а не все K/V. State — не «семантическая память», а математически
//! определённое состояние обработки последовательности (THEORY §2,
//! `StateBounds.state_bound`: при `ρ < 1` норма выхода ограничена).
//!
//! ## Почему «KV-кэш, разделяемый между итерациями loop» (THEORY §2) в текущем
//! виде не реализуем, и что сделано вместо него
//!
//! `LoopConfig::share_kv_cache` обещает «−50 % памяти на итерацию». Применить
//! это к текущей архитектуре в виде, сохраняющем **те же логиты**, нельзя, и
//! вот две точные причины:
//!
//! 1. **У GDN-2 нет K/V.** Внимание линейное: там хранится матрица состояния
//!    `S_t = (I − k uᵀ)·Diag(e^g)·S_{t−1} + k (w ⊙ v)ᵀ`, а не пары ключ/значение
//!    прошлых позиций. «Разделять» между итерациями нечего — состояние
//!    принадлежит конкретному проходу блока, а не длине контекста. Экономия
//!    памяти у GDN-2 получается другим механизмом — тем, что state не растёт
//!    с `S` (см. таблицу выше).
//! 2. **Для attention-слоёв общий кэш меняет математику.** В тренировочном
//!    (`chunked`) пути итерация `r` видит **только** свои ключи: `K_r` — это
//!    выход слоя на итерации `r`. Если итерации пишут в один общий кэш, то на
//!    позиции `t` итерация `r` получит в `K` ещё и значения итерации `r−1`
//!    (например `K_{r−1}[t]`, записанный на предыдущей итерации того же
//!    токена), то есть это уже другая модель, а не оптимизация. Расхождение
//!    логитов будет тем больше, чем глубже loop.
//!
//! Поэтому декод-путь хранит состояние **на пару (блок, итерация)**: `core[r][j]`
//! (см. [`ModelState::core`]). Память при этом (`core_len · R` состояний) — это
//! честная цена эквивалентности; на `R`-кратном повторении ядра она остаётся
//! `O(1)` по длине контекста, а не `O(S)`.
//!
//! Сам флаг `share_kv_cache` в полном forward **не читается нигде** (проверено
//! grep-ом по `si-model`/`si-train`/`si-cli`): он объявлен в конфиге, но
//! никакого кода под ним нет. Значит, и эквивалентность от него не зависит —
//! и декод-путь его игнорирует ровно так же, как полный forward.
//!
//! ## Точность
//!
//! `ssm` держится в f32 независимо от типа устройства: это требование из
//! THEORY §2. В Burn 0.22 дефолтный dtype берётся из `DeviceSettings`
//! (`CORE` §2.2), поэтому f32 задаётся **явно** — `(&device, DType::F32)`
//! (решение D7 плана миграции). Так state остаётся f32 и на bf16-устройстве:
//! на границе с активациями (`recurrent::step`) выполняется `cast`, а сам state
//! пишется обратно в f32.
//!
//! ## Стоимость шага
//!
//! Кэши K/V и кэши свёрток **растут копированием** (`Tensor::cat`), а не
//! записью в предвыделенный буфер: тензоры Burn функциональны, и
//! `slice_assign` всё равно копирует весь тензор целиком. `cat` даёт то же
//! число копий (`O(S)` элементов на шаг), но не требует знать `max_seq_len` при
//! создании состояния, корректно наследует dtype/device первого `k`/`v` (иначе
//! `slice_assign` развалился бы на mismatch dtype при bf16-модели) и не
//! выделяет `B·H_kv·max_seq·d_head` там, где реально нужно `S` позиций.

use burn::prelude::*;
use burn::tensor::DType;

use si_core::config::{Gdn2Config, ModelConfig};

/// Состояние одного GDN-2-слоя.
#[derive(Debug, Clone)]
pub struct Gdn2State {
    /// Рекуррентное состояние `[B, H, dK, dV]` (f32).
    pub ssm: Tensor<4>,
    /// Кэш входов короткой свёртки на q: `[B, k−1, D_q]` (раскладка та же, что
    /// у последовательности в `CausalConv::step`).
    pub conv_q: Tensor<3>,
    /// Кэш входов короткой свёртки на k: `[B, k−1, D_k]`.
    pub conv_k: Tensor<3>,
    /// Кэш входов короткой свёртки на v: `[B, k−1, D_v]`.
    pub conv_v: Tensor<3>,
}

impl Gdn2State {
    /// Нулевое состояние для `batch` примеров.
    ///
    /// Все тензоры создаются с **явным** `DType::F32` (D7): state GDN-2 обязан
    /// быть f32 независимо от `DeviceSettings` (THEORY §2). Если активации
    /// модели окажутся в другом dtype (bf16 на GPU), декод-путь переводит state
    /// на время шага и возвращает его обратно в f32 (`recurrent::step`), а
    /// кэши свёрток — в dtype входа (`CausalConv::step`): свёртка — активация,
    /// и её кэш обязан совпадать по dtype с входом.
    pub fn zeros(cfg: &Gdn2Config, batch: usize, device: &Device) -> Self {
        let (h, dk, dv) = (cfg.n_heads, cfg.head_k_dim, cfg.head_v_dim);
        let hist = cfg.conv_kernel.saturating_sub(1);
        Self {
            ssm: Tensor::zeros([batch, h, dk, dv], (device, DType::F32)),
            conv_q: Tensor::zeros([batch, hist, h * dk], (device, DType::F32)),
            conv_k: Tensor::zeros([batch, hist, h * dk], (device, DType::F32)),
            conv_v: Tensor::zeros([batch, hist, h * dv], (device, DType::F32)),
        }
    }

    /// Число скалярных элементов состояния (на один пример батча).
    pub fn n_elements(&self) -> usize {
        fn prod3(d: [usize; 3]) -> usize {
            d[0] * d[1] * d[2]
        }
        let ssm = self.ssm.dims();
        prod3([ssm[1], ssm[2], ssm[3]])
            + prod3(self.conv_q.dims())
            + prod3(self.conv_k.dims())
            + prod3(self.conv_v.dims())
    }
}

/// KV-кэш слоя full attention (гибрид 3:1).
///
/// Растёт по одной позиции: `push` дописывает `[B, H_kv, 1, d_head]` в конец
/// (см. раздел «Стоимость шага» в докстринге модуля). Пустой кэш не знает ни
/// dtype, ни `max_seq_len` — и то и другое наследуется от первого `k`/`v`, так
/// что кэш всегда совпадает по dtype с тензорами attention-слоя.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    /// Ключи `[B, H_kv, len, d_head]` (`None`, пока не записано ни одной позиции).
    k: Option<Tensor<4>>,
    /// Значения `[B, H_kv, len, d_head]`.
    v: Option<Tensor<4>>,
}

impl KvCache {
    /// Пустой кэш.
    pub fn new() -> Self {
        Self { k: None, v: None }
    }

    /// Записать одну позицию; `k`, `v : [B, H_kv, 1, d_head]`.
    ///
    /// Паникует на несовпадении формы с уже накопленными ключами: кэш,
    /// «молча» принявший ключ другой формы, дал бы `NaN`/мусор в attention, а
    /// не ошибку.
    pub fn push(&mut self, k: Tensor<4>, v: Tensor<4>) {
        let dk = k.dims();
        assert_eq!(
            dk[2], 1,
            "KvCache::push ожидает одну позицию, получено {}",
            dk[2]
        );
        assert_eq!(dk, v.dims(), "KvCache::push: формы k и v различаются");
        let (k_all, v_all) = match (self.k.take(), self.v.take()) {
            (Some(prev_k), Some(prev_v)) => {
                assert_eq!(
                    prev_k.dims()[0..2],
                    dk[0..2],
                    "KvCache::push: батч/головы не совпадают с накопленными"
                );
                assert_eq!(
                    prev_k.dims()[3],
                    dk[3],
                    "KvCache::push: d_head не совпадает с накопленными"
                );
                (
                    Tensor::cat(vec![prev_k, k], 2),
                    Tensor::cat(vec![prev_v, v], 2),
                )
            }
            _ => (k, v),
        };
        self.k = Some(k_all);
        self.v = Some(v_all);
    }

    /// Накопленные ключи `[B, H_kv, len, d_head]` (`None`, если пусто).
    pub fn keys(&self) -> Option<Tensor<4>> {
        self.k.clone()
    }

    /// Накопленные значения `[B, H_kv, len, d_head]` (`None`, если пусто).
    pub fn values(&self) -> Option<Tensor<4>> {
        self.v.clone()
    }

    /// Заполнено позиций.
    pub fn len(&self) -> usize {
        self.k.as_ref().map(|t| t.dims()[2]).unwrap_or(0)
    }

    /// Кэш пуст.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Число скалярных элементов на пример батча (`k` + `v`).
    pub fn n_elements(&self) -> usize {
        match (&self.k, &self.v) {
            (Some(k), Some(v)) => {
                let (dk, dv) = (k.dims(), v.dims());
                dk[1] * dk[2] * dk[3] + dv[1] * dv[2] * dv[3]
            }
            _ => 0,
        }
    }
}

/// Состояние слоя.
///
/// Варианты различаются по размеру (GDN-2-состояние крупнее KV-кэша). Это не
/// проблема: `Tensor` — дешёвый handle, боксить его (`Box<Gdn2State>`) значило бы
/// добавить аллокацию на каждом шаге декода ради выигрыша в размере enum.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum LayerState {
    /// GDN-2-слой.
    Gdn2(Gdn2State),
    /// Full attention слой.
    Attention(KvCache),
}

/// Состояние всей модели.
///
/// Раскладка повторяет [`crate::model::SpatialIntel`] и учитывает **итерации
/// loop-а**: `pre`/`post` исполняются по одному разу на токен, а `core` —
/// `n_iter` раз, поэтому у core-блоков по состоянию на итерацию (см. пункт 2
/// докстринга модуля: общий кэш между итерациями изменил бы логиты).
#[derive(Debug, Clone)]
pub struct ModelState {
    /// По состоянию на физический pre-блок (`0 .. core_start`).
    pub pre: Vec<LayerState>,
    /// `core[iter][block]` — состояние ядра на пару (итерация, блок).
    pub core: Vec<Vec<LayerState>>,
    /// По состоянию на физический post-блок (`core_end .. n_layers`).
    pub post: Vec<LayerState>,
    /// Число итераций, под которое выделено состояние.
    pub n_iter: usize,
    /// Позиция следующего токена (для RoPE и отчёта).
    pub pos: usize,
}

impl ModelState {
    /// Создание состояния под конфигурацию модели и `n_iter` итераций loop-а.
    ///
    /// `n_iter` должен совпадать с тем, что реально исполняется на декоде
    /// (`rec.n_iter_eval` или переопределение из CLI): на меньшее число
    /// итераций состояние не выделяется, и декод об этом паникует, а не
    /// подсовывает мусор.
    pub fn new(cfg: &ModelConfig, batch: usize, n_iter: usize, device: &Device) -> Self {
        let n_iter = n_iter.max(1);
        let pre = (0..cfg.rec.core_start)
            .map(|i| Self::layer(cfg, i, batch, device))
            .collect();
        let core = (0..n_iter)
            .map(|_| {
                (cfg.rec.core_start..cfg.rec.core_end)
                    .map(|i| Self::layer(cfg, i, batch, device))
                    .collect()
            })
            .collect();
        let post = (cfg.rec.core_end..cfg.n_layers)
            .map(|i| Self::layer(cfg, i, batch, device))
            .collect();
        Self {
            pre,
            core,
            post,
            n_iter,
            pos: 0,
        }
    }

    /// Состояние одного физического блока `index` (GDN-2 или attention).
    ///
    /// Для гибрида 3:1 KV-кэш нужен только слоям `full_attention`, остальным —
    /// GDN-2-state, размер которого **не зависит** от длины контекста (это и
    /// есть выигрыш линейного внимания).
    fn layer(cfg: &ModelConfig, index: usize, batch: usize, device: &Device) -> LayerState {
        if cfg.is_full_attention(index) {
            LayerState::Attention(KvCache::new())
        } else {
            LayerState::Gdn2(Gdn2State::zeros(&cfg.gdn, batch, device))
        }
    }

    /// Сброс к началу новой последовательности (кэши и `pos`).
    ///
    /// Нужен для нескольких сэмплов на одном промпте: состояние
    /// пересоздаётся дешёво (структуры — те же handle-ы нулевых тензоров), но
    /// честнее явно обнулить, чем полагаться на то, что вызывающий код не
    /// переиспользует объект.
    pub fn reset(&mut self, cfg: &ModelConfig, batch: usize, device: &Device) {
        *self = Self::new(cfg, batch, self.n_iter, device);
    }

    /// Суммарный объём состояния в скалярных элементах — для отчёта о памяти.
    pub fn n_elements(&self) -> usize {
        fn one(s: &LayerState) -> usize {
            match s {
                LayerState::Gdn2(g) => g.n_elements(),
                LayerState::Attention(c) => c.n_elements(),
            }
        }
        self.pre.iter().map(one).sum::<usize>()
            + self.core.iter().flatten().map(one).sum::<usize>()
            + self.post.iter().map(one).sum::<usize>()
    }
}
