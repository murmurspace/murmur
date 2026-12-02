# Итоговый план миграции Burn 0.21 → Burn 0.22.1

> **Статус:** план для параллельной работы кодеров. Код не менять до распределения пакетов.
> **Источники истины:** `rust/docs/burn-0.22-core-api.md`, `rust/docs/burn-0.22-train-api.md`
> (далее [CORE] и [TRAIN]). Все замены API — только оттуда и из реального кода репо.
> **База:** ветка `master`, коммит `e4b2de1`, рабочий каталог чист (не считая `rust/docs/`).
> **Правило параллельности:** один файл принадлежит ровно одному пакету в каждый момент
> времени. Пересечения по файлам между параллельными пакетами запрещены; там, где пакету
> нужен файл другого пакета, зависимость зафиксирована в §6.

---

## 1. Исходное состояние (проверено, зафиксировать до старта)

| Крейт | Состояние | Комментарий |
|---|---|---|
| si-core | зелёный | 14 unit + 6 integration (`tests/chunked_eq_recurrent.rs`); Burn не использует — **не трогаем** |
| si-kernels | зелёный | 6/6; cubecl 0.11.4, `#[cube]`-API идентичен в 0.11.1–0.11.4 ([TRAIN] §2.2) — **код не трогаем** |
| si-data | зелёный | Burn не использует — не трогаем |
| si-model | **НЕ компилируется, 11 ошибок** | часть ошибок — код под Burn 0.20/0.21, не только миграция (список в §9.15) |
| si-train / si-eval / si-cli | компилируются на Burn 0.21 | не собираются, пока si-model красный (зависимость от его сигнатур) |

Текущие 11 ошибок si-model (локализация для распределения по пакетам, см. §9.15):
`attention.rs:26` (f64: Eq), `attention.rs:101` (move), `dca.rs:140` (E0284),
`gdn2/conv.rs:108` (`Initializer::One`), `gdn2/mod.rs:154,251` (`.minimum`),
`loop_core.rs:103,112` (E0308), `rmsnorm.rs:50` (`Initializer::One`), `rmsnorm.rs:62`
(`.float()` на Float-тензоре), `gdn2/chunkwise.rs:172` (move `sigma`).

Дубль cubecl: сейчас в графе cubecl 0.10.0 (тянет Burn 0.21) **и** 0.11.4 (si-kernels)
(`rust/Cargo.lock:1382–1409`). После подъёма burn до 0.22.1 требование Burn становится
`^0.11.1`, наш workspace `cubecl = "0.11"` — тоже `^0.11`; резолвер оставит **одну**
версию 0.11.4. Ничего в si-kernels менять не нужно ([TRAIN] §2.3, вариант B).

---

## 2. Решения, которые надо принять ДО старта

Каждое решение блокирует соответствующий пакет; по умолчанию дана рекомендация.

| # | Решение | Варианты | Рекомендация | Кого блокирует |
|---|---|---|---|---|
| D1 | CPU-бэкенд по умолчанию в si-cli | `flex` (чистый Rust CPU, SIMD/rayon) vs `cpu` (CubeCL JIT) vs deprecated `ndarray` | **`flex`**: официальный путь CPU в 0.22, `ndarray` deprecated ([CORE] §8, [TRAIN] §1.4); фичу `cuda` оставить | P0, P8 |
| D2 | Единый cubecl | (A) переехать на `burn::cubecl`; (B) оставить workspace `cubecl = "0.11"` — резолвер сам унифицирует в 0.11.4 | **(B) сейчас** — ноль правок si-kernels; (A) отдельной задачей после зелёной сборки | P0 |
| D3 | burn-train | включать фичу `train` или нет | **Нет**: свой цикл в si-train; всё нужное (сериализация оптимизатора, клиппинг, LR-группы, checkpointing) доступно без `Learner` ([TRAIN] §6.3, §10.11–12) | P0 |
| D4 | Хранить ли `Device` в структурах | да/нет | **Да**: `Device` — `Clone + Eq + Send + Sync`, не-generic ([CORE] §1.2, [TRAIN] §7.3). `Trainer`, `SpatialPredictor`, `Batcher` держат поле `device: Device` | P3, P6, P7, P8 |
| D5 | Полное состояние AdamW в чекпоинтах | (a) сохранить `hyperparams_only` (как сейчас, checkpoint.rs:31–38); (b) поднять до полного состояния — в 0.22 `ModuleOptimizer::save/load/into_bytes` существуют ([TRAIN] §3.3, §5.5) | **(b)**: bump `CHECKPOINT_FORMAT_VERSION` 1→2, `OptimizerState.contents = "full"`, моменты пишутся в файл оптимизатора через `optim.save()`; meta остаётся JSON | P5 |
| D6 | Формат экспорта весов (`si export`) | burnpack `.bpk` (`Module::save_file`, без доп. фич) vs `.safetensors` (`SafetensorsStore`, фичи `store`+`safetensors`) | **`.safetensors`** — интероп с Python-инструментами; burnpack остаётся форматом чекпоинтов | P0, P9 |
| D7 | dtype state GDN-2 | неявный (из device settings) vs явный `(&device, DType::F32)` | **Явный F32 везде** (`ssm`, `conv_*`, decay): в 0.22 дефолтный dtype берётся из `DeviceSettings`, а не из типа бэкенда ([CORE] §2.2); требование THEORY §2 (state всегда f32) должно выполняться на любом устройстве | P2, P3 |
| D8 | MSRV | `rust-version` в `[workspace.package]` | `1.90` → **`1.95`** (MSRV burn 0.22.1, edition 2024, [CORE] §14.5). Toolchain уже `1.100` — не трогать | P0 |

---

## 3. Интерфейсный контракт si-model (фиксируется до старта, P4 — владелец)

Контракт позволяет P5–P9 писать код **параллельно** с миграцией si-model. Пока si-model
красный, downstream-пакеты правятся «под контракт», их `cargo check` открывается после
слияния P4 (см. §6).

```rust
// ── si-model (все сигнатуры теряют <B>; Backend/AutodiffBackend исчезают из кода) ──
pub struct SpatialIntel { /* embed, pre, core, post, final_norm, lm_head, vision */ }
impl SpatialIntel {
    pub fn init(cfg: &ModelConfig, device: &Device) -> Self;
    pub fn forward_logits(&self, tokens: Tensor<2, Int>,
                          images: Option<Tensor<4>>,
                          n_iter: Option<usize>, cfg: &ModelConfig) -> Tensor<3>;
}
pub struct ModelBatch { pub tokens: Tensor<2, Int>, pub images: Option<Tensor<4>>, pub n_iter: Option<usize> }

pub struct Gdn2State { pub ssm: Tensor<4>, pub conv_q: Tensor<3>, pub conv_k: Tensor<3>, pub conv_v: Tensor<3> }
impl Gdn2State { pub fn zeros(cfg: &Gdn2Config, batch: usize, device: &Device) -> Self; /* f32 всегда: (D7) */ }
pub struct KvCache    { pub k: Tensor<4>, pub v: Tensor<4>, pub len: usize }
pub struct ModelState { /* без <B>; поля — Tensor<N> */ }

// ── si-train ──
pub struct Trainer { /* device: Device (autodiff!), model, optim: ModuleOptimizer, … */ }
impl Trainer {
    pub fn new(cfg: RunConfig, device: Device) -> Result<Self>;   // debug_assert!(device.is_autodiff())
    pub fn train_step(&mut self, provider: &mut dyn BatchProvider) -> Result<StepStats>;
    pub fn evaluate(&mut self, provider: &mut dyn BatchProvider, …) -> Result<EvalStats>;
    pub fn save_checkpoint(&mut self, name: Option<&str>) -> Result<CheckpointMeta>;   // теперь и моменты AdamW (D5b)
    pub fn resume_from_latest(&mut self) -> Result<Option<CheckpointMeta>>;
}
pub trait BatchProvider { fn next_batch(&mut self) -> Result<Option<Batch>>; }   // объектно-безопасный, без <B>
pub struct Batcher { /* device: Device внутри */ }
impl Batcher { pub fn new(spec: BatchSpec, docs: Vec<Document>, seed: u64, device: Device) -> Self; }
pub struct CheckpointManager { /* без <B>, без рекордера */ }
impl CheckpointManager {
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self>;
    pub fn save(&self, ckpt: Checkpoint) -> Result<CheckpointMeta>;       // burnpack, атомарно (write_atomic жив)
    pub fn load(&self, name: &str, device: &Device, cfg_hash: Option<&str>) -> Result<(SpatialIntel, CheckpointMeta)>;
    pub fn latest(&self) -> Result<Option<CheckpointMeta>>;
}

// ── si-eval ──
pub struct SpatialPredictor<'a> { /* model: &'a SpatialIntel, cfg: &'a ModelConfig, device: Device */ }
impl Predictor for SpatialPredictor<'_> { /* forward → Tensor<3> логиты, argmax на месте */ }

// ── si-cli (backend.rs) ──
pub fn device(kind: DeviceKind) -> Result<Device>;        // без autodiff
pub fn train_device(kind: DeviceKind) -> Result<Device>;  // device(...).autodiff()
pub const BACKEND_NAME: &str;   // "flex" | "cpu" | "cuda" | "wgpu" по cfg!-фичам
```

Правила контракта:
- `Tensor<B, D>` → `Tensor<D>`; `Tensor<B, 2, Int>` → `Tensor<2, Int>`; `&B::Device` → `&Device`.
- Все `use burn::tensor::backend::Backend` / `AutodiffBackend` / `burn::module::AutodiffModule` — удалить.
- `SpatialIntel<B>: Record` where-условия в trainer.rs удалить — трейта `Record` больше нет.
- Оптимизатор: `AdamW<B, M>` → `ModuleOptimizer`; `AdamWConfig::new().init()`; шаг
  `optimizer.step(lr, model, grads)` ([CORE] §6).
- Чекпоинты: `Recorder`/`DefaultFileRecorder`/`FullPrecisionSettings` → `Module::save_file`
  / `ModuleRecord::into_bytes/from_bytes` + `ModuleOptimizer::save/load` ([CORE] §7, [TRAIN] §5).

---

## 4. Пакет 0 (последовательный, один исполнитель): манифесты

**Файлы (исключительная собственность):** `rust/Cargo.toml`, `rust/rust-toolchain.toml`,
`crates/si-model/Cargo.toml`, `crates/si-train/Cargo.toml`, `crates/si-eval/Cargo.toml`,
`crates/si-cli/Cargo.toml`. (si-core/si-kernels/si-data — не трогать.)

**Точный итоговый текст зависимостей.**

`rust/Cargo.toml` — заменить burn и rust-version, cubecl НЕ менять:

```toml
[workspace.package]
# …
rust-version = "1.95"        # было 1.90 — MSRV burn 0.22.1 (D8)

[workspace.dependencies]
# Burn 0.22.1: бэкенд больше не generic-параметр (Tensor<D>); выбор бэкенда —
# рантайм через Device. default-features = false, иначе приедет optim+autodiff
# (в 0.22 optim входит в default, [TRAIN] §1.5).
burn = { version = "0.22.1", default-features = false, features = ["std"] }
# НЕ пинить точнее "0.11" (D2-B): "^0.11" унифицируется с burn-cubecl "^0.11.1"
# в один cubecl 0.11.4. Пин "=0.11.4" дал бы вторую копию cubecl-core.
cubecl = { version = "0.11", default-features = false }
```

`crates/si-model/Cargo.toml`:

```toml
[dependencies]
si-core = { workspace = true }
burn = { workspace = true }
serde = { workspace = true }
thiserror = { workspace = true }
# safetensors УДАЛИТЬ (warning: unused dependency — см. cargo check)

[dev-dependencies]
# Тестам нужен хотя бы один бэкенд: flex — официальный CPU-путь 0.22 (D1).
burn = { workspace = true, features = ["std", "flex"] }
```

`crates/si-train/Cargo.toml`:

```toml
# optim = burn-optim + autodiff ([TRAIN] §1.4); даёт burn::optim::{AdamWConfig,
# GradientsParams, ModuleOptimizer}. Фичу hf-settings можно удалить (мертва
# после перехода на burnpack) — по решению владельца P5.
burn = { workspace = true, features = ["std", "autodiff", "optim"] }
```

`crates/si-eval/Cargo.toml`:

```toml
burn = { workspace = true }   # только тензоры, autodiff не нужен
```

`crates/si-cli/Cargo.toml`:

```toml
[dependencies]
# … (si-core, si-model, si-eval, si-train, si-data без изменений)
# autodiff — для Device::autodiff() в train; store+safetensors — для si export (D6)
burn = { workspace = true, features = ["std", "autodiff", "store", "safetensors"] }

[features]
# default — CPU без GPU: CI и dev-машины (D1).
default = ["flex"]
flex = ["burn/flex"]
cpu = ["burn/cpu"]
cuda = ["burn/cuda"]
wgpu = ["burn/wgpu"]
```

`rust/rust-toolchain.toml` — только обновить комментарий (канал `1.100` уже ≥ MSRV):

```toml
[toolchain]
# Burn 0.22.1: MSRV 1.95 (edition 2024); канал 1.100 этому удовлетворяет.
channel = "1.100"
components = ["rustfmt", "clippy"]
profile = "minimal"
```

**Что меняется:** версия burn, rust-version, фичи по крейтам, удаление `safetensors` из
si-model, `ndarray`→`flex` везде (включая dev-deps si-model), добавление `store`/`safetensors`
в si-cli, фича-секция si-cli.

**Проверка (P0):**

```bash
cd rust
cargo tree -d                      # НЕ должно быть дубля cubecl (0.10 исчез)
cargo tree -i cubecl | head        # одна версия 0.11.4: и si-kernels, и burn-cubecl
cargo check -p si-core && cargo test -p si-core        # 20 тестов, не зависит от burn
cargo check -p si-kernels && cargo test -p si-kernels # 6 тестов, cubecl не тронут
cargo check -p si-data             # зелёный
# si-model/si-train/si-eval/si-cli КРАСНЫЕ — это ожидаемо: дальше рабочие пакеты.
```

---

## 5. Рабочие пакеты (параллельные, файлы не пересекаются)

Инвентарь подтверждён свежим grep: ~130 мест `Tensor<B`, 23 `impl<B: Backend>`,
36 `B::Device`, 9 `Recorder`, 3 `Autodiff<`, 2 `Initializer::One`, 2
`.into_scalar().elem::<f32>()` (в тестах).

### 5.1 Таблица пакетов

| Пакет | Файлы (исключительно) | Что меняется | Как проверить |
|---|---|---|---|
| **P1** «si-model: слои-листья» | `si-model/src/nn/rmsnorm.rs`, `nn/mlp.rs`, `nn/dca.rs`, `nn/attention.rs` | Убрать `<B: Backend>` из структур/impl; `Param<Tensor<1>>`; `&B::Device`→`&Device`; `causal_mask` → `Tensor<2, Bool>` без B; активации → `burn::tensor::activation::*`; `Initializer::One`→`Ones` (rmsnorm.rs:50); починить готовые ошибки: `attention.rs:26` (f64 + `Eq` → убрать Eq из derive), `attention.rs:101` (clone), `dca.rs:140` (аннотация типа/ранга), `rmsnorm.rs:62` (`.float()` на Float не существует — убрать или `.cast(FloatDType::F32)`) | после слияния P1–P4: `cargo check -p si-model` — 0 ошибок в этих файлах |
| **P2** «si-model: GDN-2» | `si-model/src/nn/gdn2/{mod.rs, chunkwise.rs, recurrent.rs, conv.rs}` | То же механически + `gdn2/mod.rs:154,251` `.minimum`→`.min_pair`; `conv.rs:108` `Initializer::One`→`Ones`; `chunkwise.rs:172` move `sigma` (clone); **D7**: все создания state/decay-тензоров — `Tensor::zeros(shape, (&device, DType::F32))`; turbofish `Tensor::stack::<3>` без B; `#[cfg(test)]`-блоки НЕ трогать (их заберёт P10 после слияния) | после слияния P1–P4: `cargo check -p si-model` — 0 ошибок в gdn2, затем `cargo test -p si-model` |
| **P3** «si-model: state + vision» | `si-model/src/state.rs`, `src/vision/mod.rs` | `Gdn2State`/`KvCache`/`ModelState` без B; **D7**: явный `DType::F32` для `ssm`/`conv_*`; vision: `Conv2d`/`Param<Tensor<3>>` без B, `pixel_shuffle` — `Tensor<3>`, убрать warning про неиспользуемую `b` (vision/mod.rs:197) | после слияния P1–P4: `cargo check -p si-model` — 0 ошибок в state/vision |
| **P4** «si-model: интеграция» (кодирует сразу, сливается ПОСЛЕ P1–P3) | `si-model/src/model.rs`, `src/nn/mod.rs`, `src/lib.rs`, `src/error.rs` (только если нужны правки импортов) | `SpatialIntel` без B ([CORE] §1.5, §11.1); `ModelBatch` — не-generic; `forward_logits` по контракту §3; `Vec<TransformerBlock>` без B; doc-комментарии lib.rs (упоминания `Tensor<B,2,Int>` контракта тренера) обновить | `cargo check -p si-model` — 0 ошибок; `cargo clippy -p si-model` |
| **P5** «чекпоинты/сериализация» (по контракту §3, верифицируется после P4) | `si-train/src/checkpoint.rs` | Переписать слой целиком: `burn::record::{Recorder, Record, DefaultFileRecorder, FullPrecisionSettings}` → `Module::save_file`/`ModuleRecord::into_bytes + from_bytes` (сохранить `write_atomic` — burnpack пишет напрямую, [TRAIN] §6.3); `CheckpointManager<B>`→`CheckpointManager`; **D5b**: полное состояние AdamW — `optim.save(path)`/`load` ([TRAIN] §3.3, §5.5), `OptimizerState.contents = "full"`, `CHECKPOINT_FORMAT_VERSION = 2`; формат `.mpk`→`.bpk` (burnpack); старые чекпоинты несовместимы (продовых нет — задокументировать в мете) | `cargo check -p si-train` после слияния P6; unit-тест roundtrip save→load→`cfg_hash` |
| **P6** «si-train core» (после P4) | `si-train/src/trainer.rs`, `src/grpo.rs`, `src/data_loader.rs`, `src/lib.rs` | `Trainer<B: AutodiffBackend>`→`Trainer` + поле `device: Device` (D4); `AdamW<B, M>`→`ModuleOptimizer`, `use burn::optim::{AdamWConfig, GradientsParams}` ([CORE] §6); `backward()` на суммарном лоссе — паттерн уже корректен (один backward, retain_graph нет, [TRAIN] §4.3); `debug_assert!(device.is_autodiff())` в `Trainer::new`/`train_step` (§9.6); `clip_gradients` — оставить своим циклом ИЛИ передать `AdamWConfig::grad_clipping = Norm(...)` ([TRAIN] §3.10) — выбрать одно, не оба; `masked_cross_entropy`/`align_targets` без B; `BatchProvider`/`Batcher` без B; grpo: один backward, `detach()` для reference-веток; lib.rs — убрать `AutodiffModule` из doc/импортов | `cargo check -p si-train && cargo test -p si-train` |
| **P7** «si-eval» (после P4) | `si-eval/src/harness.rs` | `SpatialPredictor<'a, B>`→`SpatialPredictor<'a>`; `int_tensor_2d`→`Tensor<2, Int>`; `host_f32` — `into_data()` + `try_to_vec::<f32>()` (`to_vec` deprecated, [CORE] §2.7); `metrics.rs` Burn не использует — не трогать | `cargo check -p si-eval && cargo test -p si-eval` |
| **P8** «si-cli: backend + train» (backend.rs — сразу; commands/train.rs — по контракту) | `si-cli/src/backend.rs`, `src/commands/train.rs` | `backend.rs` переписать: убрать алиасы `Inner`/`Train` и `Autodiff<Inner>` ([TRAIN] §7.1–7.2), `device(kind) -> Result<Device>` через `Device::flex()/cuda(0)/wgpu(...)` по фичам, добавить `train_device()` = `.autodiff()`; фичи `flex/cpu/cuda/wgpu` (из P0); `BACKEND_NAME` по `cfg!`; в `commands/train.rs`: `Batcher::<backend::Train>`→`Batcher`, `Trainer::<backend::Train>::new(cfg, device)` → `Trainer::new(cfg, train_device)` | `cargo check -p si-cli` (после P4+P5+P6) |
| **P9** «si-cli: eval + export» (после P4+P5) | `si-cli/src/commands/eval.rs`, `src/commands/export.rs` | eval.rs: `SpatialIntel<backend::Inner>`→`SpatialIntel`, `CheckpointManager::<...>`→`CheckpointManager`; export.rs: `DefaultFileRecorder` → **D6**: `SafetensorsStore::from_file`/`save_into` + фичи `store`+`safetensors`; расширение `.mpk`→`.safetensors`, строку `precision: "fp32 (FullPrecisionSettings)"` заменить (напр. `"f32"`), manifest обновить; `main.rs`, `tokenizer.rs`, `commands/{mod,verify_math,gen_data}.rs` Burn не используют — только верифицировать компиляцию (владение на P9) | `cargo check -p si-cli` |
| **P10** «тесты и приёмка» (последовательный, после слияния P1–P9) | `#[cfg(test)]`-блоки в `si-model` (известно: `gdn2/chunkwise.rs:214`, `gdn2/recurrent.rs:141`; искать ещё grep'ом `into_scalar`); эталон `si-core/tests/chunked_eq_recurrent.rs` — НЕ менять | 1) `.into_scalar().elem::<f32>()` → `.into_scalar::<f32>()` (E0282, [CORE] §2.7); 2) создание устройства в тестах: `NdArray`→`Device::flex()` (dev-deps из P0); 3) **смысл проверок не ослаблять**: допуски `1e-4` (chunked≡recurrent, recurrent.rs:141) и `1e-5` (solve_unit_lower ≡ (I+N)^-1, chunkwise.rs:214) остаются прежними; 4) сверить состав: si-core 14+6, si-kernels 6, si-model — все прежние тесты зелёные | `cargo test -p si-model`; далее §7 |

**Пересечение P10 с файлами P1/P2 исключено временно́й развязкой:** P1/P2 кодят только
вне тестов и оставляют `#[cfg(test)]` как есть (crate до слияния P4 всё равно красный);
P10 правит тесты только после слияния P1–P4, когда файлы никем не заняты.

---

## 6. Порядок и зависимости

```text
P0 (манифесты)                              [последовательно, 1 исполнитель]
  │
  ├─ Волна B (параллельно):
  │    P1 (слои)  P2 (gdn2)  P3 (state+vision)  P4* (model/lib — кодирует сразу,
  │    P8a (backend.rs — только burn-API, si-model не нужен)   сливается последним)
  │
  ├─ P4 сливается ПОСЛЕ P1+P2+P3  ──►  cargo check -p si-model зелёный   [ворота]
  │
  ├─ Волна C (параллельно, после ворот P4):
  │    P5 (checkpoint.rs)   P6 (trainer/grpo/data_loader/lib)   P7 (si-eval)
  │    P8b (commands/train.rs)   P9 (commands/eval+export)
  │
  └─ Фаза D (последовательно, после всех):  P10 (тесты) ──► приёмка §7
```

Нельзя параллелить:
- P4 с P1–P3 по **файлам** (model.rs ссылается на все слои): P4 кодирует одновременно,
  но его merge — последний в si-model, и только он открывает `cargo check -p si-model`.
- `cargo check -p si-train`/`si-eval`/`si-cli` до ворот P4 — свойство workspace (крейт не
  соберётся без зависимости). P5–P9 пишут код под контракт §3; верификация — в волне C.
- API чекпоинтов знают двое: `CheckpointManager` (владелец P5) и его вызовы в
  `trainer.rs::save_checkpoint/resume_from_latest` (владелец P6). Сигнатуры фиксированы
  контрактом §3; менять их может только P5 с оповещением P6.

---

## 7. Критерии приёмки (все команды из `rust/`)

| Ворота | Команда | Ожидание |
|---|---|---|
| G0 | `cargo tree -d` | пусто (один cubecl 0.11.4) |
| G0 | `cargo check -p si-core && cargo test -p si-core` | зелёный; **20 тестов** (14 unit + 6 integration) |
| G0 | `cargo check -p si-kernels && cargo test -p si-kernels` | зелёный; **6 тестов** |
| G0 | `cargo check -p si-data` | зелёный |
| G1 (после P4) | `cargo check -p si-model` | 0 ошибок, 0 новых warning'ов |
| G1 | `cargo clippy -p si-model -- -D warnings` | зелёный |
| G2 (после P5–P9) | `cargo check -p si-train && cargo test -p si-train` | зелёный; roundtrip чекпоинта проходит |
| G2 | `cargo check -p si-eval && cargo test -p si-eval` | зелёный |
| G2 | `cargo check -p si-cli` (default = flex) | зелёный |
| G2 | `cargo check -p si-cli --no-default-features --features cuda` | компилируется (рантайм-прогон не требуется) |
| G3 (после P10) | `cargo test --workspace` | все прежние тесты зелёные, ни один не удалён и не ослаблен |
| G3 | `cargo clippy --workspace --all-targets -- -D warnings` | зелёный |
| G3 | `cargo build --release -p si-cli && ./target/release/si verify-math` | chunked ≡ recurrent по f64-эталону si-core; допуски прежние (1e-4/1e-5), сверка на flex (D1) |
| G3 | smoke: короткий train-run → `save_checkpoint` → `resume_from_latest` | resume поднимает **моменты AdamW** (D5b), мета `contents: "full"`, лог «моменты перезапущены» удалён |

---

## 8. Сводка по команде

- **Последовательные:** P0 → merge P4 → P10.
- **Параллельные волны:** {P1, P2, P3, P4-кодирование, P8a} → {P5, P6, P7, P8b, P9}.
- Максимум одновременно занятых кодеров: 5 (волна B), 5 (волна C).
- Ветки `mig/burn22/<package>`, слияние в порядке §6, после каждого слияния — ворота §7.

---

## 9. Риски и что делать

1. **Ранг Tensor.** `Tensor<B, D>`→`Tensor<D>`; `D2` выводится из длины массива в
   `reshape([a,b,c])`; `squeeze_dim::<N>` **паникует в рантайме**, если ось не длины 1
   ([CORE] §12). Митигация: турбофиши `.unsqueeze_dim::<4>(x)`, `.flatten::<2>(0,2)`,
   `Tensor::stack::<3>(...)`; после слияния — `cargo test` ловит паники.
2. **`Embedding::forward` строго `Tensor<2, Int>` → `Tensor<3>`** ([CORE] §5.2). Наши
   входы `[B, S]` — ок; если где-то `[B, S, 1]` — `squeeze_dim::<2>(2)` перед вызовом.
   `Tensor::arange` — только `Tensor<1, Int>`; float-arange → `arange(...).float()`.
3. **`#[module(skip)]`.** Авто-skip незнакомых конкретных типов **убран** — поле, не
   являющееся Module/константой (`usize`, `f64`, `bool`, `String`, `Option<usize>`,
   `Vec<f32>` — константы и распознаются), даёт ошибку компиляции ([CORE] §4.1). Каждое
   поле структур с `#[derive(Module)]` проверить: `Param<...>`/под-Module — ок; голый
   `Tensor<N>` вне `Param` — `#[module(skip)]` (требует `Debug + Clone + Send`). P1–P4.
4. **`Initializer::Ones`**, не `One` (rmsnorm.rs:50, gdn2/conv.rs:108).
   `DropoutConfig::new(p).init()` — **без device** ([CORE] §5.5); на не-autodiff
   устройстве Dropout — no-op (тестам эквивалентности путей это не мешает).
5. **Активации только свободными функциями**: `.softmax/.log_softmax/.sigmoid/.relu/
   .silu/.gelu` методов больше нет → `use burn::tensor::activation; activation::softmax(x, d)`
   и т.д. ([CORE] §2.6). `.exp()/.log()/.tanh()` остались методами.
6. **`require_grad` паникует вне autodiff-устройства**, `backward()` паникует на
   untracked-тензоре ([CORE] §3). Митигация: единственная точка создания train-устройства
   — `si_cli::backend::train_device()`; `debug_assert!(device.is_autodiff())` на входе
   `Trainer::new`/`train_step` (P6); eval-пути никогда не зовут autodiff.
7. **`retain_graph` отсутствует** — граф потребляется одним `backward()` ([CORE] §3).
   Паттерн trainer.rs (сумма микро-батч-лоссов → один backward) корректен и обязателен;
   GRPO: два backward по общим активациям запрещены — reference/reward-ветки через
   `.detach()`, отдельные forward (P6).
8. **`float()/int()/cast`-ловушки**: `.float()` существует только у Int/Bool ([CORE] §9);
   `x.cast(DType::I32)` из Float **компилируется, но паникует в рантайме** (kind остаётся
   Float) — для смены kind использовать `.int()`/`.float()` или `IntDType/FloatDType`.
   Типовой фикс rmsnorm.rs:62 — просто удалить `.float()`.
9. **Dtype state**: дефолтный dtype теперь из `DeviceSettings` ([CORE] §2.2) — без
   явного `(&device, DType::F32)` state GDN-2 может стать bf16 на bf16-устройстве,
   что нарушает THEORY §2. Решение D7 обязательно для P2/P3.
10. **Чекпоинты**: `.mpk` (MessagePack) больше не читается — формат burnpack `.bpk`
    ([TRAIN] §5.1). Продовых чекпоинтов нет; `CHECKPOINT_FORMAT_VERSION` → 2 (D5b).
    Атомарность остаётся нашей: `ModuleRecord::into_bytes` + `write_atomic` + `from_bytes`.
11. **Resume и `ParamId`**: состояние `ModuleOptimizer` привязано к `ParamId`
    ([TRAIN] §10.6). Resume корректен только при загрузке модели через
    `load_record/load_file` из той же пары файлов; пересоздание модели + копирование
    тензоров даст новые `ParamId` и потерю моментов. P5/P6: загрузка модели в
    `resume_from_latest` — только через менеджер чекпоинтов.
12. **Ранг оптимизаторного состояния ≤ 8** (`dispatch_rank!` паникует, [TRAIN] §3.1):
    наши веса — ранг ≤ 4, запас есть; ограничение записать в doc `si-train`.
13. **Численный дрейф flex vs ndarray** ([TRAIN] §10.10): другой CPU-путь ⇒ другие
    младшие биты. Допуски тестов (1e-4, 1e-5) НЕ подкручивать молча; если тест падает
    только на flex — эскалация владельцу задачи (допуск меняется явно с обоснованием,
    либо фикс в вычислениях). `verify-math` прогнать на flex (G3).
14. **Default-фичи burn**: `optim` теперь в default ⇒ держать `default-features = false`
    везде (P0). `Device::default()` не использовать — только `Device::flex()` и т.п.
    ([TRAIN] §1.5, §1.7).
15. **Готовые 11 ошибок si-model** (код под 0.20/0.21, не миграция) распределяются по
    владельцам файлов: P1 — attention.rs:26 (убрать `Eq`), attention.rs:101 (clone),
    dca.rs:140 (аннотация), rmsnorm.rs:50,62; P2 — gdn2/mod.rs:154,251
    (`.minimum`→`.min_pair`), conv.rs:108, chunkwise.rs:172 (clone `sigma`). В ревью не
    смешивать их с ошибками 0.22.
16. **`.into_scalar().elem::<f32>()` → `.into_scalar::<f32>()`** — 2 места в тестах
    (chunkwise.rs:214, recurrent.rs:141; разрыв по строкам — grep по `into_scalar`),
    владелец P10.
17. **Отрицательные проверки (не должно остаться в коде после миграции)**: методы
    `.softmax/.sigmoid/...`, `AutodiffModule`, `burn::record::*`, `Initializer::One`,
    `Tensor<B, ...>`, `AdamW<B, M>`, `burn::nn::optim::*`, `burn::tensor::backend::*`
    ([CORE] §13) — см. DoD §10.3.

---

## 10. DoD (definition of done) миграции

1. Все ворота G0–G3 §7 зелёные, `cargo tree -d` пуст.
2. Ни один тест не удалён; допуски `1e-4`/`1e-5` и состав тестов неизменны.
3. `grep -rn 'Tensor<B\|B::Device\|AutodiffBackend\|AutodiffModule\|burn::record\|Initializer::One\b' crates/` — пусто.
4. Чекпоинт-смоук (G3): resume с моментами AdamW, формат v2, экспорт `.safetensors`.
5. [CORE]/[TRAIN] остаются источником истины; расхождения, найденные в ходе работы,
   фиксируются в них, а не в коде молча.
