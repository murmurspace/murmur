# Burn 0.22.1 — API-справочник для миграции (optim / autodiff / store / fusion / train)

> **Статус документа.** Это снятый с исходников справочник, а не план миграции.
> Автор ничего не менял в коде крейтов (`si-*`) и в `rust/Cargo.toml`.
>
> **Источник истины — распакованные tarball'ы crates.io.** Каждое утверждение ниже
> подкреплено `путь:строка` в распакованном исходнике и, где полезно, короткой цитатой
> сигнатуры. Где ответа нет в исходниках — написано **«не найдено»**.
>
> Если утверждение нельзя проверить `grep`'ом по tarball'у — оно не попало в документ.

## 0. Как воспроизвести источники

```bash
mkdir -p /tmp/burn022 && cd /tmp/burn022
for c in burn burn-core burn-tensor burn-backend burn-dispatch burn-ir burn-std \
         burn-nn burn-optim burn-autodiff burn-store burn-fusion burn-train \
         burn-cpu burn-cuda burn-cubecl burn-flex burn-ndarray burn-derive burn-pack burn-linalg burn-dataset burn-wgpu; do
  curl -sL -H 'User-Agent: si' -o $c.crate https://static.crates.io/crates/$c/$c-0.22.1.crate
  tar xzf $c.crate
done

# для диффа «было/стало»
mkdir -p /tmp/burn021 && cd /tmp/burn021
for c in burn burn-core burn-tensor burn-nn burn-optim burn-autodiff burn-store burn-fusion burn-train burn-backend; do
  curl -sL -H 'User-Agent: si' -o $c.crate https://static.crates.io/crates/$c/$c-0.21.0.crate
  tar xzf $c.crate
done

# cubecl: сравнение 0.11.1 (минимальная версия из Cargo.toml burn) и 0.11.4 (резолвится сейчас)
mkdir -p /tmp/cubeclsub && cd /tmp/cubeclsub
for c in cubecl cubecl-core cubecl-macros; do
  for v in 0.11.1 0.11.4; do
    curl -sL -H 'User-Agent: si' -o $c-$v.crate https://static.crates.io/crates/$c/$c-$v.crate
    mkdir -p $c-$v && tar xzf $c-$v.crate -C $c-$v --strip-components=1
  done
done
```

**Соглашение о путях в этом документе:**
`burn-optim-0.22.1/src/optim/base.rs:16` — путь относительно `/tmp/burn022`.
`burn-optim-0.21.0/...` — путь относительно `/tmp/burn021`.
`cubecl-core-0.11.4/...` — путь относительно `/tmp/cubeclsub`.

Дополнительно используются `rust/Cargo.lock` (пин Burn 0.21.0, строки 507–530) и
`rust/crates/*/Cargo.toml`; ссылки на код проекта — от корня `rust/`.

---

## 1. Фичи Cargo.toml: что включать, чтобы получить autodiff / train / CPU / CUDA / fusion

### 1.1 Главный структурный факт 0.22: бэкенда в типах больше нет

`Tensor` в 0.22 перестал быть generic по бэкенду — остались ранг и «вид» (`Float`/`Int`/`Bool`):

```
burn-tensor-0.22.1/src/tensor/api/base.rs:76
pub struct Tensor<const D: usize, K = Float> where K: Basic {
    pub(crate) primitive: BridgeTensor,
    _kind: PhantomData<K>,
}
```

Бэкенд выбирается **в рантайме через `Device`**:

```
burn-tensor-0.22.1/src/device.rs:97
pub struct Device { blob: device_opaque::Opaque }

burn-tensor-0.22.1/src/device.rs:39-40 (doc)
/// Autodiff support is configured on the device rather than through a separate type parameter.
/// Tensors inherit that context when created and can later change it independently.
```

Для сравнения, в 0.21: `burn-tensor-0.21.0/src/tensor/api/base.rs:76`
`pub struct Tensor<B, const D: usize, K = Float>`.

Следствия, которые важнее всех остальных пунктов документа:

| Что было (0.21) | Что стало (0.22.1) | Доказательство |
|---|---|---|
| `Module<B: Backend>` c `type Record: Record<B>` | `Module` **без параметров**, `into_record() -> ModuleRecord` | `burn-core-0.21.0/src/module/base.rs:84` vs `burn-core-0.22.1/src/module/base.rs:162`, `:498` |
| `AutodiffModule<B>` | трейта **больше нет** | `burn-core-0.21.0/src/module/base.rs:416`; в 0.22 `grep -rn AutodiffModule burn-core-0.22.1/src burn-tensor-0.22.1/src burn-backend-0.22.1/src` → пусто |
| `burn::record::Record` + `#[derive(Record)]` | `burn::store` + `ModuleRecord` (derive `Record` отсутствует) | см. §5 |
| `AdamW<B, M>` / `OptimizerAdaptor<O, M, B>` | один неgeneric-тип `ModuleOptimizer` | см. §3 |

### 1.2 Рецепты для `rust/Cargo.toml`

**Базовый слой (workspace, без бэкенда):**

```toml
[workspace.dependencies]
# ВАЖНО: в 0.22 `optim` входит в default → он тянет autodiff.
# Если default-features = false, автодифф и оптимизатор надо включать явно.
burn = { version = "0.22.1", default-features = false, features = ["std"] }
```

Почему так: `burn-0.22.1/Cargo.toml:83-93`

```toml
default = ["std", "optim", "burn-core/default", "burn-train?/default", "burn-nn/default",
           "burn-linalg?/default", "burn-optim?/default", "burn-signal?/default", "burn-vision?/default"]
```

а `optim` **подразумевает** `autodiff` — `burn-0.22.1/Cargo.toml:139-142`:

```toml
optim = ["burn-optim", "autodiff"]
```

**Что нужно какому нашему крейту (предложение):**

```toml
# si-model: только тензоры/модули, автодифф ни к чему
burn = { workspace = true, features = ["std"] }

# si-train: autodiff + оптимизаторы (AdamW / GradientsParams / ModuleOptimizer)
burn = { workspace = true, features = ["std", "autodiff", "optim"] }

# si-eval / si-cli: как si-model; бэкенд выбирается фичами самого бинарного крейта
burn = { workspace = true, features = ["std"] }

# чекпоинты в burnpack: НИЧЕГО дополнительно не нужно (см. §5.1)
# импорт/экспорт safetensors: features = ["store", "safetensors"]
# PyTorch: features = ["store", "pytorch"]
```

**Бэкенды — только в бинарнике (`si-cli`), по одному на фичу:**

```toml
[features]
default = ["flex"]                 # CI и dev-машины без GPU
flex    = ["burn/flex"]            # чистый Rust CPU (рекомендуемый CPU-путь в 0.22)
cpu     = ["burn/cpu"]             # CPU через CubeCL (JIT-ядра)
cuda    = ["burn/cuda"]            # GPU NVIDIA
wgpu    = ["burn/wgpu"]            # переносимый GPU
fusion  = ["burn/fusion"]          # отдельно, если нужен fusion на не-CubeCL бэкенде
```

Обоснование выбора `flex` вместо `ndarray` — см. §1.4 и §10.10.

### 1.3 Полный список фич `burn` 0.22.1 (51 штука)

`burn-0.22.1/Cargo.toml:50-240` (в скобках — строка объявления):

```
accelerate(51) apple-amx(52) audio(53) autodiff(54) autotune(58) autotune-checks(62)
blas-netlib(63) capture(64) cpu(69) cubecl(75) cuda(76) dataset(82) default(83) doc(94)
extension(108) flex(109) fusion(115) ir(122) linalg(123) metal(124) metrics(131)
ndarray(132) network(136) openblas(137) openblas-system(138) optim(139) persistence(143)
pytorch(147) rayon(151) remote(152) remote-server(157) remote-websocket(162) rl(167)
rocm(171) safetensors(177) signal(181) simd(182) sqlite(183) sqlite-bundled(184) std(185)
store(193) tch(194) template(200) tracing(201) train(210) tui(215) vision(216) vulkan(220)
webgpu(227) wgpu(234) x86-v4(240)
```

Полный список фич `burn-core` 0.22.1 (41 штука), `burn-core-0.22.1/Cargo.toml:49-193`:

```
accelerate(50) apple-amx(51) audio(52) autodiff(53) autotune(54) autotune-checks(61)
blas-netlib(68) capture(69) cpu(70) cuda(74) dataset(78) default(79) doc(89) extension(99)
extension-tests(105) flex(111) fusion(112) ir(120) metal(121) ndarray(126) network(127)
openblas(128) openblas-system(129) persistence(130) rayon(138) remote(139) remote-server(140)
remote-websocket(141) rocm(142) simd(146) sqlite(147) sqlite-bundled(148) std(149) tch(164)
template(165) tracing(169) vision(178) vulkan(179) webgpu(184) wgpu(189) x86-v4(193)
```

Обратите внимание: `burn-core` 0.22.1 **не имеет** фич `optim`, `train`, `store`,
`safetensors`, `pytorch` — они живут в мета-крейте `burn` и в `burn-store`.
Фичи `burn-core` — подмножество про тензоры/бэкенды/датасеты.

### 1.4 Что конкретно тянет каждая ключевая фича

| Фича | Определение (ссылка) | Что реально подключается |
|---|---|---|
| `std` | `burn-0.22.1/Cargo.toml:185-192` | `burn-core/std`, `burn-store?/std`, `burn-nn/std`, `burn-optim?/std`; без неё — `no_std`+alloc везде |
| `autodiff` | `burn-0.22.1/Cargo.toml:54-57`; `burn-core-0.22.1/Cargo.toml:53` | `burn-core/autodiff` → `burn-tensor/autodiff` → `burn-dispatch/autodiff` → `burn-autodiff`. Даёт `Autodiff<B, C>`, `Device::autodiff()`, `Tensor::backward/grad`, `Tensor::require_grad` |
| `optim` | `burn-0.22.1/Cargo.toml:139-142` | `burn-optim` **и** `autodiff`. Даёт `burn::optim::*`, `burn::lr_scheduler::*`, `burn::grad_clipping::*` |
| `train` | `burn-0.22.1/Cargo.toml:210-214` | `burn-train` + `optim` + `dataset`. Даёт `burn::train::{Learner, SupervisedTraining, TrainStep, InferenceStep, metric, checkpoint, renderer}` |
| `dataset` | `burn-0.22.1/Cargo.toml:82`; `burn-core-0.22.1/Cargo.toml:78` | `burn-dataset` (батчеры, `DataLoader`, `Dataset`). Нужен и для `train` |
| `cpu` | `burn-0.22.1/Cargo.toml:69-74`; `burn-core-0.22.1/Cargo.toml:70-73` | `burn-tensor/cpu` + `dep:burn-cpu`. `burn-cpu` по умолчанию (`burn-cpu-0.22.1/Cargo.toml:50-57`) = `std` + **`fusion`** + **`autotune`** + `cubecl/cpu`. Даёт `Device::cpu()` (`burn-tensor-0.22.1/src/device.rs:336`) |
| `cuda` | `burn-0.22.1/Cargo.toml:76-81`; `burn-core-0.22.1/Cargo.toml:74-77` | `burn-tensor/cuda` + `dep:burn-cuda`; `burn-cuda` тянет `cubecl` с фичей `cuda` (`burn-cuda-0.22.1/Cargo.toml:89-92`). Даёт `Device::cuda(index)` (`device.rs:346`) |
| `fusion` | `burn-0.22.1/Cargo.toml:115-121`; `burn-core-0.22.1/Cargo.toml:112-119` | `burn-core/fusion` (`dep:burn-fusion`) + `burn-tensor/fusion` + fusion у включённых CubeCL-бэкендов. **Для `cpu`/`cuda` fusion уже включён по умолчанию** — отдельная фича нужна, только если хочется fusion на не-CubeCL бэкенде либо гарантия независимо от default-фич бэкенда |
| `flex` | `burn-0.22.1/Cargo.toml:109-114` | `burn-tensor/flex` → `burn-dispatch/flex` → `burn-flex`. `burn-flex` default = `["std","simd","rayon"]` (секция `[features]` в `burn-flex-0.22.1/Cargo.toml`). Даёт `Device::flex()` (`burn-tensor-0.22.1/src/device.rs:364`) |
| `ndarray` | `burn-0.22.1/Cargo.toml:132-135` | `burn-tensor/ndarray` → `burn-ndarray`. **Deprecated**: `burn-tensor-0.22.1/src/device.rs:370-373` — `#[deprecated(since = "0.22.0", note = "burn-ndarray is deprecated … Use \`Device::flex()\` …")]`; `burn-0.22.1/src/lib.rs:134` — «`ndarray`: Makes available the NdArray backend (deprecated - use `flex` instead)» |
| `store` | `burn-0.22.1/Cargo.toml:193` | `dep:burn-store` → `burn::store` начинает ре-экспортировать snapshot-инструменты (`burn-0.22.1/src/lib.rs:233-237`) |
| `safetensors` | `burn-0.22.1/Cargo.toml:177-180` | `store` + `burn-store/safetensors` |
| `cubecl` | `burn-0.22.1/Cargo.toml:75` | `dep:cubecl` → `burn::cubecl` (`burn-0.22.1/src/lib.rs:303-307`). Ключ к тому, чтобы ядра писались на **той же** версии cubecl, что и бэкенд (§2) |

### 1.5 Дефолтные фичи

* `burn`: `["std", "optim", "burn-core/default", "burn-train?/default", "burn-nn/default", "burn-linalg?/default", "burn-optim?/default", "burn-signal?/default", "burn-vision?/default"]` (`burn-0.22.1/Cargo.toml:83-93`).
  **Бэкенда в default нет** — `burn-0.22.1/src/lib.rs:105-106`: «Default features include `std`
  and `optim` (and therefore `autodiff`), but no execution backend.»;
  `burn-tensor-0.22.1/src/device.rs:52-54`: «Default Cargo features do not enable an execution
  backend… there is no implicit CPU fallback.» ⇒ `Device::default()` без бэкенд-фичи **паникует** (`device.rs:59`).
* `burn-core`: `["std", "burn-std/default", "burn-dataset?/default", "burn-tensor/default", "burn-cpu?/default", "burn-cuda?/default", "burn-rocm?/default", "burn-wgpu?/default"]` (`burn-core-0.22.1/Cargo.toml:79-88`).
* `burn-tensor`: `["std", "burn-dispatch/default"]` (`burn-tensor-0.22.1/Cargo.toml:80-83`).
* `burn-optim`: `["std", "burn-core/default"]` (`burn-optim-0.22.1/Cargo.toml:50-53`).
* `burn-store`: `["std", "pytorch", "safetensors", "memmap"]` (`burn-store-0.22.1/Cargo.toml:44-49`) — если `burn` собран с `store`, по умолчанию приезжает ещё и PyTorch-ридер (`pytorch-reader`).
* `burn-train`: `["sys-metrics", "tui"]` (`burn-train-0.22.1/Cargo.toml:45-48`) — тяжёлые `ratatui`, `nvml-wrapper`, `sysinfo`, `systemstat`.

### 1.6 BLAS: нужен или нет

* BLAS-фичи верхнего уровня — `burn-0.22.1/Cargo.toml:51,63,137,138` →
  `burn-core/blas-netlib` (`burn-core-0.22.1/Cargo.toml:68`) → `burn-tensor/blas-netlib`
  (`burn-tensor-0.22.1/Cargo.toml:57`) → `burn-dispatch/blas-netlib`. И только в `burn-dispatch`
  они попадают в **ndarray**: `burn-dispatch-0.22.1/Cargo.toml:51`
  `blas-netlib = ["burn-ndarray?/blas-netlib"]`; `:46` `accelerate = ["burn-ndarray?/blas-accelerate"]`;
  `:87` `openblas = ["burn-ndarray?/blas-openblas"]`; `:88` `openblas-system = ["burn-ndarray?/blas-openblas-system"]`.
* `burn-ndarray` умеет BLAS (`blas-accelerate/blas-netlib/blas-openblas/blas-openblas-system`
  в его `[features]`), но его **default** = `["std", "simd", "multi-threads"]`, т.е. **без BLAS**.
* `burn-flex` BLAS-фич **не имеет** вовсе: `apple-amx`, `critical-section`, `default`, `doc`,
  `fft`, `rayon`, `simd`, `std`, `tracing`, `x86-v4` (`burn-flex-0.22.1/Cargo.toml`, `[features]`);
  `apple-amx` = `gemm/experimental-apple-amx`.

**Ответ:** BLAS **не нужен** ни для `flex`, ни для `ndarray` (по умолчанию), ни для `cpu`/`cuda`.
BLAS — оптимизация только ndarray-пути, который в 0.22 объявлен deprecated.

### 1.7 Что рекомендовать по факту

1. CI / безгпушный прогон: `features = ["flex"]` (`Device::flex()`), **не** `ndarray`.
2. GPU: `features = ["cuda"]` (`Device::cuda(0)`); fusion уже включён дефолтом `burn-cuda`,
   но для явности держать `"cuda", "fusion"`.
3. `Device::default()` в коде **не** использовать: с несколькими бэкендами он выбирает первый
   по приоритету (`device.rs:56-57`: CUDA, Metal, ROCm, Vulkan, WebGPU, wgpu, CPU, LibTorch, Flex,
   Remote, NdArray), а с нулём бэкендов паникует.

---

## 2. Версия CubeCL и совместимость `#[cube]` API

### 2.1 Точная версия

**Задача формулировалась как «посмотри cubecl в Cargo.toml burn-core». В burn-core 0.22.1
зависимости на `cubecl` нет вообще.** Есть `burn-core-0.22.1/Cargo.toml:246-249`:

```toml
[dependencies.burn-cubecl]
version = "0.22.1"
optional = true
default-features = false
```

(плюс опциональные `burn-cpu` `:241`, `burn-cuda` `:251`, `burn-rocm`, `burn-wgpu`).
`grep -n "dependencies.cubecl" burn-core-0.22.1/Cargo.toml` → пусто.

Поэтому версия смотрится на уровень ниже — везде **одно и то же требование**:

| Файл | Строки | Требование |
|---|---|---|
| `burn-cubecl-0.22.1/Cargo.toml` | 154-157 | `cubecl = { version = "0.11.1", features = ["stdlib"], default-features = false }` |
| `burn-cpu-0.22.1/Cargo.toml` | 91-94 | `cubecl = { version = "0.11.1", features = ["cpu"], default-features = false }` |
| `burn-cuda-0.22.1/Cargo.toml` | 89-92 | `cubecl = { version = "0.11.1", features = ["cuda"], default-features = false }` |
| `burn-backend-0.22.1/Cargo.toml` | 99-102 | `cubecl = { version = "0.11.1", optional, default-features = false }` |
| `burn-std-0.22.1/Cargo.toml` | 81-84 | `cubecl-common = { version = "0.11.1", features = ["serde"] }` |
| `burn-0.22.1/Cargo.toml` | 317-320 | `cubecl = { version = "0.11.1", optional, default-features = false }` (для `burn::cubecl`) |
| `burn-cubecl-0.22.1/Cargo.toml` | 207-210 | dev: `cubecl = { version = "0.11.1", features = ["test-runtime"] }` |

`version = "0.11.1"` — caret-требование `>=0.11.1, <0.12.0`. Фактический максимум стабильной
ветки сейчас — **0.11.4** (crates.io `max_stable_version = 0.11.4`; список 0.11.x:
`0.11.0, 0.11.1, 0.11.2, 0.11.3, 0.11.4`).

⇒ **Cargo разрешит cubecl 0.11.4**, что подтверждается текущим `rust/Cargo.lock:1399-1409`
(`cubecl 0.11.4` там уже есть — но пока как зависимость `si-kernels`, а не Burn).

### 2.2 Совпадает ли API `#[cube]` у 0.11.1 и 0.11.4 — ДА, исходники идентичны

Прямая проверка диффом распакованных tarball'ов:

```bash
diff -rq /tmp/cubecl/v0.11.1/src /tmp/cubecl/v0.11.4/src                        # фасад cubecl
diff -rq /tmp/cubeclsub/cubecl-core-0.11.1/src /tmp/cubeclsub/cubecl-core-0.11.4/src
```

* фасад `cubecl`: различаются **только** `Cargo.toml`, `Cargo.lock`, `.cargo_vcs_info.json`;
  весь `src/` идентичен (дифф по `/src` — пустой);
* `cubecl-core`: `src/` **полностью идентичен** (пустой вывод);
* `cubecl-macros`: различаются ровно два файла — `src/generate/assign.rs` и `src/generate/autotune.rs`.
  Обе правки внутренние для генератора:
  * `assign.rs`, функция `where_clause` — добавлено ограничение
    `+ IntoExpand<Expand = ExpandType>`; комментарий в патче: «Preserve CubeType's equality
    explicitly: RuntimeAssign's IntoExpand supertrait can otherwise shadow it when resolving
    init_mut's result»;
  * `autotune.rs` — инициализация полей структуры переписана на shorthand `#name` вместо
    `#name: #name`; комментарий: «where clippy's `redundant_field_names` reports it».
  ⇒ **пользовательский синтаксис `#[cube]`/`#[cube(launch)]` не меняется.**

Публичный prelude тоже идентичен: `diff cubecl-core-0.11.1/src/prelude.rs cubecl-core-0.11.4/src/prelude.rs`
→ пусто. Содержимое (`cubecl-core-0.11.4/src/prelude.rs:1-26`):

```rust
pub use crate::{CubeLaunch, CubeType, RuntimeArg, codegen::{…}, comment, comptime, comptime_type,
    compute::{KernelBuilder, KernelLauncher}, cube, derive_cube_comptime, frontend::*,
    pod::CubeElement, terminate};
… pub use cubecl_macros::*;
```

Всё, что использует `si-kernels`, на месте в 0.11.4:

| Используется в `si-kernels` | Где живёт в cubecl 0.11.4 | Строка |
|---|---|---|
| `use cubecl::prelude::*` (`rust/crates/si-kernels/src/cuda/mod.rs:26`) | фасад ре-экспортит `cubecl_core::*` (`cubecl-0.11.4/src/lib.rs:21`), prelude — `cubecl_core::prelude` | `cubecl-core-0.11.4/src/prelude.rs:1` |
| `#[cube(launch)]` (`cuda/mod.rs:38,88,133,164`) | `pub use cubecl_macros::*` в prelude | `cubecl-core-0.11.4/src/prelude.rs:25` |
| `&Array<F>` / `&mut Array<F>` (`cuda/mod.rs:40-46`) | `pub struct Array<E>` | `cubecl-core-0.11.4/src/frontend/container/array/base.rs:22` |
| `ABSOLUTE_POS_X/Y/Z` (`cuda/mod.rs:49-51`) | `frontend/topology.rs` | `:279`, `:287`, `:295` |
| `terminate!()` (`cuda/mod.rs:53`) | `terminate` в prelude (`crate::terminate`) | `cubecl-core-0.11.4/src/prelude.rs:9` |
| `F: Float`, `F::exp`, `F::new` | `pub trait Float` | `cubecl-core-0.11.4/src/frontend/element/float.rs:19` |
| `u32`-скаляры как аргументы | без изменений (тот же `Array`/скалярный путь) | — |

**Вывод:** `#[cube]`-ядра `si-kernels`, написанные под cubecl 0.11.x, **не потребуют правок**
при 0.11.4 — и тем более при переходе Burn 0.21 (cubecl 0.10) → 0.22.1 (cubecl 0.11.x),
поскольку наш крейт уже на 0.11.

### 2.3 Нужен ли свой пиновый cubecl в `[workspace.dependencies]`

Факты:

1. Сейчас в репозитории **две** версии cubecl в одном графе:
   `rust/Cargo.lock:1382-1396` — `cubecl 0.10.0` (его тянут 10 крейтов Burn 0.21;
   `burn-backend-0.21.0/Cargo.toml:94-97`: `cubecl = { version = "0.10.0", … }`) и
   `rust/Cargo.lock:1399-1409` — `cubecl 0.11.4` (наш `si-kernels`, строка 5372).
   То есть **сегодня наши `#[cube]`-ядра и Burn-0.21-бэкенд собраны на РАЗНЫХ cubecl**.
2. После перехода на 0.22.1 требование Burn становится `^0.11.1`, а наше `cubecl = "0.11"`
   (`rust/Cargo.toml`, `[workspace.dependencies]`) — тоже `^0.11`. Cargo их унифицирует в один
   `cubecl 0.11.4`, и дубль исчезает сам.

Рекомендация (по убыванию надёжности):

* **Вариант A (лучший):** убрать прямую зависимость на `cubecl` из `si-kernels` и брать
  `burn::cubecl` (фича `burn` = `"cubecl"`, `burn-0.22.1/Cargo.toml:75`,
  ре-экспорт `burn-0.22.1/src/lib.rs:303-307`). Тогда «одна версия cubecl» гарантирована типом
  зависимости, а не резолвером. `burn-cubecl` тоже ре-экспортит cubecl —
  `burn-cubecl-0.22.1/src/lib.rs:51`: `pub use cubecl;`.
* **Вариант B:** оставить `cubecl = { version = "0.11", default-features = false }` в workspace
  (как сейчас). После миграции это тот же 0.11.4, что и у Burn.
* **Вариант C (не делать):** пинить `cubecl = "=0.11.4"`. Если Burn поднимет требование до
  `0.11.5`, точный пин даст **вторую копию** `cubecl-core` — а значит несовместимые типы
  `Array`/`Device` между нашими ядрами и Burn. Для alpha-зависимости правильнее зеркалить
  требование Burn (`"0.11.1"`), а не фиксировать патч.

Отдельно: `si-kernels` фича `cuda = ["dep:cubecl"]` включает зависимость, но не cubecl-рантайм
(`default-features = false`). Для реального запуска ядер нужен cubecl с фичей `cuda`
(`cubecl-0.11.4/Cargo.toml:43-44`: `cpu = ["cubecl-cpu"]`, `cuda = ["cubecl-cuda"]`).
Это же даст Burn при `burn` с `features = ["cuda"]` (`burn-cuda-0.22.1/Cargo.toml:89-92`).

---

## 3. burn-optim 0.22.1

### 3.1 Оптимизатор перестал быть generic по модулю и бэкенду

`OptimizerAdaptor<O, M, B>` **удалён**: `grep -rn "OptimizerAdaptor" burn-optim-0.22.1/src` → пусто.

В 0.21 он был — `burn-optim-0.21.0/src/optim/simple/adaptor.rs:20`:

```rust
pub struct OptimizerAdaptor<O, M, B>
where O: SimpleOptimizer<B::InnerBackend>, M: AutodiffModule<B>, B: AutodiffBackend
{ optim: O, records: HashMap<ParamId, AdaptorRecord<O, B>>, module: PhantomData<M>, grad_clipping: Option<GradientClipping> }
```

В 0.22 есть один неgeneric-тип — `ModuleOptimizer`:

```
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:59
pub struct ModuleOptimizer { optimizers: Vec<OptimizerGroup>, param_context: HashMap<ParamId, OptimizationContext> }

burn-optim-0.22.1/src/optim/module/module_optimizer.rs:48-53 (doc)
/// It is non-generic over the module and optimizer: any `O: Optimizer` is type-erased behind a
/// dynamic optimizer, and per-parameter states are kept as type-erased states keyed by `ParamId`.
/// Build one with `optimizer.into()` or `OptimizerConfig::init()`.
```

Внутри — `dyn DynOptimizer` (`module/base.rs:133`), `DynState` (`:48`) и `dispatch_rank!`
(`:87-129`), который по рантайм-рангу `D` (0..=8) раскрывается в `const D: usize`.
Ранг > 8 → `panic!("Unsupported tensor rank for optimizer state: {other}")` (`module/base.rs:126`).

### 3.2 Трейт `Optimizer` — теперь per-tensor, а не per-module

```
burn-optim-0.22.1/src/optim/module/base.rs:16
pub trait Optimizer: Send + Sync + Clone + 'static {
    type State<const D: usize>: Clone + RecordState;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>);

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D>;
}
```

`step` — **не** `&mut self`; состояния передаются/возвращаются значениями; `Tensor<D>` без бэкенда.
Это другой трейт, чем `Optimizer<M, B>` в 0.21 — `burn-optim-0.21.0/src/optim/base.rs:67-87`:

```rust
pub trait Optimizer<M, B>: Send + Clone where M: AutodiffModule<B>, B: AutodiffBackend {
    type Record: Record<B>;
    fn step(&mut self, lr: LearningRate, module: M, grads: GradientsParams) -> M;
    fn step_multi(&mut self, lr: LearningRate, module: M, grads: MultiGradientsParams) -> M;
    fn to_record(&self) -> Self::Record;
    fn load_record(self, record: Self::Record) -> Self;
}
```

### 3.3 `ModuleOptimizer::step` — точная сигнатура «step(learning_rate, module, grads)»

```
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:163-170
pub fn step<M: Module>(&mut self, lr_module: impl Into<ModuleLearningRate>, module: M, grads: GradientsParams) -> M

burn-optim-0.22.1/src/optim/module/module_optimizer.rs:173-180
pub fn step_multi<M: Module>(&mut self, lr_module: impl Into<ModuleLearningRate>, module: M, grads: MultiGradientsParams) -> M
```

`&mut self` остался (нужно накопление состояния по `ParamId`). `lr` больше не «просто f64»
в подписи, а `impl Into<ModuleLearningRate>`; `LearningRate = f64`
(`burn-optim-0.22.1/src/lib.rs:47`) и `impl From<LearningRate> for ModuleLearningRate` есть
(`lr_scheduler/module_lr_scheduler.rs:23-32`), поэтому `optimizer.step(3e-4, model, grads)`
компилируется.

Прочие методы `ModuleOptimizer`:

| Метод | Строка |
|---|---|
| `has_gradient_clipping(&self) -> bool` | `module_optimizer.rs:83` |
| `grad_clipping(&self) -> Option<&GradientClipping>` | `:89` |
| `with_grad_clipping(self, GradientClipping) -> Self` | `:107` |
| `with_group<O: DynOptimizer + 'static>(self, ParamGroup, O, Option<GradientClipping>) -> Self` | `:141-158` |
| `to_record(&self) -> OptimizerRecord` | `:199` |
| `load_record(self, OptimizerRecord) -> Self` | `:247` |
| `into_bytes(&self) -> Result<Bytes, RecordError>` | `:309` |
| `from_bytes(self, Bytes) -> Result<Self, RecordError>` | `:314` |
| `save<P: AsRef<Path>>(&self, P) -> Result<(), RecordError>` | `:320` |
| `load<P: AsRef<Path>>(self, P) -> Result<Self, RecordError>` | `:326` |

**Важное новое свойство (закрывает наше ограничение из `si-train`):** состояние оптимизатора
теперь сериализуется — `OptimizerRecord` + `into_bytes/save` + derive `RecordState`
(`burn-derive-0.22.1/src/lib.rs:105`). В `si-train/src/checkpoint.rs:31-38` зафиксировано
«AdamW из Burn 0.20 не реализует Record: его моменты m/v не сериализуются» — **в 0.22 это
неверно**, см. §5.5.

### 3.4 `SgdConfig`

```
burn-optim-0.22.1/src/optim/sgd.rs:16
#[derive(Config, Debug)]
pub struct SgdConfig {
    weight_decay: Option<WeightDecayConfig>,
    momentum: Option<MomentumConfig>,
    gradient_clipping: Option<GradientClippingConfig>,
}
burn-optim-0.22.1/src/optim/sgd.rs:48   pub fn build(&self) -> Sgd
burn-optim-0.22.1/src/optim/sgd.rs:56   pub fn init(&self) -> ModuleOptimizer
```

Поля приватные; доступ через `Config` derive (`SgdConfig::new()`, `.with_momentum(…)`,
`.with_weight_decay(…)`, `.with_gradient_clipping(…)`). Обратите внимание на разные имена:
у `SgdConfig` поле `gradient_clipping` (`:22`), у `AdamWConfig` — `grad_clipping` (`adamw.rs:41`).

`Optimizer for Sgd` — `sgd.rs:65-101`; `type State<const D: usize> = SgdState<D>` (`:66`);
`fn step<const D: usize>(&self, lr, tensor: Tensor<D>, mut grad: Tensor<D>, state) -> (Tensor<D>, Option<SgdState<D>>)` (`:68-74`).

### 3.5 `AdamConfig`

```
burn-optim-0.22.1/src/optim/adam.rs:22    pub struct AdamConfig { … }
burn-optim-0.22.1/src/optim/adam.rs:47    pub struct Adam { … }
burn-optim-0.22.1/src/optim/adam.rs:54    pub struct AdamState<const D: usize>
burn-optim-0.22.1/src/optim/adam.rs:100   pub fn build(&self) -> Adam
burn-optim-0.22.1/src/optim/adam.rs:117   pub fn init(&self) -> ModuleOptimizer
```

### 3.6 `AdamWConfig`

```
burn-optim-0.22.1/src/optim/adamw.rs:17
#[derive(Config, Debug)]
pub struct AdamWConfig {
    #[config(default = 0.9)]   beta_1: f32,
    #[config(default = 0.999)] beta_2: f32,
    #[config(default = 1e-5)]  epsilon: f32,
    #[config(default = 1e-4)]  weight_decay: f32,
    #[config(default = false)] cautious_weight_decay: bool,
    #[config(default = false)] amsgrad: bool,
    grad_clipping: Option<GradientClippingConfig>,
}
```

```
burn-optim-0.22.1/src/optim/adamw.rs:53    pub struct AdamW { momentum: AdaptiveMomentumW, weight_decay: f32, cautious_weight_decay: bool }
burn-optim-0.22.1/src/optim/adamw.rs:61    pub struct AdamWState<const D: usize> { pub momentum: AdaptiveMomentumState<D> }
burn-optim-0.22.1/src/optim/adamw.rs:122   pub fn build(&self) -> AdamW
burn-optim-0.22.1/src/optim/adamw.rs:140   pub fn init(&self) -> ModuleOptimizer
burn-optim-0.22.1/src/optim/adamw.rs:70-80 fn step<const D: usize>(&self, lr, tensor: Tensor<D>, grad: Tensor<D>, state: Option<AdamWState<D>>) -> (Tensor<D>, Option<AdamWState<D>>)
```

Поля конфига в 0.21 были **те же** (включая `cautious_weight_decay` — `burn-optim-0.21.0/src/optim/adamw.rs:35`
и `amsgrad` — `:39`). Меняется только тип результата `init`:

```rust
// 0.21, burn-optim-0.21.0/src/optim/adamw.rs:135
pub fn init<B: AutodiffBackend, M: AutodiffModule<B>>(&self) -> OptimizerAdaptor<AdamW, M, B>

// 0.22.1, burn-optim-0.22.1/src/optim/adamw.rs:140
pub fn init(&self) -> ModuleOptimizer
```

### 3.7 `GradientsParams`, `Gradients`, `MultiGradientsParams`

```
burn-optim-0.22.1/src/optim/grads.rs:14
#[derive(Default, Debug)]
pub struct GradientsParams { container: TensorContainer<ParamId> }

burn-optim-0.22.1/src/optim/grads.rs:28   pub fn from_grads<M: Module>(grads: Gradients, module: &M) -> Self
burn-optim-0.22.1/src/optim/grads.rs:34   pub fn from_module<M: Module>(grads: &mut Gradients, module: &M) -> Self
burn-optim-0.22.1/src/optim/grads.rs:42   pub fn from_params<M: Module>(grads: &mut Gradients, module: &M, params: &[ParamId]) -> Self
burn-optim-0.22.1/src/optim/grads.rs:56   pub fn get<const D: usize>(&self, id: ParamId) -> Option<Tensor<D>>
burn-optim-0.22.1/src/optim/grads.rs:61   pub fn remove<const D: usize>(&mut self, id: ParamId) -> Option<Tensor<D>>
burn-optim-0.22.1/src/optim/grads.rs:70   pub fn register<const D: usize>(&mut self, id: ParamId, value: Tensor<D>)
burn-optim-0.22.1/src/optim/grads.rs:86   pub fn to_device<M: Module>(mut self, device: &Device, module: &M) -> Self
```

`from_grads` **сохранил сигнатуру** (потребляет `Gradients`, требует `&module`) — одна из
немногих «прямых» совместимостей 0.21→0.22.

`Gradients` ре-экспортится как `burn::tensor::Gradients`
(`burn-train-0.22.1/src/learner/train_val.rs:2`: `use burn_core::{module::Module, tensor::Gradients};`),
определён в `burn-autodiff-0.22.1/src/grads.rs:45`:

```rust
pub struct Gradients { container: TensorContainer<GradID>, on_register: Option<OnRegisterHook> }
```

`MultiGradientsParams`:

```
burn-optim-0.22.1/src/optim/base.rs:11
#[derive(Default)]
pub struct MultiGradientsParams { pub grads: Vec<(GradientsParams, Device)> }

burn-optim-0.22.1/src/optim/base.rs:22   pub fn remove<const D: usize>(&mut self, id: ParamId) -> Option<(Tensor<D>, Device)>
burn-optim-0.22.1/src/optim/base.rs:38   fn select<const D: usize>(&mut self, id: ParamId) -> Option<(Tensor<D>, Device, usize)>
```

### 3.8 `grads_accumulate`

**Не найдено.** `grep -rn "grads_accumulate" burn-optim-0.22.1 burn-core-0.22.1 burn-train-0.22.1`
→ пусто; в 0.21 такого имени тоже нет (проверено `grep` по `/tmp/burn021`).

Реально существует `GradientsAccumulator<M>`:

```
burn-optim-0.22.1/src/optim/grad_accum.rs:11   pub struct GradientsAccumulator<M> { grads: GradientsParams, phantom: PhantomData<M> }
burn-optim-0.22.1/src/optim/grad_accum.rs:24   pub fn new() -> Self
burn-optim-0.22.1/src/optim/grad_accum.rs:34   pub fn accumulate(&mut self, module: &M, grads: GradientsParams) where M: Module
burn-optim-0.22.1/src/optim/grad_accum.rs:43   pub fn grads(&mut self) -> GradientsParams   // swap + возврат
```

Плюс `impl<M> Default for GradientsAccumulator<M>` (`:16-20`).

Для `si-train` это **не обязательно**: сейчас accumulation делается как `loss / accum`
и суммирование лоссов до одного `backward()`
(`rust/crates/si-train/src/trainer.rs:384-401`) — эквивалентно и дешевле по памяти графа.
Если понадобятся независимые backward'ы на микро-батч — `accumulate` складывает по `ParamId`.

### 3.9 `LearningRate` и `lr_scheduler`

```
burn-optim-0.22.1/src/lib.rs:47    pub type LearningRate = f64;
burn-optim-0.22.1/src/lib.rs:40-41 #[cfg(feature = "std")] pub mod lr_scheduler;
```

```
burn-optim-0.22.1/src/lr_scheduler/base.rs:36
pub trait LrScheduler: LrSchedulerClone + Send + Sync {
    fn step(&mut self) -> LearningRate;
    fn to_record(&self) -> LrSchedulerRecord;
    fn load_record(&mut self, record: LrSchedulerRecord);
}
```

Сравните с 0.21 (`burn-optim-0.21.0/src/lr_scheduler/base.rs:10-20`), где трейт был generic по
бэкенду: `type Record<B: Backend>: Record<B>` и `fn to_record<B: Backend>(&self) -> Self::Record<B>`.
В 0.22 состояние планировщика — `LrSchedulerRecord` из скаляров
(`base.rs:112-114`: `pub struct LrSchedulerRecord { scalars: BTreeMap<String, Scalar> }`), без бэкенда.

Варианты (enum) — `burn-optim-0.22.1/src/lr_scheduler/base.rs:227-244`:

```rust
#[derive(Config, Debug)]
pub enum LrSchedulerConfig {
    Constant(LearningRate),
    Linear(LinearLrSchedulerConfig),
    Cosine(CosineAnnealingLrSchedulerConfig),
    Exponential(ExponentialLrSchedulerConfig),
    Noam(NoamLrSchedulerConfig),
    Step(StepLrSchedulerConfig),
    Composed(ComposedLrSchedulerConfig),
    Sequential(SequentialLrSchedulerConfig),
}
```

**«Linspace» не найдено** ни в 0.22.1, ни в 0.21 (`grep -rn "linspace\|Linspace" burn-optim-0.22.1/src`
и `/tmp/burn021/burn-optim-0.21.0/src` → пусто). Ближайшее — `LinearLrSchedulerConfig`
(линейный отжиг `initial_lr → final_lr` за N шагов), он же исторический «linspace»-планировщик.

| Планировщик | Конфиг | `init` | Возвращает |
|---|---|---|---|
| Noam | `lr_scheduler/noam.rs:12` | `:60` | `Result<ModuleLrScheduler, String>` |
| Linear | `lr_scheduler/linear.rs:16` | `:54` | `Result<ModuleLrScheduler, String>` |
| Exponential | `lr_scheduler/exponential.rs:15` | `:48` | `Result<ModuleLrScheduler, String>` |

**Изменение типа `init`:** в 0.21 `NoamLrSchedulerConfig::init` возвращал `Result<NoamLrScheduler, String>`
(`burn-optim-0.21.0/src/lr_scheduler/noam.rs:40`), в 0.22 — `Result<ModuleLrScheduler, String>`
(`noam.rs:60`, реализация `self.build().map(|s| s.into())`). `ModuleLrScheduler` умеет
per-parameter группы LR:

```
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:78   pub struct ModuleLrScheduler { groups: Vec<LrSchedulerGroup> }
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:121  pub fn new<S: LrScheduler + 'static>(scheduler: S) -> Self
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:131  pub fn step(&mut self) -> ModuleLearningRate
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:149  pub fn to_record(&self) -> LrSchedulerRecord
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:160  pub fn load_record(mut self, LrSchedulerRecord) -> Self

burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:19   pub struct ModuleLearningRate { groups: Vec<LrGroup> }
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:23   impl From<LearningRate> for ModuleLearningRate
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:36   pub fn lr_from_param(&self, id: ParamId, path: Option<&str>) -> LearningRate
burn-optim-0.22.1/src/lr_scheduler/module_lr_scheduler.rs:45   pub fn base(&self) -> LearningRate
```

### 3.10 Градиентный клиппинг переехал в оптимизатор

```
burn-optim-0.22.1/src/grad_clipping/base.rs:10
#[derive(Config, Debug)]
pub enum GradientClippingConfig { Value(f32), Norm(f32) }

burn-optim-0.22.1/src/grad_clipping/base.rs:24   pub fn init(&self) -> GradientClipping
burn-optim-0.22.1/src/grad_clipping/base.rs:36   pub enum GradientClipping { Value(f32), Norm(f32) }
burn-optim-0.22.1/src/grad_clipping/base.rs:54   pub fn clip_gradient<const D: usize>(&self, grad: Tensor<D>) -> Tensor<D>
```

`clip_by_value`/`clip_by_norm` — приватные (`:61`, `:70`), но `clip_by_norm` считает норму в F32
независимо от dtype градиента (`:73-77`) — важно для bf16-обучения.
Наш `si-train/src/trainer.rs:791-807` реализует `clip_gradients` вручную с комментарием
«нет API `GradientsParams.clip_by_norm` в Burn 0.20». В 0.22 можно либо оставить свой
per-tensor цикл, либо передать `GradientClippingConfig::Norm(x)` в конфиг оптимизатора
(`AdamWConfig::grad_clipping` — `adamw.rs:41`); применяется в `ModuleOptimizer` через
`OptimizerGroup::grad_clipping` (`module_optimizer.rs:30`, `:34-36`) и `OptimizationContext` (`:41-46`).

---

## 4. burn-autodiff 0.22.1

### 4.1 `Autodiff<B, C>` — тип остался, но из пользовательского кода ушёл

```
burn-autodiff-0.22.1/src/backend.rs:24
#[derive(Clone, Copy, Debug, Default)]
pub struct Autodiff<B, C = NoCheckpointing> {
    _b: PhantomData<B>,
    _checkpoint_strategy: PhantomData<C>,
}

burn-autodiff-0.22.1/src/backend.rs:29-31
impl<B: BackendTypes, C: CheckpointStrategy> BackendTypes for Autodiff<B, C> {
    type Device = B::Device;
    type FloatTensorPrimitive = AutodiffTensor<B>;
```

Сигнатура типа **та же**, что в 0.21, но `Autodiff` теперь декоратор **внутри dispatch**,
а не параметр в типе `Tensor`:

```
burn-autodiff-0.22.1/src/lib.rs:12-20 (doc)
/// Most applications do not name this type. Enable the `autodiff` feature of `burn` (also
/// enabled by `train`) and turn autodiff on for a device:
/// let device = Device::wgpu(Default::default()).autodiff();
/// let x = Tensor::<2>::ones([2, 2], &device).require_grad();
/// let grads = (x.clone() * 3.0).sum().backward();
/// let x_grad = x.grad(&grads).unwrap();
```

`type Device = B::Device` (`backend.rs:30`) — autodiff **не меняет тип устройства**; именно
поэтому одно и то же `Device` годится и для train, и для eval. В 0.21 это же свойство
описывалось в `rust/crates/si-cli/src/backend.rs:13-14` («`Autodiff<B>` в Burn сохраняет `Device`
внутреннего бэкенда») — оно осталось верным, но выражать его типами больше не нужно.

### 4.2 `Device::autodiff()` и `gradient_checkpointing()`

```
burn-tensor-0.22.1/src/device.rs:506   pub fn autodiff(self) -> Self          // #[must_use], идемпотентно
burn-tensor-0.22.1/src/device.rs:540   pub fn gradient_checkpointing(self) -> Self
burn-tensor-0.22.1/src/device.rs:574   pub fn without_autodiff(self) -> Self
burn-tensor-0.22.1/src/device.rs:515   pub fn gradient_checkpointing_strategy(&self) -> Option<GradientCheckpointingStrategy>
```

Поведение (доккомментарии `device.rs:485-511`):
* `.autodiff()` на устройстве, где autodiff уже включён, возвращает его без изменений и
  сохраняет стратегию чекпоинтинга; повторный вызов **не** даёт производных второго порядка
  (поддерживается только первый);
* `gradient_checkpointing()` **паникует**, если autodiff не включён (`:555-557`:
  `panic!("Gradient checkpointing requires autodiff; use Device::autodiff().gradient_checkpointing()")`).

Стратегии чекпоинтинга как типа-параметра больше нет в пользовательском API:

```
burn-autodiff-0.22.1/src/checkpoint/strategy.rs:14  pub trait CheckpointStrategy: Clone+Copy+Debug+Default+Send+Sync+'static
burn-autodiff-0.22.1/src/checkpoint/strategy.rs:38  pub struct NoCheckpointing {}
burn-autodiff-0.22.1/src/checkpoint/strategy.rs:63  pub struct BalancedCheckpointing {}
```

Выбор — только через устройство:

```
burn-dispatch-0.22.1/src/device.rs:201
pub enum GradientCheckpointingStrategy { Balanced, #[default] Disabled }
```

(`device.rs:204-206`: `Disabled` — «Disable gradient checkpointing while retaining autodiff tracking».)
Публичный путь: `burn::tensor::GradientCheckpointingStrategy`
(`burn-tensor-0.22.1/src/lib.rs:89-90`, только с фичей `autodiff`).

### 4.3 `require_grad`, `backward`, `grad`

```
burn-tensor-0.22.1/src/tensor/api/float.rs:348    pub fn require_grad(self) -> Self          // #[must_use]
burn-tensor-0.22.1/src/tensor/api/float.rs:357    pub fn is_require_grad(&self) -> bool
burn-tensor-0.22.1/src/tensor/api/float.rs:373    pub fn set_require_grad(self, require_grad: bool) -> Self
burn-tensor-0.22.1/src/tensor/api/autodiff.rs:74  pub fn backward(&self) -> Gradients
burn-tensor-0.22.1/src/tensor/api/autodiff.rs:88  pub fn grad(&self, grads: &Gradients) -> Option<Tensor<D>>
burn-tensor-0.22.1/src/tensor/api/autodiff.rs:96  pub fn grad_remove(&self, grads: &mut Gradients) -> Option<Tensor<D>>
burn-tensor-0.22.1/src/tensor/api/autodiff.rs:106 pub fn grad_replace(&self, grads: &mut Gradients, grad: Tensor<D>)
```

Контракт `backward` (`autodiff.rs:50-80`, doc):
* требует, чтобы тензор был **tracked** (`assert!(self.is_tracked(), …)` — `:75-78`);
* `retain_graph` **не поддерживается** (`:58-62`: «Burn does not support retaining the graph for
  another backward… Combine losses that share intermediates into one loss before calling backward»);
* `require_grad` тоже паникует вне autodiff и на не-leaf тензоре (`float.rs:342-345`).

Для `si-train` это прямо релевантно: `trainer.rs` уже складывает микро-батчи в **один** лосс и
делает один `backward()` (`rust/crates/si-train/src/trainer.rs:384-404`) — это единственный
поддерживаемый паттерн и в 0.22.

### 4.4 `module.valid()` и `AutodiffModule`

`AutodiffModule` **удалён**: `grep -rn AutodiffModule burn-core-0.22.1/src burn-tensor-0.22.1/src
burn-backend-0.22.1/src` → пусто. В 0.22:

* `Module` не имеет параметра бэкенда (`burn-core-0.22.1/src/module/base.rs:162`);
* `valid()` остался:

```
burn-core-0.22.1/src/module/base.rs:395   fn valid(&self) -> Self;
burn-core-0.22.1/src/module/base.rs:377   fn train(self) -> Self;
burn-core-0.22.1/src/module/base.rs:267   fn no_grad(self) -> Self;
```

`valid()` переводит модуль в режим инференса; в 0.22 есть тесты
`valid_is_idempotent` (`burn-core-0.22.1/src/module/base.rs:846`) и
`valid_on_a_plain_device_keeps_tensors_plain_and_disables_flags` (`:857`).
`burn-train` использует это же: `LearningResult.model` — «The model with the learned weights,
converted to validation mode» (`burn-train-0.22.1/src/learner/train_val.rs:127-132`).

**Как взять градиенты модуля в 0.22** (единственный способ):

```rust
let loss = model.forward(x);              // x создан на device.autodiff()
let grads = GradientsParams::from_grads(loss.backward(), &model);
model = optim.step(lr, model, grads);
```

(`burn-optim-0.22.1/src/lib.rs:10-14` — ровно этот пример в доккомментарии крейта.)

### 4.5 `Backend::Device`

Трейт `BackendTypes` сохранил `type Device: DeviceOps`
(`burn-backend-0.22.1/src/backend/base.rs:23`); `AutodiffBackend: Backend` — `type InnerBackend`,
`type Gradients` (`base.rs:373-378`). Но у **всех** бэкендов `Device` теперь один и тот же
конкретный тип:

```
burn-cubecl-0.22.1/src/backend.rs:97   type Device = CubeDevice;   // pub use cubecl::Device as CubeDevice (lib.rs:68)
burn-tensor-0.22.1/src/device.rs:97    pub struct Device { … }
```

Практический вывод: писать `<B as Backend>::Device` больше не нужно — нужно
`burn::tensor::Device`. Тип `Device` — `Clone + Default + PartialEq + Eq`, `Send + Sync`:

```
burn-tensor-0.22.1/src/device.rs:110   impl Clone for Device
burn-tensor-0.22.1/src/device.rs:116   impl Default for Device
burn-tensor-0.22.1/src/device.rs:122   impl core::fmt::Debug for Device
burn-tensor-0.22.1/src/device.rs:130   impl PartialEq for Device
burn-tensor-0.22.1/src/device.rs:150   impl Eq for Device
burn-tensor-0.22.1/src/device.rs:104-108  burn_std::obfuscate!(type: DispatchDevice, module: device_opaque, derives: [Send, Sync]);
```

---

## 5. Чекпоинты: `burn::record` → `burn::store` + `ModuleRecord`

### 5.1 `Module::save_file` / `load_file` — ЖИВЫ, но пишут burnpack, а не `.mpk`

```
burn-core-0.22.1/src/module/base.rs:498   fn into_record(self) -> crate::store::ModuleRecord
burn-core-0.22.1/src/module/base.rs:515   fn into_record_group(self, group: ParamGroup) -> crate::store::ModuleRecord
burn-core-0.22.1/src/module/base.rs:527   fn try_load_record(self, record: ModuleRecord) -> Result<Self, RecordError>
burn-core-0.22.1/src/module/base.rs:542   fn load_record(self, record: ModuleRecord) -> Self          // паникует на ошибке
burn-core-0.22.1/src/module/base.rs:555   fn save_file<P: AsRef<std::path::Path>>(self, path: P) -> Result<(), crate::store::RecordError>
burn-core-0.22.1/src/module/base.rs:569   fn load_file<P: AsRef<std::path::Path>>(self, path: P) -> Self
burn-core-0.22.1/src/module/base.rs:582   fn try_load_file<P: AsRef<Path>>(self, path: P) -> Result<Self, RecordError>
```

Всё это под `#[cfg(feature = "std")]` (`:554`, `:568`, `:581`). Отличие от 0.21: там это были
generic-функции с рекордером в аргументах — `burn-core-0.21.0/src/module/base.rs:184` (`save_file<FR, PB>`)
и `:207` (`load_file<FR, PB>`).

**`Recorder` больше нет вообще.** Проверка: `grep -rn "Recorder\|PrecisionSettings" burn-store-0.22.1/src`
→ пусто. В 0.22.1 **не существует**: `Recorder`, `DefaultFileRecorder`, `NamedMpkFileRecorder`,
`NamedMpkGzFileRecorder`, `BinFileRecorder`, `PrettyJsonFileRecorder`, `SafetensorsFileRecorder`,
`FullPrecisionSettings`, `HalfPrecisionSettings`, `DoublePrecisionSettings`, `#[derive(Record)]`.
Всё это было в 0.21: `burn-core-0.21.0/src/record/file.rs:18,22,28,34,40,46,52`,
`burn-core-0.21.0/src/record/settings.rs:17,21,25`, `burn-core-0.21.0/src/record/recorder.rs:18`.

`burn::record` как модуль **отсутствует**: в `burn-0.22.1/src/lib.rs` нет `pub mod record`
(единственное упоминание слова — в доке строки 230); в `burn-core-0.22.1/src/` нет каталога `record`.

### 5.2 `ModuleRecord` — минимальная, неgeneric-система записей

```
burn-core-0.22.1/src/store/mod.rs:1-13 (doc)
/// Minimal, non-generic record system for saving and loading module parameters… serializes them
/// with the [burnpack](burn_pack) format. It is produced and applied through the Module trait itself.
/// The richer snapshot/import tooling (filtering, key remapping, PyTorch/SafeTensors adapters,
/// cross-framework stores) lives in the `burn-store` crate.

burn-core-0.22.1/src/store/mod.rs:84    pub struct ModuleRecord { … }
burn-core-0.22.1/src/store/mod.rs:116   pub fn len(&self) -> usize
burn-core-0.22.1/src/store/mod.rs:121   pub fn is_empty(&self) -> bool
burn-core-0.22.1/src/store/mod.rs:126   pub fn with_dtype_policy(mut self, policy: DTypePolicy) -> Self
burn-core-0.22.1/src/store/mod.rs:134   pub fn cast_to_module_dtype(self) -> Self
burn-core-0.22.1/src/store/mod.rs:143   pub fn allow_partial(mut self, allow: bool) -> Self
burn-core-0.22.1/src/store/mod.rs:155   pub fn allow_unused(mut self, allow: bool) -> Self
burn-core-0.22.1/src/store/mod.rs:161   pub fn validate(mut self, validate: bool) -> Self
burn-core-0.22.1/src/store/mod.rs:167   pub fn into_bytes(self) -> Result<Bytes, RecordError>
burn-core-0.22.1/src/store/mod.rs:172   pub fn from_bytes(bytes: Bytes) -> Result<Self, RecordError>
burn-core-0.22.1/src/store/mod.rs:178   pub fn save<P: AsRef<std::path::Path>>(self, path: P) -> Result<(), RecordError>
burn-core-0.22.1/src/store/mod.rs:185   pub fn load<P: AsRef<std::path::Path>>(path: P) -> Result<Self, RecordError>

burn-core-0.22.1/src/store/mod.rs:28    pub enum DTypePolicy { #[default] FromRecord, CastToModule }
burn-core-0.22.1/src/store/mod.rs:40    pub enum RecordError { Io(String), Validation(String) }
```

`RecordError` реализует `Display`/`Error` (`:48-58`) — это `Result`-API, а не паника.
Трейта `Record<B>` (с ассоциированным `Item<S: PrecisionSettings>`) в 0.22 нет.

### 5.3 Точные пути импортов в 0.22

| Нужно | Импорт в 0.22.1 | Где определено |
|---|---|---|
| `ModuleRecord` | `burn::store::ModuleRecord` | `burn-0.22.1/src/lib.rs:233-237` (`pub mod store { pub use burn_core::store::*; … }`) + `burn-core-0.22.1/src/store/mod.rs:84` |
| `RecordError` | `burn::store::RecordError` | `burn-core-0.22.1/src/store/mod.rs:40` |
| `DTypePolicy` | `burn::store::DTypePolicy` | `burn-core-0.22.1/src/store/mod.rs:28` |
| `save/load` модели | методы `Module` (`save_file`/`load_file`/`into_record`/`load_record`) | `burn-core-0.22.1/src/module/base.rs:498-591` |
| `SafetensorsStore`, `BurnpackStore`, `PytorchStore` | `burn::store::*` (нужна фича `store`) | `burn-0.22.1/src/lib.rs:235-236` → `burn-store-0.22.1/src/lib.rs:101-111` |
| `ModuleSnapshot` / `ModuleStore` | `burn::store::{ModuleSnapshot, ModuleStore}` | `burn-store-0.22.1/src/lib.rs:101`; `:51`, `:194` |

### 5.4 `burn-store` 0.22.1: snapshot-API вместо рекордеров

```
burn-store-0.22.1/src/lib.rs:101   pub use traits::{ModuleSnapshot, ModuleStore};

burn-store-0.22.1/src/traits.rs:51    pub trait ModuleSnapshot: Module { … }
burn-store-0.22.1/src/traits.rs:67    fn collect(…)
burn-store-0.22.1/src/traits.rs:119   fn apply(…)
burn-store-0.22.1/src/traits.rs:166   fn save_into<P>(&self, store: &mut P) -> Result<(), P::Error>
burn-store-0.22.1/src/traits.rs:181   fn load_from<P>(&mut self, store: &mut P) -> Result<ApplyResult, P::Error>

burn-store-0.22.1/src/traits.rs:194   pub trait ModuleStore { … }
burn-store-0.22.1/src/traits.rs:217   fn collect_from<M: ModuleSnapshot>(&mut self, module: &M) -> Result<(), Self::Error>
burn-store-0.22.1/src/traits.rs:239   fn apply_to<M: ModuleSnapshot>(&mut self, module: &mut M) -> Result<ApplyResult, Self::Error>
burn-store-0.22.1/src/traits.rs:275   fn get_tensor(&mut self, name: &str) -> Result<Option<&PackTensor>, Self::Error>
burn-store-0.22.1/src/traits.rs:324   fn keys(&mut self) -> Result<Vec<String>, Self::Error>
```

Хранилища (вместо рекордеров):

```
burn-store-0.22.1/src/safetensors/store.rs:125   pub fn from_file(path: impl Into<PathBuf>) -> Self
burn-store-0.22.1/src/safetensors/store.rs:146   pub fn from_bytes(bytes: Option<Vec<u8>>) -> Self
burn-store-0.22.1/src/safetensors/store.rs:193   pub fn with_regex<S: AsRef<str>>(mut self, pattern: S) -> Self
burn-store-0.22.1/src/safetensors/store.rs:316   pub fn with_key_remapping(…)
burn-store-0.22.1/src/safetensors/store.rs:376   pub fn validate(mut self, validate: bool) -> Self
burn-store-0.22.1/src/safetensors/store.rs:386   pub fn allow_partial(mut self, allow: bool) -> Self
burn-store-0.22.1/src/safetensors/store.rs:515   pub fn with_from_adapter(mut self, adapter: impl ModuleAdapter + 'static) -> Self
burn-store-0.22.1/src/safetensors/store.rs:525   pub fn with_to_adapter(mut self, adapter: impl ModuleAdapter + 'static) -> Self

burn-store-0.22.1/src/burnpack.rs:90    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> Self
burn-store-0.22.1/src/burnpack.rs:189   pub fn allow_partial(mut self, allow: bool) -> Self
burn-store-0.22.1/src/burnpack.rs:201   pub fn validate(mut self, validate: bool) -> Self
burn-store-0.22.1/src/burnpack.rs:244   pub fn with_from_adapter(…)
burn-store-0.22.1/src/burnpack.rs:250   pub fn with_to_adapter(…)
```

Half/full precision вместо `HalfPrecisionSettings`/`FullPrecisionSettings` — **адаптеры**:

```
burn-store-0.22.1/src/lib.rs:93-96
pub use adapter::{BurnToPyTorchAdapter, ChainAdapter, FloatCastAdapter, HalfPrecisionAdapter,
                  IdentityAdapter, ModuleAdapter, ModuleContext, PyTorchToBurnAdapter};
burn-store-0.22.1/src/adapter.rs:296   pub struct HalfPrecisionAdapter { … }
```

То есть точность теперь не «настройка сериализации», а преобразование тензоров
(`with_to_adapter(HalfPrecisionAdapter::new())`).

**Практический вывод для нашего репозитория.** `si-train/src/checkpoint.rs:44`
(`use burn::record::{DefaultFileRecorder, FullPrecisionSettings, Record, Recorder};`) и `:206`
(`recorder: DefaultFileRecorder<FullPrecisionSettings>`) — слой переписывается целиком. Варианты:

1. **Проще всего:** burnpack + `ModuleRecord` — `model.save_file(path)` / `model.load_file(path)`
   (`burn-core-0.22.1/src/module/base.rs:555,569`), **без фичи `store`** (это часть burn-core;
   `burn-pack` — не опциональная зависимость, `burn-core-0.22.1/Cargo.toml:280-282`).
2. Нужен `.safetensors` для интеропа — `burn` с `features = ["store","safetensors"]`,
   `SafetensorsStore` + `ModuleSnapshot::save_into/load_from`.
3. Нужен PyTorch-чекпоинт SigLIP-2 — `features = ["store","pytorch"]`, `PytorchStore`
   (`burn-store-0.22.1/src/lib.rs:108-111`).

### 5.5 Состояние оптимизатора теперь сериализуемо

Это прямо снимает ограничение из `si-train/src/checkpoint.rs:31-38`.

```
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:199   pub fn to_record(&self) -> OptimizerRecord
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:247   pub fn load_record(mut self, record: OptimizerRecord) -> Self
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:309   pub fn into_bytes(&self) -> Result<Bytes, RecordError>
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:314   pub fn from_bytes(self, bytes: Bytes) -> Result<Self, RecordError>
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:320   pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), RecordError>
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:326   pub fn load<P: AsRef<Path>>(self, path: P) -> Result<Self, RecordError>
```

Состояние per-parameter раскладывается через `RecordState` (`burn-derive-0.22.1/src/lib.rs:105`)
в именованные тензоры/скаляры; ранг пишется под зарезервированным ключом `__rank`
(`module_optimizer.rs:24`: `const RANK_KEY: &str = "__rank";`, с предупреждением в доке `:20-23`,
что пользовательское состояние не должно иметь скалярного поля `__rank`).
Сквозной тест «сохранил → загрузил → следующий шаг совпадает» — `burn-optim-0.22.1/src/optim/mod.rs:50-90`
(`assert_optimizer_resume`).

Аналогично `ModuleLrScheduler::to_record/load_record` (`lr_scheduler/module_lr_scheduler.rs:149,160`)
и `LrSchedulerRecord::save/load` (`lr_scheduler/base.rs:202,209`).

---

## 6. burn-train 0.22.1 — и почему нам он не нужен

### 6.1 `TrainStep` / `InferenceStep` — уже без `B`, и `ValidStep` не существует

```
burn-train-0.22.1/src/learner/train_val.rs:47
pub trait TrainStep {
    type Input: Send + 'static;
    type Output: ItemLazy + 'static;
    fn step(&self, item: Self::Input) -> TrainOutput<Self::Output>;            // :61
    fn optimize(self, optim: &mut ModuleOptimizer, lr_module: ModuleLearningRate,
                grads: GradientsParams) -> Self where Self: Module + Sized;    // :73-83
    fn optimize_multi(self, optim: &mut ModuleOptimizer, lr_module: ModuleLearningRate,
                      grads: MultiGradientsParams) -> Self where Self: Module + Sized; // :95-105
}

burn-train-0.22.1/src/learner/train_val.rs:109
pub trait InferenceStep {
    type Input: Send + 'static;
    type Output: ItemLazy + 'static;
    fn step(&self, item: Self::Input) -> Self::Output;                          // :123
}

burn-train-0.22.1/src/learner/train_val.rs:9-15
pub struct TrainOutput<TO> { pub grads: GradientsParams, pub item: TO }
burn-train-0.22.1/src/learner/train_val.rs:29   pub fn new<M: Module>(module: &M, grads: Gradients, item: TO) -> Self
```

**Уточнение по «`TrainStep::step` теперь без B».** В 0.21 `TrainStep::step` **тоже** не имел
параметра `B` (`burn-train-0.21.0/src/learner/train_val.rs:50-64` — та же сигнатура
`fn step(&self, item: Self::Input) -> TrainOutput<Self::Output>`). Изменился не трейт, а то, что
реализовать его теперь можно для неgeneric модуля:
`LearnerModel = TrainStep + InferenceStep + Module + Display + 'static`
(`burn-train-0.22.1/src/components.rs:5`), а `Module` в 0.22 без параметров. В 0.21 бэкенд
присутствовал через `LearningComponentsTypes` и `Learner<LC: LearningComponentsTypes>`
(`burn-train-0.21.0/src/learner/base.rs:32`).

**Имя:** `ValidStep` **не найдено** ни в 0.21, ни в 0.22
(`grep -rn "pub trait ValidStep" burn-train-0.22.1/src /tmp/burn021/burn-train-0.21.0/src` → пусто).
Трейт валидации в обеих версиях называется `InferenceStep` (0.22: `train_val.rs:109`;
0.21: `train_val.rs:106`). В 0.22 добавлен `Evaluator` для тестовых наборов
(`burn-train-0.22.1/src/lib.rs:15`).

### 6.2 `Learner` и `SupervisedTraining`

```
burn-train-0.22.1/src/learner/base.rs:19   pub struct Learner<M: LearnerModel> { … }
burn-train-0.22.1/src/learner/base.rs:39   pub fn new(model: M, optim: ModuleOptimizer, lr_scheduler: impl Into<ModuleLrScheduler>) -> Self
burn-train-0.22.1/src/learner/base.rs:55   pub fn fork(&mut self, device: &Device)
burn-train-0.22.1/src/learner/base.rs:60   pub fn model(&self) -> M
burn-train-0.22.1/src/learner/base.rs:65   pub fn lr_current(&self) -> ModuleLearningRate
burn-train-0.22.1/src/learner/base.rs:70   pub fn lr_step(&mut self)
burn-train-0.22.1/src/learner/base.rs:83   pub fn train_step(&self, item: TrainingModelInput<M>) -> TrainOutput<TrainingModelOutput<M>>
burn-train-0.22.1/src/learner/base.rs:94   pub fn optimizer_step(&mut self, grads: GradientsParams)
burn-train-0.22.1/src/learner/base.rs:107  pub fn optimizer_step_multi(&mut self, grads: MultiGradientsParams)
burn-train-0.22.1/src/learner/base.rs:114  pub fn load_model(&mut self, record: ModuleRecord)
burn-train-0.22.1/src/learner/base.rs:122  pub fn load_optim(&mut self, record: OptimizerRecord)
burn-train-0.22.1/src/learner/base.rs:127  pub fn load_scheduler(&mut self, record: LrSchedulerRecord)

burn-train-0.22.1/src/learner/supervised/paradigm.rs:43
pub struct SupervisedTraining<M: LearnerModel> {
    checkpointers: Option<(AsyncCheckpointer<ModuleRecord>,
                           AsyncCheckpointer<OptimizerRecord>,
                           AsyncCheckpointer<LrSchedulerRecord>)>,   // :46-50
    num_epochs: usize, checkpoint: Option<usize>, directory: PathBuf,
    grad_accumulation: Option<usize>, grad_checkpointing: bool,
    renderer: Option<Box<dyn MetricsRenderer>>, metrics: MetricsTraining<…>, …
}
```

Метрики — `burn::train::metric::*` (`burn-train-0.22.1/src/lib.rs:42`, `:8-12`);
рендеринг — `renderer` (`lib.rs:13`, `:36`); чекпоинты — `burn::train::checkpoint::*` (`lib.rs:31`).

### 6.3 Отказываемся от burn-train — что теряем и что нет

Наш код **не** использует `Learner` (свой цикл в `si-train/src/trainer.rs`). Проверка:
в `rust/crates/*/Cargo.toml` фича `train` не включена нигде (`si-cli` — `["std","autodiff"]`,
`si-train` — `["std","autodiff"]`, `si-model` — `["std"]`), в коде нет `burn::train` / `Learner` /
`TrainStep`.

| Возможность `burn-train` | Нужно ли нам | Чем заменяется своими силами |
|---|---|---|
| `Learner`/`SupervisedTraining` (эпохи, eval-петля, DDP/мультидевайс) | нет: свой контролируемый цикл с counter-based RNG и `cfg_hash` | `si-train/src/trainer.rs::train_step/run` |
| `metric::*` (Loss/Accuracy/Perplexity) | нет: есть `si-eval` | `rust/crates/si-eval/src/metrics.rs` |
| `renderer` (ratatui-dashboard) | нет | `tracing` + собственные отчёты |
| `checkpoint::{AsyncCheckpointer, FileCheckpointer}` | нет | свой `CheckpointManager` |
| `Evaluator` | нет | `si-train::evaluate` + `si-eval::harness` |

**Чекпоинты вручную через burn-store: полностью возможно и проще.** Три объекта, каждый со своим
файлом (все — `Result`-API, все умеют `save`/`load` по пути):

```rust
// модель
model.save_file("ckpt/model.bpk")?;                       // burn-core-0.22.1/src/module/base.rs:555
let model = model.load_file("ckpt/model.bpk");            // :569 (паникует) / try_load_file :582 (Result)

// оптимизатор (моменты AdamW)
optim.save("ckpt/optim.bpk")?;                            // module_optimizer.rs:320
let optim = optim.load("ckpt/optim.bpk")?;                // :326

// планировщик LR
let rec = scheduler.to_record();                          // module_lr_scheduler.rs:149
rec.save("ckpt/lr.bpk")?;                                 // lr_scheduler/base.rs:202
let scheduler = scheduler.load_record(LrSchedulerRecord::load("ckpt/lr.bpk")?); // :209, :160
```

Единственное, чего у нас не было и что **появилось** в 0.22, — сериализация состояния
оптимизатора. То есть при отказе от `burn-train` мы не теряем ничего, а `OptimizerState` в
`si-train` можно поднять с «только гиперпараметры + номер шага»
(`rust/crates/si-train/src/checkpoint.rs:123-160`) до полного состояния.
Атомарность (`.tmp` + `rename`) остаётся нашей ответственностью: `ModuleRecord::save` пишет
напрямую (`burn-core-0.22.1/src/store/mod.rs:178`), поэтому `write_atomic`
(`si-train/src/checkpoint.rs:179`) надо сохранить, обернув вызов.

---

## 7. Как объявлять бэкенд-типы, если модель больше не generic по `B`

### 7.1 Алиасы бэкендов нам больше не нужны

В 0.21 `rust/crates/si-cli/src/backend.rs:21-44` держит `type Inner = …;`
`type Train = Autodiff<Inner>;` `type Device = <Inner as Backend>::Device;`. В 0.22 все три
алиаса **не нужны**:

* бэкенд живёт в `Device`, а не в типах (`burn-tensor-0.22.1/src/device.rs:39-40`);
* `Autodiff<…>` включается методом на устройстве (`device.rs:506`);
* `Device` — один конкретный тип (`device.rs:97`), `<B as Backend>::Device` писать не надо.

Модель (`si-model/src/model.rs:52-53` — `#[derive(Module, Debug)] pub struct SpatialIntel<B: Backend>`)
становится `#[derive(Module, Debug)] pub struct SpatialIntel { … }`, а
`param: Param<Tensor<B, 1>>` (`si-model/src/nn/rmsnorm.rs:41`) → `Param<Tensor<1>>`.

### 7.2 `type TrainBackend = Autodiff<Fusion<NdArray>>;` — так делать нельзя, и не нужно

1. **`NdArray`**: в 0.22 бэкенд-тип называется `NdArray` и он deprecated
   (`burn-dispatch-0.22.1/src/lib.rs:106-109`; `burn-tensor-0.22.1/src/device.rs:370-373`).
2. **`Fusion<B>`**: тип существует — `burn-fusion-0.22.1/src/backend.rs:28`
   `pub struct Fusion<B: FusionBackend>`, и `burn-cubecl` действительно определяет
   `pub type Cube = burn_fusion::Fusion<CubeBackend>;` при фиче `fusion`
   (`burn-cubecl-0.22.1/src/lib.rs:83`; без фичи — `:78 pub type Cube = CubeBackend;`).
   Но `Fusion` **не** оборачивает `ndarray`/`flex`: нужен `FusionBackend`, а fusion включён
   только у CubeCL-бэкендов (`burn-fusion-0.22.1/src/lib.rs:13-16`: «Applications do not use this
   crate directly. The CubeCL backends (CUDA, ROCm, Metal, Vulkan, WebGPU, wgpu and the CubeCL CPU
   runtime) enable it by default. Backend authors implement `FusionBackend` and `FusionRuntime` to
   opt in»).
3. **Практический смысл нулевой:** ни один пользовательский API (модель, `Module`, `Tensor`,
   `ModuleOptimizer`, `ModuleRecord`) не принимает бэкенд-тип параметром, поэтому объявить такой
   алиас и «провести» его через структуры невозможно — он ни к чему не привяжется.

**Идиоматично в 0.22:**

```rust
// si-model — вообще без упоминаний бэкенда
#[derive(Module, Debug)]
pub struct SpatialIntel { embed: Embedding, blocks: Vec<Block>, lm_head: Linear, … }

// si-train — только Device
pub struct Trainer {
    cfg: RunConfig,
    device: Device,          // Device: Clone + Eq + Send + Sync
    model: Option<SpatialIntel>,
    optim: ModuleOptimizer,
    scheduler: ModuleLrScheduler,
}

// точка входа (si-cli) решает, какой рантайм и включать ли autodiff
let device = if cuda { Device::cuda(0) } else { Device::flex() };
let train_device = device.clone().autodiff();
let eval_device  = train_device.clone().without_autodiff();   // device.rs:574
```

Если нужен «источник правды» о том, что скомпилировано, — это `cfg!`-константы, как
`BACKEND_NAME` в `si-cli/src/backend.rs:47-53`, а не тип.

### 7.3 Хранение `Device` в структурах — проблем нет

* `Device: Clone` (`burn-tensor-0.22.1/src/device.rs:110`), `Default` (`:116`),
  `Debug` (`:122`), `PartialEq` (`:130`), `Eq` (`:150`), `Send + Sync`
  (обфускация с `derives: [Send, Sync]` — `device.rs:104-108`);
* `impl<D: Into<DispatchDevice>> From<D> for Device` (`:185`) — `Device` легко получается из
  конкретных устройств бэкендов (`CpuDevice`, `CudaDevice`, `FlexDevice`, …);
* `Device` **не** generic, поэтому его можно держать в `struct`, в вариантах `enum`, в `Arc<…>`,
  в `Vec<…>` и передавать по `&`;
* `Clone` определён вручную (`:110-114`) — клонирование осознанное, но дешёвое (внутри
  тип-стёртый блоб, `:97-108`).

Единственное, о чём стоит помнить: **режим autodiff — часть `Device`**, а не `Tensor`-типа.
Тензор можно перевести в/из autodiff-контекста независимо: `Tensor::autodiff()` /
`Tensor::without_autodiff()` (упомянуты в `device.rs:487-489`).

---

## 8. Сниппеты «было 0.21 → стало 0.22.1»

### 8.1 Создание устройства

```rust
// ── 0.21 (как сейчас в rust/crates/si-cli/src/backend.rs:44,78-97) ──
use burn::tensor::backend::Backend;
pub type Device = <Inner as Backend>::Device;          // NdArrayDevice / CudaDevice / WgpuDevice
let device: Device = burn::backend::ndarray::NdArrayDevice::Cpu;
// и в модели: fn init(cfg: &ModelConfig, device: &B::Device)

// ── 0.22.1 ──
// burn = { version = "0.22.1", features = ["std", "flex"] }   (или "cuda")
use burn::tensor::Device;                               // device.rs:97 — один конкретный тип
let eval  = Device::flex();                             // device.rs:364  (или Device::cuda(0):346)
let train = eval.clone().autodiff();                    // device.rs:506
let no_ad = train.clone().without_autodiff();           // device.rs:574
// и в модели: fn init(cfg: &ModelConfig, device: &Device)
```

### 8.2 Создание модели

```rust
// ── 0.21 (как сейчас в rust/crates/si-model/src/nn/rmsnorm.rs:38-53) ──
#[derive(Module, Debug)]
pub struct ModulatedRmsNorm<B: Backend> {
    pub weight: Param<Tensor<B, 1>>,
    pub eps: f64,
}
weight: Initializer::One.init([d_model], device),      // NB: варианта `One` нет и в 0.21 — он `Ones`

// ── 0.22.1 ──
#[derive(Module, Debug)]                              // Module без параметров: burn-core module/base.rs:162
pub struct ModulatedRmsNorm {
    pub weight: Param<Tensor<1>>,                     // Tensor<D>: burn-tensor .../api/base.rs:76
    pub eps: f64,
}
weight: Initializer::Ones.init([d_model], device),    // burn-nn-0.22.1/src/initializer.rs:23, :87-93
// Initializer в 0.22 живёт в burn-nn (burn-0.22.1/src/lib.rs:191-194):
//   use burn::nn::Initializer;   // или use burn::module::Initializer; — ре-экспорт
```

### 8.3 Шаг оптимизатора

```rust
// ── 0.21 (как сейчас в rust/crates/si-train/src/trainer.rs:188,225,408-411) ──
use burn::nn::optim::{AdamW, AdamWConfig, GradientsParams, Optimizer};
optimizer: AdamW<B, SpatialIntel<B>>,                  // = OptimizerAdaptor<AdamW, M, B> (adaptor.rs:20)
let optimizer = AdamWConfig::new().init::<B, SpatialIntel<B>>();  // adamw.rs:135
let params = GradientsParams::from_grads(grads, &model);
let updated = self.optimizer.step(lr, model, params);  // &mut self, lr: f64

// ── 0.22.1 ──
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};  // burn-0.22.1/src/lib.rs:284-288
optimizer: ModuleOptimizer,                            // неgeneric: module_optimizer.rs:59
let mut optimizer = AdamWConfig::new().init();         // -> ModuleOptimizer: adamw.rs:140
let params = GradientsParams::from_grads(grads, &model);           // grads.rs:28 — та же сигнатура
let updated = optimizer.step(3e-4, model, params);     // module_optimizer.rs:163-170
// lr: impl Into<ModuleLearningRate> → f64 работает (module_lr_scheduler.rs:23)
```

### 8.4 Сохранение / загрузка чекпоинта

```rust
// ── 0.21 (как сейчас в rust/crates/si-train/src/checkpoint.rs:44,206,225) ──
use burn::record::{DefaultFileRecorder, FullPrecisionSettings, Record, Recorder};
let recorder: DefaultFileRecorder<FullPrecisionSettings> = DefaultFileRecorder::new();
recorder.record(model.into_record(), path)?;           // → .mpk (MessagePack)
let record = recorder.load(path, &device)?;            // Record<B> + PrecisionSettings<B>
let model = model.load_record(record);

// ── 0.22.1 ──
use burn::store::ModuleRecord;                         // burn-0.22.1/src/lib.rs:233-237
model.save_file("ckpt/model.bpk")?;                    // модуль: burn-core module/base.rs:555
let model = model.load_file("ckpt/model.bpk");         // :569 (паникует); try_load_file → Result: :582

// с настройками (частичная загрузка / dtype / валидация) — через саму запись:
let rec = model.into_record()                          // :498
               .allow_partial(true)                    // store/mod.rs:143
               .validate(true)                         // :161
               .cast_to_module_dtype();                // :134
rec.save("ckpt/model.bpk")?;                           // :178
let model = model.try_load_record(ModuleRecord::load("ckpt/model.bpk")?)?;  // :527 / :185

// оптимизатор — теперь тоже:
optim.save("ckpt/optim.bpk")?;                         // module_optimizer.rs:320
let optim = optim.load("ckpt/optim.bpk")?;             // :326
```

### 8.5 Backward и получение градиентов

```rust
// ── 0.21 ──
// модель generic по B: AutodiffBackend; лосс — Tensor<B, 0>
let grads = loss.backward();                           // Gradients (autodiff, generic)
let params = GradientsParams::from_grads(grads, &model);

// ── 0.22.1 ──
// устройство должно быть autodiff-овым; модели и тензоры — без B
let device = Device::flex().autodiff();                // device.rs:506
let logits: Tensor<3> = model.forward_logits(input, None, None, &cfg);
let loss: Tensor<1> = masked_cross_entropy(logits, targets, mask)?;
let grads: Gradients = loss.backward();                // autodiff.rs:74 (tracked → иначе panic)
let params = GradientsParams::from_grads(grads, &model);
// retain_graph нет (autodiff.rs:58-62) — один backward на граф
```

### 8.6 Инициализация параметра константой

```rust
// ── 0.21 ──
// (a) через Initializer
let w: Param<Tensor<B, 1>> = Initializer::Constant { value: 0.0 }.init([d], device);
// (b) вручную
let w: Param<Tensor<B, 1>> = Param::from_tensor(Tensor::full([d], 0.0, device));  // 0.21: param/tensor.rs:69

// ── 0.22.1 ──
// (a) через Initializer — та же форма enum: burn-nn-0.22.1/src/initializer.rs:16-21
let w: Param<Tensor<1>> = Initializer::Constant { value: 0.0 }.init([d], device);  // :87-93
// (b) вручную — burn-core-0.22.1/src/module/param/tensor.rs:129
let w: Param<Tensor<1>> = Param::from_tensor(Tensor::zeros([d], device));
// (c) «ленивый» параметр (инициализируется при первом val()):
//     Param::uninitialized(id, initializer_fn, is_require_grad, dtype) — param/base.rs:389
```

### 8.7 Чтение скаляра лосса

```rust
// ── 0.21 ──
let v: f32 = loss.into_scalar().elem();

// ── 0.22.1 ──  (ElementConversion/ToElement переехали в prelude)
use burn::prelude::*;
let v: f32 = loss.into_scalar().elem::<f32>();   // prelude: burn-core-0.22.1/src/lib.rs:101-113
```

### 8.8 Импорт трейта `Backend`

```rust
// ── 0.21 (rust/crates/si-cli/src/backend.rs:17) ──
use burn::tensor::backend::Backend;

// ── 0.22.1 ──
// `burn::tensor::backend` больше нет: модуль `tensor` в burn-tensor 0.22 не экспортирует
// `backend` (burn-tensor-0.22.1/src/tensor/mod.rs — только api/kind/activation/container/grid/
//  loss/module/ops/quantization/distributed/report).
// Трейт доступен как burn::backend::Backend ТОЛЬКО с фичей `extension`
//   (burn-core-0.22.1/src/lib.rs:56-58; burn-core-0.22.1/src/backend.rs:7 — `pub use burn_backend::*`).
// В прикладном коде трейт не нужен: `Device` и `Tensor` не требуют bounds.
```

---

## 9. Таблица замен (0.21 → 0.22.1)

| 0.21 | 0.22.1 | Доказательство |
|---|---|---|
| `Tensor<B, D>` | `Tensor<D>` (второй параметр — `K = Float/Int/Bool`) | `burn-tensor-0.21.0/.../api/base.rs:76` → `burn-tensor-0.22.1/src/tensor/api/base.rs:76` |
| `Param<Tensor<B, D>>` | `Param<Tensor<D>>` | `burn-core-0.22.1/src/module/param/tensor.rs:129` |
| `trait Module<B: Backend>` | `trait Module` | `burn-core-0.21.0/src/module/base.rs:84` → `burn-core-0.22.1/src/module/base.rs:162` |
| `Module::Record` / `into_record() -> Self::Record` | `ModuleRecord` | `burn-core-0.22.1/src/module/base.rs:498` |
| `trait AutodiffModule<B>` | нет; `Module::valid()` / `Module::train()` | `burn-core-0.22.1/src/module/base.rs:395`, `:377` |
| `Autodiff<B>` в типе модели/данных | `Device::autodiff()` | `burn-tensor-0.22.1/src/device.rs:506` |
| `Autodiff<B, BalancedCheckpointing>` | `Device::autodiff().gradient_checkpointing()` | `device.rs:540`; `burn-autodiff-0.22.1/src/checkpoint/strategy.rs:63` |
| `B::Device` | `burn::tensor::Device` | `burn-tensor-0.22.1/src/device.rs:97` |
| `use burn::tensor::backend::Backend` | не нужно; `burn::backend::Backend` только с фичей `extension` | `burn-core-0.22.1/src/lib.rs:56-58` |
| `OptimizerAdaptor<O, M, B>` | `ModuleOptimizer` | `burn-optim-0.21.0/src/optim/simple/adaptor.rs:20` → `burn-optim-0.22.1/src/optim/module/module_optimizer.rs:59` |
| `trait Optimizer<M, B>` (`step(&mut self, lr, module, grads)`) | `trait Optimizer` (per-tensor) + `ModuleOptimizer::step(impl Into<ModuleLearningRate>, module, grads)` | `burn-optim-0.22.1/src/optim/module/base.rs:16`; `module_optimizer.rs:163` |
| `AdamWConfig::init::<B, M>()` | `AdamWConfig::init()` | `adamw.rs:135` → `adamw.rs:140` |
| `AdamW<B, M>` (тип поля) | `ModuleOptimizer` | `module_optimizer.rs:59` |
| `GradientsParams<B>` | `GradientsParams` | `burn-optim-0.22.1/src/optim/grads.rs:14` |
| `GradientsParams::from_grads(grads, &model)` | **без изменений** | `grads.rs:28` |
| `LrScheduler::to_record::<B>()` / `Record<B>` | `to_record() -> LrSchedulerRecord` (скаляры) | `burn-optim-0.21.0/src/lr_scheduler/base.rs:12,19` → `burn-optim-0.22.1/src/lr_scheduler/base.rs:39-45`, `:112` |
| `NoamLrSchedulerConfig::init() -> Result<NoamLrScheduler, String>` | `-> Result<ModuleLrScheduler, String>` | `noam.rs:40` → `noam.rs:60` |
| `burn::record::Record` + `#[derive(Record)]` | `ModuleRecord`; derive `RecordState` — только для состояния оптимизатора | `burn-derive-0.22.1/src/lib.rs:84,91,105` |
| `burn::record::{Recorder, DefaultFileRecorder, NamedMpkFileRecorder}` | `burn::store::{ModuleRecord, ModuleSnapshot, ModuleStore}`, `BurnpackStore` / `SafetensorsStore` | `burn-store-0.22.1/src/lib.rs:101`, `burnpack.rs:90`, `safetensors/store.rs:125` |
| `FullPrecisionSettings` / `HalfPrecisionSettings` | нет; `HalfPrecisionAdapter` / `FloatCastAdapter` | `burn-store-0.22.1/src/lib.rs:93-96`, `adapter.rs:296` |
| `Module::save_file::<FR, PB>` (рекордер в аргументах) | `Module::save_file(path)` (burnpack) | `burn-core-0.22.1/src/module/base.rs:555` |
| `burn::nn::optim::*` | `burn::optim::*` (в `burn-nn` 0.22 модуля `optim` нет) | `burn-0.22.1/src/lib.rs:284-288`; `burn-nn-0.22.1/src/` = `activation/initializer.rs/loss/modules/padding.rs` |
| `Initializer` из `burn-core`, вариант `Initializer::One` | `burn_nn::Initializer` (ре-экспорт в `burn::module`), вариант `Initializer::Ones` | `burn-0.22.1/src/lib.rs:191-194`; `burn-nn-0.22.1/src/initializer.rs:23` |
| `TrainStep::step` (без `B`), `ValidStep` | `TrainStep::step` (без `B`), `InferenceStep` | `burn-train-0.22.1/src/learner/train_val.rs:61`, `:109` |
| `Learner<LC: LearningComponentsTypes>` | `Learner<M: LearnerModel>` | `burn-train-0.21.0/src/learner/base.rs:32` → `burn-train-0.22.1/src/learner/base.rs:19`; `components.rs:5` |
| `SupervisedTraining<LC>` | `SupervisedTraining<M: LearnerModel>` | `burn-train-0.22.1/src/learner/supervised/paradigm.rs:43` |
| `ndarray` как CPU-путь | `flex` (ndarray deprecated) | `burn-tensor-0.22.1/src/device.rs:370-373`; `burn-0.22.1/src/lib.rs:134` |
| `cubecl 0.10` внутри Burn + свой `0.11` | один `cubecl 0.11.x` (=0.11.4) | `burn-backend-0.21.0/Cargo.toml:95` vs `burn-cubecl-0.22.1/Cargo.toml:155` |
| default-фичи без `optim` | `optim` в default (⇒ `autodiff`) | `burn-0.22.1/Cargo.toml:83-93`, `:139-142` |

---

## 10. Риски миграции

Отсортировано по «сколько сломается и насколько молча».

1. **`si-model`/`si-train` уже не соответствуют 0.21 — не только 0.22.** Часть кода написана под
   0.20: `use burn::nn::optim::{AdamW, …}` (`rust/crates/si-train/src/trainer.rs:41`) — в 0.21
   `burn::nn` = `burn_nn::*` без модуля `optim` (`burn-0.21.0/src/lib.rs:150-152`; содержимое
   `burn-nn-0.21.0/src/` — без `optim`); `Initializer::One`
   (`rust/crates/si-model/src/nn/rmsnorm.rs:50`) — варианта `One` нет ни в 0.21
   (`burn-core-0.21.0/src/module/initializer.rs:23` — `Ones`), ни в 0.22.
   ⇒ Перед миграцией 0.21→0.22 стоит один раз собрать текущий `rust/` и зафиксировать, что уже
   красное. Иначе «ошибки 0.22» смешаются с ошибками 0.20→0.21.

2. **`Tensor<B, D>` → `Tensor<D>` — механическая, но массовая правка.** Каждый `impl<B: Backend>`
   в `si-model` (`model.rs:70`, `nn/rmsnorm.rs:46`, `nn/*.rs`) теряет параметр;
   `#[derive(Module)]` для `SpatialIntel<B>` (`model.rs:52-53`) — тоже. Компилятор поймает всё:
   риск не в тишине, а в объёме. Промежуточное состояние «половина крейтов с `B`» невозможно —
   workspace собирается целиком.

3. **`burn::record` → `burn::store` — переписывание `si-train/src/checkpoint.rs` целиком.**
   Формат меняется: `.mpk` (MessagePack через `NamedMpkFileRecorder`) → burnpack
   (`burn-core-0.22.1/src/store/mod.rs:5-7`). Старые чекпоинты **не прочитаются**.
   Для нас это дёшево (продовых прогонов не было), но если есть сохранённые веса SigLIP-2 в
   safetensors — их надо проходить через `SafetensorsStore`
   (`burn-store-0.22.1/src/safetensors/store.rs:125`) и `KeyRemapper`
   (`burn-store-0.22.1/src/lib.rs:106`) — это отдельная работа.

4. **`Device` стал обязательным состоянием, а autodiff — его флагом, не типом.**
   В коде, где бэкенд «был в типе», теперь надо явно протащить `Device` в структуры (`Trainer`,
   загрузчики, eval). Ошибка «вызвал `backward()` на тензоре с не-autodiff устройства» из
   категории «не компилируется» перешла в «паникует в рантайме»
   (`burn-tensor-0.22.1/src/tensor/api/autodiff.rs:75-78`;
   `.../api/float.rs:342-345`). ⇒ нужен явный инвариант: единственное место, где создаётся
   train-устройство, плюс `debug_assert!(device.is_autodiff())` на входе в `train_step`.

5. **`retain_graph` нет.** `autodiff.rs:58-62` — «Burn does not support retaining the graph for
   another backward». Наш текущий паттерн (один лосс из суммы микро-батчей, один `backward()`)
   совместим, но попытка «два лосса, два backward по общим активациям» (например GRPO + SFT в
   одном графе, `rust/crates/si-train/src/grpo.rs`) упадёт. GRPO надо писать как отдельные
   forward/backward с `detach()` (`autodiff.rs:64-66`).

6. **`ModuleOptimizer` — `&mut self` + внутренний `HashMap<ParamId, …>`.** Состояние привязано к
   `ParamId`, а не к именам. `ParamId` сохраняется в burnpack
   (`burn-store-0.22.1/src/lib.rs:13`: «ParamId persistence for stateful training»), поэтому resume
   корректен **только** если модель и оптимизатор загружены из согласованной пары файлов.
   Если пересоздать модель (`SpatialIntel::init`) и залить веса не через `load_record`,
   `ParamId` будут новыми → состояние оптимизатора не сматчится. ⇒ загрузка модели должна идти
   через `load_record`/`load_file`, а не через копирование тензоров.

7. **Ранг параметра ≤ 8.** `dispatch_rank!` (`burn-optim-0.22.1/src/optim/module/base.rs:87-129`)
   паникует на `rank > 8`. Наши state-тензоры — ранга 3 (`[BH, dk, dv]`) и 4 (`[B,S,H,D]`), запас
   есть, но ограничение скрытое: его стоит записать в контракт `si-train`.

8. **CubeCL: сейчас в графе ДВЕ версии (0.10 и 0.11.4); после миграции останется одна.**
   Сам переход безопасен (§2.2), но `si-kernels` — единственный крейт, который пинится отдельно
   (`rust/Cargo.toml`). Нельзя пинить `=0.11.4` точно: при подъёме требования Burn до 0.11.5
   получим две копии `cubecl-core` и несовместимые типы. Правильно — зеркалить требование Burn
   (`"0.11.1"`) или брать `burn::cubecl` (§2.3).

9. **Default-фичи `burn` изменились.** В 0.21 `default` **не включал** `optim`, в 0.22 —
   включает (`burn-0.22.1/Cargo.toml:83-93`, `:139-142`). Если оставить
   `default-features = true`, `si-model` неожиданно потянет `burn-optim` + `burn-autodiff` —
   рост времени сборки и лишние символы. Наш workspace уже стоит с
   `default-features = false, features = ["std"]` — это правильно, но после миграции
   `si-train`/`si-cli` должны **явно** добавить `"optim"` и `"autodiff"`.

10. **`ndarray` deprecated, а `flex` — другой численный путь.** Если оставить
    `--features ndarray` основным CPU-путём (`rust/crates/si-cli/Cargo.toml`, `default = ["ndarray"]`),
    при каждом `Device::ndarray()` будет `#[deprecated]`-предупреждение
    (`burn-tensor-0.22.1/src/device.rs:370`), а в будущем — удаление. Переход на `flex` — не
    косметика: другой набор ядер (SIMD/gemm вместо ndarray/BLAS), а значит **результаты могут
    отличаться в последних битах**. Для нас это критично: численная сверка с f64-эталоном
    `si-core` (`rust/crates/si-core/tests/chunked_eq_recurrent.rs`, `si-cli verify-math`) должна
    быть прогнана на `flex` **и** на `cuda`, а допуски — пересмотрены явно, а не «подкручены».

11. **`burn-train` нам не нужен, но если включить `train` — приедет тяжёлое.**
    `burn-train` default = `["sys-metrics", "tui"]` (`burn-train-0.22.1/Cargo.toml:45-48`):
    `ratatui`, `nvml-wrapper`, `sysinfo`, `systemstat`; плюс `train` тянет `dataset`.
    ⇒ не включать `train`, а если когда-нибудь — только с `default-features = false`.

12. **Чего мы НЕ теряем при отказе от `burn-train`:** сериализация состояния оптимизатора
    (появилась в 0.22, §5.5), per-parameter LR-группы (`ModuleLrScheduler`, `ModuleLearningRate` —
    §3.9), клиппинг по норме/значению (`GradientClipping` — §3.10), градиентный чекпоинтинг
    (`Device::gradient_checkpointing()` — §4.2). Всё это доступно без `Learner` — см. §6.3.

---

## 11. Что осталось непроверенным / «не найдено»

Перечислено честно, чтобы не выдумывать:

* `grads_accumulate` как функция/метод — **не найдено** ни в 0.22.1, ни в 0.21
  (есть `GradientsAccumulator::accumulate`, §3.8).
* `LinspaceLrScheduler*` / `linspace` — **не найдено**; существует `LinearLrSchedulerConfig` (§3.9).
* `ValidStep` — **не найдено**; трейт валидации называется `InferenceStep` (§6.1).
* `SafetensorsFileRecorder` в 0.22.1 — **не найдено** (`burn-store` его не содержит; §5.1).
* `burn::record` как модуль в 0.22.1 — **не найдено** (§5.1).
* `AutodiffModule` в 0.22.1 — **не найдено** (§4.4).
* Прямая зависимость `burn-core 0.22.1` на `cubecl` — **не найдено**; версия берётся из
  `burn-cubecl` / `burn-cpu` / `burn-cuda` / `burn-backend` = `0.11.1` (§2.1).
* Реальный `cargo build` против 0.22.1 в этой задаче **не выполнялся** (задача — снять
  справочник, ничего не меняя). Все выводы о совместимости — статические, по исходникам и по
  `Cargo.lock`. Первый шаг собственно миграции — пробная сборка минимального крейта
  (`si-core` не зависит от burn; удобнее всего начинать с `si-model`).
