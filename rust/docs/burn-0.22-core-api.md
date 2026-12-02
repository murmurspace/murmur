# Burn 0.22.1 — точный API-справочник по `burn-core` / `burn-tensor` / `burn-nn`

> **Источник истины:** исходники крейтов с crates.io. Распакованы в `/tmp/burn-src/`:
> `burn-core-0.22.1`, `burn-tensor-0.22.1`, `burn-nn-0.22.1`, `burn-backend-0.22.1`,
> `burn-std-0.22.1`, `burn-dispatch-0.22.1`, `burn-autodiff-0.22.1`, `burn-optim-0.22.1`,
> `burn-store-0.22.1`, `burn-derive-0.22.1`, `burn-0.22.1`.
>
> Все ссылки вида `path:line` — относительно корня распакованного крейта
> (`burn-tensor-0.22.1/src/tensor/api/base.rs:76`).
> Проверено компилятором: `rustc 1.100.0`, MSRV burn 0.22.1 — `edition = "2024"`
> (`burn-core-0.22.1/Cargo.toml:15`). Сниппеты собраны в `/tmp/probe22` (см. §13).

---

## 0. TL;DR — что сломается в нашем коде

| Было (0.21) | Стало (0.22.1) |
|---|---|
| `Tensor<B, D>` / `Tensor<B, D, Int>` | `Tensor<D>` / `Tensor<D, Int>` |
| `struct Foo<B: Backend>` | `struct Foo` |
| `&B::Device` | `&Device` |
| `Autodiff<B>` | `Device::default().autodiff()` |
| `x.softmax(d)`, `x.log_softmax(d)`, `x.sigmoid()` | `activation::softmax(x, d)`, `activation::log_softmax(x, d)`, `activation::sigmoid(x)` |
| `burn::record::{Recorder, Record, DefaultFileRecorder}` | удалено; `Module::save_file` / `Module::load_file` / `burn::store::*` |
| `burn::nn::optim::*` | `burn::optim::*` |
| `Initializer::One` | `Initializer::Ones` |
| `AutodiffModule` | удалено; `Module::valid()` / `Module::no_grad()` |

Ключевая архитектурная новость: **бэкенд больше не является generic-параметром модели**.
Ранг тензора остался в типе (const-generic), а бэкенд переехал в `Device` — выбор
бэкенда стал runtime-решением:

```
burn-tensor-0.22.1/src/tensor/api/base.rs:76
#[derive(new, Clone, Debug)]
pub struct Tensor<const D: usize, K = Float>
where
    K: Basic,
{
    pub(crate) primitive: BridgeTensor,
    _kind: PhantomData<K>,
}
```

Дословно из doc-комментария крейта:

```
burn-tensor-0.22.1/src/lib.rs:9-12
//! [`Tensor<D, K>`](Tensor) is a tensor of rank `D` and kind `K` ([`Float`] by default, [`Int`]
//! or [`Bool`]). Its [`Device`] decides which backend runs it, at runtime: the same `Tensor<2>`
//! can live on CUDA, wgpu or the CPU, and code that uses tensors has no backend type parameter.
```

---

## 1. Объявление тензоров, бэкендов, устройств

### 1.1 `Tensor` — ранг это const-generic, kind — вторым параметром

```
burn-tensor-0.22.1/src/tensor/api/base.rs:76
pub struct Tensor<const D: usize, K = Float>
```

- `Tensor<2>` == `Tensor<2, Float>` (kind по умолчанию — `Float`).
- `Tensor<2, Int>`, `Tensor<2, Bool>` — целые и булевы.
- Никакого generic `B` нет. Формы `<B, const D>` больше не существует.

Маркерные типы kind — обычные unit-структуры, а не associated types бэкенда:

```
burn-tensor-0.22.1/src/bridge/kind.rs:8    pub struct Float;
burn-tensor-0.22.1/src/bridge/kind.rs:12   pub struct Int;
burn-tensor-0.22.1/src/bridge/kind.rs:16   pub struct Bool;
burn-tensor-0.22.1/src/bridge/kind.rs:60   pub enum Kind { Float, Int, Bool }
```

Публичный trait для kind (sealed, расширять нельзя):

```
burn-tensor-0.22.1/src/bridge/kind.rs:36
pub trait TensorKind: sealed::Sealed + Clone + Send + Sync + core::fmt::Debug {
    const KIND: Kind;
```

Иерархия внутренних trait-границ (используется как bound в API):

```
burn-tensor-0.22.1/src/tensor/kind.rs:14   pub trait Basic: crate::ops::BasicOps {}
burn-tensor-0.22.1/src/tensor/kind.rs:18   pub trait Numeric: Basic + crate::ops::Numeric {}
burn-tensor-0.22.1/src/tensor/kind.rs:22   pub trait Ordered: Numeric + crate::ops::Ordered {}
burn-tensor-0.22.1/src/tensor/kind.rs:26   pub trait FloatMath: Numeric + crate::ops::FloatMathOps {}
burn-tensor-0.22.1/src/tensor/kind.rs:34   pub trait Autodiff: Basic + crate::ops::BasicAutodiffOps {}
```

### 1.2 `Device` — единственный handle бэкенда

```
burn-tensor-0.22.1/src/device.rs:97
pub struct Device {
    blob: device_opaque::Opaque,
}
```

Комментарий к типу прямо описывает новую модель:

```
burn-tensor-0.22.1/src/device.rs:37-41
/// [`Device`] provides a unified interface to interact with the underlying compute backend.
///
/// Autodiff support is configured on the device rather than through a separate type parameter.
/// Tensors inherit that context when created and can later change it independently.
```

Конструкторы (каждый за своим Cargo-feature):

| Метод | Файл:строка |
|---|---|
| `Device::default()` (первый включённый бэкенд) | `burn-tensor-0.22.1/src/device.rs:126` |
| `Device::cpu()` | `burn-tensor-0.22.1/src/device.rs:336` |
| `Device::cuda(index: impl Into<DeviceIndex>)` | `burn-tensor-0.22.1/src/device.rs:346` |
| `Device::flex()` | `burn-tensor-0.22.1/src/device.rs:364` |
| `Device::ndarray()` (**deprecated**, feature `ndarray`) | `burn-tensor-0.22.1/src/device.rs:369-375` |
| `Device::wgpu(device_kind: DeviceKind)` | `burn-tensor-0.22.1/src/device.rs:442` |
| `Device::autodiff(self) -> Self` | `burn-tensor-0.22.1/src/device.rs:506` |
| `Device::is_autodiff(&self) -> bool` | `burn-tensor-0.22.1/src/device.rs:730` |
| `Device::seed(&self, seed: u64)` | `burn-tensor-0.22.1/src/device.rs:712` |
| `Device::configure(&mut self, impl Into<DeviceConfig>) -> Result<(), DeviceError>` | `burn-tensor-0.22.1/src/device.rs:858` |
| `Device::settings(&self) -> DeviceSettings` | `burn-tensor-0.22.1/src/device.rs:807` |
| `Device::sync(&self) -> Result<(), ExecutionError>` | `burn-tensor-0.22.1/src/device.rs:619` |

Селекторы: `DeviceIndex` (`burn-tensor-0.22.1/src/device.rs:203`; принимает `0`, `u64`,
`i32`, `i64` — `:242`–`:253`), `DeviceKind` (`burn-tensor-0.22.1/src/device.rs:267`:
`DiscreteGpu / IntegratedGpu / VirtualGpu / Cpu / DefaultDevice / Existing`).

`Device` — `Clone`, но **не** `Copy`. Сравнение игнорирует autodiff-контекст
(`burn-tensor-0.22.1/src/device.rs:131-150`). Коллекция — `Devices`
(`burn-tensor-0.22.1/src/device.rs:1332`) с методом `Devices::autodiff()`
(`:1343`); именно её возвращает `Module::devices()`.

### 1.3 Что осталось от `Backend`

Трейты `Backend` / `AutodiffBackend` **существуют**, но это API авторов бэкендов, а не
пользователей моделей. В prelude их нет.

```
burn-backend-0.22.1/src/backend/base.rs:116   pub trait Backend: ...
burn-backend-0.22.1/src/backend/base.rs:373   pub trait AutodiffBackend: Backend {
burn-backend-0.22.1/src/backend/base.rs:375       type InnerBackend: Backend<Device = Self::Device>;
burn-backend-0.22.1/src/backend/base.rs:378       type Gradients: Send;
```

Структура `Autodiff<B, C = NoCheckpointing>` тоже осталась — как низкоуровневый
декоратор бэкенда:

```
burn-autodiff-0.22.1/src/backend.rs:24
pub struct Autodiff<B, C = NoCheckpointing> {
```

В пользовательском коде `Autodiff<B>` **не пишется**: вместо него `device.autodiff()`.

Проверено компилятором: `Tensor::<burn::backend::Autodiff<...>, 2>` даёт
`error[E0747]: type provided when a constant was expected` — первый generic-параметр
`Tensor` теперь const.

Бэкенды как типы (для extension-API) лежат в `burn::backend`:

```
burn-core-0.22.1/src/backend.rs:21   #[cfg(feature = "cpu")]  pub use burn_cpu::{self as cpu, Cpu};
burn-core-0.22.1/src/backend.rs:22   #[cfg(feature = "cuda")] pub use burn_cuda::{self as cuda, Cuda};
burn-core-0.22.1/src/backend.rs:25   #[cfg(feature = "wgpu")] pub use burn_wgpu::{self as wgpu, Wgpu};
burn-dispatch-0.22.1/src/lib.rs:94   pub use burn_autodiff::Autodiff;
burn-dispatch-0.22.1/src/lib.rs:109  pub use burn_ndarray::NdArray;   // только с feature "ndarray"
```

### 1.4 Prelude 0.22.1 — полный список

```
burn-0.22.1/src/lib.rs:321
pub mod prelude {
    pub use burn_core::prelude::*;
    pub use crate::nn;
}
```

```
burn-core-0.22.1/src/lib.rs:101
pub mod prelude {
    pub use crate::{
        config::Config,
        module::Module,
        tensor::{
            Bool, Device, DeviceIndex, DeviceKind, ElementConversion, Float, Int, Shape, SliceArg,
            Tensor, TensorData, assert_shape, cast::ToElement, debug_assert_shape, s,
        },
    };
}
```

Итого `use burn::prelude::*;` даёт: `Config`, `Module`, `Bool`, `Device`, `DeviceIndex`,
`DeviceKind`, `ElementConversion`, `Float`, `Int`, `Shape`, `SliceArg`, `Tensor`,
`TensorData`, `assert_shape!`, `ToElement`, `debug_assert_shape!`, `s!`, плюс модуль `nn`.

**В prelude НЕТ** и требует явного импорта:
`Param` (`burn::module::Param`), `Gradients` (`burn::tensor::Gradients`),
`TensorCreationOptions`, `DType` / `FloatDType` / `IntDType` (`burn::tensor::…`),
`activation` (`burn::tensor::activation`), `Distribution`, `Tolerance`, `PadMode`
(`burn::tensor::ops::PadMode`), `Backend` / `AutodiffBackend`.

`burn::tensor` реэкспортирует dtype/shape/data:

```
burn-tensor-0.22.1/src/tensor/mod.rs:7-12
pub use burn_std::{
    BoolDType, BoolStore, DType, DataError, FloatDType, IndexingUpdateOp, IntDType, TensorData,
    TensorReadError, Tolerance, distribution::*, element::*, indexing::*, s, shape::*, slice::*,
};
```

### 1.5 Что писать вместо `<B>` в моделях и функциях

```rust
// 0.21
// #[derive(Module, Debug)]
// pub struct ModulatedRmsNorm<B: Backend> { weight: Param<Tensor<B, 1>>, eps: f64 }
// impl<B: Backend> ModulatedRmsNorm<B> {
//     pub fn new(d: usize, device: &B::Device) -> Self { ... }
//     pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> { ... }
// }

// 0.22.1
#[derive(Module, Debug)]
pub struct ModulatedRmsNorm { weight: Param<Tensor<1>>, eps: f64 }
impl ModulatedRmsNorm {
    pub fn new(d: usize, device: &Device) -> Self { /* ... */ }
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> { /* ... */ }
}
```

Функции, которые были generic по бэкенду, становятся неуниверсальными;
если нужен «любой ранг» — остаётся generic **только по `D`**:

```
burn-nn-0.22.1/src/modules/linear.rs:133
pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D>
```

---

## 2. Эквиваленты старых вызовов `Tensor`

### 2.1 Создание

| Метод | Сигнатура (файл:строка) |
|---|---|
| `zeros` | `pub fn zeros<S: Into<Shape>>(shape: S, options: impl Into<TensorCreationOptions>) -> Self` — `burn-tensor-0.22.1/src/tensor/api/base.rs:222` |
| `ones` | то же — `base.rs:266` |
| `empty` | `base.rs:168` |
| `full` | `pub fn full<S: Into<Shape>, E: ElementConversion>(shape: S, fill_value: E, options: impl Into<TensorCreationOptions>) -> Self` — `base.rs:310` |
| `from_data` | `pub fn from_data<T>(data: T, options: impl Into<TensorCreationOptions>) -> Self where T: Into<TensorData>` — `base.rs:2342` |
| `from_floats` (только `Float`) | `pub fn from_floats<A: Into<TensorData>>(floats: A, device: &Device) -> Self` — `burn-tensor-0.22.1/src/tensor/api/float.rs:122` |
| `from_ints` (только `Int`) | `pub fn from_ints<A: Into<TensorData>>(ints: A, device: &Device) -> Self` — `burn-tensor-0.22.1/src/tensor/api/int.rs:53` |
| `from_bool` (только `Bool`) | `burn-tensor-0.22.1/src/tensor/api/bool.rs:41` |
| `random` | `pub fn random<S: Into<Shape>>(shape: S, distribution: Distribution, options: impl Into<TensorCreationOptions>) -> Self` — `burn-tensor-0.22.1/src/tensor/api/numeric.rs:821` |
| `arange` (**только** `Tensor<1, Int>`) | `pub fn arange(range: Range<i64>, options: impl Into<TensorCreationOptions>) -> Self` — `burn-tensor-0.22.1/src/tensor/api/int.rs:18` |
| `arange_step` (**только** `Tensor<1, Int>`) | `int.rs:30` |
| `*_like` | `zeros_like` `base.rs:248`, `ones_like` `base.rs:292`, `full_like` `base.rs:346`, `empty_like` `base.rs:193` |

`arange` для float больше нет: `Tensor::<1, Int>::arange(0..n, &dev).float()`
(grep по всему `burn-tensor-0.22.1/src` показывает `arange` только в `int.rs` и в
вызовах `Tensor::<1, Int>::arange`, напр. `burn-tensor-0.22.1/src/tensor/api/numeric.rs:908`).

### 2.2 `TensorCreationOptions` — вместо `&Device`

```
burn-tensor-0.22.1/src/tensor/api/options.rs:11
pub struct TensorCreationOptions { pub device: Device, pub dtype: Option<DType> }
```

Конверсии (проверено компилятором):

```
burn-tensor-0.22.1/src/tensor/api/options.rs:101  impl From<&Device> for TensorCreationOptions
burn-tensor-0.22.1/src/tensor/api/options.rs:118  impl From<(&Device, DType)> for TensorCreationOptions
```

⇒ `Tensor::zeros([2,3], &device)` работает как раньше; dtype задаётся как
`Tensor::zeros([2,3], (&device, DType::F64))`.
Дефолтный dtype берётся из `DeviceSettings` (не из типа!):
`burn-tensor-0.22.1/src/tensor/api/options.rs:69-88` →
`Device::settings().float_dtype / int_dtype / bool_dtype`
(`burn-std-0.22.1/src/device_settings.rs:21-30`).

### 2.3 Форма и ранг

```
burn-tensor-0.22.1/src/tensor/api/base.rs:368   pub fn dims(&self) -> [usize; D]
burn-tensor-0.22.1/src/tensor/api/base.rs:383   pub fn shape(&self) -> Shape
burn-tensor-0.22.1/src/tensor/api/base.rs:127   pub fn rank(&self) -> usize
burn-tensor-0.22.1/src/tensor/api/base.rs:136   pub fn dtype(&self) -> DType
```

`Shape::dims::<D>()` — generic по `D` (`cubecl-zspace-0.11.4/src/shape.rs:92`);
`Shape` реэкспортируется из `cubecl-zspace` (`burn-std-0.22.1/src/tensor/shape.rs:9`),
`Shape::new([..])` — `cubecl-zspace-0.11.4/src/shape.rs:59`.
Отдельного `burn_tensor::Shape` больше нет — это тип cubecl.

### 2.4 Ранг/перестановки/склейка

| Метод | Сигнатура (файл:строка) | Замечание |
|---|---|---|
| `reshape` | `pub fn reshape<const D2: usize, S: ReshapeArgs<D2>>(self, shape: S) -> Tensor<D2, K>` — `base.rs:420` | `D2` **выводится из длины массива**; `-1` допустим (`base.rs:3405`, `base.rs:3430`) |
| `flatten` | `pub fn flatten<const D2: usize, …>` — `base.rs:723` | `x.flatten::<2>(0, 2)` |
| `squeeze` | `pub fn squeeze<const D2: usize>(self) -> Tensor<D2, K>` — `base.rs:765` | удаляет все оси длиной 1 |
| `squeeze_dim` | `pub fn squeeze_dim<const D2: usize>(self, dim: impl AsIndex) -> Tensor<D2, K>` — `base.rs:813` | `D2 = D-1`, ось обязана быть размера 1 (иначе **runtime panic**, проверено) |
| `squeeze_dims` | `base.rs:861` | |
| `unsqueeze` | `pub fn unsqueeze<const D2: usize>(self) -> Tensor<D2, K>` — `base.rs:933` | `D2 = D+1`, вставляет ось в позицию 0 |
| **`unsqueeze_dim`** | `pub fn unsqueeze_dim<const D2: usize>(self, dim: impl AsIndex) -> Tensor<D2, K>` — `base.rs:963` | **существует**, `D2 = D+1`, `dim` — в новой нумерации |
| `unsqueeze_dims` | `base.rs:1000` | |
| `permute` | `pub fn permute<Dim>(self, axes: [Dim; D]) -> Tensor<D, K>` — `base.rs:544` | |
| `swap_dims` | `pub fn swap_dims<Dim1, Dim2>(self, dim1: Dim1, dim2: Dim2) -> Tensor<D, K>` — `base.rs:500` | |
| `movedim` | `base.rs:607` | |
| `transpose` | `pub fn transpose(self) -> Tensor<D, K>` — `base.rs:457` | меняет **две последние** оси |
| `t` | `base.rs:463` | |
| `flip` | `base.rs:675` | |
| `roll` / `roll_dim` | `base.rs:1153` / `base.rs:1082` | |
| `stack` | `pub fn stack<const D2: usize>(tensors: Vec<Tensor<D, K>>, dim: impl AsIndex) -> Tensor<D2, K>` — `base.rs:2628` | нужен turbofish `::<D+1>` |
| `cat` | `pub fn cat(tensors: Vec<Self>, dim: impl AsIndex) -> Self` — `base.rs:2574` | `Tensor::cat(vec![a, b], 0)` |
| `iter_dim` | `pub fn iter_dim(self, dim: impl AsIndex) -> DimIter<D, K>` — `base.rs:2660` | |
| `pad` | `pub fn pad(self, padding: impl IntoPadding<D>, mode: impl Into<PadMode>) -> Self` — `burn-tensor-0.22.1/src/tensor/api/pad.rs:129` | |
| `slice` | `pub fn slice<S>(self, slices: S) -> Self` — `base.rs:1341` | работает с `s![…]` |
| `slice_assign`, `slice_fill`, `slice_dim` | `base.rs:1426`, `:1509`, `:1577` | |
| `select`, `select_assign`, `gather`, `scatter` | `base.rs:1687`, `:1754`, `:1902`, `:1970` | |

`pad` принимает `[(before, after); N]` (`N <= D`), `&[(usize,usize)]`, `Vec<(usize,usize)>`
или обратно-совместимый кортеж `(left, right, top, bottom)` — `pad.rs:18`, `:35`, `:45`, `:62`.
`mode` — `PadMode::{Constant(f32), Reflect, Edge}` (`burn-std-0.22.1/src/ops.rs:570`),
причём есть `impl<E: ElementConversion> From<E> for PadMode`
(`burn-std-0.22.1/src/ops.rs:600`), т.е. `x.pad([(1,1),(0,0)], 0.0)` компилируется (проверено).

### 2.5 Математика (`Float`)

| Операция | Файл:строка |
|---|---|
| `.add/.sub/.mul/.div/.neg` (+ `_scalar`/`_elem`) | `numeric.rs:39`, `:90`, `:241`, `:141`, `:287` |
| `.abs` | `numeric.rs:631` |
| `.sum() -> Tensor<1, K>`, `.mean() -> Tensor<1, K>`, `.prod()` | `numeric.rs:338`, `:321`, `:498` |
| `.sum_dim(dim) -> Self`, `.mean_dim(dim) -> Self` (**ось сохраняется размером 1**) | `numeric.rs:418`, `:364` |
| `.max() -> Tensor<1, K>`, `.min()` | `orderable.rs:642`, `:840` |
| `.argmax(dim) -> Tensor<D, Int>`, `.argmin(dim)` | `orderable.rs:594`, `:820` |
| `.matmul(other) -> Self` | `numeric.rs:841` |
| `.exp`, `.log`, `.log1p`, `.sqrt`, `.square` | `float.rs:883`, `:899`, `:891`, `:905`, `:875` |
| `.tanh`, `.erf`, `.powf` | `float.rs:985`, `:51`, `:735` |
| `.clamp(min,max)`, `.clamp_min`, `.clamp_max` | `orderable.rs:994`, `:1027`, `:1056` |
| `.min_pair(other)`, `.max_pair(other)` | `orderable.rs:958`, `:720` |
| `.tril(diagonal: i64)`, `.triu(diagonal: i64)` | `numeric.rs:708`, `:666` |
| `.equal`, `.not_equal`, `.equal_elem`, `.not_equal_elem` | `base.rs:2464`, `:2491`, `:2541`, `:2546` |
| `.greater`, `.greater_equal`, `.lower`, `.lower_equal` | `orderable.rs:384`, `:407`, `:430`, `:453` |
| `..._elem` / `..._scalar` варианты | `orderable.rs:475`–`:562`, `base.rs:2513`–`:2535` |
| `.mask_where(mask: Tensor<D,Bool>, value: Self)` | `base.rs:1795` |
| `.mask_fill(mask, value)`, `.mask_select(mask)` | `base.rs:1820`, `:1864` |
| `.is_close`, `.all_close`, `.is_nan`, `.is_finite`, `.is_inf` | `float.rs:499`, `:560`, `:584`, `:652`, `:630` |
| `.float()` (`Int`→`Float`, `Bool`→`Float`) | `int.rs:69`, `bool.rs:82` |
| `.int()` (`Float`→`Int`, `Bool`→`Int`) | `float.rs:138`, `bool.rs:61` |
| `.cast(target)` | `float.rs:322`, `int.rs:192`, `bool.rs:107` |
| `.detach()`, `.require_grad()`, `.is_require_grad()` | `float.rs:332`, `:348`, `:357` |
| `.into_scalar::<E>()`, `.try_into_scalar::<E>()` | `base.rs:3031`, `:3052` |
| `.into_data()`, `.to_data()`, `.try_into_data()` | `base.rs:2075`, `:2118`, `:2097` |
| `.device()`, `.to_device(&Device)` | `base.rs:1631`, `:1663` |
| `.extract()`, `.inplace(f)` | `base.rs:105`, `:121` |
| `Bool`: `.bool_not`, `.bool_and`, `.bool_or`, `.bool_xor`, `.nonzero`, `.argwhere` | `bool.rs:123`, `:148`, `:173`, `:199`, `:224`, `:271` |
| `Bool`-маски: `tril_mask`, `triu_mask`, `diag_mask` | `bool.rs:381`, `:350`, `:412` |

### 2.6 ВНИМАНИЕ: активации-методы удалены

В 0.22 у `Tensor` **больше нет** методов `.sigmoid()`, `.softmax(dim)`,
`.log_softmax(dim)`, `.relu()`, `.gelu()`, `.silu()` — только свободные функции.
Проверено компилятором:

```
error[E0599]: no method named `sigmoid` found for struct `burn::Tensor<D, K>`
error[E0599]: no method named `softmax` found for struct `burn::Tensor<D, K>`
```

`.relu()` есть, но `pub(crate)` — `burn-tensor-0.22.1/src/tensor/api/float.rs:378`
(`pub(crate) fn relu`), т.е. пользователю недоступен.

Набор функций — `burn::tensor::activation` (`burn-tensor-0.22.1/src/tensor/activation/base.rs`):

```
:14   pub fn relu<const D: usize>(tensor: Tensor<D>) -> Tensor<D>
:22   hardtanh          :29  tanhshrink       :38  relu6            :66  leaky_relu
:93   gelu              :112 gelu_approximate :148 prelu            :188 softmax<const D>(tensor, dim: impl AsIndex)
:211  softmin           :256 softplus          :272 softplus_with_threshold
:327  quiet_softmax     :364 log_softmax       :382 sigmoid        :397 hard_sigmoid
:412  log_sigmoid       :427 silu              :445 hard_swish     :466 mish
:471  tanh              :493 elu               :522 celu           :554 selu
:584  thresholded_relu  :601 threshold         :620 glu            :645 softsign
:670  hard_shrink       :696 soft_shrink       :722 shrink
```

Модульные активации `burn::nn::*` остались и расширились
(`burn-nn-0.22.1/src/activation/mod.rs:57-84`):
`Activation` (wrapper), `Celu, Elu, Gelu, Glu, HardShrink, HardSigmoid, HardSwish, HardTanh,
LeakyRelu, LogSigmoid, Mish, PRelu, Relu, Relu6, RReLU, Selu, Shrink, Sigmoid, Silu,
SoftShrink, Softplus, Softsign, SwiGlu, Tanh, TanhShrink, Threshold, ThresholdedRelu`.
Пример: `Relu::new()` + `forward(Tensor<D>) -> Tensor<D>` — `burn-nn-0.22.1/src/activation/relu.rs:15`, `:24`.

### 2.7 `ElementConversion`, скаляры, `TensorData`

`ElementConversion` **не изменился** (был и остался в prelude):

```
burn-std-0.22.1/src/element/base.rs:43
pub trait ElementConversion {
    fn from_elem<E: ToElement>(elem: E) -> Self;   // :53
    fn elem<E: Element>(self) -> E;                // :56
}
```

`ToElement` тоже в prelude (`burn-core-0.22.1/src/lib.rs:110` — `cast::ToElement`).

`TensorData` (проверено компилятором):

```
burn-std-0.22.1/src/data/tensor/base.rs:170   pub fn new<E: Element, S: Into<Shape>>(value: Vec<E>, shape: S) -> Self
burn-std-0.22.1/src/data/tensor/base.rs:297   pub fn shape(&self) -> &Shape
burn-std-0.22.1/src/data/tensor/base.rs:302   pub fn dtype(&self) -> DType
burn-std-0.22.1/src/data/tensor/base.rs:354   pub fn as_slice<E: Element>(&self) -> Result<&[E], DataError>
burn-std-0.22.1/src/data/tensor/base.rs:394   pub fn rank(&self) -> usize
burn-std-0.22.1/src/data/tensor/base.rs:399   pub fn num_elements(&self) -> usize
burn-std-0.22.1/src/data/tensor/conversion.rs:48   pub fn to_vec<E: Element>(&self) -> Result<Vec<E>, DataError>   // deprecated
burn-std-0.22.1/src/data/tensor/conversion.rs:64   pub fn try_to_vec<E: Element>(&self) -> Result<Vec<E>, DataError>
burn-std-0.22.1/src/data/tensor/conversion.rs:104  pub fn iter<E: Element>(&self) -> Box<dyn Iterator<Item = E> + '_>
burn-std-0.22.1/src/data/tensor/conversion.rs:234  pub fn convert<E: Element>(self) -> Self
burn-std-0.22.1/src/data/tensor/conversion.rs:272  pub fn try_cast(self, dtype: DType) -> Result<TensorData, DataError>
burn-std-0.22.1/src/data/compare.rs:317   pub fn assert_approx_eq<F: Float + Element>(&self, other: &Self, tolerance: Tolerance<F>)
burn-std-0.22.1/src/data/compare.rs:381   pub fn assert_within_range<E: ElementOrdered>(&self, range: Range<E>)
```

`Tolerance` — `burn-std-0.22.1/src/data/compare.rs:29`, `Default` = `balanced()`
(`burn-std-0.22.1/src/data/compare.rs:34-38`), плюс `Tolerance::strict()` (`:42`).

```rust
use burn::tensor::Tolerance;

// ElementConversion — как в 0.21
let k: f64 = 3.0f32.elem::<f64>();
let w: f32 = f32::from_elem(1.0 / 3.0f64.sqrt());

// скаляр из тензора
let t: Tensor<1> = Tensor::ones([1], device);
let a: f32 = t.clone().into_scalar::<f32>();   // ← ПРЕДПОЧТИТЕЛЬНО
let b: f32 = t.clone().into_scalar();          // тоже ок, выводится из аннотации

// TensorData
let td: TensorData = t.clone().into_data();
let v: Vec<f32> = td.clone().try_to_vec::<f32>().unwrap();
let s: &[f32]  = td.as_slice::<f32>().unwrap();
let _ = (td.rank(), td.num_elements(), td.dtype(), td.shape().clone());
let td2 = TensorData::new(vec![1.0f32, 2.0], [1, 2]);
td2.assert_approx_eq::<f32>(&td2, Tolerance::default());
td2.assert_within_range(0.0f32..3.0f32);
```

⚠️ **Найденная поломка (проверено компилятором).** Паттерн
`.into_scalar().elem::<f32>()` в 0.22 **не выводит тип**:

```
error[E0282]: type annotations needed
   |
 7 |     let _diff: f32 = (a - r).abs().max().into_scalar().elem::<f32>();
   |                                          ^^^^^^^^^^^ cannot infer type of the type parameter `E`
```

Замена: `.into_scalar::<f32>()` (без `.elem()`).
У нас это встречается **2 раза**, оба в `#[cfg(test)]`:
`crates/si-model/src/nn/gdn2/chunkwise.rs:214` и
`crates/si-model/src/nn/gdn2/recurrent.rs:141`.

---

## 3. Autodiff в 0.22.1

- **Включается на устройстве**, а не типом: `Device::autodiff()`
  (`burn-tensor-0.22.1/src/device.rs:506`), проверка `Device::is_autodiff()` (`:730`).
- Тип `Autodiff<B>` в модели **не участвует** (остался в `burn-autodiff` как декоратор
  бэкенда — `burn-autodiff-0.22.1/src/backend.rs:24`).
- `backward()` возвращает **конкретный** `burn::tensor::Gradients`, а не
  `<B as AutodiffBackend>::Gradients`:

```
burn-tensor-0.22.1/src/tensor/api/autodiff.rs:26
pub struct Gradients { blob: gradients_opaque::Opaque }

burn-tensor-0.22.1/src/tensor/api/autodiff.rs:51
impl<const D: usize> Tensor<D> {
:74     pub fn backward(&self) -> Gradients
:88     pub fn grad(&self, grads: &Gradients) -> Option<Tensor<D>>
:96     pub fn grad_remove(&self, grads: &mut Gradients) -> Option<Tensor<D>>
:106    pub fn grad_replace(&self, grads: &mut Gradients, grad: Tensor<D>)
:119    pub fn is_tracked(&self) -> bool
```

`backward()` **паникует**, если тензор не tracked:

```
burn-tensor-0.22.1/src/tensor/api/autodiff.rs:75-79
        assert!(
            self.is_tracked(),
            "Tensor::backward requires a tracked autodiff tensor; call Tensor::autodiff().require_grad() on the source leaf before computing the output"
        );
```

Также документировано: **`retain_graph` нет** — граф потребляется
(`burn-tensor-0.22.1/src/tensor/api/autodiff.rs:64-72`).

Kind-aware переключение контекста (`K: Autodiff`):

```
burn-tensor-0.22.1/src/tensor/api/autodiff.rs:163  impl<const D: usize, K: Autodiff> Tensor<D, K>
:169   pub fn is_autodiff(&self) -> bool
:183   pub fn inner(self) -> Tensor<D, K>            // снять autodiff-обёртку
:198   pub fn without_autodiff(self) -> Self
:216   pub fn autodiff(self) -> Self                 // обернуть в autodiff на месте
:238   pub fn from_inner(inner: Tensor<D, K>) -> Self
:244   pub fn gradient_checkpointing_strategy(&self) -> Option<GradientCheckpointingStrategy>
:264   pub fn with_gradient_checkpointing_strategy(…)
```

`require_grad` / `detach` живут в `impl<const D: usize> Tensor<D>` (только Float!):
`burn-tensor-0.22.1/src/tensor/api/float.rs:348` / `:332`.
`require_grad` **паникует**, если autodiff не включён на устройстве
(`burn-tensor-0.22.1/src/tensor/api/float.rs:339-347`).

Про kind-параметры: `Tensor<D, K>` остался, но `K` — это `Float`/`Int`/`Bool`, а не
`Autodiff<B>`; «autodiff-ность» — свойство `Device`, а не типа. Поэтому конструкций вида
`Tensor<B, D, Float>` или `Tensor<Autodiff<B>, D>` больше не существует.

---

## 4. `burn-nn` 0.22.1: derive `Module`, `Param`

### 4.1 `#[derive(Module)]` — атрибуты

Из doc-макроса (`burn-derive-0.22.1/src/lib.rs:18-20, 32-80`):

- `#[module(skip)]` — исключить поле из обхода параметров, чекпоинтов, `to_device`,
  train/valid-переходов. Требования: `Debug + Clone + Send`
  (`burn-derive-0.22.1/src/lib.rs:69-71`). Нельзя ставить на `Param` и на поле с
  generic-границей `Module` (`burn-derive-0.22.1/src/module/codegen_struct.rs:421-423`).
- `#[module(custom_display)]` — отключить авто-`ModuleDisplay`
  (`burn-derive-0.22.1/src/module/codegen.rs:183-188`).
- **Ломающее изменение:** «Unlike 0.21, unknown concrete types are not automatically
  skipped» (`burn-derive-0.22.1/src/lib.rs:46-49`). В 0.21 незнакомые конкретные типы
  молча пропускались, в 0.22 — ошибка компиляции, нужен `#[module(skip)]`.
- Константы распознаются **синтаксически**: `usize`, `f32`, `bool`, `String`,
  `Option<usize>`, `Vec<f32>` (`burn-derive-0.22.1/src/lib.rs:44-46`).
- Generic-параметры по умолчанию считаются под-модулями
  (`burn-derive-0.22.1/src/lib.rs:52-56`).
- Derive **не** генерирует `Default` и **не** генерирует `new` — конструктор пишется
  руками через `*Config::init(&device)`.

### 4.2 `#[derive(Config)]`

Генерирует `new(...)` для обязательных полей и `with_*` для полей с
`#[config(default = …)]` / `Option<…>` (`burn-derive-0.22.1/src/lib.rs:21-23`).
Атрибута `#[config(device)]` **не найдено** — в `burn-derive-0.22.1/src/config/*`
нет обработки `device`. Устройство передаётся только в `Config::init(&device)`.
Пример: `LinearConfig::new(d_input, d_output).with_bias(false).init(&device)`
(`burn-nn-0.22.1/src/modules/linear.rs:15`, `:59`).

### 4.3 `impl`-блоки: `<B>` больше нет, `self.weight.val()`

```
burn-nn-0.22.1/src/modules/linear.rs:47
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct Linear {
    pub weight: Param<Tensor<2>>,
    pub bias: Option<Param<Tensor<1>>>,
}

burn-nn-0.22.1/src/modules/linear.rs:57
impl LinearConfig {
    pub fn init(&self, device: &Device) -> Linear { ... }   // :59

burn-nn-0.22.1/src/modules/linear.rs:133
impl Linear {
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        let weight = self.weight.val();          // :134
        let [d_input, _] = weight.dims();        // :135
        assert_shape!(input, [.., d_input]);     // :136
        linear(input, weight, self.bias.as_ref().map(|b| b.val()))
    }
}
```

Правило: **`impl Linear`** (без generic), доступ к значению параметра — `.val()`.

### 4.4 `Param<T>`

```
burn-core-0.22.1/src/module/param/base.rs:117
pub struct Param<T: ParameterValue> { pub id: ParamId, /* private */ }
```

Ключевые методы:

```
burn-core-0.22.1/src/module/param/base.rs:232  pub trait ParameterValue: sealed::Sealed + Clone + Debug + Send {}
burn-core-0.22.1/src/module/param/base.rs:238  pub trait Parameter: ParameterValue { is_require_grad / set_require_grad / device / shape / load_to_device }
burn-core-0.22.1/src/module/param/base.rs:291  pub fn initialized(id: ParamId, value: T) -> Self
burn-core-0.22.1/src/module/param/base.rs:310  pub fn val(&self) -> T
burn-core-0.22.1/src/module/param/base.rs:319  pub fn base(&self) -> T
burn-core-0.22.1/src/module/param/base.rs:327  pub fn is_initialized(&self) -> bool
burn-core-0.22.1/src/module/param/base.rs:332  pub fn into_value(self) -> T
burn-core-0.22.1/src/module/param/base.rs:341  pub fn consume(self) -> (ParamId, T, ParamMapper<T>)
burn-core-0.22.1/src/module/param/base.rs:357  pub fn map<F: FnOnce(T) -> T>(self, func: F) -> Self
burn-core-0.22.1/src/module/param/base.rs:389  pub fn uninitialized<F>(id, init, device, is_require_grad, shape) -> Self
burn-core-0.22.1/src/module/param/base.rs:450  pub fn load_mapper(…)
burn-core-0.22.1/src/module/param/base.rs:457  pub fn save_mapper(…)
burn-core-0.22.1/src/module/param/base.rs:468  pub fn init_mapper(…)
```

Tensor-специфичные конструкторы:

```
burn-core-0.22.1/src/module/param/tensor.rs:129  pub fn from_tensor(value: Tensor<D>) -> Self
burn-core-0.22.1/src/module/param/tensor.rs:139  pub fn from_data<T: Into<TensorData>>(data: T, device: &Device) -> Self
burn-core-0.22.1/src/module/param/flag.rs:68     pub fn from_bool(value: bool) -> Self     // Param<Flag>
```

`Param<T>` **не реализует `Default`** (`Default` есть только у `ParamMapper` —
`burn-core-0.22.1/src/module/param/base.rs:183`) ⇒ `#[derive(Default)]` на модуле
с параметрами не компилируется (проверено). Модель создаётся через `Config::init(&device)`.

### 4.5 Трейт `Module` — что есть в 0.22

```
burn-core-0.22.1/src/module/base.rs:162  pub trait Module: Clone + Send + core::fmt::Debug {
:168   fn collect_devices(&self, devices: Devices) -> Devices
:175   fn devices(&self) -> Devices
:191   fn fork(self, device: &Device) -> Self
:206   fn to_device(self, device: &Device) -> Self
:216   fn set_require_grad(self, require_grad: bool) -> Self
:238   fn set_require_grad_group(…)
:267   fn no_grad(self) -> Self
:289   fn freeze(self) -> Self
:309   fn unfreeze(self) -> Self
:377   fn train(self) -> Self
:395   fn valid(&self) -> Self
:414   fn materialize(self) -> Self
:418   fn num_params(&self) -> usize
:429   fn visit<Visitor: ModuleVisitor>(&self, visitor: &mut Visitor)
:432   fn map<Mapper: ModuleMapper>(self, mapper: &mut Mapper) -> Self
:455   fn apply_reparameterization<R>(…)
:470   fn apply_lora(self, lora: Lora)
:498   fn into_record(self) -> crate::store::ModuleRecord
:527   fn try_load_record(…)
:542   fn load_record(self, record: crate::store::ModuleRecord) -> Self
:555   fn save_file<P: AsRef<std::path::Path>>(self, path: P) -> Result<(), RecordError>
:569   fn load_file<P: AsRef<std::path::Path>>(self, path: P) -> Self
:582   fn try_load_file<P: AsRef<Path>>(…)
```

`AutodiffModule` **не найдено** (grep по `burn-core-0.22.1/src/module/` пуст).
Роль «валидационной» модели играет `valid()` (`:395`).

---

## 5. `burn-nn`: слои, которые нам нужны

### 5.1 `Linear` / `LinearConfig`

```
burn-nn-0.22.1/src/modules/linear.rs:16   pub struct LinearConfig { d_input, d_output, bias=true, initializer, layout }
burn-nn-0.22.1/src/modules/linear.rs:34   pub enum LinearLayout { Row, Col }
burn-nn-0.22.1/src/modules/linear.rs:47   pub struct Linear { weight: Param<Tensor<2>>, bias: Option<Param<Tensor<1>>> }
burn-nn-0.22.1/src/modules/linear.rs:59   pub fn init(&self, device: &Device) -> Linear
burn-nn-0.22.1/src/modules/linear.rs:133  pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D>
```

Дефолтный инициализатор:
`Initializer::KaimingUniform { gain: 1.0/sqrt(3.0), fan_out_only: false }` — `linear.rs:27-29`.

⚠️ `Linear::forward` **не** требует строго `Tensor<2>`: он generic по `D` и работает по
последней оси — вход `[..., d_input]`, выход `[..., d_output]`, иначе `assert_shape!`
паникует (`burn-nn-0.22.1/src/modules/linear.rs:134-136`). То есть
`Tensor<2>`, `Tensor<3>` и `Tensor<4>` допустимы, если последняя ось `== d_input`.

### 5.2 `Embedding` / `EmbeddingConfig`

```
burn-nn-0.22.1/src/modules/embedding.rs:15  pub struct EmbeddingConfig { n_embedding, d_model, initializer }
burn-nn-0.22.1/src/modules/embedding.rs:30  pub struct Embedding { weight: Param<Tensor<2>> }   // [n_embedding, d_model]
burn-nn-0.22.1/src/modules/embedding.rs:54  pub fn init(&self, device: &Device) -> Embedding
burn-nn-0.22.1/src/modules/embedding.rs:72  pub fn forward(&self, input: Tensor<2, Int>) -> Tensor<3>
```

**Ранг и dtype индексов фиксированы: `Tensor<2, Int>` → `Tensor<3>`.**
Дефолтный инициализатор — `Initializer::Normal { mean: 0.0, std: 1.0 }`
(`burn-nn-0.22.1/src/modules/embedding.rs:21`).
Свободная функция: `burn::tensor::module::embedding(weight: Tensor<2>, indices: Tensor<2, Int>) -> Tensor<3>`
(использование — `embedding.rs:11`, `:73`).

### 5.3 `RmsNorm` / `RmsNormConfig`

```
burn-nn-0.22.1/src/modules/norm/rms.rs:16  pub struct RmsNormConfig { d_model, epsilon=1e-5 }
burn-nn-0.22.1/src/modules/norm/rms.rs:30  pub fn init(&self, device: &Device) -> RmsNorm
burn-nn-0.22.1/src/modules/norm/rms.rs:56  pub struct RmsNorm { pub gamma: Param<Tensor<1>>, pub epsilon: f64 }
burn-nn-0.22.1/src/modules/norm/rms.rs:76  pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D>
```

Формула (важно для сверки с нашей математикой):

```
burn-nn-0.22.1/src/modules/norm/rms.rs:44-49
/// `Y = X / sqrt(mean(X^2) + eps) * gamma`
```

Реализация (`burn-nn-0.22.1/src/modules/norm/rms.rs:77-86`):

```rust
let [d_model] = self.gamma.shape().dims();
assert_shape!(x, [.., d_model]);
let dtype = x.dtype();
let rms = (x.clone().cast(DType::F32).square().mean_dim(D - 1) + self.epsilon).sqrt();
(x / rms.cast(dtype)) * self.gamma.val().unsqueeze()
```

⇒ **`eps` стоит ВНУТРИ корня под mean, а `gamma` умножается СНАРУЖИ**; нормировка
считается в `F32` независимо от dtype входа. `gamma` инициализируется `Initializer::Ones`
(`rms.rs:33`). Смещения (`beta`) у `RmsNorm` **нет**.

### 5.4 `LayerNorm` / `LayerNormConfig`

```
burn-nn-0.22.1/src/modules/norm/layer.rs:20  pub struct LayerNormConfig { d_model, epsilon=1e-5, bias=true }
burn-nn-0.22.1/src/modules/norm/layer.rs:44  pub struct LayerNorm { gamma: Param<Tensor<1>>, beta: Option<Param<Tensor<1>>>, epsilon: f64 }
burn-nn-0.22.1/src/modules/norm/layer.rs:55  pub fn init(&self, device: &Device) -> LayerNorm
burn-nn-0.22.1/src/modules/norm/layer.rs:84  pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D>
```

`Y = norm(X) * γ + β` (`layer.rs:34-40`); при `bias = false` β = `None`.
Есть авто-расширение dtype для аккумуляции (`layer.rs:99-113`).

### 5.5 `Dropout` / `DropoutConfig`

```
burn-nn-0.22.1/src/modules/dropout.rs:9   pub struct DropoutConfig { prob: f64 }
burn-nn-0.22.1/src/modules/dropout.rs:24  pub struct Dropout { pub prob: f64, pub training: Param<Flag> }
burn-nn-0.22.1/src/modules/dropout.rs:35  pub fn init(&self) -> Dropout        // ВНИМАНИЕ: БЕЗ device
burn-nn-0.22.1/src/modules/dropout.rs:58  pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D>
```

`init()` **не принимает устройство**. Модуль сам выключается, если
`!self.training.is_enabled() || !input.device().is_autodiff() || self.prob == 0.0`
(`dropout.rs:65-68`), т.е. на не-autodiff устройстве dropout — no-op.
`prob` обязан быть в `[0, 1)` (`dropout.rs:36-42`).

### 5.6 `SwiGlu` / `SwiGluConfig`

```
burn-nn-0.22.1/src/activation/swiglu.rs:13  pub struct SwiGluConfig { d_input, d_output, bias=false, initializer, layout }
burn-nn-0.22.1/src/activation/swiglu.rs:39  pub struct SwiGlu { linear_inner: Linear, linear_outer: Linear }
burn-nn-0.22.1/src/activation/swiglu.rs:67  pub fn init(&self, device: &Device) -> SwiGlu
burn-nn-0.22.1/src/activation/swiglu.rs:90  pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D>
```

`SwiGLU(x) = Swish(W_inner x + b_inner) * (W_outer x + b_outer)` (`swiglu.rs:31-33`),
в коде `silu(x_inner) * x_outer` (`swiglu.rs:91-95`). Bias по умолчанию **false**.

> NB: у нас в `si-model/src/nn/mlp.rs` свой `SwiGlu<B>`. Семантика совпадает
> (silu на внутренней ветви), но теперь можно взять `burn::nn::SwiGlu` без generic.

### 5.7 `PositionalEncoding`

```
burn-nn-0.22.1/src/modules/pos_encoding.rs:16   pub struct PositionalEncodingConfig { max_sequence_size=5_000, d_model, max_timescale=10_000 }
burn-nn-0.22.1/src/modules/pos_encoding.rs:45   pub struct PositionalEncoding { pub sinusoids: Tensor<3>, pub max_sequence_size: usize, pub max_timescale: usize }
burn-nn-0.22.1/src/modules/pos_encoding.rs:73   pub fn init(&self, device: &Device) -> PositionalEncoding
burn-nn-0.22.1/src/modules/pos_encoding.rs:103  pub fn forward(&self, input: Tensor<3>) -> Tensor<3>
burn-nn-0.22.1/src/modules/pos_encoding.rs:133  pub fn generate_sinusoids(length, d_model, max_timescale, device: &Device) -> Tensor<2>
```

`sinusoids` — `Tensor<3>` (не `Param`!), `forward` берёт `slice` по `[batch, seq, d]`
и складывает (`pos_encoding.rs:104-120`).

### 5.8 `Conv2d` (нужен для `si-model/src/vision/`: патчи SigLIP-2 и проектор)

```
burn-nn-0.22.1/src/modules/conv/conv2d.rs:18   pub struct Conv2dConfig { channels: [usize;2], kernel_size: [usize;2], stride=[1,1], dilation=[1,1], groups=1, padding=PaddingConfig2d::Valid, bias=true, initializer }
burn-nn-0.22.1/src/modules/conv/conv2d.rs:53   pub struct Conv2d { weight: Param<Tensor<4>>, bias: Option<Param<Tensor<1>>>, … }
burn-nn-0.22.1/src/modules/conv/conv2d.rs:73   pub fn init(&self, device: &Device) -> Conv2d
burn-nn-0.22.1/src/modules/conv/conv2d.rs:163  pub fn forward(&self, input: Tensor<4>) -> Tensor<4>
```

Вход **строго** `Tensor<4>` — `[batch, channels_in, height, width]`; ранг не generic.
`padding` — `PaddingConfig2d::{Same, Valid, Explicit(top,left,bottom,right)}`
(`burn-nn-0.22.1/src/padding.rs:53-62`). Всё остальное — через `Config`-сеттеры
(`with_stride`, `with_padding`, `with_bias`, `with_initializer`).

Проверено компилятором:

```rust
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::PaddingConfig2d;

// патчизация изображения (ViT-style patch embed)
let conv: Conv2d = Conv2dConfig::new([3, 64], [16, 16])
    .with_stride([16, 16])
    .with_padding(PaddingConfig2d::Valid)
    .with_bias(true)
    .init(device);
let patches: Tensor<4> = conv.forward(image);      // [b, 64, h/16, w/16]

// проектор в токены: [b, c, h, w] -> [b, c*h*w]
let y: Tensor<4> = conv.forward(patches);
let [b, c, h, w] = y.dims();
let flat: Tensor<2> = y.reshape([b, c * h * w]);
```

При `PaddingConfig2d::Same` размеры `h/w` сохраняются (с авто-асимметричным паддингом
для чётных ядер) — `burn-nn-0.22.1/src/modules/conv/conv2d.rs:34-37`.

### 5.9 `Initializer` — полный список вариантов

```
burn-nn-0.22.1/src/initializer.rs:16
pub enum Initializer {
    Constant { value: f64 },                                    // :18
    Ones,                                                       // :23
    Zeros,                                                      // :25
    Uniform { min: f64, max: f64 },                             // :27
    Normal { mean: f64, std: f64 },                             // :35
    KaimingUniform { gain: f64, fan_out_only: bool },           // :43
    KaimingNormal { gain: f64, fan_out_only: bool },            // :51
    XavierUniform { gain: f64 },                                // :61
    XavierNormal { gain: f64 },                                 // :68
    Orthogonal { gain: f64 },                                   // :75
}
```

Методы:

```
burn-nn-0.22.1/src/initializer.rs:87   pub fn init<const D: usize, S: Into<Shape>>(&self, shape: S, device: &Device) -> Param<Tensor<D>>
burn-nn-0.22.1/src/initializer.rs:100  pub fn init_with<const D: usize, S: Into<Shape>>(&self, shape: S, fan_in: Option<usize>, fan_out: Option<usize>, device: &Device) -> Param<Tensor<D>>
```

**«Единицами» и «нулями»:**

```rust
Initializer::Ones.init([d], device)                       // Param<Tensor<1>> из единиц
Initializer::Zeros.init([d], device)                      // нули
Initializer::Constant { value: 1.0 }.init([d], device)    // то же, что Ones
```

Варианта `One` (единственное число) **нет** — только `Ones`. У нас в коде
`Initializer::One` встречается 2 раза (в т.ч. `crates/si-model/src/nn/rmsnorm.rs:51`) —
это ошибка компиляции при апгрейде.

---

## 6. Оптимизаторы и градиенты (`burn-optim` 0.22.1)

```
burn-optim-0.22.1/src/optim/grads.rs:14   pub struct GradientsParams { … }
burn-optim-0.22.1/src/optim/grads.rs:28   pub fn from_grads<M: Module>(grads: Gradients, module: &M) -> Self
burn-optim-0.22.1/src/optim/grads.rs:34   pub fn from_module<M: Module>(grads: &mut Gradients, module: &M) -> Self
burn-optim-0.22.1/src/optim/grads.rs:42   pub fn from_params<M: Module>(grads: &mut Gradients, module: &M, params: &[ParamId]) -> Self
```

Нет generic `B` — `Module` уже непараметризован по бэкенду.

```
burn-optim-0.22.1/src/optim/adamw.rs:17    pub struct AdamWConfig { beta_1=0.9, beta_2=0.999, epsilon=1e-5, weight_decay, grad_clipping, amsgrad, … }
burn-optim-0.22.1/src/optim/adamw.rs:116   pub fn build(&self) -> AdamW                 // «голый» оптимизатор для with_group
burn-optim-0.22.1/src/optim/adamw.rs:140   pub fn init(&self) -> ModuleOptimizer
burn-optim-0.22.1/src/optim/adamw.rs:66    impl Optimizer for AdamW { type State<const D: usize> = AdamWState<D>; fn step<const D: usize>(…) }
```

Шаг делается у `ModuleOptimizer`, и это **inherent-метод** — трейт `Optimizer`
импортировать не нужно (проверено: `use …::Optimizer` даёт `warning: unused import`):

```
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:59   pub struct ModuleOptimizer { … }
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:163
    pub fn step<M: Module>(&mut self, lr_module: impl Into<ModuleLearningRate>, module: M, grads: GradientsParams) -> M
burn-optim-0.22.1/src/optim/module/module_optimizer.rs:173
    pub fn step_multi<M: Module>(&mut self, lr_module: impl Into<ModuleLearningRate>, module: M, grads: MultiGradientsParams) -> M
```

Рабочий шаг:

```rust
let grads = loss.backward();
let gp = GradientsParams::from_grads(grads, &model);
let mut optim = AdamWConfig::new().with_weight_decay(0.01).init();
model = optim.step(1e-3, model, gp);      // lr — первым аргументом
```

---

## 7. Сохранение/загрузка (`burn-store` 0.22.1)

`Recorder`, `Record`, `DefaultFileRecorder`, `FullPrecisionSettings` **удалены**
(grep на `Recorder` по `burn-core-0.22.1/src/` и `burn-store-0.22.1/src/` пуст).

Теперь два уровня:

1. **Простое** — методы трейта `Module`: `Module::save_file(path)`
   (`burn-core-0.22.1/src/module/base.rs:555`) и `Module::load_file(path)` (`:569`),
   формат — burnpack.
2. **Гибкое** — `ModuleSnapshot` + store-объекты (`burn::store`, feature `store`):

```
burn-store-0.22.1/src/traits.rs:51   pub trait ModuleSnapshot: Module
burn-store-0.22.1/src/traits.rs:166      fn save_into<P>(&self, store: &mut P) -> Result<(), P::Error>
burn-store-0.22.1/src/traits.rs:181      fn load_from<P>(&mut self, store: &mut P) -> Result<ApplyResult, P::Error>
burn-store-0.22.1/src/safetensors/store.rs:125  pub fn from_file(path: impl Into<PathBuf>) -> Self   // SafetensorsStore
burn-store-0.22.1/src/burnpack.rs:90            pub fn from_file<P: AsRef<Path>>(path: P) -> Self     // BurnpackStore
```

Проверено компилятором:

```rust
use burn::store::{BurnpackStore, ModuleSnapshot, SafetensorsStore};

let mut st = SafetensorsStore::from_file("model.safetensors");
model.save_into(&mut st)?;
let mut st = SafetensorsStore::from_file("model.safetensors");
model.load_from(&mut st)?;
```

Фильтры/ремап: `.with_regex(r"^encoder\..*")`, `.with_key_remapping`,
`.allow_partial(true)` — `burn-store-0.22.1/src/lib.rs:58-66`.

---

## 8. Cargo features: чем заменить `burn/ndarray`

Отдельного крейта `burn-ndarray` как основного CPU-бэкенда в 0.22 нет: CPU-бэкенды —
`flex` и `cpu` (cubecl-runtime), а `ndarray` помечен deprecated.

```
burn-tensor-0.22.1/src/lib.rs:42-44
//! - Backends: `cuda`, `rocm`, `wgpu`, `metal`, `vulkan`, `webgpu`, `cpu`, `flex`, and the
//!   deprecated `ndarray` and `tch`.
burn-0.22.1/Cargo.toml  default = ["std", "optim", …]   // БЕЗ бэкенда
burn-0.22.1/Cargo.toml  optim = ["burn-optim", "autodiff"]
```

`Device::default()` выбирает первый включённый бэкенд в порядке
CUDA → Metal → ROCm → Vulkan → WebGPU → wgpu → CPU → LibTorch → Flex → Remote → NdArray
(`burn-tensor-0.22.1/src/device.rs:54-57`); если бэкендов нет — паника с подсказкой.

Практический совет для CI: `features = ["std", "flex", "autodiff", "store"]` —
`flex` это чистый CPU-бэкенд без GPU, функционально заменяет прежний `ndarray`
(проверено: `Device::default()` → `Device<Flex(Cpu)>`).

---

## 9. Dtype-обёртки и `cast`

```
burn-std-0.22.1/src/tensor/dtype.rs:10
pub enum DType { F64, F32, Flex32, F16, BF16, I64, I32, I16, I8, U64, U32, U16, U8, Bool(BoolStore), QFloat(QuantScheme) }
burn-std-0.22.1/src/tensor/dtype.rs:140  pub enum FloatDType { F64, F32, Flex32, F16, BF16 }
burn-std-0.22.1/src/tensor/dtype.rs:234  pub enum IntDType { I64, I32, I16, I8, U64, U32, U16, U8 }
```

`cast` параметризован трейтом `Cast<D, K>` с `type OutputKind` — **тип результата
зависит от типа аргумента**, а не от значения:

```
burn-tensor-0.22.1/src/tensor/api/cast.rs:16
pub trait Cast<const D: usize, K: Basic> {
    type OutputKind: Basic;
    fn cast(tensor: Tensor<D, K>, dtype: Self) -> Tensor<D, Self::OutputKind>;
}
```

| Аргумент | Результат | Файл:строка |
|---|---|---|
| `FloatDType` из `Float` | `Tensor<D, Float>` | `cast.rs:24` |
| `IntDType` из `Float` | `Tensor<D, Int>` | `cast.rs:39` |
| `DType` из `Float` | `Tensor<D, Float>` — **только float-варианты**, иначе panic | `cast.rs:54-64` |
| `FloatDType` из `Int` | `Tensor<D, Float>` | `cast.rs:87` |
| `DType` из `Int` | `Tensor<D, Int>` — только int-варианты | `cast.rs:102-112` |

⚠️ Ловушка: `float_tensor.cast(DType::I32)` **компилируется**, но тип остаётся
`Tensor<D, Float>`, а в рантайме будет panic. Для смены kind нужен `IntDType`/`FloatDType`
(или методы `.int()` / `.float()`).

Проверено компилятором:
`let _: Tensor<2, Int> = a.cast(DType::I32);` → `expected Tensor<2, Int>, found Tensor<2>`.

---

## 10. Как получить статический ранг (generic const)

Ранг — часть типа, поэтому «получить» его = вывести из типа. Три механизма:

1. **Аннотация / возвращаемый тип:** `let x: Tensor<3> = …;`
2. **Turbofish на методах, меняющих ранг** (const-generic стоит на методе):
   `.unsqueeze::<4>()`, `.unsqueeze_dim::<4>(1)`, `.squeeze::<2>()`,
   `.squeeze_dim::<2>(0)`, `.flatten::<2>(0, 2)`, `Tensor::stack::<3>(…)`.
3. **Вывод из формы аргумента:** `reshape([a, b, c])` — `D2` выводится из длины массива
   (`burn-tensor-0.22.1/src/tensor/api/base.rs:3405`:
   `impl<const D2: usize, I: AsIndex> ReshapeArgs<D2> for [I; D2]`).

Внутри `impl`-блока с рангом `D` статически доступно `D`, например
`mean_dim(D - 1)` — `burn-nn-0.22.1/src/modules/norm/rms.rs:79`.

Runtime-значения: `x.rank()` (`base.rs:127`) и `x.dims()` (`base.rs:368` — возвращает
`[usize; D]`, длина массива проверена типом).

---

## 11. Сниппеты «было в 0.21 → стало в 0.22.1» (все компилируются)

Все фрагменты ниже собраны `cargo check` в `/tmp/probe22` (см. §13).

### 11.1 Объявление модели

```rust
// БЫЛО 0.21
// #[derive(Module, Debug)]
// pub struct Block<B: Backend> { q: Linear<B>, k: Linear<B>, n: RmsNorm<B> }
// impl<B: Backend> Block<B> {
//     pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> { ... }
// }

// СТАЛО 0.22.1
use burn::prelude::*;
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};

#[derive(Module, Debug)]
pub struct Block { q: Linear, k: Linear, n: RmsNorm }

impl Block {
    pub fn new(d: usize, device: &Device) -> Self {
        Self { q: LinearConfig::new(d, d).init(device),
               k: LinearConfig::new(d, d).init(device),
               n: RmsNormConfig::new(d).init(device) }
    }
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.n.forward(self.q.forward(x.clone()) + self.k.forward(x))
    }
}
```

### 11.2 Создание тензоров

```rust
// БЫЛО: Tensor::<B, 2>::zeros([2, 3], &device); Tensor::<B, 2, Int>::from_data(…)
// СТАЛО:
let z: Tensor<2>      = Tensor::zeros([2, 3], &device);
let o: Tensor<2>      = Tensor::ones([2, 3], &device);
let f: Tensor<2>      = Tensor::full([2, 3], 7.0, &device);
let x: Tensor<2>      = Tensor::from_floats([[1.0, 2.0], [3.0, 4.0]], &device);
let i: Tensor<2, Int> = Tensor::from_ints([[1, 2], [3, 4]], &device);
let r: Tensor<1, Int> = Tensor::arange(0..5, &device);
let d: Tensor<2>      = Tensor::from_data(TensorData::new(vec![1.0f32, 2.0], [1, 2]), &device);
let z64: Tensor<2>    = Tensor::zeros([2, 3], (&device, DType::F64));  // явный dtype
```

### 11.3 Ранг: squeeze / unsqueeze / reshape

```rust
// БЫЛО: x.unsqueeze_dim::<3>(1) — то же имя, но x: Tensor<B, 2>
let x: Tensor<2> = Tensor::zeros([2, 3], &device);                // [2,3]
let u: Tensor<3> = x.clone().unsqueeze_dim::<3>(1);               // [2,1,3]
let w: Tensor<2> = u.clone().squeeze_dim::<2>(1);                 // обратно [2,3]
let f: Tensor<1> = x.clone().flatten::<1>(0, 1);                  // [6]
let v: Tensor<4> = w.reshape([1, 2, 1, 3]);                       // D2 выводится из массива = 4
let p: Tensor<4> = v.clone().permute([3, 1, 0, 2]);
let s: Tensor<4> = v.clone().swap_dims(0, 3);
let t: Tensor<4> = v.transpose();                                 // меняет 2 последние оси
```

### 11.4 Стек по новой оси / склейка

```rust
// БЫЛО: Tensor::stack::<B, 3>(vec![a, b], 0)
let a: Tensor<2> = Tensor::ones([2, 3], &device);
let b: Tensor<2> = Tensor::zeros([2, 3], &device);
let st: Tensor<3> = Tensor::stack::<3>(vec![a.clone(), b.clone()], 0); // [2,2,3]
let cc: Tensor<2> = Tensor::cat(vec![a, b], 0);                        // [4,3]
```

### 11.5 Паддинг

```rust
// БЫЛО: x.pad((0, 0, 1, 1))
use burn::tensor::ops::PadMode;
let x: Tensor<2> = Tensor::zeros([2, 3], &device);
let p1: Tensor<2> = x.clone().pad([(0, 0), (1, 2)], PadMode::Constant(0.0)); // по осям
let p2: Tensor<2> = x.clone().pad((1, 1, 0, 0), PadMode::Constant(0.0));     // (l,r,t,b)
let p3: Tensor<2> = x.pad([(0, 0), (1, 2)], 0.0);                            // From<f32> для PadMode
```

### 11.6 Активации

```rust
// БЫЛО: x.sigmoid(); x.softmax(1); x.log_softmax(1)
use burn::tensor::activation;
let x: Tensor<2> = Tensor::zeros([2, 3], &device);
let sg: Tensor<2> = activation::sigmoid(x.clone());
let sm: Tensor<2> = activation::softmax(x.clone(), 1);      // dim: impl AsIndex, -1 тоже ок
let ls: Tensor<2> = activation::log_softmax(x.clone(), -1);
let si: Tensor<2> = activation::silu(x.clone());
let rl: Tensor<2> = activation::relu(x.clone());
// .exp() / .log() / .tanh() остались методами:
let e: Tensor<2> = x.exp();
```

### 11.7 Маски

```rust
let scores: Tensor<2> = Tensor::zeros([2, 2], &device);
let m: Tensor<2, Bool> = scores.clone().tril(0).lower_elem(1e-9);
let filled: Tensor<2>   = scores.clone().mask_where(m.clone(), Tensor::zeros([2, 2], &device));
let inf: Tensor<2>      = scores.clone().mask_fill(m.clone(), f32::NEG_INFINITY);
let inv: Tensor<2, Bool> = m.bool_not();
let keep: Tensor<2, Bool> = Tensor::<2, Bool>::tril_mask([2, 2], 0, &device); // каузальная
```

### 11.8 Автодиф

```rust
// БЫЛО: let device = Default::default(); model: Model<Autodiff<B>>
let device = Device::default().autodiff();
let x: Tensor<2> = Tensor::from_floats([[1.0, 2.0], [3.0, 4.0]], &device).require_grad();
let y = x.clone().mul(x.clone()).sum();
let grads: burn::tensor::Gradients = y.backward();
let g: Vec<f32> = x.grad(&grads).unwrap().to_data().to_vec().unwrap();
// g == [2.0, 4.0, 6.0, 8.0]  (проверено в рантайме)
```

### 11.9 Оптимизатор

```rust
// БЫЛО: AdamW::<B>::new(cfg) + Optimizer<B, M>
use burn::optim::{AdamWConfig, GradientsParams};
let grads = loss.backward();
let gp = GradientsParams::from_grads(grads, &model);
let mut optim = AdamWConfig::new().with_weight_decay(0.01).init();
model = optim.step(1e-3, model, gp);
```

### 11.10 Сохранение модели

```rust
// БЫЛО: DefaultFileRecorder::<FullPrecisionSettings>::new().record(model, path);
//       Model::<B>::new(&device).load_file(path, &recorder, …)
let p = "/tmp/model.bpk".to_string();
model.clone().save_file(p.clone())?;   // burnpack
let model = model.load_file(p);        // паникует при ошибке
// гибко: SafetensorsStore / BurnpackStore + ModuleSnapshot (см. §7)
```

---

## 12. Численная сверка формул (что подтвердил рантайм)

Запуск `/tmp/probe22` на `Device::default()` = `Flex(Cpu)`:

```
device = Device<Flex(Cpu)>  autodiff=false
dims=[2, 3, 4] rank=3 shape=Shape { dims: [2, 3, 4] }
unsqueeze<4> -> [1, 2, 3, 4]
unsqueeze_dim<4>(1) -> [2, 1, 3, 4]
squeeze_dim<3>(0) -> [2, 3, 4]
stack::<3>(0) -> [2, 2, 3]
cat(0) -> [4, 3]
pad([(1,2),(0,1)], 0.0) -> [5, 4]
grad(sum x^2) = [2.0, 4.0, 6.0, 8.0]
x/rms (x=[1,2,3,4], eps=1e-5) = [0.36514813, 0.73029625, 1.0954444, 1.4605925]
softmax([1,2,3]) = [0.09003057, 0.24472848, 0.66524094]
```

Последняя строка подтверждает формулу `RmsNorm` из §5.3:
`sqrt(mean(x²)+eps) = sqrt(7.5+1e-5) ≈ 2.7386`, `1/2.7386 ≈ 0.3651`.

Также **подтверждён runtime-panic** при неверном ранге:
`squeeze_dim::<2>(0)` на `Tensor<4>` формы `[1,2,3,4]` →
`copy_from_slice: source slice length (3) does not match destination slice length (2)`
(`burn-tensor-0.22.1/src/tensor/api/base.rs:821`).

---

## 13. Проверка компилятором

```
/tmp/probe22/Cargo.toml
[dependencies]
burn = { version = "0.22.1", features = ["std", "autodiff", "flex", "store"] }
```

`cargo check` — чисто (только warning'и про unused), `cargo run --bin smoke` работает.
Покрыто:

- `src/main.rs` — `#[derive(Module)]` с 9 под-модулями + `#[module(skip)]`;
  creation / `TensorCreationOptions`; ранг / squeeze / unsqueeze / permute / flatten /
  slice / `s!` / `assert_shape!` / `debug_assert_shape!`; stack / cat / pad; вся
  математика §2.5; dtype-конверсии; autodiff; train-step с `AdamWConfig` +
  `GradientsParams`; `save_file` / `load_file`.
- `src/bin/migrated.rs` — «продакшн-подобные» миграции: свой `ModulatedRmsNorm`,
  state-структура с тензорами, `read_scalar`, батчер с паддингом, causal-маска через
  `tril_mask`, chunkwise `reshape`/`swap_dims`, `Initializer::Ones/Zeros/Constant`,
  `BurnpackStore` / `SafetensorsStore` + `ModuleSnapshot`, train-step.
- `src/bin/smoke.rs` — рантайм-проверка форм и численности (§12).
- `src/bin/snips.rs` — дословно сниппеты §11.2–§11.7 (каждый — отдельная функция).
- `src/bin/s27.rs` — `ElementConversion`, `into_scalar`, `TensorData`, `Tolerance`,
  `Int`→`Float` конверсии (§2.7).
- `src/bin/s27b.rs` — негативная проверка `.into_scalar().elem::<f32>()` (E0282).

Отрицательные проверки (что НЕ компилируется / удалено):

```
error[E0599]: no method named `sigmoid` found for struct `burn::Tensor<D, K>`
error[E0599]: no method named `softmax` found for struct `burn::Tensor<D, K>`
error[E0599]: no method named `float` found for struct `burn::Tensor<2>`   // .float() только у Int/Bool
error[E0747]: type provided when a constant was expected                  // Tensor::<Autodiff<..>, 2>
error[E0277]: the trait bound `Param<burn::Tensor<2>>: Default` is not satisfied
error[E0425]: cannot find type `NdArray` in module `burn::backend`        // без feature "ndarray"
error[E0282]: type annotations needed                                    // .into_scalar().elem::<f32>()
```

---

## 14. Готовые замены для нашего кода

Затронутые файлы (по факту `grep` по `crates/`):
`si-model/src/{lib.rs,state.rs,model.rs}`,
`si-model/src/nn/{mlp,attention,rmsnorm,dca,block,loop_core}.rs`,
`si-model/src/nn/gdn2/{mod,conv,chunkwise,recurrent}.rs`,
`si-model/src/vision/mod.rs`,
`si-train/src/{trainer,grpo,checkpoint,data_loader}.rs`,
`si-eval/src/harness.rs`,
`si-cli/src/{backend.rs,commands/export.rs}`.

Масштаб (число вхождений): `Tensor<B,` — 136, `B::Device` — 36, `impl<…: Backend>` — 28,
`AutodiffBackend` — 9, `NdArray` — 10, `Recorder` — 9, `DefaultFileRecorder` — 5,
`Autodiff<` — 3, `AutodiffModule` — 2, `Initializer::One` — 2.

### 14.1 Импорты и типы

| Старое (0.21) | Новое (0.22.1) | Файл:строка-подтверждение |
|---|---|---|
| `use burn::tensor::backend::Backend;` | **удалить** | трейт нужен только авторам бэкендов: `burn-backend-0.22.1/src/backend/base.rs:116` |
| `use burn::tensor::backend::AutodiffBackend;` | **удалить** | `burn-backend-0.22.1/src/backend/base.rs:373` |
| `use burn::module::AutodiffModule;` | **удалить**, использовать `Module::valid()` | `burn-core-0.22.1/src/module/base.rs:395` |
| `use burn::nn::optim::{AdamW, AdamWConfig, GradientsParams, Optimizer};` | `use burn::optim::{AdamWConfig, GradientsParams};` | `burn-optim-0.22.1/src/optim/grads.rs:14`, `burn-optim-0.22.1/src/optim/adamw.rs:17` |
| `struct X<B: Backend>` | `struct X` | `burn-core-0.22.1/src/module/base.rs:162` (`Module` без generic) |
| `impl<B: Backend> X<B>` | `impl X` | `burn-nn-0.22.1/src/modules/linear.rs:133` |
| `impl<B: AutodiffBackend> Trainer<B>` | `impl Trainer` | `burn-optim-0.22.1/src/optim/module/module_optimizer.rs:163` |

### 14.2 Тензоры

| Старое | Новое | Подтверждение |
|---|---|---|
| `Tensor<B, 3>` | `Tensor<3>` | `burn-tensor-0.22.1/src/tensor/api/base.rs:76` |
| `Tensor<B, 2, Int>` | `Tensor<2, Int>` | там же |
| `Tensor<B, 1, Bool>` | `Tensor<1, Bool>` | там же |
| `&B::Device` | `&Device` | `burn-tensor-0.22.1/src/device.rs:97` |
| `B::Device::default()` / `Default::default()` | `Device::default()` | `burn-tensor-0.22.1/src/device.rs:126` |
| `burn::backend::Autodiff<B>` в типе модели | ничего (только `device.autodiff()`) | `burn-tensor-0.22.1/src/device.rs:506` |
| `burn::backend::NdArray` | `Device::default()` или `Device::flex()` | `device.rs:364`, `:375` |
| `Tensor::<B, 2>::zeros([n, m], &d)` | `Tensor::zeros([n, m], &d)` (D выводится) | `base.rs:222` |
| `Tensor::<B, 1, Int>::arange(0..n, &d)` | `Tensor::<1, Int>::arange(0..n, &d)` (только Int!) | `int.rs:18` |
| `Tensor::stack::<B, 3>(v, 0)` | `Tensor::stack::<3>(v, 0)` | `base.rs:2628` |
| `Tensor::cat::<B, 2>(v, 0)` | `Tensor::cat(v, 0)` | `base.rs:2574` |
| `x.pad((0,0,1,1))` | `x.pad([(0,0),(1,1)], PadMode::Constant(0.0))` | `pad.rs:129` |
| `x.softmax(d)` | `activation::softmax(x, d)` | `activation/base.rs:188` |
| `x.log_softmax(d)` | `activation::log_softmax(x, d)` | `activation/base.rs:364` |
| `x.sigmoid()` | `activation::sigmoid(x)` | `activation/base.rs:382` |
| `x.relu()` / `x.gelu()` | `activation::relu(x)` / `activation::gelu(x)` | `activation/base.rs:14`, `:93` |
| `x.silu()` | `activation::silu(x)` | `activation/base.rs:427` |
| `x.float()` на Float-тензоре | **не существует** — для Float не нужно | негативный тест компилятора |
| `x.cast(DType::I32)` из Float (ждали Int) | `x.cast(IntDType::I32)` или `x.int()` | `cast.rs:39`, `float.rs:138` |
| `x.cast(DType::F16)` | `x.cast(FloatDType::F16)` (или `DType::F16` — эквивалентно) | `cast.rs:24`, `:54` |
| `x.into_scalar::<f32>()` | без изменений | `base.rs:3031` |
| `x.into_scalar().elem::<f32>()` | `x.into_scalar::<f32>()` (иначе `E0282`) | §2.7, `base.rs:3031` |
| `3.0f32.elem::<f64>()`, `f32::from_elem(…)`, `ElementConversion` | без изменений | `burn-std-0.22.1/src/element/base.rs:43`, `:53`, `:56` |
| `TensorData::to_vec::<f32>()` | `try_to_vec::<f32>()` / `as_slice::<f32>()` (`to_vec` deprecated) | `data/tensor/conversion.rs:48`, `:64`, `base.rs:354` |
| `x.into_data()` / `to_data()` | без изменений | `base.rs:2075`, `:2118` |
| `.detach()`, `.exp()`, `.log()`, `.tanh()`, `.clamp*`, `.tril/.triu`, `.unsqueeze_dim::<N>`, `.swap_dims`, `.permute`, `.matmul`, `.sum_dim`, `.mean_dim`, `.mask_where`, `.argmax`, `.min_pair/.max_pair` | **без изменений** | §2.4–2.5 |

### 14.3 `burn-nn` и параметры

| Старое | Новое | Подтверждение |
|---|---|---|
| `Param<Tensor<B, 1>>` | `Param<Tensor<1>>` | `burn-core-0.22.1/src/module/param/base.rs:117` |
| `Initializer::One` | `Initializer::Ones` | `burn-nn-0.22.1/src/initializer.rs:23` |
| `Initializer::Zeros` | без изменений | `initializer.rs:25` |
| `Initializer::Constant { value }` | без изменений | `initializer.rs:18` |
| `Initializer::init::<B, D>(shape, &device)` | `Initializer::init::<D>(shape, &device)` | `initializer.rs:87` |
| `Param::from_tensor(t)` | без изменений | `param/tensor.rs:129` |
| `LinearConfig::new(i, o).init(&device)` | без изменений | `linear.rs:59` |
| `Embedding::forward(Tensor<B,2,Int>)` | `Tensor<2, Int>` → `Tensor<3>` | `embedding.rs:72` |
| `RmsNorm::forward(Tensor<B,3>)` | `Tensor<3>`; формула `x/sqrt(mean(x²)+eps)*γ` | `norm/rms.rs:76` |
| `LayerNorm::forward` | сигнатура та же (без `B`) | `norm/layer.rs:84` |
| `DropoutConfig::new(p).init(&device)` | `DropoutConfig::new(p).init()` — **без device** | `dropout.rs:35` |
| `nn::SwiGlu<B>` / свой SwiGlu | `nn::SwiGluConfig::new(i, o).init(&device)` | `activation/swiglu.rs:67` |
| `PositionalEncoding<B>` | `PositionalEncoding`, `sinusoids: Tensor<3>` (не `Param`) | `pos_encoding.rs:45` |
| `#[derive(Module)]` + незнакомый тип в поле | добавить `#[module(skip)]` (авто-skip убран) | `burn-derive-0.22.1/src/lib.rs:46-49` |
| `#[derive(Module, Default)]` | убрать `Default` (`Param` его не реализует) | негативный тест компилятора |

### 14.4 Обучение и чекпоинты

| Старое | Новое | Подтверждение |
|---|---|---|
| `type Grad = <B as AutodiffBackend>::Gradients` | `burn::tensor::Gradients` | `burn-tensor-0.22.1/src/tensor/api/autodiff.rs:26` |
| `GradientsParams::from_grads::<B, M>(g, &m)` | `GradientsParams::from_grads(g, &m)` | `burn-optim-0.22.1/src/optim/grads.rs:28` |
| `Optimizer::<B, M>::step(lr, module, grads)` | `ModuleOptimizer::step(lr, module, grads)` (inherent) | `module_optimizer.rs:163` |
| `AdamW::<B>::new(cfg)` | `AdamWConfig::new(…).init()` → `ModuleOptimizer` | `adamw.rs:140` |
| `model.valid()` на `AutodiffModule` | `Module::valid()` (есть у всех) | `burn-core-0.22.1/src/module/base.rs:395` |
| `DefaultFileRecorder::<FullPrecisionSettings>::new().record(m, p)` | `m.save_file(p)` | `module/base.rs:555` |
| `Model::<B>::new(&dev).load_file(p, &rec, …)` | `m.load_file(p)` / `m.load_from(&mut store)` | `module/base.rs:569`, `burn-store-0.22.1/src/traits.rs:181` |
| `SpatialIntel<B>: Record` (where-граница) | граница не нужна | `burn-store-0.22.1/src/traits.rs:51` |
| safetensors через `Recorder` | `SafetensorsStore::from_file(p)` + `ModuleSnapshot` | `burn-store-0.22.1/src/safetensors/store.rs:125` |

### 14.5 `Cargo.toml`

| Старое | Новое |
|---|---|
| `burn = { version = "0.21", default-features = false, features = ["std"] }` | `burn = { version = "0.22.1", default-features = false, features = ["std"] }` |
| `features = ["std", "autodiff"]` | без изменений (фичи валидны) |
| `burn/ndarray` (CPU) | `burn/flex` (или `burn/cpu`); `ndarray` — deprecated |
| `rust-version = "1.90"` в `[workspace.package]` | `1.95` (MSRV burn 0.22.1, edition 2024) |
| — | добавить `store` / `burn/safetensors`, если нужны `.safetensors` |

---

## 15. Что осталось невыясненным / «не найдено»

- `#[config(device = …)]` в derive `Config` — **не найдено** в
  `burn-derive-0.22.1/src/config/*`; устройство передаётся только в `init(&device)`.
- `AutodiffModule` — **не найдено** в `burn-core-0.22.1/src/module/`.
- `Recorder` / `Record` / `DefaultFileRecorder` / `FullPrecisionSettings` — **не найдено**
  ни в `burn-core-0.22.1/src/`, ни в `burn-store-0.22.1/src/`.
- `Tensor::arange` для float — **не найдено** (только `Tensor<1, Int>`).
- `.sigmoid()` / `.softmax()` / `.log_softmax()` как методы `Tensor` — **не найдено**.
- `burn-ndarray` как основной CPU-бэкенд — в 0.22 CPU это `burn-flex` / `burn-cpu`
  (cubecl); `ndarray` доступен только как deprecated feature.
- `burn-core-0.22.1/Cargo.toml` **не содержит `cubecl`**: cubecl виден только через
  `burn-cubecl-0.22.1` (`burn-cubecl-0.22.1/Cargo.toml:154-157`, `version = "0.11.1"`).
  Фактически в `Cargo.lock` пробного крейта разрешился `cubecl 0.11.4`.
