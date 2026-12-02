# Burn 0.22.1 — кастомная (fused) операция с работающим автодиффом

> **Статус документа.** Снято с распакованных tarball'ов crates.io и с исходников
> проекта. Автор **ничего не собирал и не запускал** (`cargo build` запрещён условием
> задачи), поэтому все утверждения — уровня «read the sources»; места, где нужна
> проверка компиляцией, помечены **`[не проверено сборкой]`**.
>
> **Соглашение о путях.** Пути крейтов — относительно
> `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/`, например
> `burn-backend-extension-0.22.1/src/lib.rs:190`. Пути проекта — от `rust/`,
> например `crates/si-train/src/trainer.rs:759`.
>
> Версии (сверено с `rust/Cargo.lock`): `burn*` = 0.22.1 (`Cargo.lock:724-727` —
> `burn-cubecl 0.22.1`), `cubecl` = 0.11.4 (`Cargo.lock:1568-1569`),
> `burn-backend-extension 0.22.1` уже присутствует в графе (`Cargo.lock:669-673`)
> как неопциональная зависимость `burn-dispatch` (`burn-dispatch-0.22.1/Cargo.toml:159-161`).

---

## 0. Главный структурный факт: `burn::backend` существует только с фичей `extension`

Это первое, что нужно знать, потому что вокруг этого построен весь ответ.

```rust
// burn-core-0.22.1/src/lib.rs:56-58
#[cfg(feature = "extension")]
/// Backend module.
pub mod backend;
```

Фича транзитивна: `burn/extension` → `burn-core/extension`
(`burn-0.22.1/Cargo.toml:108`) → `burn-tensor/extension` + `dep:burn-backend-extension`
+ `burn-dispatch` + `burn-backend` (`burn-core-0.22.1/Cargo.toml:99-104`).

Практическое следствие: в проекте **сегодня нет ни одного `burn::backend`**
(`grep -rn "burn::backend" crates/` → пусто), потому что фича не включена. Один
`extension` в `Cargo.toml` открывает:

```rust
// burn-core-0.22.1/src/backend.rs:7-17
pub use burn_backend::*;                                              // Backend, BackendTypes, ops::*, tensor::*
pub use burn_backend_extension::{ExtensionType, backend_extension};   // макросы
pub use burn_dispatch::{backend::*, device::*, tensor::*};            // Dispatch, DispatchDevice, DispatchTensor
pub use burn_dispatch::backends::*;                                   // Cube, Flex, Autodiff, autodiff::*
```

`burn::backend::autodiff` — это целиком `burn_autodiff`
(`burn-dispatch-0.22.1/src/lib.rs:90-94`), поэтому
`burn::backend::autodiff::ops::Backward`, `...::grads::Gradients`,
`...::checkpoint::strategy::CheckpointStrategy` — публичные пути.

---

## 1. Как объявить новую float-операцию в бэкенде 0.22.1

### 1.1 Что реально есть в бэкенде (точные имена и сигнатуры)

`TensorOps` и `BaseOps` **удалены** — `grep -rn "pub trait TensorOps\|pub trait BaseOps"`
по всем `burn-*-0.22.1/src` и по `burn-*-0.21.0/src` даёт пусто. Есть три уровня:

```rust
// burn-backend-0.22.1/src/backend/base.rs:21
pub trait BackendTypes: Clone + Send + Sync + core::fmt::Debug + 'static {
    type Device: DeviceOps;
    type FloatTensorPrimitive: TensorMetadata<Device = Self::Device> + 'static;   // :26
    type IntTensorPrimitive: ...
    type BoolTensorPrimitive: ...
    type QuantizedTensorPrimitive: ...
    type GraphPrimitive: Clone + Send + Sync + core::fmt::Debug + 'static;        // :44
}

// burn-backend-0.22.1/src/backend/base.rs:116
pub trait Backend:
    BackendTypes
    + FloatTensorOps<Self>        // :118
    + BoolTensorOps<Self>
    + IntTensorOps<Self>
    + ModuleOps<Self>
    + ActivationOps<Self>
    + QTensorOps<Self>
    + TransactionOps<Self>
    + DistributedOps<Self>
    + Clone + Default + Sized + Send + Sync + core::fmt::Debug + 'static
{ fn ad_enabled(_device: &Self::Device) -> bool { false } /* :135 */ ... }

// burn-backend-0.22.1/src/backend/ops/tensor.rs:14
pub trait FloatTensorOps<B: Backend> {
    fn float_from_data(data: TensorData, device: &Device<B>) -> FloatTensor<B>;      // :25
    fn float_matmul(lhs: FloatTensor<B>, rhs: FloatTensor<B>) -> FloatTensor<B>;     // :341
    fn float_add(lhs: FloatTensor<B>, rhs: FloatTensor<B>) -> FloatTensor<B>;        // :183
    fn float_sum_dim(tensor: FloatTensor<B>, dim: usize) -> FloatTensor<B>;          // :840
    /* ~180 методов */
}
```

Тип-алиасы (`burn-backend-0.22.1/src/alias.rs:10-19`):

```rust
pub type Device<B>       = <B as BackendTypes>::Device;
pub type FloatTensor<B>  = <B as BackendTypes>::FloatTensorPrimitive;   // :13
pub type IntTensor<B>    = <B as BackendTypes>::IntTensorPrimitive;
pub type BoolTensor<B>   = <B as BackendTypes>::BoolTensorPrimitive;
```

Ключевая деталь: `FloatTensorOps<B: Backend>` параметризован **бэкендом, а не
`Self`**. То есть «добавить метод в float-операции» = реализовать чужой трейт с
чужим параметром для типов, которые вы не контролируете, — Rust это запрещает
(orphan rule: и трейт, и `CubeBackend` чужие).

### 1.2 `Dispatch` — sealed

```rust
// burn-dispatch-0.22.1/src/backend.rs:165-166
#[derive(Debug, Default, Clone)]
pub struct Dispatch;
```

Все методы — сгенерированные `#[backend_dispatch]` реализации
(`burn-dispatch-0.22.1/src/ops/tensor.rs:11-12`):

```rust
#[backend_dispatch]
impl FloatTensorOps<Self> for Dispatch {
    fn float_pad(tensor: FloatTensor<Self>, ...) -> FloatTensor<Self> { B::float_pad(tensor, ...) }
    ...
}
```

`DispatchTensorKind` — тоже генерируется из каталога бэкендов
(`burn-backend-extension-0.22.1/src/catalog.rs:15-61`: `Cube`, `Flex`, `NdArray`,
`LibTorch`, `Remote`, `Capture`), плюс вариант `Autodiff`
(`burn-backend-extension-0.22.1/src/routing.rs:112-165`). Добавить свой вариант
снаружи нельзя.

### 1.3 Единственная точка расширения — `#[backend_extension]`

```rust
// burn-backend-extension-0.22.1/src/lib.rs:189-194
#[proc_macro_attribute]
pub fn backend_extension(attr: TokenStream, item: TokenStream) -> TokenStream { ... }
```

Макрос делает ровно две вещи (`burn-backend-extension-0.22.1/src/extension.rs:302-309`):

```rust
quote! {
    #original_trait                       // ваш трейт как есть (супертрейт `Backend` сохраняется)
    #fusion                               // опционально: impl для Fusion<B>

    impl #trait_name for burn::backend::Dispatch {
        #( #dispatch_methods )*           // рантайм-выбор бэкенда по routing-тензору
    }
}
```

Реальные рабочие примеры лежат прямо в tarball'е burn-core:
`burn-core-0.22.1/tests/backend_extension_fusion.rs` (283 строки) и
`tests/backend_extension_scalars.rs`. Минимальный живой пример оттуда:

```rust
// burn-core-0.22.1/tests/backend_extension_fusion.rs:97-128
#[backend_extension(Cube, Fusion)]
pub trait TestOps: Backend {
    #[fusion(dtype = x, shape = x)]
    fn add(x: &FloatTensor<Self>, #[fusion(scalar)] amount: Amount) -> FloatTensor<Self>;

    #[fusion(meta = |x| (x.clone(), x.clone()))]
    fn aliases(x: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
}

// :140-147 — реализация на конкретном бэкенде
impl TestOps for CubeBackend {
    fn add(x: &FloatTensor<Self>, amount: f32) -> FloatTensor<Self> {
        Self::float_add_scalar(x.clone(), amount.into())          // здесь можно звать cubecl-ядро
    }
    fn join(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>, axis: usize) -> FloatTensor<Self> {
        Self::float_cat(vec![lhs, rhs], axis)
    }
    ...
}
```

Вызов с высокого уровня (`Tensor<D>`), `tests/backend_extension_fusion.rs:177-178`:

```rust
let added  = Dispatch::add(&lhs, 2.);                       // lhs: DispatchTensor
let joined = Tensor::<1>::from_dispatch(Dispatch::join(added, rhs, 0));
```

Мосты, которые это позволяет, — `burn-tensor-0.22.1/src/tensor/api/extension.rs`
(модуль под `#[cfg(feature = "extension")]`, `tensor/api/mod.rs:34-37`):

```rust
pub fn into_dispatch(self) -> DispatchTensor                    // :67
pub fn from_dispatch(tensor: DispatchTensor) -> Self            // :54
pub fn try_into_primitive<B: Backend>(self)
    -> Result<<K as BackendPrimitive<B>>::Primitive, PrimitiveConversionError>  // :95
pub fn from_primitive<B: Backend>(primitive: <K as BackendPrimitive<B>>::Primitive) -> Self  // :116
```

### 1.4 Что поддерживается и что нет (по коду макроса)

| Вопрос | Ответ | Источник |
|---|---|---|
| `&FloatTensor<Self>` (заимствованный вход) | да | `extension.rs:184-196` |
| `FloatTensor<Self>` (владеемый вход) | да | `extension.rs:197` |
| `&mut FloatTensor<Self>` | **нет**, «mutable tensor references aren't supported» | `extension.rs:187-191` |
| `Option<FloatTensor<Self>>`, `Vec<FloatTensor<Self>>` | да | `ir.rs:85-94` |
| `IntTensor` / `BoolTensor` / `QuantizedTensor` входы | да (не участвуют в автодиффе) | `ir.rs:43-50`, `routing.rs:361-393` |
| `#[extension_type]`-структура с несколькими тензорами (state GDN-2!) | да, `#[derive(ExtensionType)]` | `lib.rs:196-225`, `tests:14-31` |
| Несколько выходов (кортеж) | да | `tests:102-103` |
| Функция без возвращаемого значения | **нет**, «Operations must return a value» | `extension.rs:206-212` |
| `const fn`, variadic, `self`-ресивер | нет | `extension.rs:149-170` |
| `async fn` / `-> impl Future<Output = T>` | да | `extension.rs:214-221` |
| Метод-генерики (тип/const) | да | `extension.rs:225-235` |
| Селекторы бэкендов | `Cube`, `Flex`, `NdArray`, `LibTorch`, `Remote`, `Capture` + `Autodiff` + `Fusion` | `catalog.rs:15-61`, `extension.rs:74-89` |
| `cfg` на селекторе | да, `Cube: cfg(feature = "cuda")` | `extension.rs:49-64` |
| Нет входного тензора + `Autodiff` | `compile_error!` | `extension.rs:331-332` |

### 1.5 Ответ на вопрос 1

**Форкать бэкенд не нужно.** В 0.22.1 есть штатная точка расширения —
`#[backend_extension]` из крейта `burn-backend-extension`, ре-экспортированная как
`burn::backend::backend_extension` (`burn-core-0.22.1/src/backend.rs:8`). Свой крейт
описывает трейт `MyOps: Backend`, реализует его на конкретных бэкендах и на
`Autodiff<B, C>`, а макрос генерирует `impl MyOps for Dispatch` + рантайм-роутинг.
`FloatTensorOps` расширять нельзя (другой параметр + orphan rule), `Dispatch`
расширять нельзя (sealed, генерируется).

Цена входа: `burn` с фичей `extension` (тянет proc-macro + `burn-backend` +
`burn-dispatch`; сам `burn-backend-extension` уже в графе, `Cargo.lock:669-673`).

---

## 2. Как зарегистрировать backward в burn-autodiff 0.22.1

### 2.1 Трейт `Backward` — только `State`, `Init` это не ассоциированный тип

```rust
// burn-autodiff-0.22.1/src/ops/backward.rs:17-50
pub trait Backward<B, const N: usize>: Send + core::fmt::Debug
where Self: Sized + 'static, B: Backend,
{
    /// Associated type to compute the backward pass.
    type State: Clone + Send + core::fmt::Debug + 'static;      // :23

    fn backward(
        self,
        ops: Ops<Self::State, N>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    );                                                          // :26

    /// Prepare the backward ops, retaining input references through registration.
    fn prepare<C: CheckpointStrategy>(self, nodes: [NodeGuard; N]) -> OpsPrep<Self, B, Self::State, C, N> {
        let requirement = Requirement::from_nodes(&nodes.each_ref().map(|g| g.node_ref().clone()));
        OpsPrep::new(nodes, requirement, self, ComputingProperty::Ambiguous, CheckpointerBuilder::default())
    }                                                           // :36-49
}
```

**`Init` — это не ассоциированный тип, а маркер режима `OpsPrep`:**

```rust
// burn-autodiff-0.22.1/src/ops/base.rs:71-94
pub struct OpsPrep<Backward, B, S, C, const N: usize, Mode = Init> { ... }
pub struct Init;
pub struct MemoryBound;
pub struct MemoryBoundRetroForward;
pub struct ComputePropertyDone;
pub struct Tracked;
pub struct UnTracked;
```

То есть `State` — единственный ассоциированный тип; `Init`/`Tracked`/`UnTracked`
существуют только для типобезопасной сборки регистрации (нельзя забыть
`stateful()`/`compute_bound()`).

### 2.2 Как устроена регистрация нод (полная цепочка)

```
tensor.node()                      -> NodeGuard                    (tensor.rs:31)
  │  (держит NodeRef+rc, чтобы вход не умер до регистрации)
  ▼
Backward::prepare::<C>([guards])   -> OpsPrep<.., Init>            (backward.rs:36)
  │
  ├─ .compute_bound()              -> OpsPrep<.., ComputePropertyDone>   (base.rs:103)
  └─ .memory_bound()               -> OpsPrep<.., MemoryBound>           (base.rs:115)
        .retro_forward(R)          -> OpsPrep<.., MemoryBoundRetroForward> (base.rs:133)
        .parents([&t])             -> OpsPrep<.., ComputePropertyDone>    (base.rs:154)
  ▼
.stateful() -> OpsKind::{Tracked,UnTracked}                        (base.rs:196)
  ├─ Tracked:   prep.checkpoint(&t) -> NodeId;  prep.finish(state, out)  (base.rs:254, 276)
  └─ UnTracked: prep.finish(out)                                        (base.rs:223)
  ▼
register_step(guards, output, OpsStep{ops, backward}, builder)      (base.rs:55-65)
  ▼
AutodiffTensor::register_step -> node.client.register(rc, Box<dyn Step>, actions)  (tensor.rs:255-266)
```

Структуры, которые вы трогаете руками:

```rust
// burn-autodiff-0.22.1/src/ops/base.rs:294-301
pub struct Ops<S, const N: usize> {
    pub parents: [Option<NodeRef>; N],   // кого дифференцируем
    pub node: NodeRef,                   // сама нода
    pub state: S,                        // ваше State
}

// burn-autodiff-0.22.1/src/graph/node.rs:36-46
pub struct Node { pub parents: Vec<Parent>, pub order: usize, pub id: NodeId,
                  pub requirement: Requirement, pub properties: ComputingProperty,
                  pub client: AutodiffClientImpl, pub distributed_params: ... }
pub type NodeRef = Arc<Node>;

// burn-autodiff-0.22.1/src/graph/node.rs:17-24
pub enum ComputingProperty {
    ComputeBound,
    MemoryBound { retro_forward: Arc<dyn RetroForward> },
    Ambiguous,
}
```

Готовые помощники для тела backward (все `pub`):

```rust
// burn-autodiff-0.22.1/src/ops/backward.rs
pub fn unary<B, F>(parents: [Option<NodeRef>; 1], node: NodeRef, grads: &mut Gradients, func: F)      // :79
pub fn binary<B, FLhs, FRhs>(parents: [Option<NodeRef>; 2], node: NodeRef, grads, func_lhs, func_rhs) // :53

// burn-autodiff-0.22.1/src/ops/base.rs:365 — снятие broadcast-осей с градиента
pub fn broadcast_shape<B: Backend>(grad: FloatTensor<B>, shape: &Shape) -> FloatTensor<B>
```

Checkpointing:

```rust
// burn-autodiff-0.22.1/src/checkpoint/base.rs:26-54
pub struct Checkpointer { ... }
impl Checkpointer {
    pub fn retrieve_node_output<T>(&mut self, node_id: NodeId) -> T where T: Clone + Send + 'static
}

// burn-autodiff-0.22.1/src/checkpoint/retro_forward.rs:13-16
pub trait RetroForward: Debug + Send + 'static {
    fn forward(&self, states: &mut BackwardStates, out_node: NodeId);
}
```

Градиенты:

```rust
// burn-autodiff-0.22.1/src/grads.rs
pub struct Gradients { ... }                                                    // :45
pub fn consume<B: Backend>(&mut self, node: &NodeRef) -> FloatTensor<B>         // :96
pub fn register<B: Backend>(&mut self, node_id: NodeId, value: FloatTensor<B>)  // :131 (складывает!)
pub fn remove / get                                                             // :113, :120
```

### 2.3 Реальный пример №1: `matmul` (два входа, оба нужны в backward)

```rust
// burn-autodiff-0.22.1/src/ops/tensor.rs:619-675
fn float_matmul(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
    #[derive(Debug)]
    struct Matmul;

    impl<B: Backend> Backward<B, 2> for Matmul {                                  // :623
        type State = (Option<NodeId>, Option<NodeId>, BinaryOpsBroadcast);

        fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, checkpointer: &mut Checkpointer) {
            let (lhs, rhs, broadcast) = ops.state;
            let lhs = lhs.map(|lhs| checkpointer.retrieve_node_output(lhs));       // :633
            let rhs = rhs.map(|rhs| checkpointer.retrieve_node_output(rhs));

            binary::<B, _, _>(ops.parents, ops.node, grads,
                |grad| { let rhs = B::float_transpose(rhs.unwrap());
                         let grad = B::float_matmul(grad, rhs);
                         broadcast.backward_lhs::<B>(grad) },                     // :640-645
                |grad| { let lhs = B::float_transpose(lhs.unwrap());
                         let grad = B::float_matmul(lhs, grad);
                         broadcast.backward_rhs::<B>(grad) },                     // :646-651
            );
        }
    }

    let lhs_tracked = lhs.is_tracked();                                           // :656
    let rhs_tracked = rhs.is_tracked();
    let broadcast   = BinaryOpsBroadcast::new::<B>(&lhs.primitive, &rhs.primitive);

    match Matmul.prepare::<C>([lhs.node(), rhs.node()])                           // :661
        .compute_bound()                                                          // :662 — не пересчитывать
        .stateful()                                                               // :663
    {
        OpsKind::Tracked(mut prep) => {
            let lhs_state = rhs_tracked.then(|| prep.checkpoint(&lhs));           // :666 — сохранить rhs
            let rhs_state = lhs_tracked.then(|| prep.checkpoint(&rhs));           // :667 — сохранить lhs
            prep.finish((lhs_state, rhs_state, broadcast),
                        B::float_matmul(lhs.primitive, rhs.primitive))            // :668-671
        }
        OpsKind::UnTracked(prep) => prep.finish(B::float_matmul(lhs.primitive, rhs.primitive)),
    }
}
```

Схема, которую надо копировать: **сохраняется не результат, а вход, нужный
backward'у, и только если он нам вообще понадобится** (`rhs_tracked.then(...)`).

### 2.4 Реальный пример №2: `gelu` (один вход, memory-bound + retro-forward)

```rust
// burn-autodiff-0.22.1/src/ops/activation.rs:17-53
fn gelu(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
    #[derive(Debug)]
    struct Gelu;

    retro_unary!(RetroGelu, B::gelu);                                  // :21 — авто-реализация RetroForward

    impl<B: Backend> Backward<B, 1> for Gelu {
        type State = NodeId;                                           // :24 — вместо тензора храним id!

        fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, checkpointer: &mut Checkpointer) {
            let input = checkpointer.retrieve_node_output(ops.state);   // :32 — пересчёт по требованию
            unary::<B, _>(ops.parents, ops.node, grads, |grad| B::gelu_backward(input, grad));
        }
    }

    match Gelu.prepare::<C>([tensor.node()])                             // :41
        .memory_bound()                                                // :42 — дёшево пересчитать
        .retro_forward(RetroGelu::<B>::new(tensor.node.id))             // :43
        .parents([&tensor])                                            // :44
        .stateful()
    {
        OpsKind::Tracked(mut prep) => {
            let state = prep.checkpoint(&tensor);                       // :48
            prep.finish(state, B::gelu(tensor.primitive.clone()))
        }
        OpsKind::UnTracked(prep) => prep.finish(B::gelu(tensor.primitive)),
    }
}
```

Ту же схему используют `relu` (`:55-90`), `sigmoid` (`:92-128`), `log_sigmoid` (`:130-166`).

**Про `softmax`:** отдельной реализации `Backward` для него в 0.22.1 нет —
`grep -rn "softmax" burn-autodiff-0.22.1/src/` даёт пусто. `softmax` приходит из
`burn-tensor-0.22.1/src/tensor/activation/base.rs:188-191` →
`softmax_impl` (`:747-749`) → `Dispatch::softmax(...)`, т.е. это
`ActivationOps::softmax` на уровне примитивов, а его автодифф получается из
декомпозиции. **`[не найдено]`** — в каком файле `burn-backend-0.22.1` живёт сама
декомпозиция `softmax` (см. §7).

### 2.5 Минимальный скелет своей реализации

```rust
//! si-kernels/src/op/gdn2.rs  (новый модуль; требует burn с фичей `extension`)
use burn::backend::{ops::FloatTensorOps, tensor::FloatTensor, Autodiff, Backend};
use burn::backend::autodiff::{
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use crate::op::SiOps;                     // трейт из §1

// ---------- (A) уровень конкретного бэкенда: только ядро, без графа ----------
impl SiOps for burn_cubecl::CubeBackend {
    fn gdn2_step(
        state: FloatTensor<Self>, q: FloatTensor<Self>, k: FloatTensor<Self>,
        u: FloatTensor<Self>, wv: FloatTensor<Self>, g: FloatTensor<Self>,
        dk: u32, dv: u32,
    ) -> FloatTensor<Self> {
        // см. §4: запуск cubecl-ядра и упаковка результата назад в CubeTensor
        crate::cuda::launch_gdn2_step(state, q, k, u, wv, g, dk, dv)
    }
}

// ---------- (B) уровень autodiff: ручной backward ----------
impl<B: Backend + SiOps, C: CheckpointStrategy> SiOps for Autodiff<B, C> {
    fn gdn2_step(
        state: FloatTensor<Self>, q: FloatTensor<Self>, k: FloatTensor<Self>,
        u: FloatTensor<Self>, wv: FloatTensor<Self>, g: FloatTensor<Self>,
        dk: u32, dv: u32,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Gdn2Step;

        impl<B: Backend + SiOps> Backward<B, 6> for Gdn2Step {
            type State = ([burn::backend::autodiff::NodeId; 6], u32, u32);

            fn backward(
                self,
                ops: Ops<Self::State, 6>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let (ids, dk, dv) = ops.state;
                // 1) поднять из чекпойнта всё, что нужно аналитическому backward'у
                let state: FloatTensor<B> = checkpointer.retrieve_node_output(ids[0]);
                let q:     FloatTensor<B> = checkpointer.retrieve_node_output(ids[1]);
                let k:     FloatTensor<B> = checkpointer.retrieve_node_output(ids[2]);
                let u:     FloatTensor<B> = checkpointer.retrieve_node_output(ids[3]);
                let wv:    FloatTensor<B> = checkpointer.retrieve_node_output(ids[4]);
                let g:     FloatTensor<B> = checkpointer.retrieve_node_output(ids[5]);

                // 2) забрать dL/d(out) у узла
                let grad: FloatTensor<B> = grads.consume::<B>(&ops.node);

                // 3) посчитать все шесть градиентов одним (или несколькими) ядрами
                let [g_state, g_q, g_k, g_u, g_wv, g_g] =
                    crate::cuda::launch_gdn2_backward(state, q, k, u, wv, g, grad, dk, dv);

                // 4) зарегистрировать: register() СКЛАДЫВАЕТ с уже накопленным
                if let Some(n) = ops.parents[0].as_ref() { grads.register::<B>(n.id, g_state); }
                if let Some(n) = ops.parents[1].as_ref() { grads.register::<B>(n.id, g_q); }
                if let Some(n) = ops.parents[2].as_ref() { grads.register::<B>(n.id, g_k); }
                if let Some(n) = ops.parents[3].as_ref() { grads.register::<B>(n.id, g_u); }
                if let Some(n) = ops.parents[4].as_ref() { grads.register::<B>(n.id, g_wv); }
                if let Some(n) = ops.parents[5].as_ref() { grads.register::<B>(n.id, g_g); }
            }
        }

        // --- forward: сначала checkpoint (нужен &FloatTensor<Autodiff<..>>),
        //     потом потребление примитивов ---
        match Gdn2Step
            .prepare::<C>([state.node(), q.node(), k.node(), u.node(), wv.node(), g.node()])
            .compute_bound()                                    // backward дорогой -> не пересчитывать
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let ids = [
                    prep.checkpoint(&state), prep.checkpoint(&q), prep.checkpoint(&k),
                    prep.checkpoint(&u),     prep.checkpoint(&wv), prep.checkpoint(&g),
                ];
                let out = <B as SiOps>::gdn2_step(               // вперёд считает «сырой» бэкенд
                    state.into_primitive(), q.into_primitive(), k.into_primitive(),
                    u.into_primitive(), wv.into_primitive(), g.into_primitive(), dk, dv,
                );
                prep.finish((ids, dk, dv), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(
                <B as SiOps>::gdn2_step(
                    state.into_primitive(), q.into_primitive(), k.into_primitive(),
                    u.into_primitive(), wv.into_primitive(), g.into_primitive(), dk, dv,
                ),
            ),
        }
    }
}
```

Два дисциплинарных правила, оба зашиты в API:

1. `NodeGuard` берётся у **входа** (`tensor.node()`, `tensor.rs:31`, или `into_parts()`,
   `tensor.rs:57`) и передаётся в `prepare`; `register_step` отпускает guard'ы **после**
   публикации зависимости (`base.rs:52-65`). Нельзя тащить guard в `State` —
   `base.rs:25-26`: *«Do not store guards in backward steps or checkpoint state: those
   internal references would prevent abandoned graphs from being reclaimed»*.
2. `prep.checkpoint(&t)` возвращает `NodeId` и требует `&FloatTensor<Autodiff<B, C>>`,
   т.е. вызывается **до** `into_primitive()`. В примерах burn порядок именно такой
   (`matmul`: :666-671, `gelu`: :48-49).

### 2.6 Что публично, а что нет (это и определяет, можно ли писать вне burn)

| Элемент | Видимость | Путь | Следствие |
|---|---|---|---|
| `Backward`, `Ops`, `OpsPrep`, `OpsKind`, `NodeGuard`, `unary`, `binary`, `broadcast_shape` | `pub` | `burn::backend::autodiff::ops::*` (`ops/mod.rs:16-18`) | скелет §2.5 пишется снаружи |
| `Gradients` | `pub` | `burn::backend::autodiff::grads::Gradients` | ок |
| `Checkpointer`, `RetroForward`, `CheckpointStrategy`, `NoCheckpointing`, `BalancedCheckpointing` | `pub` | `autodiff::checkpoint::{base,retro_forward,strategy}` | ок |
| `NodeId` | `pub` (единственный ре-экспорт из `graph`) | `burn-autodiff-0.22.1/src/lib.rs:53-55` | ок |
| `Step`, `NodeRef`, `Node`, `Requirement`, `ComputingProperty` | **не публичны** (`pub(crate) mod graph`, `graph/mod.rs:1-8`) | — | нельзя назвать в сигнатурах, но можно передавать значение `ops.parents` в `unary`/`binary` |
| `AutodiffTensor<B>` | **не публичён** (`pub(crate) mod tensor`, `lib.rs:56`) | — | **но называем через проекцию**: `FloatTensor<Autodiff<B, C>>` (`alias.rs:13`); методы `node()/id()/primitive()/into_primitive()/into_parts()` — `pub` (`tensor.rs:31-59`) |
| `checkpoint::state::State` | `pub(crate)` (`state.rs:15`); `BackwardStates::save` — `pub` (`:127`) | — | свой чекпойнт-словарь не написать |
| `register_step` | `pub(crate)` (`base.rs:55`) | — | регистрация только через `OpsPrep::finish` |

**Вывод по §2:** ручной backward для кастомной операции пишется **вне крейтов burn**,
публичного API хватает. Это и есть смысл комментария
`burn-autodiff-0.22.1/src/lib.rs:22-23`: *«Use this crate directly when implementing a
backend extension that needs custom backward passes»*.

### 2.7 Связка «extension-трейт → autodiff»

Макрос **не генерирует backward** (`burn-backend-extension-0.22.1/src/lib.rs:72-73, 84-85`):

> *«Autodiff support for custom operations requires a handwritten implementation of the
> extension trait for `Autodiff<B, C>`; this macro does not generate backward passes.»*

Вместо этого генерируется рантайм-выбор стратегии checkpointing
(`burn-backend-extension-0.22.1/src/routing.rs:168-194`):

```rust
match #strategy_expr {
    GradientCheckpointingStrategy::Balanced => {
        type _B = Autodiff<CubeBackend, BalancedCheckpointing>;  /* ваш impl */ }
    GradientCheckpointingStrategy::Disabled => {
        type _B = Autodiff<CubeBackend, NoCheckpointing>;        /* ваш impl */ }
}
```

⇒ ваш impl должен быть generic по `C: CheckpointStrategy`
(`impl<B: Backend, C: CheckpointStrategy> MyOps for Autodiff<B, C>`), иначе не соберётся
для обеих стратегий.

Слияние контекстов автодиффа по входам: `routing.rs:396-399`
(`__ad_ctx = __ad_ctx.merge(...)` для каждого тензорного входа); не-autodiff вход
работает как константа (`lib.rs:67-69`). Если в трейте **не** указан селектор
`Autodiff`, вызов на autodiff-тензоре паникует
(`routing.rs:1123-1132`: `unimplemented!("Autodiff not supported for custom op ...")`).

Лайфхак из документации макроса (`lib.rs:83-85`): тело метода по умолчанию в самом
трейте может быть композицией дифференцируемых примитивов — тогда
`impl MyOps for Autodiff<B, C> {}` (пустой) получает корректный (хоть и не fused)
backward бесплатно, а fused-путь включается только там, где он нужен.

---

## 3. Механизм «custom op / custom kernel» высокого уровня в 0.22.1

**Да, это и есть `#[backend_extension]`.** Крейт `burn-backend-extension` в
распакованном реестре существует **только в версии 0.22.1**
(`ls -d burn-backend-extension*` → `burn-backend-extension-0.22.1`), то есть механизм
новый относительно 0.21.0. В 0.21.0 нет ни `burn-backend-extension`, ни трейтов
`TensorOps`/`BaseOps`.

Состав механизма:

1. **Трейт-описание** `MyOps: Backend` с `#[backend_extension(<селекторы>)]` — §1.3.
2. **Роутинг**: `impl MyOps for Dispatch` выбирает вариант `DispatchTensorKind` по
   routing-тензору и вызывает ваш impl на конкретном бэкенде
   (`burn-backend-extension-0.22.1/src/extension.rs:453-525`).
3. **Fusion-интеграция** (опциональный селектор `Fusion`) — генерируется
   `impl MyOps for Fusion<B>` (`burn-backend-extension-0.22.1/src/fusion.rs`, 1000 строк),
   где выход описывается метаданными **до** исполнения:

```rust
// burn-backend-extension-0.22.1/src/lib.rs:96-100
// - `#[fusion(dtype = lhs, shape = lhs)]`: describe a single tensor output using field expressions.
// - `#[fusion(meta = callable)]`: compute output metadata now and defer the inner backend call.
// - `#[fusion(default)]`: inherit the trait's existing default body.
```

Внутри это ложится в IR фьюжна:

```rust
// burn-ir-0.22.1/src/operation.rs:33-47
pub struct CustomOpIr {
    pub id: String,               // по умолчанию = имя метода; переопределяется `id = "custom_matmul"`
    pub inputs: Vec<TensorIr>,
    pub outputs: Vec<TensorIr>,
    pub scalars: Vec<ScalarIr>,   // целые 8–64 бита, usize, isize, f32, f64, bool — в порядке объявления
}
```

`OperationIr::Custom(CustomOpIr)` — обычный элемент графа фьюжна; инспектор
`FusionInspector` его видит (`burn-core-0.22.1/tests/backend_extension_scalars.rs:72-77`).
«Custom kernels are opaque unless a custom optimizer recognizes their IR»
(`lib.rs:185`) — фьюжн не пытается фьюзить тело вашего ядра, но корректно ставит его
в очередь и считает lifetime буферов.

4. **Низкоуровневый «сырой» путь** тоже публичен, если макрос не подходит:
   `FusionClient::register(stream, OperationIr, O)`
   (`burn-fusion-0.22.1/src/client.rs:98-141`) + трейт `Operation<R>` с единственным
   методом `fn execute(&self, handles: &mut HandleContainer<R::FusionHandle>)
   -> Result<(), ExecutionError>` (`burn-fusion-0.22.1/src/stream/execution/base.rs:14-23`).
   Пользоваться напрямую не рекомендуется: макрос делает то же плюс проверки dtype/device.

Чего **нет**: трейта «custom op с автоматическим backward»; способа научить
фьюжн-оптимизатор понимать ваше ядро; способа добавить вариант `DispatchTensorKind`.

---

## 4. Вызов cubecl-ядра из своего крейта и упаковка результата в burn-тензор

### 4.1 Путь данных

```
Tensor<D>  --try_into_primitive::<CubeBackend>()-->  CubeTensor
                                                        │ pub поля: client / handle / meta / device / dtype
                                                        │ .into_tensor_arg() -> TensorArg
                                                        ▼
                                    my_kernel::launch(&client, cube_count, cube_dim, args...)
                                                        ▼
CubeTensor  --Tensor::from_primitive::<CubeBackend>(..)-->  Tensor<D>
```

Публичные элементы, которые для этого нужны:

```rust
// burn-cubecl-0.22.1/src/lib.rs
pub mod tensor;                          // :39  CubeTensor
pub use cubecl;                          // :51  тот самый cubecl
pub use cubecl::Device as CubeDevice;    // :68
#[cfg(not(feature = "fusion"))] pub type Cube = CubeBackend;                       // :78
#[cfg(feature = "fusion")]      pub type Cube = burn_fusion::Fusion<CubeBackend>;  // :83

// burn-cubecl-0.22.1/src/backend.rs:96-105
impl BackendTypes for CubeBackend {
    type Device = CubeDevice;
    type FloatTensorPrimitive = CubeTensor;      // :99  <-- примитив = CubeTensor
    ...
}

// burn-cubecl-0.22.1/src/tensor/base.rs:20-33
pub struct CubeTensor {
    pub client: Client,          // cubecl::client::Client
    pub handle: Handle,          // cubecl::server::Handle
    pub meta: Box<Metadata>,     // burn_std::Metadata (shape + strides + tiling)
    pub device: CubeDevice,
    pub dtype: DType,
    pub qparams: Option<QParams>,
}
```

Методы `CubeTensor` (`burn-cubecl-0.22.1/src/tensor/base.rs`):

```rust
pub fn new(client, handle, metadata, device, dtype) -> Self          // :126
pub fn new_contiguous(client, device, shape, handle, dtype) -> Self  // :144
pub fn binding(self) -> TensorBinding                                // :229
pub fn into_tensor_arg(self) -> TensorArg                            // :250 (паникует на storage-tiled)
pub fn as_tensor_alias(&self, input_pos: usize) -> TensorArg          // :271 (in-place)
pub fn into_linear_view(self) -> LinearViewLaunch                    // :281
pub fn required_address_type(&self) -> AddressType                   // :302
```

Выделение выходного буфера (публичный путь):

```rust
// burn-cubecl-0.22.1/src/ops/numeric.rs
pub fn empty_device<E: CubeElement>(client, device, shape) -> CubeTensor                       // :147
pub fn empty_device_dtype(client, device, shape: Shape, dtype: DType) -> CubeTensor           // :164
pub fn empty_device_contiguous_dtype(client, device, shape, dtype) -> CubeTensor              // :176
```

и `pub fn untile(tensor: CubeTensor) -> CubeTensor`
(`burn-cubecl-0.22.1/src/kernel/contiguous.rs:16`) — нужен, если вход пришёл из
`matmul` (storage-tiled), иначе `into_tensor_arg()` паникует (`tensor/base.rs:250-263`).

### 4.2 Контракт запуска в cubecl 0.11.4 — и здесь важный факт про `si-kernels`

`#[cube(launch)]` генерирует:

```rust
// cubecl-macros-0.11.4/src/generate/launch.rs:76-89
pub fn launch #generics(__client: &Client, __cube_count: CubeCount, __cube_dim: CubeDim,
                        [__address_type: AddressType,] #(#args),*) { ... launcher.launch(...) }
// :120-133  pub unsafe fn launch_unchecked(...)   для #[cube(launch_unchecked, address_type="dynamic")]
```

Каждый runtime-параметр обязан реализовать `LaunchArg`:

```rust
// cubecl-macros-0.11.4/src/generate/kernel.rs:187-196
let ty = strip_ref(input.ty.clone());      // &T  ->  T
let var = Ident::new(format!("comp_arg_{i}").as_str(), ident.span());
args.extend(quote! {#var,});
defined.extend(quote! { let #var = <#ty as #launch_arg>::register(#ident, &mut launcher); });

// cubecl-core-0.11.4/src/frontend/element/base.rs:453-467
pub trait LaunchArg: CubeType + 'static {
    type RuntimeArg: Send + Sync;
    type CompilationArg: CompilationArg;
    fn register(arg: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg;
    fn expand(arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> <Self as CubeType>::ExpandType;
}
```

Полный список impl'ов в 0.11.4 (`grep -rn "LaunchArg for" cubecl-core-0.11.4/src`):
`Tensor<C>` (`container/tensor/launch.rs:110`, `RuntimeArg = TensorArg`), `OwnedTensor<C>`,
`TensorMap`, `TensorView`, `&'static T`/`&'static mut T`/`*const T`/`*mut T`
(`element/base.rs:469-496`), кортежи (`:498-517`), скаляры (`element/numeric.rs:124`),
`InputScalar` (`scalar.rs:141`), `Option<T>` (`runtime_option.rs:33`), `Sequence<C>`,
`Box<[C]>`, `[C]` (`container/slice/launch.rs:137,150`), `()`; в `cubecl-std`:
`View`/`ViewMut` (`tensor/view/launch.rs:703,790`), `ConcreteLayout`, `VirtualLayout`,
`FastDivmod`.

**`Array<E>` в этом списке НЕТ.** `Array<E>` в 0.11.4 — это *локальный* буфер
(`cubecl-core-0.11.4/src/frontend/container/array/base.rs:20-24`,
`Array::new(#[comptime] length)` на `:45`), он используется внутри тела ядра
(пример: `cubecl-core-0.11.4/src/runtime_tests/short_circuit.rs:10`
`fn mark_side_channel(side_channel: &mut Array<u32>) -> bool` — это **не** параметр
`#[cube(launch)]`).

Следствие для проекта: **`crates/si-kernels/src/cuda/mod.rs:39-49, 89-96, 134, 164`
объявляют `&Array<F>` / `&mut Array<F>` как параметры `#[cube(launch)]` — с cubecl 0.11.4
это не собирается** (нет `<Array<F> as LaunchArg>::register`). Порт почти механический:
`&Array<F>` → `&Tensor<F>` / `&mut Tensor<F>`, потому что `Tensor<T>: Deref<Target=[T]>`
(`cubecl-core-0.11.4/src/frontend/container/tensor/base.rs:199-205`): `q[idx]` продолжает
работать, но индекс должен быть `usize`, а не `u32`. **`[не проверено сборкой]`** —
сборка запрещена; вывод сделан по отсутствию impl'а `LaunchArg` и по тому, что все
существующие ядра cubecl принимают `&Tensor<..>`
(`cubecl-core-0.11.4/src/runtime_tests/tensor.rs:8`) или `LinearView`
(`burn-cubecl-0.22.1/src/kernel/binary.rs:210-224`).

Ранее в `rust/docs/burn-0.22-train-api.md:305` записано, что `&Array<F>`
«на месте в 0.11.4». Проверка уточняет: тип на месте, но **как launch-параметр — нет**
(там проверялось существование типа, а не контракт `LaunchArg`).

### 4.3 Эталон запуска (из самого burn-cubecl)

```rust
// burn-cubecl-0.22.1/src/kernel/binary.rs:226-260, 281-292
let client = lhs.client.clone();
let num_elems = shape_out.num_elements();
let working_units = num_elems / vector_size as usize;
let cube_dim   = CubeDim::new(&lhs.client, working_units);                            // :245
let cube_count = calculate_cube_count_elemwise(&lhs.client, working_units, cube_dim); // :246
let output = empty_device_dtype(lhs.client.clone(), lhs.device.clone(), shape_out, dtype);
unsafe {
    kernel_binop::launch_unchecked::<O>(
        &client, cube_count, cube_dim,
        address_type!(lhs, rhs, output),
        vector_size,
        lhs.into_linear_view_like(&output),
        rhs.into_linear_view_like(&output),
        output.clone().into_linear_view(),
        dtype_to_storage_type(dtype),
    );
}
```

Сигнатуры помощников: `CubeDim::new(client: &Client, working_units: usize)`
(`cubecl-runtime-0.11.4/src/server/base.rs:1697`),
`calculate_cube_count_elemwise(client: &Client, num_elems: usize, cube_dim: CubeDim) -> CubeCount`
(`cubecl-core-0.11.4/src/lib.rs:83`).

### 4.4 Скелет своей обёртки (CUDA, без форка burn)

```rust
//! si-kernels/src/cuda/mod.rs — новая версия (feature `cuda`)
use burn_cubecl::{cubecl::prelude::*, tensor::CubeTensor, ops::numeric::empty_device_dtype};
use burn::backend::{TensorMetadata, Shape};

#[cube(launch)]
pub fn gdn2_step_kernel<F: Float>(
    state: &Tensor<F>,                              // было &Array<F>
    q: &Tensor<F>, k: &Tensor<F>, u: &Tensor<F>, wv: &Tensor<F>, g: &Tensor<F>,
    out_state: &mut Tensor<F>, out_y: &mut Tensor<F>,
    dk: u32, dv: u32,
) {
    let i = ABSOLUTE_POS_X; let j = ABSOLUTE_POS_Y; let bh = ABSOLUTE_POS_Z;
    if i >= dk || j >= dv { terminate!(); }
    let dk = dk as usize; let dv = dv as usize;
    let base = (bh as usize) * dk * dv;
    // ... те же уравнения, что в simt.rs / si_core (state[idx], u[...] и т.д.)
    out_state[base + (i as usize) * dv + j as usize] = F::new(0.0);
}

pub fn launch_gdn2_step(
    state: CubeTensor, q: CubeTensor, k: CubeTensor, u: CubeTensor,
    wv: CubeTensor, g: CubeTensor, dk: u32, dv: u32,
) -> CubeTensor {
    let client = state.client.clone();
    let device = state.device.clone();
    let dtype  = state.dtype;

    let out_state = empty_device_dtype(client.clone(), device.clone(), state.shape(), dtype);
    let out_y     = empty_device_dtype(client.clone(), device.clone(),
                                       Shape::new([state.shape()[0], dv as usize]), dtype);

    let working_units = out_state.shape().num_elements();
    let cube_dim   = CubeDim::new(&client, working_units);
    let cube_count = calculate_cube_count_elemwise(&client, working_units, cube_dim);

    gdn2_step_kernel::launch(
        &client, cube_count, cube_dim,
        state.into_tensor_arg(), q.into_tensor_arg(), k.into_tensor_arg(),
        u.into_tensor_arg(), wv.into_tensor_arg(), g.into_tensor_arg(),
        out_state.clone().into_tensor_arg(), out_y.clone().into_tensor_arg(),
        dk, dv,
    );
    out_state                    // второй выход — кортежем или через #[derive(ExtensionType)]
}
```

Обёртка на стороне `Tensor<D>` (нужна в тестах/инференсе; внутри
`impl SiOps for CubeBackend` уже примитивы):

```rust
use burn_cubecl::CubeBackend;
let cube: CubeTensor = x.try_into_primitive::<CubeBackend>()?;   // extension.rs:95
let res  = launch_gdn2_step(cube, /* ... */);
let y    = Tensor::<2>::from_primitive::<CubeBackend>(res);      // extension.rs:116
```

### 4.5 Ограничения, о которых надо знать заранее

1. **`CubeTensor` доступен только когда fusion выключен.** `Cube` = `Fusion<CubeBackend>`
   при включённой фиче `fusion` (`burn-cubecl-0.22.1/src/lib.rs:82-83`), а `burn-cuda`
   включает `fusion` **по умолчанию** (`burn-cuda-0.22.1/Cargo.toml:46-52`). Документация
   это оговаривает: `burn-tensor-0.22.1/src/tensor/api/extension.rs:92-94`
   (*«With fusion enabled, the primitive is a fusion handle rather than a raw CubeCL
   tensor»*). ⇒ либо работать через `#[backend_extension(..., Fusion)]` (тогда fusion сам
   развернёт handle в `CubeTensor` перед вызовом вашего `impl for CubeBackend`), либо
   собирать burn без fusion.
2. **`try_into_primitive::<CubeBackend>()` не различает CUDA / wgpu / ROCm** — один и тот
   же тип бэкенда (`extension.rs:91-93`: *«A successful downcast checks that type, not the
   execution runtime; inspect the primitive's device before invoking a runtime-specific
   kernel»*). ⇒ перед CUDA-ядром проверять `matches!(t.device, cubecl::Device::Cuda(_))`.
3. **Одна версия cubecl.** `CubeTensor` содержит `cubecl::client::Client` и
   `cubecl::server::Handle` — это должны быть типы **того же** `cubecl`, что и ваши
   `#[cube]`-ядра. В проекте `cubecl = "0.11"` (workspace) и Burn требует `^0.11.1`;
   по `Cargo.lock:1568` резолвится 0.11.4. `cargo tree -i cubecl` не запускался →
   **`[не проверено]`**.
4. **`si-kernels` сейчас вообще без burn** (`crates/si-kernels/Cargo.toml:10-12`:
   только `si-core` + опциональный `cubecl`). Чтобы вернуть `CubeTensor` в Burn, нужна
   зависимость на `burn` (фичи `extension`, `cuda`) либо на `burn-cubecl` напрямую; во
   втором случае `#[backend_extension]`-трейт должен жить в другом крейте, потому что
   макрос генерирует пути `burn::backend::…` (`routing.rs:81-91`).
5. **`#[cube]`-ядра `si-kernels` к модели не подключены** (`perf-brief.md` §P2), поэтому
   первый реальный запуск ядра — одновременно первый запуск launcher'а.

---

## 5. Альтернатива: полностью ручной backward без burn-autodiff

### 5.1 Что даёт публичный API 0.22.1

```rust
// burn-tensor-0.22.1/src/tensor/api/float.rs
pub fn require_grad(self) -> Self                          // :348  (паникует, если не leaf)
pub fn is_require_grad(&self) -> bool                      // :357
pub fn set_require_grad(self, require_grad: bool) -> Self  // :373
pub fn detach(self) -> Self                                // :332  — новая линия графа, ops не пишутся

// burn-tensor-0.22.1/src/tensor/api/autodiff.rs
pub struct Gradients { blob: gradients_opaque::Opaque }    // :26   <-- НЕПРОЗРАЧНЫЙ
pub fn backward(&self) -> Gradients                        // :74
pub fn grad(&self, grads: &Gradients) -> Option<Tensor<D>> // :88
pub fn grad_remove(&self, grads: &mut Gradients) -> Option<Tensor<D>>  // :96
pub fn grad_replace(&self, grads: &mut Gradients, grad: Tensor<D>)     // :106
pub fn is_tracked(&self) -> bool                           // :119
pub fn inner(self) / without_autodiff() -> Tensor<D, K>    // :183, :198
```

Ключевые ограничения:

* `burn::tensor::Gradients` — **обёртка с приватным полем** (`:26-28`); конструктора
  снаружи нет (`from_inner` — `pub(crate)`, `:33`), `as_inner`/`as_inner_mut` — тоже
  `pub(crate)` (`:40-47`). ⇒ «создать `Gradients` с нуля» или итерировать по нему нельзя;
  можно получить его из `backward()` и править через `grad_replace`.
* `retain_graph` в 0.22 отсутствует (`autodiff.rs:58-62`: *«Burn does not support
  retaining the graph for another backward»*) — это уже есть в `perf-brief.md` §P5.
* `Tensor::backward()` **паникует**, если тензор не tracked (`:75-78`).

Оптимизатор — полностью публичен и `Gradients` ему не нужен:

```rust
// burn-optim-0.22.1/src/optim/grads.rs
pub struct GradientsParams { container: TensorContainer<ParamId> }         // :14
pub fn from_grads<M: Module>(grads: Gradients, module: &M) -> Self         // :28
pub fn from_module<M: Module>(grads: &mut Gradients, module: &M) -> Self   // :34
pub fn get<const D: usize>(&self, id: ParamId) -> Option<Tensor<D>>        // :56
pub fn remove<const D: usize>(&mut self, id: ParamId) -> Option<Tensor<D>> // :61
pub fn register<const D: usize>(&mut self, id: ParamId, value: Tensor<D>)  // :70  <-- ключ!

// burn-optim-0.22.1/src/optim/module/module_optimizer.rs:163-170
pub fn step<M: Module>(&mut self, lr_module: impl Into<ModuleLearningRate>,
                       module: M, grads: GradientsParams) -> M
```

`Param::id` — публичное поле (`burn-core-0.22.1/src/module/param/base.rs:117-119`), а
обход параметров модуля в проекте уже написан:
`crates/si-train/src/trainer.rs:832-901` (`GradSqSum`, `GradScaler`, `clip_gradients`
через `ModuleVisitor` + `GradientsParams::get/remove/register`).

### 5.2 Три уровня «ручного» режима

**(i) Полностью вне autodiff.** Форвард/бэквард своих блоков считать на примитивах
(`CubeTensor`), градиенты держать как обычные `Tensor<D>` без графа, собрать
`GradientsParams` через `register::<D>(param.id, grad)` и позвать
`ModuleOptimizer::step`. Работает только если **все** параметры шага обслуживаются
вручную: подмешать свои градиенты в уже существующий `Gradients` можно лишь через
`grad_replace`, а он требует участия тензора в графе.

**(ii) Гибрид — «линеаризованный лосс» (рекомендуется для CE).** Формула
`L_surr = ⟨h, ĝ_h⟩ + ⟨w, ĝ_w⟩`, где `ĝ_h`, `ĝ_w` — аналитические градиенты CE, посчитанные
**без графа**, затем `L_surr.backward()`. Поскольку `dL_surr/dh = ĝ_h` и `dL_surr/dw = ĝ_w`,
градиенты **точные**, а `[B·S, vocab]` в графе не появляется:

```rust
// эскиз для si-train/src/trainer.rs (заменяет masked_cross_entropy:759-798)
let h = hidden.reshape([flat, d]);                 // tracked, [flat, d]
let w = embed_weight.transpose();                  // tracked, [d, vocab]
let (loss_val, g_h, g_w) = {                       // внутри — БЕЗ графа
    let h = h.clone().detach();                    // float.rs:332 — новая линия, ops не пишутся
    let w = w.clone().detach();
    let (mut gh, mut gw, mut nll) = (None, None, None);
    for (t0, t1) in chunks(flat, CHUNK_TOK) {      // токен-чанкинг: logsumexp точен по строке
        let hc = h.clone().slice([t0..t1]);        // [CHUNK_TOK, d]
        let z  = hc.clone().matmul(w.clone());     // [CHUNK_TOK, vocab] — единственная копия
        let lse = logsumexp(&z, 1);                // [CHUNK_TOK]
        nll = acc(nll, (lse - z.clone().gather(1, tgt_chunk).squeeze::<1>()) * mask_chunk);
        let p = softmax(&z, 1);                    // = exp(z - lse)
        let dz = p.sub(one_hot(tgt_chunk));        // [CHUNK_TOK, vocab]
        gh = acc(gh, dz.clone().matmul(w.clone().transpose()));   // [CHUNK_TOK, d]
        gw = acc(gw, hc.transpose().matmul(dz));                  // [d, vocab]
    }
    (nll / denom, gh.unwrap(), gw.unwrap())
};
let loss_surr = h.mul(g_h.detach()).sum() + w.mul(g_w.detach()).sum().div_scalar(denom);
let grads = loss_surr.backward();                  // в графе ~4 узла на весь лосс
```

Пик памяти: `O(CHUNK_TOK · vocab)` на чанк (при `CHUNK_TOK = 256`, `vocab = 16384`:
`256·16384·4 ≈ 16 MiB` на копию, ~3 копии на чанк) + `g_w` `[d, vocab] = 32 MiB` +
`g_h` `[B·S, d] ≈ 8 MiB`. Против сегодняшних «2–3 копии `[B·S, 16384]` float + карта
градиента» (`perf-brief.md` §P1: 256 MiB на 4096 токенов, OOM уже на 1024).
**Ни кастомных ядер, ни `extension`, ни ручного backward не нужно** — только `detach()`
и существующие `matmul`/`softmax`/`gather`/`slice`. Позже внутренний цикл заменяется
fused-ядром без изменения математики: `logsumexp` по строке — независимые суммы по
токенам, переупорядочивания внутри строки нет.

**(iii) Ручной backward для одного блока с выбрасыванием его из графа.** То же, что (ii),
но `h` тоже считается вручную: тогда модуль обязан вернуть и значение, и `ĝ_h` для
**всех** своих параметров. Для GDN-2 это ~11 тензоров градиентов на слой — фактически
полный ручной backward, см. §6.

### 5.3 Насколько это «поддерживается» публичным API

| Что нужно | Возможно? | Чем |
|---|---|---|
| Считать forward без записи в граф | да | `Tensor::detach()` (`float.rs:332`), `inner()/without_autodiff()` (`autodiff.rs:183,198`) |
| Получить точный градиент от аналитической формулы | да | «линеаризованный лосс» + `backward()` — только `mul`/`sum`/`add` |
| Подменить градиент конкретного параметра | да | `Tensor::grad_replace(&mut Gradients, grad)` (`autodiff.rs:106`) |
| Собрать градиенты вручную и шагнуть оптимизатором | да | `GradientsParams::register` (`grads.rs:70`) + `ModuleOptimizer::step` (`module_optimizer.rs:163`) |
| Залезть внутрь `Gradients` (итератор, суммирование) | **нет** | `Gradients` opaque (`autodiff.rs:26`); обход через `ModuleVisitor` (`trainer.rs:828-901`) |
| Второй `backward()` по тому же графу | **нет** | `autodiff.rs:58-62` |
| Свой backward, минуя граф, но с попаданием в `Gradients` | только один блок за раз | через `GradientsParams::register` (минуя `Gradients`) |

---

## 6. Вердикт: какой путь минимален по коду и риску

Обозначения: **(а)** кастомная операция в стиле `backend_extension` + ручной `Backward`;
**(б)** свой мини-бэкенд/обёртка; **(в)** ручной backward для отдельных блоков
(GDN-2 и CE); **(г)** другое.

| Путь | Что делать | Объём кода | Риск | Что решает |
|---|---|---|---|---|
| **(а) fused-op + `Backward`** | `#[backend_extension(Cube: cfg(cuda), Flex, Autodiff: cfg(autodiff), Fusion: cfg(fusion))]` трейт на 2–4 метода; `impl for CubeBackend` (ядро); `impl<B: Backend + SiOps, C: CheckpointStrategy> for Autodiff<B, C>` (ручной backward); порт ядер `&Array<` → `&Tensor<` | **600–1200 строк**: трейт ~60, forward-ядро ~150, backward-ядра ~300, `Backward`-обвязка ~200, fusion-метаданные ~80 | **высокий**: нужно вывести и доказать в Lean backward GDN-2 (сейчас границы формализации прямо исключают backward — `perf-brief.md` §5), плюс новый слой `extension`/Fusion, где расхождение метаданных **не детектируется** (`lib.rs:136-141`) | P2 (число ядер на токен) — единственный способ реально снизить launch overhead |
| **(б) свой мини-бэкенд** | `impl BackendTypes/Backend` для своей обёртки над `CubeBackend` | **3000+ строк**: `FloatTensorOps` — ~180 методов с обязательными (`burn-backend-0.22.1/src/backend/ops/tensor.rs:14+`) | **очень высокий**: ломается совместимость с `Module`/`optim`/`store`, а `DispatchTensorKind` всё равно не расширить (`catalog.rs:15-61`) | ничего сверх (а) |
| **(в) ручной backward только для CE** (§5.2 ii) | переписать `masked_cross_entropy` (`trainer.rs:759`) на токен-чанки + `detach` + линеаризованный лосс | **120–200 строк**, ноль новых крейтов/фич/ядер | **низкий**: только публичный API 0.22.1; математика — тождество `logsumexp` по строке | **P1 (пик памяти / OOM)** — главная проблема ночного прогона |
| **(в′) ручной backward для GDN-2** | заменить ~15 операций блока одним вызовом своего CUDA-ядра, градиенты считать руками | **800–1500 строк** (forward + backward ядра + рекомпьют + сшивка с `GradientsParams::register`) | **высокий**: 6–11 аналитических градиентов с учётом `cumsum`, `solve_unit_lower`, state-scan; в Lean этого нет | P2, но ручной backward не ложится в `Gradients` (opaque) — придётся либо (ii)-трюк на каждый выход, либо полностью (i) |
| **(г) только CE + память/P3/P5** | (в) + `Recompute::EveryLayer` (`crates/si-train/src/recompute.rs`) + микробатч вместо grad-accum | ~300–400 строк | самый низкий | даёт ночной прогон без OOM **до** всякого fused-кода |

### Рекомендация (порядок работ)

1. **Сначала (в) — CE на токен-чанках с линеаризованным лоссом.** Единственная правка,
   которая напрямую снимает P1 и не требует ни `extension`, ни нового крейта, ни ядер.
   Приёмка: пик VRAM на `research` при `seq 1024`/`micro_batch 4` (сейчас OOM,
   `perf-brief.md` §P1) + сверка с текущим `masked_cross_entropy` (`trainer.rs:759`):
   значение лосса и **все** градиенты совпадают с эталоном в f32-допуске на `flex`.
   Lean-обязательство минимально: `logsumexp` по блоку = `logsumexp` целиком
   (аддитивность строго по строкам, без переупорядочивания внутри строки).
2. **Затем (а), но только для GDN-2 и за фичей.** Это единственный путь к fused-ядру с
   автодиффом без форка burn (публичность API — §2.6). Порядок: (i) портировать эталонные
   ядра на `&Tensor<F>` и сверить с `simt.rs`; (ii) сшить 3–4 операции в один вызов
   **без** backward, доказав ≡ на forward; (iii) только после Lean-леммы на backward —
   включить `impl for Autodiff<B, C>`.
3. **(б) не делать.** Ничего не даёт сверх (а) и стоит на порядок дороже.
4. **Промежуточный ход, если нужен fused forward раньше доказательства backward:**
   тело метода по умолчанию в трейте как композиция дифференцируемых примитивов
   (`burn-backend-extension-0.22.1/src/lib.rs:83-85`) — тогда
   `impl SiOps for Autodiff<B, C> {}` работает сразу (тот же автодифф, те же ядра), а
   fused-ядро доступно только на inference/бенч-пути. Так можно измерить выигрыш от
   fused-ядра **до** того, как его backward доказан.

---

## 7. Что не найдено / не проверено

* **Запуск ядер не проверен компиляцией** (сборка запрещена). Утверждение «`&Array<F>` не
  является launch-параметром» опирается на отсутствие `impl LaunchArg for Array` в
  `cubecl-core-0.11.4` (полный список impl'ов — §4.2) и на
  `cubecl-macros-0.11.4/src/generate/kernel.rs:195`.
* **`softmax`-backward в burn-autodiff 0.22.1:** `grep -rn "softmax" burn-autodiff-0.22.1/src/`
  → пусто. Где именно реализован `ActivationOps::softmax` на уровне примитивов —
  **не найдено** (отдельного `burn-cubecl/src/kernel/softmax.rs` нет; в
  `burn-cubecl/src/kernel/attention/*` только attention-softmax).
* **Точная сигнатура `ActivationOps`** для `softmax`/`log_softmax` в 0.22.1 не выписана
  (читать `burn-backend-0.22.1/src/backend/ops/activation.rs` целиком).
* **`cargo tree -i cubecl` не запускался**: не подтверждено, что у `si-kernels` и
  `burn-cubecl` один экземпляр `cubecl` 0.11.4 (по `Cargo.lock` версия одна, по фичам —
  нет).
* **Fusion + extension на практике не собрано**: генерируемый `impl MyTrait for Fusion<B>`
  (`burn-backend-extension-0.22.1/src/fusion.rs`, 1000 строк) не проверялся на наших типах.
  Документация предупреждает, что метаданные выхода **не сверяются** с реальными
  значениями (`lib.rs:136-141, 181-184`), т.е. ошибка в `#[fusion(dtype=…, shape=…)]`
  даёт тихо неверный результат при включённом fusion.
* **Производительность** ни одного из путей не измерялась — только чтение исходников.
* **`Burn` 0.21 `backend_extension`:** не проверялось, как механизм назывался в 0.21.0;
  в распакованном реестре `burn-backend-extension` есть только для 0.22.1, и в
  `burn-*-0.21.0/src` нет ни `TensorOps`/`BaseOps`, ни `backend_extension`.
