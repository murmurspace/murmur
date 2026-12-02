# CubeCL 0.11.4 — что реально доступно для наших ядер

Вход: `rust/docs/perf-brief.md` §4 (P2 — латенси-связанность, ~15 ядер на слой на токен),
§3 (d_model 512, 8 голов, head_dim 64, chunk 64, sub-chunk 16, state `dk=dv=64`, f32).

Документ построен только на исходниках из cargo-реестра. Ничего не собиралось и не запускалось
(`cargo build` запрещён условиями задачи), поэтому все «сколько микросекунд/сколько TFLOP/s»
ниже — либо цитата из кода, либо явно помеченный расчёт по формуле из кода.

Сокращения путей:

```
$R = ~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f
```

Все ссылки вида `cubecl-core-0.11.4/src/...:NN` означают `$R/cubecl-core-0.11.4/src/...`, строка NN.

---

## 0. Вердикт в одном экране

| Вопрос | Ответ по исходникам 0.11.4 |
|---|---|
| Shared memory | Есть: `Shared::<T>::new()` / `Shared::new_slice(len)` / `Shared::new_aligned_slice(len, align)`, `len` — **comptime** |
| Синхронизация | `sync_cube()`, `sync_plane()`, `sync_storage()`, `sync_async_proxy_shared()`; `Barrier::shared(CUBE_DIM, UNIT_POS == 0)` — **но Barrier не поддержан дефолтным NVPTX-бэкендом** (§6.2) |
| Циклы | `#[unroll]` = *полная* развёртка, требует comptime-границ; рантайм-границы — обычный `for`, шаг через `.step_by(n)`; фактора развёртки нет |
| Tensor-core | `cmma::Matrix` / `cmma::MmaDefinition` есть, **f32-операндов нет ни в одном списке**; на sm_89 доступны f16/bf16 (acc f32) и **tf32 только 16×16×8 / 16n8k8** |
| Готовый tiled matmul в cubecl 0.11.4 | **Нет.** Ни `cubecl::linalg`, ни matmul в `cubecl-std`. Есть `cubek-matmul 0.3.1` (уже в нашем `Cargo.lock` транзитивно) — но без хука эпилога |
| Autotune | Есть, но API переименован: `LocalTuner` + `local_tuner!()` + `TunableSet`/`Tunable`/`TuneGroup`, `#[derive(AutotuneKey)]`. Старого `Autotune<K, F>` нет |
| Launch overhead | Цифры в коде **не задокументированы**; есть `measure_launch_overhead(client)` (cubecl-std) и CUDA-graph API (`graph_prepare`/`start_capture`/`stop_capture`/`Graph::replay`) |
| Наши ядра в `si-kernels` | **Не скомпилируются**: в 0.11.4 убран `impl LaunchArg for Array<C>`, ядро принимает `&Tensor<C>` |
| Чем платим за f32 | Любой tensor-core путь = tf32 (10-битная мантисса) или bf16-операнды → нарушает инвариант «state всегда f32» без Lean-леммы и допусков |

---

## 1. Примитивы `#[cube]` в 0.11.4: точные имена и сигнатуры

### 1.1. Shared memory

Файл `cubecl-core-0.11.4/src/frontend/container/shared_memory.rs`:

```rust
// :20
pub struct Shared<E: NativeCubeType + ?Sized> { ... }

// :54 — срез в shared, длина ЧИСЛО КОМПИЛЯЦИИ
pub fn new_slice(#[comptime] len: usize) -> Self
// :75
pub fn new_aligned_slice(#[comptime] len: usize, #[comptime] alignment: usize) -> Self
// :91
pub fn len(&self) -> usize
// :120 — скаляр в shared
pub fn new() -> Self
```

* Имени `SharedMemory` в 0.11.4 **нет** (grep по `cubecl-core-0.11.4/src/` даёт только
  `ResourceLimitError::SharedMemory` в тесте `runtime_tests/launch.rs:356`).
* `Shared<[T]>` ведёт себя как срез: `smem[i] = v`, `smem.as_mut_slice()`,
  `&stage_a[a..b]` (см. пример в `runtime_tests/cmma.rs:1311-1319`).
* Атомики в shared: `Shared::<[Atomic<u32>]>::new_slice(1usize)`
  (`runtime_tests/synchronization.rs:193`, `:316`).
* Регистровый массив — `Array<T>`, тоже comptime-длина
  (`frontend/container/array/base.rs:39`: `pub fn new(#[comptime] length: usize) -> Self`).

### 1.2. Синхронизация

`cubecl-core-0.11.4/src/frontend/synchronization.rs`:

| функция | строка | смысл (из doc-комментария) |
|---|---|---|
| `sync_cube()` | :22 | запись в shared завершена + барьер куба + видимость |
| `sync_plane()` | :35 | синхронизация внутри plane/warp; «not all targets support plane-level synchronization» |
| `sync_storage()` | :62 | `sync_cube` **плюс** release/acquire на device scope («publish, `sync_storage`, then announce through an atomic»); только там, где `device_memory_scope == true` |
| `sync_async_proxy_shared()` | :77 | fence `fence.proxy.async.shared::cta`, «Experimental and subject to change» |
| `workgroup_uniform_load(reference: &E) -> E` | :96 | «workgroup-uniform load» значения из shared: идиома для барьера под `if n > 0 { sync_cube(); }` |
| `workgroup_uniform_load_atomic` | :123 | то же для `Atomic` |

`Barrier` (`frontend/barrier.rs`) — отдельная, более тяжёлая машинерия (mbarrier/TMA):

```rust
// :197  pub fn local() -> Self
// :219  pub fn shared(arrival_count: u32, is_elected: bool) -> Shared<Barrier>
// :240  pub fn shared_uninit() -> Shared<Barrier>
// :260  pub fn init_manual(&self, arrival_count: u32)
// :280  pub fn memcpy_async<C: CubePrimitive>(&self, source: &[C], destination: &mut [C])
// :306  pub fn memcpy_async_cooperative<C: CubePrimitive>(...)
// :333  pub fn memcpy_async_tx<C: CubePrimitive>(...)
// :353  pub fn arrive(&self) -> BarrierToken
// :362  pub fn arrive_and_expect_tx(&self, arrival_count: u32, transaction_count: u32) -> BarrierToken
// :391  pub fn arrive_and_wait(&self)
// :399  pub fn wait(&self, token: BarrierToken)
// :409  pub fn wait_parity(&self, phase: u32)
// :429  pub fn copy_async<C>(source: &[C], destination: &mut [C], copy_size: u32)
// :472  pub fn copy_async_checked<C>(...)
// :519  pub fn commit_copy_async(&self)
```

**Важно:** `Barrier::shared` документирован как «election must select exactly one unit;
use `UNIT_POS == 0` instead of a constant» — константа в `is_elected` даёт warning при сборке
ядра (`barrier.rs:221-227`).

### 1.3. Циклы и рантайм-границы

* Обычный `for i in 0..n`, где `n: u32` — **рантайм**-границы, НЕ разворачивается:
  `frontend/ranges.rs:36-53` (`impl<I: Int> Iterable for RangeExpand`, `expand` → `RangeLoopOp`).
* Атрибут `#[unroll]` на `for` — **полная развёртка на этапе раскрытия ядра**:
  `cubecl-macros-0.11.4/src/parse/branch.rs:25-45`, генерация —
  `cubecl-macros-0.11.4/src/generate/expression.rs:298-307`:
  ```rust
  let unroll = unroll.as_ref().and_then(|it| it.as_const(context)).unwrap_or(quote![false]);
  ...
  quote![#for_ty::for_expand(scope, #range, #unroll, |scope, #var_name #var_ty| #block);]
  ```
  и `frontend/branch.rs:89-94`:
  ```rust
  if unroll || range.const_len() == Some(1) { range.expand_unroll(scope, body); } else { ... }
  ```
  `expand_unroll` для `Range`/`SteppedRange` требует **константных** start/end/step и паникует
  иначе: `ranges.rs:339`, `:431` — `expect("Only constant start can be unrolled.")`.
  **Фактора развёртки нет**: `#[unroll(4)]` даёт в сгенерированном коде
  `for_expand(scope, range, 4, ...)`, т.е. ошибку типа (`unroll: bool`). Работают только
  `#[unroll]`, `#[unroll(true)]`, `#[unroll(false)]`.
* Шаг: `Range::step_by(n)` (`ranges.rs:22` → `SteppedRangeExpand`, `:391`), хелперы
  `range(start, end)` (`:487`) и `range_stepped(start, end, step)` (`:516`).

Практический вывод для GDN-2: циклы по `C=64`, `sub=16`, `dk=dk=64` нужно писать либо как
`#[unroll] for ... in 0..64usize` (полная развёртка на comptime, код раздувается, но index-арифметика
сворачивается), либо как рантайм-цикл с `CubeDim`, где роль счётчика играет `UNIT_POS`.

### 1.4. Tile-абстракции: что есть и чего нет

**Есть в `cubecl-core` (только CMMA / WMMA-фрагменты):**
`cubecl-core-0.11.4/src/frontend/cmma.rs`

```rust
// :73/:75
pub struct Plane; impl MatrixScope for Plane  // scope = plane (warp)
pub struct Cube;  impl MatrixScope for Cube   // scope = cube
// :94
pub struct Matrix<C: CubeType, S: MatrixScope = Plane> { ... }
// :101
pub struct MmaDefinition<A: CubeType, B: CubeType, CD: CubeType> { ... }
// re-export: pub use cubecl_ir::types::matrix::{MatrixIdent, MatrixLayout, MatrixShape, MatrixType};  (:68)
```

`Matrix` (высокоуровневый путь, «opaque WMMA fragment»):

```rust
// :244 — unsafe, надо самому load/fill
pub unsafe fn uninitialized(#[comptime] ident: MatrixIdent, #[comptime] m: usize,
                            #[comptime] n: usize, #[comptime] k: usize,
                            layout: MatrixLayout) -> Self
// :313  pub fn from_value(ident, m, n, k, layout, value: C) -> Self
// :342  pub fn from_slice(ident, m, n, k, layout, value: &[C], stride: u32) -> Self
// :374  pub fn from_tensor(ident, m, n, k, value: &TensorView<C>) -> Self
// :467  pub fn num_elems(&self, #[comptime] ident: MatrixIdent) -> comptime_type!(usize)
// :646  pub fn load_matrix<E, NO: Size>(&self, row: &[E], #[comptime] ident,
//          #[comptime] num_matrices: usize, #[comptime] transpose: bool) -> Array<Vector<E::Scalar, NO>>
// :669  pub fn load_matrix_inplace<E: Scalar, N: Size>(&self, row: &[E],
//          fragment: &mut Array<Vector<E, N>>, #[comptime] ident,
//          #[comptime] num_matrices: usize, #[comptime] transpose: bool)
// :702  pub fn store_matrix<E, N: Size>(&self, row: &mut [E],
//          registers: &Array<Vector<E::Scalar, N>>, #[comptime] ident,
//          #[comptime] num_matrices: usize, #[comptime] transpose: bool)
// :729  pub fn execute(&self, registers_a: &Array<Vector<A, NA>>,
//          registers_b: &Array<Vector<B, NB>>, registers_c: &Array<Vector<CD, NC>>)
//          -> Array<Vector<CD, NC>>
// :844  pub fn fill<C: Scalar, S: MatrixScope>(mat: &mut Matrix<C, S>, value: C)
// :867  pub fn load<C, V, S>(mat: &mut Matrix<C, S>, value: &[V], stride: u32)
// :955  pub fn load_with_layout(mat: &mut Matrix<C,S>, value: &[V], stride: u32, layout: MatrixLayout)
// :990  pub fn store<C, O, S>(output: &mut [O], mat: &Matrix<C, S>, stride: u32, layout: MatrixLayout)
// :1029 pub fn store_tensor<C, O, S>(output: &mut TensorView<O>, mat: &Matrix<C, S>)
// :1067 pub fn execute<A, B, C, D, S>(mat_a: &Matrix<A,S>, mat_b: &Matrix<B,S>,
//          mat_c: &Matrix<C,S>, mat_d: &Matrix<D,S>)
// :1114 pub fn cast<C, O, S>(input: &Matrix<C,S>) -> Matrix<O,S>
// :1167 pub fn cast_with_ident<C, O, S>(...)
// :1257 pub fn execute_elementwise_op<A: CubePrimitive, S: MatrixScope>(m_in, m_out, f)
```

`MmaDefinition` (ручной `mma.sync` с явными регистрами):

```rust
// :404  pub fn new(#[comptime] m: usize, n: usize, k: usize) -> Self
// :439  pub fn new_scaled<S: CubePrimitive>(m, n, k, #[comptime] scale_factor: usize) -> Self
// :490  pub fn elems_per_lane(&self, #[comptime] ident: MatrixIdent) -> comptime_type!(usize)
// :511  pub fn vectors_per_lane(&self, ident) -> comptime_type!(usize)
// :521  pub fn vector_layout(&self, ident) -> comptime_type!(MatrixLayout)
// :533  pub fn vector_size(&self, ident) -> comptime_type!(VectorSize)
// :564  pub fn position_of_nth(&self, lane_id: u32, nth: u32, ident) -> (u32, u32)
// :729  pub fn execute<NA, NB, NC>(&self, a: &Array<Vector<A,NA>>, b: &Array<Vector<B,NB>>,
//          c: &Array<Vector<CD,NC>>) -> Array<Vector<CD,NC>>
// :765  pub fn execute_inplace<...>(...)
// :799  pub fn execute_scaled<...>(...)
```

**Чего в `cubecl-core` / `cubecl-std` 0.11.4 НЕТ** (проверено grep'ом, не по памяти):
`linalg`, `matmul`, `Tile`, `Stage`, `TilingScheme`. `grep -rn "linalg" cubecl-0.11.4/src
cubecl-core-0.11.4/src cubecl-std-0.11.4/src` → пусто. `grep -rn "pub struct Stage\|pub struct Tile\b"`
→ пусто. Модули `cubecl-std-0.11.4/src`: `fast_math, swizzle, reinterpret_slice, trigonometry,
quant, tensor (contiguous/layout/view/virtual), event, throughput, tests`
(`cubecl-std-0.11.4/src/lib.rs:4-20`).

`TensorView<C>` из `cmma::from_tensor`/`load_tensor` — это **не** тайловое представление, а
SPIR-V-шный `OpTypeTensorViewNV`: `cubecl-core-0.11.4/src/frontend/tensor_layout.rs:37`,
`cubecl-ir-0.11.4/src/types/spirv.rs:42`, конструируется `TensorViewBuilder` (`:95`). Для CUDA
это не путь; для CUDA работает `from_slice`/`load` (адресное пространство источника сохраняется —
`cubecl-llvm-0.11.4/src/nvptx/matrix.rs:433-440`, `in_origin_space`), т.е. **load можно делать
прямо из global memory**, shared-стейджинг не обязателен.

### 1.5. Warp/plane-примитивы

`cubecl-core-0.11.4/src/frontend/plane.rs`:

```
plane_elect()                                  :62
plane_broadcast(value, index)                  :81
plane_shuffle(value, src_lane)                 :108
plane_shuffle_xor(value, mask)                 :139
plane_shuffle_up(value, delta)                 :168
plane_shuffle_down(value, delta)               :197
plane_sum(value)                               :220
plane_inclusive_sum(value)                     :244   <-- готовый warp-префикс (cumsum!)
plane_exclusive_sum(value)                     :269
plane_prod / plane_inclusive_prod / plane_exclusive_prod  :287/:311/:336
plane_max / plane_min                          :354/:372
plane_all / plane_any / plane_ballot           :390/:407/:428
```

Это прямой ответ на «cumsum по chunk-64» в GDN-2: `plane_inclusive_sum` + шаг по plane
(32 лейна) даёт префиксные суммы без shared memory.

### 1.6. Топология и атомики

`cubecl-core-0.11.4/src/frontend/topology.rs` (макрос `constant!`, все `u32`):
`PLANE_DIM` (:56), `PLANE_POS` (:63), `UNIT_POS_PLANE` (:70), `UNIT_POS` (:77),
`UNIT_POS_X/Y/Z`, `CUBE_CLUSTER_DIM*`. Плюс `CUBE_DIM`, `CUBE_POS`, `ABSOLUTE_POS*`
(используются в существующих ядрах `si-kernels/src/cuda/mod.rs`) и `terminate!()`.

`frontend/element/atomic.rs`:
`load :74`, `store :83`, `exchange :92`, `fetch_add :102`, `fetch_sub :109`, `fetch_max :117`,
`fetch_min :125`, `compare_exchange_weak :139`, `fetch_and/fetch_or/fetch_xor :150/:160/:170`.

Для f32 в CUDA-lowering это inline-PTX, единый для global и shared
(`cubecl-cpp-0.11.4/src/cuda/atomic.rs:100-135`):
```rust
let ptx = format!("atom.relaxed.{}{ftz}{vec}.{ty} $0, [$1], $2;", $op);
```
→ `atom.relaxed.add.f32 $0, [$1], $2;`. Ограничение по вектору: в LLVM-бэкенде
векторные float-атомики снимаются (`cubecl-llvm-0.11.4/src/shared/lowered_features.rs:150-155`:
`retain(|ty,_| ty.vector_size() == 1)`), а bf16-атомики убираются целиком (`:139-145`).

---

## 2. Готовый tiled matmul: есть ли и как переиспользовать

### 2.1. В cubecl 0.11.4 его нет

Факты:

* `cubecl-0.11.4/src/lib.rs` — экспортирует `cubecl_core::*`, `dry_run`, `launched`, `logging`,
  `device`, `bundle`, `environment`, `records` и (по фиче) `std = cubecl_std`. Слова `matmul`/
  `linalg` в файле нет.
* `cubecl-std-0.11.4/src/lib.rs:4-20` — списка модулей выше достаточно: matmul отсутствует.
* `grep -rln "matmul"` по `cubecl{,-core,-std}-0.11.4/src` даёт только `cmma.rs` (doc-пример) и
  throughput-пробы.

Значит `cubecl::linalg::matmul`, `cubecl::std::matmul`, `cubecl::matmul` — **не найдено**.

### 2.2. Но у нас уже есть `cubek-matmul 0.3.1` в графе

`burn-cubecl-0.22.1/Cargo.toml:159-165`:
```toml
[dependencies.cubek]
version = "0.3.1"
features = ["attention", "matmul", "matmul-multi-level", "matmul-tiled", ...]
```
`rust/Cargo.lock:2072` — `cubek 0.3.1`, `:2146` — `cubek-matmul 0.3.1`; в кэше реестра есть
`cubek-matmul-0.3.1`, `cubek-tile-0.3.1`, `cubek-std-0.3.1`.

Burn 0.22.1 целиком делегирует matmul туда: `burn-cubecl-0.22.1/src/kernel/matmul/base.rs:5-12`
```rust
use cubek::{ matmul::{ definition::{MatmulElems, MatmulGlobalElems, MatmulSetupError},
                      strategy::Strategy },
             std::InputBinding };
```

Публичный вход:

```rust
// cubek-matmul-0.3.1/src/launch.rs:16
pub fn launch_ref(
    strategy: &Strategy,
    client: &Client,
    lhs: InputBinding,
    rhs: InputBinding,
    out: TensorBinding,
    dtypes: &mut MatmulElems,
) -> Result<(), MatmulSetupError>
```

Как передать свои данные — ровно так, как это делает burn
(`burn-cubecl-0.22.1/src/kernel/matmul/base.rs:123-208`):

```rust
let (lhs_dtype, lhs_handle) = (..., InputBinding::new(lhs.binding(), dtype_to_storage_type(lhs_dtype)));
let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs: ..., rhs: ..., out: ... });
cubek::matmul::launch::launch_ref(&strategy, client, lhs_handle, rhs_handle,
                                  out.clone().binding(), &mut dtypes)?;
```

`CubeTensor::binding() -> TensorBinding`, `InputBinding::new(binding, storage_type)`.
Стратегии — `cubek_matmul::strategy::Strategy::{Tiled, MultiLevel, Auto}`
(`cubek-matmul-0.3.1/src/strategy.rs:17-25`).

### 2.3. Эпилог: хука нет

* В `launch_ref` нет ни параметра-эпилога, ни обобщённого `Fn`; `grep -rn "epilogue"` по
  `cubek-matmul-0.3.1/src` даёт 2 совпадения — оба **комментарии** о касте в
  `tiled/cmma/base.rs:530` и `tiled/cmma/launch.rs:159`.
* Единственное «дополнение» к `out = A@B` — чтение аккумулятора
  (`cubek-matmul-0.3.1/src/definition/base.rs:39-44`):
  ```rust
  pub enum AccumulatorOperand {
      /// The launch reads no accumulator: `out = lhs @ rhs`.
      Absent,
      /// The launch reads an accumulator: `out = lhs @ rhs + acc`.
      Present,
  }
  ```
  Это `beta = 1`, а не произвольный эпилог, и включается через blueprint/args, а не через
  `launch_ref`.

**Как это делают в самом cubek:** `cubek-attention-0.3.1` не берёт `launch_ref`, а пишет свой
рутин на тех же тайловых операциях: `components/stage/partition/softmax.rs`,
`components/tile/attention.rs` (`score_matmul`/`value_matmul` → `AttentionTileMatmul`), т.е.
использует `cubek_matmul::multi_level::tile::ops::matmul::Tile::mma` /
`Tile::mma_partition` (`multi_level/tile/ops/matmul.rs:17-101`) и `ops::softmax`,
`ops::copy`, `ops::elementwise`, `ops::mask`, `ops::partition`, `ops::rowwise`.

Вывод: **переиспользовать cubek-matmul «как есть» с нашим эпилогом нельзя**. Варианты:
(а) вызвать `launch_ref` и посчитать эпилог отдельным ядром (лишний проход по памяти — для
`[B·S, 512]` это дёшево, для `[B·S, 16384]` — нет);
(б) писать свой рутин на `cubek_matmul::multi_level` примитивах (дорого по времени, но это
единственный способ получить и MMA, и фьюз);
(в) писать руками на `cubecl::cmma` (§1.4) — проще всего для наших мелких матриц 64×64.

### 2.4. Какие tile-размеры он умеет

Из `cubek-matmul-0.3.1/src/multi_level/components/tile/{register,cmma}.rs`:

```rust
// register.rs:64 — «любые», список пустой
fn supported_sizes(_client, _lhs, _rhs, _acc) -> Vec<TileSize> { Vec::new() }
// cmma.rs:54 — берётся из свойств устройства
fn supported_sizes(client, lhs_ty, rhs_ty, acc_ty) -> Vec<TileSize> {
    client.properties().features.matmul.cmma.iter()
        .filter(|it| it.a_type == lhs_ty && it.b_type == rhs_ty && it.cd_type == acc_ty)
        .map(|it| (it.m, it.n, it.k).into()).collect()
}
```
Фактический набор для sm_89 — см. §5.2 (он определяется `cubecl-cuda`/`cubecl-llvm`, а не cubek).

Выбор тайла при `TileSizeSelection::MaxTileSize` — жёстко зашитые эвристики
(`multi_level/routines/selector/unit.rs`):

```rust
// :78
let max_smem = client.properties().hardware.max_shared_memory_size;
// :216-238
let (tile_size, mut partition_size) =
    match (problem.lhs_layout, problem.rhs_layout, options.tile) {
        (RowMajor, _, MinTileSize) => ((1, tile_size, tile_size),
            (scale_partition(..m,4,9), 2, scale_partition(..k,2,10))),
        (ColMajor, RowMajor, MinTileSize) => ((tile_size, tile_size, 1),
            (2, 2, scale_partition(..k,3,10))),
        (ColMajor, ColMajor, _) | (_, _, MaxTileSize) => ((tile_size, tile_size, tile_size),
            (scale_partition(..m,2,9), 2, scale_partition(..k,2,9))),
    };
let mut num_plane = 8;
// :220-231 — double buffering: партиции вдвое, num_plane /= 2
// :710 scale_partition: exp = min(axis / 2^div_exp + 1, max_exp); p = 2^exp
```
Комментарий в коде: `// Manually tested for good performance on many shapes.` (`:216`).
`CubeDim` всегда `(plane_dim, num_planes, 1)` (`multi_level/cube_dim_resource.rs:110-116`).

---

## 3. Autotune в 0.11.4

Есть, но имена другие. Модуль `cubecl-runtime-0.11.4/src/tune/` (`mod.rs:1-30` — doc-пример).

```rust
// cubecl-runtime-0.11.4/src/tune/mod.rs:5-22 (doc)
#[derive(AutotuneKey)]
struct KernelKey { size: u32 }

fn run_kernel_tuned(lhs: Tensor, rhs: Tensor) -> Tensor {
    static TUNER: LocalTuner<String, KernelKey> = local_tuner!();
    let tunables = TUNER.init(|| {
        TunableSet::new(KernelKey::new, |_key, (lhs, rhs)| (lhs.clone(), rhs.clone()))
            .with(Tunable::new("k1", |(lhs, rhs)| kernel_1(lhs, rhs)))
            .with(Tunable::new("k2", |(lhs, rhs)| kernel_2(lhs, rhs)))
    });
    TUNER.execute(&device_id, &lhs.client, tunables, (lhs, rhs))
}
```

Ключевые сигнатуры:

| элемент | путь : строка |
|---|---|
| `local_tuner!()` / `local_tuner!(name)` | `tune/local.rs:31-39` |
| `LocalTuner::<AK, ID>::new(name)` (const fn) | `tune/local.rs:50` |
| `LocalTuner::init<I,Out,Id,F>(&self, id: &ID, init_set: F) -> Arc<TunableSet<..>>` | `tune/local.rs:70` |
| `LocalTuner::execute<'a,I,Out,Id>(&self, id, client, ops: Arc<TunableSet>, inputs) -> Out` | `tune/local.rs:168` |
| `LocalTuner::fastest_identity(...)  -> Option<Id>` | `tune/local.rs:124` |
| `TunableSet::new(key_gen, input_gen)` | `tune/operation.rs:57` |
| `TunableSet::new_cloning_inputs(key_gen)` | `:70` |
| `.with(tunable)` / `.with_bounds(..)` / `.with_eviction(..)` / `.with_short_circuit(bool)` | `:85/:91/:98/:104` |
| `Tunable::new(name, func) where func: for<'a> Fn(F::At<'a>) -> Result<Out, Err>` | `tune/base.rs:35` |
| `Tunable::identified(identity, func)` | `tune/base.rs:52` |
| `Tunable::group(&TuneGroup, priority_fn)` | `tune/base.rs:104` |
| `TuneGroup::new(name, priority_fn)` / `TuneGroup::ordered(name, f, OrderedSettings)` | `tune/base.rs:203/:222` |
| `#[derive(AutotuneKey)]`, `#[autotune(anchor(exp(min=16,max=1024,base=2)))]` | `cubecl-macros-0.11.4/src/lib.rs:323`, пример `:304-320` |
| `AutotuneKey` trait (требует `Display + Hash + Eq + Serialize` под `persistence`) | `tune/operation.rs:174-190` |

Старого `Autotune<K, F>` **нет** (`grep "pub struct Autotune"` → только `AutotuneBound`,
`AutotuneLogContext`, `AutotuneOutcome`, `AutotuneResult`).

Ответ на вопрос «или придётся хардкодить tile size»: **хардкодить не обязательно**, но
автотюн в 0.11.4 — это «набор замыканий-кандидатов + кэш по ключу», т.е. сами кандидаты
(список tile/partition) вы всё равно пишете руками; автоматического перебора space-of-tiles
(как в `cubek` selection) в cubecl нет. Для 64×64-матриц дешевле один раз померить и
захардкодить, а автотюн оставить только для 512×512 проекций.

Полезное: `.with_bounds(...)` + `Bounds` дают short-circuit по времени — кандидат, чья оценка
не влезает в бюджет, не компилируется (`tune/base.rs:210-230`, `bounds_generator.rs`).

---

## 4. Стоимость запуска ядра, стримы, батчинг, async

### 4.1. Сколько мкс на launch — в исходниках цифры нет

Честный ответ: **не задокументировано**. Что есть вместо цифры:

* Прибор: `cubecl-std-0.11.4/src/throughput/base.rs:291`
  ```rust
  /// What one launch costs on top of its kernel, which a time limit allows for.
  pub fn measure_launch_overhead(client: &Client) -> core::time::Duration {
      let launch_key = ThroughputKey { mode: ThroughputMode::Launch };
      measure_peak_throughput(client, launch_key).map(|v| v.duration_per_op()).unwrap_or_default()
  }
  ```
  Ядро-зонд — `cubecl-std-0.11.4/src/throughput/runners/launch_overhead.rs:88-97`:
  ```rust
  #[cube(launch_unchecked)]
  pub fn launch_overhead<I: Numeric, N: Size>(input: &[Vector<I,N>], output: &mut [Vector<I,N>], ...)
  { if ABSOLUTE_POS == 0 { output[0] = input[0]; } }
  ```
  запускается `CubeCount::new_single()` + `CubeDim::new_single()` с `BufferArg::from_raw_parts`,
  `iterations` раз внутри `client.profile(...)`, и берётся либо device-время (CUDA events), либо
  host-время (`:60-85`). **Это и есть штатный способ получить цифру для sm_89 — надо померить**
  (по брифу: 8.5 ч прогон, 15 ядер × 9 слоёв × 4 итерации, т.е. цена вопроса огромна).

* `#[cube(launch_unchecked)]` + `BufferArg::from_raw_parts(handle, len)` — путь «без метаданных»,
  именно им пользуются пробы. Обычный `#[cube(launch)]` собирает `TensorCompilationArg`
  (shape/strides/vector_size) на каждый запуск: `cubecl-core-0.11.4/src/frontend/container/tensor/launch.rs:110-140`.

* Профилирование: `client.profile(|…| …, "name") -> Result<(O, ProfileDuration), ProfileError>`
  (`cubecl-runtime-0.11.4/src/client.rs:1615`), `ProfileLevel::{Full,…}`, логгер
  `client.utilities.logger.register_profiled` — по одному замеру на ядро, включая `CubeCount`.

* Для CUDA `TimingMethod::Device` (`cubecl-cuda-0.11.4/src/runtime.rs:211`), т.е. время ядра
  меряется на устройстве, а не host-часами.

### 4.2. Батчинг/фьюз нескольких ядер

В cubecl 0.11.4 **есть CUDA graphs** — это и есть «батчинг запусков»:

```rust
// cubecl-runtime-0.11.4/src/client.rs
pub fn graph_prepare(&self) -> Result<(), ServerError>            // :1336
pub fn start_capture(&self) -> Result<(), ServerError>            // :1358
pub fn stop_capture(&self) -> Result<Graph, ServerError>          // :1384
pub fn is_capturing(&self) -> bool                                // :1376
unsafe fn replay(&self) -> Result<(), ServerError>                // :144 (Graph::replay)
```
Документация к `Graph::replay` (`client.rs:98-108`):
> «How much of the launch path this skips depends on the backend: a hardware graph (CUDA, HIP)
> replays as one dispatch, while a software graph (wgpu) re-encodes the recorded dispatches from
> prebuilt state. Either way **pipeline lookup, binding resolution and metadata upload happened
> once, at capture**.»

Ограничения capture (там же, `:1345-1356`): внутри окна запрещены чтения/синк/профайл/запись в
handle («a recorded graph cannot carry a host copy»), и **ничего не аллоцируется** — всё, что
нужно, должно быть выделено прогревом; иначе capture падает. `replay` — `unsafe` с требованиями
liveness/no-concurrent-use/same-stream.

Других механизмов «фьюза нескольких ядер» в cubecl нет; fuse живёт в `burn-cubecl-fusion`
(по брифу он нам не помог: 273 vs 467 ток/с).

### 4.3. Стримы

* `StreamId` — `cubecl_environment::stream::StreamId`, в клиенте: `fn stream_id(&self) -> StreamId`
  (`client.rs:243`; без явной установки — `StreamId::current()`).
* `pub unsafe fn set_stream(&mut self, stream_id: StreamId)` (`client.rs:292`) с комментарием:
  > «This is highly unsafe and should probably only be used by the CubeCL/Burn projects for now.»

  Т.е. **публичного API «создай стрим, запусти туда» нет**; для graph-capture рекомендуется
  «pin the client to a dedicated stream with `set_stream`» (`:1345`).
* Внутри `CudaContext` есть ещё communication-stream: `create_cuda_stream(...)`
  (`cubecl-cuda-0.11.4/src/runtime.rs:387-390`).

### 4.4. Что документировано про async

* Каждый `launch` — это отправка в device-thread-актор: `Client::launch` → `submit` /
  `submit_blocking` (`client.rs:1294`, `:1313`), т.е. host-side цена = «постановка в очередь +
  серверная бухгалтерия», а не синхронное исполнение.
* `flush()` — «Flush all outstanding commands» (`:1325`).
* `sync() -> DynFut<Result<(), ServerError>>` (`:1407`) и
  `sync_buffers(handles) -> DynFut<...>` (`:1422`): барьер + проверка «bytes behind handles can
  be trusted». Оба возвращают future, который **сам по себе не блокирует host** (внутри —
  `submit_blocking`, т.е. блокируется только постановка задачи, не исполнение).
* `read_async`, `read_tensor_async`, `read_lazy_async` (`:310`, `:354`, `:430`).
* Т.е. пайплайн «launch → launch → … → sync» в 0.11.4 асинхронный по умолчанию; узкое место —
  не `sync`, а количество и цена постановок (что и подтверждает §4.2: capture/replay убирает
  `pipeline lookup`/`binding resolution` с каждого запуска).

---

## 5. Практические рекомендации по тайлам для sm_89

### 5.1. Какие ограничения вообще доступны из кода (и какие захардкожены)

`cubecl-cuda-0.11.4/src/runtime.rs:147-198` — всё ограничения читаются у драйвера:

```rust
let max_shared = get_attribute(device_ptr, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
let max_threads = get_attribute(device_ptr, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)? as u32;
...
HardwareProperties {
    load_width: 128,
    vector_register_count: None,          // <-- регистровый бюджет НЕ известен cubecl'у
    plane_size_min: warp_size,            // 32
    plane_size_max: warp_size,
    max_bindings: crate::device::CUDA_MAX_BINDINGS,   // device.rs:7 = 1024
    max_shared_memory_size: max_shared,
    max_units_per_cube: max_threads,
    num_streaming_multiprocessors: Some(...),
    min_tensor_cores_dim: if cmma.is_empty() { None } else { Some(8) },
    cube_mma_reserved_shared_memory: 0,
    ...
}
```

Факты для планирования:

1. **`vector_register_count: None`** для CUDA — cubecl **не моделирует register pressure** и не
   считает occupancy. Значит «сколько регистров съест тайл» придётся смотреть руками:
   `CUBECL_CUDA_DUMP_PTX=<dir>` пишет PTX (`cubecl-cuda-0.11.4/src/compute/context.rs:578-600`),
   дальше `ptxas -v` вне cubecl.
2. Shared memory запрашивается как **dynamic**: `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, …)`
   + `cuLaunchKernel(..., shared_mem_bytes as u32, …)` на **каждый** запуск
   (`context.rs:520-545`), и валидируется до запуска
   (`context.rs:555-571`): `requested > max_shared_memory_size` → `ResourceLimitError::SharedMemory`.
   Т.е. лимит 100 KB-класса на блок берётся из драйвера (в исходниках числа **нет**), но
   `set_function_attribute` вызывается на каждый launch — это ещё одна статья overhead'а.
3. `max_units_per_cube` = `MAX_THREADS_PER_BLOCK` (для sm_89 драйвер вернёт 1024), `plane = 32`.
4. Формула shared-бюджета, которой пользуется cubek (её и стоит взять как «эталон правильности»)
   — `cubek-matmul-0.3.1/src/multi_level/routines/selector/unit.rs:656-689`:
   ```rust
   em * ek * buf * dtypes.lhs_stage.size()
     + ek * en * buf * dtypes.rhs_stage.size()
     + (out_writer + acc_reader) * dtypes.acc_stage.size()
   // out_writer = p_m * p_n * tile.m * tile.n
   // acc_reader = em*en если аккумулятор читается, иначе 0
   ```
   и подбор: «Shrink the register partition until the stage footprint fits the per-cube
   shared-memory budget» (`:566-580`).

### 5.2. Что вообще может tensor core на sm_89 в 0.11.4 (жёсткие факты)

Наш дефолтный бэкенд — **LLVM/NVPTX**, а не C++/NVRTC:
`cubecl-cuda-0.11.4/src/compiler.rs:22-34`
```rust
impl Default for CudaBackend {
    fn default() -> Self { if cfg!(feature = "cpp") { CudaBackend::Cpp } else { CudaBackend::Llvm } }
}
```
(в нашем workspace `cubecl/cuda-cpp` не включён; `si-cli/cuda = ["burn/cuda"]`, `si-cli/Cargo.toml:43`).

Для LLVM-пути свойства **урезаются** до того, что бэкенд реально умеет
(`cubecl-llvm-0.11.4/src/shared/lowered_features.rs:33-98`), и это вызывается из
`cubecl-cuda-0.11.4/src/runtime.rs:376-378` (`CudaBackend::Llvm → restrict_features(.., Nvptx)`).

Итоговый список доступного **после** урезания:

| семейство | что остаётся (NVPTX) | строка |
|---|---|---|
| `cmma` (WMMA, `cmma::Matrix`) | `f16×f16→{f16,f32}`, `bf16×bf16→f32`, `tf32×tf32→f32` **только (16,16,8)** | `lowered_features.rs:69-78` |
| `mma` (ручной `mma.sync`, `MmaDefinition`) | `{f16,bf16}×{f16,bf16}→f32`, `i8/u8→i32`, `tf32×tf32→f32` при m=16, n=8, **k∈{4,8}** | `:79-95` |
| `cube_mma` (`MatrixScope::Cube`) | **выключено** (`matmul.cube_mma = Default::default()`) | `:125` |
| `scaled_mma` (fp8/fp6/fp4) | **выключено** | `:126` |
| TMA / clusters / copy_async / mbarrier | **выключено**: `features.tma=..`, `copy_async=false`, `OpaqueType::Barrier` удалён | `:131-138` |
| bf16-атомики, векторные float-атомики | удалены | `:139-155` |

Исходные (до урезания) списки для справки:
`cubecl-cpp-0.11.4/src/cuda/mma/cuda_compiler.rs:9-72` (WMMA: 3 формы `(16,16,16)/(32,8,16)/(8,32,16)`
для f16→f16, f16→f32, i8, u8; для `>=80` — bf16→f32 в тех же трёх формах и TF32→f32 при
`(16,16,8)`), `.../ptx_wmma_compiler.rs:328-397`, `.../mma/manual.rs:49-151` (mma.sync: f16/bf16
m16n8k16→f32, **tf32 m16n8k8→f32**, i8/u8 m16n8k32, fp8/… m16n8k32 для `>=89`).

**Вывод про f32 vs bf16.** Матричного умножения «f32 × f32 → f32» на tensor cores нет ни в одном
списке. Варианты:

* **tf32** (`cubecl::prelude::tf32`, тип есть: `cubecl-core-0.11.4/src/frontend/element/float/tensor_float.rs:12-60`;
  в LLVM-tf32 округление специально реализовано как `__float_to_tf32`:
  `cubecl-llvm-0.11.4/src/nvptx/matrix.rs:134-150` `round_tf32`). 10 бит мантиссы на входе,
  f32-аккумулятор. Для GDN-2 это изменение численного контракта → нужна Lean-лемма/допуск
  (инвариант 1 и 2 брифа).
* **bf16-операнды / f32-аккумулятор** — то же самое, но 8 бит мантиссы.
* **f32 без tensor cores** (register-tile FMA через `TileMatmulKind::Register`-стиль) — точная
  арифметика, но пик fp32 в ~4 раза ниже; для наших объёмов (512×512×512 = 134 MFLOP на
  матрицу) это может быть полностью приемлемо, а для `[B·S,16384]` — нет.

Практический приём: `cubecl-std-0.11.4/src/throughput/` умеет померить `compute_cmma`,
`compute_direct`, `memory_*`, `launch_overhead` (`throughput/base.rs:14`, `:181`, `:239`) — то есть
можно получить реальные TFLOP/s обоих путей на 4060 Ti и решать по числу, а не по вере.

### 5.3. Рекомендуемые тайлы под наши матрицы (с обоснованием)

Матрицы в chunked-GDN-2 на один (batch·head), при `C=64`, `dk=dv=64`, `d_model=512`:

| операция | форма | комментарий |
|---|---|---|
| q/k/v/b/w/f проекции | `[B·S,512] @ [512,512]` | 512×512×512, самое «крупное» |
| `A = (U Kᵀ)·decay` | `[64,64] @ [64,64]ᵀ` | 64×64×64 |
| `solve_tril` / `T` | треугольник 64×64, блочно 16×16 | не matmul, подстановка |
| `chunk_state` `E = U − W S`, `S' += Kᵀ E` | `[64,64]`, `[64,64] @ [64,64]` | 64×64×64 |
| выход `o = Sᵀ q` | `[64,64]` | 64×64×64 |
| DCA (8 голов, k_first/k_last 2) | 64×64 | как выше |
| lm_head | `[B·S,512] @ [512,16384]` | P1 брифа, память важнее тайлов |

Оценки бюджета shared по формуле из §5.1 (мой расчёт по формуле
`unit_stage_smem_bytes`, `f32` = 4 B, double buffering `buf=2`, `acc` отсутствует):

| tile (m,n,k) | stage (m,n) | partition (p_m,p_k) | em/ek/en | shared, байт |
|---|---|---|---|---|
| (32,32,32) | (32,32) | (2,2) | 32/32/32 | `32·32·2·4 + 32·32·2·4 + (2·2·32·32)·4` = 8 192+8 192+16 384 = **32 768** |
| (64,64,64) | (64,64) | (2,2) | 64/64/64 | `64·64·2·4·2 + (2·2·64·64)·4` = 65 536+65 536 = **131 072** — уже сверх типичного opt-in лимита блока |
| (64,64,64) | (64,64) | (2,2), **без** double buffering | 64/64/64 | `64·64·4·2 + (2·2·64·64)·4` = 32 768+65 536 = **98 304** — на грани |
| (16,16,8) tf32 (одна fragment-плитка) | — | — | — | фрагменты в регистрах, shared только под стейдж операндов |

Практические рекомендации:

1. **Для 512×512 (проекции)** — единственное место, где tensor cores окупаются. Разумно
   `tile = (32,32,32)` или `(64,64,64)`, `stage = tile`, `partition = (2,2)`, `plane_dim = 32`,
   `num_planes = 4…8` (CubeDim 128…256), double buffering по shared-бюджету. Обоснование:
   формула выше (32K–98K shared), лимит — `max_shared_memory_size` из драйвера (валидация
   `context.rs:555-571`), `num_planes` кратен plane (иначе `CubeDimResource::as_plane_resource`
   падает, `cube_dim_resource.rs:18-30`).
2. **Для 64×64 (A, T, chunk_state, o)** — tensor cores **не нужны**: 64·64·64 = 262 KFLOP;
   один cube (128–256 потоков) с `Shared::new_slice(64*64*2)` = 32 KB и регистровыми тайлами
   `4×4` на поток даёт 256 FMA на поток — это уже «память/латентность», а не FLOPs.
   Здесь выигрыш даёт **фьюз** (A + solve + state в одном ядре), а не тайлинг. Именно это
   и требует §4 P2 брифа.
3. **Для 64×16 sub-chunk (recursive doubling)** — 16×16 блоки вообще не про tensor cores
   (для tf32 минимум `m=16, n=8, k=8`, т.е. 16×16×8 — уже на грани, а K=16 надо бить на 2 шага).
   `plane_inclusive_sum`/`plane_shuffle` на 32 лейнах здесь дешевле.
4. **f32 или bf16**: state и накопления — f32 обязательно (инвариант 2 брифа). Если очень нужен
   tensor-core для 512×512 — единственный вариант, не ломающий «f32-аккумулятор», это **tf32**
   (m16n8k8 / 16×16×8), и он требует Lean-леммы о допуске: tf32 усекает мантиссу до 10 бит на
   *входе* умножения (`round_tf32`), аккумулятор остаётся f32. bf16 (8 бит) — хуже и по точности,
   и без выигрыша в скорости на Ada относительно tf32.
5. **Регистровое давление**: cubecl его не считает (`vector_register_count: None`). Практическое
   правило из формулы: аккумулятор на поток = `(p_m·tile_m)·(p_n·tile_n) / (plane_dim·num_planes)`
   f32-значений. При `tile=(32,32)`, `p=(2,2)`, 256 потоков → `(64·64)/256 = 16` f32/поток —
   комфортно; при `tile=(64,64)`, `p=(2,2)`, 256 потоков → 64 f32/поток + адреса → уже
   спалл/recompile-риск. Меряется только `CUBECL_CUDA_DUMP_PTX` + `ptxas -v`.

---

## 6. Подводные камни 0.11.4, которые нас укусят

### 6.1. Наши текущие ядра не соберутся (критично)

`si-kernels/src/cuda/mod.rs` написан под API 0.10:

```rust
#[cube(launch)]
pub fn recurrent_step<F: Float>(q: &Array<F>, k: &Array<F>, ..., state: &mut Array<F>, ...)
```

В 0.11.4 `impl LaunchArg for Array<C>` **удалён**:

* 0.10: `cubecl-core-0.10.0/src/frontend/container/array/launch.rs:124` — `impl<C: CubePrimitive> LaunchArg for Array<C>`
* 0.11.4: такого файла нет (`container/array/` = только `base.rs`, `mod.rs`), а `LaunchArg`
  реализован для: `Sequence<C>` (`sequence/launch.rs:65`), `Box<[C]>` (`slice/launch.rs:137`),
  `[C]` (`:150`), `Tensor<C>` (`tensor/launch.rs:110`), `OwnedTensor<C>` (`:144`),
  `TensorMap<E,K>` (`tensor/tensormap.rs:155`).

Портирование: аргументы → `&Tensor<F>` (и `.as_slice()` внутри), либо `&[F]`/`&mut [F]`
(`launch_unchecked` + `BufferArg`). Примеры канонического вида — `runtime_tests/cmma.rs:221-259`,
`runtime_tests/synchronization.rs:90-130`.

Дополнительно: `si-kernels/Cargo.toml:12` объявляет `cubecl = { workspace = true, optional = true }`,
а `cuda = ["dep:cubecl"]` не включает ни `cubecl/cuda`, ни `cubecl/stdlib`. Для запуска нужен
клиент (он придёт из burn), но для `cubecl::std::*` (throughput-пробы, `MatrixBatchLayout`)
нужен `stdlib` — он уже включён в графе транзитивно (`cubek-std-0.3.1/Cargo.toml:46-49` требует
`cubecl` с `features=["stdlib"]`), т.е. `cubecl::std` доступен.

### 6.2. Barrier / async-copy недоступны на дефолтном бэкенде

`lowered_features.rs:131-138` снимает `features.tma`, `cube_cluster`, `copy_async` и
`OpaqueType::Barrier`; в `cubecl-llvm-0.11.4/src/nvptx/` нет понижения для `InitOp`/`ArriveOp`/
`CpAsyncOp`/`TmaLoadOp` (grep по этим именам в `src/nvptx` — пусто, есть только `SyncOp` и
`ldmatrix`/`stmatrix`/`mma`). Тесты в cubecl-core сами себя пропускают:
`runtime_tests/cmma.rs:1404` — `if !client.properties().supports_type(OpaqueType::Barrier) { skip }`,
`runtime_tests/barrier.rs:24,181,211`.

Следствие: `Barrier::shared(..)` + `memcpy_async_cooperative` (как в `runtime_tests/cmma.rs:1304-1319`)
— **не наш путь**. Стейджинг: обычные `Shared::new_slice` + циклы загрузки + `sync_cube()`.

Если очень нужен C++/NVRTC-путь (TMA, барьеры, fp8), есть фича `cubecl/cuda-cpp`
(`cubecl-0.11.4/Cargo.toml:45`: `cuda-cpp = ["cubecl-cuda?/cpp"]`), но предупреждение из
`cubecl-cuda-0.11.4/src/compiler.rs:18-20`:
> «The `cpp` feature selects which one a default `CudaCompiler` runs, rather than which one exists,
> so a crate elsewhere in the graph enabling it changes the default and cannot take the other away.»

Т.е. включение меняет бэкенд **для всего графа** (включая ядра burn) — это надо мерить отдельным
прогоном, а не «поставить и посмотреть».

### 6.3. Прочие ловушки

1. **`Shared`/`Array` только comptime-размеров** (`shared_memory.rs:54`, `array/base.rs:39`) —
   динамический размер shared невозможен; при `chunk/tile` как рантайм-параметре придётся либо
   фиксировать их компиляционно, либо пере-компилировать ядро на каждое значение (кэш ядер
   keyed by `KernelId`, так что это дорого).
2. **`#[unroll]` с рантайм-границами — паника раскрытия** («Only constant start can be unrolled»,
   `ranges.rs:433`), а `#[unroll(N)]` не компилируется (см. §1.3).
3. **Аккумулятор нельзя грузить без layout**: `load` ассертит
   `assert_ne!(mat.ident, MatrixIdent::Accumulator, "Loading accumulator requires explicit layout. Use `load_with_layout` instead.")`
   (`cmma.rs:888`, повтор в `load_tensor` `:938`).
4. **Doc-пример в `cmma.rs:8-45` устарел** и не компилируется: он вызывает
   `cmma::Matrix::<f16>::new(MatrixIdent::A, 16, 16, 16, MatrixLayout::RowMajor)` — такой
   функции нет, есть `from_value`/`from_slice`/`from_tensor`/`uninitialized` (§1.4). Копипаста
   из доки не соберётся.
5. **Валидация cmma по списку устройства** — при неверной форме/типе ошибка **на этапе раскрытия
   ядра**: `cmma.rs:265-296` (сообщение — `:280`: «the device doesn't support a {rows}x{cols} {ident} cooperative
   matrix fragment of {elem}`; supported configurations: …»). Для f32-операндов это сработает
   всегда (§5.2).
6. **`execute_elementwise_op`/`cast` ограничены layout'ом фрагмента**:
   `cast` между разными `MatrixIdent` — ошибка (`cubecl-llvm-0.11.4/src/nvptx/matrix.rs:578-583`,
   `MatrixRelayoutUnsupported`), а каст с разным числом элементов на лейн — тоже ошибка
   (`:596-604`, «convert through memory instead»). Для эпилога «f32-аккумулятор → bf16-выход»
   это значит: писать в память и читать обратно, либо использовать `f32`-выход.
7. **bf16/f16-аккумулятор в `Matrix`**: `cmma::Matrix::<f32, Cube>` в тестах встречается, но
   `cube_mma` на NVPTX снят (§5.2) → `MatrixScope::Cube` — не наш путь; только `Plane`.
8. **Редукций «из коробки» нет**: `plane_sum`/`plane_max` работают в пределах plane (32), для
   cube-wide редукции нужен свой шаг через `Shared` + `sync_cube()` (образец —
   `runtime_tests/synchronization.rs:90-130`). Готовых `shared reduce`/`block reduce` в
   0.11.4 **не найдено** (в `cubecl-std` есть `quant`, `tensor`, `throughput`, `event` — нет reduce).
9. **`terminate!()` посреди ядра** + барьеры = ловушка: если часть потоко вышла, `sync_cube()`
   не соберёт всех. В наших ядрах `terminate!()` уже используется в «хвостовых» ветках —
   при добавлении shared-тайлинга это надо переделать в `if idx < n { ... }`.
10. **`sync_storage` — не «бесплатный barrier»**: он даёт device-scope только там, где
    `features.device_memory_scope == true` (на CUDA — да, `runtime.rs:361-363`;
    на wgpu — нет), иначе это просто cube-barrier и чтение чужих записей даёт stale
    (`synchronization.rs:44-61`).
11. **Запись в handle внутри graph-capture запрещена** — «feed fresh inputs by writing *between*
    replays instead» (`client.rs:1345-1352`). Т.е. CUDA-graph быстро убирает launch-overhead, но
    не даёт «подменить входные данные внутри графа»; для обучения это значит: граф на
    фиксированные буферы + `memcpy` в них между replay.
12. **`max_bindings = 1024`** (`cubecl-cuda-0.11.4/src/device.rs:7`) — не проблема для нас, но
    объясняет, почему `Array` как аргумент вообще убрали: буферы передаются через `Tensor`.
13. **f64 на CUDA-пути** — `FloatKind::F64` встречается только в `cubecl-cpp/src/cuda/convert.rs`
    (касты констант); в списках matrix-форм и в `mma_type` (`nvptx/matrix.rs:641-660`) f64 нет.
    Для Lean-сверки f64 остаётся на CPU (`si-core`), как и записано в брифе.

---

## 7. Что из этого следует делать (кратко, без выбора «опций»)

1. **Сначала портировать `si-kernels` на API 0.11.4** (`&Tensor<F>` вместо `&Array<F>`,
   `#[cube(launch)]`/`launch_unchecked` + `BufferArg`). Без этого пункты 2–4 не имеют смысла:
   сейчас крейт под фичей `cuda` не соберётся.
2. **Фьюзить GDN-2 на 64×64 руками на `cubecl::cmma` не нужно**: тайл 64×64 при `dk=dv=64`
   — это 262 KFLOP, tensor cores не окупаются. Правильный рычаг — **один cube на
   (batch·head, chunk) с `Shared::new_slice` (32 KB) + `sync_cube()` + `plane_inclusive_sum`**,
   который делает `A → T(solve_tril по 16×16) → E → S' → o` в одном запуске. Это убирает
   ~15 запусков/слой из P2 брифа.
3. **512×512-проекции** — единственное место под tensor cores: `tile=(32,32,32)`,
   `stage=tile`, `partition=(2,2)`, `CubeDim=(32, 4..8)`, tf32 (с Lean-леммой о допуске) либо
   `cubek-matmul 0.3.1` через `launch_ref` (эпилога не будет — эпилог отдельным ядром).
4. **Перед правками измерить три числа** встроенными приборами 0.11.4, а не по ощущениям:
   `measure_launch_overhead(&client)`, `ThroughputKey::Compute{Direct,Cmma}`, `memory_*`
   (`cubecl-std-0.11.4/src/throughput/base.rs`). Они уже написаны и кэшируются.
5. **Не рассчитывать на `Barrier`, TMA, `copy_async`, fp8** на дефолтном бэкенде (§6.2).
   Если они понадобятся — это отдельная ветка с `cubecl/cuda-cpp` и полной перепроверкой
   ядер burn.
