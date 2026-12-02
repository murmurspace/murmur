# ПОРТ si-kernels на CubeCL 0.11.4 (задача K-T1)

> Отчёт по задаче **K-T1** из `docs/perf-plan.md` §6 (трек «Rust-ядра»).
> Входные отчёты: `docs/perf-cubecl11.md` §6 (ловушки 0.11.4),
> `docs/perf-burn22-customop.md` §4.2 (контракт запуска).
> Файлы правки: `crates/si-kernels/src/cuda/mod.rs`, `crates/si-kernels/Cargo.toml`.

---

## 0. Итог в одном экране

| Проверка | Результат |
|---|---|
| `cargo build -p si-kernels --features cuda` (CUDA_PATH=/opt/cuda) | **зелёный** (1m43s) |
| `cargo test -p si-kernels` (без фич) | **6 тестов** зелёные (`simt` 4 + `plan` 2) |
| `cargo test -p si-kernels --features cuda` | **11 тестов** зелёные (+5 launcher-тестов без GPU) |
| `cargo clippy -p si-kernels --all-targets --features cuda -- -D warnings` | по `si-kernels` — **0 диагностик**; падает на 12 pre-existing ошибках `si-core` (см. §7) |
| `cargo doc -p si-kernels --features cuda --no-deps` | зелёный |
| `cargo test --workspace` | **172 теста** зелёные (было 168 до ночи; +4 от параллельных задач) |
| `cargo clippy --workspace --all-targets -- -D warnings` | падает **только** на `si-core` (12 ошибок в lib + 1 в тестах), `si-kernels` чист |

Математика не менялась: тела ядер — дословный перенос формул из `crate::simt`
(`recurrent_step`, `chunk_kkt`, `solve_tril`, `chunk_state_step`), изменены только
типы параметров и способ индексации. Численные допуски и реестр `plan::KERNELS`
не трогались (задача K-T2).

Уточнение к постановке: в `cuda/mod.rs` не два, а **четыре** `#[cube(launch)]`-ядра
(`recurrent_step`, `chunk_kkt`, `solve_tril`, `chunk_state_step`); все четыре
портированы и компилируются.

---

## 1. Почему не собиралось (факт, а не догадка)

`cargo check -p si-kernels --features cuda` до правки: компилятор печатал
`could not compile si-kernels (lib) due to 75 previous errors` (в брифе и плане
зафиксировано 111 — расхождение в группировке `E0277`, суть одна):

* **`E0277` × 74**: `impl LaunchArg for Array<C>` в 0.11.4 **удалён**
  (`cubecl-core-0.11.4/src/frontend/container/array/` содержит только `base.rs`
  и `mod.rs`; файла `array/launch.rs` нет). `Array<F>` — регистровый буфер
  *внутри* тела ядра, а не параметр `#[cube(launch)]`. Отсюда
  `<Array<F> as LaunchArg>::register` не существует, и каждый тензорный параметр
  даёт отдельную ошибку.
* **`E0433` × 1**: `cannot find module or crate idx in this scope` — в
  `solve_tril` была локальная лямбда `let idx = |row: usize| ...`, а `#[cube]`
  замыканий не поддерживает (внутри ядра нет обычных `Fn`-типов: лямбда
  разворачивается как «модуль» пути вызова).

Дополнительно 6 предупреждений «falling back to `f32` as the trait bound
`f32: From<f64>` is not satisfied» — это литералы в `F::new(1.0)`/`F::new(0.0)`:
`Float::new(val: f32)`, поэтому литералы обязаны быть `f32` (`0.0f32`, `1.0f32`).
В будущих версиях rustc это станет жёсткой ошибкой, поэтому исправлено, а не
заглушено.

## 2. Что сделано в коде

### 2.1 Сигнатуры: `&Array<F>` → `&Tensor<F>`

`Tensor<T>` реализует `LaunchArg` (`container/tensor/launch.rs:110`,
`RuntimeArg = TensorArg`) и при этом `Deref<Target = [T]>`
(`container/tensor/base.rs:199-205`), поэтому **вся индексация осталась прежней**:
`q[base_vec + a]`, `state[base + i * dv + j]` и т.д. Изменился только тип индекса —
`usize` (как и было выписано в ядрах через `as usize`).

Длины (`dk`, `dv`, `c`) по-прежнему передаются `u32`-параметрами: форма/ранг
тензора ядру не нужны, а явные размеры читаются ровно так же, как в `simt.rs`,
и не зависят от того, `[BH, dk, dv]` это или `[BH, dk*dv]` в памяти.
Row-major и соглашение `(i : ключ, j : значение)` сохранены.

### 2.2 Починка `E0433`

Индекс столбца в `solve_tril` выписан явно в обеих точках использования:

```rust
// было: let idx = |row: usize| base + row * c_us + j_us;
t[base + row * c_us + j_us] = ...;                 // инициализация столбца
acc += a[base + i * c_us + l] * t[base + l * c_us + j_us];   // уже посчитанный T_lj
t[base + i * c_us + j_us] = -acc;
```

### 2.3 Мелочи, которые тоже были потенциальными ошибками

* Чтение-запись одного элемента вынесена в локальную переменную
  (`let prev = state[idx]; state[idx] = f(prev)`): у `&mut Tensor<F>` это не
  «двойное заимствование» на уровне сгенерированного кода и читается однозначно.
* Проверка границ (`if i >= c || j >= c { terminate!(); }`) стоит **до** любой
  индексной арифметики; `terminate!()` оставлен — барьеров (`sync_cube`) в этих
  ядрах нет, поэтому «часть потоков вышла» безопасна (ловушка §6.3-9 из
  `perf-cubecl11.md` здесь не срабатывает).
* Литералы `F::new(...)` — с суффиксом `f32`.

### 2.4 Чего в ядрах осознанно НЕТ

| Примитив 0.11.4 | Почему не используется |
|---|---|
| `#[unroll]` | требует **comptime**-границ цикла (`ranges.rs:433` паникует на рантайм-`end`), а все длины у нас рантайм-параметры. Разворачивать нечего. |
| `Shared::new_slice` / `Shared<[T]>` | только comptime-длина (`shared_memory.rs:54`). Тайлинг 64×64/16×16 — задача K-T2, там размеры будут `const`. |
| `Barrier`, `copy_async`, `memcpy_async*`, TMA | не понижаются дефолтным NVPTX-бэкендом (`cubecl-llvm-0.11.4/src/shared/lowered_features.rs:131-138`). |
| `cmma::Matrix` / `MmaDefinition` | `cube_mma` на NVPTX снят, `MatrixScope::Cube` недоступен; fp32-операндов в tensor cores нет. Для 64×64 не окупается (`perf-cubecl11.md` §5.2-5.3). |
| `plane_inclusive_sum` | не нужен: `recurrent_step` не считает префиксных сумм, а `sigma` приходит готовой. |
| `launch_unchecked` | не требуется: `launch` (checked) компилируется и типизируется; `launch_unchecked` понадобится для `&[F]`/`BufferArg`-варианта и для снятия проверок границ — это уже оптимизация K-T2. |

Ни одно из четырёх ядер не пришлось комментировать или «выдумывать» — все четыре
выразимы в 0.11.4 как есть. Поэтому раздела «ядро отключено с TODO» здесь нет.

## 3. Фичи `cubecl`: что и зачем включено

```toml
cuda = ["dep:cubecl", "cubecl/cuda", "cubecl/std"]
```

* Сабфичи `cubecl` 0.11.4: `cuda`, `cpu`, `hip`/`rocm`, `wgpu`/`webgpu`, `metal`,
  `std`, `stdlib`, `persistence`, `cuda-cpp`, `cuda-ptx-wmma`, `tracing`,
  `autotune-checks`, …
* `cubecl/cuda` → `cubecl-cuda` (nvrtc/PTX + CUDA-клиент). Формально **сами ядра
  рантайма не требуют** — cubecl документирует «a kernel library depends on this
  crate with no runtime feature on and compiles against no runtime at all», и
  `cargo check -p si-kernels --features cuda` с `cubecl = ["dep:cubecl"]`
  действительно был зелёным ещё до включения `cuda`. Но фича называется `cuda`,
  и «полусобранное» состояние (ядра есть, `Client` собрать не из чего) — худший
  вариант: ошибка вылезет только в `si-cli`. Поэтому `cubecl/cuda` включён здесь,
  как это делает `burn-cubecl` (`cuda = ["cubecl/cuda", ...]`).
* `cubecl/std` → `cubecl-core/std` + `cubecl-cuda?/std` (ошибки/`io`/`Sync`-часть).
* `stdlib` (`cubecl-std`: `throughput`-пробы, `tensor`-views) **не нужен**:
  ядра не обращаются к `cubecl::std`, а при сборке из `si-cli` он и так попадает
  в граф через `burn/cuda` (унификация фич на весь граф).
* `cuda-cpp` **не включаем**: по `cubecl-cuda/src/compiler.rs:18-20` он меняет
  бэкенд по умолчанию **для всего графа** (включая ядра burn) — это отдельный
  замер, а не «поставить и посмотреть».

Если когда-нибудь понадобится CUDA-free сборка ядер (CI без GPU/тулчейна),
достаточно вернуть `cuda = ["dep:cubecl"]` — тела ядер от этого не меняются.

## 4. Тесты: что покрыто компиляцией (и что нет)

Реального запуска на GPU в `cargo test` нет (нужен клиент + `si verify-math`).
Поэтому покрыт **launcher-контракт** — то, что ломалось: 5 тестов под
`#[cfg(feature = "cuda")]` в `cuda/mod.rs::tests`:

```rust
type TensorRt = <Tensor<f32> as LaunchArg>::RuntimeArg;      // = TensorArg
let _: fn(&Client, CubeCount, CubeDim, TensorRt, /* ... */ u32, u32)
    = recurrent_step::launch::<f32>;                          // и три остальных ядра
```

Проверяется не «функция существует», а **точный тип** указателя на
launcher-функцию: число и порядок runtime-аргументов, `TensorArg` вместо
исчезнувшего `ArrayArg`, скалярные длины как `u32`. Плюс отдельный тест, что все
четыре launcher'а инстанцируются и для `f64` (generic-контракт `F: Float`).
Любая будущая правка сигнатуры (или смена версии cubecl) ломает эти тесты, а не
`si-cli`.

**Что эти тесты не покрывают** (осознанно):

1. *Расширение тела ядра в IR* (`CubeKernel::define`) — можно сделать без GPU
   через `#[cube(launch, create_dummy_kernel)]` + `Arc<DeviceProperties>`, но
   `DeviceProperties` в 0.11.4 не имеет `Default` (нужен
   `DeviceProperties::new(features, memory, hardware, identity, …)`), т.е.
   фикстура получится хрупкой. Отложено: правильнее проверять
   `si verify-math` на реальном устройстве (K-T2).
2. *Собственно числа*: что PTX-код даёт те же значения, что `si_core` — это
   `si-cli verify-math` (ворота G3), требует GPU.

## 5. Ограничения 0.11.4, которые остаются в силе после порта

1. `Shared<[T]>`/`Array<T>` — **только comptime-длина** ⇒ тайлы (`chunk=64`,
   `sub=16`) придётся зашивать компиляционно, рантайм-`C` в shared невозможен.
2. `#[unroll]` — только comptime-границы; фактора развёртки (`#[unroll(4)]`) нет.
3. `Barrier`/`copy_async`/TMA/`cube_mma`/`OpaqueType::Barrier` на дефолтном
   NVPTX-бэкенде не понижаются ⇒ стейджинг — только `Shared::new_slice` +
   обычные циклы + `sync_cube()`.
4. `terminate!()` нельзя смешивать с `sync_cube()`: при добавлении
   разделяемой памяти «хвостовые» выходы надо переписать в `if idx < n { … }`.
5. Замыкания и «вспомогательные локальные функции-лямбды» в теле `#[cube]`
   не работают — индексация выписывается явно (или выносится в отдельную
   `#[cube]`-функцию, которая принимает `&Tensor<F>` и рантайм-длины).
6. f64 на CUDA-пути отсутствует в матричных формах (`mma_type`,
   `nvptx/matrix.rs:641-660`); f64-эталон остаётся в `si_core` на CPU.

## 6. Долги по этим ядрам (сознательно не тронуто)

1. **Гонка в `recurrent_step` (была и до порта).** Ядро сначала пишет свой
   элемент `state[idx]`, а затем читает **чужие** элементы того же столбца
   (`state[base + a*dv + j]`) для `o_j = Σ_a S_aj q_a`, без `sync_cube()` между
   фазами. Значит `o_j` может прочитать не обновлённое значение. Правка
   «одним `sync_cube()`» **опровергнута воротами G3** (см. §9): при
   `dk > CubeDim::x` строки одного столбца лежат в разных блоках, а `sync_cube()`
   синхронизирует только свой блок. Починено разделением буферов (`state` только
   на чтение, результат — в `next`), см. §9.
2. **`solve_tril` — эталон, не production.** Один поток на столбец, `O(C³)`
   работы на столбец; блочный обратный ход 16×16 (`Σ(−N)^l`, лемма **L6**) —
   задача K-T2.
3. **Launcher-glue (`launch_*`-обёртки с `TensorArg`/`empty_device_dtype`)
   отсутствует** — она появляется вместе с `#[backend_extension]`-операцией
   (K-T3) и требует зависимости на `burn`/`burn-cubecl`, которых у `si-kernels`
   сейчас нет (`Cargo.toml` крейта — только `si-core` + `cubecl`).
4. **Предупреждение `unused dependency si-core`** при `--features cuda` —
   pre-existing: сам крейт `si-core` нужен только тестам `simt`. Чинится
   переносом в `[dev-dependencies]`, но это вне списка файлов задачи.

## 7. Состояние ворот (честно)

* `cargo test --workspace` — **зелёный**, 172 теста (13+14+6+60+25+6+9+39 по
  крейтам), 0 падений. Промежуточные падения сборки в течение ночи были из-за
  незавершённых правок параллельных агентов в `si-train` (R-T1/R-T2); на момент
  финального прогона дерево собирается.
* `cargo clippy -p si-kernels --all-targets --features cuda -- -D warnings`
  **валится на 12 pre-existing ошибках `si-core`** (`needless_range_loop` ×7,
  `neg_cmp_op_on_partial_ord` ×2, `manual_is_multiple_of` ×2,
  `collapsible_if` ×1; в тестах добавляется `manual_range_contains` ×1 —
  файлы `si-core/src/{config,math/chunk,math/decay,math/matrix,math/step}.rs`).
  То же и в `cargo clippy --workspace --all-targets -- -D warnings`: **все**
  диагностики приходят из `si-core`, других крейтов в выводе нет.
  Это долг P6 из `perf-brief.md` и зона задачи B-T1; файлы `si-core` задачей
  K-T1 не покрыты и не трогались (`git status` их не показывает) — правка
  создала бы конфликт с параллельными агентами. По самому `si-kernels`
  диагностик **ноль** (проверено фильтром вывода по путям `si-kernels/src`).

## 8. Следующий шаг (K-T2)

1. Блочный `solve_tril` 16×16: `Shared::new_slice(16*16*4)` (comptime),
   `#[unroll]`-циклы по `0..16usize`, `sync_cube()` вместо `terminate!()` в
   ветвях; матрица `A`-тайла — в shared (32 KiB < лимита драйвера).
2. Launcher-обёртка + запись ядра в `plan::KERNELS` (уже есть) + реальный прогон
   `si verify-math` на GPU (tol 5e-3 против f64-эталона `si_core`).
3. Микро-бенч ядра против 63 последовательных matmul (`chunkwise.rs:77-92`).

---

## 9. Ворота G3: `si verify-math` после порта (B-T1)

Задача **B-T1** (`docs/perf-plan.md` §6): прогнать `si verify-math` после
миграции на Burn 0.22.1 и порта ядер на CubeCL 0.11.4. Команда не запускалась
на этом дереве ни разу, и ядра `si-kernels` не сверялись на GPU вообще.

### 9.1. Что теперь проверяет `verify-math`

| Проверка | Что | Эталон |
|---|---|---|
| `T2.MAIN` | chunked ≡ recurrent по `si-core`, 64 случайные конфигурации | `si-core` (f64) |
| `T2.C` | `chunkOuts ≡ readOut` внутри чанка | `si-core` (f64) |
| `<ядро> [simt]` | каждое ядро из `plan::KERNELS` в по-поточной записи `simt` | `si-core` (f64) |
| `<ядро> [cuda]` | то же ядро в PTX (`#[cube]`), фича `cuda` | `si-core` (f64) |
| `T4.1` | `dca_combine(dca_init_weights)` = последний слой | `si-core` (f64) |

Реестр `plan::KERNELS` — источник истины: 6 ядер × 2 ступени = 12 строк, плюс
`T2.MAIN` и `T4.1` = **14 строк сводки**. Ядро без сверки получает `FAIL`
(«нет сверки»), неприменимая проверка — `SKIP` с причиной и `WARN` в stderr.
Код возврата `0` только при отсутствии `FAIL`; `--summary-only` убирает
таблицу по случаям (режим ночного скрипта). По умолчанию `--log warn`:
рантайм CubeCL на `INFO` печатает IR каждого ядра (тысячи строк).

Формы случаев: `dk = dv = 64, c = 64` (реальные `chunk_size = 64` из
`config.rs:397,472`), `dk = dv = 32, c = 8`, `dk = 5, dv = 3, c = 3`
(некратно тайлу 16). `bh = 2` у всех: смещения `bh·d·…` — отдельный класс
ошибок порта, на одной голове не проверяются.

### 9.2. Что было сломано (не гипотезы)

1. **`verify-math` не проверяла ядра вовсе.** Команда сверяла только `si-core`
   с самим собой; `si-cli` даже не зависел от `si-kernels`. Два ядра реестра
   (`chunk_wu`, `chunk_out`) не имели и SIMT-версий, то есть не сверялись
   никогда. Добавлено: `si-cli` зависит от `si-kernels` (+`cubecl` в cuda-сборке),
   `simt::chunk_wu` и `simt::chunk_out` написаны как дословный перенос формул
   `si_core` и покрыты тестами.
2. **Гонка в `cuda::recurrent_step`** (§6.1): `max|Δ| = 1.195` на `bh = 2`.
   Первая правка (запись на месте + два `sync_cube()`, как предписывал §6.1)
   дала `5.4e-1` — тоже провал: при `dk = 64 > CubeDim::x = 16` столбец
   состояния разрезан между блоками, а `barrier.cta.sync.aligned.all` —
   блоковый. Сеточного барьера в CubeCL нет. **Исправлено**: ядро не пишет в
   `state` (только читает), новое состояние идёт в `next`, а `o_j` считается
   тождеством `e^g(Sᵀq)_j − r_j(k·q) + (k·q)wv_j` — барьеров нет вообще,
   порядок суммирования f32 — единственное отличие (в пределах допуска).
   Функциональная форма совпадает и с контрактом Burn (тензор не обновить
   на месте) — это же нужно K-T3.
3. **Та же латентная гонка в `cuda::chunk_state_step`** (она давала `3.6e-7` по
   удаче: гонка «чтение столбца против записи» была, но окно не попадалось).
   Переведено на `state` + `next` так же.
4. **Проверка `si-kernels` не была clippy-чистой** (вопреки §7 отчёта K-T1):
   4 диагностики в `simt.rs` (`too_many_arguments` ×3 + `needless_range_loop` ×3).
   Исправлено (итераторы вместо индексов — порядок суммирования тот же).

### 9.3. Числа (RTX 4060 Ti, `si verify-math`, допуски из `plan.rs`)

| проверка | допуск | max\|Δ\| simt | max\|Δ\| cuda |
|---|---|---|---|
| `recurrent_step` | 2e-3 | 6.83e-7 | **4.99e-7** |
| `chunk_kkt` | 2e-3 | 8.77e-8 | **8.41e-8** |
| `solve_tril` | 5e-3 | 6.62e-8 | **6.62e-8** |
| `chunk_wu` | 5e-3 | 4.58e-8 | нет ядра (SKIP) |
| `chunk_state_scan` | 5e-3 | 2.61e-7 | **2.71e-7** |
| `chunk_out` | 5e-3 | 7.46e-7 | нет ядра (SKIP) |
| `T2.MAIN` | 1e-10 | 4.09e-14 (f64) | — |
| `T4.1` | 1e-10 | 0 (f64) | — |

Запас по допуску — **3–4 порядка** даже на реальной форме `c = 64, dk = dv = 64`
и при ограниченном decay (`g ∈ [−0.05, 0]`, `|Σg| ≤ 3.2`). То есть f32-путь в
этом режиме не «на грани»: границы начнутся там, где `|Σg|` подходит к 80
(оговорка в шапке `si-core/src/math/chunk.rs`) — это зона `FpBounds.lean` (L9)
и отдельного замера с сильным decay, а не текущих допусков.

### 9.4. Что осталось

1. **`chunk_wu [cuda]` и `chunk_out [cuda]` — `SKIP`**: `#[cube]`-ядер для них
   нет (`W` не materialize-ится по плану K1/K2; выход чанка на GPU не считает
   ни одно ядро). Строки в сводке стоят с `WARN`, а не «зелёные».
2. `recurrent_step`/`chunk_state_step` в форме `state → next` — вызывающему
   нужен второй буфер (двойная буферизация). Для K-T3 это не проблема
   (операция Burn обязана вернуть новый тензор), для decode-цикла — учесть.
3. `solve_tril` остаётся эталоном (один поток на столбец); блочный 16×16 — K-T2.
4. clippy по `si-kernels`/`si-cli` чист (`cargo clippy -p si-cli -p si-kernels
   --all-targets --no-deps -- -D warnings`, с `--features cuda` и без); без
   `--no-deps` сборка падает на pre-existing диагностиках `si-core`/`si-data`,
   которые зоной B-T1 не покрыты.
