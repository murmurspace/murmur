# P3 + P1: детерминированная VRAM и cross-entropy без `[B·S, 16384]`

Отчёт по двум вопросам плана (см. `rust/docs/perf-brief.md`, §4 P1/P3 и §7 п.1/п.3):

* **(A)** как в Burn 0.22.1 / CubeCL 0.11.4 получить **детерминированное освобождение**
  памяти и **предсказуемый пик VRAM**;
* **(B)** как считать **cross-entropy, не материализуя** `[B·S, vocab]` float под автодиффом.

Всё, что ниже, — из исходников в `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/`
(`burn-*-0.22.1`, `cubecl*-0.11.4`, `cubecl-server-0.11.4`, `cubecl-runtime-0.11.4`)
и из кода проекта `rust/crates/**`. Где факта нет — написано «**не найдено**».
Оценки памяти в §6 — расчёт по коду, помечены как оценки.

---

## 0. Резюме (вердикт по каждому вопросу)

| № | Вопрос | Ответ |
|---|---|---|
| A1 | Устройство аллокатора/пула | Пул живёт **на device-потоке сервера**: `MemoryManagement` — в `cubecl-server-0.11.4`, а **не** в `cubecl-runtime`. Кэш — это **страницы (pages)**, нарезанные на слайсы; «кэш блоков» в смысле PyTorch caching allocator отсутствует как сущность: `PoolArena` с адаптивными страницами (`dynamic/arena.rs`) + `PersistentPool` + `DirectPool`. Публичные точки: `Client::memory_cleanup()`, `Client::memory_report(scope)`, `Client::record_memory(label)`, `unsafe Client::allocation_mode(mode)`, `MemoryManagement::{cleanup, reserve, relocate, memory_report, bytes_allocated}`; в Burn — `Device::{memory_cleanup, memory_pool_usage, memory_pool_report, memory_persistent_allocations}`. |
| A1 | `device allocation failed` | Литеральная строка — `cubecl-server-0.11.4/src/command/base.rs:204`. Это **не фатальная ошибка**: `Command::reserve` ловит `IoError`, вызывает `make_room()` (→ `memory_cleanup()`), **повторяет** аллокацию один раз и только после второй неудачи возвращает ошибку наверх (`base.rs:185–211`). WARN = «пик превысил свободную VRAM, спасла явная очистка». |
| A1 | Лимит памяти | **Настройки «лимита памяти» нет.** Единственный бюджет — `MemoryDeviceProperties::max_memory`, который для CUDA берётся как `cuDeviceTotalMem_v2` (`cubecl-cuda-0.11.4/src/runtime.rs:125–134`), т.е. **весь объём карты (8188 MiB), а не свободный**. Используется только в эвристике переселения (`relocation/trigger.rs:163–171`). |
| A2 | Почему память не возвращается | Три уровня: (1) **slices** освобождаются сразу, как только пропал последний хендл (`ManagedMemoryHandle::is_free` = `strong_count(descriptor) <= 1`, `memory_management/handle.rs:233`); (2) **страницы** возвращаются драйверу только по `Cleanup::Explicit` (`memory_manage.rs:219–252`) или по политике пула (`dealloc_period`, `relocation`); (3) `GpuStorage::dealloc` лишь **ставит в очередь** `self.deallocations`, реальный `cuMemFree` — в `flush()` (`cubecl-cuda-0.11.4/src/compute/storage/gpu.rs:241–252`, `79–96`). Гипотеза брифа «тензоры не освобождаются до `sync`» — **неверна для device-памяти** (sync не нужен, освобождение — refcount на host) и **неверна для drop-queue**: `PendingDropQueue` держит **host-side `Bytes`** (staging), не VRAM (`drop_queue/queue.rs:44–55`). |
| A2 | Кто держит блок в графе | Autodiff-«тейп» — **глобальный `static STATE: Mutex<Option<GraphLocator>>`** (`burn-autodiff-0.22.1/src/runtime/graph.rs:76`); в нём `AutodiffServer.steps: HashMap<NodeId, StepBoxed>` (`runtime/server.rs:31`). Каждый `Step` де­ржит checkpoint-состояние: для compute-bound операций (matmul!) это `Box::new(tensor.primitive.clone())` — клон хендла, который **держит буфер живым** (`checkpoint/builder.rs:88–101`). Отсюда: **matmul держит оба операнда до backward** (`ops/tensor.rs:666–667`), `add/sub` — ничего (`State = (Shape, Shape)`), элементwise-операции при стратегии `Balanced` — `RetroForward` вместо буфера. Шаги снимаются при `backward` (`build_tape` → `steps.remove`, `runtime/server.rs:146–150`) и «сиротским» sweep `GraphCleaner::cleanup_orphaned_entries()` после каждого backward (`runtime/graph.rs:122`). |
| A2 | Ловушки в **нашем** коде | (а) `solve_unit_lower` — **63 matmul в графе** (`crates/si-model/src/nn/gdn2/chunkwise.rs:77–92`) ⇒ 63 буфера `[B,H,64,64]` на одно исполнение слоя; (б) `history: Vec<Tensor<3>>` хранит **все** выходы, включая `R·n_core`, хотя DCA читает 4 слота (`crates/si-model/src/model.rs:150–160`, `nn/loop_core.rs:191`, `nn/dca.rs:126,197–221`); (в) `outs: Vec<Tensor<4>>` + `cat` в chunkwise (`chunkwise.rs:128,183`); (г) `grad_accum` держит все графы (`crates/si-train/src/trainer.rs:400–432`) — подтверждает P5 брифа; (д) `masked_cross_entropy` держит ~5 копий `[B·S,vocab]` (`trainer.rs:759–798`, §4). |
| A3 | Пик VRAM изнутри процесса | Есть **счётчик пула**: `Device::memory_pool_usage() -> Option<MemoryPoolUsage>` (`burn-tensor-0.22.1/src/device.rs:784`; поля `bytes_in_use / bytes_reserved / bytes_padding / number_allocs`, `burn-backend-0.22.1/src/backend/memory_pools.rs:29–39`) и **hi-water mark страниц**: `memory_pool_report()` → `SlicedPoolReport{page_size, pages, pages_peak, largest_alloc}` (`memory_pools.rs:15–24`). `cuMemGetInfo` в cubecl 0.11.4 **не вызывается** (grep пуст) — но `cudarc = 0.19.6` уже в дереве (зависимость cubecl-cuda), и `cudarc::driver::result::mem_get_info() -> (free,total)` доступен (`cudarc-0.19.10/src/driver/result.rs:1122`). `cubecl-monitoring` (nvml-фича) даёт **только `busy_percent`**, память не меряет. |
| B4 | Математика chunked CE | Тождество `logZ = m + log Σ e^{z−m}` + **ассоциативный моноид** слияния блоков `(m,s) ⊕ (m′,s′) = (max(m,m′), s·e^{m−M} + s′·e^{m′−M})`. Бит-в-бит с монолитным счётом **недостижимо** (переассоциация суммы) — фиксируем допуск и порядок. Для backward достаточно хранить `logZ ∈ ℝ^N` (или `(m,s)`), `h ∈ ℝ^{N×d}`, targets; `p = e^{z−logZ}` **пересчитывается** поблочно. |
| B5 | Что повторять | **Liger** (`arXiv:2410.10989`): chunk по токенам, online-softmax, `dlogits` пишется поверх буфера логитов; `[BT,V]` не существует в HBM; заявлено **+20% throughput / −60% GPU-памяти** в среднем (абстракт). **CCE** (`arXiv:2411.09009`, `apple/ml-cross-entropy`): считает только логит цели (`IndexedMatmul`) и log-sum-exp «на лету» блоками по словарю; заявлено **28 GB → 1 GB** на классификатор Gemma-2 2B (`|V|=256128`) и **24 GB → ~1 MB (>24 000×)** на матрице log-prob. Для **tied embedding** обе схемы работают без изменений: `z = h·Eᵀ`, `E_b = weight.narrow(0, v0, vb)`, а `dE` = (градиент головы) + (scatter от embedding-lookup) в **один и тот же** буфер 32 MiB. |
| B6 | Пик VRAM | Модель по коду даёт при `B·S=1024`: **6.6 GiB** (7.4 с фрагментацией) — совпадает с измеренным OOM на ~7.1 GiB свободных; при `B·S=512` — **3.8 GiB** (4.2) — совпадает с успешным прогоном. После (i) chunked CE `−0.3 GiB`; после (ii)+(iii) — **1.4–2.0 GiB**, и тогда `B·S=4096` укладывается в 2.2–4.6 GiB. **Главный пожиратель — не CE, а `solve_unit_lower` (41% активаций)**; CE — 5–9%. |

---

## 1. A1. Аллокатор и пулы CubeCL 0.11.4

### 1.1 Где что лежит

| Слой | Файл | Что |
|---|---|---|
| Публичные типы отчётов/хендлов | `cubecl-runtime-0.11.4/src/memory_management/base.rs` | `MemoryUsage` (:9), `MemoryPoolKind` (:113), `MemoryPoolReport` (:133), `MemoryReport`/`StreamMemoryReport` (:186/:196), `MemoryRecord` (:250), трейт `MemoryHandle` (:263) |
| Хендл/бинд/локация | `.../memory_management/handle.rs` | `ManagedMemoryHandle` (:10), `ManagedMemoryBinding` (:18), `WeakMemoryBinding` (:26), `MemoryLocation` (:91, packing в `AtomicU64`) |
| Политика режимов | `.../memory_management/policy.rs` | `MemoryConfiguration::{ExclusivePages, Adaptive}` (:14), `MemoryAllocationMode::{Auto, Persistent, Dedicated}` (:45) |
| Реализация менеджера | **`cubecl-server-0.11.4/src/memory_management/memory_manage.rs`** | `MemoryManagement` (:79), `Cleanup::{Periodic, Explicit}` (:69), `PageUpdate::{Allow, AddOnly, Forbidden}` (:57), `reserve` (:407), `cleanup` (:219), `memory_report` (:562), `bytes_allocated` (:313) |
| Пулы | `cubecl-server-0.11.4/src/memory_management/memory_pool/{sliced_pool, exclusive_pool, direct_pool, persistent_pool, memory_page}.rs` | нарезка страниц, `release_empty`, `dealloc_period`, `Slice` |
| Динамическая раскладка | `.../dynamic/{adaptive, arena, exclusive}.rs` | `AdaptiveMemory` (tiny/small/arena), `PoolArena`, `PageSizing`, `Fit::{Fits,Grow,TooLarge}` |
| Переселение | `.../relocation/{trigger, analysis, copy_queue, streams}.rs` | `RelocationTrigger`, `MemoryPressure`, `RelocationReason` |
| Очередь отложенных **host**-освобождений | `.../memory_management/drop_queue/{queue,policy}.rs` | `PendingDropQueue` (staging `Bytes`), порог 64 шт / 64 MiB (`policy.rs:16–22`) |
| Кэш metadata-буферов | `cubecl-server-0.11.4/src/metadata_cache.rs` | `MetadataInfoCache`, `clear_unpinned` (:245) |
| CUDA-хранилище | `cubecl-cuda-0.11.4/src/compute/storage/gpu.rs` | `alloc` (:187), `dealloc` (:241), `flush` (:246), `perform_deallocations` (:79) |

Раскладка по умолчанию — `MemoryConfiguration::Adaptive` (`policy.rs:36–39`), и «кэш блоков» здесь — это **страницы пулов**:

```
adaptive.rs:36–48
const TINY_POOL: u8 = 0;      // нулевые аллокации
const SMALL_POOL: u8 = 1;     // metadata: страницы 8 MiB, слайсы ≤ 64 KiB
const SMALL_PAGE: u64 = 8 * 1024 * 1024;
const SMALL_SLICE: u64 = 64 * 1024;
const MIN_PAGE: u64 = 2 * 1024 * 1024;
```

Остальное режется из `PoolArena`: страницы **подстраиваются под самую большую аллокацию**, которую обслужили:

```
arena.rs:107–122  (PageSizing::fit)
let needed = size + calculate_padding(size, self.alignment);
if needed <= page_size { return Fit::Fits; }
if needed > self.max_page_size { return Fit::TooLarge; }
Fit::Grow { page_size: size.saturating_add(PAGE_SLACK)   // PAGE_SLACK = 1 MiB (arena.rs:33)
                                   .next_multiple_of(PAGE_GRANULE)   // 1 MiB (arena.rs:36)
                                   .next_multiple_of(self.alignment) ... }
```

Слотов страничных размеров — 64 (`ARENA_SLOTS`, `arena.rs:29`); переросшие страницы уходят в «outdated» и освобождаются **переселением** (`relocation/*`).

### 1.2 Публичный API для sync / очистки / отчёта

**CubeCL (`Client`)** — `cubecl-runtime-0.11.4/src/client.rs`:

| Функция | Строка | Что делает |
|---|---|---|
| `memory_report(scope: MemoryScope) -> MemoryReport` | 1500 | снимок всех пулов всех стримов: `kind`, `usage`, `pages`, `pages_peak`, `pages_unmapped`, `largest_alloc` |
| `record_memory(label: &str)` | 1521 | пишет снимок в «records» окружения (только если `records::enabled()`) |
| `unsafe allocation_mode(mode)` | 1540 | переключение `Auto/Persistent/Dedicated` (окна вкладываются) |
| `memory_cleanup() -> Result<(), ServerError>` | 1555 | «Releasing memory waits on the device» — синхронно, для каждого стрима |
| `memory_persistent_allocation(input, func)` | 618 | выполнить `func` в окне `Persistent` |

`memory_cleanup` на сервере (`cubecl-server-0.11.4/src/command/base.rs:138–155`) делает **три** вещи, и это ровно то, что нужно для «детерминированности»:

```rust
// command/base.rs:138–155
pub fn memory_cleanup(&mut self) -> Result<(), ServerError> {
    self.refuse_while_recording()?;                    // нельзя во время graph-capture
    let stream = self.streams.current();
    // Deferred frees sit in the drop queue until a fenced flush, so an
    // explicit cleanup must drain it first or the pools still see those
    // slices as live.
    let signal = stream.signal();
    stream.drop_queue().drain(|| D::Stream::fence(signal));
    stream.info_cache().clear_unpinned();              // ← буферы metadata = живые слайсы!
    RelocatingStreams::reclaim(self)?;
    let (stream, failures) = self.streams.current_and_failures();
    stream.host_memory().cleanup(Cleanup::Explicit, failures);
    Ok(())
}
```

Смысл `clear_unpinned` документирован прямо (`metadata_cache.rs:243–245`): «Cached info buffers are **live slices in the dynamic memory pools**, so a cleanup that left them there would hold a page of every pool the workload ever grew out of».

**Burn (`Device`)** — `burn-tensor-0.22.1/src/device.rs`:

| Функция | Строка | Проброс |
|---|---|---|
| `Device::memory_cleanup(&self)` | 772 | `Dispatch::memory_cleanup` → `burn-cubecl-0.22.1/src/backend.rs:250` → `client.memory_cleanup()` |
| `Device::memory_pool_report(&self) -> Option<Vec<SlicedPoolReport>>` | 778 | только «страничные» пулы (Sliced/Adaptive) |
| `Device::memory_pool_usage(&self) -> Option<MemoryPoolUsage>` | 784 | суммарные `bytes_in_use/reserved/padding/number_allocs` |
| `Device::memory_persistent_allocations(input, func)` | 756 | окно `MemoryAllocationMode::Persistent` |

Трейт-умолчания — `burn-backend-0.22.1/src/backend/base.rs:155,165,172` (по умолчанию `memory_cleanup` — пустышка `{}`, отчёты — `None`; у CUDA-бэкенда реализовано).

**Менеджер (`MemoryManagement`)** — `memory_manage.rs`:

* `cleanup(Cleanup::{Periodic,Explicit}, &mut ErrorGraph)` (:219): `Periodic` — только то, что разрешает политика каждого пула; `Explicit` — «everything nothing holds goes back» + `self.storage.flush()`:

```rust
// memory_manage.rs:241–251
self.pools.cleanup(&mut self.storage, self.alloc_reserve_count, cleanup, failures);
// The pools only queue their page deallocations in the storage; an
// explicit cleanup means "release the memory now", so push them to the
// driver instead of leaving them pending.
if cleanup == Cleanup::Explicit { self.storage.flush(); }
```

* `reserve(size, update: PageUpdate, failures)` (:407): `Allow` → сначала **периодический** cleanup (`self.cleanup(Cleanup::Periodic, …)`, :424), затем `reserve_adding`; `Forbidden` → только из уже занятых страниц (`IoError::PageUpdateForbidden`).
* `relocate(&mut dyn CopyQueue, RelocationReason, …)` (:333) — переселение из outdated-страниц; после успеха `storage.flush()` (`dynamic/adaptive.rs:213–220`).
* `bytes_allocated()` (:313) — «The bytes this memory holds from the device right now, **whatever pool holds them**» (фактический VRAM процесса в части cubecl).

### 1.3 `device allocation failed`: откуда и что делает

```
cubecl-server-0.11.4/src/command/base.rs:179–212
/// Allocate `size` bytes of device memory on the current stream.
///
/// # Errors
/// [`IoError::BufferTooBig`] when no device could ever fit it, and
/// whatever the allocator reports when a reclaim-and-retry still cannot.
pub fn reserve(&mut self, size: u64) -> Result<ManagedMemoryHandle, IoError> {
    let update = self.streams.current().capturing().page_update();
    if update == PageUpdate::Allow { self.relocate_when_wanted(); }
    let (stream, failures) = self.streams.current_and_failures();
    match stream.device_memory().reserve(size, update, failures) {
        Ok(handle) => Ok(handle),
        ...
        Err(err) if update != PageUpdate::Allow || !err.may_succeed_after_reclaim() => Err(err),
        // Reclaim and retry once; only a failure after that is reported.
        // Without the retry a transient peak becomes a never-initialized
        // handle whose every downstream use fails.
        Err(err) => {
            log::warn!("device allocation of {size} B failed ({err}); reclaiming and retrying");
            self.make_room(&err);
            let (stream, failures) = self.streams.current_and_failures();
            stream.device_memory().reserve(size, PageUpdate::Allow, failures)
        }
    }
}
```

`make_room` (:216–229): при `IoError::PageSizesExhausted` — `relocate(ArenaFull)`, иначе — `self.memory_cleanup()` (то есть **полный `Cleanup::Explicit`**).

Источник ошибки на CUDA — `gpu.rs:213–230`:

```rust
Err(DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) => {
    // Not `BufferTooBig`: that variant means the allocation can
    // never fit, and `Command::reserve` skips its reclaim-and-retry
    // when it sees it. A full device is a moment, not a verdict.
    return Err(IoError::OutOfMemory { size, backtrace: BackTrace::capture() });
}
```

`may_succeed_after_reclaim()` (`cubecl-runtime-0.11.4/src/server/base.rs:1346–1351`) возвращает `false` только для `BufferTooBig` и `PageUpdateForbidden`. `BufferTooBig` — «больше любой страницы устройства»; для CUDA `max_page_size = cuDeviceTotalMem/4` (`cubecl-cuda-0.11.4/src/runtime.rs:133–134`), т.е. ≈ **2 GiB** на одну аллокацию.

**Практический вывод.** `WARN device allocation failed` означает буквально: *очередная аллокация не влезла в свободные ~7 GiB, но `memory_cleanup()` освободил страницы/кэш, и вторая попытка прошла*. Это симптом **пика выше свободной VRAM**, а не «утечки». Это же объясняет бриф («после неудачной аллокации шаг может пройти, но следующий снова упирается»): пик повторяется на каждом шаге.

### 1.4 Почему эвристика давления не спасает: `capacity` = **весь** объём карты

```rust
// cubecl-cuda-0.11.4/src/runtime.rs:125–134
let max_memory = unsafe { /* cuDeviceTotalMem_v2 */ };
let mem_properties = MemoryDeviceProperties::new(max_memory / 4, mem_alignment as u64)
    .with_max_memory(max_memory);
```

```rust
// cubecl-server-0.11.4/src/memory_management/dynamic/adaptive.rs:95
trigger: RelocationTrigger::new(properties.max_memory()),
```

```rust
// cubecl-server-0.11.4/src/memory_management/relocation/trigger.rs:163–171
fn new(allocated: u64, capacity: u64, page_size: u64) -> Self {
    match allocated + page_size > capacity.saturating_sub(page_size) {
        true => MemoryPressure::High,   // ← только здесь запускается переселение
        false => MemoryPressure::Low,
    }
}
```

`capacity = 8188 MiB`, а свободно при наших замерах — **7102 MiB** (`perf-brief.md` §1, IDE держит ~733 MiB). Значит переселение «под давлением» не включится, пока процесс не займёт ~8 GiB, а драйвер откажет уже на ~7.1 GiB. **Следствие:** либо гасим IDE/чужую VRAM, либо держим свой бюджет ≤ ~6.5 GiB и опираемся на явный `memory_cleanup()`, а не на автоматику.

### 1.5 Что настраивается (и чего нет)

Конфиг — `cubecl.toml` (`CubeCL.toml`) или секция `[cubecl]` в `burn.toml` (`cubecl-runtime-0.11.4/src/config/base.rs:64–70`), плюс программно `CubeClRuntimeConfig::set(..)` / `try_set(..)` **до** первой инициализации устройства (`cubecl-environment-0.11.4/src/config/mod.rs:126,138`).

Поля памяти (`cubecl-runtime-0.11.4/src/config/memory.rs`):

```toml
[memory]
persistent_memory = "size-match"   # enabled | size-match | disabled | enforced
[memory.cuda]
allocator = "sync"                 # sync | async  (:30–46)
[memory.logger]
level = "basic"                    # disabled | basic | full  (:92–102)
```

* `PersistentMemory::SizeMatch` — документировано как «A good heuristic for **training**, where the recurring allocations are weight-shaped and updated within the same pool» (:52–60). Ровно наш случай (embedding 32 MiB, веса слоёв переиспользуются каждый шаг).
* `CudaAllocator::{Sync, Async}` (:30–46): `Sync` — без второго пула CUDA, но рост/очистка могут синхронизировать GPU; `Async` — `cuMemAllocAsync`, «may reserve extra backing memory». Для **предсказуемого пика** — `Sync` (дефолт).
* **Чего нет**: настройки «максимум пула»/«лимит VRAM» — **не найдено**. `MemoryConfig` имеет `deny_unknown_fields` и явно отвергает `pools = ...` (`memory.rs:155–170`): раскладка пулов — не настройка. Лимит можно эмулировать только своим «бюджетом» поверх `memory_pool_usage().bytes_reserved` (§3).

---

## 2. A2. Почему память «не возвращается» между шагами

### 2.1 Три уровня владения (и три разных момента освобождения)

1. **Слайс (буфер тензора).** Живёт, пока жив `Arc<ManagedMemoryDescriptor>`; свободен при `strong_count <= 1`:

```rust
// cubecl-runtime-0.11.4/src/memory_management/handle.rs:232–235
/// Return whether the current handle is free.
pub fn is_free(&self) -> bool {
    Arc::strong_count(&self.descriptor) <= 1
}
```

Освобождение слайса **не требует sync** — это refcount на host-стороне. Как только последний `Tensor`/binding ушёл, слайс снова доступен пулу (и может быть выдан следующей аллокации).

2. **Страница (page).** Возвращается драйверу только: (а) по `Cleanup::Explicit` — `release_empty` для `SlicedPool` (`memory_pool/sliced_pool.rs:337–347`), «every free slice» для `DirectPool` (`direct_pool.rs:273–292`); либо (б) по собственной политике: `dealloc_period` в `ExclusiveMemoryPool` (`exclusive.rs:25–27`, база `BASE_DEALLOC_PERIOD = 5000` аллокаций, `dynamic/exclusive.rs:22–27`); либо (в) через `relocation` (перенос живого из outdated-страниц).

3. **Драйвер (`cuMemFree`).** `GpuStorage::dealloc` только копит id:

```rust
// cubecl-cuda-0.11.4/src/compute/storage/gpu.rs:241–252
fn dealloc(&mut self, id: StorageId) { self.deallocations.push(id); }
fn flush(&mut self) { self.perform_deallocations(); }
```

`flush()` вызывается из: `MemoryManagement::cleanup(Explicit)` (`memory_manage.rs:248`), `dedicated.reclaim` (:234), `PersistentPool::cleanup` (`persistent_pool.rs:240`), успешного `relocate` (`adaptive.rs:219`). В `Cleanup::Periodic` — **не вызывается**, т.е. при обычной работе `cuMemFree` может не происходить вообще, а `bytes_allocated` (и `nvidia-smi`) держат пик.

**Вывод по P3:** «детерминированное освобождение» = **явный `memory_cleanup()`** (шаги 1+2+3 целиком), а не `sync`. `Backend::sync()` завершает вычисления, но память не возвращает.

### 2.2 Что держит блок: объекты и точные правила

Тейп автодиффа — процесс-глобальный (важно: переживает `fn`):

```rust
// burn-autodiff-0.22.1/src/runtime/graph.rs:76
static STATE: Mutex<Option<GraphLocator>> = Mutex::new(None);

// burn-autodiff-0.22.1/src/runtime/server.rs:30–35
#[derive(Default)]
pub struct AutodiffServer {
    steps: HashMap<NodeId, StepBoxed>,
    actions_builder: HashMap<NodeId, CheckpointerBuilder>,
    memory_management: GraphMemoryManagement,
}
```

`StepBoxed = Box<dyn Step>`; `Step::State` — то, что «сохранено для backward». Кто что держит (по `burn-autodiff-0.22.1/src/ops/tensor.rs`):

| Операция | Политика | Что остаётся живым |
|---|---|---|
| `float_matmul` (:619, `.compute_bound()` :662) | `prep.checkpoint(&lhs)`, `prep.checkpoint(&rhs)` (:666–667) | **оба операнда** (для `h·Eᵀ` — `h` и `E`, но `E` и так параметр; для `T·ũ` — обе матрицы `[B,H,C,C]`) |
| `float_add` (:194) / `sub` (:263), `.stateful()` c `State=(Shape,Shape)` | без `checkpoint(...)` | **ничего** — только формы |
| `float_mul/div/neg/recip/powf` | `memory_bound()` + `checkpoint(&tensor)` | при `NoCheckpointing` (наш дефолт) — **вход** операции (`CheckpointingAction::Computed{ state_content: Box::new(tensor.primitive.clone()) }`, `checkpoint/builder.rs:88–94`) |
| `reshape/swap_dims/permute/narrow/slice/cat/stack/sum_dim/max_dim/expand` | `memory_bound()` + часто `RetroForward` | вход (обычно view, но `cat`/`stack` материализуют) |
| `silu/gelu/relu/sigmoid/log_sigmoid` (`ops/activation.rs:42,79,117,155`) | `memory_bound()` + `RetroForward` | вход (рекомпьют при `Balanced`) |

Проверка «почему 63 matmul дорого»: `solve_unit_lower` держит `term_1 … term_63`, потому что каждый — операнд следующего matmul.

```rust
// crates/si-model/src/nn/gdn2/chunkwise.rs:77–92
pub fn solve_unit_lower(n: Tensor<4>) -> Tensor<4> {
    let identity = masks::diagonal(c, &device).expand([b, h, c, c]).float();
    let neg = n.neg();
    let mut term = identity.clone();
    let mut acc = identity;
    for _ in 1..c {                            // c = chunk = 64 ⇒ 63 итерации
        term = term.matmul(neg.clone());       // ← matmul: сохраняет term_{l-1} до backward
        acc = acc + term.clone();              // ← add: не сохраняет ничего
    }
    acc
}
```

### 2.3 Три механизма «отложенного» освобождения тейпа

1. **Внутри шага.** Шаги снимаются во время `backward`: `build_tape` вынимает их из `steps` (`runtime/server.rs:145–150`), затем `cleanup()` чистит недоступные/бесполезные узлы (`:104–115`) и вызывает `NodeCleaner::clean` (→ `GraphLocator::remove_entry`). Пик живёт **до конца backward текущего шага**; самый высокий момент — середина backward.

2. **Между шагами.** «Сиротский» sweep выполняется **только в `backward`**:

```rust
// burn-autodiff-0.22.1/src/runtime/graph.rs:111–125
fn backward<B: Backend>(&self, root: AutodiffTensor<B>, mode: BackwardMode) -> Gradients {
    ...
    GraphCleaner::cleanup_orphaned_entries();     // ← здесь освобождаются графы шага N-1
    grads
}
```

а условие удаления узла — **`Arc::strong_count == 1`** (все `Tensor`-значения на него уже дропнуты):

```rust
// burn-autodiff-0.22.1/src/runtime/memory_management.rs:104–118
if !is_useful && Arc::strong_count(id) == 1 && parents_absent {
    to_delete.push(*id.as_ref())
}
```

**Практический смысл:** активации шага N освобождаются в начале backward шага N (для своего графа) и **в backward шага N+1** — для «осиротевших» подграфов (например, если посчитали `logits` для eval и не вызвали `backward`). Отсюда правило: **любой forward, который не заканчивается backward, оставляет граф в глобальном `STATE` до следующего backward**. Для eval — обязательный `detach()`/`without_autodiff()`.

3. **Fusion.** С включённым `burn/fusion` операции копятся в `MultiStream`-очереди и держат хендлы входов до исполнения (`burn-fusion-0.22.1/src/stream/multi.rs:99–147`, `HandleContainer`); фича `memory-checks` ищет утечки (`stream/memory_checks.rs`). Это единственный случай, когда «память не возвращается до sync/drain» — но только для fusion-пути; в дефолте fusion выключен (и по брифу не помогает).

### 2.4 Чего в исходниках **нет** (снимаем гипотезы брифа)

* **`retain_graph`** — нет; второй backward паникует: `burn-autodiff-0.22.1/src/runtime/server.rs:73–79` («Burn does not support retain_graph»).
* **«Кэш ядра держит handle»** — `KernelLaunch` получает `BufferBinding` на момент запуска, `PtrBindings` — кольцевой буфер **сырых указателей** для валидации (`gpu.rs:113–125`); хендлов тензоров он не держит. Утечки через кэш ядер — **не найдено**.
* **Кэш metadata (info-буферы)** — держит **живые слайсы** пула (см. §1.2). Единственный «скрытый» держатель, снимаемый `memory_cleanup()`.
* **drop-queue** — держит **host** `Bytes` (staging), не VRAM (`queue.rs:44–55`). `FlushingPolicy` по умолчанию 64 шт / 64 MiB (`policy.rs:16–22`), `drain()` = два `flush` подряд (`queue.rs:129–137`).

### 2.5 Рецепт: детерминированное освобождение + предсказуемый пик

```rust
// 1. Веса — в persistent-пул (не участвуют в «качелях» страниц):
let device = device.memory_persistent_allocations((), |_| SpatialIntel::init(&cfg, &device));

// 2. Прогрев: 2–3 шага на финальных формах (пулы вырастают до пика и перестают расти).
// 3. Явная очистка в конце каждого шага (после optimizer.step, до следующего forward):
device.memory_cleanup();

// 4. Бюджет и мониторинг пика — из счётчика пула, а не из nvidia-smi:
let u = device.memory_pool_usage().unwrap();       // bytes_in_use / bytes_reserved
assert!(u.bytes_reserved < budget, "budget {} > {}", u.bytes_reserved, budget);
```

Порядок важен: `memory_cleanup()` **после** `optimizer.step` и **до** следующего forward даёт в начале каждого шага одинаковое состояние пулов ⇒ пик внутри шага воспроизводим. Очистка в середине backward — потеряет страницы, которые тут же понадобятся (лишние `cuMemAlloc`).

Дополнительно (в порядке выгоды):
1. `[memory] persistent_memory = "size-match"` — веса и «повторяющиеся по форме» аллокации не гуляют между страницами.
2. Дропать `history`-слоты сразу после последнего их использования в DCA (сейчас `Vec` живёт до конца forward).
3. Пер-шаговый лог `bytes_reserved`/`pages_peak` — детектор монотонного роста (реальная утечка = рост `bytes_reserved` при неизменных формах).
4. Убрать `grad_accum` в пользу `micro_batch` (P5 брифа): `trainer.rs:400–432` копит **все** графы, `backward()` один раз.

---

## 3. A3. Как измерить пик VRAM изнутри процесса

| Способ | API / путь | Что даёт | Ограничение |
|---|---|---|---|
| Счётчик пула CubeCL | `Device::memory_pool_usage()` → `MemoryPoolUsage` (`burn-tensor-0.22.1/src/device.rs:784`; поля — `burn-backend-0.22.1/src/backend/memory_pools.rs:29–39`) | `bytes_in_use` (живые слайсы без padding), `bytes_reserved` (**вся память, удерживаемая пулами**), `bytes_padding`, `number_allocs` | не считает аллокации вне пулов (контекст CUDA, модули, staging) |
| Hi-water mark страниц | `Device::memory_pool_report()` → `SlicedPoolReport{page_size, pages, pages_peak, largest_alloc}` (`memory_pools.rs:15–24`) | `pages_peak × page_size` = **исторический пик по каждому динамическому пулу** | только «страничные» пулы; `page_size` меняется при росте |
| Полный отчёт (все стримы/пулы) | `Client::memory_report(MemoryScope::Device)` (`cubecl-runtime-0.11.4/src/client.rs:1500`) | `MemoryPoolsReport{dynamic, persistent, dedicated}` + `auxiliary` | API CubeCL, не Burn; `MemoryScope` — `Device` или `CurrentStream` |
| Запись в «records» | `Client::record_memory("after-step")` (:1521) → `MemoryRecord` (:250) | JSON-снимок для кривой по шагам | только при `records::enabled()` |
| Драйвер CUDA | `cudarc::driver::result::mem_get_info() -> (free, total)` (`cudarc-0.19.10/src/driver/result.rs:1122`) | **истинное** занятие VRAM процессом: `total − free`, включая чужое (IDE) | нужен `cudarc` в зависимостях (уже в дереве как зависимость cubecl-cuda 0.19.6); **в самом cubecl 0.11.4 не вызывается** |
| NVML | `cubecl-monitoring-0.11.4` (фича `nvml`, включена cubecl-cuda) | **только** `DeviceUtilization{busy_percent}` (`utilization.rs:9–16`) | память не отдаёт |
| Внешне | `nvidia-smi --query-gpu=memory.used --format=csv -lms 50` | независимый контроль | вне процесса |

Рабочая схема (совпадает с уже объявленным в проекте трейтом `MemoryProbe`, `crates/si-eval/src/metrics.rs:301–321`):

```rust
// peak = max по шагам от max(bytes_reserved, total-free), плюс once-per-step pages_peak
let pool = device.memory_pool_usage().map(|u| u.bytes_reserved).unwrap_or(0);
let (free, total) = cudarc::driver::result::mem_get_info().unwrap();
let used = (total - free) as u64;
peak = peak.max(pool).max(used);
```

Важно: `bytes_reserved` — «сколько у пулов», `total−free` — «сколько у процесса целиком». **Разница = контекст CUDA + модули + JIT-кэш + чужие процессы**; в наших замерах это и есть те ~700 MiB IDE.

---

## 4. B4. Математика chunked/online cross-entropy

### 4.1 Обозначения

`N` — число предсказываемых токенов (позиции с `loss_mask > 0`), `h_i ∈ ℝ^d`, `d = 512`;
`E ∈ ℝ^{V×d}` — **связанная** матрица эмбеддинга (`V = 16384`), `z_i = E·h_i ∈ ℝ^V`;
`y_i` — цель. Полный лосс:

```
L = (1/N) · Σ_i ℓ_i ,      ℓ_i = logZ_i − z_{i,y_i} ,      logZ_i = log Σ_{v=1..V} exp(z_{i,v})
```

С max-shift (`m_i = max_v z_{i,v}`): `logZ_i = m_i + log Σ_v exp(z_{i,v} − m_i)`.

### 4.2 Блочное разбиение: моноид `(m, s)`

Разбиваем `[1..V] = ⊔_{k=1..K} B_k` (например, `|B_k| = 1024`). Для блока:

```
m_ik = max_{v∈B_k} z_{i,v} ,   s_ik = Σ_{v∈B_k} exp(z_{i,v} − m_ik)
```

Слияние (`⊕`) ассоциативно и коммутативно (с точностью до округления):

```
(m, s) ⊕ (m', s') = ( M, s·exp(m − M) + s'·exp(m' − M) ),   M = max(m, m')
```

**Лемма (то, что даёт право считать блоками):** после свёртки всех блоков
`m = max_v z_{i,v}` (точно — `max` в IEEE-754 не округляет) и
`s = Σ_v exp(z_{i,v} − m)` (с точностью до переассоциации), поэтому
`logZ_i = m + log s`. Это «online softmax» из FlashAttention, применённый к строке логитов.

### 4.3 Бит-в-бит: невозможно; что возможно

* `max` — **точно**: перестановка блоков не меняет результат побитово.
* `s` — **переассоциация суммы**: `Σ_k s_k` ≠ `((…(s_1+s_2)+s_3)…)` побитово. Погрешность наивного f32-накопления по `n` слагаемым ~ `(n−1)·u`, `u = 2⁻²⁴`; при `V = 16384` это до ~1e-3 относительно — **слишком много**.
* Рекомендация:
  * накапливать `s` в **f64** (в ядре или на host'е; объём — `N` значений, единицы КБ): ошибка ~`V·u_f64 ≈ 1e-12` относительно;
  * либо Kahan/pairwise в f32 (`O(log V)·u ≈ 2e-6`);
  * эталоном считать наш же f64-путь (`si-core` — f64-эталон, инвариант §6.4 брифа).
* **Бит-в-бит равенства с монолитом добиваться не надо** (и нельзя): инвариант §6.1 брифа требует «тождество + фиксированный порядок и допуск». Порядок фиксируется в спеке: блоки по возрастанию `v`, слияние `⊕` слева направо, внутренняя сумма блока — по возрастанию `v`.

### 4.4 Что нужно для backward (и почему этого достаточно)

```
∂ℓ_i/∂z_{i,v} = p_{i,v} − 1[v = y_i],        p_{i,v} = exp(z_{i,v} − logZ_i)
∂ℓ_i/∂h_i     = Σ_v p_{i,v} · E_v − E_{y_i}  =  (Σ_v p_{i,v} E_v) − E_{y_i}
∂L/∂E         = (1/N) Σ_i (p_i − onehot_i) · h_iᵀ
```

Хранить нужно **только**:
1. `logZ_i` (или пару `(m_i, s_i)`) — `[N]` f32: 4 КБ на 1024 токена;
2. `h_i` — `[N, d]`: **один** тензор `T·d` (он и так нужен backward'у головы);
3. `y_i` и маску — `[N]` int/bool;
4. `E` — параметр (не копия);
5. `N` (нормировка).

`p_{i,v}` **не хранится**: пересчитывается поблочно как `p = exp(E_{B_k}·h_i − logZ_i)` — одна лишняя матрица `[N_chunk, |B_k|]` в рабочем буфере, умирающая сразу.

Цена: **два прохода по голове** (forward для `logZ`, backward для `p`) = `2 · 2·N·d·V` FLOPs вместо `2·N·d·V` forward + сохранённые логиты. При `N=1024`, `d=512`, `V=16384`: один проход ≈ 17.2 GFLOP ⇒ +0.8 мс при 22 TFLOP/s. Шаг сейчас 2.2 с — несущественно.

Дополнительно: `dW` (градиент `E`) копится блоками по словарю и по чанкам токенов, поэтому **порядок суммирования** для `dW` тоже переассоциирован; для строгой сверки с f64-эталоном нужно копить `dW` в f64 (это `[V,d]` = 8.4 M значений = 67 MiB — дорого) **или** копить в f32 блоками с фиксированным порядком и сверять по допуску (`si verify-math`).

### 4.5 Lean-план для этого куска (по инварианту §6.1 брифа)

| Лемма | Формулировка | Что разрешает в коде |
|---|---|---|
| `lse_append` | `logsumexp (z ++ w) = logsumexp z ⊕ logsumexp w` (через `(m,s)`-моноид, в точной арифметике) | блочный счёт `logZ` |
| `lse_monoid_laws` | `⊕` ассоциативен и коммутативен, `(⊥,0)` — единица | любое разбиение и любой порядок блоков (в т.ч. параллельный) |
| `chunked_ce_eq` | `(1/N)Σ_i (logZ_i − z_{i,y_i})` от блочного `logZ` = от монолитного | замену `masked_cross_entropy` |
| `ce_grad_eq` | `∂ℓ/∂h = Σ_v (p_v − δ)E_v` при `p = exp(z − logZ)`; композиция с `dE` | ручной backward (рекомпьют `p`) |
| `recompute_eq_grad` | при детерминированном fp32-forward без dropout `∇(recompute f) = ∇f` | gradient checkpointing (§7.4) |

Границы формализации (`LEAN_PLAN.md` §0) расширяются на: fp32-погрешность блочной суммы, порядок сумм, batch/head-оси.

---

## 5. B5. Существующие реализации, которые стоит повторить

### 5.1 Liger Kernel — `FusedLinearCrossEntropy`

* Источник: Hsu et al., **Liger Kernel: Efficient Triton Kernels for LLM Training**, `arXiv:2410.10989` (абстракт: «kernel operation fusing and **input chunking**», в среднем **+20% training throughput** и **−60% GPU memory** против реализаций HuggingFace); код — `linkedin/Liger-Kernel`, доки — `linkedin.github.io/Liger-Kernel/` (страница `FusedLinearCrossEntropy`).
* **Что делает:** одно Triton-ядро (плюс backward-ядро) считает `lm_head + CE` для **чанка токенов** (`[chunk, V]` живёт только в регистрах/SMEM): проекция → online log-sum-exp → NLL. В backward `dlogits` **перезаписывает** тот же буфер, что занимали логиты чанка («in-place gradient overwriting»), поэтому `[BT, V]` не существует в HBM ни в forward, ни в backward. `dW = dlogitsᵀ·H` и `dH = dlogits·W` считаются чанками и аккумулируются.
* **Что не материализует:** полную матрицу логитов `[BT, V]` и её градиент.
* **Как отображается на tied embedding:** тривиально — `W = E` (тот же буфер), но `dW` надо **сложить** с градиентом от embedding-lookup (scatter по строкам `E`), иначе таблица `E` получит только «входную» половину градиента. В Liger это делает модель (`tie_word_embeddings`), у нас — вручную через `GradientsParams::register` (§7.2).

### 5.2 Apple — Cut Cross-Entropy (CCE)

* Источник: Wijmans, Huval, Hertzberg, Koltun, Krähenbühl, **Cut Your Losses in Large-Vocabulary Language Models**, `arXiv:2411.09009`; код `github.com/apple/ml-cross-entropy`.
* **Что делает:** два ядра — (1) `IndexedMatmul`: логит **только для правильного класса** каждого токена; (2) `LogSumExp`: `Σ_v exp(z_v)` «на лету», умножая `h` на **блоки** матрицы словаря, не выгружая логиты в глобальную память; backward пересчитывает блоки. Формально — ровно §4: `logZ` блоками + `p` по требованию.
* **Заявленные числа (абстракт/README):** «reduce the memory consumption of the **classifier head from 28 GB to 1 GB**» (Gemma 2 2B, `|V| = 256 128`); «reduction **from 24 GB to just 1 MB** — over **24 000×**» для матрицы log-probabilities; CE-память становится «negligible»; отдельно — «no sacrifice in speed or convergence».
* **Ограничение, важное нам:** CCE оптимизирован под **большой `V`**; у нас `V = 16384` (в 15× меньше), а основной пожиратель — не голова, а активации GDN-2 (§6). Т.е. CCE/Liger у нас дают **−0.3 GiB из 6.6** при `B·S=1024`. **Но** именно они снимают «обрыв» на `B·S = 4096` (там `[T,V]` = 1.28 GiB и удваивается градиентом), поэтому для длинных последовательностей — обязательны.

---

## 6. B6. Оценка пика VRAM для `research()`

### 6.1 Входные данные (из кода)

`crates/si-core/src/config.rs:445–521` (`research()`): `vocab 16384, d 512, n_layers 9, n_heads 8,
n_kv_heads 2, head_dim 64, full_attention_interval 4, MLP SwiGlu 896, gdn{head_k = head_v = 64,
conv 4, chunk 64, sub_chunk 16}, dca{enabled, k_first 2, k_last 2, n_heads 8, every_n_layers 1},
rec{core 4..8, n_iter_train 4, AdaLN, LagOneDifference, share_kv_cache}, vision SigLIP-2
base patch16-512 (заморожен)`.

* Full-attention слои — индексы **3 и 7** (`(i+1) % 4 == 0`, `config.rs:524–527`), остальные 7 — GDN-2.
* Ядро loop-а — слои **4..8**: слои 4,5,6 (GDN-2) и 7 (attention) исполняются **R = 4** раза.
* DCA — на слоях `1..9` (`block.rs:70–72`: условие `index > 0`).

Параметры (расчёт по `estimate_params`, `crates/si-model/src/model.rs:246–329`):

| Компонент | Параметров |
|---|---|
| embedding (= выходная матрица, weight tying) | 8.39 M |
| GDN-2 слой (5·d² + d·H + 3·d·k + d² + d²) | 1.845 M × 7 |
| attention слой (d² + 2·d·128 + d²) | 0.655 M × 2 |
| SwiGLU (3·d·896) | 1.376 M × 9 |
| DCA слой (4·(d² + 2d) + 4·d²) | 2.101 M × 8 |
| loop-надстройка (iter_emb + iter_mlp + post_norm + exit_gate) | 0.528 M |
| vision-адаптер (обучаемый) | 3.672 M |
| SigLIP-2 tower (**заморожен**) | 85.76 M |
| **итого / обучаемых** | **141.78 M / 56.02 M** |

> Замечание: в брифе — «58.1M trainable / 143.9M в графе». Разница ровно **2.10 M = один DCA-слой**:
> оценка брифа считает DCA на всех 9 слоях, код — только при `index > 0` (`crates/si-model/src/nn/block.rs:70–72`).

Постоянное состояние (f32):

```
веса      = 141.78M · 4 B = 540.9 MiB   (из них замороженный encoder 327.2 MiB)
градиенты =  56.02M · 4 B = 213.7 MiB
AdamW m,v = 2 · 56.02M · 4 B = 427.4 MiB
Σ состояния                  ≈ 1182 MiB
```

(`AdamW` хранит `moment_1`, `moment_2` в состоянии на параметр — `burn-optim-0.22.1/src/optim/adamw.rs:81,102`.)

### 6.2 Формулы активаций

Вводим **`d`-юнит**: `1 unit = T·d·4 B`, где `T = B·S` (при `T = 1024` → 2.00 MiB, при `T = 4096` → 8.00 MiB).

Ключевое удобство: при `chunk = 64`, `H = 8`, `dk = dv = 64` сумма **всех** чанковых матриц
`[B,H,C,C]` по всем чанкам равна ровно `B·S·512` элементов ⇒ **любая** «чанковая» матрица
(а их в chunkwise больше пятнадцати) стоит **ровно 1 unit**, независимо от `S`.

Инвентарь GDN-2 слоя (по `nn/gdn2/{mod,conv,chunkwise}.rs`), в юнитах:

| Блок | Статьи | Юнитов |
|---|---|---|
| `prepare` | `q/k/v` proj out (3) + `xp = cat(pad, ·)` (3) + conv-out/silu-acc (3) + `x*x` для `l2_normalize` q,k (2) + `b_logits` (1) + `β` (1) + `u = β·k` (1) + `w_logits` (1) + `w` (1) + `wv = w·v` (1) + `o_gate` out (1) + `gate` (1) | **19** |
| `chunkwise` | `kt`, `ut`, `a`, `n_mat`, `neg`, **63× `term_l`** из `solve_unit_lower`, `t`, `w_mat`, `u_mat`, `e`, `base`, `qk`, `qk_masked`, `intra`, `out`, `outs`, `cat`, `update`, `st`-mul | **81** |
| `finish` | `normed`, `y = normed·gate` | **2** |
| **Σ** | | **102** |

Прочие компоненты:

| Компонент | Формула (в юнитах) |
|---|---|
| attention слой (`S` — длина последовательности) | `3 (проекции) + 3 (выходы) + 4 (RoPE: out + rot для q и k) + 2 (repeat_dim k,v) + 3·S/64 (scores, mask_filled, probs) + 2 (ctx, ctx-saved)` |
| SwiGLU | `5` |
| DCA слой | `4 слота × 3 (wx, normed, scored) + 4 + 4 (k_l, v_l) + 2 (stack k, v) + 2 (ctx temp, out) + 1 (out_proj operand) = 25` |
| `history: Vec<Tensor<3>>` | `n_pre(4) + R·n_core(4·4) + prev/prev2(2) = 22` |
| loop-надстройка (post_norm, exit_gate, history_mix, modulation) | `5` |
| причинные маски `[1,1,S,S]` bool (их **две**: `model.rs:143` + `attention.rs:137`) | `2·S²` байт |

Число **исполнений** (важно: loop повторяет блоки `R` раз):
GDN-2 — `3 (pre) + 3·R (core) + 1 (post) = 16`; attention — `1 + 1·R = 5`; MLP — `21`; DCA — `2 + 4·R + 1 = 19`.

CE «сейчас» (`masked_cross_entropy`, `trainer.rs:759–798`): логиты `[T,V]` (32 юнита) + `log_probs`
(32) + в backward: grad `gather` (32) + grad `log_softmax` (32, нужен `probs` + выход) + `dlogits`
после `reshape` (32) ≈ **160 юнитов = `5·T·V·4 B`**.
CE chunked (чанк 64 токена, полная строка словаря в буфере) — `2·64·V·4 B + 2·T·4 B ≈ 8 MiB`,
**не зависит от `T`**.

«Сейчас» = Σ активаций + CE + состояние.

### 6.3 Таблицы (MiB, f32, без фрагментации)

`S = min(T, 1024)` (при `T ≥ 2048` берём `B = T/1024`, т.к. `max_seq_len = 2048` — `config.rs:449`).

| T | B | S | unit | GDN-2 | из них `solve` | attention | MLP | DCA | history | loop+маски | активации | CE сейчас | CE chunked | состояние | **сейчас** | **(i)** | **(ii)** | **(iii)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 512 | 1.0 | 1632 | 1008 | 190 | 105 | 475 | 22 | 5.5 | 2429 | 160 | 8 | 1182 | **3772** | **3620** | **1619** | **1313** |
| 1024 | 1 | 1024 | 2.0 | 3264 | 2016 | 620 | 210 | 950 | 44 | 12 | 5100 | 320 | 8 | 1182 | **6602** | **6290** | **2048** | **1436** |
| 2048 | 2 | 1024 | 4.0 | 6528 | 4032 | 1240 | 420 | 1900 | 88 | 22 | 10198 | 640 | 8 | 1182 | **12020** | **11388** | **2906** | **1682** |
| 4096 | 4 | 1024 | 8.0 | 13056 | 8064 | 2480 | 840 | 3800 | 176 | 42 | 20394 | 1280 | 8 | 1182 | **22856** | **21584** | **4622** | **2174** |
| 2048 | 1 | 2048 | 4.0 | 6528 | 4032 | 2200 | 420 | 1900 | 88 | 28 | 11164 | 640 | 8 | 1182 | 12986 | 12354 | 2906 | 1682 |
| 4096 | 2 | 2048 | 8.0 | 13056 | 8064 | 4400 | 840 | 3800 | 176 | 48 | 22320 | 1280 | 8 | 1182 | 24782 | 23510 | 4622 | 2174 |

С поправкой на фрагментацию/пулы (`+12%`, см. §6.5):

| T | сейчас | (i) chunked CE | (ii) + ckpt по слоям | (iii) + ckpt по итерациям loop |
|---|---|---|---|---|
| 512 | 4224 | 4054 | 1813 | **1471** |
| 1024 | **7394 → OOM** | 7045 → OOM | 2294 | **1608** |
| 2048 | 13462 | 12755 | 3255 | **1884** |
| 4096 | 25599 | 24174 | 5177 | **2435** |

Варианты:
* **(сейчас)** — что есть: всё под автодиффом, CE монолитная, checkpointing не применяется.
* **(i)** chunked CE: `[T,V]`-клиф заменяется на `O(chunk·V)`; эффект скромный, потому что CE — не главный пожиратель.
* **(ii)** gradient checkpointing **по слоям**: сегменты = 9 физических слоёв; пик = активации **самого тяжёлого сегмента** (для core-слоя это `R = 4` исполнения: `4·102 = 408` юнитов) + входы сегментов (`21` юнит) + CE + состояние.
* **(iii)** дополнительно чекпоинт **по итерациям loop**: сегментов 21, пик = **один** прогон блока (`102` юнита) + 21 вход.

### 6.4 Валидация модели против измерений

* `B·S = 512` → модель даёт **3.77 GiB** (4.22 с фрагментацией) ⇒ влезает в ~7.1 GiB — **совпадает с фактом** «research mb1×512 работает, 467 ток/с» (`perf-brief.md` §2).
* `B·S = 1024` → **6.60 GiB** (7.39) ⇒ **OOM** на 7.1 GiB свободных — **совпадает с фактом** «research падает в OOM уже при 1024 ток/шаг» (§4 P1).
* Наклон (линейно по `T` + квадратичный член attention по `S`) воспроизводится.

Отсюда — вывод, который **расходится** с формулировкой P1 брифа («train `lm_head`/CE — главный
пожиратель»): при нашей конфигурации CE — это **5–9%** пика, а **41%** — `solve_unit_lower` внутри
GDN-2 (16 исполнений × 63 сохранённые матрицы `[B,H,64,64]`). Голова становится главным
пожирателем только при `V ≥ 100k` (как в историях Liger/CCE).

### 6.5 Про фрагментацию (почему `+12%`, а не «просто padding»)

1. Выравнивание страниц/слайсов — 512 B (`runtime.rs:102`: «the alignment returned by `cuMallocPitched`»); реальный `bytes_padding` покажет отчёт пула.
2. `PageSizing::fit` выделяет страницу `size + 1 MiB` с округлением вверх до 1 MiB (`arena.rs:107–122`) ⇒ на каждой новой форме избыток до 1 MiB + неиспользованный остаток страницы.
3. При росте самый большой аллокат (`[T,V]`-логиты: 256 MiB при `T = 4096`) задаёт размер **всех** последующих страниц; старые («outdated») страницы живут, пока в них есть живые слайсы, и освобождаются только переселением.
4. `Cleanup::Periodic` (на каждом `reserve`) **не** вызывает `storage.flush()` ⇒ `cuMemFree` откладывается, и `nvidia-smi` показывает пик дольше, чем он «логически» есть.
5. `capacity` для эвристики давления = 8188 MiB (весь объём), а не 7102 MiB свободных ⇒ **раннее переселение не включается** (§1.4).

Точное число даст только замер: `memory_pool_usage().bytes_reserved` vs `bytes_in_use` на нашем прогоне (§3) — **на момент написания отчёта не измерено**.

---

## 7. Что делать (в порядке выгоды/риска)

### 7.1 Снять `solve_unit_lower` с автодиффа

`chunkwise.rs:77–92` — 63 matmul `[B,H,64,64]` в графе; при 16 исполнениях GDN-2 это **41% всех
активаций** (2016 MiB из 5100 при `B·S = 1024`). Заменить на одно ядро `solve_tril` (блочный
обратный ход 16×16, recursive doubling — как обещано в шапке `chunkwise.rs:16–20` и в
`perf-brief.md` P2) с **ручным backward**: обратный ход по тому же треугольнику не требует хранить
промежуточные степени. Математика уже сертифицирована (`Warmup.nil_geom_inv`,
`ChunkEquiv.wy_chunk_state`); нужна лемма «recursive doubling ≡ Σ(−N)^l».

### 7.2 Chunked CE по образцу Liger/CCE **с ручным backward**

Обязательное условие: **чистый Burn-код «в лоб» память не экономит**. Причина — §2.2: каждый блок
`z_b = h·E_bᵀ` есть выход `matmul`, а его потребители (`exp`, `-`, `sum_dim`) сохраняют родителя как
`CheckpointingAction::Computed` (`checkpoint/builder.rs:88–94`) ⇒ все блоки остаются живыми, и пик
снова `O(T·V)`.

Схема (работает в 0.22.1 без кастомных op'ов автодиффа):

```rust
// 1. Хвост модели под автодиффом; h — на графе.
let h = model.forward_hidden(..);              // [T, d], tracked
// 2. CE и ∂L/∂h считаем ВНЕ графа (chunked, накопление f64 на host'е):
let (loss_val, dh, dE) = chunked_linear_ce(h.clone().detach(), &model.embed.weight.val(),
                                           &targets, &mask, /*v_block=*/1024);
// 3. Суррогатный скаляр: <h, ∂L/∂h> — значение ДРУГОЕ, градиент — ТОТ ЖЕ.
let surrogate = (h * dh).sum();
let grads = surrogate.backward();              // ∂surrogate/∂θ = ∂loss/∂θ
// 4. Градиент головы кладём в тот же ParamId, что у embedding (weight tying):
let mut params = GradientsParams::from_grads(grads, &model);
let id = model.embed.weight.id;                                    // pub-поле
let acc = params.get::<2>(id).map(|g| g + dE).unwrap_or(dE);
params.register(id, acc);
```

Основания в исходниках: `Tensor::backward` (`burn-tensor-0.22.1/src/tensor/api/autodiff.rs:74`),
`Tensor::detach` (там же `api/float.rs:332` — «starts a new graph lineage»),
`GradientsParams::{from_grads, get, register}` (`burn-optim-0.22.1/src/optim/grads.rs:28,56,70`),
`Param::{id, val}` (`burn-core-0.22.1/src/module/param/base.rs:117,310`).

Доказать в Lean: `ce_grad_eq` + `chunked_ce_eq` (§4.5) — иначе «суррогат» формально не тот лосс.
Стоимость: +1 проход по голове (+0.8 мс/шаг при `T = 1024`); экономия: 320 MiB → 8 MiB при `T = 1024`,
1.28 GiB → 8 MiB при `T = 4096`.

### 7.3 Chunked CE: конкретные шаги

```
for v0 in (0..V).step_by(V_BLOCK):            # V_BLOCK = 1024
    Eb = E.narrow(0, v0, V_BLOCK)             # [V_BLOCK, d] — срез, не копия
    for t0 in (0..T).step_by(T_CHUNK):        # T_CHUNK = 64
        z  = h[t0..t0+T_CHUNK].matmul(Eb.t()) # [T_CHUNK, V_BLOCK] — единственный рабочий буфер
        m' = max(m, z.max(1))
        s' = s*exp(m - m') + (z - z.max(1)).exp().sum(1)*exp(z.max(1) - m')
        (m, s) = (m', s')
        # целевой логит z[i, y_i - v0], если y_i попал в блок — в ту же итерацию
logZ = m + log(s)                             # f64
loss = mean(logZ - z_target)
```

Порядок блоков фиксирован (по возрастанию `v0`), слияние `⊕` слева направо, внутренняя сумма — по
возрастанию `v`; `s` — f64. Это и есть «порядок из спецификации» для инварианта §6.1 брифа.

### 7.4 Gradient checkpointing: что реально даёт Burn 0.22.1, а что придётся строить

* **Встроенное**: `Device::autodiff().gradient_checkpointing()` (стратегия `Balanced`,
  `burn-tensor-0.22.1/src/device.rs:540`; enum — `burn-dispatch-0.22.1/src/device.rs:201`,
  реализации стратегий — `burn-autodiff-0.22.1/src/checkpoint/strategy.rs:38,63`).
  Но пересчитываются **только операции, помеченные `memory_bound()`**
  (`burn-autodiff-0.22.1/src/ops/{activation,tensor}.rs`): `silu/gelu/sigmoid`, `add/mul/div/neg`,
  `reshape/swap/permute/narrow/cat/stack/sum/max/expand`. **`float_matmul` — `compute_bound()`**
  (`ops/tensor.rs:662`), его операнды сохраняются всегда. ⇒ `Balanced` срежет часть элементwise-
  активаций (~30% инвентаря §6.2), но **не** 63 матрицы `solve_unit_lower` и не 15 чанковых матриц
  chunkwise.
* **Чтобы получить (ii)/(iii)** нужен «сегментный рекомпьют» вручную — тот же приём, что §7.2:
  сегмент `f` (слой или итерация) считается **дважды**:
  1. forward: `y = f(x.detach())` — граф внутри сегмента не строится (или строится и сразу
     потребляется), наружу отдаём значение;
  2. backward-фаза: `y2 = f(x_leaf)` (где `x_leaf` — лист с `require_grad`), затем
     `(y2 * g).sum().backward()` даёт `∂L/∂x` и `∂L/∂θ_сегмента` при `g = ∂L/∂y` от предыдущего
     сегмента. Градиенты параметров копятся в `GradientsParams` между сегментами.
  Память: активации **одного** сегмента; цена: **+1 forward** на сегмент. Forward у нас доминирует
  (`perf-brief.md` P2 — латенси-связанность), поэтому ожидаемая цена ×1.5–1.7 по времени; её надо
  мерить, а не предполагать.
  Lean: `recompute_eq_grad` (fp32, без dropout/стохастики — тождество).

Для **(iii)** (по итерациям loop) — тот же приём с сегментами `(блок, итерация)`: 21 сегмент.

### 7.5 Политика «предсказуемого пика» (свод)

1. `memory_persistent_allocations` вокруг `SpatialIntel::init` — веса не участвуют в качестве страниц.
2. `[memory] persistent_memory = "size-match"`, `[memory.cuda] allocator = "sync"`, `[memory.logger] level = "basic"`.
3. Прогрев 2–3 шага → `device.memory_cleanup()` → зафиксировать `bytes_reserved` как «рабочий пик».
4. `device.memory_cleanup()` в конце **каждого** шага (после `optimizer.step`, до следующего forward).
5. Логировать `bytes_reserved`, `bytes_in_use`, `pages_peak·page_size`, `total − free` — пер-шагово.
6. Никаких forward'ов без `backward`/`detach` (иначе граф живёт в глобальном `STATE` до следующего backward).
7. `grad_accum` → `micro_batch` (P5): сейчас `accum` копит **все** графы (`trainer.rs:400–432`).

---

## 8. Чего в исходниках **не найдено** (честный список)

1. **Настройки лимита VRAM / «max pool size»** в `MemoryConfig` — нет (`config/memory.rs`, `deny_unknown_fields`); единственный «бюджет» — `MemoryDeviceProperties::max_memory`, задаваемый как `cuDeviceTotalMem`.
2. **Вызова `cuMemGetInfo` / `cudaMemGetInfo`** в cubecl 0.11.4 — нет ни в одном крейте (grep по `MemGetInfo|mem_get_info|free_memory` пуст).
3. **Публичного API «пиковая память»** (одно значение) — нет; только `pages_peak` (в страницах) и `bytes_reserved` (текущее).
4. **`retain_graph`** — нет (паника с пояснением, `burn-autodiff-0.22.1/src/runtime/server.rs:73–79`).
5. **Публичного API «кастомный backward для произвольного замыкания»** (checkpoint блока) — **не найдено**; есть только `CheckpointStrategy` (`src/checkpoint/strategy.rs:14`, реализации `NoCheckpointing`/`Balanced`) и приём с суррогатным скаляром (§7.2).
6. **Гарантии немедленного возврата памяти драйверу** — нет: `memory_cleanup()` документирован как best-effort («Results will vary on what the memory allocator deems beneficial», `cubecl-runtime-0.11.4/src/client.rs:1546–1550`); страницы с живыми слайсами не отдаются.
7. **Замера нашего пика** — не делалось (в отчёте только расчёт по коду; `si-eval`-трейт `MemoryProbe` пока реализован одним `NoMemoryProbe`, `crates/si-eval/src/metrics.rs:311`).

---

## Приложение: точки кода для правок

| Файл:строка | Что |
|---|---|
| `crates/si-model/src/nn/gdn2/chunkwise.rs:77–92` | `solve_unit_lower`: 63 matmul в графе → ядро `solve_tril` |
| `crates/si-model/src/nn/gdn2/chunkwise.rs:141–177` | чанковые матрицы: каждое `matmul` держит операнды |
| `crates/si-model/src/nn/gdn2/chunkwise.rs:128,183` | `outs: Vec<Tensor<4>>` + `cat` |
| `crates/si-model/src/nn/gdn2/conv.rs:64–73` | `xp = cat(pad, x)` + 4 mul в цикле (×3 свёртки на слой) |
| `crates/si-model/src/model.rs:126–130` | `h.matmul(w)` → `[B,S,vocab]`, weight tying через `weight.val().transpose()` |
| `crates/si-model/src/model.rs:150–160` | `history: Vec<Tensor<3>>`, `history.push(h.clone())` на каждом pre-слое |
| `crates/si-model/src/nn/loop_core.rs:183–192` | `history.push` внутри цикла итераций ⇒ `R·n_core` тензоров |
| `crates/si-model/src/nn/dca.rs:126,197–221` | читаются только 4 слота (`k_first + k_last`) |
| `crates/si-model/src/nn/dca.rs:133–141,150–169` | 4 GRN + 8 проекций + 2 `stack` на слой |
| `crates/si-train/src/trainer.rs:759–798` | `masked_cross_entropy` (≈5 копий `[T,V]`) |
| `crates/si-train/src/trainer.rs:400–432` | `grad_accum` + единственный `backward` |
| `crates/si-model/src/vision/mod.rs:161` | `x.detach()` — энкодер вне графа (уже правильно) |
| `crates/si-eval/src/metrics.rs:301–321` | `MemoryProbe` — сюда реализацию из §3 |
