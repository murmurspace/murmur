# Murmur — воркспейс Rust

**Версия:** v1.2 · **Дата:** 2026-12-04 · **Статус:** совпадает с крейтами
**Это перевод** [README.md](README.md) от 2026-12-04. При расхождении верить
английской версии.
**Спецификация:** [../SPEC.ru.md](../SPEC.ru.md) · **Матрица:**
[../docs/IMPLEMENTATION_STATUS.ru.md](../docs/IMPLEMENTATION_STATUS.ru.md)

Вторая цель проекта — пайплайн на Rust: модель, обучение, данные, синтетические
сцены, валидация, бенчмарки и библиотека RL. Python — это скрипт, который
запускает Blender; его порождает Rust (`si-data/src/blender/mod.rs`).

Версии в `Cargo.toml` / `Cargo.lock`: **Burn 0.22.1**, **CubeCL 0.11.4**.
Не Burn 0.20. Канал Rust воркспейса — 1.100 (`rust-toolchain.toml`).

## Что входит в тестовый прогон по умолчанию

Атрибуты `#[test]` посчитаны обходом `rust/**/*.rs` (без `target/`) после
удаления комментариев. Исключения cuda и `ce_chunked`:
[../docs/IMPLEMENTATION_STATUS.ru.md](../docs/IMPLEMENTATION_STATUS.ru.md).

`cargo test --workspace` по умолчанию собирает **367** тестов, **1** из них
пропущен (`template_uniqueness_report`). Зелёный прогон сообщил бы **366
passed, 0 failed, 1 ignored**. Раньше этот файл говорил 299. Корневой README
говорил 365. Ни то ни другое с текущими исходниками не совпадает. Для этой
правки `cargo test` не запускался.

`si verify-math` строит 14 строк сводки (`verify_math.rs`, `verify_kernels.rs`).
Прошедшая CPU-сборка: OK=8, SKIP=6. Прошедшая CUDA-сборка с устройством:
OK=12, SKIP=2, потому что у `chunk_wu` и `chunk_out` нет тела `#[cube]`. Здесь
не перезапускалось. `lake build` не перезапускался; в дереве Lean нет текста
`sorry` / `admit`.

## Карта крейтов

```text
rust/
├── crates/
│   ├── si-core     эталон f64 (без Burn)
│   ├── si-model    Burn: GDN-2 chunked и recurrent, цикл, DCA, башня зрения
│   ├── si-kernels  SIMT-эталоны и ядра #[cube] (фича cuda)
│   ├── si-data     манифесты Blender, mathgen, политика датасетов, сплиты
│   ├── si-train    шаг SFT, чекпоинты, библиотека GRPO
│   ├── si-eval     harness и метрики
│   └── si-cli      бинарь `si`
└── Cargo.toml
```

`si-core` не зависит от Burn и от датасетов. `si-model` не зависит от
оптимизатора. `si-train` зовёт модель и не переписывает шаг GDN. `si-data` —
единственный генератор ground truth сцены. `si gen-data` зовёт его. Два
генератора развели бы ответы и картинку.

Подкоманды `si` (`si-cli/src/main.rs`): `prepare-data`, `train`, `bench`,
`eval`, `gen-data`, `verify-math`, `generate`, `export`. `verify-kernels` и
`verify-gpu` — модули, которыми пользуется `verify-math`, не отдельные
команды. `verify-gpu` есть только в сборке `cuda`.

## С чем стыкуются доказательства

| Утверждение | Lean | Rust |
| --- | --- | --- |
| Chunked WY ≡ рекуррентный шаг, любая длина чанка, состояние и выходы | `ChunkEquiv.chunked_eq_recurrent`, `chunked_outs_eq_recurrent`, `wy_chunk_outs` | `si_core::math`; `si_model::nn::gdn2::{chunkwise, recurrent}` |
| Граница state при `ρ = e^g (1 + ‖k‖ ‖u‖) < 1` | `StateBounds.state_bound` | `si_core::math::ContractionCertificate` |
| Рост erase `1 + ‖k‖ ‖u‖`, не квадратный корень | `Warmup.erase_expand` | `si_core::math::erase_expand_bound` |
| Симметричный erase не растягивает, `u = βk`, `β‖k‖² ≤ 2` | `Warmup.erase_nonexpansive_symm` | `si_core::math::beta_guard` |
| Граница роста цикла и причинность | `Loop.loop_bound`, `loop_causal` | помощники цикла в `si_core::math` |
| DCA при init возвращает последний слой | `DCA.dca_init_identity` | `dca_init_weights`, `nn::dca` |
| Суррогатный backward / рекомпьют | `Recompute.lean` | `SpatialIntel::forward_backward_recompute` |

`plan.rs` всё ещё описывает `chunk_out` как доказанный только для `C = 1, 2`,
а общий случай — как численный. `ChunkEquiv.wy_chunk_outs` сформулирована для
общего чанка. Строка реестра устарела. Эта правка документов Rust не меняет.

## Модель

```text
токены ──▶ Embedding ─┬─▶ блоки pre ─▶ блоки ядра × R ─▶ блоки post ─▶ RMSNorm ─▶ связанная lm_head
картинка ──▶ ViT формы SigLIP (detach) ─▶ pixel-shuffle ─▶ MLP ─┘
             (только если config.vision = Some и передан тензор картинки)
```

- **GDN-2** (`nn::gdn2`). Обучение зовёт `forward_train` → `chunkwise::forward`
  с `state: None`. Декод зовёт `forward_decode` и возвращает новый `Gdn2State`.
- **Цикл** (`nn::loop_core`). Средние блоки исполняются `R` раз. Каждая
  итерация **заново прогоняет** GDN (и attention) по текущей скрытой
  последовательности и **начинает скан GDN с нуля**. SSM не продолжается из
  итерации `r−1` в `r`. Скрытый вектор, история lag-1 (`iteration_tail` /
  `history_mix`) и история DCA (`history.push` внутри цикла) переносятся.
  Декод хранит `states[r][j]` и пишет состояние GDN **между токенами этой
  итерации** (`forward_decode`). Комментарий функции говорит: одно общее
  состояние сделало бы итерацию `r` продолжением `r−1` для того же токена, а
  полный forward так не делает.
- **`share_kv_cache`** лежит в конфиге и не используется (`state.rs`).
- **DCA** (`nn::dca`). Пресет research её включает. Prototype — нет.
- **Full attention** каждый `full_attention_interval`-й слой (4 на обоих
  пресетах), GQA и RoPE.
- **Зрение** (`vision`). Пресет research строит башню. `night_config.rs` затем
  ставит `vision: None`, потому что `si train` читает только `tokens.bin`.
  Функции, которая грузит `google/siglip2-base-patch16-512`, нет. Комментарий
  «≈58M обучаемых» у `ModelConfig::research` **включает** обучаемый адаптер.
  Текстовые прогоны — этот пресет без зрения. Для этих документов
  `estimate_params` не вызывался. Юнит-тест проверяет только, что полный
  `research()` лежит в 30–60M обучаемых.

Пресеты: `ModelConfig::prototype`, `ModelConfig::research`
(`si-core/src/config.rs`).

## Декод

`si generate` идёт пошагово, если не передан `--no-cache`:

- `generate_incremental` → `SpatialIntel::forward_logits_decode` и `ModelState`
  (`si-cli/src/commands/generate.rs`, `si-model/src/model.rs`,
  `si-model/src/state.rs`).
- `generate_full_forward` — вся последовательность на каждый токен.
- `si-model/tests/decode_equivalence.rs` сравнивает их на маленьком конфиге
  (допуск в тесте: 1e-4). Здесь не перезапускался.

Размер состояния GDN от длины контекста не растёт. KV attention растёт.
Константы «165 мс/токен» в исходнике нет. Команда печатает мс/токен, когда
её запускают.

## Инварианты

1. Состояние GDN остаётся f32 (`chunkwise::forward`, `Gdn2State::zeros`).
2. `g` мягко зажат в `[decay_min, decay_max]` при `decay_max ≤ 0`. Жёсткий
   clamp запрещён (ADR-0005). `Gdn2Config::validate` также требует
   `chunk_size · |decay_min| ≤ 80` (`DECAY_SIGMA_LIMIT`).
3. Chunked- и рекуррентная формы должны совпадать. Расхождение больше допуска
   — баг (ADR-0002), не приближение. Утверждение Lean — точная арифметика;
   ворота числовые.
4. Loop-моделям нужен warmup ≥ 1000 (валидация, ADR-0006).
5. Назначение сплита не должно протекать из test в train
   (`si_data::manifest::assign_split`, `si_data::datasets::check_no_leakage`).
6. Награды GRPO — за правильность, единицы и ограничения
   (`si-train/src/grpo.rs`). Команды `si grpo` нет.

## Ядра

`si_kernels::plan::KERNELS`:

| Имя | SIMT | `#[cube]` |
| --- | --- | --- |
| `recurrent_step` | да | да (`cuda/mod.rs`) |
| `chunk_kkt` | да | да |
| `solve_tril` | да | да |
| `chunk_state_scan` | `simt::chunk_state_step` | `chunk_state_step` |
| `chunk_wu` | да | нет |
| `chunk_out` | да | нет |

Обучение по умолчанию их не зовёт. Оно использует тензоры Burn в `si-model`.
Необязательные фичи `fused` и `fused-kernels` выключены. Chunked CE
(`ce_chunked` у `si-train`) выключена. Треугольный solve по умолчанию —
`SolveMode::Blocked`, если `SI_GDN2_SOLVE` не говорит иначе (`chunkwise.rs`).

## Проверки

```bash
cd rust
cargo test --workspace
cargo run -p si-cli -- verify-math
```

Сборка CUDA добавляет четыре строки `#[cube]` внутрь `verify-math`. Подкоманду
`verify-gpu` она не добавляет.

## Известные пробелы

| Пробел | Где видно |
| --- | --- |
| Дрейф API Burn / CubeCL | пины в `Cargo.toml`; после подъёма версии снова `verify-math` |
| `SubChunkScale` | определена в `si-core` `math/chunk.rs`, `chunkwise::forward` её не использует |
| Переполнение `e^{±σ}`, если decay не зажат | `DECAY_SIGMA_LIMIT`, мягкий clamp |
| Опубликованные веса SigLIP-2 | не загружаются |
| Картинки в `si train` | нет входа в `commands/train.rs` |
| CLI GRPO и процесс SymPy | только библиотека и трейт |
| Абляции A–I, баллы бенчмарков | только harness |
| Логи прогонов и ppl из старых документов | нет в `runs/` |
| Комментарии с ток/с (1842, 908, 246, 2152) | комментарии в `chunkwise.rs`, не файлы в `runs/` |

`rust/docs/*.md` — рабочие заметки (выписки API, заметки о скорости). Это не
эта страница статуса. Некоторые цитируют локальные замеры, которые не сданы
как артефакты.
