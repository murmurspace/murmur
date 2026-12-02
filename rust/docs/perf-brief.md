# PERF BRIEF — что мешает ночному прогону на RTX 4060 Ti 8 GB

Документ-вход для планнера/ревьюера. Здесь только измеренные факты и точные
ссылки на код. Задача (см. §7) — выбрать решения, которые сначала
доказываются в Lean, а затем переносятся в Rust.

## 1. Железо и окружение

| Параметр | Значение |
|---|---|
| GPU | RTX 4060 Ti, 8188 MiB, sm_89 (Ada) |
| Свободно VRAM при замерах | ~7102 MiB (IDE держит ~733 MiB) |
| Пик fp32 (TF32 off, tensor cores fp32-acc) | ~22 TFLOP/s fp32; ~88 TFLOP/s bf16/fp16-acc |
| CUDA | 13.5, `/opt/cuda` (`CUDA_PATH` обязателен, иначе JIT падает на libdevice) |
| Burn | 0.22.1 (`default-features=false`, `features=["std"]`, бэкенд-фичи в крейтах) |
| CubeCL | 0.11.4 (`#[cube]` работает, ядра в `si-kernels`) |
| CPU-фолбэк | `flex`, prototype 394 ток/с, research 72 ток/с |
| Ночь | 8–10 ч, требование: без OOM, без NaN, без просадок throughput |

## 2. Замеренный throughput (`si bench`, seq 512, CUDA)

| Конфигурация | Ток/шаг | Ток/с | TFLOP/s | MFU | 8.5 ч |
|---|---|---|---|---|---|
| prototype mb8×512 | 4096 | 12 952 | 0.59 | 0.7% | 396M (34 ток/пар.) |
| research mb1×512 | 512 | 467 | 0.29 | 0.3% | 14.3M (0.25 ток/пар.) |
| research + `fusion` | 512 | 273 | 0.17 | 0.2% | 8.4M |
| prototype + `fusion` | 4096 | 11 138 | 0.51 | 0.6% | 341M |

Вывод: `burn/fusion` не помогает и включается только opt-in. Причина низкого MFU —
не железо и не размерность, а **число отдельных ядер на токен**: GDN-2 разложен
на ~15 тензорных операций на слой, ×9 слоёв ×R=4 итерации, плюс DCA на каждом слое.
При B·S=512 GPU недогружен: узкое место — launch overhead и синхронизации, а не FLOPs.

## 3. Конфигурации (зафиксированы, менять без Lean нельзя)

`research()` — `crates/si-core/src/config.rs`:
`vocab 16384, d_model 512, n_layers 9, n_heads 8, head_k/v_dim 64, conv_kernel 4,
chunk_size 64, sub_chunk 16, MLP SwiGlu hidden 896, DCA every_n_layers=1 (k_first=2,
k_last=2, 8 голов), Loop core 4..8, R_train=4, iter_choices {2,3,4}, AdaLN
conditioning, HistoryState LagOneDifference, share_kv_cache, exit_entropy_beta 0.15,
SigLIP-2 base patch16-512 заморожен, projector 1024 → 58.1M trainable / 143.9M в графе`.

`prototype()` — `d_model 256, n_layers 8, heads 4, MLP 704, без DCA, без loop, без vision`.
Обучаемых ~20M.

`decay_min = -0.5` (было -20): пер-токенный clamp нужен, иначе chunked-путь даёт
`exp(-σ) = e^1260` → Inf → NaN на первом шаге.

## 4. Проблемы (по убыванию важности)

### P1. Пик памяти на выходной проекции (`[B·S, 16384]`)
- `SpatialIntel::forward_logits` возвращает `Tensor<3>` `[B,S,vocab]`
  (`crates/si-model/src/model.rs:126`).
- `masked_cross_entropy` (`crates/si-train/src/trainer.rs:759`) делает `log_softmax(logits,1)`,
  `gather`, `mask` — всё под автодиффом, т.е. держит как минимум 2–3 копии
  `[B·S, 16384]` float + карту градиента.
- `vocab·4 байта = 64 KiB на токен`; при 4096 токенах только один такой тензор = 256 MiB,
  а с backward-состоянием умножается.
- Измерено: research падает в OOM уже при 1024 ток/шаг, prototype — при 8192
  (свободно ~7 GiB).
- Т.е. **train `lm_head` (tied embedding) и CE — главный пожиратель памяти**, а не слои.

### P2. MFU 0.3–0.7% (латенси-связанность)
- `crates/si-model/src/nn/gdn2/mod.rs` (311 строк) и `chunkwise.rs` (214):
  на слой q/k/v/b/w/f проекции, short-conv (k=4), decay, cumsum, маски, `A`,
  `solve_unit_lower` (блочная подстановка = до 63 последовательных matmul при C=64),
  state-scan, выходная норма; каждая операция — отдельное ядро.
- `crates/si-kernels` содержит только эталоны: `simt.rs` (334) + `cuda/mod.rs` (205, два
  `#[cube]`-ядра: `recurrent_step`, `solve_tril`) + `plan.rs` (реестр `KERNELS` с
  `lean_ref`/`tolerance`). **К модели эти ядра не подключены.**
- **Проверено сборкой:** `cargo check -p si-kernels --features cuda` даёт **111 ошибок**.
  Причина: `&Array<F>` в качестве launch-параметра не реализует `LaunchArg` в cubecl 0.11.4
  (impl есть только для `&Tensor<F>`, `&[F]` через `Deref`), плюс `E0433` (битый путь/импорт).
  Т.е. CUDA-часть проекта сегодня — нерабочий текст: «ядра есть» только в реестре `plan.rs`.
  Порт требует переписать сигнатуры на `&Tensor<F>` и снять `E0433`. Default-сборка без
  `cuda` зелёная, поэтому `cargo test --workspace` этого не ловил.
- `si-gdn-2` в спеке требует chunk=64, sub-chunk 16 (recursive doubling).

### P3. Память не возвращается между шагами
- В успешных прогонах присутствуют `WARN device allocation failed`; после неудачной
  аллокации шаг может пройти, но следующий снова упирается.
- Гипотезы: (а) фрагментация в cubecl-runtime пуле; (б) `Gradients`/`Param` держат
  ссылки дольше шага; (в) промежуточные тензоры не освобождаются до `sync`.
- Нужен ответ: как в Burn 0.22.1/cubecl 0.11.4 освобождать память детерминированно
  (есть ли `MemoryPool`/`sync`/`clear_allocations`, где кэш живёт).

### P4. Gradient checkpointing не применяется при измерении
- `crates/si-train/src/recompute.rs` (политика `Recompute::{None, LoopOnly, EveryLayer}`,
  `RecomputePlan`), но в бенче активировался только `LoopOnly` и не измерялся.
- Нужны: (а) политика «чекпоинтить всё, кроме выхода», (б) доказательство, что
  пересчёт не меняет градиент (в fp32 без dropout/стохастики — тождество), 
  (в) цена пересчёта в ток/с.

### P5. `grad_accum` держит все графы одновременно
- `trainer.rs:385` — цикл по `accum`, лоссы складываются, `backward()` один раз
  в конце (в 0.22 нет `retain_graph`). Значит память = `accum × граф`, а не «как один
  микробатч». Для ночного прогона с эффективным батчем это критично: батч надо
  набирать `micro_batch`-ом, а не accum-ом, либо отказаться от второго.

### P6. Хвост: clippy/verify-math
- `cargo clippy --workspace -D warnings` не сведён к нулю (si-core/si-data: стилевые).
- `si verify-math` (ворота G3 плана миграции) не прогонялся после миграции.

## 5. Что уже сертифицировано (Lean, `lean/spatial_intel`)

Зелёные, без `sorry`:
- `Chunk.lean` — определения `A`, `N`, `T = Σ(−N)^l`, `W`, `U`, `chunkTransition`, `chunkOuts`.
- `ChunkAppend.lean` — инкрементальные леммы (`chunkTM_append_singleton`, нильпотентность).
- `ChunkEquiv.lean` — `wy_chunk_state` (C=1, C=2, группировка), `chunk_grouping`.
- `ChunkOuts.lean` — `wy_chunk_outs` (C=1, C=2).
- `MainTheorem.lean` — `gdn2_chunked_run_eq_recurrent` (**chunked ≡ recurrent для
  произвольного разбиения на чанки**), `gdn2_main_spec`, `gdn2_forward_spec`,
  `gdn2_rollout_spec`, `gdn2_dca_spec`, `gdn2_state_bound`.
- `StateBounds.lean` — `state_bound` (ρ, B), `Warmup.lean` — nonexpansive erase,
  контрпример к наивной лемме, `nil_geom_inv`, `DeltaRule.lean` — `gdn2Step`,
- `Loop.lean` — `loop_bound`, `loop_causal`, `loopIter_eq_loop`; `DCA.lean` — `dca_init_identity`.

Границы формализации, зафиксированные ранее в `LEAN_PLAN.md` §0:
«Не в Lean: sub-chunk recursive doubling 16×16, FLOPs, fp32, backward, batch/head axes,
GRPO/loss». **Эти границы придётся расширить** — иначе оптимизации P1–P5 остаются
недоказанными.

## 6. Инварианты проекта (нельзя нарушать)

1. **Математика не меняется ради скорости.** Любое изменение порядка суммирования,
   способа счёта лосса, рекомпьюта обязано иметь Lean-лемму либо явное обоснование
   (fp32-неассоциативность — фиксируется допусками и порядком из спецификации).
2. **State GDN-2 всегда f32** (`Precision::F32` в `si-kernels/src/plan.rs`, D7).
3. Каждое ядро в `si-kernels` регистрируется в `KERNELS` с `lean_ref` и `tolerance`,
   иначе `si verify-math` его не пропустит.
4. `si-core` — f64-эталон, по нему сверяются `simt` и CUDA.
5. Коммит — только через `git commit` с трейлером
   `Generated by Mistral Vibe.` / `Co-Authored-By: Mistral Vibe <vibe@mistral.ai>`.
6. Отчёты и документация — по-русски.

## 7. Что требуется от плана

Цель: **ночной прогон 8–10 ч на research без OOM/NaN/деградации + максимально
возможная эффективность карты**, при этом все изменения сначала проверяются в Lean,
потом переносятся в Rust, потом подтверждаются бенчем.

Обязательные вопросы к плану (на каждый — выбор с обоснованием, а не список опций):

1. **CE/выходная голова**: как считать лосс, не материализуя `[B·S, vocab]` под
   автодиффом (chunked CE по токенам? fused linear+CE с ручным backward?
   двухпроходный подсчёт с recompute логитов?); как это выражается математически
   (тождество logsumexp по блокам) и что именно доказываем в Lean.
2. **Fused GDN-2**: какие именно ядра писать в `si-kernels` (список операций, порядок),
   какой путь интеграции в Burn 0.22.1 (кастомная операция с собственным backward
   через burn-autodiff vs. ручной backward вне графа), какие tile/sub-chunk размеры
   для d=512/chunk 64 на sm_89, fp32 или bf16-compute/f32-accumulate.
3. **Память**: как получить детерминированное освобождение (P3), какая политика
   checkpointing (P4), как набирать эффективный батч (P5), какой прогноз пика VRAM
   для `research` при seq 512/1024 и micro_batch 1/2/4/8 после этих правок.
4. **Архитектурные улучшения без изменения математики**: что можно настроить
   (chunk_size, sub_chunk, DCA every_n_layers, DCA k_first/k_last, share_kv_cache,
   history mode) с точки зрения стоимости вычислений, и какие значения выбираем
   для ночного прогона, с оценкой влияния на качество и на скорость.
5. **Lean-план**: список новых теорем/лемм (с формулировками, файлами, порядком),
   которые надо доказать до Rust-правок: chunked CE ≡ CE, рекомпьют ≡ градиент,
   допустимость переупорядочивания сумм при блочном scan, границы f32 для новых ядер.
   Для каждой — критерий готовности и что она разрешает в коде.
6. **Критерии приёмки и порядок работ**: что мерим до/после, какие пороги считаем
   успехом (ток/с, пик VRAM, отсутствие NaN за N шагов), как раскладываем на задачи
   для кодеров так, чтобы они не пересекались по файлам.
7. **Риски и план Б**: если fused-ядра не дают ожидаемого ускорения, если cubecl 0.11.4
   не даёт нужных примитивов, если Lean-лемма оказывается ложной (тогда — что меняем
   в постановке, а не подгоняем доказательство).
