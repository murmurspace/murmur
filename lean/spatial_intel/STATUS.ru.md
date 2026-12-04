# STATUS — формальные исходники (Lean 4)

**Версия:** v1.2 · **Дата:** 2026-12-04 · **Статус:** список теорем по исходникам
**Это перевод** [STATUS.md](STATUS.md) от 2026-12-04. При расхождении верить
английской версии.

Проект: `lean/spatial_intel` (пины: Lean v4.36.0, mathlib v4.36.0).

Страница не обновлялась новым `lake build`. «Нет `sorry`» значит, что `sorry`
и `admit` не встречаются в `SpatialIntel/**/*.lean`. Утверждение про аксиомы —
блок `#print axioms` в конце `MainTheorem.lean`. Комментарий там ждёт
подмножество `{propext, Classical.choice, Quot.sound}`. Для этой правки команда
заново не запускалась.

## Сформулировано (в исходниках нет sorry)

| Файл | Теоремы | Зачем |
| --- | --- | --- |
| `Warmup.lean` | `strictLower_nilpotent`, `nil_geom_inv`, `erase_expand`, `erase_nonexpansive_symm`, контрпримеры ℚ | Нильпотентность строго нижнетреугольного множителя. Границы erase. |
| `StateBounds.lean` | `state_bound` (T1.3) | Граница state по запросу при `ρ < 1` |
| `Chunk.lean` | определения WY-формы | Уравнения, которым следует эталон Rust |
| `ChunkEquiv.lean` | `chunk_grouping` (T2.A), `wy_chunk_state_len1` / `len2`, **`wy_chunk_state` (любой C)**, `wy_chunk_outs_len1`, **`wy_chunk_outs` (T2.C, любой C)**, **`chunked_eq_recurrent` (T2.MAIN)**, **`chunked_outs_eq_recurrent`** | Chunked-форма равна рекуррентной спецификации, по состоянию и по выходам |
| `ChunkAppend.lean` | леммы дописывания, блочная форма `T`, `chunkTransition_append_singleton` | Шаг, на котором держится индукция |
| `ChunkOuts.lean` | `wy_chunk_outs_len2` | Проверка `C = 2` мимо индукции |
| `Loop.lean` | `loop_bound`, `loop_bound_one`, `loop_causal`, `loopIter_causal` | Спецификация цикла. Это не доказательство, что цикл помогает рассуждению. |
| `DCA.lean` | `dca_init_identity` | Init-веса воспроизводят последний слой |
| `MainTheorem.lean` | `gdn2_main_spec`, `gdn2_forward_spec`, `gdn2_rollout_spec`, `gdn2_dca_spec`, реэкспорты и `#print axioms` | Агрегатор |
| `SolveTril.lean` | `blockSolve_eq_chunkT` и блочная форма | Блочная обратная подстановка равна `chunkT` |
| `CE.lean` | тождества cross-entropy и маски | Защита `0 · (−inf) = 0` и chunked CE |
| `Recompute.lean` | `surrogate_grad_eq`, `recompute_eq_grad`, `recompute_eq_grad_needs_deriv` | Сегментный рекомпьют совпадает с дифференциалом, если два forward — одна производная |
| `FpBounds.lean` | `solve_bound`, `solve_bound_of_nrm_le` | Границы решения в `SubmultNorm` |
| `SmoothClamp.lean` | `softplus_*`, `softClamp_*`, `opNorm_chunkT_le` и соседние границы | Гладкий clamp. Связка с `chunk_size · \|decay_min\| ≤ 80` — набор лемм, не одна именованная теорема (ниже). |

## Константа T1.1

`erase_expand` доказывает `‖x − (x·u) k‖ ≤ (1 + ‖k‖ ‖u‖) ‖x‖`.

Старая константа плана `√(1+‖k‖²‖u‖²)` неверна. Контрпример
`erase_sqrt_constant_counterexample` лежит в `Warmup.lean`. `state_bound`
использует `1 + ‖k‖‖u‖` (`Real.exp s.g * (1 + l2 s.k * l2 s.u)`). Эталон Rust —
`si_core::math::decay::erase_expand_bound`.

## Не упаковано в одну теорему

Открытого `sorry` нет. Этих утверждений просто нет как одной теоремы:

1. Жёсткий clamp (`g ≡ decay_min`) отдельной теоремой в `SmoothClamp`.
2. Одна теорема, которая ведёт `chunk_size · |decay_min| ≤ 80` к `|σ| ≤ 80` и
   к `e^{±σ} ≤ e^{80} < f32::MAX`. Куски, названные в разработке:
   `cumDecay_abs_le`, `inv_exp_cumDecay_le`, `chunkN_opNorm_le`.

`ChunkEquiv.wy_chunk_outs` для общего `C` сформулирована (индукция через
`chunkOuts_append_singleton`). `si-kernels/src/plan.rs` всё ещё говорит, что
общий случай только численный. Строка отстаёт от файла Lean. Реестр Rust в
правке документов не менялся.

`chunked_outs_eq_recurrent` поднимает тождество выходов на весь прогон.
`gdn2_main_spec` его включает (`GDN2Spec.outs_eq_spec` в структуре агрегатора).

## Что это значит для дерева Rust

Исходники утверждают: при любой длине чанка chunked-переход состояния и
chunked-выходы совпадают с рекуррентной спецификацией; состояние остаётся
ограниченным, **если** выполнена гипотеза сжатия; леммы цикла и тождество DCA
при init — как сформулировано. Они не утверждают, что обученная модель хорошо
рассуждает.

Числовые проверки, которые называет разработка: `scripts/chunk_outs_sanity.py`
(файл есть; здесь не запускался) и
`si-core/tests/chunked_eq_recurrent.rs` (`chunk_outs_equal_per_step_readouts`,
в теле теста `C = 1..=6`). CLI-ворота — `si verify-math`.
