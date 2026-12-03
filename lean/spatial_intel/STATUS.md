# STATUS — формальная верификация (Lean 4, декабрь 2026)

Проект: `lean/spatial_intel` (Lean v4.36.0, mathlib v4.36.0).
Аудит аксиом: все главные теоремы зависят только от `propext`, `Classical.choice`, `Quot.sound`.

## Доказано (без sorry)

| Файл | Теоремы | Что сертифицирует |
|---|---|---|
| `Warmup.lean` | `strictLower_nilpotent`, `nil_geom_inv`, `erase_expand`, `erase_nonexpansive_symm` + ℚ-контрпримеры | алгебра нильпотентности UT-преобразования, оценки erase-оператора |
| `StateBounds.lean` | `state_bound` (T1.3) | ограниченность state при ρ<1 (query-wise индукция) |
| `Chunk.lean` | определения WY-формы | уравнения канонизированы (NumPy-референс зелёный) |
| `ChunkEquiv.lean` | `chunk_grouping` (T2.A), `wy_chunk_state_len1/len2` (M1/M2), **`wy_chunk_state` (общий C)**, `wy_chunk_outs_len1` (M1), **`wy_chunk_outs` (T2.C, общий C)**, **`chunked_eq_recurrent` (T2.MAIN)**, **`chunked_outs_eq_recurrent` (T2.C для прогона)** | chunked ≡ recurrent: главный результат (и по состояниям, и по выходам) |
| `ChunkAppend.lean` | `sum_append_split`, блочные леммы, `one_add_chunkN'_mul_blockB`, **`chunkTM_append_singleton`** (`T' = [[T,0],[−aT,1]]`), `chunkW_inc/incLast`, `chunkU_inc/incLast`, **`chunkM_incLast`** (`M'_n = wv − e^g•(u ᵥ* S')`), **`chunkTransition_append_singleton`** | закон добавления шага (для state и для строки `M`); блочная форма T |
| `ChunkOuts.lean` | `ChunkOuts.wy_chunk_outs_len2` (C=2) | независимая (без индукции) проверка выходов при C=2 |
| `Loop.lean` | `loop_bound`, `loop_bound_one`, `loop_causal`, `loopIter_causal` | спецификация Recurrent Loop |
| `DCA.lean` | `dca_init_identity` | DCA при init = identity |
| `MainTheorem.lean` | `gdn2_main_spec`, `gdn2_forward_spec`, `gdn2_rollout_spec`, `gdn2_dca_spec` | агрегатор + audit |
| `SolveTril.lean` (840 строк) | `blockSolve_eq_chunkT` и блочная форма | прямое решение треугольной системы блоками эквивалентно `chunkT` — обоснование fused-ядра |
| `CE.lean` (856 строк) | свойства cross-entropy и маскирования | обоснование защиты `0·(−inf) = 0` и chunked-CE |
| `Recompute.lean` (346 строк) | эквивалентность рекомпьюта прямому проходу | обоснование `Recompute::{None, EveryIteration, LoopOnly}` |
| `FpBounds.lean` (199 строк) | `solve_bound`, `solve_bound_of_nrm_le` | границы решения в терминах `SubmultNorm` — то, на что опирается оценка усиления |
| `SmoothClamp.lean` (537 строк) | `softplus_*`, `softClamp_*`, `opNorm_chunkT_le`, `solve_bound_of_nrm`, `l9_opNorm` | smooth-clamp decay (D1) и **обобщение L9** на гладкое ограничение; связка с инвариантом `chunk_size·\|decay_min\| ≤ 80` — кирпичи `cumDecay_abs_le`, `inv_exp_cumDecay_le`, `chunkN_opNorm_le`, отдельной теоремой НЕ оформлена |

## Остаётся открытым

Незакрытых `sorry` нет, но остались НЕ сформулированные утверждения (это не дырки
в доказанном, а отсутствующие теоремы):

1. `SmoothClamp`: предельный случай жёсткого clamp (`g ≡ decay_min`) как отдельная
   теорема не оформлен.
2. `SmoothClamp`: связка `chunk_size·|decay_min| ≤ 80 ⟹ |σ| ≤ 80 ⟹ e^{±σ} ≤ e^{80} < f32::MAX`
   не собрана в одну теорему — кирпичи на месте (`cumDecay_abs_le`,
   `inv_exp_cumDecay_le`, `chunkN_opNorm_le`).

Проверка на `sorry`: `grep -rn sorry SpatialIntel/` пуст,
`#print axioms` для всех теорем — подмножество `{propext, Classical.choice, Quot.sound}`).

Бывший последним пунктом `ChunkEquiv.wy_chunk_outs` (общий случай C для intra-chunk
выходов, `o_j = e^{σ_j}(Sᵀq + Σ_{i≤j}(k̃_i·q)(U_i − W_i S))`) доказан индукцией по
чанку через закон добавления шага для выходов `chunkOuts_append_singleton`
(его ядро — `chunkOut_incLast` и `chunkM_incLast`), и поднят на весь прогон как
`chunked_outs_eq_recurrent`. T2.C входит в агрегатор `gdn2_main_spec`
(`GDN2Spec.outs_eq_spec`).

## Что это значит для Rust-порта

Сертифицировано: chunked-переход состояния **и** chunked-выходы эквивалентны
рекуррентной спецификации для чанка любого размера; state не расходится при гипотезе
сжатия; Loop и DCA ведут себя как заявлено. Выходной путь
(`o = Q Sᵀ + (QKᵀ⊙M)(U − W S)`) сертифицирован формально для произвольного C,
численно — `scripts/chunk_outs_sanity.py` (C = 1..6 и прогон из чанков C = 2,3,4)
и Rust-тестом `si-core::tests::chunked_eq_recurrent::chunk_outs_equal_per_step_readouts`
(C = 1..=6, `chunk_outs_equiv`).
