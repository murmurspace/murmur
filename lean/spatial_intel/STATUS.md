# STATUS — формальная верификация (Lean 4, декабрь 2026)

Проект: `lean/spatial_intel` (Lean v4.36.0, mathlib v4.36.0).
Аудит аксиом: все главные теоремы зависят только от `propext`, `Classical.choice`, `Quot.sound`.

## Доказано (без sorry)

| Файл | Теоремы | Что сертифицирует |
|---|---|---|
| `Warmup.lean` | `strictLower_nilpotent`, `nil_geom_inv`, `erase_expand`, `erase_nonexpansive_symm` + ℚ-контрпримеры | алгебра нильпотентности UT-преобразования, оценки erase-оператора |
| `StateBounds.lean` | `state_bound` (T1.3) | ограниченность state при ρ<1 (query-wise индукция) |
| `Chunk.lean` | определения WY-формы | уравнения канонизированы (NumPy-референс зелёный) |
| `ChunkEquiv.lean` | `chunk_grouping` (T2.A), `wy_chunk_state_len1/len2` (M1/M2), **`wy_chunk_state` (общий C)**, **`chunked_eq_recurrent` (T2.MAIN)** | chunked ≡ recurrent: главный результат |
| `ChunkAppend.lean` | `sum_append_split`, блочные леммы, `one_add_chunkN'_mul_blockB`, **`chunkTM_append_singleton`** (`T' = [[T,0],[−aT,1]]`), `chunkW_inc/incLast`, `chunkU_inc/incLast`, **`chunkTransition_append_singleton`** | закон добавления шага; блочная форма T |
| `ChunkOuts.lean` | `ChunkOuts.wy_chunk_outs_len2` (C=2) | эквивалентность выходов при C=2 |
| `Loop.lean` | `loop_bound`, `loop_bound_one`, `loop_causal`, `loopIter_causal` | спецификация Recurrent Loop |
| `DCA.lean` | `dca_init_identity` | DCA при init = identity |
| `MainTheorem.lean` | `gdn2_main_spec`, `gdn2_forward_spec`, `gdn2_rollout_spec`, `gdn2_dca_spec` | агрегатор + audit |

## Остаётся открытым (1 sorry)

- `ChunkEquiv.wy_chunk_outs` — общий случай C для intra-chunk выходов
  (`o_j = e^{σ_j}(Sᵀq + Σ_{i≤j}(k̃_i·q)(U_i − W_i S))`), C=1 и C=2 доказаны.

**Не влияет на главную теорему:** `chunked_eq_recurrent` (состояния) доказана для
произвольного C и не зависит от этого `sorry`.

## Что это значит для Rust-порта

Сертифицировано: chunked-переход состояния эквивалентен рекуррентной спецификации
для чанка любого размера; state не расходится при гипотезе сжатия; Loop и DCA
ведут себя как заявлено. Выходной путь (`o = Q Sᵀ + (QKᵀ⊙M)(U − W S)`) проверен
на C=1,2 и численно (NumPy) для C=4/8.
