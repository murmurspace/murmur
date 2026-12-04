# spatial_intel — исходники Lean 4 для тождеств ядра

**Версия:** v1.2 · **Дата:** 2026-12-04 · **Статус:** раскладка того, что есть в дереве
**Это перевод** [README.md](README.md) от 2026-12-04. При расхождении верить
английской версии.
**План:** [../../LEAN_PLAN.ru.md](../../LEAN_PLAN.ru.md) · **Список теорем:**
[STATUS.ru.md](STATUS.ru.md)

Тождества — про ядро GDN-2, спецификацию цикла, случай init у DCA,
cross-entropy и рекомпьют. Это не сертификат качества рассуждения.

## Сборка

```bash
cd lean/spatial_intel
lake exe cache get
lake build
```

Пины: `lean-toolchain` (`leanprover/lean4:v4.36.0`), mathlib v4.36.0 в
`lakefile.toml`. Эта правка документов сборку не запускала.

Проверки NumPy есть и здесь не запускались:

```bash
python3 scripts/gdn2_sanity.py
python3 scripts/chunk_outs_sanity.py
python3 scripts/ce_sanity.py
python3 scripts/solve_tril_sanity.py
```

## Раскладка

Файлы слоёв, которые называл исходный план:

- `SpatialIntel/DeltaRule.lean` — `Step`, erase, `gdn2Step`, рекуррентный скан, `readOut`
- `SpatialIntel/Warmup.lean` — нильпотентность, `erase_expand` (константа `1 + ‖k‖‖u‖`), симметричный случай, контрпример с квадратным корнем
- `SpatialIntel/StateBounds.lean` — `state_bound`
- `SpatialIntel/Chunk.lean` — определения chunked WY
- `SpatialIntel/ChunkEquiv.lean` — `chunked_eq_recurrent`, `wy_chunk_outs`
- `SpatialIntel/Loop.lean` — `loop_bound`, `loop_causal`
- `SpatialIntel/DCA.lean` — `dca_init_identity`
- `SpatialIntel/MainTheorem.lean` — агрегатор и `#print axioms`

В дереве также: `Basic.lean`, `ChunkAppend.lean`, `ChunkOuts.lean`,
`SolveTril.lean`, `CE.lean`, `Recompute.lean`, `FpBounds.lean`,
`SmoothClamp.lean`.

Поиск по этим файлам не находит `sorry` и `admit`. Это поиск по тексту, не
пересборка.
