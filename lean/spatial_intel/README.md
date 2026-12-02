# spatial_intel — Lean 4 формализация математики SPATIAL INTELLIGENCE

План: `../LEAN_PLAN.md` (v1.2, после ревью планнера GLM 5.3).

## Быстрый старт

```bash
elan default stable                 # leanprover/lean4:v4.36.0
lake update                         # mathlib запинен на v4.36.0 в lakefile.toml
lake exe cache get                  # prebuilt .olean Mathlib (~минуты)
lake build                          # сборка
python3 scripts/gdn2_sanity.py      # NumPy-проверка recurrent ≡ chunked (до доказательств!)
```

## Структура

- `SpatialIntel/DeltaRule.lean` — Layer 0: замороженные определения (Step, erase, gdn2Step, recurrent, readOut)
- `SpatialIntel/Warmup.lean` — Layer 0.5: нильпотентность, векторные леммы erase, ℚ-примеры
- `SpatialIntel/StateBounds.lean` — Layer 1: T1.1–T1.3 (query-wise границы state)
- `SpatialIntel/Chunk.lean` — Layer 2a: chunked WY-форма
- `SpatialIntel/ChunkEquiv.lean` — Layer 2b: T2.MAIN chunked_eq_recurrent
- `SpatialIntel/Loop.lean` — Layer 3: loop_bound, loop_causal
- `SpatialIntel/DCA.lean` — Layer 4: dca_init_identity
- `SpatialIntel/MainTheorem.lean` — агрегатор + axiom audit

## Дисциплина

- Уравнения 1:1 из `fla/ops/gdn2/` и `NVlabs/GatedDeltaNet-2` (chunk_gdn2.py).
- Каждое уравнение — ℚ-пример (C=2, d=2) + NumPy-harness до доказательства.
- Никаких `sorry` в main-теоремах к концу; `#print axioms` — только propext/Classical.choice/Quot.sound.
