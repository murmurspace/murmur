# spatial_intel — Lean 4 sources for the kernel identities

**Version:** v1.2 · **Date:** 2026-12-04 · **Status:** layout of what is in the tree
**Russian mirror:** [README.ru.md](README.ru.md)
**Plan:** [../../LEAN_PLAN.md](../../LEAN_PLAN.md) · **Theorem list:** [STATUS.md](STATUS.md)

The identities are about the GDN-2 kernel, the loop specification, the DCA
init case, cross-entropy, and recompute. They are not a certificate of
reasoning quality.

## Build

```bash
cd lean/spatial_intel
lake exe cache get
lake build
```

Pins: `lean-toolchain` (`leanprover/lean4:v4.36.0`), mathlib v4.36.0 in
`lakefile.toml`. This documentation pass did not run the build.

NumPy checks, present and not re-run here:

```bash
python3 scripts/gdn2_sanity.py
python3 scripts/chunk_outs_sanity.py
python3 scripts/ce_sanity.py
python3 scripts/solve_tril_sanity.py
```

## Layout

Layer files named by the original plan:

- `SpatialIntel/DeltaRule.lean` — `Step`, erase, `gdn2Step`, recurrent scan, `readOut`
- `SpatialIntel/Warmup.lean` — nilpotency, `erase_expand` (constant `1 + ‖k‖‖u‖`), symmetric non-expansion, the square-root counterexample
- `SpatialIntel/StateBounds.lean` — `state_bound`
- `SpatialIntel/Chunk.lean` — chunked WY definitions
- `SpatialIntel/ChunkEquiv.lean` — `chunked_eq_recurrent`, `wy_chunk_outs`
- `SpatialIntel/Loop.lean` — `loop_bound`, `loop_causal`
- `SpatialIntel/DCA.lean` — `dca_init_identity`
- `SpatialIntel/MainTheorem.lean` — aggregator and `#print axioms`

Also in the tree: `Basic.lean`, `ChunkAppend.lean`, `ChunkOuts.lean`,
`SolveTril.lean`, `CE.lean`, `Recompute.lean`, `FpBounds.lean`,
`SmoothClamp.lean`.

A search of these files finds no `sorry` and no `admit`. That is a text
search, not a rebuild.
