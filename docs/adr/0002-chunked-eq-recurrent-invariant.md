# ADR-0002: chunked ≡ recurrent is an invariant, divergence is a bug

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner
**Russian mirror:** [0002-chunked-eq-recurrent-invariant.ru.md](0002-chunked-eq-recurrent-invariant.ru.md)

## Context

GDN-2 has two execution forms: chunked WY (used in training, parallel over a
chunk) and recurrent scan (used at decode). If they diverge, train/serve
behavior silently differs.

## Decision

Chunked WY and recurrent decode are **required to be numerically equal** for any
chunk size, in both state and outputs. This is proven in Lean 4
(`ChunkEquiv.chunked_eq_recurrent`, T2.MAIN; plus `wy_chunk_state`,
`wy_chunk_outs`, `chunked_outs_eq_recurrent`) and enforced at runtime by
`si verify-math` against the `si-core` f64 reference. Any measured divergence
beyond tolerance is treated as a **bug**, not as noise.

## Consequences

- Pros: train/serve equivalence is a theorem + a regression gate, not a hope;
  enables chunked training with recurrent decoding.
- Cons: restricts kernel optimizations that change reduction order beyond the
  stated tolerance (`--tol`).
- Follow-up, as written when this ADR was accepted: add a KV-cache decode
  path (E9) under the same invariant. As of 2026-12-04, `si generate` defaults
  to incremental decode (`LoopCore::forward_decode` in `si-model`).
  `LoopConfig::share_kv_cache` is set on presets and still unread. Agreement
  of that decode path with a full forward is the numeric test
  `si-model/tests/decode_equivalence.rs` (tolerance stated in the test header),
  not a Lean theorem.
