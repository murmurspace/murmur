# ADR-0004: decontamination blacklist and NC/ND data policy

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner
**Russian mirror:** [0004-decontamination-and-nc-nd-policy.ru.md](0004-decontamination-and-nc-nd-policy.ru.md)

## Context

Eval benchmarks (GSM8K, MATH, AIME, MATH-500, GSM1k, OlympiadBench, …) must not
leak into training; some strong datasets carry NC/ND licenses that forbid
redistribution and commercial/training reuse.

## Decision

1. **Blacklist (eval-only):** GSM8K, MATH, AIME, MATH-500, GSM1k, OlympiadBench
   and similar benchmark sets are used **only for evaluation**, never in the
   training corpus, and are never stored on disk next to the corpus.
2. **NC/ND sources** (e.g. MathSpatial, InternSpatial, SPACE, MathPile,
   Scratchapixel, parts of stackv2_edu) are **research/eval-only**: not in the
   training corpus, not redistributed, not committed.
3. The registry of what is used where, with SPDX licenses, lives in
   `docs/datasets.md` and is the single source of truth.

## Consequences

- Pros: clean eval numbers, license compliance, no contaminated checkpoints.
- Cons: some of the largest datasets are unavailable for training; mitigated by
  permissive sources (NuminaMath-CoT Apache-2.0, OpenMathInstruct-2 CC-BY-4.0,
  FineMath/OpenWebMath ODC-BY) plus our own verifiable mathgen/spatialgen.
- Follow-up: any new data source must be added to `docs/datasets.md` with
  license + intended use before download.
