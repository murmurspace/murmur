# ADR-0003: training corpora are English-only

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner
**Russian mirror:** [0003-english-only-training-data.ru.md](0003-english-only-training-data.ru.md)

## Context

The model targets spatial/math reasoning benchmarks and web-3D documentation,
which are predominantly English. Multilingual data (e.g. FineWeb2-HQ
rus_Cyrl) was available but excluded.

## Decision

All training data is **English only; no Cyrillic** in corpora, tokenizer
training text, or generated synthetic data. Russian is used only in internal
documentation (ru mirrors of docs), never in training text.

## Consequences

- Pros: smaller, cleaner tokenizer (BPE 16384) and corpus; matches eval
  benchmarks; avoids script-mixing artifacts.
- Cons: the model will not serve Russian-language users well (out of scope for
  the research question).
- Follow-up: revisit only via a new ADR if the project scope changes.
