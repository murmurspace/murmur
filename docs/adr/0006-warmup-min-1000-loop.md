# ADR-0006: minimum warmup of 1000 steps for looped models

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner

## Context

The recurrent loop (R iterations over core layers) with early training
instability can collapse through its exit gate; short warmups showed collapse
behavior in early experiments (see `docs/nan-decisions.md`).

## Decision

Looped model configs **must use `warmup_steps ≥ 1000`**; the loop model code
rejects configs below 1000 (hard invariant, not a warning). fresh1/fresh2 both
use 1000.

## Consequences

- Pros: no observed loop-collapse exits in fresh1/fresh2 (0 skipped, 0 alarms).
- Cons: slightly longer ramp at the start of each run.
- Follow-up: if a future architecture removes the exit gate, relax via new ADR.
