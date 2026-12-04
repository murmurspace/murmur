# ADR-0006: minimum warmup of 1000 steps for looped models

**Status:** accepted · **Date:** 2026-12-04 · **Deciders:** project owner
**Russian mirror:** [0006-warmup-min-1000-loop.ru.md](0006-warmup-min-1000-loop.ru.md)

## Context

The recurrent loop (R iterations over core layers) with early training
instability can collapse through its exit gate; short warmups showed collapse
behavior in early experiments (see `docs/nan-decisions.md`).

## Decision

Looped model configs **must use `warmup_steps ≥ 1000`**. `si-train` rejects a
config when the loop is enabled and `warmup_steps < MIN_LOOP_WARMUP` (`1000`
in `si-train/src/error.rs`, checked in `trainer.rs`). The fresh1/fresh2
scripts set 1000. Claims that those runs showed no loop collapse are the
unverified run record in `docs/reproducibility.md`, not a log in git.

## Consequences

- Pros: the trainer refuses a short warmup when the loop is on. A previous
  note said fresh1/fresh2 had no collapse exits (0 skipped, 0 alarms). That
  observation is not a file under `runs/`.
- Cons: slightly longer ramp at the start of each run.
- Follow-up: if a future architecture removes the exit gate, relax via new ADR.
