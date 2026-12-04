---
name: Experiment result
about: Training/eval run, ablation, benchmark — share numbers
title: "exp: "
labels: experiment
---

## Setup

- Config: `runs/<name>/config.json` (or attach) — model preset, lr, warmup, seq, batch
- Data: corpus id + seed + sha256 from `meta.json` (see docs/datasets.md)
- Hardware / backend: e.g. RTX 4060 Ti 8GB, cuda build
- Commit hash:
- Seed(s):

## Metrics

| Metric | Value |
| --- | --- |
| steps / tokens | |
| train loss (last) | |
| best val ppl | |
| skipped / nonfinite steps | |
| tok/s, MFU | |
| peak memory | |

## Comparison

<!-- Baseline run and delta. Ablations: what was toggled (R, DCA, history, full_attention_interval, solve mode). -->

## Artifacts

<!-- Where logs/summary.json live. Checkpoints are NOT attached to issues (gitignored); link HF release if published. -->
