<!-- markdownlint-disable MD041 -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme-banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/readme-banner-light.png">
  <img alt="Murmur Labs: depth from iteration, not from parameters." src="assets/readme-banner-dark.png" width="100%">
</picture>

<p align="center">
  <a href="https://orkrs.github.io/murmur-site-preview/">site preview</a> ·
  <a href="https://github.com/murmurspace">GitHub</a>
</p>

Murmur Labs is a research stack for a small language model aimed at space,
mathematics, and geometry. The tagline on the banner, "Depth from iteration,
not from parameters.", is a hypothesis: architectural mechanisms, rather than
parameter count, are what move spatial reasoning in a small model.
Looping-beats-scaling is that hypothesis. Ablations A–I have a harness and no
committed results, so it is not a measured result.

Lean 4 proves kernel identities over the reals (no `sorry` in those sources).
That is not a proof that looping improves reasoning. Rust checks the same
identities numerically. Neither certifies a trained checkpoint or a benchmark
score.

The main repository, [murmurspace/murmur](https://github.com/murmurspace/murmur),
is private.
