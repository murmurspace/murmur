# SPATIAL INTELLIGENCE — research specification v1.2

**Version:** v1.2 · **Date:** 2026-12-04 · **Status:** specification, annotated against the code
**Russian mirror:** [SPEC.ru.md](SPEC.ru.md)
**Code map:** [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md)

v1.1 (1 December 2026) was the fact-checked research spec. v1.2 does not delete
any planned item. Each item that asks for software or an experiment now carries
a status marker. The markers are defined in the status document. Literature
entries are sources, not implementation claims.

| Marker | Meaning |
| --- | --- |
| **[Implemented]** | Present in the tree and matches this item |
| **[Implemented differently]** | Present, but not in the form this text originally required |
| **[Partial]** | A real subset is in the tree |
| **[Not implemented (planned)]** | Still a goal. Left in the spec on purpose |

Hypotheses stay marked **[HYPOTHESIS]**. They are not promoted to facts because
code exists.

## 1. Concept and goals

The project goal is a multimodal language model (text and visual input) that
can deal with space, mathematics, and geometry. The research question: do
architectural mechanisms, rather than parameter count, improve spatial
reasoning in a small model?

**[Partial]** A text model, a vision tower shaped like SigLIP-2, and a training
loop exist (`rust/crates/si-model`, `si-train`, `si-cli`). No committed run
shows spatial-reasoning quality. Visual training is not wired into `si train`.

Areas the project is aiming at:

- **Spatial understanding** — relations, orientation, scene geometry.
  **[Not implemented (planned)]** as a measured capability.
- **Mathematics** — symbolic derivations, proofs, calculation.
  **[Partial]** `si-data` mathgen generates verifiable problems. A general
  proof engine is not in the tree.
- **Visual understanding** — objects, attributes, relations in images.
  **[Partial]** Tower and adapter code only (`si-model/src/vision/mod.rs`).
- **Engineering understanding** — mechanics, diagrams, drawings.
  **[Not implemented (planned)].**

**Second goal: a Rust ecosystem.** The pipeline (model, training, data,
synthetic generation, validation, benchmark, RL orchestration) is to be Rust.
Python is allowed only as glue for external tools (for example Blender), not
as the implementation language.

**[Partial]** The workspace is Rust (`rust/Cargo.toml`, seven crates). Blender
is launched as a process and fed a generated Python script
(`si-data/src/blender/mod.rs`, `BlenderRunner`). There is no `pyo3` dependency.
SymPy is not invoked.

**[Not implemented (planned)]** Long-term direction: 3D, Blender at dataset
scale, CAD. The Blender-side code is a start, not that dataset.

## 2. Hypothesis

**[HYPOTHESIS]** The combination

**Gated Delta Network 2 (GDN-2) + DeepCrossAttention (DCA) + Recurrent Loop +
History State / Loop Conditioning + multimodal alignment**

improves spatial reasoning in a small model more than scaling parameters alone.
Section 2 is a hypothesis, not an established result. Each mechanism is assumed
to have a measurable contribution (section 11). Interactions may be nonlinear.

**[Not implemented (planned)]** The experiment that would test this (ablations
A–I, spatial benchmarks) has not been run in this repository.

## 3. Architectural basis

### 3.1 Gated Delta Network 2 (GDN-2)

Sources, kept distinct:

- Gated Delta Networks, ICLR 2025, arXiv:2412.06464.
- Stable GDN-2, arXiv:2611.34051.
- GatedDeltaNet-2 (NVIDIA, Hatamizadeh, Choi, Kautz), NeurIPS 2026,
  arXiv:2605.22791. Decoupled gates: channel-wise erase `b_t` and write `w_t`.
  This is not the ICLR paper.

**[Implemented]** The layer in `si-model/src/nn/gdn2/` has channel-wise erase,
a write gate, per-token decay, a short convolution of kernel 4, optional L2
normalisation of q and k, a chunked WY training path, and a recurrent step.
Presets set `chunk_size = 64`, `sub_chunk = 16`, `decay_min = -0.5`,
`decay_max = 0`, `state_f32 = true`, `beta_guard = true`
(`ModelConfig::prototype`, `ModelConfig::research` in `si-core/src/config.rs`).

**[Implemented]** Chunked form ≡ recurrent form, as a Lean identity over ℝ
(`ChunkEquiv.chunked_eq_recurrent`, `chunked_outs_eq_recurrent`) and as an f64
check (`si verify-math`, `si-core/tests/chunked_eq_recurrent.rs`). Float
training is not that proof.

**[Implemented differently]** T1.1. The growth bound that Lean proves is
`1 + ‖k‖ ‖u‖`, not `√(1+‖k‖²‖u‖²)`. See section 6 of [LEAN_PLAN.md](LEAN_PLAN.md)
and `Warmup.erase_expand`.

**[Partial]** CUDA `#[cube]` kernels cover `recurrent_step`, `chunk_kkt`,
`solve_tril`, and `chunk_state_step` only. `chunk_wu` and `chunk_out` are SIMT
and f64 references, not `#[cube]` kernels. The default training graph does not
call `si-kernels` (`si-model` features `fused` and `fused-kernels` are off).

### 3.2 DeepCrossAttention (DCA)

Two sources, not to be mixed:

- ICML paper arXiv:2502.06785 (PMLR v267/heddes25a): "up to 3x faster",
  "0.2% params".
- Google Research blog (23 November 2026): "up to 5x fewer training steps",
  PPL < 14 on LM1B / 30 layers versus 42 for the baseline.

**[Implemented]** `si-model/src/nn/dca.rs`, enabled on the research preset
(every layer, first/last k = 2). Init identity is `DCA.dca_init_identity` and
verify-math row T4.1. The prototype preset leaves DCA **off**.

**[Not implemented (planned)]** The speed and PPL figures above are citations.
This repository does not contain a measurement of them.

### 3.3 Recurrent loop

Cyclic iterations at 1/2/4/6 steps, as a research question. Related looped-LM
work: arXiv:2610.00673 and arXiv:2609.36636. For arXiv:2611.35712, cite the
version: v1 is titled "Looped Transformers: When Does Recurrence Pay Off?"; v2
changed the title.

**[Implemented differently]** `LoopCore` (`si-model/src/nn/loop_core.rs`)
re-executes the middle blocks `R` times. On the research preset `R` is chosen
from `{2,3,4}` during training (`n_iter_train = 4`, core layers `[4, 8)`).
`LoopConfig::validate` rejects `n_iter_train < 2`.

Each iteration runs the GDN (or attention) blocks again. `forward_train` starts
the GDN scan from a **zero** state (`chunkwise::forward(..., state: None)`).
The recurrent state is **not** written from iteration `r−1` into iteration `r`.
The hidden sequence, the lag-1 history mix, and the DCA history **are**
carried. On decode, state is stored per `(iteration, block)` and updated across
tokens (`forward_decode`). Detail and file references:
[docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

**[Not implemented (planned)]** A result that says which of 1/2/4/6 wins on
spatial tasks. The code refuses `R = 1` when the loop is enabled, which
matches the theory note that `R = 1` collapses gates, and it does not by
itself answer the research question.

### 3.4 History state

State kept across loop iterations.

**[Implemented]** `HistoryStateMode::LagOneDifference` on both presets
(`LoopCore::history_mix`).

**[HYPOTHESIS]** That this helps spatial reasoning. Not measured here.

### 3.5 Loop conditioning

**[Implemented]** AdaLN on the research preset (`LoopCore::modulation`), plus
`Additive` and `None`. Exit-gate entropy weight is 0.15 when the loop is on
(`exit_entropy_beta`, applied in `si-train` via `exit_entropy_weight`).

**[Not implemented (planned)]** `share_kv_cache` is a field set to `true` and
read by nothing (`si-model/src/state.rs` explains why a shared KV cache would
change the logits).

**[HYPOTHESIS]** Conditioning as a heuristic. Comparison with a fixed iteration
count and with learned halting is section 11, and that comparison is not done.
The trainer does use a fixed schedule (`iter_choices`), not a halting decision
that stops the forward.

### 3.6 Visual encoder: frozen SigLIP-2 plus an adapter

- SigLIP 2: blog 21 February 2025, arXiv:2502.14786.

**[Partial]** `VisionAdapter` / `Siglip2Tower` in `si-model/src/vision/mod.rs`.
Research config names `google/siglip2-base-patch16-512`, image 512, patch 16,
hidden 768, 12 layers, pixel-shuffle 2, projector hidden 1024, `freeze_encoder`,
prefix tokens. The tower's forward `detach`s. Nothing in the tree downloads or
loads those published weights. `si train` does not read images.
`night_config.rs` forces `vision: None` for the text runs that `fresh1.sh` and
`fresh2.sh` configure.

## 4. Configurations A–I for ablations

**[Not implemented (planned)]** A set of configurations meant to isolate GDN-2,
DCA, the recurrent loop, history state, loop conditioning, multimodal
alignment, and their interactions. The factorial design is section 11. This
file does not list nine concrete configs, and the tree has no ablation runner
and no ablation results. `si-eval` only mentions that comparisons of
configurations A–I need a reproducible eval.

## 5. Reference models and comparison protocol

- **Qwen3.5-0.8B**: hybrid **3:1** — three Gated DeltaNet linear-attention
  layers per full-attention layer (`full_attention_interval = 4`, 24 layers in
  that model); context **262 144** tokens; class `Qwen3_5ForConditionalGeneration`
  with a **12-layer vision tower**.
- **SmolVLM2-500M**: repository name
  **HuggingFaceTB/SmolVLM2-500M-Video-Instruct**; about **1.8 GB** GPU RAM;
  license **Apache-2.0**.

Protocol: zero-shot / task-adaptation / matched-compute / matched-data.

**[Not implemented (planned)]** No comparison run is in the repository. The
**local** hybrid ratio is implemented: `full_attention_interval = 4` on both
presets (`ModelConfig::is_full_attention`). Local context is 1024 (prototype)
or 2048 (research), not 262 144.

## 6. Mathematical background

Vectors, trigonometry, linear algebra, geometry and solid geometry, 3D and
computer graphics, physics.

**[HYPOTHESIS]** Covering this background is necessary for spatial reasoning.
Sufficiency is supposed to be checked by ablations.

**[Partial]** mathgen covers a programmed subset (`si-data/src/mathgen/`).
The ablation check is not done.

## 7. Data

These catalogue facts are part of the spec. They are not claims that the files
sit in git. `data/` is gitignored except `data/README.md`. The working registry
is [docs/datasets.md](docs/datasets.md).

### 7.1 Text corpora

- **FineWeb-2**: about 5 billion documents, more than 3 trillion words.
- **FineWeb-Edu**: about 1.3 trillion tokens.
- **OpenWebMath**: 6.3 million documents / 14.7 billion tokens (arXiv:2310.06786).

**[Partial]** The registry names OpenWebMath and a FineWeb-Edu sample as the
intended contents of `data/corpus` and `data/corpus-fresh2`. Those directories
are not in the tree, so "in the corpus" cannot be checked from git. FineWeb-2
as a whole is not what the registry says was used.

### 7.2 Mathematical datasets

- 300–500K mathematical problems (a corpus to be collected).
  **[Partial]** mathgen can emit problems; `fresh1.sh` defaults `MATHGEN` to
  350000. Whether a run of that size was completed is not visible in git.
- **MathSpatial**: MathSpatial-Corpus = **8 000** problems, MathSpatial-Bench =
  **2 000**, 26K diagrams; license **CC BY-NC-SA 4.0**; Findings of EMNLP 2026
  (aclanthology.org/2026.findings-emnlp.1292, arXiv:2602.11635).
  **[Not implemented (planned)]** as training or eval data in this tree.
- **SolidGeo**: 3 113 problems, NeurIPS 2025 (Datasets and Benchmarks),
  Hugging Face `SolidGeo/SolidGeo`. **[Not implemented (planned)]** here.

### 7.3 Visual datasets

- **COCO Captions**: about 1.03 million captions. **Visual Genome**: 108K
  images, about 35 objects / 26 attributes / 21 relations per image (working
  subset 30–60K).
- **CLEVR**: **100K images** (70k train / 15k val / 15k test), about 1 million
  questions (853k unique), license **CC BY 4.0**, CVPR 2017 (arXiv:1612.06890).
- **VSR**: 65 spatial-relation types (TACL 2023, arXiv:2205.00363).
- **AI2D**: about 4.8–5K diagrams, more than 15K questions.
- **MathVista**: 6 141 examples, 31 sources.
- **MechVQA**: ICML 2026, arXiv:2605.30794; public **13 515 QA / 3 371 images**.

**[Not implemented (planned)]** as downloaded corpora. Names, licenses, and
intended use are tabulated in `docs/datasets.md`. `si-eval` knows the seven
benchmark names and will not invent a score if the JSONL is missing.

## 8. Synthetic Blender dataset

Pilot 10K scenes, then 50K, then 150K. Ground truth: coordinates, camera,
depth, masks. Headless `blender -b -P`, wrappers in the spirit of BlenderProc.

**[Partial]** `si gen-data` and `si-data/src/blender/` build a scene manifest,
emit a Python script, can run `blender -b -P`, and can validate EXR masks
against the analytic raster. The 10K–150K scale and any `scenes-pilot`
directory are not in git.

## 9. Parameters and budgets

- Prototype: 10–20M parameters. Main model: 30–60M. Context 1–2K tokens.
- Token budgets: 20–50M / 100–200M / 300M+.
- **[FACT, constraint]** Under a Chinchilla-style reading, a 30–60M model wants
  on the order of **600M–1.2B** tokens. On one card that is months (section
  13). A 300M+ token budget on 8 GB or on free quotas is **not realistic** as
  a plan.

**[Implemented]** `ModelConfig::prototype` (d_model 256, 8 layers, context
1024, vision off, loop off, DCA off) and `ModelConfig::research` (d_model 512,
9 layers, context 2048, loop on, DCA on, vision config on). The test
`research_preset_is_in_30_60m_budget` asserts that `estimate_params` of
`research()` lies in 30–60M **trainable** parameters, with the frozen tower
excluded by `ParamSummary::trainable`. The comment on `research()` says about
58M trainable **including the visual adapter**, and about 144M with the frozen
tower. This documentation pass did not execute that function. Text runs set
`vision: None`, so they are smaller than that comment. Weight tying: the LM
head is the embedding (`forward_logits_with_exit`); `estimate_params` sets
`head = 0`.

The token-budget bullets remain planning numbers. They are not counts of
tokens stored in this repository.

## 10. Training stages (0–5)

0. Architecture. **[Partial]** The modules in section 3 exist. Ablation
   configs do not.
1. Text and mathematics. **[Partial]** `si prepare-data` and `si train`.
   Artifacts are not committed.
2. Visual alignment. **[Not implemented (planned)]** No image input on
   `si train`.
3. Spatial training. **[Not implemented (planned)].**
4. SFT. **[Partial]** `si train` is a supervised loop (`si-train/src/trainer.rs`)
   with AdamW, warmup, cosine or the configured schedule, grad clip,
   checkpointing, and recompute. It is not a separate binary from stage 1.
5. RL / GRPO with verifiable rewards. **[Partial]** Library
   `si-train/src/grpo.rs` (`GrpoTrainer`). **[Not implemented (planned)]** as a
   CLI, and as a SymPy verifier. The trait `SymbolicVerifier` has no in-repo
   process. mathgen verifies its own problems without SymPy.

- **GRPO**: Shao et al. 2024 (arXiv:2402.03300); used in DeepSeek-R1 for RLVR.
- **Verifier**: a SymPy-style verifier is the usual tool (HF Math-Verify,
  DeepSeek-R1). **[Not implemented (planned)]** in this tree, aside from the
  trait and mathgen's own checker.

Reward design in the library: correctness, units, and constraints, not length
for its own sake (`grpo.rs` reward types). That matches the intent of this
section. It is not a completed RL run.

## 11. Ablations

- Individual contribution of each mechanism (configurations A–I).
- Interactions.
- Fractional factorial design.
- Control: matched tokens and matched compute.

**[Not implemented (planned)]** Entire section. `si eval` can score a
checkpoint on local JSONL; it does not define or run the factorial design.

## 12. Benchmarks

- Language, mathematics, visual understanding.
- Spatial: **CLEVR / VSR / MathSpatial / SolidGeo / MathVista / MechVQA / AI2D**.
- Efficiency (TFLOPS, MFU, latency) and reliability (calibration, paraphrase
  robustness).

**[Partial]** Metadata and a greedy harness for those seven names
(`si-eval/src/harness.rs` `REGISTRY`). Metrics code includes accuracy-style
matching and an ECE helper (`si-eval/src/metrics.rs`). **[Not implemented
(planned)]** downloaded items, scores, TFLOPS/MFU logs, and paraphrase tests.
`si bench` can measure a training step; its output is not stored in git.

## 13. Infrastructure

### 13.1 Stack

- **Rust-first.** The spec text said **Burn 0.18/0.19**, CUDA through
  **CubeCL**.
  **[Implemented differently]** `rust/Cargo.toml` pins **Burn 0.22.1** and
  **CubeCL 0.11** (lockfile: cubecl 0.11.4). ADR-0001 and
  `rust/docs/burn-0.22-migration-plan.md` are the project's record of that
  choice. **(inferred)** the 0.18/0.19 and THEORY's 0.20 lines were written
  before the migration and were not updated.
- Custom layers. **[Implemented differently]** The model is Burn modules.
  Backward for the segment path is the recompute surrogate in `model.rs`,
  with Lean `Recompute.lean`, not a hand-written CUDA backward for every op.
- **[FACT, warning]** CubeCL is alpha and the API moves: **pin it**. The pin
  is the workspace dependency. This warning still applies.
- Three ways to ship custom CUDA from Rust were listed: `cudarc` + `nvrtc`,
  CubeCL → PTX, FFI to a `.so`. **[Implemented]** the path actually used is
  CubeCL `#[cube]` in `si-kernels`, and only for four kernels. The other two
  routes are not dependencies.
- Gradient checkpointing and checkpoint/resume are mandatory.
  **[Implemented]** as code (`Recompute` policies, `CheckpointManager`).

### 13.2 Hardware and quotas

Planning notes, not measurements stored here:

- **RTX 4060 Ti 8 GB** (local): with gradient checkpointing, **10–60M**
  parameters fit (the spec's 16 bytes/parameter rule of thumb); about 67 TFLOPS
  bf16; expected **MFU about 20–35%**; the limit is speed, so sequence and
  batch stay small.
- **Colab free**: T4/L4/P100 at random, 12 h sessions, about 90 min idle timeout.
- **Kaggle**: about 30 GPU-hours/week, T4×2, sessions about 12 h.
- **Lightning**: free tier is CPU-only; GPU is paid.

**[Not implemented (planned)]** as logged MFU or quota runs in this repository.
`bf16` exists as a train-config flag; `night_config.rs` sets `bf16: false`.

### 13.3 Wall-time sketch (one RTX 4060 Ti, about 17 effective TFLOPS)

| Model × tokens | Rough duration |
| --- | --- |
| 30M × 20M tokens | about 2–3 days |
| 50M × 50M tokens | about 10–12 days |
| 60M × 200M tokens | about 1.5–2 months |
| 60M × 300M+ tokens | about 2–3+ months on one card |

**Conclusion, unchanged:** 300M+ tokens on 8 GB and free quotas is **not
realistic**. VRAM with checkpointing is not the blocker; time is. A
Chinchilla-scale budget for 30–60M (600M–1.2B tokens) on one card is months.

These rows are planning arithmetic from v1.1. They are not timings recovered
from `runs/`.

## 14. Expected results

1. **[Not implemented (planned)]** A measured contribution of each mechanism
   (GDN-2, DCA, recurrent loop, history state, loop conditioning, alignment)
   on spatial benchmarks.
2. **[Not implemented (planned)]** Comparison with Qwen3.5-0.8B and
   SmolVLM2-500M under matched compute and matched data.
3. **[HYPOTHESIS]** Mechanisms beat the same budget spent on scale.
4. **[Partial]** A Blender pipeline with ground truth. Scale 10K → 150K is
   not in git.
5. **[Partial]** GRPO library with a reward interface. No end-to-end RL run
   and no SymPy process.
6. **[Not implemented (planned)]** Ablation data for the fractional factorial.
7. **[Not implemented (planned)]** Stored MFU and latency on an RTX 4060 Ti.
   `si bench` is the tool. Comments in `chunkwise.rs` and defaults in the run
   scripts quote older local tok/s figures; they are not artifacts.
8. **[Not implemented (planned)]** Negative results where the hypothesis fails.
   No such table is in the tree.
9. **[Implemented]** A checkpoint/resume code path (`si-train`). A published,
   byte-for-byte reproducible run is not in git.
10. **[Partial]** An open specification and configs-in-code (`ModelConfig`
    presets, `night_config`). The dataset itself is not in git. NC/ND sources
    are not to be redistributed ([docs/datasets.md](docs/datasets.md),
    ADR-0004).

## 15. Literature (sources, not results)

1. Gated Delta Networks, ICLR 2025 — arXiv:2412.06464.
2. Stable GDN-2 — arXiv:2611.34051.
3. GatedDeltaNet-2 (Hatamizadeh, Choi, Kautz, NVIDIA), NeurIPS 2026 —
   arXiv:2605.22791.
4. DeepCrossAttention, ICML — arXiv:2502.06785 (PMLR v267/heddes25a).
5. Google Research blog on DCA (23 November 2026).
6. Looped Transformers — arXiv:2611.35712 (cite v1 for the title "Looped
   Transformers: When Does Recurrence Pay Off?"; v2 retitled).
7. Looped-LM — arXiv:2610.00673.
8. Looped-LM — arXiv:2609.36636.
9. SigLIP 2 — blog 21 February 2025, arXiv:2502.14786.
10. CLEVR, CVPR 2017 — arXiv:1612.06890.
11. VSR, TACL 2023 — arXiv:2205.00363.
12. MathSpatial, Findings of EMNLP 2026 — arXiv:2602.11635.
13. MechVQA, ICML 2026 — arXiv:2605.30794.
14. SolidGeo, NeurIPS 2025 D&B.
15. MathVista (6 141 examples, 31 sources).
16. OpenWebMath — arXiv:2310.06786.
17. GRPO (Shao et al. 2024) — arXiv:2402.03300.
18. FineWeb-2 / FineWeb-Edu.
19. Visual Genome; COCO Captions; AI2D.
20. SmolVLM2-500M-Video-Instruct — HuggingFaceTB/SmolVLM2-500M-Video-Instruct
    (Apache-2.0).
21. Qwen3.5-0.8B (`Qwen3_5ForConditionalGeneration`).

## 16. Open questions

These stay open. Code does not close them.

1. What is the individual gain of GatedDeltaNet-2 (arXiv:2605.22791) over the
   ICLR 2025 GDN on CLEVR and VSR? **Not measured.**
2. Do the ICML DCA figures and the Google Research blog figures describe the
   same effect, and which one matters at 30–60M? **Not measured.**
3. At which loop count in {1, 2, 4, 6} is there a gain on spatial tasks?
   **Not measured.** The enabled loop rejects `R < 2`.
4. Is a 3:1 hybrid enough at context 1–2K, or is full attention needed more
   often? The preset uses interval 4. **Not compared.**
5. Does history state or loop conditioning pay for itself at 100–200M tokens
   on one 4060 Ti? **Not measured.**
6. Can 8 GB reach a Chinchilla-scale token count, or is 100–200M the honest
   target? **Unanswered.** Section 13.3 still says the larger target is months.
7. Is SymPy (HF Math-Verify) or another checker more stable for GRPO on
   MathSpatial-Bench and MathVista? **No SymPy checker is linked in.**
8. Does a Blender set of 10K–150K scenes transfer to MechVQA? **No such set
   is in git.**
9. How do dataset licenses (CLEVR CC BY 4.0, MathSpatial CC BY-NC-SA 4.0) sit
   with an open release? Policy text is ADR-0004 and `docs/datasets.md`. The
   legal outcome of a future release is still a question.
10. With CubeCL's unstable API, is `cudarc`+`nvrtc` or a `.so` FFI safer for
    some kernels? **The code uses CubeCL for four kernels and Burn tensors for
    the training path.** The question is still open for the missing
    `chunk_wu` / `chunk_out` kernels.

**Closing line, unchanged as a principle:** architecture and data matter more
than scale, and only inside a token and hardware budget that has been looked
at soberly (section 13.3). The tree does not yet contain the experiments that
would show the principle holding or failing.
