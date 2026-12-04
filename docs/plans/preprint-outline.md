# План технического препринта — проект «murmur»

**Дата:** 2026-12-04. **Статус:** v1, outline. **Цель:** технический препринт (arXiv, cs.LG) про архитектуру + формальную сертификацию + первые результаты, с инженерным приложением.
**Связанные доки:** `cto-checklist-v1.md` (фаза P2), `repo-restructure-plan.md` (куда кладём `papers/`), `docs-style-guide.md` (как цитировать).

---

## 1. Рабочие варианты названия (выбрать одно)

1. **«Murmur: Certified Chunked≡Recurrent GDN-2 and Recurrent Loops in a 58M Spatial-Reasoning LM»**
2. «Small Model, Certified Kernels: Formal Verification of Chunked-Recurrent Equivalence for Gated Delta Networks, with Applications to Spatial Reasoning»
3. «Architecture over Scale at 58M Parameters: GDN-2 + DCA + Recurrent Loop with Lean 4–Proven Equivalence and Bounded State»

Рекомендация: вариант 1 (бренд + что сделано + масштаб, где ясно, что вклад не в scale).

** elevator pitch (для abstract):** Мы строим маленькую (58M) текстовую LM, whose linear-attention core (GDN-2) мы доказали в Lean 4: chunked WY-форма (train) тождественна рекуррентной (decode) при любом размере чанка; state ограничен при явной гипотезе сжатия; loop причинный и растёт геометрически; DCA при init — тождество. Поверх этого — recurrent loop (R=4) и DCA. На 66M токенов (fresh1) модель достигает val ppl 12.64 без NaN; даём абляции, eval, инженерные детали (solve-режимы, TF32, recompute), и план до 1.75B × 35B с vision и RLVR.

---

## 2. Структура статьи (IMRAD + engineering appendix)

### Abstract (~250 слов)
- Контекст: small LMs и spatial reasoning; цена scale vs архитектура.
- Что сделано: архитектура (GDN-2 chunked+recurrent, loop R, DCA, hybrid 3:1 full attention), формальная сертификация в Lean 4 (список теорем), инженерный стек на Rust/Burn/CubeCL, прогоны fresh1/fresh2.
- Результаты: ppl 12.64 на 66M токенов, 0 NaN, verify-math OK=12; абляции (когда будут); эквивалентность decode/train.
- Вклад: (а) формально доказанная эквивалентность и границы для нашей GDN-2-реализации; (б) инженерный пайплайн «спецификация в Lean → f64-эталон → Burn/CubeCL → numeric gate»; (в) открытый код/доки/чекпоинты.

### 1. Introduction
- Проблема: spatial reasoning у малых моделей; ст nayим на масштаб vs механизмы (мотивация из SPEC §2 — гипотеза явно помечена).
- Наши шаги: (1) сертифицируем математику ядра (Lean), (2) собираем модель 58M, (3) учим на текст+синтетика (fresh1/fresh2), (4) абляции и eval, (5) роадмап vision+RLVR+1.75B.
- Contributions (нумерованный список, 3–4 пункта, каждый проверяемый: теорема/таблица/репо).

### 2. Related work
- Linear attention / SSM: DeltaNet/GDN (arXiv:2412.06464, ICLR 2025), Stable GDN-2 (arXiv:2611.34051), GatedDeltaNet-2 NVIDIA (arXiv:2605.22791, NeurIPS 2026, decoupled gates — **не путать с ICLR-работой**, SPEC §3.1).
- Depth-wise cross attention: DCA ICML (arXiv:2502.06785) vs Google Research blog — **два разных источника, цитировать раздельно** (SPEC §3.2).
- Recurrent/looped transformers: arXiv:2610.00673, arXiv:2609.36636, arXiv:2611.35712 (**цитировать v1**, заголовок «Looped Transformers: When Does Recurrence Pay Off?»), OrbitLM; наши отличия: loop поверх гибридного стека, R=4, warmup≥1000, history state.
- Small VLMs / spatial benchmarks: Qwen3.5-0.8B (3:1 hybrid), SmolVLM2-500M; CLEVR, VSR, MathVista, MathSpatial (eval only), SolidGeo, MechVQA.
- Formal verification of ML: TorchLean (arXiv:2602.22631), lean-dojo, AI-provers; наш вклад: chunked≡recurrent для (gated) delta rule — «пока никем не доказан» (LEAN_PLAN §4), plus state bounds, loop causality, DCA identity, recompute/CE gradient identities.
- Rust ML stacks: Burn + CubeCL (почему Rust-first — SPEC §1, вторая цель проекта).

### 3. Architecture (метод)
```
текст → Embedding → pre-блоки → recurrent core ×R → post-блоки → RMSNorm → lm_head
image → SigLIP-2 (frozen) → pixel-shuffle 2×2 → MLP projector ─┘ (vision stage)
```
- 3.1 GDN-2: рекурренция `S_t = (I − k_t(b_t⊙k_t)ᵀ)·Diag(e^{g_t})·S_{t−1} + k_t(w_t⊙v_t)ᵀ`, chunked WY (train) vs recurrent decode; chunk=64, sub-chunk=16, blочный solve 16×16 (`SolveMode::Blocked`); soft-clamp decay; state f32; beta_guard.
- 3.2 Recurrent loop: R итераций средних блоков, AdaLN conditioning, history state (lag-1), warmup≥1000 (почему — collapse exit-gate), экстраполяция R на инференсе.
- 3.3 DCA: depth-wise cross-attention по стеку выходов слоёв, GRN-v3, init = identity (теорема T4.1).
- 3.4 Hybrid full attention: каждый `full_attention_interval`-й слой (3:1 как Qwen3.5-0.8B), GQA+RoPE.
- 3.5 Vision: SigLIP-2 frozen + projector (256 image tokens), разморозка последних 4 слоёв на vision-стадии (план v4).
- 3.6 Конфиги: prototype (10–20M), research (58M: d_model 512, L=9, …), цель 1.75B (d2048/L32). Таблица параметров (`estimate_params`).

### 4. Formal guarantees (Lean 4)
- Таблица теорем: T1.1 erase_expand, T1.2 erase_nonexpansive (симметричный), T1.3 state_bound (ρ<1), T2.A/B/C + **T2.MAIN chunked_eq_recurrent**, T3.1 loop_bound, T3.2 loop_causal, T4.1 dca_init_identity, L1 surrogate_grad_eq/recompute_eq_grad, L2–L5 lse/ce identities, K1 solve_tril + inv_grad + solve_bound (из MainTheorem).
- Методология: statement freeze → ℚ/NumPy sanity (scripts/gdn2_sanity.py, tol 1e-12) → доказательство (индукции M1–M4) → axiom audit (`#print axioms` ⊆ {propext, Classical.choice, Quot.sound}), 0 sorry, CI.
- Что это даёт инженерно: инвариант «chunked и recurrent обязаны совпадать — расхождение = баг»; `si verify-math` как исполняемая сверка с f64-эталоном (OK=12 FAIL=0 SKIP=2).
- Ограничения формализации: fp32-округление — вне Lean (инженерный контракт + tolerance в `si-kernels/src/plan.rs`), FLOPs/MFU — вне, GRPO — вне.

### 5. Data
- Состав и пропорции (v4/v3): web-edu, web-math, math CoT (Numina/OMI-2 gated), spatial text QA (Surprise3D MIT, Text2Space, SPaRC), mathgen/spatialgen (наш генератор, верифицируемый), web3d docs, классика/энциклопедия; английский only.
- Decontamination: GSM8K/MATH/AIME/MATH-500/… — только eval, никогда в train; NC/ND — research only, не в корпус (таблица лицензий в `docs/datasets.md`).
- fresh1: 66M токенов (corpus + mathgen 350K seed 2031); fresh2: +16.5M (новые данные, seed 4242, lr 1e-4, init-from fresh1).
- Синтетика Blender: 10K→150K сцен, ground truth (координаты, камера, depth, masks), headless `blender -b -P`.

### 6. Experiments
- 6.0 Setup: железо (RTX 4060 Ti 8GB, ~2300 tok/s, MFU ~20–35%), Burn 0.22.1 + CubeCL 0.11.4, bf16 compute + f32 state/grads, gradient checkpointing, seq 512, micro-batch 4, warmup 1000, AdamW.
- 6.1 Основные результаты: таблица fresh1 (32 378 шагов, 66M токенов, val ppl 12.64, 0 NaN), fresh2 (8 085 шагов, ppl 36.5 на своём val — объяснить, почему ppl выше: другой val-сплит/новые данные, это ок), train loss curve, tok/s, MFU, память (пик 1298 MiB из 8188 на bench solve).
- 6.2 Верификация: `si verify-math` OK=12 FAIL=0 SKIP=2 (SKIP — нет `#[cube]`-ядер для chunk_wu/chunk_out); `cargo test` 365 passed; `lake build` 18 282 jobs, 0 sorry; decode≡chunked numeric test.
- 6.3 Абляции ( **обязательны до публикации**, см. §4): loop R∈{1,2,3,4,6}, DCA on/off, history state on/off, full_attention_interval∈{4,8}, GDN-2 vs full-attention-only baseline (matched params), solve-режимы (Blocked vs row-wise: 1842 vs 908 tok/s, rel(T) 6e-8).
- 6.4 Scaling: кривая 58M → (опционально 150–300M) → 1.75B на фиксированном датасете, Chinchilla-fit (цель 1.75B × 35B); если 1.75B не успеем — экстраполяция + честное «limitation».
- 6.5 Eval-бенчи (когда появится vision / text eval): GSM8K, MATH (eval only!), HellaSwag, ARC-easy, Surprise3D/GSU (spatial text), затем CLEVR/VSR/MathVista testmini/MechVQA test для vision-стадии. Метрики: accuracy + exact-match verifier.
- 6.6 Инференс: latency tok/s (сейчас полный forward ≈165 мс/токен — честно сказать, KV-cache decode пока не подключён, это limitation + roadmap), throughput train.

### 7. Results
- Таблицы: основные метрики, абляции (Δppl/Δacc vs baseline), scaling curve, verify-math, perf (tok/s, MiB). Все числа — из `papers/results/*.json`, figs строятся скриптом.

### 8. Limitations (честно)
- Модель 58M, инференс без KV-cache (полный forward), vision-веса ещё не загружены (архитектура зафиксирована), eval на публичных spatial-бенчах — впереди, RLVR не запущен, 1.75B — план, не факт. ppl fresh2 выше fresh1 — объяснить (другой val). TF32 усиливает ошибку solve — mitigations (блочный solve, f32 state). CubeCL alpha API.

### 9. Roadmap
- fresh3 (58M × 120M), vision alignment (CLEVR/COCO/VG/Blender), glue 2M image+text QA, RLVR/GRPO (arXiv:2402.03300) с нашим верификатором, 1.75B × 35B на 8×H100 (~$2.5–6.6K, v4), DDP, KV-cache decode, LoRA/разморозка encoder если нужно.

### 10. Conclusion
- Архитектура + сертификация важнее масштаба в пределах реального бюджета; открыли код, Lean, чекпоинты; приглашаем к репликации.

### Appendix (engineering)
- A. Гиперпараметры полная таблица (из `runs/<run>/config.json`).
- B. Lean: соответствие теорем ↔ Rust-модули (таблица из rust/README §2), как запустить (`lake build`, axiom audit), scope formalization (что вне Lean и почему).
- C. Ядра и solve: chunked WY шаги, SolveMode::Blocked vs row, замеры (1842/908/246 tok/s, ‖T‖, NaN история — см. nan-findings), SubChunkScale не подключён.
- D. Численная стабильность: soft-clamp decay, DECAY_SIGMA_LIMIT (chunk·|decay_min|≤80), state f32, beta_guard, warmup≥1000 (exit-gate collapse), watchdog non-finite grads.
- E. Данные: sha256 в meta.json, сплиты по сценам/seed (no leakage), license table.
- F. Воспроизводимость: toolchains (rust 1.100, lean v4.36.0 + mathlib v4.36.0), lock-файлы, seeds, `papers/reproduce.sh`, окружение (devcontainer/Dockerfile), железо и стоимость.
- G. Лицензии: код Apache-2.0, доки CC-BY-4.0, веса (HF) — указать, данные — по источникам (таблица), NC не редистрибутим.

---

## 3. arXiv

- **Primary:** `cs.LG`. **Secondary:** `cs.AI`, `cs.CL`; для формальной части можно добавить `cs.LO` (или `math.OC` — обсудить; main theorem — algebra over CommRing, ближе к cs.LO).
- Abstract ≤ 1920 символов, без Markdown-математики (arXiv не рендерит $...$ в abstract — plain text).
- Ancillary: `papers/` (LaTeX source) + ссылка на GitHub и HF. ar5iv/HTML check перед submit.
- **Версионирование цитат:** для arXiv-статьей с менявшимся title указывать версию (пример из SPEC: arXiv:2611.35712 v1).

---

## 4. Эксперименты, которые НАДО поставить до публикации (приоритеты)

| # | Эксперимент | Зачем | Бюджет | P |
|---|---|---|---|---|
| E1 | **Ablation loop R** ∈ {1,2,3,4,6} (train с разным R, matched tokens) | обосновать R=4 (looped-LM говорит optimum 3–4) | 5 × ~15 ч на 4060 Ti | P0 для статьи |
| E2 | **DCA on/off** (+ history state on/off) | вклад DCA/history | 2 × 15 ч | P0 |
| E3 | **GDN-2 vs full-attention-only** (matched params, matched data) | «архитектура vs масштаб» в чистом виде | 1 × 15 ч | P0 |
| E4 | **full_attention_interval** ∈ {4, 8, ∞} | обосновать гибрид 3:1 | 2 × 15 ч | P1 |
| E5 | **Solve-режимы**: Blocked vs row vs f64-row | перф/стабильность (уже замерено: 1842/908/246 tok/s) — формализовать в таблицу | 1 ч (есть данные) | P0 (почти готово) |
| E6 | **Scaling curve** 58M → 150M → (300M) на фикс. датасете, fit Chinchilla; цель 1.75B × 35B — если успеем к публикации | показать, куда движемся | облако $141–375 за intermediate | P1 (limitation если не успели) |
| E7 | **Text eval**: GSM8K, MATH, HellaSwag, ARC-e, Surprise3D-test/GSU (все eval-only, decontaminated) | сравнение с small LM SOTA (Qwen3.5-0.8B matched-compute) | инференс, часы | P0 |
| E8 | **Vision eval** (после vision-стадии): CLEVR, VSR, MathVista testmini, MechVQA test | главное обещание проекта — spatial | после stage 2–3 | P1 (во второй версии статьи или как update) |
| E9 | **KV-cache decode equivalence**: chunked train path vs recurrent decode с KV — numeric test + latency | закрыть limitation «165 мс/токен» | инженерия, 2–3 дн | P1 |
| E10 | **verify-math как regression**: добавить в статью как часть Results (OK=12) + таблица что покрыто | «сертификация» — фича | готово | P0 |
| E11 | **NaN-история**: задокументировать, что было (TF32 solve, decay без clamp), как починили (nan-findings/nan-decisions) — appendix D | честность + инженерная ценность | готово (доки есть) | P0 |
| E12 | **RLVR pilot**: GRPO на mathgen (20K prompts × 8 rollouts, 50 iter) — proof-of-concept | roadmap → result | 8×H100 10–26 ч ($106–283) | P2 (v2 статьи) |

Правило: в первую версию статьи идут E1–E3, E5, E7, E10–E11 (всё, что можно на одной 4060 Ti + eval). E6/E8/E12 — либо как results, либо как roadmap с цифрами из планов.

---

## 5. Репликация (что приложить)

- Репо: tag, соответствующий статье (указать commit hash в статье).
- `papers/reproduce.sh`: build → verify-math → малый eval (например, 1K задач mathgen + 500 примеров eval-бенча) → сверка чисел с таблицей статьи в пределах tolerance.
- `runs/*/config.json` + `meta.json` (sha256 данных) для fresh1/fresh2/fresh3.
- HF: чекпоинты + model card + dataset card (только permissive).
- Environment: `rust-toolchain.toml`, `lean-toolchain`, `lake-manifest.json`, `Cargo.lock`, Dockerfile/devcontainer, GPU модель.

## 6. Таймлайн

| Неделя | Что |
|---|---|
| 1–2 | E5, E10, E11 (доки/замеры готовы) + свежие E7 (text eval на fresh2 чекпоинте) |
| 2–4 | E1–E4 (абляции, ~15 ч каждая на локальной карте, ночи) |
| 4–6 | E6 intermediate scaling (облако, если бюджет) + нап Gestalt статьи, figs/tables |
| 6–8 | Внутреннее ревью, правки, LaTeX, arXiv submit |
| Параллельно | vision stage (E8) и RLVR (E12) — попадут в v2 или отдельную статью |
