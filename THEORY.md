# THEORY NOTES — теоретическая основа SPATIAL INTELLIGENCE (v1.1, декабрь 2026)

Сводка исследований субагентов: rust-ml-survey, lean-formal, papers-impl, research-gdn2-kernels, research-loop-recipes, research-dca-code, research-spatial-data, research-lean-ml.

---

## 1. Rust-стек (основная платформа)

**Рекомендуемый стек:**
- **Обучение + кастомные ядра:** Burn 0.20 + CubeCL (CUDA/Wgpu бэкенды). Кастомные слои — через `backend_extension` / CubeCL `#[cube]`; backward для кастомных ядер — **вручную** (есть туториал Fusion + ручной backward).
- **Инференс / генерация / rollout:** candle или mistral.rs v0.9.1 (загрузка SigLIP-2 чекпоинтов, safetensors, quant).
- **Данные:** HF `tokenizers`, `safetensors`, `arrow`/`parquet`, `polars`, **liboxen** (версионирование датасетов), **Lance** (columnar ML-формат), **rerun** (визуализация 3D/depth сцен).
- **Оркестрация:** tokio + reqwest. **Blender glue:** pyo3.
- **Ручная работа (нет в Rust):** GRPO-цикл, distributed training (за пределами одной GPU), fused CUDA-ядра для наших слоёв.
- **Есть референс-порт:** `swfsql/burn-deltanet` (DeltaNet/GDN-2 на Burn, CubeCL-ветка) — отправная точка; production delta-rule ядер на Rust/CubeCL пока нет.

## 2. Что будем реализовывать в коде (из первоисточников)

### GDN-2 (arXiv:2605.22791, NeurIPS 2026; код NVlabs/GatedDeltaNet-2 + fla-org/fla)
Рекурренция: `S_t = (I − k_t(b_t⊙k_t)ᵀ)·Diag(exp(g_t))·S_{t−1} + k_t(w_t⊙v_t)ᵀ`
- channel-wise erase gate `b` (key axis), write gate `w` (value axis), decay `g = −exp(A_log)·softplus(f_proj(x)+dt_bias)` в fp32.
- L2-norm q,k в ядре; short conv k=4 (SiLU) на q,k,v; chunk=64, sub-chunk=16.
- **Train (chunked WY):** KKT `A=β·K·Kᵀ⊙exp2(g_i−g_j)` → triangular solve `T=(I+tril(−A,−1))⁻¹` блоками 16×16 (recursive doubling) → `W=T·K, U=T·V` → inter-chunk scan `S += (U − W·Sᵀ)ᵀK` → output `O = Q·Sᵀ + (QKᵀ⊙M)(U−W·Sᵀ)`.
- **Decode (fused recurrent):** `h *= exp(g); v' = w⊙v − (b⊙k)ᵀh; h += k·v'ᵀ; o = hᵀq` — fp32, per-token.
- **Стабильность:** beta_guard (проекция erase-gate на non-expansive set, r2 = n·ν − a² ≥ 0), симметричный erase + decay-regulated residual write (Stable GDN-2, arXiv:2611.34051).
- Референсы ядер: `fla/ops/gated_delta_rule/`, `fla/ops/gdn2/`, `fla/ops/common/` (chunk_delta_h, chunk_scaled_dot_kkt, solve_tril), `NVlabs/GatedDeltaNet-2/lit_gpt/gdn2_ops/chunk_gdn2.py`.

### DCA (arXiv:2502.06785; кода Google нет, есть lucidrains/deep-cross-attention)
- GRN-v3: `w̄_t = 1·ReLU(w_tᵀG_t)`, `g_t = (G_t ⊙ (b_t + w̄_t))·1`; init b=1, w=0 → тождественна ResNet на старте (ретрофит-совместимость).
- Три GRN над стеком выходов слоёв → Q/K/V depth-wise causal cross-attention; k-DCA (first/last k слоёв, k=2).
- На нашу модель (d=512, L=24, T=2K): overhead ~0.5% FLOPs, ~0.3–0.6% параметров, память стека ~10.5 МБ при k=2.

### Recurrent Loop (arXiv:2610.00673 OrbitLM + 2609.36636 + 2611.35712 + 2611.29704)
- Оптимум **R=4** итерации; прирост после 3–4 почти нулевой. Для расписания 1/2/4/6: **не включать R=1** (гейты схлопываются) — лучше {2,3,4} или фиксированные значения.
- **LR warmup 1000 шагов обязателен** + KL/entropy reg exit-gate β=0.15 — иначе collapse exit-gate (LM loss этого не покажет; мониторить exit-дистрибуцию).
- Pre-norm + learnable RMSNorm после каждого шага; bf16 compute + fp32 градиенты; activation checkpointing (не TBPTB); full BPTT.
- Timestep conditioning: Loop/Branch gating (скалярные) или AdaLN; time grid перескалируется на инференсе. History-state injection (lag-1 difference) улучшает extrapolation.
- Экстраполяция по глубине на инференсе работает для reasoning (не для memorization). KV-cache sharing между итерациями ~−50% памяти. Self-speculative decoding до 1.65×.
- Код: `github.com/ai-forever/OrbitLM`.

### Мультимодальность
- SigLIP-2 замороженный ViT + 2-слойный MLP projector (GELU) — достаточно.
- Qwen3.5 гибрид 3:1: `full_attention_interval=4`, GDN-1-стиль слой с `torch_chunk_gated_delta_rule` / `torch_recurrent_gated_delta_rule`.

## 3. Синтетический датасет и eval

- **Генерация:** BlenderProc (EEVEE Next ~0.76 с/кадр, один pass → RGB+depth+normals+instance seg+6D pose → HDF5/BOP/COCO), batch `blender -b -P`, docker-очереди чанками по 1000, seed-параметризация. 10K–50K сцен ≈ 1 GPU-неделя; 100K+ — ферма. Kubric — для video. Лицензия BlenderProc GPL-3.0 (учесть).
- **Хранение/отладка:** Lance / Oxen (верzionирование), rerun (.rrd) для просмотра сцен с depth/seg.
- **Бенчмарки:** VSR (65 отношений), CLEVR+CoGenT, CLEVRER, CLEVR-ER, VSI-Bench, OmniSpatial, MMSI-Bench, MindCube, SpatialEval hub + свой synthetic eval с program-based GT.
- **Eval harness:** lmms-eval / lm-evaluation-harness, кастомные task-папки, accuracy per category.

## 4. Lean 4 — формальная модель архитектуры

- Установлено локально: **Lean v4.36.0** через elan (`~/.elan/bin`), lake в комплекте.
- Mathlib покрывает матрицы/нормы/билинейные формы; scan (`List.scanl` + ассоциативность) — база для теоремы chunk ≡ recurrent. ML-специфики (delta rule, SSM) в Mathlib нет — определяем сами.
- Прецеденты 2026: **TorchLean** (arXiv:2602.22631, lean-dojo/TorchLean — своя модель как слой поверх их IR), lean-stat-learning-theory.
- AI-пруверы: Leanstral (Mistral), DeepSeek-Prover-V2, Goedel-Prover-V2; hammers: Sledgehammer+Z3, LeanHammer; MCP: lean-lsp-mcp, lean-beam-mcp, leansearch.net.
- **План формализации:** (1) scan-лемма → теорема **chunk ≡ recurrent** для (gated) delta rule — пока никем не доказана, наш шанс; (2) bounded state `‖S_t‖ ≤ C` при non-expansive erase; (3) спецификация нашего слоя (causality, bound на state); (4) опц. регистрация в TorchLean. Не в Lean: FLOPs, float32-устойчивость (→ Z3/sympy).

## 5. Бюджеты (перепроверено)

- Локально 4060 Ti 8GB: 10–60M параметров влезают с checkpointing; 30M×20M токенов ≈ 2–3 дня.
- vast.ai $3.51: RTX 3090 по $0.09/ч (~35–39 ч) или RTX 4090 по $0.27/ч (~12–13 ч) — влезает один прогон прототипа.
- Бесплатно: Kaggle 2×T4 ~30 GPU-часов/нед (лучший вариант), Colab free T4 с непубличной квотой.
