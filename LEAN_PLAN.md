# LEAN PLAN v1.2 — формализация математики SPATIAL INTELLIGENCE (post-review GLM 5.3)

Вердикт планнера по исходному плану: **REVISE** → ниже итоговый план со всеми правками.
Цель: до порта на Rust/CubeCL доказать в Lean 4 (v4.36.0 + Mathlib v4.36.0):
1. chunked WY-форма GDN-2 эквивалентна рекуррентной (валидация train-ядра),
2. ограниченность state при явных гипотезах устойчивости,
3. спецификацию Loop (R=4) и DCA (identity at init).

## 0. Замороженные конвенции (Layer 0)

- State: `S : Matrix dK dV ℝ`, ориентация из decode-ядра: `h += k·v'ᵀ; o = hᵀq`.
- Decay `g_t` — **скаляр на токен/голову** (доказательство: маска `exp2(g_i−g_j)` в KKT имеет смысл только при скалярном g). Следствие: `Diag(exp(g_t)) = e^{g_t} • I`.
- Ground truth = **рекуррентная форма** (спецификация), chunked = реализация; доказываем «реализация = спецификация».
- Erase канальный: `u_t = b_t ⊙ k_t`. **Наивная лемма «β‖k‖²≤1 ⇒ non-expansive» ОТМЕНЕНА** (контрпример: k=(1/√2,1/√2), b=(2,0) ⇒ ‖I−kuᵀ‖₂=√2>1). Устойчивость — через гипотезу сжатия ρ<1 (T1.3) + симметричный случай (T1.2) + beta_guard из Stable GDN-2.
- Поле ℝ; chunk-теоремы над CommRing где возможно. Chunk = `List Step`, C : ℕ.
- **Не в Lean:** sub-chunk recursive doubling 16×16 как модель железа (входит как
  алгебраическое тождество L6), FLOPs/MFU, fp32-округление IEEE-754, GRPO.
- **Границы формализации расширены (v1.3, согласовано с `rust/docs/perf-plan.md` §5).**
  В скоуп добавлены три вещи, без которых нельзя сертифицировать перф-правки:
  (а) **backward** — адъюнкты операций формулируются как `HasFDerivAt`/`fderiv`
  утверждения (а не как ручные формулы «на доверии»), т.е. градиент — это производная,
  а «суррогатный backward» и recompute доказываются как равенство дифференциалов;
  (б) **loss/CE** — тождества `lse` и градиент CE; (в) **fp-порядок** — как
  спецификационный контракт, а не как модель арифметики: фиксируем порядок вычислений
  (блоки/чанки по возрастанию, слияние слева направо) и `tolerance` в
  `si-kernels/src/plan.rs`, проверяемый `si verify-math` против f64-эталона `si-core`.
  Batch/head-оси входят через **построчные композиции**: теорема формулируется для одной
  строки/головы, батч — `Finset.sum` по строкам. Остаются вне Lean: GRPO, FLOPs/MFU,
  полная семантика fp32-округления (гарантия — тождество в точной арифметике над `ℝ`
  плюс граница роста; допуск — инженерный контракт) и тайлы 16×16 (L6 — тождество, не
  модель железа). Критерий готовности каждой новой теоремы прежний: `lake build` зелёный,
  `grep sorry` пуст, `#print axioms` ⊆ {propext, Classical.choice, Quot.sound}.
  Первый результат расширенного скоупа — **L1** в `SpatialIntel/Recompute.lean`:
  `surrogate_grad_eq` (суррогат `⟨φ t, g⟩` и лосс `ℓ ∘ φ` имеют один дифференциал
  `v ↦ ⟨fderiv ℝ φ θ v, g⟩`) и `recompute_eq_grad` (пересчёт детерминированного forward-а
  даёт тот же градиент; необходимость гипотезы о совпадении производной доказана
  контрпримером `recompute_eq_grad_needs_deriv`).
- Дисциплина уравнений: 1:1 из `fla/ops/gdn2/` и `NVlabs/GatedDeltaNet-2/lit_gpt/gdn2_ops/chunk_gdn2.py` + ℚ-примеры (C=2, d=2, `norm_num`) на каждое уравнение + NumPy-harness (`scripts/gdn2_sanity.py`) до доказательств. (В THEORY.md были размерностные нестыковки `S += (U−W·Sᵀ)ᵀK`, `O = Q·Sᵀ` — ловятся на этапе #check/ℚ-примеров.)

## 1. Файлы и слои (порядок = порядок реализации)

```
SpatialIntel/
  DeltaRule.lean    Layer 0: Step, erase, gdn2Step, recurrent (scanl)
  Warmup.lean       Layer 0.5: nilpotency, nil_geom_inv, erase_expand, erase_nonexpansive_symm, ℚ-примеры
  StateBounds.lean  Layer 1: T1.1–T1.3 (векторно, без матричных норм)
  Chunk.lean        Layer 2a: A (KKT+decay mask), N, T=Σ(−N)^l, W, U, chunkTransition, chunkOuts
  ChunkEquiv.lean   Layer 2b: T2.A/T2.B/T2.C/T2.MAIN — главная теорема
  Loop.lean         Layer 3: loop_bound, loop_causal
  DCA.lean          Layer 4: dca_init_identity
  MainTheorem.lean  агрегатор + axiom audit
```

## 2. Теоремы (критерии успеха, все без sorry)

| ID | Теорема | Слой |
|----|---------|------|
| T1.1 | `erase_expand`: ‖erase·x‖ ≤ √(1+‖k‖²‖u‖²)·‖x‖ (векторно, EuclideanSpace) | 1 |
| T1.2 | `erase_nonexpansive` — только симметричный случай u=βk, 0≤β‖k‖²≤2 | 1 |
| T1.3 | `state_bound`: ρ=sup e^g·√(1+‖k‖²‖u‖²)<1, sup‖k‖‖wv‖≤B ⇒ ‖Sᵀq‖≤B/(1−ρ)·‖q‖ (query-wise, индукция) | 1 |
| T2.A | `chunk_grouping`: scanl по chunks.concat = scanl_append | 2 |
| T2.B | `wy_chunk_state`: chunkTransition = foldl gdn2Step; вехи M1(C=1)→M2(C=2)→M3(индукция по C)→M4(канальный b+decay) | 2 |
| T2.C | `wy_chunk_outs`: попарные intra-chunk выходы совпадают | 2 |
| **T2.MAIN** | **`chunked_eq_recurrent`** = A∘B∘C | 2 |
| T3.1/T3.2 | `loop_bound`, `loop_causal` | 3 |
| T4.1 | `dca_init_identity` (b=1,w=0 ⇒ GRN-v3 = id) | 4 |
| AUDIT | `#print axioms` чист (propext/Classical.choice/Quot.sound), `grep sorry` пуст, CI зелёный | 4 |

Опционально после всего: T1.4 (условие Stable GDN-2 beta_guard, r2=n·ν−a²≥0), регистрация в TorchLean.

## 3. Ключевые технические решения (из ревью)

- **Пины:** `lean-toolchain = leanprover/lean4:v4.36.0`, mathlib на теге `v4.36.0`, закоммитить `lake-manifest.json`. `lake exe cache get` обязательно.
- **T вместо Matrix.inv:** `T := Σ_{l<C} (−N)^l`, N строго нижнетреугольная; `(I+N)·T = I` через нильпотентность N^C=0. Верно над любым CommRing.
- **Нормы — векторно:** все границы через действие state на запрос q в `EuclideanSpace ℝ dK`; матричные norm-инстансы (scoped `Matrix.LinftyOp`) не используем.
- **Инструменты:** Loogle + `exact?`/`apply?` + Aesop + `polyrith` + ручная индукция — основная связка; hammer/AI-пруверы — только для лемм ≤10 строк.

## 4. Первая неделя — пошагово

1. `lake new spatial_intel mathlib`, пины toolchain/mathlib, `lake update`, `lake exe cache get`, `lake build`.
2. Скелет файлов; `DeltaRule.lean` с конвенциями §0; skeleton-теоремы с `sorry` (statement freeze — конец нед. 2).
3. Канонизация уравнений 1:1 из FLA/NVlabs кода + `scripts/gdn2_sanity.py` (NumPy: recurrent ≡ chunked на случайных матрицах, tol 1e-12) — зелёный тест обязателен до доказательств.
4. ℚ-примеры в Warmup.lean; CI (.github/workflows/lean.yml, lean-action, use-mathlib-cache).

Критерий выхода из недели 1: `lake build` зелёный, Layer 0 компилируется, NumPy-harness зелёный, CI работает.

## 5. Таймлайн (~3.5 мес + буфер)

нед. 1 — setup + Layer 0 + harness + ℚ-примеры; нед. 2–3 — Warmup + statement freeze; нед. 3–5 — Layer 1; нед. 5–12 — Layer 2 (A→B[M1–M4]→C→MAIN); нед. 12–13 — Loop; нед. 13–14 — DCA + MainTheorem + audit; нед. 15–16 — буфер/T1.4.

## 6. Риски и план Б

- Ложная формулировка → NumPy до доказательства; контрпример = переформулировка, не подгон.
- T2.B буксует → вехи M1→M4; fallback: эквивалентность для ленивой chunk-формы + WY-алгебра для C=2.
- API-дрейф → пины + manifest; матричные инстансы → векторная форма.
- Тайминг → режем по приоритету: DCA statement-only, Loop 1 лемма, буфер 2 нед.; T2.MAIN важнее T1.4.
