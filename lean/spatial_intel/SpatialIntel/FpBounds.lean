import Mathlib
import SpatialIntel.Warmup
import SpatialIntel.Chunk
import SpatialIntel.SolveTril

/-!
# Layer 5b — FpBounds: граница роста `T = chunkT N` (L9)

Источник: `rust/docs/perf-plan.md` §5 (K1), §6 (задача **L-T3**, лемма **L9**);
инварианты — `rust/docs/perf-brief.md` §6. Численная сверка —
`scripts/solve_tril_sanity.py` (блок L9, numpy, C = 64, зелёный).

## Зачем

`solve_tril` считает `T = (1+N)⁻¹ = Σ_{l<C} (−N)^l` в **f32**. Вопрос инженера:
может ли `T` «взорваться» (дать `Inf`) при разумных входах? Ответ — оценка **L9**:

  `‖chunkT N‖ ≤ Σ_{l<C} ‖N‖^l`,

верная для **любой** субмультипликативной нормы с `‖1‖ ≤ 1`, **без условий
обратимости** и без знака `‖N‖` (сумма конечна всегда, т.к. `N` нильпотентна за `C`
шагов). Если вдобавок `‖N‖ ≤ q < 1`, то `‖chunkT N‖ ≤ 1/(1−q)` — то есть `T`
ограничена геометрически, и в f32-ядре нет роста в `Inf` при ограниченном `‖N‖`
(завязка на `normalize_qk` + clamp `decay_min`, `perf-plan` §5).

## Гипотезы и почему они честные

Норма задаётся структурой `SubmultNorm` с аксиомами:

* `nonneg` — неотрицательность;
* `add_le` — неравенство треугольника (нужно, чтобы оценить сумму `Σ (−N)^l`);
* `smul` — однородность `‖c•A‖ = |c|·‖A‖` (нужна для `(−A)^l = (−1)^l • A^l`);
* `mul_le` — субмультипликативность `‖A·B‖ ≤ ‖A‖·‖B‖` (ядро оценки);
* `one_le : ‖1‖ ≤ 1` — **норма операторного типа**, а не «любая» норма.

Последняя аксиома содержательна: для нормы Фробениуса `‖1‖_F = √C = 8` при `C = 64`,
и оценка `‖chunkT N‖_F ≤ Σ‖N‖_F^l` **ложна** (нулевое слагаемое даёт `‖1‖_F`, а не 1);
численно это видно в `scripts/solve_tril_sanity.py` (блок L9: наивная оценка нарушена
на `+7`, честная `‖1‖_F + Σ_{l≥1}` — выполнена). Целевые нормы ядра — операторные
(`‖·‖_∞`, `‖·‖₁`, спектральная), у них `‖1‖ = 1`, так что `one_le` — не ослабление
постановки, а точное указание класса норм.

Тип `[Ring 𝓜] [Module ℝ 𝓜]` (а не конкретно `Matrix`) выбран, чтобы оценка не зависела
от размерностей: она верна в любом вещественном кольце, а `Matrix (Fin m × Fin b) … ℝ`
— частный случай.
-/

open Matrix

namespace SpatialIntel

/-! ## Субмультипликативная норма -/

/-- Субмультипликативная норма на вещественном кольце `𝓜`: аксиомы — ровно те, что нужны
для оценки конечной геометрической суммы `Σ_{l<n} (−A)^l`. -/
structure SubmultNorm (𝓜 : Type*) [Ring 𝓜] [Module ℝ 𝓜] where
  /-- Значение нормы. -/
  nrm : 𝓜 → ℝ
  /-- Неотрицательность. -/
  nonneg : ∀ A, 0 ≤ nrm A
  /-- Неравенство треугольника. -/
  add_le : ∀ A B, nrm (A + B) ≤ nrm A + nrm B
  /-- Однородность. -/
  smul : ∀ (c : ℝ) (A : 𝓜), nrm (c • A) = |c| * nrm A
  /-- Субмультипликативность. -/
  mul_le : ∀ A B, nrm (A * B) ≤ nrm A * nrm B
  /-- `‖1‖ ≤ 1` (операторная норма; для нормы Фробениуса это **неверно**). -/
  one_le : nrm 1 ≤ 1

namespace SubmultNorm

variable {𝓜 : Type*} [Ring 𝓜] [Module ℝ 𝓜]

/-- `‖0‖ = 0`. -/
theorem nrm_zero (ρ : SubmultNorm 𝓜) : ρ.nrm 0 = 0 := by
  simpa using ρ.smul (0 : ℝ) (0 : 𝓜)

/-- `‖−A‖ = ‖A‖`. -/
theorem nrm_neg (ρ : SubmultNorm 𝓜) (A : 𝓜) : ρ.nrm (-A) = ρ.nrm A := by
  have h := ρ.smul (-1 : ℝ) A
  rw [neg_one_smul, abs_neg, abs_one, one_mul] at h
  exact h

/-- Неравенство треугольника для конечной суммы. -/
theorem nrm_sum_le (ρ : SubmultNorm 𝓜) {ι : Type*} (s : Finset ι) (f : ι → 𝓜) :
    ρ.nrm (∑ i ∈ s, f i) ≤ ∑ i ∈ s, ρ.nrm (f i) := by
  classical
  refine Finset.induction_on s ?_ ?_
  · simp [nrm_zero]
  · intro a s ha ih
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact le_trans (ρ.add_le _ _) (add_le_add le_rfl ih)

/-- `‖A^l‖ ≤ ‖A‖^l`. -/
theorem nrm_pow_le (ρ : SubmultNorm 𝓜) (A : 𝓜) : ∀ l : ℕ, ρ.nrm (A ^ l) ≤ ρ.nrm A ^ l
  | 0 => by simpa using ρ.one_le
  | l + 1 => by
      rw [pow_succ, pow_succ]
      exact le_trans (ρ.mul_le _ _)
        (mul_le_mul_of_nonneg_right (nrm_pow_le ρ A l) (ρ.nonneg A))

/-- `‖(−A)^l‖ ≤ ‖A‖^l` — степени в геометрической сумме. -/
theorem nrm_neg_pow_le (ρ : SubmultNorm 𝓜) (A : 𝓜) :
    ∀ l : ℕ, ρ.nrm ((-A) ^ l) ≤ ρ.nrm A ^ l
  | 0 => by simpa using ρ.one_le
  | l + 1 => by
      rw [pow_succ, pow_succ]
      refine le_trans (ρ.mul_le _ _) ?_
      rw [nrm_neg]
      exact mul_le_mul_of_nonneg_right (nrm_neg_pow_le ρ A l) (ρ.nonneg A)

/-- **L9 (общая форма):** `‖Σ_{l<n} (−A)^l‖ ≤ Σ_{l<n} ‖A‖^l` — без условий
обратимости, нильпотентности и знака `‖A‖`. -/
theorem nrm_geom_sum_le (ρ : SubmultNorm 𝓜) (A : 𝓜) (n : ℕ) :
    ρ.nrm (∑ l ∈ Finset.range n, (-A) ^ l) ≤ ∑ l ∈ Finset.range n, ρ.nrm A ^ l :=
  le_trans (ρ.nrm_sum_le _ _) (Finset.sum_le_sum (fun l _ => nrm_neg_pow_le ρ A l))

/-- Геометрическая граница: при `‖A‖ ≤ q < 1` сумма ограничена `1/(1−q)` — значит `T`
не «взрывается». -/
theorem nrm_geom_sum_le_inv (ρ : SubmultNorm 𝓜) (A : 𝓜) (n : ℕ) {q : ℝ}
    (hq0 : 0 ≤ q) (hq1 : q < 1) (hA : ρ.nrm A ≤ q) :
    ρ.nrm (∑ l ∈ Finset.range n, (-A) ^ l) ≤ (1 - q)⁻¹ := by
  have h1 : (∑ l ∈ Finset.range n, ρ.nrm A ^ l) ≤ ∑ l ∈ Finset.range n, q ^ l :=
    Finset.sum_le_sum (fun l _ => pow_le_pow_left₀ (ρ.nonneg A) hA l)
  refine le_trans (nrm_geom_sum_le ρ A n) (le_trans h1 ?_)
  rw [← tsum_geometric_of_lt_one hq0 hq1]
  exact Summable.sum_le_tsum _ (fun i _ => pow_nonneg hq0 i)
    (summable_geometric_of_lt_one hq0 hq1)

end SubmultNorm

/-! ## L9 для `chunkT` (блочный солвер) -/

section SolveBound

variable {m b : ℕ}

/-- **L9 (`solve_bound`).** `‖chunkT N‖ ≤ Σ_{l<C} ‖N‖^l`, `C = m·b = card (Fin m × Fin b)`:
блочная обратная `T = Σ_{l<C}(−N)^l` растёт не быстрее конечной геометрической суммы.
Никаких гипотез об `N` (нильпотентность/нижнетреугольность/обратимость) не нужно —
в правой части стоит модуль нормы `N`, а сумма всегда конечна. -/
theorem solve_bound (ρ : SubmultNorm (Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ))
    (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    ρ.nrm (chunkT N) ≤ ∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b)), ρ.nrm N ^ l :=
  ρ.nrm_geom_sum_le N _

/-- Следствие: при `‖N‖ ≤ q < 1` матрица `T = chunkT N` ограничена `1/(1−q)` — именно это
гарантирует отсутствие `Inf` в f32-ядре при ограниченном `‖N‖`. -/
theorem solve_bound_geometric (ρ : SubmultNorm (Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ))
    (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) {q : ℝ}
    (hq0 : 0 ≤ q) (hq1 : q < 1) (hN : ρ.nrm N ≤ q) :
    ρ.nrm (chunkT N) ≤ (1 - q)⁻¹ :=
  ρ.nrm_geom_sum_le_inv N _ hq0 hq1 hN

/-- То же для `blockSolve` (блочная подстановка) на строго нижней `N`: оценка переносится
через L6 (`blockSolve_eq_chunkT`). -/
theorem blockSolve_bound (ρ : SubmultNorm (Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ))
    (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) :
    ρ.nrm (blockSolve N) ≤ ∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b)), ρ.nrm N ^ l := by
  rw [blockSolve_eq_chunkT N hN]
  exact solve_bound ρ N

end SolveBound

/-! ## Непустота: конкретная норма с `‖1‖ ≤ 1` (дисциплина «пример до теоремы») -/

/-- Норма `|A (0,0) (0,0)|` на матрицах `1×1` (индексы `Fin 1 × Fin 1`):
субмультипликативна, `‖1‖ = 1`. Показывает, что аксиомы `SubmultNorm` совместны и что
`solve_bound` применима к настоящей матричной норме, а не только к формальной структуре. -/
def unitNorm : SubmultNorm (Matrix (Fin 1 × Fin 1) (Fin 1 × Fin 1) ℝ) where
  nrm A := |A (0, 0) (0, 0)|
  nonneg _ := abs_nonneg _
  add_le A B := by
    rw [Matrix.add_apply]
    exact abs_add_le _ _
  smul c A := by
    rw [Matrix.smul_apply, smul_eq_mul, abs_mul]
  mul_le A B := by
    rw [Matrix.mul_apply, Fintype.sum_prod_type]
    simp only [Fin.sum_univ_one]
    rw [abs_mul]
  one_le := by
    rw [Matrix.one_apply]
    simp

/-- `solve_bound` на этой норме: оценка L9 выполнена для любой `1×1`-матрицы
(здесь `C = 1`, поэтому `chunkT N = 1` и обе части равны `1`). -/
example (N : Matrix (Fin 1 × Fin 1) (Fin 1 × Fin 1) ℝ) :
    unitNorm.nrm (chunkT N)
      ≤ ∑ l ∈ Finset.range (Fintype.card (Fin 1 × Fin 1)), unitNorm.nrm N ^ l :=
  solve_bound unitNorm N

/-- Численная проверка того же: `chunkT N = 1` при `N = (7)`, значит `‖chunkT N‖ = 1`
и правая часть `Σ_{l<1} ‖N‖^l = 1`. -/
example : unitNorm.nrm (chunkT (fun _ _ => (7 : ℝ))) = 1 := by
  simp [chunkT, unitNorm, Fintype.card_prod]

end SpatialIntel
