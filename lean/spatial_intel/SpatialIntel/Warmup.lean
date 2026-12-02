import Mathlib
import SpatialIntel.DeltaRule

/-!
# Layer 0.5 — Warmup: разминочные леммы (нильпотентность, векторные оценки erase).

Здесь закрыты:

* `strictLower_nilpotent` — строго нижнетреугольная матрица нильпотентна за `card C` шагов;
* `nil_geom_inv` — `(I + N) * Σ_{l<C} (−N)^l = I` при `N^C = 0` (база для `T` в Layer 2a,
  сознательно **без** `Matrix.inv`, см. LEAN_PLAN.md §3);
* `erase_expand` — векторная оценка расширения erase (T1.1);
* `erase_nonexpansive_symm` — симметричный случай `u = βk` (T1.2);
* ℚ-примеры (C = 2, d = 2) — численная дисциплина плана §4.

## Уточнения сигнатур (смысл теорем сохранён)

* `strictLower_nilpotent` требует `[LinearOrder C]`: в исходном скелете порядок не был
  объявлен, поэтому `hN : ∀ i j, i ≤ j → N i j = 0` не элаборировался (нет `LE C`).
* В обеих erase-теоремах коэффициент был записан как `(k ⬝ᵥ u)` — скаляр, **не зависящий**
  от `x`, что делает утверждение ложным уже при `x = 0`. Восстановлен смысл оператора
  `I − k uᵀ`: коэффициент `(x ⬝ᵥ u)` (в симметричном случае — `(x ⬝ᵥ (β • k))`).
* Добавлены `l2` (евклидова норма для `Vec d`) и Коши–Шварц в двух формах — они нужны
  Layer 1 (`StateBounds`), где `Step.k/u : Vec d` несут супремум-норму, а оценки плана — L2.

## Важное уточнение константы T1.1 (см. `erase_sqrt_constant_counterexample`)

В плане T1.1 записана как `‖erase·x‖ ≤ √(1+‖k‖²‖u‖²)·‖x‖`. Эта константа **неверна**:

* k = (1,0), u = (0,1), x = (−1,1) (ортогональные k, u) дают `‖x − (x·u)k‖² = 5`,
  а правая часть `(1+‖k‖²‖u‖²)‖x‖² = 4`;
* при антипараллельных k, u (`kᵀu = −‖k‖‖u‖`) отношение равно `1 + ‖k‖‖u‖`.

План (§6: «ложная формулировка ⇒ переформулировка, не подгон») поэтому фиксирует здесь
**точную по Коши–Шварцу** константу `1 + ‖k‖ * ‖u‖` (она достижима, т.е. не груба),
а в `StateBounds` гипотеза сжатия T1.3 формулируется именно через неё.

Кроме того, в исходном скелете обеих теорем коэффициент стоял как `(k ⬝ᵥ u)` — скаляр,
не зависящий от `x`, что делает утверждение ложным уже при `x = 0`. Здесь восстановлен
смысл оператора `I − k uᵀ`: коэффициент `(x ⬝ᵥ u)`
(для `erase_nonexpansive_symm` — `(x ⬝ᵥ (β • k))`).
-/

open Matrix

namespace SpatialIntel

/-! ## Векторные оценки erase в `EuclideanSpace` -/

section EraseBounds

variable {d : Type*} [Fintype d]

/-- `x ⬝ᵥ u = ⟪x, u⟫` для `EuclideanSpace ℝ d` (вещественный случай). -/
lemma dotProduct_eq_inner (x u : EuclideanSpace ℝ d) : x ⬝ᵥ u = inner ℝ x u := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp [dotProduct, mul_comm]

/-- Коши–Шварц в координатах: `|x ⬝ᵥ u| ≤ ‖x‖‖u‖`. -/
lemma abs_dotProduct_le (x u : EuclideanSpace ℝ d) : |x ⬝ᵥ u| ≤ ‖x‖ * ‖u‖ := by
  rw [dotProduct_eq_inner]
  exact abs_real_inner_le_norm x u

/-- T1.1 (исправленная константа): `‖x − (x·u)k‖ ≤ (1 + ‖k‖‖u‖)·‖x‖`.

Доказательство — треугольник + Коши–Шварц (`abs_dotProduct_le`); квадратичная форма
(см. `erase_expand_sq`) здесь не нужна. Константа достижима (антипараллельные `k`, `u`). -/
theorem erase_expand (k u x : EuclideanSpace ℝ d) :
    ‖x - (x ⬝ᵥ u) • k‖ ≤ (1 + ‖k‖ * ‖u‖) * ‖x‖ := by
  have hdot : |x ⬝ᵥ u| ≤ ‖x‖ * ‖u‖ := abs_dotProduct_le x u
  calc ‖x - (x ⬝ᵥ u) • k‖ ≤ ‖x‖ + ‖(x ⬝ᵥ u) • k‖ := norm_sub_le _ _
    _ = ‖x‖ + |x ⬝ᵥ u| * ‖k‖ := by rw [norm_smul, Real.norm_eq_abs]
    _ ≤ ‖x‖ + (‖x‖ * ‖u‖) * ‖k‖ := by
        have hk : (0 : ℝ) ≤ ‖k‖ := norm_nonneg k
        nlinarith
    _ = (1 + ‖k‖ * ‖u‖) * ‖x‖ := by ring

/-- T1.1 в «квадратичной» записи: `‖erase·x‖² ≤ (1 + ‖k‖‖u‖)²‖x‖²`. -/
theorem erase_expand_sq (k u x : EuclideanSpace ℝ d) :
    ‖x - (x ⬝ᵥ u) • k‖ ^ 2 ≤ (1 + ‖k‖ * ‖u‖) ^ 2 * ‖x‖ ^ 2 := by
  have h1 := erase_expand k u x
  have h2 : (0 : ℝ) ≤ ‖x - (x ⬝ᵥ u) • k‖ := norm_nonneg _
  have h3 : (0 : ℝ) ≤ ‖x‖ := norm_nonneg x
  nlinarith [h1, h2, h3]

/-- T1.2: симметричный случай `u = βk`, `0 ≤ β‖k‖² ≤ 2` ⇒ erase не растягивает норму.

Разложение квадрата: `‖x − c·k‖² = ‖x‖² − β(x·k)²(2 − β‖k‖²)` при `c = β(x·k)`,
поэтому достаточно `β ≥ 0` и `β‖k‖² ≤ 2`. -/
theorem erase_nonexpansive_symm (k : EuclideanSpace ℝ d) (β : ℝ)
    (hβ0 : 0 ≤ β) (hβ2 : β * ‖k‖ ^ 2 ≤ 2) (x : EuclideanSpace ℝ d) :
    ‖x - (x ⬝ᵥ (β • k)) • k‖ ≤ ‖x‖ := by
  -- `x ⬝ᵥ (β • k) = β * (x ⬝ᵥ k)` (линейность по второму аргументу)
  have hdot : (x ⬝ᵥ (β • k) : ℝ) = β * (x ⬝ᵥ k) := by
    simp only [dotProduct, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hdot]
  -- сравниваем квадраты норм
  suffices h : ‖x - (β * (x ⬝ᵥ k)) • k‖ ^ 2 ≤ ‖x‖ ^ 2 by
    have h1 : (0 : ℝ) ≤ ‖x - (β * (x ⬝ᵥ k)) • k‖ := norm_nonneg _
    have h2 : (0 : ℝ) ≤ ‖x‖ := norm_nonneg x
    nlinarith [h1, h2]
  rw [norm_sub_sq_real]
  have hinner : inner ℝ x ((β * (x ⬝ᵥ k)) • k) = β * (x ⬝ᵥ k) * (x ⬝ᵥ k) := by
    rw [real_inner_smul_right, dotProduct_eq_inner]
  have hnorm : ‖(β * (x ⬝ᵥ k)) • k‖ ^ 2 = (β * (x ⬝ᵥ k)) ^ 2 * ‖k‖ ^ 2 := by
    rw [norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  rw [hinner, hnorm]
  -- остаток `β (x·k)² (2 − β‖k‖²) ≥ 0`
  have hkey : (0 : ℝ) ≤ β * (x ⬝ᵥ k) ^ 2 * (2 - β * ‖k‖ ^ 2) :=
    mul_nonneg (mul_nonneg hβ0 (sq_nonneg _)) (by linarith)
  nlinarith [hkey]

end EraseBounds

/-! ## L2-норма векторов `Vec d = d → ℝ` -/

section L2

variable {d : Type*} [Fintype d]

/-- Евклидова (L2) норма для вектора-функции `Vec d = d → ℝ`.

`Vec d` само по себе несёт супремум-норму (инстанс на `Π`-типе), а все векторные оценки
плана — про L2; мост: `l2 v = ‖v‖` в `EuclideanSpace ℝ d`. -/
noncomputable def l2 (v : Vec d) : ℝ := ‖WithLp.toLp 2 v‖

@[simp] lemma l2_def (v : Vec d) : l2 v = ‖(WithLp.toLp 2 v : EuclideanSpace ℝ d)‖ := rfl

lemma l2_nonneg (v : Vec d) : 0 ≤ l2 v := norm_nonneg _

@[simp] lemma l2_zero : l2 (0 : Vec d) = 0 := by simp [l2]

@[simp] lemma l2_neg (v : Vec d) : l2 (-v) = l2 v := by simp [l2]

lemma l2_smul (c : ℝ) (v : Vec d) : l2 (c • v) = |c| * l2 v := by
  simp [l2, norm_smul, Real.norm_eq_abs]

/-- Коши–Шварц для `Vec`: `|v ⬝ᵥ w| ≤ l2 v * l2 w`. -/
lemma abs_dotProduct_le_l2 (v w : Vec d) : |v ⬝ᵥ w| ≤ l2 v * l2 w := by
  have h : v ⬝ᵥ w = (WithLp.toLp 2 v ⬝ᵥ WithLp.toLp 2 w : ℝ) := rfl
  rw [h, l2, l2]
  exact abs_dotProduct_le (WithLp.toLp 2 v) (WithLp.toLp 2 w)

end L2

/-! ## Нильпотентность строго нижнетреугольной матрицы -/

section StrictLower

variable {C : Type*} [Fintype C] [LinearOrder C]

/-- Начальный отрезок `{j | j ≤ i}` как `Finset` (без `LocallyFiniteOrder`). -/
private def seg (i : C) : Finset C := Finset.univ.filter fun j => j ≤ i

/-- Ранг индекса — длина начального отрезка; строго растёт по `i`. -/
private def rank (i : C) : ℕ := (seg i).card

private lemma mem_seg {i j : C} : j ∈ seg i ↔ j ≤ i := by
  simp [seg]

private lemma rank_pos (i : C) : 0 < rank i :=
  Finset.card_pos.2 ⟨i, mem_seg.2 le_rfl⟩

private lemma rank_le_card (i : C) : rank i ≤ Fintype.card C := by
  simpa [rank] using Finset.card_le_univ (seg i)

private lemma rank_lt_rank {i j : C} (h : j < i) : rank j < rank i := by
  have hsub : seg j ⊆ seg i := fun x hx => mem_seg.2 ((mem_seg.1 hx).trans h.le)
  refine Finset.card_lt_card (Finset.ssubset_iff_subset_ne.2 ⟨hsub, ?_⟩)
  intro heq
  have hi : i ∈ seg i := mem_seg.2 le_rfl
  rw [← heq] at hi
  exact absurd (mem_seg.1 hi) (not_le.2 h)

/-- Ключевая оценка: `(N^k) i j ≠ 0 ⇒ rank j + k ≤ rank i` (инвариант «спуска» по строкам). -/
private lemma pow_apply_ne_zero_le_rank (N : Matrix C C ℝ) (hN : ∀ i j, i ≤ j → N i j = 0) :
    ∀ (k : ℕ) (i j : C), (N ^ k) i j ≠ 0 → rank j + k ≤ rank i := by
  intro k
  induction k with
  | zero =>
    intro i j hij
    have h : i = j := by
      by_contra hne
      exact hij (by simp [hne])
    subst h
    simp
  | succ k ih =>
    intro i j hij
    rw [pow_succ, Matrix.mul_apply] at hij
    obtain ⟨m, -, hm⟩ := Finset.exists_ne_zero_of_sum_ne_zero hij
    have h1 : (N ^ k) i m ≠ 0 := left_ne_zero_of_mul hm
    have h2 : N m j ≠ 0 := right_ne_zero_of_mul hm
    have hmj : j < m := by
      by_contra hle
      exact h2 (hN m j (not_lt.1 hle))
    have h1' := ih i m h1
    have h2' := rank_lt_rank hmj
    omega

/-- Строго нижнетреугольная матрица нильпотентна: `N^(card C) = 0`.

Требуется линейный порядок на индексах (`i ≤ j ⇒ N i j = 0`); `Fintype` даёт
`rank i ≤ card C`, а каждый множитель `N` строго уменьшает ранг, поэтому `card C`
множителей всегда дают ноль (включая вырожденный случай пустого `C`). -/
theorem strictLower_nilpotent (N : Matrix C C ℝ) (hN : ∀ i j, i ≤ j → N i j = 0) :
    N ^ (Fintype.card C) = 0 := by
  ext i j
  by_contra hne
  have h1 := pow_apply_ne_zero_le_rank N hN (Fintype.card C) i j hne
  have h2 := rank_le_card i
  have h3 := rank_pos j
  omega

end StrictLower

/-! ## Геометрическая сумма при нильпотентности -/

section NilGeom

variable {C : Type*} [Fintype C] [DecidableEq C]

/-- `(I + N) * Σ_{l<C} (−N)^l = I` при `N^C = 0` — обратная к `I + N` без `Matrix.inv`.

Это `mul_neg_geom_sum` для `x = −N`: `(1 − (−N)) * Σ (−N)^l = 1 − (−N)^C`,
а `(−N)^C = (−1)^C * N^C = 0`. -/
theorem nil_geom_inv (N : Matrix C C ℝ) (h : N ^ (Fintype.card C) = 0) :
    (1 + N) * (∑ l ∈ Finset.range (Fintype.card C), (-N) ^ l) = 1 := by
  have key : (1 - (-N)) * (∑ l ∈ Finset.range (Fintype.card C), (-N) ^ l)
      = 1 - (-N) ^ (Fintype.card C) := mul_neg_geom_sum (-N) (Fintype.card C)
  have hneg : (-N) ^ (Fintype.card C) = 0 := by
    rw [neg_pow, h, mul_zero]
  rw [hneg, sub_zero] at key
  simpa [sub_neg_eq_add] using key

end NilGeom

/-! ## ℚ-примеры (C = 2, d = 2)

Каждое уравнение плана сопровождается численной проверкой в рациональных числах
(`norm_num`), независимой от вещественнозначных доказательств выше. -/

section QExamples

/-- ℚ-пример (C = 2): `N = [[0,0],[1,0]]` строго нижнетреугольна и `N² = 0`. -/
example : (!![(0 : ℚ), 0; 1, 0] : Matrix (Fin 2) (Fin 2) ℚ) ^ 2 = 0 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [pow_two, Matrix.mul_apply, Fin.sum_univ_two]

/-- ℚ-пример (C = 2): `(I + N) * (I − N) = I` для того же `N` (инстанс `nil_geom_inv`). -/
example : (1 + !![(0 : ℚ), 0; 1, 0]) *
      (∑ l ∈ Finset.range 2, (-!![(0 : ℚ), 0; 1, 0]) ^ l) = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Finset.sum_range_succ, Matrix.mul_apply, Matrix.add_apply, Fin.sum_univ_two]

/-- ℚ-контрпример к константе `√(1+‖k‖²‖u‖²)` из исходной записи T1.1 (d = 2,
ортогональные `k = (1,0)`, `u = (0,1)`, `x = (−1,1)`): правая часть «плановой» оценки
равна `(1+‖k‖²‖u‖²)‖x‖² = 4`, а фактически `‖x − (x·u)k‖² = 5` — неравенство нарушено. -/
theorem erase_sqrt_constant_counterexample :
    (let k : Fin 2 → ℚ := ![1, 0]
     let u : Fin 2 → ℚ := ![0, 1]
     let x : Fin 2 → ℚ := ![-1, 1]
     (1 + (∑ i, k i ^ 2) * (∑ i, u i ^ 2)) * (∑ i, x i ^ 2)
       < ∑ j, (x j - (∑ i, x i * u i) * k j) ^ 2) := by
  norm_num [Fin.sum_univ_two]

/-- ℚ-пример (d = 2): граница `β‖k‖² = 2` (`k = (1,0)`, `β = 2`) — erase не растягивает
норму, и неравенство T1.2 обращается в равенство на `x = (3,4)`: `‖(−3,4)‖² = 25 = ‖x‖²`. -/
example :
    (let k : Fin 2 → ℚ := ![1, 0]
     let x : Fin 2 → ℚ := ![3, 4]
     let b : ℚ := 2
     (∑ j, (x j - (∑ i, x i * (b * k i)) * k j) ^ 2) = ∑ j, (x j) ^ 2) := by
  norm_num [Fin.sum_univ_two]

end QExamples

end SpatialIntel
