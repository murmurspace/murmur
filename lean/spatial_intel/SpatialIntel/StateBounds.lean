import Mathlib
import SpatialIntel.DeltaRule
import SpatialIntel.Warmup

/-!
# Layer 1 — StateBounds: границы state, векторно (query-wise), без матричных норм.

Доказываем T1.3 (`state_bound`): при гипотезе сжатия `ρ < 1` state ограничена
в смысле действия на произвольный запрос `q`:

  `‖S_tᵀ q‖ ≤ B/(1−ρ) · ‖q‖`,   `B` — граница нормы записи `‖k_t‖ ‖wv_t‖`.

Схема (query-wise индукция по `t`, LEAN_PLAN.md §2):

1. `readOut (gdn2Step s S) q = e^g • readOut S (q − (k·q)u) + (k·q) • wv`
   (adjoint erase: `(I − k uᵀ)ᵀ = I − u kᵀ` действует на запрос);
2. `‖q − (k·q)u‖ ≤ (1 + ‖k‖‖u‖)‖q‖` — это T1.1 (`erase_expand`, транспонированный
   вариант: роли `k` и `u` меняются местами);
3. `|k·q| ≤ ‖k‖‖q‖` — Коши–Шварц;
4. `C ↦ C·(e^g(1+‖k‖‖u‖)) + ‖k‖‖wv‖ ≤ C·ρ + B = C` при `C = B/(1−ρ)`.

Про нормы: `Step.k/u/wv : Vec d = d → ℝ` (замороженная Layer 0), у такого типа
инстанс супремум-нормы, а все оценки плана — про L2. Поэтому нормы `k`, `u`
берутся как `l2` (евклидова, см. `Warmup.l2`), норма `wv` — супремум, что
согласовано с супремум-нормой на выходе (`Vec dV`) и с `‖c • wv‖ = |c| ‖wv‖`.
-/

open Matrix

namespace SpatialIntel

/-! ## readOut как линейный оператор на запросах -/

section ReadOutAlgebra

variable {dK dV : Type*} [Fintype dK]

/-- `readOut S z = Sᵀ *ᵥ z`. -/
private lemma readOut_eq_mulVec (S : State dK dV) (z : Vec dK) : readOut S z = Sᵀ *ᵥ z := by
  ext j
  simp [readOut, Matrix.mulVec, Matrix.transpose_apply, dotProduct]

private lemma readOut_add (A B : Matrix dK dV ℝ) (z : Vec dK) :
    readOut (A + B) z = readOut A z + readOut B z := by
  ext j
  simp [readOut, Matrix.add_apply, add_mul, Finset.sum_add_distrib]

private lemma readOut_smul (c : ℝ) (A : Matrix dK dV ℝ) (z : Vec dK) :
    readOut (c • A) z = c • readOut A z := by
  ext j
  simp only [readOut, Matrix.smul_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- `readOut (A * B) z = readOut B (readOut A z)`: readOut — это «присоединённое»
действие, поэтому порядок множителей обращается. -/
private lemma readOut_mul (A : Matrix dK dK ℝ) (B : Matrix dK dV ℝ) (z : Vec dK) :
    readOut (A * B) z = readOut B (readOut A z) := by
  rw [readOut_eq_mulVec, readOut_eq_mulVec, readOut_eq_mulVec]
  simp [Matrix.transpose_mul, Matrix.mulVec_mulVec]

private lemma vecMulVec_mulVec_real (wv : Vec dV) (k z : Vec dK) :
    vecMulVec wv k *ᵥ z = (k ⬝ᵥ z) • wv := by
  ext j
  simp only [Matrix.mulVec, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul, dotProduct]
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

private lemma readOut_vecMulVec (k : Vec dK) (wv : Vec dV) (z : Vec dK) :
    readOut (vecMulVec k wv) z = (k ⬝ᵥ z) • wv := by
  rw [readOut_eq_mulVec, Matrix.transpose_vecMulVec, vecMulVec_mulVec_real]

variable [DecidableEq dK]

/-- Adjoint erase: `(I − k uᵀ)ᵀ z = z − (k·z) u`. -/
private lemma readOut_erase (s : Step dK dV) (z : Vec dK) :
    readOut (erase s) z = z - (s.k ⬝ᵥ z) • s.u := by
  rw [readOut_eq_mulVec, erase, Matrix.transpose_sub, Matrix.transpose_one,
    Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.transpose_vecMulVec, vecMulVec_mulVec_real]

end ReadOutAlgebra

/-! ## Один шаг: как меняется константа readout-оценки -/

section StepBound

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK]

/-- Один шаг `gdn2Step` превращает оценку с константой `C` в оценку с константой
`C·(e^g·(1+‖k‖‖u‖)) + ‖k‖‖wv‖`. -/
private lemma readOut_gdn2Step_le (s : Step dK dV) (S : State dK dV) (C : ℝ) (hC : 0 ≤ C)
    (hS : ∀ q : EuclideanSpace ℝ dK, ‖readOut S q‖ ≤ C * ‖q‖) (q : EuclideanSpace ℝ dK) :
    ‖readOut (gdn2Step s S) q‖
      ≤ (C * (Real.exp s.g * (1 + l2 s.k * l2 s.u)) + l2 s.k * ‖s.wv‖) * ‖q‖ := by
  -- ключевой вектор: `ψ = q − (k·q) u` (erase, применённый к запросу)
  set kE : EuclideanSpace ℝ dK := WithLp.toLp 2 s.k with hkE
  set uE : EuclideanSpace ℝ dK := WithLp.toLp 2 s.u with huE
  set ψ : EuclideanSpace ℝ dK := q - (kE ⬝ᵥ q) • uE with hψ
  -- тождество шага
  have hdot : (s.k ⬝ᵥ (q : Vec dK)) = (kE ⬝ᵥ q) := by simp [hkE]
  have hErase : readOut (erase s) (q : Vec dK) = (ψ : Vec dK) := by
    rw [readOut_erase, hdot]
    simp [hψ, hkE, huE]
  have hId : readOut (gdn2Step s S) (q : Vec dK)
      = Real.exp s.g • readOut S (ψ : Vec dK) + (kE ⬝ᵥ q) • s.wv := by
    rw [gdn2Step, readOut_add, readOut_mul, readOut_smul, readOut_vecMulVec, hErase]
  -- оценки слагаемых
  have hψ : ‖ψ‖ ≤ (1 + l2 s.k * l2 s.u) * ‖q‖ := by
    have h := erase_expand uE kE q
    rw [show (q ⬝ᵥ kE : ℝ) = (kE ⬝ᵥ q) from dotProduct_comm q kE] at h
    have h2 : (1 + ‖uE‖ * ‖kE‖) * ‖q‖ = (1 + l2 s.k * l2 s.u) * ‖q‖ := by
      simp only [l2, hkE, huE]
      ring
    rw [h2] at h
    rwa [hψ]
  have hkq : |(kE ⬝ᵥ q : ℝ)| ≤ l2 s.k * ‖q‖ := by
    have h := abs_dotProduct_le kE q
    have h2 : ‖kE‖ * ‖q‖ = l2 s.k * ‖q‖ := by
      simp only [l2, hkE]
    rw [h2] at h
    exact h
  have hexp : (0 : ℝ) ≤ Real.exp s.g := (Real.exp_pos s.g).le
  -- сборка
  calc ‖readOut (gdn2Step s S) q‖
      = ‖Real.exp s.g • readOut S (ψ : Vec dK) + (kE ⬝ᵥ q) • s.wv‖ := by
        rw [hId]
    _ ≤ ‖Real.exp s.g • readOut S (ψ : Vec dK)‖ + ‖(kE ⬝ᵥ q) • s.wv‖ := norm_add_le _ _
    _ = Real.exp s.g * ‖readOut S (ψ : Vec dK)‖ + |(kE ⬝ᵥ q : ℝ)| * ‖s.wv‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hexp]
    _ ≤ Real.exp s.g * (C * ‖ψ‖) + (l2 s.k * ‖q‖) * ‖s.wv‖ := by
        have h1 : Real.exp s.g * ‖readOut S (ψ : Vec dK)‖ ≤ Real.exp s.g * (C * ‖ψ‖) :=
          mul_le_mul_of_nonneg_left (hS ψ) hexp
        have h2 : |(kE ⬝ᵥ q : ℝ)| * ‖s.wv‖ ≤ (l2 s.k * ‖q‖) * ‖s.wv‖ :=
          mul_le_mul_of_nonneg_right hkq (norm_nonneg _)
        linarith
    _ ≤ Real.exp s.g * (C * ((1 + l2 s.k * l2 s.u) * ‖q‖)) + (l2 s.k * ‖s.wv‖) * ‖q‖ := by
        have h1 : Real.exp s.g * (C * ‖ψ‖) ≤ Real.exp s.g * (C * ((1 + l2 s.k * l2 s.u) * ‖q‖)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hψ hC) hexp
        have h2 : (l2 s.k * ‖q‖) * ‖s.wv‖ = (l2 s.k * ‖s.wv‖) * ‖q‖ := by ring
        linarith
    _ = (C * (Real.exp s.g * (1 + l2 s.k * l2 s.u)) + l2 s.k * ‖s.wv‖) * ‖q‖ := by ring

end StepBound

/-! ## Индукция по списку шагов -/

section RecurrentBound

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK]

/-- Инвариант: `S` даёт readout-оценку с константой `C` по всем запросам. -/
private def ReadoutBounded (S : State dK dV) (C : ℝ) : Prop :=
  ∀ q : EuclideanSpace ℝ dK, ‖readOut S q‖ ≤ C * ‖q‖

/-- Основная индукция: если каждый шаг списка сжимает с коэффициентом `ρ` и пишет
с нормой `≤ B`, то любой префикс состояния даёт ту же оценку `B/(1−ρ)`. -/
private lemma bounded_recurrent (ρ B : ℝ) (hρ1 : ρ < 1) (hB : 0 ≤ B) :
    ∀ (steps : List (Step dK dV)),
      (∀ s ∈ steps, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ) →
      (∀ s ∈ steps, l2 s.k * ‖s.wv‖ ≤ B) →
      ∀ (S : State dK dV), ReadoutBounded S (B / (1 - ρ)) →
      ∀ t : ℕ, ReadoutBounded ((recurrent steps S).getD t 0) (B / (1 - ρ)) := by
  -- константа неотрицательна: `B ≥ 0`, `1 − ρ > 0`
  have hC : 0 ≤ B / (1 - ρ) := div_nonneg hB (by linarith)
  -- равенство `C·ρ + B = C` для `C = B/(1-ρ)`
  have hfix : B / (1 - ρ) * ρ + B = B / (1 - ρ) := by
    field_simp
    ring
  intro steps
  induction steps with
  | nil =>
    intro _ _ S hS t
    -- `recurrent [] S = [S]`
    cases t with
    | zero => simpa [recurrent] using hS
    | succ t =>
        intro q
        have hzero : ((recurrent [] S).getD (t + 1) 0 : State dK dV) = 0 := by simp [recurrent]
        rw [hzero]
        have h0 : readOut (0 : State dK dV) (q : Vec dK) = 0 := by
          ext j
          simp [readOut]
        rw [h0, norm_zero]
        exact mul_nonneg hC (norm_nonneg q)
  | cons s rest ih =>
    intro hE hW S hS t
    -- `recurrent (s :: rest) S = S :: recurrent rest (gdn2Step s S)`
    rw [recurrent, List.scanl_cons]
    -- границы «первого» шага
    have hρs : Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ := hE s (List.mem_cons_self ..)
    have hBs : l2 s.k * ‖s.wv‖ ≤ B := hW s (List.mem_cons_self ..)
    have hE' : ∀ s' ∈ rest, Real.exp s'.g * (1 + l2 s'.k * l2 s'.u) ≤ ρ :=
      fun s' hs' => hE s' (List.mem_cons_of_mem s hs')
    have hW' : ∀ s' ∈ rest, l2 s'.k * ‖s'.wv‖ ≤ B :=
      fun s' hs' => hW s' (List.mem_cons_of_mem s hs')
    -- оценка после первого шага — снова с константой `C`
    have hS1 : ReadoutBounded (gdn2Step s S) (B / (1 - ρ)) := by
      intro q
      have hstep := readOut_gdn2Step_le s S (B / (1 - ρ)) hC hS q
      have hmono : (B / (1 - ρ) * (Real.exp s.g * (1 + l2 s.k * l2 s.u)) + l2 s.k * ‖s.wv‖)
          ≤ B / (1 - ρ) * ρ + B := by
        have h1 : B / (1 - ρ) * (Real.exp s.g * (1 + l2 s.k * l2 s.u))
            ≤ B / (1 - ρ) * ρ := mul_le_mul_of_nonneg_left hρs hC
        linarith
      calc ‖readOut (gdn2Step s S) q‖
          ≤ (B / (1 - ρ) * (Real.exp s.g * (1 + l2 s.k * l2 s.u)) + l2 s.k * ‖s.wv‖) * ‖q‖ :=
            hstep
        _ ≤ (B / (1 - ρ) * ρ + B) * ‖q‖ :=
            mul_le_mul_of_nonneg_right hmono (norm_nonneg q)
        _ = B / (1 - ρ) * ‖q‖ := by rw [hfix]
    cases t with
    | zero => simpa using hS
    | succ t => exact ih hE' hW' (gdn2Step s S) hS1 t

end RecurrentBound

/-! ## T1.3 -/

section Main

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK]

/-- T1.3: state_bound. Если `sup_t e^{g_t}·(1+‖k_t‖‖u_t‖) ≤ ρ < 1` и `sup_t ‖k_t‖‖wv_t‖ ≤ B`,
то для любого запроса `q` и любого `t`: `‖S_tᵀ q‖ ≤ B/(1−ρ)·‖q‖`.

Нормы `k`, `u` — евклидовы (`l2`), норма `wv` — супремум (согласована с нормой на `Vec dV`).
Гипотеза сжатия записана через **точную** константу расширения erase `1 + ‖k‖‖u‖`
(см. `Warmup.erase_expand`): вариант с `√(1+‖k‖²‖u‖²)` неверен — erase может растягивать
норму вплоть до `1 + ‖k‖‖u‖`, и тогда state не ограничена при тех же `B` и `ρ`
(контрпример: ортогональные `k`, `u` с `‖k‖ = 1`, `‖u‖ = 0.5` и `e^g = 0.85` дают
`e^g√(1+‖k‖²‖u‖²) ≈ 0.95 < 1`, но фактический коэффициент роста
`e^g‖I − u kᵀ‖ ≈ 1.09 > 1`).

Гипотеза `0 ≤ ρ` сохранена из формулировки плана (в доказательстве не нужна). -/
theorem state_bound (steps : List (Step dK dV))
    (ρ B : ℝ) (_hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hE : ∀ s ∈ steps, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ)
    (hW : ∀ s ∈ steps, l2 s.k * ‖s.wv‖ ≤ B)
    (S₀ : State dK dV)
    (hS₀ : ∀ q : EuclideanSpace ℝ dK, ‖readOut S₀ q‖ ≤ (B / (1 - ρ)) * ‖q‖)
    (t : ℕ) (q : EuclideanSpace ℝ dK) :
    ‖readOut ((recurrent steps S₀).getD t 0) q‖ ≤ (B / (1 - ρ)) * ‖q‖ :=
  bounded_recurrent ρ B hρ1 hB steps hE hW S₀ hS₀ t q

/-- T1.3 в «чистой» форме плана: стартуя с нулевого state, `‖S_tᵀ q‖ ≤ B/(1−ρ)·‖q‖`
для **любого** `t` — то есть state не растёт по длине последовательности. -/
theorem state_bound_zero (steps : List (Step dK dV))
    (ρ B : ℝ) (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hE : ∀ s ∈ steps, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ)
    (hW : ∀ s ∈ steps, l2 s.k * ‖s.wv‖ ≤ B)
    (t : ℕ) (q : EuclideanSpace ℝ dK) :
    ‖readOut ((recurrent steps 0).getD t 0) q‖ ≤ (B / (1 - ρ)) * ‖q‖ := by
  have hC : 0 ≤ B / (1 - ρ) := div_nonneg hB (by linarith)
  refine state_bound steps ρ B hρ hρ1 hB hE hW 0 ?_ t q
  intro q'
  have h0 : readOut (0 : State dK dV) (q' : Vec dK) = 0 := by
    ext j
    simp [readOut]
  rw [h0, norm_zero]
  exact mul_nonneg hC (norm_nonneg q')

end Main

end SpatialIntel
