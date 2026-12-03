import Mathlib
import SpatialIntel.Chunk
import SpatialIntel.FpBounds

/-!
# Layer 5c — SmoothClamp: гладкое ограничение decay и обобщение L9

Черновик (проверка имён/тактик).
-/

open Matrix

set_option linter.unusedSectionVars false

namespace SpatialIntel

/-! ## Часть 1: softplus -/

/-- Устойчивая форма `softplus`, ровно как в Rust (`math/decay.rs::softplus`):
`S(y) = max(y, 0) + ln(1 + e^{-|y|})`. -/
noncomputable def softplus (y : ℝ) : ℝ := max y 0 + Real.log (1 + Real.exp (-|y|))

/-- Тождество устойчивости: `max(y,0) + ln(1 + e^{-|y|}) = ln(1 + e^y)`. -/
theorem softplus_eq_log (y : ℝ) : softplus y = Real.log (1 + Real.exp y) := by
  unfold softplus
  rcases le_or_gt 0 y with h | h
  · have habs : |y| = y := abs_of_nonneg h
    have hmax : max y 0 = y := max_eq_left h
    have hpos : 0 < Real.exp y := Real.exp_pos y
    have h1 : 1 + Real.exp (-y) = (1 + Real.exp y) / Real.exp y := by
      rw [Real.exp_neg]
      field_simp
      ring
    rw [habs, hmax, h1, Real.log_div (by positivity) (ne_of_gt hpos), Real.log_exp]
    ring
  · have habs : |y| = -y := abs_of_neg h
    rw [habs, neg_neg, max_eq_right h.le]
    simp

/-- `softplus` положителен. -/
theorem softplus_pos (y : ℝ) : 0 < softplus y := by
  rw [softplus_eq_log]
  refine Real.log_pos ?_
  have := Real.exp_pos y
  linarith

/-- `softplus` строго возрастает. -/
theorem softplus_strictMono : StrictMono softplus := by
  intro a b hab
  rw [softplus_eq_log a, softplus_eq_log b,
    Real.log_lt_log_iff (by positivity) (by positivity)]
  have := Real.exp_pos a
  have h := Real.exp_lt_exp.mpr hab
  linarith

/-- **Шаг 1 ширины колена:** `S(y) - S(y-1) < 1` — сводится к `1 < e`. -/
theorem softplus_sub_softplus_lt_one (y : ℝ) : softplus y - softplus (y - 1) < 1 := by
  have hpos1 : (0:ℝ) < 1 + Real.exp y := by positivity
  have hpos2 : (0:ℝ) < 1 + Real.exp (y - 1) := by positivity
  rw [softplus_eq_log y, softplus_eq_log (y - 1), ← Real.log_div hpos1.ne' hpos2.ne']
  have hratio : (1 + Real.exp y) / (1 + Real.exp (y - 1)) < Real.exp 1 := by
    rw [div_lt_iff₀ hpos2]
    have e1 : Real.exp y = Real.exp 1 * Real.exp (y - 1) := by
      rw [← Real.exp_add]; ring_nf
    have hone : (1:ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    rw [e1]; nlinarith
  calc Real.log ((1 + Real.exp y) / (1 + Real.exp (y - 1)))
      < Real.log (Real.exp 1) := Real.log_lt_log (by positivity) hratio
    _ = 1 := Real.log_exp 1

/-- **Шаг 2 ширины колена:** `0 < S(y) - S(y-1)` — строгая монотонность. -/
theorem softplus_sub_softplus_pos (y : ℝ) : 0 < softplus y - softplus (y - 1) :=
  sub_pos.mpr (softplus_strictMono (by linarith))

/-- **Неравенство колена:** `0 < S(y) - S(y-1) < 1`. -/
theorem softplus_sub_softplus_mem (y : ℝ) :
    0 < softplus y - softplus (y - 1) ∧ softplus y - softplus (y - 1) < 1 :=
  ⟨softplus_sub_softplus_pos y, softplus_sub_softplus_lt_one y⟩

/-! ## Часть 2: гладкое ограничение -/

/-- Гладкое ограничение `x` интервалом `(lo, hi)` — ровно формула Rust
(`si-core/src/math/decay.rs::soft_clamp`, `si-model/.../gdn2::soft_clamp`):
`g = lo + range·[S(β(x−lo)) − S(β(x−hi))]`, `range = hi − lo`, `β = 1/range`. -/
noncomputable def softClamp (lo hi x : ℝ) : ℝ :=
  lo + (hi - lo) * (softplus ((hi - lo)⁻¹ * (x - lo)) - softplus ((hi - lo)⁻¹ * (x - hi)))

/-- Аргументы `softClamp` сдвинуты ровно на 1: `β(x−hi) = β(x−lo) − 1`. -/
theorem softClamp_arg {lo hi : ℝ} (h : lo < hi) (x : ℝ) :
    (hi - lo)⁻¹ * (x - hi) = (hi - lo)⁻¹ * (x - lo) - 1 := by
  have hne : hi - lo ≠ 0 := by linarith
  field_simp
  ring

/-- **Инвариант гладкого clamp: значение строго внутри `(lo, hi)`.** -/
theorem softClamp_mem {lo hi : ℝ} (h : lo < hi) (x : ℝ) :
    lo < softClamp lo hi x ∧ softClamp lo hi x < hi := by
  have hpos : 0 < hi - lo := by linarith
  have hmem := softplus_sub_softplus_mem ((hi - lo)⁻¹ * (x - lo))
  have harg := softClamp_arg h x
  rw [softClamp, harg]
  constructor
  · have := mul_pos hpos hmem.1
    linarith
  · have := mul_lt_mul_of_pos_left hmem.2 hpos
    rw [mul_one] at this
    linarith

/-- Следствие для decay: при `hi ≤ 0` значение отрицательно. -/
theorem softClamp_neg {lo hi : ℝ} (h : lo < hi) (hhi : hi ≤ 0) (x : ℝ) :
    softClamp lo hi x < 0 :=
  lt_of_lt_of_le (softClamp_mem h x).2 hhi

/-- **`|g| ≤ |lo|`**: из `lo < g < hi ≤ 0` следует `|g| < |lo|`. -/
theorem softClamp_abs_lt {lo hi : ℝ} (h : lo < hi) (hhi : hi ≤ 0) (x : ℝ) :
    |softClamp lo hi x| < |lo| := by
  have hmem := softClamp_mem h x
  have hloneg : lo < 0 := lt_of_lt_of_le h hhi
  rw [abs_of_neg (lt_of_lt_of_le hmem.2 hhi), abs_of_neg hloneg]
  linarith [hmem.1]

/-- **`|g| ≤ |lo|`** в форме `≤` (для цепочек оценок). -/
theorem softClamp_abs_le {lo hi : ℝ} (h : lo < hi) (hhi : hi ≤ 0) (x : ℝ) :
    |softClamp lo hi x| ≤ |lo| :=
  (softClamp_abs_lt h hhi x).le

/-! ## Часть 3: производная и монотонность (градиент decay-ветки живой) -/

/-- Сигмоида `σ(x) = (1 + e^{-x})⁻¹`. -/
noncomputable def sigmoid (x : ℝ) : ℝ := (1 + Real.exp (-x))⁻¹

theorem sigmoid_eq (x : ℝ) : sigmoid x = Real.exp x / (1 + Real.exp x) := by
  unfold sigmoid
  rw [Real.exp_neg]
  field_simp
  ring

theorem sigmoid_pos (x : ℝ) : 0 < sigmoid x := by
  unfold sigmoid
  positivity

theorem sigmoid_lt_one (x : ℝ) : sigmoid x < 1 := by
  rw [sigmoid_eq, div_lt_one (by positivity)]
  linarith [Real.exp_pos x]

theorem sigmoid_strictMono : StrictMono sigmoid := by
  intro a b hab
  have hlt : 1 + Real.exp (-b) < 1 + Real.exp (-a) := by
    have := Real.exp_lt_exp.mpr (show -b < -a by linarith)
    linarith
  unfold sigmoid
  exact (inv_lt_inv₀ (by positivity) (by positivity)).mpr hlt

/-- Производная `softplus` равна сигмоиде (в любой точке). -/
theorem hasDerivAt_softplus (y : ℝ) : HasDerivAt softplus (sigmoid y) y := by
  have hlog : HasDerivAt (fun z : ℝ => Real.log (1 + Real.exp z))
      (Real.exp y / (1 + Real.exp y)) y := by
    have h1 : HasDerivAt (fun z : ℝ => 1 + Real.exp z) (Real.exp y) y :=
      (Real.hasDerivAt_exp y).const_add 1
    simpa [Function.comp_def] using h1.log (by positivity)
  have hfun : softplus = fun z : ℝ => Real.log (1 + Real.exp z) := funext softplus_eq_log
  rw [hfun, sigmoid_eq]
  exact hlog

/-- **Производная smooth-clamp:** `d/dx softClamp = σ(β(x−lo)) − σ(β(x−hi))`. -/
theorem hasDerivAt_softClamp {lo hi : ℝ} (h : lo < hi) (x : ℝ) :
    HasDerivAt (softClamp lo hi)
      (sigmoid ((hi - lo)⁻¹ * (x - lo)) - sigmoid ((hi - lo)⁻¹ * (x - hi))) x := by
  have hne : hi - lo ≠ 0 := by linarith
  have hpos : (0:ℝ) < (hi - lo)⁻¹ := by
    have : (0:ℝ) < hi - lo := by linarith
    positivity
  have h1 : HasDerivAt (fun y : ℝ => (hi - lo)⁻¹ * (y - lo)) ((hi - lo)⁻¹) x := by
    simpa using ((hasDerivAt_id x).sub_const lo).const_mul ((hi - lo)⁻¹)
  have h2 : HasDerivAt (fun y : ℝ => (hi - lo)⁻¹ * (y - hi)) ((hi - lo)⁻¹) x := by
    simpa using ((hasDerivAt_id x).sub_const hi).const_mul ((hi - lo)⁻¹)
  have hd1 : HasDerivAt (fun y : ℝ => softplus ((hi - lo)⁻¹ * (y - lo)))
      ((hi - lo)⁻¹ * sigmoid ((hi - lo)⁻¹ * (x - lo))) x := by
    have h := (hasDerivAt_softplus ((hi - lo)⁻¹ * (x - lo))).comp x h1
    simpa [Function.comp_def, mul_comm] using h
  have hd2 : HasDerivAt (fun y : ℝ => softplus ((hi - lo)⁻¹ * (y - hi)))
      ((hi - lo)⁻¹ * sigmoid ((hi - lo)⁻¹ * (x - hi))) x := by
    have h := (hasDerivAt_softplus ((hi - lo)⁻¹ * (x - hi))).comp x h2
    simpa [Function.comp_def, mul_comm] using h
  have hd := (((hd1.sub hd2).const_mul (hi - lo)).const_add lo)
  convert hd using 1
  · funext z
    simp only [softClamp, Pi.sub_apply]
  · field_simp

/-- **Градиент живой:** производная smooth-clamp строго положительна всюду. -/
theorem softClamp_deriv_pos {lo hi : ℝ} (h : lo < hi) (x : ℝ) :
    0 < deriv (softClamp lo hi) x := by
  rw [(hasDerivAt_softClamp h x).deriv]
  have hpos : (0:ℝ) < (hi - lo)⁻¹ := by
    have : (0:ℝ) < hi - lo := by linarith
    positivity
  have hlt : (hi - lo)⁻¹ * (x - hi) < (hi - lo)⁻¹ * (x - lo) := by nlinarith
  have := sigmoid_strictMono hlt
  linarith

/-- Производная не равна нулю (следствие для оптимизации: decay обучается). -/
theorem softClamp_deriv_ne_zero {lo hi : ℝ} (h : lo < hi) (x : ℝ) :
    deriv (softClamp lo hi) x ≠ 0 :=
  ne_of_gt (softClamp_deriv_pos h x)

/-- Производная ограничена сверху единицей. -/
theorem softClamp_deriv_lt_one {lo hi : ℝ} (h : lo < hi) (x : ℝ) :
    deriv (softClamp lo hi) x < 1 := by
  rw [(hasDerivAt_softClamp h x).deriv]
  have := sigmoid_lt_one ((hi - lo)⁻¹ * (x - lo))
  have := sigmoid_pos ((hi - lo)⁻¹ * (x - hi))
  linarith

/-- **Smooth-clamp строго возрастает** (монотонность отображения `x ↦ g`). -/
theorem softClamp_strictMono {lo hi : ℝ} (h : lo < hi) : StrictMono (softClamp lo hi) :=
  strictMono_of_deriv_pos (softClamp_deriv_pos h)

/-! ## Часть 4: операторная норма `‖·‖_∞` как `SubmultNorm` (для L9) -/

section NormInf

/-- Операторная норма `‖A‖_∞ = max_i Σ_j |A_ij|` (mathlib: `Matrix.linfty_opNorm`) как
`SubmultNorm`: ровно тот класс норм, для которого сформулирована L9 в `FpBounds.lean`. -/
noncomputable def linftySubmultNorm (n : ℕ) [NeZero n] :
    SubmultNorm (Matrix (Fin n) (Fin n) ℝ) :=
  letI := Matrix.linftyOpNormedAddCommGroup (m := Fin n) (n := Fin n) (α := ℝ)
  letI : NormSMulClass ℝ (Matrix (Fin n) (Fin n) ℝ) := Matrix.linftyOpNormSMulClass
  letI := Matrix.linftyOpNormedRing (n := Fin n) (α := ℝ)
  haveI : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp (Nat.pos_of_ne_zero (NeZero.ne n))
  { nrm := fun A => ‖A‖
    nonneg := fun A => norm_nonneg A
    add_le := fun A B => norm_add_le A B
    smul := fun c A => norm_smul c A
    mul_le := fun A B => Matrix.linfty_opNorm_mul A B
    one_le := by
      have h : ‖(1 : Matrix (Fin n) (Fin n) ℝ)‖ = 1 := norm_one
      rw [h] }

end NormInf

/-! ## Часть 5: decay-множители чанка при smooth-clamp -/

section ChunkDecay

variable {dK dV : Type*} [Fintype dK] [Fintype dV]

/-- Покомпонентная свёртка модулей: `Σ_a |x a| · |y a|`. -/
noncomputable def absDot (x y : dK → ℝ) : ℝ := ∑ a, |x a| * |y a|

/-- `|x ⬝ y| ≤ Σ_a |x a||y a|`. -/
theorem abs_vdot_le_absDot (x y : dK → ℝ) : |vdot x y| ≤ absDot x y := by
  rw [vdot, absDot]
  calc |∑ a, x a * y a| ≤ ∑ a, |x a * y a| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ a, |x a| * |y a| := by simp [abs_mul]

/-- Сумма списка элементов из `[lo, 0]` лежит в `[len·lo, 0]`. -/
theorem list_sum_mem (l : List ℝ) {lo : ℝ} (h : ∀ x ∈ l, lo ≤ x ∧ x ≤ 0) :
    (l.length : ℝ) * lo ≤ l.sum ∧ l.sum ≤ 0 := by
  induction l with
  | nil => simp
  | cons a t ih =>
      obtain ⟨ha1, ha2⟩ := h a (by simp)
      obtain ⟨ht1, ht2⟩ := ih (fun x hx => h x (by simp [hx]))
      simp only [List.length_cons, List.sum_cons]
      push_cast
      constructor <;> nlinarith

/-- Сумма неположительных элементов неположительна. -/
theorem list_sum_nonpos (l : List ℝ) (h : ∀ x ∈ l, x ≤ 0) : l.sum ≤ 0 := by
  induction l with
  | nil => simp
  | cons a t ih =>
      have ha : a ≤ 0 := h a (by simp)
      have ht : t.sum ≤ 0 := ih (fun x hx => h x (by simp [hx]))
      simpa using add_le_add ha ht

/-- **`|σ_i| ≤ len·|lo|`**: префиксная сумма decay-ов из `[lo, 0]` (следствие smooth-clamp). -/
theorem cumDecay_mem (c : Chunk dK dV) {lo : ℝ} (h : ∀ s ∈ c, lo ≤ s.g ∧ s.g ≤ 0) (i : ℕ) :
    ((c.take (i + 1)).length : ℝ) * lo ≤ cumDecay c i ∧ cumDecay c i ≤ 0 := by
  have hmap : ∀ x ∈ List.map (fun s : Step dK dV => s.g) (c.take (i + 1)), lo ≤ x ∧ x ≤ 0 := by
    intro x hx
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hx
    exact h s (List.mem_of_mem_take hs)
  have key := list_sum_mem (List.map (fun s : Step dK dV => s.g) (c.take (i + 1))) hmap
  simpa [cumDecay, List.length_map] using key

/-- Неположительность префиксной суммы decay-ов. -/
theorem cumDecay_le_zero (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0) (i : ℕ) :
    cumDecay c i ≤ 0 := by
  have hmap : ∀ x ∈ List.map (fun s : Step dK dV => s.g) (c.take (i + 1)), x ≤ 0 := by
    intro x hx
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hx
    exact h s (List.mem_of_mem_take hs)
  have key := list_sum_nonpos (List.map (fun s : Step dK dV => s.g) (c.take (i + 1))) hmap
  simpa [cumDecay] using key

/-- Приращение префиксной суммы — сумма decay-ов «хвоста». -/
theorem cumDecay_eq_add (c : Chunk dK dV) {j i : ℕ} (hji : j ≤ i) :
    cumDecay c i = cumDecay c j + (((c.take (i + 1)).drop (j + 1)).map (fun s => s.g)).sum := by
  unfold cumDecay
  have htake : (c.take (i + 1)).take (j + 1) = c.take (j + 1) := by
    rw [List.take_take, Nat.min_eq_left (by omega)]
  calc ((c.take (i + 1)).map (fun s => s.g)).sum
      = (((c.take (i + 1)).take (j + 1)).map (fun s => s.g)).sum
        + (((c.take (i + 1)).drop (j + 1)).map (fun s => s.g)).sum := by
        rw [← List.sum_append, ← List.map_append, List.take_append_drop]
    _ = ((c.take (j + 1)).map (fun s => s.g)).sum
        + (((c.take (i + 1)).drop (j + 1)).map (fun s => s.g)).sum := by rw [htake]

/-- **`σ_i − σ_j ≤ 0` при `j ≤ i`**: decay только убывает. -/
theorem cumDecay_diff_le_zero (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0) {j i : ℕ} (hji : j ≤ i) :
    cumDecay c i - cumDecay c j ≤ 0 := by
  rw [cumDecay_eq_add c hji]
  have hmap : ∀ x ∈ List.map (fun s : Step dK dV => s.g) ((c.take (i + 1)).drop (j + 1)), x ≤ 0 := by
    intro x hx
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hx
    exact h s (List.mem_of_mem_take (List.mem_of_mem_drop hs))
  have : (List.map (fun s : Step dK dV => s.g) ((c.take (i + 1)).drop (j + 1))).sum ≤ 0 :=
    list_sum_nonpos _ hmap
  linarith

/-- **`|σ_i| ≤ n·|lo|`** для чанка длины `n`. -/
theorem cumDecay_abs_le (c : Chunk dK dV) {lo : ℝ} (hlo : lo ≤ 0)
    (h : ∀ s ∈ c, lo ≤ s.g ∧ s.g ≤ 0) (i : ℕ) :
    |cumDecay c i| ≤ (c.length : ℝ) * |lo| := by
  obtain ⟨h1, h2⟩ := cumDecay_mem c h i
  have hlen : ((c.take (i + 1)).length : ℝ) ≤ (c.length : ℝ) := by
    have h : (c.take (i + 1)).length ≤ c.length := by
      rw [List.length_take]
      exact Nat.min_le_right _ _
    exact_mod_cast h
  have habs : |lo| = -lo := abs_of_nonpos hlo
  rw [abs_of_nonpos h2, habs]
  nlinarith

end ChunkDecay

/-! ## Часть 6: множители `e^{±σ}`, KKT-матрица и L9 для smooth-clamp -/

section ExpMul

variable {dK dV : Type*} [Fintype dK] [Fintype dV]

/-- `e^{σ_i} ≤ 1`: decay только сжимает. -/
theorem exp_cumDecay_le_one (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0) (i : ℕ) :
    Real.exp (cumDecay c i) ≤ 1 := by
  rw [← Real.exp_zero]
  exact Real.exp_le_exp.mpr (cumDecay_le_zero c h i)

/-- `(e^{σ_i})⁻¹ ≤ e^{n·|lo|}` — ровно тот множитель, который должен помещаться в f32. -/
theorem inv_exp_cumDecay_le (c : Chunk dK dV) {lo : ℝ} (hlo : lo ≤ 0)
    (h : ∀ s ∈ c, lo ≤ s.g ∧ s.g ≤ 0) (i : ℕ) :
    (Real.exp (cumDecay c i))⁻¹ ≤ Real.exp ((c.length : ℝ) * |lo|) := by
  rw [← Real.exp_neg]
  refine Real.exp_le_exp.mpr ?_
  have h1 := cumDecay_abs_le c hlo h i
  have h2 := neg_le_abs (cumDecay c i)
  linarith

/-- Модуль `ũ`: `|e^{σ_i} u_i| = e^{σ_i}|u_i|`. -/
theorem abs_chunkUt (c : Chunk dK dV) (i : Fin c.length) (a : dK) :
    |chunkUt c i a| = Real.exp (cumDecay c i) * |(c.get i).u a| := by
  simp only [chunkUt, abs_mul, abs_of_pos (Real.exp_pos _)]

/-- Модуль `k̃`: `|e^{−σ_j} k_j| = (e^{σ_j})⁻¹|k_j|`. -/
theorem abs_chunkKt (c : Chunk dK dV) (j : Fin c.length) (a : dK) :
    |chunkKt c j a| = (Real.exp (cumDecay c j))⁻¹ * |(c.get j).k a| := by
  simp only [chunkKt, abs_mul]
  rw [abs_of_pos (by positivity)]

/-- `|k̃_{j,a}| ≤ e^{n|lo|}·|k_{j,a}|`. -/
theorem chunkKt_abs_le (c : Chunk dK dV) {lo : ℝ} (hlo : lo ≤ 0)
    (h : ∀ s ∈ c, lo ≤ s.g ∧ s.g ≤ 0) (j : Fin c.length) (a : dK) :
    |chunkKt c j a| ≤ Real.exp ((c.length : ℝ) * |lo|) * |(c.get j).k a| := by
  rw [abs_chunkKt]
  exact mul_le_mul_of_nonneg_right (inv_exp_cumDecay_le c hlo h j) (abs_nonneg _)

/-- `|ũ_{i,a}| ≤ |u_{i,a}|`. -/
theorem chunkUt_abs_le (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0) (i : Fin c.length) (a : dK) :
    |chunkUt c i a| ≤ |(c.get i).u a| := by
  rw [abs_chunkUt]
  exact mul_le_of_le_one_left (abs_nonneg _) (exp_cumDecay_le_one c h i)

/-- **KKT-элемент не растёт от decay:** `|A_ij| ≤ Σ_a |u_ia||k_ja|` при `j < i`
(множитель `e^{σ_i−σ_j} ≤ 1` выпадает). -/
theorem chunkA_abs_le (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0)
    {i j : Fin c.length} (hji : j < i) :
    |chunkA c i j| ≤ absDot (c.get i).u (c.get j).k := by
  have hstep : ∀ a, |chunkUt c i a| * |chunkKt c j a| ≤ |(c.get i).u a| * |(c.get j).k a| := by
    intro a
    have hexp : Real.exp (cumDecay c i) * (Real.exp (cumDecay c j))⁻¹
        = Real.exp (cumDecay c i - cumDecay c j) := by
      rw [Real.exp_sub, div_eq_mul_inv]
    have hle : Real.exp (cumDecay c i) * (Real.exp (cumDecay c j))⁻¹ ≤ 1 := by
      rw [hexp, ← Real.exp_zero]
      exact Real.exp_le_exp.mpr (cumDecay_diff_le_zero c h hji.le)
    have hu : (0:ℝ) ≤ |(c.get i).u a| := abs_nonneg _
    have hk : (0:ℝ) ≤ |(c.get j).k a| := abs_nonneg _
    rw [abs_chunkUt, abs_chunkKt]
    calc Real.exp (cumDecay c i) * |(c.get i).u a| *
          ((Real.exp (cumDecay c j))⁻¹ * |(c.get j).k a|)
        = (Real.exp (cumDecay c i) * (Real.exp (cumDecay c j))⁻¹) *
          (|(c.get i).u a| * |(c.get j).k a|) := by ring
      _ ≤ 1 * (|(c.get i).u a| * |(c.get j).k a|) :=
          mul_le_mul_of_nonneg_right hle (mul_nonneg hu hk)
      _ = |(c.get i).u a| * |(c.get j).k a| := one_mul _
  rw [chunkA]
  simp only [ite_eq_left hji]
  refine le_trans (abs_vdot_le_absDot (chunkUt c i) (chunkKt c j)) ?_
  rw [absDot, absDot]
  exact Finset.sum_le_sum (fun a _ => hstep a)

/-- То же для `N = tril(A, −1)` (нули на диагонали и выше). -/
theorem chunkN_abs_le (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0) (i j : Fin c.length) :
    |chunkN (chunkA c) i j| ≤ absDot (c.get i).u (c.get j).k := by
  by_cases hji : i > j
  · rw [chunkN]
    simp only [ite_eq_left hji]
    exact chunkA_abs_le c h hji
  · rw [chunkN]
    simp only [ite_eq_right hji, abs_zero]
    exact Finset.sum_nonneg (fun a _ => mul_nonneg (abs_nonneg _) (abs_nonneg _))

/-- `Σ_a |x_a||y_a| ≤ dK·U·K` при `|x_a| ≤ U`, `|y_a| ≤ K`. -/
theorem absDot_le (x y : dK → ℝ) {K U : ℝ} (hU0 : 0 ≤ U) (_hK0 : 0 ≤ K)
    (hx : ∀ a, |x a| ≤ U) (hy : ∀ a, |y a| ≤ K) :
    absDot x y ≤ (Fintype.card dK : ℝ) * U * K := by
  rw [absDot]
  calc ∑ a, |x a| * |y a| ≤ ∑ _a : dK, U * K :=
        Finset.sum_le_sum (fun a _ => mul_le_mul (hx a) (hy a) (abs_nonneg _) hU0)
    _ = (Fintype.card dK : ℝ) * (U * K) := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    _ = (Fintype.card dK : ℝ) * U * K := by ring

/-- Строчная сумма `Σ_j |N_ij| ≤ dK·U·K·n`. -/
theorem chunkN_row_le (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0) {K U : ℝ}
    (hU0 : 0 ≤ U) (hK0 : 0 ≤ K)
    (hK : ∀ i a, |(c.get i).k a| ≤ K) (hU : ∀ i a, |(c.get i).u a| ≤ U)
    (i : Fin c.length) :
    ∑ j, |chunkN (chunkA c) i j| ≤ (Fintype.card dK : ℝ) * U * K * (c.length : ℝ) := by
  calc ∑ j, |chunkN (chunkA c) i j|
      ≤ ∑ _j : Fin c.length, (Fintype.card dK : ℝ) * U * K :=
        Finset.sum_le_sum (fun j _ =>
          le_trans (chunkN_abs_le c h i j) (absDot_le _ _ hU0 hK0 (hU i) (hK j)))
    _ = (c.length : ℝ) * ((Fintype.card dK : ℝ) * U * K) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ = (Fintype.card dK : ℝ) * U * K * (c.length : ℝ) := by ring

/-! ### Операторная норма `‖·‖_∞` как функция (без неоднозначности инстансов) -/

/-- Операторная норма `‖A‖_∞ = max_i Σ_j |A_ij|` — та же, что `Matrix.linfty_opNorm`. -/
noncomputable def opNorm {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : ℝ :=
  letI := Matrix.linftyOpNormedAddCommGroup (m := Fin n) (n := Fin n) (α := ℝ)
  ‖A‖

/-- Максимум строчных `L¹`-норм в `ℝ≥0` (для пустого индекса — `0`, `OrderBot`).
Записано через `NNReal`: нотация `ℝ≥0` — scoped (`open scoped NNReal`), и без него
`ℝ≥0` разбирается как `ℝ ≥ 0`. -/
noncomputable def rowSup {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : NNReal :=
  (Finset.univ : Finset (Fin n)).sup (fun i => ∑ j : Fin n, ‖A i j‖₊)

theorem opNorm_eq_rowSup {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) :
    opNorm A = (rowSup A : ℝ) := by
  unfold opNorm rowSup
  let _ := Matrix.linftyOpNormedAddCommGroup (m := Fin n) (n := Fin n) (α := ℝ)
  exact Matrix.linfty_opNorm_def A

theorem opNorm_nonneg {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : 0 ≤ opNorm A := by
  unfold opNorm
  let _ := Matrix.linftyOpNormedAddCommGroup (m := Fin n) (n := Fin n) (α := ℝ)
  exact norm_nonneg A

/-- `‖N‖_∞ ≤ dK·U·K·n` для KKT-матрицы чанка с decay из `[lo, 0]`. -/
theorem chunkN_opNorm_le (c : Chunk dK dV) (h : ∀ s ∈ c, s.g ≤ 0) {K U : ℝ}
    (hU0 : 0 ≤ U) (hK0 : 0 ≤ K)
    (hK : ∀ i a, |(c.get i).k a| ≤ K) (hU : ∀ i a, |(c.get i).u a| ≤ U) :
    opNorm (chunkN (chunkA c)) ≤ (Fintype.card dK : ℝ) * U * K * (c.length : ℝ) := by
  have hM : (0:ℝ) ≤ (Fintype.card dK : ℝ) * U * K * (c.length : ℝ) :=
    mul_nonneg (mul_nonneg (mul_nonneg (Nat.cast_nonneg _) hU0) hK0) (Nat.cast_nonneg _)
  rw [opNorm_eq_rowSup]
  have hle : rowSup (chunkN (chunkA c))
      ≤ NNReal.mk ((Fintype.card dK : ℝ) * U * K * (c.length : ℝ)) hM := by
    unfold rowSup
    refine Finset.sup_le (fun i _ => ?_)
    rw [← NNReal.coe_le_coe]
    simpa using chunkN_row_le c h hU0 hK0 hK hU i
  simpa using NNReal.coe_le_coe.mpr hle

/-! ### L9: граница роста `T` при заданной границе `‖N‖` -/

/-- **L9 (обобщённая форма, `SubmultNorm`):** при `‖N‖ ≤ q` верно
`‖chunkT N‖ ≤ Σ_{l<n} q^l`. -/
theorem solve_bound_of_nrm_le {n : ℕ}
    (ρ : SubmultNorm (Matrix (Fin n) (Fin n) ℝ)) (N : Matrix (Fin n) (Fin n) ℝ) {q : ℝ}
    (hN : ρ.nrm N ≤ q) :
    ρ.nrm (chunkT N) ≤ ∑ l ∈ Finset.range n, q ^ l := by
  have hq : 0 ≤ q := le_trans (ρ.nonneg N) hN
  have h1 : ρ.nrm (chunkT N) ≤ ∑ l ∈ Finset.range n, ρ.nrm N ^ l := by
    simpa [chunkT, Fintype.card_fin] using ρ.nrm_geom_sum_le N n
  have h2 : ∑ l ∈ Finset.range n, ρ.nrm N ^ l ≤ ∑ l ∈ Finset.range n, q ^ l :=
    Finset.sum_le_sum (fun l _ => pow_le_pow_left₀ (ρ.nonneg N) hN l)
  exact le_trans h1 h2

/-- `nrm` нормы `‖·‖_∞` из `linftySubmultNorm` — это ровно `opNorm` (по определению). -/
theorem opNorm_eq_linftySubmultNorm {n : ℕ} [NeZero n] (A : Matrix (Fin n) (Fin n) ℝ) :
    opNorm A = (linftySubmultNorm n).nrm A := rfl

/-- **L9 в исходной форме (`FpBounds.solve_bound`) — предельный случай `q = ‖N‖`:**
граница берётся по самой норме `N`, никаких дополнительных гипотез. -/
theorem solve_bound_of_nrm {n : ℕ}
    (ρ : SubmultNorm (Matrix (Fin n) (Fin n) ℝ)) (N : Matrix (Fin n) (Fin n) ℝ) :
    ρ.nrm (chunkT N) ≤ ∑ l ∈ Finset.range n, ρ.nrm N ^ l :=
  solve_bound_of_nrm_le ρ N le_rfl

/-- **L9-smooth (операторная норма):** `‖chunkT N‖_∞ ≤ Σ_{l<n} q^l` при `‖N‖_∞ ≤ q`. -/
theorem opNorm_chunkT_le {n : ℕ} (N : Matrix (Fin n) (Fin n) ℝ) {q : ℝ}
    (hN : opNorm N ≤ q) :
    opNorm (chunkT N) ≤ ∑ l ∈ Finset.range n, q ^ l := by
  by_cases hn : n = 0
  · subst hn
    rw [opNorm_eq_rowSup]
    simp [rowSup]
  · have _ : NeZero n := ⟨hn⟩
    have key := solve_bound_of_nrm_le (linftySubmultNorm n) N (q := q)
      (by rw [← opNorm_eq_linftySubmultNorm N]; exact hN)
    rwa [← opNorm_eq_linftySubmultNorm (chunkT N)] at key

/-- **L9 (предельный случай обобщения):** `‖chunkT N‖_∞ ≤ Σ_{l<n} ‖N‖_∞^l` — это ровно
`opNorm_chunkT_le` при `q = ‖N‖_∞`, т.е. исходная L9 из `FpBounds.solve_bound`. -/
theorem l9_opNorm {n : ℕ} (N : Matrix (Fin n) (Fin n) ℝ) :
    opNorm (chunkT N) ≤ ∑ l ∈ Finset.range n, opNorm N ^ l :=
  opNorm_chunkT_le N le_rfl

end ExpMul

end SpatialIntel
