import SpatialIntel.ChunkEquiv
import SpatialIntel.Warmup

/-! Черновик: закон добавления шага в конец чанка (append-singleton law). -/

open Matrix

set_option linter.unusedSectionVars false
set_option linter.unusedFintypeInType false
set_option linter.unusedDecidableInType false

namespace SpatialIntel

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]

/-! ## Индексы расширенного чанка -/

/-- Длина расширенного чанка. -/
theorem len_append_singleton (c : Chunk dK dV) (s : Step dK dV) :
    (c ++ [s]).length = c.length + 1 := by simp

/-- Индекс старого шага в расширенном чанке. -/
def inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) : Fin (c ++ [s]).length :=
  ⟨i.val, by have h := len_append_singleton c s; omega⟩

/-- Индекс нового (последнего) шага в расширенном чанке. -/
def incLast (c : Chunk dK dV) (s : Step dK dV) : Fin (c ++ [s]).length :=
  ⟨c.length, by have h := len_append_singleton c s; omega⟩

@[simp] theorem val_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    (inc c s i).val = i.val := rfl

@[simp] theorem val_incLast (c : Chunk dK dV) (s : Step dK dV) :
    (incLast c s).val = c.length := rfl

@[simp] theorem inc_inj {c : Chunk dK dV} {s : Step dK dV} {i j : Fin c.length} :
    inc c s i = inc c s j ↔ i = j := by
  constructor
  · intro h
    exact Fin.ext (by have := congrArg Fin.val h; simpa using this)
  · intro h; rw [h]

theorem inc_ne_incLast (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    inc c s i ≠ incLast c s := by
  intro h
  have : (inc c s i).val = (incLast c s).val := by rw [h]
  simp at this
  omega

theorem incLast_ne_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    incLast c s ≠ inc c s i := (inc_ne_incLast c s i).symm

/-! ## Строки расширенного чанка -/

theorem cumDecay_append_singleton_last (c : Chunk dK dV) (s : Step dK dV) :
    cumDecay (c ++ [s]) c.length = totalDecay c + s.g := by
  unfold cumDecay totalDecay
  rw [show c.length + 1 = (c ++ [s]).length from by simp]
  rw [List.take_of_length_le (by simp)]
  simp [List.map_append, List.sum_append, add_comm]

theorem totalDecay_append_singleton (c : Chunk dK dV) (s : Step dK dV) :
    totalDecay (c ++ [s]) = totalDecay c + s.g := by
  rw [totalDecay_append, totalDecay_singleton]

theorem listGet_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    (c ++ [s]).get (inc c s i) = c.get i := by
  simp [inc, List.get_eq_getElem]

theorem listGet_incLast (c : Chunk dK dV) (s : Step dK dV) :
    (c ++ [s]).get (incLast c s) = s := by
  simp [incLast, List.get_eq_getElem]

theorem chunkKt_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    chunkKt (c ++ [s]) (inc c s i) = chunkKt c i := by
  ext a
  simp only [chunkKt, val_inc]
  rw [cumDecay_append_singleton c s i.isLt, listGet_inc]

theorem chunkKt_incLast (c : Chunk dK dV) (s : Step dK dV) :
    chunkKt (c ++ [s]) (incLast c s) = (Real.exp (totalDecay c + s.g))⁻¹ • s.k := by
  ext a
  simp only [chunkKt, val_incLast, Pi.smul_apply, smul_eq_mul]
  rw [cumDecay_append_singleton_last, listGet_incLast]

theorem chunkUt_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    chunkUt (c ++ [s]) (inc c s i) = chunkUt c i := by
  ext a
  simp only [chunkUt, val_inc]
  rw [cumDecay_append_singleton c s i.isLt, listGet_inc]

theorem chunkUt_incLast (c : Chunk dK dV) (s : Step dK dV) :
    chunkUt (c ++ [s]) (incLast c s) = Real.exp (totalDecay c + s.g) • s.u := by
  ext a
  simp only [chunkUt, val_incLast, Pi.smul_apply, smul_eq_mul]
  rw [cumDecay_append_singleton_last, listGet_incLast]

theorem chunkVal_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    chunkVal (c ++ [s]) (inc c s i) = chunkVal c i := by
  ext b
  simp [chunkVal, listGet_inc]

theorem chunkVal_incLast (c : Chunk dK dV) (s : Step dK dV) :
    chunkVal (c ++ [s]) (incLast c s) = s.wv := by
  ext b
  simp [chunkVal, listGet_incLast]

/-! ## Блоки `A` и `N` -/

theorem chunkA_inc_inc (c : Chunk dK dV) (s : Step dK dV) (i j : Fin c.length) :
    chunkA (c ++ [s]) (inc c s i) (inc c s j) = chunkA c i j := by
  simp only [chunkA, chunkUt_inc, chunkKt_inc, Fin.lt_def, val_inc]

theorem chunkA_incLast_inc (c : Chunk dK dV) (s : Step dK dV) (j : Fin c.length) :
    chunkA (c ++ [s]) (incLast c s) (inc c s j)
      = Real.exp (totalDecay c + s.g) * vdot s.u (chunkKt c j) := by
  simp only [chunkA, chunkKt_inc, chunkUt_incLast, vdot_smul_left, Fin.lt_def, val_inc,
    val_incLast]
  rw [if_pos (by simpa using j.isLt)]

theorem chunkA_inc_incLast (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    chunkA (c ++ [s]) (inc c s i) (incLast c s) = 0 := by
  simp only [chunkA, Fin.lt_def, val_inc, val_incLast]
  rw [if_neg (by simp)]

theorem chunkA_incLast_incLast (c : Chunk dK dV) (s : Step dK dV) :
    chunkA (c ++ [s]) (incLast c s) (incLast c s) = 0 := by
  simp only [chunkA, Fin.lt_def, val_incLast]
  rw [if_neg (by simp)]

theorem chunkN_A_inc_inc (c : Chunk dK dV) (s : Step dK dV) (i j : Fin c.length) :
    chunkN (chunkA (c ++ [s])) (inc c s i) (inc c s j) = chunkN (chunkA c) i j := by
  simp only [chunkN, chunkA_inc_inc, Fin.lt_def, val_inc]

theorem chunkN_A_incLast_inc (c : Chunk dK dV) (s : Step dK dV) (j : Fin c.length) :
    chunkN (chunkA (c ++ [s])) (incLast c s) (inc c s j)
      = Real.exp (totalDecay c + s.g) * vdot s.u (chunkKt c j) := by
  simp only [chunkN, chunkA_incLast_inc, Fin.lt_def, val_inc, val_incLast]
  rw [if_pos (by simpa using j.isLt)]

theorem chunkN_A_inc_incLast (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    chunkN (chunkA (c ++ [s])) (inc c s i) (incLast c s) = 0 := by
  simp only [chunkN, Fin.lt_def, val_inc, val_incLast]
  rw [if_neg (by simp)]

theorem chunkN_A_incLast_incLast (c : Chunk dK dV) (s : Step dK dV) :
    chunkN (chunkA (c ++ [s])) (incLast c s) (incLast c s) = 0 := by
  simp only [chunkN, Fin.lt_def, val_incLast]
  rw [if_neg (by simp)]

/-! ## Партия B: блок-матрица и единственность обратной -/

/-- Подъём индекса `Fin (n+1)` в индекс расширенного чанка. -/
def lift (c : Chunk dK dV) (s : Step dK dV) (i : Fin (c.length + 1)) :
    Fin (c ++ [s]).length :=
  ⟨i.val, by have h := len_append_singleton c s; omega⟩

/-- Обратный подъём. -/
def unlift (c : Chunk dK dV) (s : Step dK dV) (i : Fin (c ++ [s]).length) :
    Fin (c.length + 1) :=
  ⟨i.val, by have h := len_append_singleton c s; omega⟩

@[simp] theorem val_lift (c : Chunk dK dV) (s : Step dK dV) (i : Fin (c.length + 1)) :
    (lift c s i).val = i.val := rfl

@[simp] theorem val_unlift (c : Chunk dK dV) (s : Step dK dV)
    (i : Fin (c ++ [s]).length) : (unlift c s i).val = i.val := rfl

theorem lift_castSucc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    lift c s i.castSucc = inc c s i := by
  exact Fin.ext rfl

theorem lift_last (c : Chunk dK dV) (s : Step dK dV) :
    lift c s (Fin.last c.length) = incLast c s := by
  exact Fin.ext rfl

@[simp] theorem unlift_lift (c : Chunk dK dV) (s : Step dK dV) (i : Fin (c.length + 1)) :
    unlift c s (lift c s i) = i := by
  exact Fin.ext rfl

@[simp] theorem unlift_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    unlift c s (inc c s i) = i.castSucc := by
  exact Fin.ext rfl

@[simp] theorem unlift_incLast (c : Chunk dK dV) (s : Step dK dV) :
    unlift c s (incLast c s) = Fin.last c.length := by
  exact Fin.ext rfl

/-- Разбиение суммы по индексам расширенного чанка. -/
theorem sum_append_split {M : Type*} [AddCommMonoid M] (c : Chunk dK dV) (s : Step dK dV)
    (f : Fin (c ++ [s]).length → M) :
    (∑ k, f k) = (∑ k' : Fin c.length, f (inc c s k')) + f (incLast c s) := by
  have h1 : (∑ k, f k) = ∑ k' : Fin (c.length + 1), f (lift c s k') :=
    Fintype.sum_equiv (finCongr (len_append_singleton c s)) f (fun k' => f (lift c s k'))
      (fun x => by congr 1)
  rw [h1, Fin.sum_univ_castSucc]
  rfl

/-- Вектор `a` — последняя строка `N'`. -/
noncomputable def aRow (c : Chunk dK dV) (s : Step dK dV) : Fin c.length → ℝ :=
  fun j => Real.exp (totalDecay c + s.g) * vdot s.u (chunkKt c j)

/-- Блок-матрица `B = [[T, 0], [−aT, 1]]`. -/
noncomputable def blockB (c : Chunk dK dV) (s : Step dK dV) :
    Matrix (Fin (c ++ [s]).length) (Fin (c ++ [s]).length) ℝ :=
  fun i j =>
    Fin.lastCases
      (Fin.lastCases (1 : ℝ) (fun j' => -(∑ k : Fin c.length, aRow c s k * chunkTM c k j'))
        (unlift c s j))
      (fun i' => Fin.lastCases (0 : ℝ) (fun j' => chunkTM c i' j') (unlift c s j))
      (unlift c s i)

@[simp] theorem blockB_inc_inc (c : Chunk dK dV) (s : Step dK dV) (i j : Fin c.length) :
    blockB c s (inc c s i) (inc c s j) = chunkTM c i j := by
  simp [blockB]

@[simp] theorem blockB_inc_last (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    blockB c s (inc c s i) (incLast c s) = 0 := by
  simp [blockB]

@[simp] theorem blockB_last_inc (c : Chunk dK dV) (s : Step dK dV) (j : Fin c.length) :
    blockB c s (incLast c s) (inc c s j)
      = -(∑ k : Fin c.length, aRow c s k * chunkTM c k j) := by
  simp [blockB]

@[simp] theorem blockB_last_last (c : Chunk dK dV) (s : Step dK dV) :
    blockB c s (incLast c s) (incLast c s) = 1 := by
  simp [blockB]

/-- Нильпотентность `N` подчанка. -/
theorem chunkN_nilpotent (c : Chunk dK dV) :
    (chunkN (chunkA c)) ^ (Fintype.card (Fin c.length)) = 0 := by
  refine strictLower_nilpotent _ ?_
  intro i j hij
  simp only [chunkN, Fin.lt_def]
  rw [if_neg (by omega)]

/-- `(1 + N) * T = 1` для подчанка. -/
theorem one_add_chunkN_mul_chunkT (c : Chunk dK dV) :
    (1 + chunkN (chunkA c)) * chunkTM c = 1 :=
  nil_geom_inv _ (chunkN_nilpotent c)

/-- Главное тождество: `(1 + N') * B = 1`. -/
theorem one_add_chunkN'_mul_blockB (c : Chunk dK dV) (s : Step dK dV) :
    (1 + chunkN (chunkA (c ++ [s]))) * blockB c s = 1 := by
  ext i j
  rw [Matrix.mul_apply,
    sum_append_split c s (fun k => (1 + chunkN (chunkA (c ++ [s]))) i k * blockB c s k j)]
  have key : ∀ (i' j' : Fin (c.length + 1)),
      ((∑ k' : Fin c.length,
          (1 + chunkN (chunkA (c ++ [s]))) (lift c s i') (inc c s k')
            * blockB c s (inc c s k') (lift c s j'))
        + (1 + chunkN (chunkA (c ++ [s]))) (lift c s i') (incLast c s)
            * blockB c s (incLast c s) (lift c s j'))
      = (1 : Matrix (Fin (c ++ [s]).length) (Fin (c ++ [s]).length) ℝ)
          (lift c s i') (lift c s j') := by
    intro i' j'
    refine Fin.lastCases ?_ ?_ i'
    · refine Fin.lastCases ?_ ?_ j'
      · -- (последний, последний)
        simp only [lift_last, Matrix.add_apply, Matrix.one_apply, chunkN_A_incLast_inc,
          chunkN_A_incLast_incLast, blockB_inc_last, blockB_last_last, mul_zero,
          Finset.sum_const_zero, zero_add, inc_ne_incLast, incLast_ne_inc, ite_false, add_zero,
          mul_one, one_mul]
      · -- (последний, старый j)
        intro j
        simp only [lift_last, lift_castSucc, Matrix.add_apply, Matrix.one_apply,
          chunkN_A_incLast_inc, chunkN_A_incLast_incLast, blockB_inc_inc, blockB_last_inc,
          inc_ne_incLast, incLast_ne_inc, ite_false, ite_true, mul_zero,
          Finset.sum_const_zero, zero_add, add_zero, mul_one, one_mul]
        simp only [aRow]
        exact add_neg_cancel _
    · intro i
      refine Fin.lastCases ?_ ?_ j'
      · -- (старый i, последний)
        simp only [lift_last, lift_castSucc, Matrix.add_apply, Matrix.one_apply,
          chunkN_A_inc_incLast, chunkN_A_incLast_incLast, blockB_inc_last, blockB_last_last,
          inc_ne_incLast, incLast_ne_inc, ite_false, mul_zero, Finset.sum_const_zero, zero_add,
          mul_one, add_zero]
      · -- (старый i, старый j)
        intro j
        simp only [lift_castSucc, Matrix.add_apply, Matrix.one_apply, chunkN_A_inc_inc,
          blockB_inc_inc, blockB_inc_last, mul_zero, Finset.sum_const_zero, add_zero, one_mul,
          inc_ne_incLast, incLast_ne_inc, ite_false, inc_inj]
        rw [show (∑ x, ((if i = x then (1 : ℝ) else 0) + chunkN (chunkA c) i x)
              * chunkTM c x j) = ((1 + chunkN (chunkA c)) * chunkTM c) i j from by
          rw [Matrix.mul_apply]; simp [Matrix.add_apply, Matrix.one_apply]]
        rw [one_add_chunkN_mul_chunkT, chunkN_A_inc_incLast c s i, zero_add, zero_mul, add_zero]
        simp only [Matrix.one_apply]
  have hi : i = lift c s (unlift c s i) := by exact Fin.ext rfl
  have hj : j = lift c s (unlift c s j) := by exact Fin.ext rfl
  rw [hi, hj]
  exact key _ _

/-- `T` расширенного чанка имеет блочную форму `[[T, 0], [−aT, 1]]`. -/
theorem chunkTM_append_singleton (c : Chunk dK dV) (s : Step dK dV) :
    chunkTM (c ++ [s]) = blockB c s := by
  set A := 1 + chunkN (chunkA (c ++ [s])) with hA
  set T := chunkTM (c ++ [s]) with hT
  set B := blockB c s with hB
  have hAT : A * T = 1 := by
    rw [hA, hT]; exact nil_geom_inv _ (chunkN_nilpotent (c ++ [s]))
  have hAB : A * B = 1 := by rw [hA, hB]; exact one_add_chunkN'_mul_blockB c s
  have hunit : IsUnit A.det := by
    rw [isUnit_iff_ne_zero]
    intro h0
    have h1 : (A * T).det = 1 := by rw [hAT, Matrix.det_one]
    rw [Matrix.det_mul, h0, zero_mul] at h1
    exact one_ne_zero h1.symm
  have hTA : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul A hunit
  calc T = 1 * T := (one_mul T).symm
    _ = (A⁻¹ * A) * T := by rw [hTA]
    _ = A⁻¹ * (A * T) := by rw [Matrix.mul_assoc]
    _ = A⁻¹ * 1 := by rw [hAT]
    _ = A⁻¹ := Matrix.mul_one A⁻¹
    _ = A⁻¹ * (A * B) := by rw [hAB, Matrix.mul_one]
    _ = (A⁻¹ * A) * B := by rw [Matrix.mul_assoc]
    _ = 1 * B := by rw [hTA]
    _ = B := one_mul B

/-- Строки `W` на старых индексах не меняются. -/
theorem chunkW_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    chunkW (c ++ [s]) (inc c s i) = chunkW c i := by
  ext a
  show (∑ k, chunkTM (c ++ [s]) (inc c s i) k * chunkUt (c ++ [s]) k a)
      = ∑ k, chunkTM c i k * chunkUt c k a
  rw [sum_append_split c s
    (fun k => chunkTM (c ++ [s]) (inc c s i) k * chunkUt (c ++ [s]) k a)]
  rw [chunkTM_append_singleton]
  simp only [blockB_inc_inc, blockB_inc_last, chunkUt_inc, chunkUt_incLast, mul_zero, zero_mul,
    add_zero]

/-- Строки `U` на старых индексах не меняются. -/
theorem chunkU_inc (c : Chunk dK dV) (s : Step dK dV) (i : Fin c.length) :
    chunkU (c ++ [s]) (inc c s i) = chunkU c i := by
  ext b
  show (∑ k, chunkTM (c ++ [s]) (inc c s i) k * chunkVal (c ++ [s]) k b)
      = ∑ k, chunkTM c i k * chunkVal c k b
  rw [sum_append_split c s
    (fun k => chunkTM (c ++ [s]) (inc c s i) k * chunkVal (c ++ [s]) k b)]
  rw [chunkTM_append_singleton]
  simp only [blockB_inc_inc, blockB_inc_last, chunkVal_inc, chunkVal_incLast, mul_zero, zero_mul,
    add_zero]

/-! ## Статус

Доказано (компилируется):
* `inc`/`incLast`/`lift`/`unlift`, `sum_append_split`, все блочные леммы строк `k̃/ũ/V/A/N`;
* `one_add_chunkN'_mul_blockB` — `(1 + N') · B = 1`;
* **`chunkTM_append_singleton`** — `T' = [[T, 0], [−aT, 1]]` (ядро вехи M3);
* `chunkW_inc`, `chunkU_inc` — строки `W`/`U` на старых индексах не меняются.

Осталось (не доказано):
* `chunkW_incLast`, `chunkU_incLast` — строки нового шага;
* `chunkTransition_append_singleton` — закон добавления шага;
* `wy_chunk_outs` — общий случай выходов.
-/

end SpatialIntel
