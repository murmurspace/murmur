import SpatialIntel.Chunk
import SpatialIntel.Warmup

/-!
# Layer 2c — ChunkAppend: расширение чанка на один шаг (`c ++ [s]`).

Идея: индексы расширенного чанка — это старые индексы (`inc c s i`, `i < c.length`)
и новый последний (`incLast c s`). Всё, что нужно знать про `c ++ [s]`:

* строки `k̃`/`ũ`/`V` на старых индексах не меняются, а новая строка — это
  `k̃ₙ = e^{-σ'} • s.k`, `ũₙ = e^{σ'} • s.u`, `Vₙ = s.wv` (`σ' = totalDecay c + s.g`);
* блоки `A`/`N` расширяются как `[[A, 0], [a, 0]]`, где `a j = e^{σ'} (s.u ⬝ k̃_j)`;
* `T' = (1 + N')^{-1}` имеет блочную форму `[[T, 0], [−aT, 1]]` (`chunkTM_append_singleton`);
* отсюда строки `W`/`U` нового шага — `ũₙ − Σ_j a_j • W_j` и `wv − Σ_j a_j • U_j`
  (`chunkW_incLast`, `chunkU_incLast`);
* **`chunkTransition_append_singleton`** — закон добавления шага в конец чанка,
  он и даёт общий случай `wy_chunk_state` индукцией по списку.

Старые леммы (`inc`, `lift`, `sum_append_split`, блоки `A`/`N`, `one_add_chunkN'_mul_blockB`,
`chunkTM_append_singleton`, `chunkW_inc`, `chunkU_inc`) не менялись.
-/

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

/-! ## Тождества «сумма rank-1 строк» (подготовка к закону добавления шага) -/

/-- `Mᵀ * Y` — сумма rank-1 слагаемых по строкам `M`: `∑ i, (M i) ⊗ (Y i)`. -/
theorem transpose_mul_eq_sum_vecMulVec {ι : Type*} [Fintype ι]
    (M : Matrix ι dK ℝ) (Y : Matrix ι dV ℝ) :
    Mᵀ * Y = ∑ i, vecMulVec (M i) (Y i) := by
  ext a b
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.sum_apply, vecMulVec_apply]

/-- `u ᵥ* (∑ i, kᵢ ⊗ yᵢ) = ∑ i, (u ⬝ kᵢ) • yᵢ`. -/
theorem vecMul_sum_vecMulVec {ι : Type*} [Fintype ι]
    (u : Vec dK) (K : ι → Vec dK) (y : ι → Vec dV) :
    u ᵥ* (∑ i, vecMulVec (K i) (y i)) = ∑ i, vdot u (K i) • y i := by
  rw [Matrix.vecMul_sum]
  exact Finset.sum_congr rfl (fun i _ => vecMul_vecMulVec u (K i) (y i))

/-- Перегруппировка двойной суммы: `Σ k' (Σ k, a k * M k k') * y k' = Σ k, a k * (Σ k', M k k' * y k')`. -/
theorem sum_sum_mul_comm {ι : Type*} [Fintype ι]
    (a : ι → ℝ) (M : Matrix ι ι ℝ) (y : ι → ℝ) :
    (∑ k', (∑ k, a k * M k k') * y k') = ∑ k, a k * (∑ k', M k k' * y k') := by
  simp only [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun k' _ => mul_assoc _ _ _))

/-- `∑ j, aRow c s j • M j = e^{σ'} • (s.u ᵥ* (K̃ᵀ M))` — замена `aRow` на `vdot` и обратно. -/
theorem sum_aRow_smul (c : Chunk dK dV) (s : Step dK dV)
    (M : Matrix (Fin c.length) dV ℝ) :
    (∑ j, aRow c s j • M j)
      = Real.exp (totalDecay c + s.g) • (s.u ᵥ* ((chunkKt c)ᵀ * M)) := by
  have h1 : s.u ᵥ* ((chunkKt c)ᵀ * M) = ∑ j, vdot s.u (chunkKt c j) • M j := by
    rw [transpose_mul_eq_sum_vecMulVec]
    exact vecMul_sum_vecMulVec s.u (chunkKt c) M
  rw [h1, Finset.smul_sum]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  simp only [aRow, smul_smul]

/-- Строка нового шага в `W`. -/
theorem chunkW_incLast (c : Chunk dK dV) (s : Step dK dV) :
    chunkW (c ++ [s]) (incLast c s)
      = Real.exp (totalDecay c + s.g) • s.u
        - ∑ j : Fin c.length, aRow c s j • chunkW c j := by
  ext a
  have hRHS : (∑ j : Fin c.length, aRow c s j • chunkW c j) a
      = ∑ j, aRow c s j * (∑ x, chunkTM c j x * chunkUt c x a) := by
    rw [Finset.sum_apply]
    exact Finset.sum_congr rfl (fun j _ => by
      simp only [Pi.smul_apply, smul_eq_mul, chunkW, chunkWU, Matrix.mul_apply])
  have key : (∑ k', -(∑ k, aRow c s k * chunkTM c k k') * chunkUt c k' a)
      = -(∑ j, aRow c s j * (∑ x, chunkTM c j x * chunkUt c x a)) := by
    rw [← sum_sum_mul_comm (aRow c s) (chunkTM c) (fun x => chunkUt c x a)]
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl (fun k' _ => by ring)
  have hLHS : (∑ k, chunkTM (c ++ [s]) (incLast c s) k * chunkUt (c ++ [s]) k a)
      = -(∑ j, aRow c s j * (∑ x, chunkTM c j x * chunkUt c x a))
        + Real.exp (totalDecay c + s.g) * s.u a := by
    rw [sum_append_split c s
      (fun k => chunkTM (c ++ [s]) (incLast c s) k * chunkUt (c ++ [s]) k a),
      chunkTM_append_singleton]
    simp only [blockB_last_inc, blockB_last_last, chunkUt_inc, chunkUt_incLast, one_mul,
      Pi.smul_apply, smul_eq_mul]
    rw [key]
  show (∑ k, chunkTM (c ++ [s]) (incLast c s) k * chunkUt (c ++ [s]) k a) = _
  rw [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hRHS, hLHS]
  ring



/-- Строка нового шага в `U`. -/
theorem chunkU_incLast (c : Chunk dK dV) (s : Step dK dV) :
    chunkU (c ++ [s]) (incLast c s)
      = s.wv - ∑ j : Fin c.length, aRow c s j • chunkU c j := by
  ext b
  have hRHS : (∑ j : Fin c.length, aRow c s j • chunkU c j) b
      = ∑ j, aRow c s j * (∑ x, chunkTM c j x * chunkVal c x b) := by
    rw [Finset.sum_apply]
    exact Finset.sum_congr rfl (fun j _ => by
      simp only [Pi.smul_apply, smul_eq_mul, chunkU, chunkWU, Matrix.mul_apply])
  have key : (∑ k', -(∑ k, aRow c s k * chunkTM c k k') * chunkVal c k' b)
      = -(∑ j, aRow c s j * (∑ x, chunkTM c j x * chunkVal c x b)) := by
    rw [← sum_sum_mul_comm (aRow c s) (chunkTM c) (fun x => chunkVal c x b)]
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl (fun k' _ => by ring)
  have hLHS : (∑ k, chunkTM (c ++ [s]) (incLast c s) k * chunkVal (c ++ [s]) k b)
      = -(∑ j, aRow c s j * (∑ x, chunkTM c j x * chunkVal c x b)) + s.wv b := by
    rw [sum_append_split c s
      (fun k => chunkTM (c ++ [s]) (incLast c s) k * chunkVal (c ++ [s]) k b),
      chunkTM_append_singleton]
    simp only [blockB_last_inc, blockB_last_last, chunkVal_inc, chunkVal_incLast, one_mul]
    rw [key]
  show (∑ k, chunkTM (c ++ [s]) (incLast c s) k * chunkVal (c ++ [s]) k b) = _
  rw [Pi.sub_apply, hRHS, hLHS]
  ring

/-- Строка нового шага матрицы `M = U − W S`: она равна приращению записи шага `s`
в состоянии `S' = chunkTransition c S`, то есть `wv − e^{g} • (u ᵥ* S')`.

Именно это тождество замыкает T2.C (`ChunkEquiv.wy_chunk_outs`): выход на последней
позиции расширенного чанка — это `readOut` от `gdn2Step s S'`, а `readOut` читает `S'`
только через `e^{g} • (u ᵥ* S')`. -/
theorem chunkM_incLast (c : Chunk dK dV) (s : Step dK dV) (S : State dK dV) :
    (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) (incLast c s)
      = s.wv - Real.exp s.g • (s.u ᵥ* chunkTransition c S) := by
  have hMsum : (∑ j : Fin c.length, aRow c s j • (chunkU c - chunkW c * S) j)
      = (∑ j, aRow c s j • chunkU c j) - ∑ j, aRow c s j • (chunkW c j ᵥ* S) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun j _ => smul_sub _ _ _)
  have hM_step : (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) (incLast c s)
      = s.wv - Real.exp (totalDecay c + s.g) • (s.u ᵥ* S)
        - ∑ j, aRow c s j • (chunkU c - chunkW c * S) j := by
    have hW : (chunkW (c ++ [s]) * S) (incLast c s)
        = ((Real.exp (totalDecay c + s.g) • s.u
            - ∑ j, aRow c s j • chunkW c j) ᵥ* S) := by
      rw [show (chunkW (c ++ [s]) * S) (incLast c s)
          = (chunkW (c ++ [s]) (incLast c s)) ᵥ* S from rfl, chunkW_incLast]
    rw [show (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) (incLast c s)
        = chunkU (c ++ [s]) (incLast c s) - (chunkW (c ++ [s]) * S) (incLast c s) from rfl,
      chunkU_incLast, hW, Matrix.sub_vecMul, Matrix.smul_vecMul, Matrix.sum_vecMul]
    simp only [Matrix.smul_vecMul, hMsum]
    abel
  have hYsplit : s.u ᵥ* (S + (chunkKt c)ᵀ * (chunkU c - chunkW c * S))
      = s.u ᵥ* S + s.u ᵥ* ((chunkKt c)ᵀ * (chunkU c - chunkW c * S)) := by
    rw [Matrix.vecMul_add]
  have key : (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) (incLast c s)
      = s.wv - Real.exp (totalDecay c + s.g) •
          (s.u ᵥ* (S + (chunkKt c)ᵀ * (chunkU c - chunkW c * S))) := by
    rw [hM_step, sum_aRow_smul, hYsplit, smul_add]
    abel
  rw [key, chunkTransition, Matrix.vecMul_smul, smul_smul,
    mul_comm (Real.exp s.g) (Real.exp (totalDecay c)), ← Real.exp_add]

/-- Закон добавления шага в конец чанка (append-singleton law) для `chunkTransition`. -/
theorem chunkTransition_append_singleton (c : Chunk dK dV) (s : Step dK dV)
    (S : State dK dV) :
    chunkTransition (c ++ [s]) S = gdn2Step s (chunkTransition c S) := by
  set Mc : Matrix (Fin c.length) dV ℝ := chunkU c - chunkW c * S with hMc
  set Y : State dK dV := S + (chunkKt c)ᵀ * Mc with hY
  -- строки `M' = U' − W'·S`
  have hM_inc : ∀ j : Fin c.length,
      (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) (inc c s j) = Mc j := by
    intro j
    ext b
    simp only [Matrix.sub_apply, Matrix.mul_apply, chunkU_inc, chunkW_inc, hMc]
  have hMc_row : ∀ j : Fin c.length, Mc j = chunkU c j - chunkW c j ᵥ* S := by
    intro j
    rw [hMc]
    rfl
  have hM_last : (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) (incLast c s)
      = s.wv - Real.exp (totalDecay c + s.g) • (s.u ᵥ* Y) := by
    rw [chunkM_incLast, chunkTransition, Matrix.vecMul_smul, smul_smul, ← hY,
      mul_comm (Real.exp s.g) (Real.exp (totalDecay c)), ← Real.exp_add]
  -- разложение `K̃'ᵀ · M'`
  have hKtT : (chunkKt (c ++ [s]))ᵀ * (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S)
      = (chunkKt c)ᵀ * Mc
        + (Real.exp (totalDecay c + s.g))⁻¹ •
            vecMulVec s.k (s.wv - Real.exp (totalDecay c + s.g) • (s.u ᵥ* Y)) := by
    rw [transpose_mul_eq_sum_vecMulVec, sum_append_split c s
      (fun i => vecMulVec (chunkKt (c ++ [s]) i)
        ((chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) i))]
    simp only [chunkKt_inc, chunkKt_incLast, hM_inc, hM_last]
    rw [← Matrix.smul_vecMulVec, ← transpose_mul_eq_sum_vecMulVec]
  have hLHS : chunkTransition (c ++ [s]) S
      = Real.exp (totalDecay c + s.g) • Y
        + vecMulVec s.k (s.wv - Real.exp (totalDecay c + s.g) • (s.u ᵥ* Y)) := by
    rw [chunkTransition, totalDecay_append_singleton, hKtT, ← add_assoc, ← hY, smul_add, smul_smul,
      mul_inv_cancel₀ (Real.exp_ne_zero _), one_smul]
  have hRHS : gdn2Step s (chunkTransition c S)
      = Real.exp (totalDecay c + s.g) • Y
        + vecMulVec s.k (s.wv - Real.exp (totalDecay c + s.g) • (s.u ᵥ* Y)) := by
    rw [gdn2Step, erase, chunkTransition, ← hY]
    rw [smul_smul, mul_comm (Real.exp s.g) (Real.exp (totalDecay c)), ← Real.exp_add]
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.vecMulVec_mul, Matrix.vecMul_smul, vecMulVec_smul]
    rw [vecMulVec_sub, vecMulVec_smul]
    abel
  rw [hLHS, hRHS]

/-! ## Статус

Доказано (компилируется):
* `inc`/`incLast`/`lift`/`unlift`, `sum_append_split`, все блочные леммы строк `k̃/ũ/V/A/N`;
* `one_add_chunkN'_mul_blockB` — `(1 + N') · B = 1`;
* **`chunkTM_append_singleton`** — `T' = [[T, 0], [−aT, 1]]` (ядро вехи M3);
* `chunkW_inc`, `chunkU_inc` — строки `W`/`U` на старых индексах не меняются;
* **`chunkW_incLast`**, **`chunkU_incLast`** — строки нового шага:
  `W'_n = ũ_n − Σ_j a_j • W_j`, `U'_n = wv − Σ_j a_j • U_j`;
* **`chunkM_incLast`** — строка нового шага матрицы `M = U − W S`:
  `M'_n = wv − e^{g} • (u ᵥ* chunkTransition c S)` (приращение записи шага `s`);
* **`chunkTransition_append_singleton`** — закон добавления шага в конец:
  `chunkTransition (c ++ [s]) S = gdn2Step s (chunkTransition c S)`.

Из последнего в `ChunkEquiv.lean` индукцией по списку (`List.reverseRecOn`) получается
`wy_chunk_state` — общий случай T2.B.

`chunkM_incLast` вместе с `chunkKt_inc`/`chunkU_inc`/`chunkW_inc` даёт в `ChunkEquiv.lean`
закон добавления шага для **выходов** (`chunkOuts_append_singleton`, `chunkOut_incLast`),
из которого индукцией получается общий случай T2.C — `wy_chunk_outs`.
-/

end SpatialIntel
