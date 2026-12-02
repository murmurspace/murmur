import Mathlib
import SpatialIntel.DeltaRule
import SpatialIntel.Chunk
import SpatialIntel.ChunkAppend

/-!
# Layer 2b — ChunkEquiv: ГЛАВНАЯ ТЕОРЕМА chunked_eq_recurrent (декомпозиция A/B/C).

Структура (LEAN_PLAN.md §2):

* **T2.A** `chunk_grouping` — scanl по `flatMap` чанков = последовательная композиция
  внутричанковых scanl-ов (`List.scanl_append` / `List.foldl_append`).
* **T2.B** `wy_chunk_state` — `chunkTransition` чанка = токенный `foldl gdn2Step`.
  Вехи: **M1** (`C=1`, доказано), **M2** (`C=2`, доказано), общий `C` — доказано индукцией
  по списку через закон добавления шага `chunkTransition_append_singleton`
  (`ChunkAppend.lean`).
* **T2.C** `wy_chunk_outs` — попарные intra-chunk выходы совпадают с рекуррентными.
  Вехи: **M1** (`C=1`, `wy_chunk_outs_len1`), **M2** (`C=2`,
  `ChunkOuts.wy_chunk_outs_len2`), общий `C` — доказано той же индукцией по списку через
  закон добавления шага для выходов (`chunkOuts_append_singleton`, см. раздел «Общий
  случай T2.C»): выходы старого префикса не меняются (`chunkOut_inc`), а выход нового шага
  — это `readOut` состояния после него (`chunkOut_incLast`), потому что строка
  `M'_n = U'_n − W'_n S` нового шага равна приращению записи `wv − e^g • (u ᵥ* S')`
  (`ChunkAppend.chunkM_incLast`). На весь прогон T2.C поднята как
  `chunked_outs_eq_recurrent`.
* **T2.MAIN** `chunked_eq_recurrent` — `A ∘ B ∘ C`.

Ориентация state (DeltaRule.lean): `S : Matrix dK dV ℝ`, шаг
`S ↦ (I − k uᵀ)(e^g • S) + k wvᵀ`, выход `o = Sᵀ q`.
-/

open Matrix

set_option linter.unusedSectionVars false
set_option linter.unusedFintypeInType false
set_option linter.unusedDecidableInType false

namespace SpatialIntel

variable {dK dV dW : Type*} [Fintype dK] [Fintype dV] [Fintype dW]
  [DecidableEq dK] [DecidableEq dV]

/-! ## Вспомогательные леммы о векторах и матрицах -/

/-- Матрица `Fin 1`-строки из вектора (позволяет единообразно писать чанк длины 1). -/
def rowOf {ι : Type*} (w : ι → ℝ) : Matrix (Fin 1) ι ℝ := fun _ a => w a

@[simp] theorem rowOf_apply {ι : Type*} (w : ι → ℝ) (a : ι) : rowOf w 0 a = w a := rfl

@[simp] theorem rowOf_smul {ι : Type*} (c : ℝ) (w : ι → ℝ) : rowOf (c • w) = c • rowOf w := by
  ext i a; fin_cases i; simp [rowOf]

@[simp] theorem rowOf_sub {ι : Type*} (a b : ι → ℝ) : rowOf (a - b) = rowOf a - rowOf b := by
  ext i c; fin_cases i; simp [rowOf]

/-- `stateAct w S` — это `w ᵥ* S` (по определению). -/
theorem stateAct_eq_vecMul (w : Vec dK) (S : State dK dV) : stateAct w S = w ᵥ* S := rfl

/-- `readOut` — это `vecMul`: `Sᵀ q = q ᵥ* S`. -/
theorem readOut_eq_vecMul (S : State dK dV) (q : Vec dK) : readOut S q = q ᵥ* S := by
  ext j
  simp only [readOut, Matrix.vecMul, dotProduct]
  exact Finset.sum_congr rfl (fun i _ => mul_comm _ _)

/-- `readOut` аддитивен по state. -/
theorem readOut_add (A B : State dK dV) (q : Vec dK) :
    readOut (A + B) q = readOut A q + readOut B q := by
  ext j
  simp only [readOut, Matrix.add_apply, Pi.add_apply]
  rw [Finset.sum_congr rfl (fun i _ => add_mul _ _ _), Finset.sum_add_distrib]

/-- `readOut` однороден по state. -/
theorem readOut_smul (a : ℝ) (A : State dK dV) (q : Vec dK) :
    readOut (a • A) q = a • readOut A q := by
  ext j
  simp only [readOut, Matrix.smul_apply, smul_eq_mul, Pi.smul_apply, Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- `readOut` от `Kᵀ · Y` — сумма rank-1 строк:
`q ⬝ (Kᵀ Y) = Σ_i (q ⬝ K_i) • Y_i`. -/
theorem readOut_transpose_mul {ι : Type*} [Fintype ι] (K : Matrix ι dK ℝ)
    (Y : Matrix ι dV ℝ) (q : Vec dK) :
    readOut (Kᵀ * Y) q = ∑ i, vdot q (K i) • Y i := by
  rw [readOut_eq_vecMul, transpose_mul_eq_sum_vecMulVec]
  exact vecMul_sum_vecMulVec q K Y

/-- `vecMulVec k u * M = vecMulVec k (u ᵥ* M)` — rank-1 матрица × матрица. -/
theorem vecMulVec_mul (k : Vec dK) (u : Vec dV) (M : Matrix dV dW ℝ) :
    vecMulVec k u * M = vecMulVec k (u ᵥ* M) := by
  ext i j
  simp only [Matrix.mul_apply, vecMulVec_apply]
  show ∑ x, k i * u x * M x j = k i * ∑ x, u x * M x j
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun x _ => by ring)

/-- `(rowOf k)ᵀ * M = vecMulVec k (M 0)`. -/
theorem rowOf_transpose_mul (k : Vec dK) (M : Matrix (Fin 1) dW ℝ) :
    (rowOf k)ᵀ * M = vecMulVec k (fun c => M 0 c) := by
  ext i j
  simp [Matrix.mul_apply, Fin.sum_univ_one, vecMulVec_apply]

/-- `rowOf w * M = rowOf (w ᵥ* M)`. -/
theorem rowOf_mul (w : Vec dK) (M : Matrix dK dW ℝ) : rowOf w * M = rowOf (w ᵥ* M) := by
  ext i b
  fin_cases i
  simp only [Matrix.mul_apply, Fin.sum_univ_one, rowOf]
  rfl

/-- `(A − B) ᵥ* S = A ᵥ* S − B ᵥ* S`. -/
theorem sub_vecMul (A B : Vec dK) (S : Matrix dK dV ℝ) :
    (A - B) ᵥ* S = A ᵥ* S - B ᵥ* S := by
  ext b
  simp only [Pi.sub_apply, Matrix.vecMul, dotProduct]
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun x _ => sub_mul (A x) (B x) (S x b))

/-- `vecMulVec k (z₁ + z₂) = vecMulVec k z₁ + vecMulVec k z₂`. -/
theorem vecMulVec_add (k : Vec dK) (z₁ z₂ : Vec dV) :
    vecMulVec k (z₁ + z₂) = vecMulVec k z₁ + vecMulVec k z₂ := by
  ext i j
  simp [vecMulVec_apply, mul_add]

/-- `q ᵥ* (k wvᵀ) = (q ⬝ k) • wv` — readout rank-1 матрицы. -/
theorem vecMul_vecMulVec (q k : Vec dK) (z : Vec dV) :
    q ᵥ* vecMulVec k z = vdot q k • z := by
  ext b
  simp only [Matrix.vecMul, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, vdot]
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl (fun x _ => by ring)

/-- Один шаг GDN-2 в rank-1 форме: `e^g • S + k ⊗ (wv − e^g (u ᵥ* S))`. -/
theorem gdn2Step_eq_rank_one (s : Step dK dV) (S : State dK dV) :
    gdn2Step s S = Real.exp s.g • S + vecMulVec s.k (s.wv - Real.exp s.g • (s.u ᵥ* S)) := by
  simp only [gdn2Step, erase]
  rw [Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul, Matrix.vecMul_smul, sub_add_eq_add_sub,
    add_sub_assoc, ← vecMulVec_sub]

/-! ## Веха M1: чанк из одного шага -/

theorem chunkTM_singleton (s : Step dK dV) : chunkTM [s] = 1 := by
  simp [chunkTM, chunkT]

theorem chunkW_singleton (s : Step dK dV) : chunkW [s] = chunkUt [s] := by
  simp [chunkW, chunkWU, chunkTM_singleton]

theorem chunkU_singleton (s : Step dK dV) : chunkU [s] = chunkVal [s] := by
  simp [chunkU, chunkWU, chunkTM_singleton]

theorem chunkKt_singleton (s : Step dK dV) :
    chunkKt [s] = (Real.exp s.g)⁻¹ • rowOf s.k := by
  ext i a; fin_cases i; simp [chunkKt, cumDecay, rowOf]

theorem chunkUt_singleton (s : Step dK dV) : chunkUt [s] = Real.exp s.g • rowOf s.u := by
  ext i a; fin_cases i; simp [chunkUt, cumDecay, rowOf]

theorem chunkVal_singleton (s : Step dK dV) : chunkVal [s] = rowOf s.wv := by
  ext i b; fin_cases i; simp [chunkVal, rowOf]

@[simp] theorem chunkKt_row1 (s : Step dK dV) (a : dK) :
    chunkKt [s] 0 a = (Real.exp s.g)⁻¹ * s.k a := by
  simp [chunkKt, cumDecay]

@[simp] theorem chunkUt_row1 (s : Step dK dV) (a : dK) :
    chunkUt [s] 0 a = Real.exp s.g * s.u a := by
  simp [chunkUt, cumDecay]

@[simp] theorem chunkVal_row1 (s : Step dK dV) (b : dV) : chunkVal [s] 0 b = s.wv b := by
  simp [chunkVal]

/-- **T2.B, веха M1** (`C = 1`): `chunkTransition` одного шага = `gdn2Step`. -/
theorem wy_chunk_state_len1 (s : Step dK dV) (S : State dK dV) :
    chunkTransition [s] S = gdn2Step s S := by
  have key : chunkTransition [s] S
      = Real.exp s.g • S + vecMulVec s.k (s.wv - Real.exp s.g • (s.u ᵥ* S)) := by
    rw [chunkTransition, chunkW_singleton, chunkU_singleton, totalDecay_singleton,
      chunkKt_singleton, chunkUt_singleton, chunkVal_singleton, Matrix.transpose_smul,
      Matrix.smul_mul, Matrix.smul_mul, rowOf_mul, ← rowOf_smul, ← rowOf_sub,
      rowOf_transpose_mul, smul_add, smul_smul, mul_inv_cancel₀ (Real.exp_ne_zero s.g), one_smul]
    rfl
  exact key.trans (gdn2Step_eq_rank_one s S).symm

/-- **T2.C, веха M1** (`C = 1`): выход единственного шага чанка. -/
theorem wy_chunk_outs_len1 (s : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOut [s] q S 0 = readOut (gdn2Step s S) q := by
  have hz : chunkVal [s] 0 - stateAct (chunkUt [s] 0) S
      = s.wv - Real.exp s.g • (s.u ᵥ* S) := by
    ext b
    simp only [chunkVal_row1, chunkUt_row1, Pi.sub_apply, stateAct, Pi.smul_apply, smul_eq_mul]
    congr 1
    rw [show (s.u ᵥ* S) b = ∑ x, s.u x * S x b from rfl, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun x _ => by ring)
  have hK : vdot (chunkKt [s] 0) q = (Real.exp s.g)⁻¹ * vdot s.k q := by
    have h : chunkKt [s] 0 = (Real.exp s.g)⁻¹ • s.k := by
      ext a; simp
    rw [h, vdot_smul_left]
  have hout : chunkOut [s] q S 0
      = Real.exp s.g • (readOut S q + vdot (chunkKt [s] 0) q •
          (s.wv - Real.exp s.g • (s.u ᵥ* S))) := by
    have hσ : cumDecay [s] ((0 : Fin 1) : ℕ) = s.g := by simp [cumDecay]
    simp only [chunkOut, hσ, chunkU_singleton, chunkW_singleton]
    have hsum : (∑ x : Fin 1, if x ≤ (0 : Fin 1) then
          vdot (chunkKt [s] x) q • (chunkVal [s] x - stateAct (chunkUt [s] x) S) else 0)
        = vdot (chunkKt [s] 0) q • (s.wv - Real.exp s.g • (s.u ᵥ* S)) := by
      simp [hz]
    exact congrArg (fun t => Real.exp s.g • (readOut S q + t)) hsum
  rw [hout, hK, gdn2Step_eq_rank_one]
  simp only [readOut_eq_vecMul, Matrix.vecMul_add, Matrix.vecMul_smul, vecMul_vecMulVec]
  rw [smul_add, smul_smul, vdot_comm s.k q]
  congr 1
  rw [← mul_assoc, mul_inv_cancel₀ (Real.exp_ne_zero s.g), one_mul]

/-! ## T2.A: группировка чанков -/

@[simp] theorem recurrent_eq_scanl (c : Chunk dK dV) (S : State dK dV) :
    recurrent c S = List.scanl (fun S s => gdn2Step s S) S c := rfl

/-- Токенный `foldl` по конкатенации чанков = `foldl` по чанкам (`List.foldl_append`). -/
theorem foldl_flatMap_chunks (cs : List (Chunk dK dV)) (S₀ : State dK dV) :
    (cs.flatMap id).foldl (fun S s => gdn2Step s S) S₀
      = cs.foldl (fun S c => c.foldl (fun S s => gdn2Step s S) S) S₀ := by
  induction cs generalizing S₀ with
  | nil => rfl
  | cons c cs ih => rw [List.flatMap_cons, List.foldl_append, ih]; rfl

/-- Последний элемент накопителя списка состояний — состояние после чанков. -/
theorem getLast?_foldl_chunks (cs : List (Chunk dK dV)) (acc : List (State dK dV))
    (S default : State dK dV) (hacc : acc.getLast? = some S) :
    (cs.foldl (fun (acc : List (State dK dV)) c =>
        acc ++ recurrent c (acc.getLast? |>.getD default)) acc).getLast?
      = some (cs.foldl (fun S c => c.foldl (fun S s => gdn2Step s S) S) S) := by
  induction cs generalizing acc S with
  | nil => simpa using hacc
  | cons c cs ih =>
    rw [List.foldl_cons]
    have hstep : acc ++ recurrent c (acc.getLast? |>.getD default) = acc ++ recurrent c S := by
      rw [hacc]; rfl
    rw [hstep]
    refine ih (acc := acc ++ recurrent c S) (S := c.foldl (fun S s => gdn2Step s S) S) ?_
    rw [List.getLast?_append, recurrent_eq_scanl, List.getLast?_scanl]
    rfl

/-- T2.A: группировка чанков — scanl по конкатенации. -/
theorem chunk_grouping (cs : List (Chunk dK dV)) (S₀ : State dK dV) :
    (recurrent (cs.flatMap id) S₀).getLast? =
      (cs.foldl (fun (acc : List (State dK dV)) c =>
        acc ++ recurrent c (acc.getLast? |>.getD S₀)) [S₀]).getLast? := by
  rw [recurrent_eq_scanl, List.getLast?_scanl, foldl_flatMap_chunks]
  exact (getLast?_foldl_chunks cs [S₀] S₀ S₀ rfl).symm

/-! ## Веха M2: чанк из двух шагов

Для `C = 2` UT-преобразование считается явно: `T = Σ_{l<2} (−N)^l = 1 − A`
(нильпотентность не нужна — старшая степень в сумме равна 1), поэтому
`W = Ũ − A·Ũ`, `U = V − A·V`, и `A` имеет единственный ненулевой вход `A 1 0`.
-/

theorem chunkN_len2 (s₀ s₁ : Step dK dV) : chunkN (chunkA [s₀, s₁]) = chunkA [s₀, s₁] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [chunkN, chunkA]

theorem chunkTM_len2 (s₀ s₁ : Step dK dV) : chunkTM [s₀, s₁] = 1 - chunkA [s₀, s₁] := by
  have h : chunkT (chunkN (chunkA [s₀, s₁])) = 1 + -chunkN (chunkA [s₀, s₁]) := by
    simp [chunkT, Finset.sum_range_succ]
  rw [chunkTM, h, chunkN_len2, sub_eq_add_neg]

theorem chunkW_len2_mat (s₀ s₁ : Step dK dV) :
    chunkW [s₀, s₁] = chunkUt [s₀, s₁] - chunkA [s₀, s₁] * chunkUt [s₀, s₁] := by
  show chunkTM [s₀, s₁] * chunkUt [s₀, s₁] = _
  rw [chunkTM_len2, Matrix.sub_mul, Matrix.one_mul]

theorem chunkU_len2_mat (s₀ s₁ : Step dK dV) :
    chunkU [s₀, s₁] = chunkVal [s₀, s₁] - chunkA [s₀, s₁] * chunkVal [s₀, s₁] := by
  show chunkTM [s₀, s₁] * chunkVal [s₀, s₁] = _
  rw [chunkTM_len2, Matrix.sub_mul, Matrix.one_mul]

theorem chunkA_len2_10 (s₀ s₁ : Step dK dV) :
    chunkA [s₀, s₁] 1 0 = vdot (chunkUt [s₀, s₁] 1) (chunkKt [s₀, s₁] 0) := by
  simp [chunkA]

theorem chunkA_len2_01 (s₀ s₁ : Step dK dV) : chunkA [s₀, s₁] 0 1 = 0 := by simp [chunkA]
theorem chunkA_len2_00 (s₀ s₁ : Step dK dV) : chunkA [s₀, s₁] 0 0 = 0 := by simp [chunkA]
theorem chunkA_len2_11 (s₀ s₁ : Step dK dV) : chunkA [s₀, s₁] 1 1 = 0 := by simp [chunkA]

theorem chunkVal_len2_zero (s₀ s₁ : Step dK dV) : chunkVal [s₀, s₁] 0 = s₀.wv := by
  ext b; simp [chunkVal]

theorem chunkVal_len2_one (s₀ s₁ : Step dK dV) : chunkVal [s₀, s₁] 1 = s₁.wv := by
  ext b; simp [chunkVal]

theorem chunkUt_len2_zero (s₀ s₁ : Step dK dV) :
    chunkUt [s₀, s₁] 0 = Real.exp s₀.g • s₀.u := by
  ext a; simp [chunkUt, cumDecay]

theorem chunkUt_len2_one (s₀ s₁ : Step dK dV) :
    chunkUt [s₀, s₁] 1 = Real.exp (s₀.g + s₁.g) • s₁.u := by
  ext a; simp [chunkUt, cumDecay]

theorem chunkKt_len2_zero (s₀ s₁ : Step dK dV) :
    chunkKt [s₀, s₁] 0 = (Real.exp s₀.g)⁻¹ • s₀.k := by
  ext a; simp [chunkKt, cumDecay]

theorem chunkKt_len2_one (s₀ s₁ : Step dK dV) :
    chunkKt [s₀, s₁] 1 = (Real.exp (s₀.g + s₁.g))⁻¹ • s₁.k := by
  ext a; simp [chunkKt, cumDecay]

theorem chunkW_len2_row0 (s₀ s₁ : Step dK dV) (a : dK) :
    chunkW [s₀, s₁] 0 a = chunkUt [s₀, s₁] 0 a := by
  rw [chunkW_len2_mat, Matrix.sub_apply, Matrix.mul_apply]
  show chunkUt [s₀, s₁] 0 a - ∑ j : Fin 2, chunkA [s₀, s₁] 0 j * chunkUt [s₀, s₁] j a
    = chunkUt [s₀, s₁] 0 a
  rw [Fin.sum_univ_two, chunkA_len2_00, chunkA_len2_01]
  ring

theorem chunkW_len2_row1 (s₀ s₁ : Step dK dV) (a : dK) :
    chunkW [s₀, s₁] 1 a = chunkUt [s₀, s₁] 1 a
      - vdot (chunkUt [s₀, s₁] 1) (chunkKt [s₀, s₁] 0) * chunkUt [s₀, s₁] 0 a := by
  rw [chunkW_len2_mat, Matrix.sub_apply, Matrix.mul_apply]
  show chunkUt [s₀, s₁] 1 a - ∑ j : Fin 2, chunkA [s₀, s₁] 1 j * chunkUt [s₀, s₁] j a
    = chunkUt [s₀, s₁] 1 a
      - vdot (chunkUt [s₀, s₁] 1) (chunkKt [s₀, s₁] 0) * chunkUt [s₀, s₁] 0 a
  rw [Fin.sum_univ_two, chunkA_len2_10, chunkA_len2_11]
  ring

theorem chunkU_len2_row0 (s₀ s₁ : Step dK dV) (b : dV) : chunkU [s₀, s₁] 0 b = s₀.wv b := by
  rw [chunkU_len2_mat, Matrix.sub_apply, Matrix.mul_apply]
  show chunkVal [s₀, s₁] 0 b - ∑ j : Fin 2, chunkA [s₀, s₁] 0 j * chunkVal [s₀, s₁] j b
    = s₀.wv b
  rw [Fin.sum_univ_two, chunkA_len2_00, chunkA_len2_01, chunkVal_len2_zero]
  simp

theorem chunkU_len2_row1 (s₀ s₁ : Step dK dV) (b : dV) :
    chunkU [s₀, s₁] 1 b
      = s₁.wv b - vdot (chunkUt [s₀, s₁] 1) (chunkKt [s₀, s₁] 0) * s₀.wv b := by
  rw [chunkU_len2_mat, Matrix.sub_apply, Matrix.mul_apply]
  show chunkVal [s₀, s₁] 1 b - ∑ j : Fin 2, chunkA [s₀, s₁] 1 j * chunkVal [s₀, s₁] j b
    = s₁.wv b - vdot (chunkUt [s₀, s₁] 1) (chunkKt [s₀, s₁] 0) * s₀.wv b
  rw [Fin.sum_univ_two, chunkA_len2_10, chunkA_len2_11, chunkVal_len2_zero, chunkVal_len2_one]
  ring

/-- `K̃ᵀ * Y` при `C = 2` — сумма двух rank-1 слагаемых. -/
theorem transpose_mul_fin2 (M : Matrix (Fin 2) dK ℝ) (Y : Matrix (Fin 2) dV ℝ) :
    Mᵀ * Y = vecMulVec (fun a => M 0 a) (fun b => Y 0 b) +
      vecMulVec (fun a => M 1 a) (fun b => Y 1 b) := by
  ext i j
  simp only [Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply, vecMulVec_apply,
    Matrix.add_apply]

/-- Строка произведения `M * S` — это `(строка M) ᵥ* S`. -/
theorem row_mul_eq (M : Matrix (Fin 2) dK ℝ) (S : State dK dV) (k : Fin 2) :
    (fun b => (M * S) k b) = (fun a => M k a) ᵥ* S := rfl

/-- `ae` для чанка длины 2: `A 1 0 = e^{g₁}(u₁ ⬝ k₀)`. -/
theorem ae_len2 (s₀ s₁ : Step dK dV) :
    vdot (chunkUt [s₀, s₁] 1) (chunkKt [s₀, s₁] 0)
      = Real.exp s₁.g * vdot s₁.u s₀.k := by
  rw [chunkUt_len2_one, chunkKt_len2_zero, vdot_smul_left, vdot_smul_right]
  have h : Real.exp (s₀.g + s₁.g) * (Real.exp s₀.g)⁻¹ = Real.exp s₁.g := by
    rw [Real.exp_add]
    field_simp
  calc Real.exp (s₀.g + s₁.g) * ((Real.exp s₀.g)⁻¹ * vdot s₁.u s₀.k)
      = Real.exp (s₀.g + s₁.g) * (Real.exp s₀.g)⁻¹ * vdot s₁.u s₀.k := by ring
    _ = Real.exp s₁.g * vdot s₁.u s₀.k := by rw [h]

/-- Строка `0` матрицы `M = U − W·S` для `C = 2`: `wv₀ − e^{g₀}•(u₀ ᵥ* S)`. -/
theorem chunkM_len2_zero (s₀ s₁ : Step dK dV) (S : State dK dV) :
    (fun b => (chunkU [s₀, s₁] - chunkW [s₀, s₁] * S) 0 b)
      = s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S) := by
  have hW0 : (fun a => chunkW [s₀, s₁] 0 a) = Real.exp s₀.g • s₀.u := by
    ext a; rw [chunkW_len2_row0, chunkUt_len2_zero]
  ext b
  change chunkU [s₀, s₁] 0 b - (chunkW [s₀, s₁] * S) 0 b
    = (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S)) b
  rw [show (chunkW [s₀, s₁] * S) 0 b = ((fun a => chunkW [s₀, s₁] 0 a) ᵥ* S) b from rfl,
    hW0, Matrix.smul_vecMul, chunkU_len2_row0]
  try rfl

/-- Строка `1` матрицы `M = U − W·S` для `C = 2`
(с `ae = e^{g₁}(u₁ ⬝ k₀)`; см. `ae_len2`). -/
theorem chunkM_len2_one (s₀ s₁ : Step dK dV) (S : State dK dV) :
    (fun b => (chunkU [s₀, s₁] - chunkW [s₀, s₁] * S) 1 b)
      = s₁.wv - Real.exp (s₀.g + s₁.g) • (s₁.u ᵥ* S)
        - (Real.exp s₁.g * vdot s₁.u s₀.k) • (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S)) := by
  have hae := ae_len2 s₀ s₁
  have hW1 : (fun a => chunkW [s₀, s₁] 1 a)
      = Real.exp (s₀.g + s₁.g) • s₁.u
        - (Real.exp s₁.g * vdot s₁.u s₀.k) • (Real.exp s₀.g • s₀.u) := by
    ext a
    show chunkW [s₀, s₁] 1 a
      = (Real.exp (s₀.g + s₁.g) • s₁.u
        - (Real.exp s₁.g * vdot s₁.u s₀.k) • (Real.exp s₀.g • s₀.u)) a
    rw [chunkW_len2_row1, hae, chunkUt_len2_one, chunkUt_len2_zero]
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    try ring
  ext b
  change chunkU [s₀, s₁] 1 b - (chunkW [s₀, s₁] * S) 1 b
    = (s₁.wv - Real.exp (s₀.g + s₁.g) • (s₁.u ᵥ* S)
        - (Real.exp s₁.g * vdot s₁.u s₀.k) • (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S))) b
  rw [show (chunkW [s₀, s₁] * S) 1 b = ((fun a => chunkW [s₀, s₁] 1 a) ᵥ* S) b from rfl,
    hW1]
  simp only [sub_vecMul, Matrix.smul_vecMul, chunkU_len2_row1, hae, Pi.sub_apply,
    Pi.smul_apply, smul_eq_mul]
  try ring_nf

/-- `vdot (k̃₀) q` для `C = 2`. -/
theorem vdot_chunkKt_len2_zero (s₀ s₁ : Step dK dV) (q : Vec dK) :
    vdot (chunkKt [s₀, s₁] 0) q = (Real.exp s₀.g)⁻¹ * vdot s₀.k q := by
  rw [chunkKt_len2_zero, vdot_smul_left]

/-- `vdot (k̃₁) q` для `C = 2`. -/
theorem vdot_chunkKt_len2_one (s₀ s₁ : Step dK dV) (q : Vec dK) :
    vdot (chunkKt [s₀, s₁] 1) q = (Real.exp (s₀.g + s₁.g))⁻¹ * vdot s₁.k q := by
  rw [chunkKt_len2_one, vdot_smul_left]

/-- **T2.B, веха M2** (`C = 2`): два шага чанка = два `gdn2Step`. -/
theorem wy_chunk_state_len2 (s₀ s₁ : Step dK dV) (S : State dK dV) :
    chunkTransition [s₀, s₁] S = gdn2Step s₁ (gdn2Step s₀ S) := by
  have hKt0 := chunkKt_len2_zero s₀ s₁
  have hKt1 := chunkKt_len2_one s₀ s₁
  have hUt0 := chunkUt_len2_zero s₀ s₁
  have hUt1 := chunkUt_len2_one s₀ s₁
  have hV0 := chunkVal_len2_zero s₀ s₁
  have hV1 := chunkVal_len2_one s₀ s₁
  have hae := ae_len2 s₀ s₁
  -- строки `W`
  have hW0 : (fun a => chunkW [s₀, s₁] 0 a) = Real.exp s₀.g • s₀.u := by
    ext a; rw [chunkW_len2_row0, hUt0]
  have hW1 : (fun a => chunkW [s₀, s₁] 1 a)
      = Real.exp (s₀.g + s₁.g) • s₁.u
        - (Real.exp s₁.g * vdot s₁.u s₀.k) • (Real.exp s₀.g • s₀.u) := by
    ext a
    show chunkW [s₀, s₁] 1 a
      = (Real.exp (s₀.g + s₁.g) • s₁.u
        - (Real.exp s₁.g * vdot s₁.u s₀.k) • (Real.exp s₀.g • s₀.u)) a
    rw [chunkW_len2_row1, hae, hUt1, hUt0]
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  -- строки `M = U − W S`
  have hM0 := chunkM_len2_zero s₀ s₁ S
  have hM1 := chunkM_len2_one s₀ s₁ S
  -- разложение `chunkTransition` в rank-1 сумму
  have htr : chunkTransition [s₀, s₁] S
      = Real.exp (s₀.g + s₁.g) • S
        + Real.exp s₁.g • vecMulVec s₀.k (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S))
        + vecMulVec s₁.k (s₁.wv - Real.exp (s₀.g + s₁.g) • (s₁.u ᵥ* S)
            - (Real.exp s₁.g * vdot s₁.u s₀.k) • (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S))) := by
    rw [chunkTransition]
    have htd : totalDecay [s₀, s₁] = s₀.g + s₁.g := by simp [totalDecay]
    rw [htd, transpose_mul_fin2, hM0, hM1, hKt0, hKt1, smul_vecMulVec, smul_vecMulVec,
      smul_add, smul_add, smul_smul, smul_smul]
    have h1 : Real.exp (s₀.g + s₁.g) * (Real.exp s₀.g)⁻¹ = Real.exp s₁.g := by
      rw [Real.exp_add]; field_simp
    have h2 : Real.exp (s₀.g + s₁.g) * (Real.exp (s₀.g + s₁.g))⁻¹ = 1 :=
      mul_inv_cancel₀ (Real.exp_ne_zero _)
    rw [h1, h2, one_smul]
    abel
  -- разложение правой части
  have hrs : gdn2Step s₁ (gdn2Step s₀ S)
      = Real.exp (s₀.g + s₁.g) • S
        + Real.exp s₁.g • vecMulVec s₀.k (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S))
        + vecMulVec s₁.k (s₁.wv - Real.exp (s₀.g + s₁.g) • (s₁.u ᵥ* S)
            - (Real.exp s₁.g * vdot s₁.u s₀.k) • (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S))) := by
    have hvec : s₁.u ᵥ* (Real.exp s₀.g • S + vecMulVec s₀.k (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S)))
        = Real.exp s₀.g • (s₁.u ᵥ* S)
          + vdot s₁.u s₀.k • (s₀.wv - Real.exp s₀.g • (s₀.u ᵥ* S)) := by
      rw [Matrix.vecMul_add, Matrix.vecMul_smul, vecMul_vecMulVec]
    rw [gdn2Step_eq_rank_one (s := s₁), gdn2Step_eq_rank_one (s := s₀), hvec]
    simp only [vecMulVec_sub, vecMulVec_add, vecMulVec_smul, smul_add, smul_sub, smul_smul,
      vdot_comm s₁.u s₀.k, Real.exp_add]
    module
  rw [htr, hrs]

/-! **T2.C, веха M2** (`C = 2`) доказана в `SpatialIntel/ChunkOuts.lean`
как `ChunkOuts.wy_chunk_outs_len2` (файл импортирует этот модуль, поэтому обратная
ссылка здесь невозможна). -/

/-! ## Общий случай T2.B (`wy_chunk_state`)

Общий `C` получается из **закона добавления шага в конец чанка**
`chunkTransition_append_singleton` (`ChunkAppend.lean`) тривиальной индукцией по списку
(`List.reverseRecOn`): чанк восстанавливается как `[]` или `c' ++ [s]`, а
`List.foldl` по конкатенации распадается на `foldl` по `c'` и один `gdn2Step`.

Этого достаточно, потому что сам закон append-singleton доказан ровно на том блоке
инфраструктуры, который был намечен ниже: блочная форма `T' = [[T, 0], [−aT, 1]]`
(`chunkTM_append_singleton`), строки нового шага `W'_n`/`U'_n` (`chunkW_incLast`,
`chunkU_incLast`) и переписывание `T'Ũ'`/`T'V'` в rank-1 сумму. Никаких `Matrix.inv`,
`fromBlocks`-алгебры и индукции по степеням нильпотентной матрицы не понадобилось:
роль «строки `n`» играет `blockB_last_*`, а суммирование по `Fin (n+1)` расщепляется
через `sum_append_split`.
-/

/-- Переход по пустому чанку: state не меняется. -/
@[simp] theorem chunkTransition_nil (S : State dK dV) :
    chunkTransition ([] : Chunk dK dV) S = S := by
  simp [chunkTransition]

/-- T2.B: chunkTransition чанка = fold токенных шагов внутри чанка. -/
theorem wy_chunk_state (c : Chunk dK dV) (S : State dK dV) :
    chunkTransition c S = c.foldl (fun S' s => gdn2Step s S') S := by
  induction c using List.reverseRecOn generalizing S with
  | nil => simp
  | append_singleton c s ih =>
    rw [chunkTransition_append_singleton, List.foldl_append, ih]
    rfl

/-! ## Общий случай T2.C (`wy_chunk_outs`)

Общий `C` получается той же индукцией по списку (`List.reverseRecOn`), что и T2.B, но
законом добавления шага теперь для **выходов**. Разложение по последнему шагу опирается
на три блока (все — из `ChunkAppend.lean`):

* строки старого префикса не меняются (`chunkKt_inc`, `chunkU_inc`, `chunkW_inc`), как и
  префиксные decay-суммы (`cumDecay_append_singleton`); отсюда `chunkOut_inc` — выход на
  любой старой позиции расширенного чанка тот же;
* строка `M' = U' − W'S` нового шага — это приращение записи `wv − e^{g} • (u ᵥ* S')`
  в состоянии `S' = chunkTransition c S` (`chunkM_incLast`);
* поэтому выход на последней позиции — ровно `readOut (gdn2Step s S') q`
  (`chunkOut_incLast`): множитель `e^{σ'}` сокращается с `k̃_n = e^{-σ'} • k`, а
  `readOut` после шага читает `S'` только через `e^{g} • (u ᵥ* S')`.

Отсюда `chunkOuts_append_singleton` — выходы расширенного чанка = старые выходы плюс
выход последнего шага; вместе с `List.scanl_append` для `recurrent` (`recurrent_append`)
это и есть шаг индукции T2.C. -/

/-- `recurrent` по конкатенации: `scanl` по `l₁ ++ l₂` — это `scanl` по `l₁` плюс хвост
`scanl`-а по `l₂`, запущенного из последнего состояния (`List.scanl_append`). -/
theorem recurrent_append (l₁ l₂ : Chunk dK dV) (S : State dK dV) :
    recurrent (l₁ ++ l₂) S
      = recurrent l₁ S
        ++ (recurrent l₂ (l₁.foldl (fun S' s => gdn2Step s S') S)).tail := by
  rw [recurrent_eq_scanl, recurrent_eq_scanl, recurrent_eq_scanl, List.scanl_append]

/-- Старые позиции: выход не меняется при добавлении шага в конец чанка. -/
theorem chunkOut_inc (c : Chunk dK dV) (s : Step dK dV) (q : Vec dK) (S : State dK dV)
    (i : Fin c.length) :
    chunkOut (c ++ [s]) q S (inc c s i) = chunkOut c q S i := by
  have hσ : cumDecay (c ++ [s]) (inc c s i) = cumDecay c i :=
    cumDecay_append_singleton c s i.isLt
  have hlast : ¬ (incLast c s ≤ inc c s i) := by
    simp only [Fin.le_def, val_incLast, val_inc]
    omega
  have hS : (∑ k : Fin (c ++ [s]).length,
        if k ≤ inc c s i then vdot (chunkKt (c ++ [s]) k) q •
          (chunkU (c ++ [s]) k - stateAct (chunkW (c ++ [s]) k) S) else 0)
      = ∑ k : Fin c.length,
        if k ≤ i then vdot (chunkKt c k) q • (chunkU c k - stateAct (chunkW c k) S) else 0 := by
    rw [sum_append_split c s (fun k => if k ≤ inc c s i then
      vdot (chunkKt (c ++ [s]) k) q •
        (chunkU (c ++ [s]) k - stateAct (chunkW (c ++ [s]) k) S) else 0),
      ite_eq_right hlast, add_zero]
    exact Finset.sum_congr rfl (fun k _ => by
      by_cases hk : k ≤ i
      · have hk' : inc c s k ≤ inc c s i := by
          simp only [Fin.le_def, val_inc]; exact hk
        rw [ite_eq_left hk, ite_eq_left hk', chunkKt_inc, chunkU_inc, chunkW_inc]
      · have hk' : ¬ (inc c s k ≤ inc c s i) := by
          simp only [Fin.le_def, val_inc]; exact hk
        rw [ite_eq_right hk, ite_eq_right hk'])
  rw [chunkOut, chunkOut, hσ, hS]

/-- Последняя позиция: выход на новом шаге чанка — это `readOut` состояния после него. -/
theorem chunkOut_incLast (c : Chunk dK dV) (s : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOut (c ++ [s]) q S (incLast c s) = readOut (gdn2Step s (chunkTransition c S)) q := by
  -- все индексы расширенного чанка не превосходят последнего
  have hall : ∀ k : Fin (c ++ [s]).length, k ≤ incLast c s := by
    intro k
    simp only [Fin.le_def, val_incLast]
    have hk := k.isLt
    have hl := len_append_singleton c s
    omega
  -- строка `M' = U' − W' S` на последнем индексе
  have hMlast : chunkU (c ++ [s]) (incLast c s)
      - stateAct (chunkW (c ++ [s]) (incLast c s)) S
      = s.wv - Real.exp s.g • (s.u ᵥ* chunkTransition c S) := by
    rw [show chunkU (c ++ [s]) (incLast c s)
          - stateAct (chunkW (c ++ [s]) (incLast c s)) S
        = (chunkU (c ++ [s]) - chunkW (c ++ [s]) * S) (incLast c s) from rfl,
      chunkM_incLast]
  -- сумма по `i ≤ j` — это все индексы; расщепляем её на префикс и последний шаг
  have hS : (∑ k : Fin (c ++ [s]).length,
        if k ≤ incLast c s then vdot (chunkKt (c ++ [s]) k) q •
          (chunkU (c ++ [s]) k - stateAct (chunkW (c ++ [s]) k) S) else 0)
      = (∑ k : Fin c.length,
          vdot (chunkKt c k) q • (chunkU c k - stateAct (chunkW c k) S))
        + vdot (chunkKt (c ++ [s]) (incLast c s)) q •
            (s.wv - Real.exp s.g • (s.u ᵥ* chunkTransition c S)) := by
    have h1 : (∑ k' : Fin c.length,
          (if inc c s k' ≤ incLast c s then
            vdot (chunkKt (c ++ [s]) (inc c s k')) q •
              (chunkU (c ++ [s]) (inc c s k') - stateAct (chunkW (c ++ [s]) (inc c s k')) S)
          else 0))
        = ∑ k : Fin c.length,
            vdot (chunkKt c k) q • (chunkU c k - stateAct (chunkW c k) S) :=
      Finset.sum_congr rfl (fun k _ => by
        rw [ite_eq_left (hall _), chunkKt_inc, chunkU_inc, chunkW_inc])
    have h2 : (if incLast c s ≤ incLast c s then
          vdot (chunkKt (c ++ [s]) (incLast c s)) q •
            (chunkU (c ++ [s]) (incLast c s) - stateAct (chunkW (c ++ [s]) (incLast c s)) S)
        else 0)
        = vdot (chunkKt (c ++ [s]) (incLast c s)) q •
            (s.wv - Real.exp s.g • (s.u ᵥ* chunkTransition c S)) := by
      rw [ite_eq_left (le_refl (incLast c s)), hMlast]
    rw [sum_append_split c s (fun k => if k ≤ incLast c s then
      vdot (chunkKt (c ++ [s]) k) q •
        (chunkU (c ++ [s]) k - stateAct (chunkW (c ++ [s]) k) S) else 0), h1, h2]
  -- `readOut` после шага: `e^g • readOut S' q + (q ⬝ k) • (wv − e^g • (u ᵥ* S'))`
  have hstep : readOut (gdn2Step s (chunkTransition c S)) q
      = Real.exp s.g • readOut (chunkTransition c S) q
        + vdot q s.k • (s.wv - Real.exp s.g • (s.u ᵥ* chunkTransition c S)) := by
    rw [gdn2Step_eq_rank_one, readOut_eq_vecMul, Matrix.vecMul_add, Matrix.vecMul_smul,
      vecMul_vecMulVec, readOut_eq_vecMul]
  -- `readOut` состояния чанка — сумма rank-1 строк `K̃ᵀ M`
  have hlin : readOut (chunkTransition c S) q
      = Real.exp (totalDecay c) • (readOut S q + ∑ i : Fin c.length,
          vdot (chunkKt c i) q • (chunkU c i - stateAct (chunkW c i) S)) := by
    rw [chunkTransition, readOut_smul, readOut_add, readOut_transpose_mul]
    have hsum : (∑ i : Fin c.length,
          vdot q (chunkKt c i) • (chunkU c - chunkW c * S) i)
        = ∑ i : Fin c.length,
          vdot (chunkKt c i) q • (chunkU c i - stateAct (chunkW c i) S) := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [vdot_comm]
      rfl
    rw [hsum]
  -- скаляр нового шага: `e^{σ'} · (k̃_n ⬝ q) = (q ⬝ k)`
  have hk : Real.exp (totalDecay c + s.g) * vdot (chunkKt (c ++ [s]) (incLast c s)) q
      = vdot q s.k := by
    rw [chunkKt_incLast, vdot_smul_left, vdot_comm s.k q, ← mul_assoc,
      mul_inv_cancel₀ (Real.exp_ne_zero _), one_mul]
  have hσ : cumDecay (c ++ [s]) (incLast c s) = totalDecay c + s.g :=
    cumDecay_append_singleton_last c s
  rw [chunkOut, hσ, hstep, hlin, hS]
  rw [smul_smul,
    show Real.exp s.g * Real.exp (totalDecay c) = Real.exp (totalDecay c + s.g) from by
      rw [Real.exp_add]; ring]
  conv_lhs => rw [← add_assoc, smul_add, smul_smul, hk]

/-- Закон добавления шага в конец чанка для выходов: `chunkOuts` расширенного чанка —
это старые выходы плюс выход нового (последнего) шага. -/
theorem chunkOuts_append_singleton (c : Chunk dK dV) (s : Step dK dV) (q : Vec dK)
    (S : State dK dV) :
    chunkOuts (c ++ [s]) q S = chunkOuts c q S ++ [chunkOut (c ++ [s]) q S (incLast c s)] := by
  have h1 : chunkOuts (c ++ [s]) q S
      = List.ofFn (fun i : Fin (c.length + 1) =>
          chunkOut (c ++ [s]) q S (Fin.cast (len_append_singleton c s).symm i)) := by
    rw [chunkOuts]
    exact List.ofFn_congr (len_append_singleton c s) (chunkOut (c ++ [s]) q S)
  rw [h1, List.ofFn_add (n := c.length) (m := 1)]
  have hone : ∀ g : Fin 1 → Vec dV, List.ofFn g = [g 0] := fun g => by
    simp [List.ofFn_succ]
  have hA : List.ofFn (fun i : Fin c.length =>
        chunkOut (c ++ [s]) q S
          (Fin.cast (len_append_singleton c s).symm (Fin.castLE (by omega) i)))
      = chunkOuts c q S := by
    rw [chunkOuts, List.ofFn_inj]
    funext i
    rw [show Fin.cast (len_append_singleton c s).symm (Fin.castLE (by omega) i) = inc c s i
        from Fin.ext rfl,
      chunkOut_inc]
  have hB : List.ofFn (fun i : Fin 1 =>
        chunkOut (c ++ [s]) q S
          (Fin.cast (len_append_singleton c s).symm (Fin.natAdd c.length i)))
      = [chunkOut (c ++ [s]) q S (incLast c s)] := by
    rw [hone,
      show Fin.cast (len_append_singleton c s).symm (Fin.natAdd c.length (0 : Fin 1))
          = incLast c s from Fin.ext rfl]
  rw [hA, hB]

/-- T2.C: попарные intra-chunk выходы совпадают с рекуррентными. -/
theorem wy_chunk_outs (c : Chunk dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOuts c q S = (recurrent c S).tail.map (fun S' => readOut S' q) := by
  induction c using List.reverseRecOn generalizing S with
  | nil => simp [chunkOuts, recurrent]
  | append_singleton c s ih =>
    -- `recurrent c S` всегда непуст (это `scanl`, он начинается с `S`)
    have hne : recurrent c S ≠ [] := by
      cases c with
      | nil => simp [recurrent]
      | cons a t => simp [recurrent]
    -- хвост `scanl`-а по одношаговому чанку — ровно состояние после шага
    have hsingle : ∀ X : State dK dV,
        (recurrent [s] X).tail.map (fun S' => readOut S' q) = [readOut (gdn2Step s X) q] :=
      fun X => rfl
    rw [chunkOuts_append_singleton, ih, chunkOut_incLast, wy_chunk_state c S,
      recurrent_append, List.tail_append_of_ne_nil hne, List.map_append, hsingle]

/-- Вспомогательное к T2.MAIN: fold чанков = токенный fold по конкатенации. -/
theorem chunkTransition_foldl_eq_token (cs : List (Chunk dK dV)) (S₀ : State dK dV) :
    cs.foldl (fun S c => chunkTransition c S) S₀
      = (cs.flatMap id).foldl (fun S s => gdn2Step s S) S₀ := by
  induction cs generalizing S₀ with
  | nil => rfl
  | cons c cs ih =>
    rw [List.foldl_cons, List.flatMap_cons, List.foldl_append, wy_chunk_state]
    exact ih _

/-- T2.MAIN: chunked-форма в точности равна рекуррентной. -/
theorem chunked_eq_recurrent (cs : List (Chunk dK dV)) (S₀ : State dK dV) :
    cs.foldl (fun S c => chunkTransition c S) S₀
      = (recurrent (cs.flatMap id) S₀).getLast?.getD S₀ := by
  rw [recurrent_eq_scanl, List.getLast?_scanl, Option.getD_some, chunkTransition_foldl_eq_token]

/-! ## T2.C для всего прогона (`chunked_outs_eq_recurrent`)

T2.C, поднятая с одного чанка на весь прогон: список выходов chunked-реализации (по всем
чанкам, с прокидыванием state через `chunkTransition`) — это ровно `readOut` по состояниям
рекуррентного `scanl`-а по «сплющенному» списку токенов. Доказательство — индукция по
списку чанков: `wy_chunk_outs` даёт совпадение на одном чанке, `recurrent_append` —
склейку `scanl`-ов. -/

/-- Выходы chunked-прогона (реализация): по каждому чанку — его `chunkOuts`, state
прокидывается через `chunkTransition`. -/
noncomputable def chunkedOuts : List (Chunk dK dV) → Vec dK → State dK dV → List (Vec dV)
  | [], _, _ => []
  | c :: cs, q, S => chunkOuts c q S ++ chunkedOuts cs q (chunkTransition c S)

/-- **T2.C для прогона**: выходы chunked-реализации = `readOut` по рекуррентным состояниям. -/
theorem chunked_outs_eq_recurrent (cs : List (Chunk dK dV)) (q : Vec dK) (S₀ : State dK dV) :
    chunkedOuts cs q S₀ = (recurrent (cs.flatMap id) S₀).tail.map (fun S' => readOut S' q) := by
  induction cs generalizing S₀ with
  | nil => rfl
  | cons c cs ih =>
    have hne : recurrent c S₀ ≠ [] := by
      cases c with
      | nil => simp [recurrent]
      | cons a t => simp [recurrent]
    rw [chunkedOuts, ih, List.flatMap_cons, id_eq, recurrent_append,
      List.tail_append_of_ne_nil hne, List.map_append, ← wy_chunk_state c S₀, wy_chunk_outs]

end SpatialIntel
