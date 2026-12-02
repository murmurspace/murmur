import Mathlib
import SpatialIntel.DeltaRule
import SpatialIntel.Chunk

/-!
# Layer 2b — ChunkEquiv: ГЛАВНАЯ ТЕОРЕМА chunked_eq_recurrent (декомпозиция A/B/C).

Структура (LEAN_PLAN.md §2):

* **T2.A** `chunk_grouping` — scanl по `flatMap` чанков = последовательная композиция
  внутричанковых scanl-ов (`List.scanl_append` / `List.foldl_append`).
* **T2.B** `wy_chunk_state` — `chunkTransition` чанка = токенный `foldl gdn2Step`.
  Вехи: **M1** (`C=1`, доказано), **M2** (`C=2`, доказано), **M3/M4** (общий `C`) — см. отчёт.
* **T2.C** `wy_chunk_outs` — попарные intra-chunk выходы совпадают с рекуррентными.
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

theorem vdot_comm (x y : Vec dK) : vdot x y = vdot y x := by
  simp only [vdot]
  exact Finset.sum_congr rfl (fun a _ => mul_comm _ _)

theorem vdot_smul_right (x : Vec dK) (c : ℝ) (y : Vec dK) : vdot x (c • y) = c * vdot x y := by
  simp only [vdot, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl (fun a _ => by ring)

theorem vdot_smul_left (c : ℝ) (x y : Vec dK) : vdot (c • x) y = c * vdot x y := by
  simp only [vdot, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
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

theorem totalDecay_singleton (s : Step dK dV) : totalDecay [s] = s.g := by
  simp [totalDecay]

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

/-- **T2.C, веха M2** (`C = 2`): оба выхода чанка совпадают с рекуррентными.

Сводится к двум уже доказанным фактам:
* `j = 0`: `wy_chunk_outs_len1`-вычисление (out шага 0 = `readOut (gdn2Step s₀ S) q`);
* `j = 1`: `readOut X₁ q = e^{g₁}•(readOut X₀ q) + (q ⬝ k₁) • (wv₁ − e^{g₁}•(u₁ ᵥ* X₀))`
  (`X₀ = gdn2Step s₀ S`) против `chunkOut … 1`, где используются `hM0/hM1` из
  `wy_chunk_state_len2`; обе стороны равны `e^{σ₁}•Sᵀq + e₁(k̃₀⬝q)•z₀ + (q ⬝ k₁)•z₁`.
-/
theorem wy_chunk_outs_len2 (s₀ s₁ : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOuts [s₀, s₁] q S
      = (recurrent [s₀, s₁] S).tail.map (fun S' => readOut S' q) := by
  sorry

/-! ## Общий случай (T2.B / T2.C)

**Статус: M3/M4 (общий `C`) — `sorry`, блокер ниже.**

Обе теоремы сводятся к одному матричному тождеству WY (UT-преобразование):

  `∏_{i=n-1}^{0} (1 − k̃ᵢ ũᵢᵀ) = 1 − K̃ᵀ · (T·Ũ)`,   `T = (I + A)^{-1} = Σ_{l<n} (−N)^l`,

где `A i j = (ũᵢ ⬝ k̃ⱼ)` при `i > j`, `N = tril(A,−1)`. Индукция по `c.length`
(добавление шага в конец) требует:

1. блочного разложения `A' = [[A, 0], [a, 0]]` для `c ++ [s]` (`Fin (n+1)` разбивается
   на `Fin n` и `last`): суммы по `Fin (n+1)` расщепляются через
   `Fin.sum_univ_castSucc`, а `chunkA`/`chunkUt`/`chunkKt` на `castSucc` совпадают с
   чанковыми (по `cumDecay_append_singleton` — уже доказано);
2. блочного обращения `(1 + A')^{-1} = [[T, 0], [−aT, 1]]` (unit lower triangular);
3. того, что `T'` в виде нильпотентной суммы имеет верхний левый блок `= T`
   (нужны: `N^n = 0` (строго нижнетреугольная нильпотентность — `strictLower_nilpotent`
   из `Warmup.lean`) и индукция по степеням для блочного произведения `(−N')^l`);
4. сборки: `Π' = (1 − k̃ₙ ũₙᵀ)Π = 1 − K̃'ᵀ(T'Ũ')`, где последняя строка `T'Ũ'`
   равна `ũₙ − (ũₙᵀK̃)T Ũ` (совпадает с `ũₙ − a · W`).

Объём — примерно 600–900 строк матрично-блочной инфраструктуры (`Fin (n+1)` ↔ `Fin n ⊕ Unit`,
`Matrix.fromBlocks`-алгебра, блочные степени нильпотентной матрицы). Ни ослабление
формулировки, ни замена `T` на `Matrix.inv` не нужны — блокер чисто инженерный.
Вехи M1/M2 (ниже/выше) доказывают, что *уравнения* в `Chunk.lean` верны.
-/

/-- T2.B: chunkTransition чанка = fold токенных шагов внутри чанка. -/
theorem wy_chunk_state (c : Chunk dK dV) (S : State dK dV) :
    chunkTransition c S = c.foldl (fun S' s => gdn2Step s S') S := by
  sorry

/-- T2.C: попарные intra-chunk выходы совпадают с рекуррентными. -/
theorem wy_chunk_outs (c : Chunk dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOuts c q S = (recurrent c S).tail.map (fun S' => readOut S' q) := by
  sorry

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

end SpatialIntel
