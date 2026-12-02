import SpatialIntel.ChunkEquiv
import SpatialIntel.ChunkAppend

/-!
# ChunkOuts — intra-chunk выходы: веха M2 (`C = 2`)

Доказываем `wy_chunk_outs` для чанка из двух шагов: **chunked**-форма выходов
(`chunkOuts`) совпадает с выходами **рекуррентного** прохода по тому же
начальному состоянию.

Формулировка (общий случай `C` доказан в `ChunkEquiv.wy_chunk_outs`):

`chunkOuts [s₀, s₁] q S = (recurrent [s₀, s₁] S).tail.map (fun S' => readOut S' q)`

## Схема доказательства

Введём «приращение записи» шага
`δ s S = wv − e^g • (u ᵥ* S)` (`stepDelta`). Тогда

* шаг в rank-1 форме: `gdn2Step s S = e^g • S + k ⊗ δ s S` (это `gdn2Step_eq_rank_one`);
* readout после шага (adjoint erase, ср. `StateBounds.lean`):
  `readOut (gdn2Step s S) q = e^g • readOut S q + (q ⬝ k) • δ s S` (`readOut_gdn2Step`);
* действие произвольной строки: `w ᵥ* gdn2Step s S = e^g • (w ᵥ* S) + (w ⬝ k) • δ s S`;
* рекурсия приращений: `δ s₁ (gdn2Step s₀ S) = wv₁ − e^{σ₁}(u₁ ᵥ* S) − e^{g₁}(u₁ ⬝ k₀) • δ₀ S`
  (`stepDelta_gdn2Step`).

Для чанка длины 2 определение `chunkOut` даёт ровно две строки
(`chunkOut_len2_zero_form`, `chunkOut_len2_one_form`):

* `j = 0`: `e^{g₀} • (Sᵀq + (k̃₀ ⬝ q) • δ₀)` — здесь `k̃₀ = e^{-g₀} • k₀`, а `δ₀`
  ровно совпадает со строкой `0` матрицы `U − W S` (`rowM_len2_zero`,
  из `chunkM_len2_zero`); сокращая `e^{g₀} · e^{-g₀}`, получаем `readOut (gdn2Step s₀ S) q`;
* `j = 1`: то же плюс `e^{σ₁} · (k̃₁ ⬝ q) • δ₁ = (q ⬝ k₁) • δ₁`, где `δ₁` — строка `1`
  матрицы `U − W S` (`rowM_len2_one`), равная `δ s₁ (gdn2Step s₀ S)`
  по `stepDelta_gdn2Step`. Остаётся ещё раз применить `readOut_gdn2Step`,
  уже к шагу `s₁` в состоянии `gdn2Step s₀ S`.

Таким образом «вторая строка WY» (`chunkM_len2_one`) и композиция двух токенных
шагов — это одно и то же тождество. Вся техническая работа — бухгалтерия индексов
`Fin 2` (`Fin.sum_univ_two`, `ite_eq_left`/`ite_eq_right`) и скалярные тождества
`e^{g₀ + g₁} = e^{g₀} · e^{g₁}` (`Real.exp_add`) плюс `e^g · (e^g)⁻¹ = 1`.
-/

open Matrix

set_option linter.unusedSectionVars false
set_option linter.unusedFintypeInType false
set_option linter.unusedDecidableInType false

namespace SpatialIntel

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]

/-! ## Приращение записи шага -/

/-- Приращение записи шага: `δ = wv − e^g • (u ᵥ* S)`.
Для чанка из одного шага это `U₀ − W₀ S`; в rank-1 форме
`gdn2Step s S = e^g • S + k ⊗ δ`. -/
noncomputable def stepDelta (s : Step dK dV) (S : State dK dV) : Vec dV :=
  s.wv - Real.exp s.g • (s.u ᵥ* S)

/-- Rank-1 форма шага через `stepDelta`. -/
theorem gdn2Step_eq_stepDelta (s : Step dK dV) (S : State dK dV) :
    gdn2Step s S = Real.exp s.g • S + vecMulVec s.k (stepDelta s S) :=
  gdn2Step_eq_rank_one s S

/-- Действие строки `w` на состояние после шага:
`w ᵥ* gdn2Step s S = e^g • (w ᵥ* S) + (w ⬝ k) • δ`. -/
theorem vecMul_gdn2Step (s : Step dK dV) (S : State dK dV) (w : Vec dK) :
    w ᵥ* gdn2Step s S = Real.exp s.g • (w ᵥ* S) + vdot w s.k • stepDelta s S := by
  rw [gdn2Step_eq_stepDelta, stepDelta, Matrix.vecMul_add, Matrix.vecMul_smul,
    vecMul_vecMulVec]

/-- Readout после шага (adjoint erase):
`readOut (gdn2Step s S) q = e^g • readOut S q + (q ⬝ k) • δ`. -/
theorem readOut_gdn2Step (s : Step dK dV) (S : State dK dV) (q : Vec dK) :
    readOut (gdn2Step s S) q = Real.exp s.g • readOut S q + vdot q s.k • stepDelta s S := by
  rw [readOut_eq_vecMul, vecMul_gdn2Step, readOut_eq_vecMul]

/-- Рекурсия приращений: `δ s₁ (gdn2Step s₀ S)
= wv₁ − e^{σ₁} • (u₁ ᵥ* S) − e^{g₁}(u₁ ⬝ k₀) • δ₀ S`. -/
theorem stepDelta_gdn2Step (s₀ s₁ : Step dK dV) (S : State dK dV) :
    stepDelta s₁ (gdn2Step s₀ S)
      = s₁.wv - Real.exp (s₀.g + s₁.g) • (s₁.u ᵥ* S)
        - (Real.exp s₁.g * vdot s₁.u s₀.k) • stepDelta s₀ S := by
  rw [stepDelta, vecMul_gdn2Step, smul_add, smul_smul, smul_smul,
    show Real.exp s₁.g * Real.exp s₀.g = Real.exp (s₀.g + s₁.g) from by
      rw [Real.exp_add]; ring]
  abel

/-! ## Строки матрицы `M = U − W S` для чанка длины 2 -/

/-- Строка `0` матрицы `M = U − W S` — это `δ s₀ S` (`chunkM_len2_zero`). -/
theorem rowM_len2_zero (s₀ s₁ : Step dK dV) (S : State dK dV) :
    chunkU [s₀, s₁] 0 - stateAct (chunkW [s₀, s₁] 0) S = stepDelta s₀ S := by
  rw [stepDelta]
  exact chunkM_len2_zero s₀ s₁ S

/-- Строка `1` матрицы `M = U − W S` — это `δ s₁ (gdn2Step s₀ S)` (`chunkM_len2_one`). -/
theorem rowM_len2_one (s₀ s₁ : Step dK dV) (S : State dK dV) :
    chunkU [s₀, s₁] 1 - stateAct (chunkW [s₀, s₁] 1) S = stepDelta s₁ (gdn2Step s₀ S) := by
  rw [stepDelta_gdn2Step]
  exact chunkM_len2_one s₀ s₁ S

/-! ## Явные значения выходов чанка длины 2

Раскрываем `chunkOut` для `C = 2`: сумма по `i ≤ j` схлопывается в одну/две строки
(для `j = 0` выживает `i = 0`, для `j = 1` — `i = 0, 1`). -/

/-- Выход на позиции `0`: `e^{g₀} • (Sᵀq + (k̃₀ ⬝ q) • δ₀)`. -/
theorem chunkOut_len2_zero_form (s₀ s₁ : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOut [s₀, s₁] q S 0
      = Real.exp s₀.g • (readOut S q + vdot (chunkKt [s₀, s₁] 0) q • stepDelta s₀ S) := by
  have hσ : cumDecay [s₀, s₁] (0 : Fin 2) = s₀.g := by simp [cumDecay]
  have h10 : ¬((1 : Fin 2) ≤ (0 : Fin 2)) := by decide
  rw [chunkOut, hσ]
  simp only [List.length_cons, List.length_nil, Nat.reduceAdd]
  rw [Fin.sum_univ_two, ite_eq_left (le_refl (0 : Fin 2)), ite_eq_right h10, add_zero,
    rowM_len2_zero]

/-- Выход на позиции `1`: `e^{σ₁} • (Sᵀq + (k̃₀ ⬝ q) • δ₀ + (k̃₁ ⬝ q) • δ₁)`. -/
theorem chunkOut_len2_one_form (s₀ s₁ : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOut [s₀, s₁] q S 1
      = Real.exp (s₀.g + s₁.g) •
        (readOut S q + vdot (chunkKt [s₀, s₁] 0) q • stepDelta s₀ S
          + vdot (chunkKt [s₀, s₁] 1) q • stepDelta s₁ (gdn2Step s₀ S)) := by
  have hσ : cumDecay [s₀, s₁] (1 : Fin 2) = s₀.g + s₁.g := by simp [cumDecay]
  have h01 : (0 : Fin 2) ≤ 1 := by decide
  have h11 : (1 : Fin 2) ≤ 1 := by decide
  rw [chunkOut, hσ]
  simp only [List.length_cons, List.length_nil, Nat.reduceAdd]
  rw [Fin.sum_univ_two, ite_eq_left h01, ite_eq_left h11, rowM_len2_zero, rowM_len2_one]
  ring_nf

/-! ## Два выхода чанка длины 2 против рекуррентных -/

/-- Выход на позиции `0` совпадает с `readOut` состояния после первого шага. -/
theorem chunkOut_len2_zero (s₀ s₁ : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOut [s₀, s₁] q S 0 = readOut (gdn2Step s₀ S) q := by
  rw [chunkOut_len2_zero_form, readOut_gdn2Step, vdot_chunkKt_len2_zero]
  simp only [smul_add, smul_smul]
  have hsc : Real.exp s₀.g * ((Real.exp s₀.g)⁻¹ * vdot s₀.k q) = vdot q s₀.k := by
    rw [← mul_assoc, mul_inv_cancel₀ (Real.exp_ne_zero _), one_mul, vdot_comm s₀.k q]
  rw [hsc]

/-- Выход на позиции `1` через выход на позиции `0` и приращение `δ₁`
(«вторая строка» WY-преобразования). -/
theorem chunkOut_len2_succ (s₀ s₁ : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOut [s₀, s₁] q S 1
      = Real.exp s₁.g • chunkOut [s₀, s₁] q S 0
        + vdot q s₁.k • stepDelta s₁ (gdn2Step s₀ S) := by
  rw [chunkOut_len2_one_form, chunkOut_len2_zero_form, vdot_chunkKt_len2_one]
  simp only [smul_add, smul_smul]
  -- `e^{σ₁} · (e^{σ₁})⁻¹ · (k₁ ⬝ q) = (q ⬝ k₁)`
  have hC : Real.exp (s₀.g + s₁.g) * ((Real.exp (s₀.g + s₁.g))⁻¹ * vdot s₁.k q)
      = vdot q s₁.k := by
    rw [← mul_assoc, mul_inv_cancel₀ (Real.exp_ne_zero _), one_mul, vdot_comm s₁.k q]
  -- `e^{g₁} · e^{g₀} = e^{σ₁}`
  have hA : Real.exp s₁.g * Real.exp s₀.g = Real.exp (s₀.g + s₁.g) := by
    rw [Real.exp_add]; ring
  have hB : Real.exp s₁.g * (Real.exp s₀.g * vdot (chunkKt [s₀, s₁] 0) q)
      = Real.exp (s₀.g + s₁.g) * vdot (chunkKt [s₀, s₁] 0) q := by
    rw [← mul_assoc, hA]
  rw [hA, hB, hC]

/-- Выход на позиции `1` совпадает с `readOut` состояния после двух шагов. -/
theorem chunkOut_len2_one (s₀ s₁ : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOut [s₀, s₁] q S 1 = readOut (gdn2Step s₁ (gdn2Step s₀ S)) q := by
  rw [readOut_gdn2Step, ← chunkOut_len2_zero, chunkOut_len2_succ]

/-! ## Веха M2 (`C = 2`): списки выходов совпадают -/

/-- **T2.C, веха M2** (`C = 2`): оба выхода чанка совпадают с рекуррентными.

Это частный случай общей теоремы `ChunkEquiv.wy_chunk_outs` (доказана индукцией по
чанку через `chunkOuts_append_singleton`). Здесь она оставлена как независимая веха
`M2`: доказательство ниже не использует индукцию и опирается только на явные формулы
для `C = 2` (`chunkOut_len2_zero`, `chunkOut_len2_one`), поэтому служит перекрёстной
проверкой общего доказательства. -/
theorem ChunkOuts.wy_chunk_outs_len2 (s₀ s₁ : Step dK dV) (q : Vec dK) (S : State dK dV) :
    chunkOuts [s₀, s₁] q S = (recurrent [s₀, s₁] S).tail.map (fun S' => readOut S' q) := by
  have hL : chunkOuts [s₀, s₁] q S
      = [chunkOut [s₀, s₁] q S 0, chunkOut [s₀, s₁] q S 1] := rfl
  have hR : (recurrent [s₀, s₁] S).tail.map (fun S' => readOut S' q)
      = [readOut (gdn2Step s₀ S) q, readOut (gdn2Step s₁ (gdn2Step s₀ S)) q] := rfl
  rw [hL, hR, chunkOut_len2_zero, chunkOut_len2_one]

/-! Веха M1 (`C = 1`) доказана в `ChunkEquiv.lean` как `wy_chunk_outs_len1`
(в форме `chunkOut`); общий случай `C` — `ChunkEquiv.wy_chunk_outs`, а его подъём
на весь прогон — `ChunkEquiv.chunked_outs_eq_recurrent`. -/

end SpatialIntel
