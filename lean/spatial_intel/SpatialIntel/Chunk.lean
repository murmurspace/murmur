import Mathlib
import SpatialIntel.DeltaRule

/-!
# Layer 2a — Chunk: chunked WY-форма (A, N, T, W, U, chunkTransition, chunkOuts).

## Канонизация уравнений (см. LEAN_PLAN.md §0, дисциплина уравнений)

Источник формы — `fla/ops/gdn2/` (`chunk_gdn2.py`, `wy_fast.py`) и
`NVlabs/GatedDeltaNet-2/.../chunk_gdn2.py`. Обозначения чанка из `n = c.length` шагов
(индексы `0..n-1`):

* `σ i = Σ_{l ≤ i} g_l` — **включающая** префиксная сумма decay-ов (`cumDecay`).
  В исходниках FLA это `b_g = exp(cumsum(b_g))`, а маска KKT считается как
  `b_g_i / b_g_j = exp(Σ_{l=j+1}^{i} g_l)`, т.е. `exp(g_i − g_j)` **для кумулятивных** `g`.
* `k̃ i = e^{-σ i} • k_i`, `ũ i = e^{σ i} • u_i` — декай-масштабированные ключи/erase-направления.
  Масштабирование свободно, т.к. `k_i u_iᵀ = k̃_i ũ_iᵀ` (обратные скаляры) — именно так
  erase-множитель шага проносится через чанк.
* `A i j = ũ i ⬝ k̃ j = (u_i ⬝ k_j) · e^{σ i − σ j}` при `i > j`, иначе `0` — KKT-матрица чанка
  с decay-маской (в FLA: `b_A = tl.dot(beta*b_k, trans(b_k))`, маскированная `m_A = i > j`).
* `T = (I + A)^{-1} = Σ_{l<n} (−A)^l` — UT-преобразование через нильпотентность (`A` строго
  нижнетреугольная, `A^n = 0`), **без** `Matrix.inv` (LEAN_PLAN.md §3).
* `W = T · Ũ`, `U = T · V` — позиционные формы (`wy_fast.py`: `w = A @ (beta*k)`, `u = A @ v`).
* `chunkTransition`: `S' = e^{σ_{n-1}} • (S + K̃ᵀ (U − W S))`
  (в FLA: `h = exp(g_last) * h + dot(k_scaledᵀ, u − w h)`; наши `K̃` уже содержат `e^{-σ}`,
  поэтому общий множитель `e^{σ_{n-1}}` вынесен наружу).
* `chunkOuts`: `o_j = e^{σ j} • (Sᵀ q + Σ_{i ≤ j} (k̃_i ⬝ q) · (U_i − W_i S))`
  (в FLA: `o = q Sᵀ + (q kᵀ ⊙ mask)(u − w S)`, с тем же вынесенным декаем).

Все уравнения сверены с рекуррентной формой NumPy-референсом
`scripts/gdn2_sanity.py` (рекуррентный scan против chunk-формы на случайных матрицах,
20 прогонов, chunk-by-chunk, tol 1e-10; зелёный).

## Ориентация (заморожена в DeltaRule.lean)

`S : Matrix dK dV ℝ`, шаг `S ↦ (I − k uᵀ)(e^g • S) + k wvᵀ`, выход `o = Sᵀ q`.
-/

open Matrix

-- Отключаем информационные линтеры о неиспользуемых секционных переменных/инстансах:
-- в этом файле секции объявлены широко ради читаемости определений.
set_option linter.unusedSectionVars false
set_option linter.unusedFintypeInType false
set_option linter.unusedDecidableInType false

namespace SpatialIntel

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]
variable {C : Type*} [Fintype C] [DecidableEq C]

/-- Чанк шагов. -/
abbrev Chunk (dK dV : Type*) := List (Step dK dV)

/-! ### Вспомогательные операции над векторами -/

/-- Действие строки-вектора `w` на state: `(w ᵥ* S) b = Σ_a w a * S a b`. -/
def stateAct (w : Vec dK) (S : State dK dV) : Vec dV := fun b => ∑ a, w a * S a b

/-- Скалярное произведение (то же, что `Matrix.dotProduct`), явной суммой. -/
def vdot (x y : Vec dK) : ℝ := ∑ a, x a * y a

@[simp] theorem vdot_apply (x y : Vec dK) : vdot x y = ∑ a, x a * y a := rfl

/-- Симметрия `vdot`. -/
theorem vdot_comm (x y : Vec dK) : vdot x y = vdot y x := by
  simp only [vdot]
  exact Finset.sum_congr rfl (fun a _ => mul_comm _ _)

/-- `vdot` линеен по второму аргументу. -/
theorem vdot_smul_right (x : Vec dK) (c : ℝ) (y : Vec dK) : vdot x (c • y) = c * vdot x y := by
  simp only [vdot, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl (fun a _ => by ring)

/-- `vdot` линеен по первому аргументу. -/
theorem vdot_smul_left (c : ℝ) (x y : Vec dK) : vdot (c • x) y = c * vdot x y := by
  simp only [vdot, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl (fun x _ => by ring)

/-! ### Decay-маски -/

/-- Включающая префиксная сумма decay-ов: `σ i = Σ_{l ≤ i} g_l`
(для `i ≥ c.length` — сумма по всему чанку). -/
noncomputable def cumDecay (c : Chunk dK dV) (i : ℕ) : ℝ := ((c.take (i + 1)).map (fun s => s.g)).sum

/-- Суммарный decay чанка `σ_{n-1}` (для пустого чанка `0`). -/
noncomputable def totalDecay (c : Chunk dK dV) : ℝ := (c.map (fun s => s.g)).sum

@[simp] theorem totalDecay_nil : totalDecay (dK := dK) (dV := dV) [] = 0 := by
  simp [totalDecay]

/-- `σ` не меняется при добавлении шага в конец (для позиций уже имеющегося префикса). -/
theorem cumDecay_append_singleton (c : Chunk dK dV) (s : Step dK dV) {i : ℕ}
    (h : i < c.length) : cumDecay (c ++ [s]) i = cumDecay c i := by
  unfold cumDecay
  rw [List.take_append_of_le_length (by omega)]

/-- Суммарный decay конкатенации аддитивен. -/
theorem totalDecay_append (c₁ c₂ : Chunk dK dV) :
    totalDecay (c₁ ++ c₂) = totalDecay c₁ + totalDecay c₂ := by
  simp [totalDecay, List.map_append, List.sum_append]

/-- Суммарный decay одношагового чанка. -/
theorem totalDecay_singleton (s : Step dK dV) : totalDecay [s] = s.g := by
  simp [totalDecay]

/-- Для непустого чанка суммарный decay совпадает с `σ_{n-1}`. -/
theorem totalDecay_eq_cumDecay (c : Chunk dK dV) (h : 0 < c.length) :
    totalDecay c = cumDecay c (c.length - 1) := by
  unfold totalDecay cumDecay
  rw [show c.length - 1 + 1 = c.length by omega, List.take_of_length_le (by omega)]

/-! ### Матрицы чанка -/

/-- Декай-масштабированные ключи чанка: `k̃ i = e^{-σ i} • k_i`. -/
noncomputable def chunkKt (c : Chunk dK dV) : Matrix (Fin c.length) dK ℝ :=
  fun i a => (Real.exp (cumDecay c i))⁻¹ * (c.get i).k a

/-- Декай-масштабированные erase-направления чанка: `ũ i = e^{σ i} • u_i`. -/
noncomputable def chunkUt (c : Chunk dK dV) : Matrix (Fin c.length) dK ℝ :=
  fun i a => Real.exp (cumDecay c i) * (c.get i).u a

/-- Значения чанка: `V i = wv_i` (строки). -/
noncomputable def chunkVal (c : Chunk dK dV) : Matrix (Fin c.length) dV ℝ :=
  fun i b => (c.get i).wv b

/-- KKT-матрица чанка с decay-маской:
`A i j = (ũ_i ⬝ k̃_j) = (u_i ⬝ k_j)·e^{σ_i − σ_j}` при `i > j`, иначе 0. -/
noncomputable def chunkA (c : Chunk dK dV) : Matrix (Fin c.length) (Fin c.length) ℝ :=
  fun i j => if j < i then vdot (chunkUt c i) (chunkKt c j) else 0

/-- `N = tril(A, −1)` — строго нижнетреугольная часть KKT-матрицы. -/
noncomputable def chunkN {C : Type*} [LT C] (A : Matrix C C ℝ) : Matrix C C ℝ := by
  classical
  exact fun i j => if i > j then A i j else 0

/-- `T = Σ_{l<C} (−N)^l` — обратная к `(I + N)` через нильпотентность (`nil_geom_inv`). -/
noncomputable def chunkT (N : Matrix C C ℝ) : Matrix C C ℝ :=
  ∑ l ∈ Finset.range (Fintype.card C), (-N) ^ l

/-- UT-преобразование чанка: `T = (I + A)^{-1}` как нильпотентная сумма. -/
noncomputable def chunkTM (c : Chunk dK dV) : Matrix (Fin c.length) (Fin c.length) ℝ :=
  chunkT (chunkN (chunkA c))

/-- `W = T · Ũ`, `U = T · V` (позиционные формы; при `b = 1` и нулевом decay `W = T · K̃`). -/
noncomputable def chunkWU (c : Chunk dK dV) :
    Matrix (Fin c.length) dK ℝ × Matrix (Fin c.length) dV ℝ :=
  (chunkTM c * chunkUt c, chunkTM c * chunkVal c)

/-- Первая компонента `chunkWU`: `W = T · Ũ`. -/
noncomputable def chunkW (c : Chunk dK dV) : Matrix (Fin c.length) dK ℝ := (chunkWU c).1

/-- Вторая компонента `chunkWU`: `U = T · V`. -/
noncomputable def chunkU (c : Chunk dK dV) : Matrix (Fin c.length) dV ℝ := (chunkWU c).2

/-! ### Inter-chunk state и intra-chunk выходы -/

/-- Inter-chunk state transition: `S' = e^{σ_{n-1}} • (S + K̃ᵀ (U − W S))`. -/
noncomputable def chunkTransition (c : Chunk dK dV) (S : State dK dV) : State dK dV :=
  Real.exp (totalDecay c) • (S + (chunkKt c)ᵀ * (chunkU c - chunkW c * S))

/-- Выход на позиции `j` внутри чанка:
`o_j = e^{σ_j} • (Sᵀ q + Σ_{i ≤ j} (k̃_i ⬝ q)(U_i − W_i S))`. -/
noncomputable def chunkOut (c : Chunk dK dV) (q : Vec dK) (S : State dK dV)
    (j : Fin c.length) : Vec dV :=
  Real.exp (cumDecay c j) •
    (readOut S q +
      ∑ i : Fin c.length,
        if i ≤ j then vdot (chunkKt c i) q • (chunkU c i - stateAct (chunkW c i) S) else 0)

/-- Intra-chunk выходы (по одному на шаг чанка). -/
noncomputable def chunkOuts (c : Chunk dK dV) (q : Vec dK) (S : State dK dV) : List (Vec dV) :=
  List.ofFn (chunkOut c q S)

end SpatialIntel
