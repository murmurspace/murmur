import Mathlib
import SpatialIntel.Warmup
import SpatialIntel.Chunk

/-!
# Layer 5a — SolveTril: блочный обратный ход (`blockSolve`) и его производная (L6, L7)

Источник: `rust/docs/perf-plan.md` §5 (строка **K1**), §6 (задача **L-T3**, леммы **L6**,
**L7**); инварианты — `rust/docs/perf-brief.md` §6. Численная сверка —
`scripts/solve_tril_sanity.py` (numpy, C = 64, b = 16, tol 1e-12, зелёный).

## Зачем это нужно

Ядро `solve_tril` (K-T2/K-T3) считает `T = (1 + N)⁻¹` для **строго нижней** `N`
(KKT-матрица чанка с decay-маской, `Chunk.chunkN`) не одним `Matrix.inv`, а **блочной
подстановкой** по `m = C/b` блочным строкам размера `b×b` (в ядре `b = 16`):

  `T_rr = solve16(N_rr)`,    `T_rc = −T_rr · (Σ_{c ≤ k < r} N_rk · T_kc)`   (r > c).

Это позволяет заменить 63 matmul-а на один запуск ядра (`chunkwise.rs:77–92`), а ручной
`Backward` операции — на два обычных matmul-а `dN = −Tᵀ G Tᵀ` (`si-kernels/src/op.rs`).

## Что доказано

* `blkLt` / `blkRank` — блочно-лексикографический порядок на индексах `Fin m × Fin b`
  (сначала блочная строка, внутри блока — позиция) и его линеаризация `r·b + a`;
* `strictLower_blkLt_nilpotent` — строго нижняя в этом порядке `N` нильпотентна за
  `m·b = card` шагов (переиспользует схему `Warmup.strictLower_nilpotent`, но с явным
  рангом, т.к. на `Fin m × Fin b` в Mathlib нет `LinearOrder`);
* `blockSolve` — **сама блочная подстановка** как рекурсивная функция на
  `Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ`: рекурсия по блочным строкам (`blkRows`),
  на шаге `r` заполняется `r`-я блочная строка (`blkRowStep`), читающая только `k < r`;
  * `one_add_mul_blockSolve` — `(1 + N) * blockSolve N = 1` (главная индукция: строка
    `r` умножается на столбцы `c = r`, `c < r`, `c > r`; случай `c < r` — сокращение
    `N_rk T_kc` между диагональным и внедиагональным слагаемыми);
  * **`blockSolve_eq_chunkT`** (L6) — `blockSolve N = chunkT N = Σ_{l<C} (−N)^l`,
    то есть блочная подстановка равна нильпотентной геометрической сумме (и, значит,
    `(1+N)⁻¹`); доказано через единственность правой обратной (`eq_of_mul_eq_one`) и
    `Warmup.nil_geom_inv`;
* **`inv_grad_neuma nn`** / **`inv_grad`** (L7) — производная `N ↦ (1+N)⁻¹` на
  подпространстве строго нижних матриц равна `dN ↦ −T·dN·T`:
  * `chunkT_add_smul` — точная (не только первый порядок) формула
    `chunkT (N + t•dN) = chunkT (t • (T·dN)) * T`;
  * `inv_grad` — `HasDerivAt (fun t => chunkT (N + t•dN) i j) (−(T·dN·T)) i j 0`
    (почленно по элементам; см. «Область» ниже, почему не `HasFDerivAt`);
  * `inv_grad_adjoint` — следствие для ручного backward:
    `⟨G, dT⟩ = ⟨−Tᵀ G Tᵀ, dN⟩` при `dT = −T dN T` (Frobenius-свёртка, индексное
    тождество без гипотез).

## Неймановская (первого порядка) форма L7 и почему гипотеза `dN` строго нижняя

`chunkT (N + ε·dN) = Σ_{l<C} (−(N + ε·dN))^l`; коэффициент при `ε` равен
`Σ_{l<C} Σ_{j<l} (−N)^j(−dN)(−N)^{l−1−j}`. Он равен `−T·dN·T` **только** если `dN`
строго нижняя: в `T dN T = Σ_{j<C}Σ_{l'<C} (−N)^j dN (−N)^{l'}` есть слагаемые с
`j + l' ≥ C`, которые не входят в усечённую сумму, и при не-нижней `dN` они не нулевые
(`N` — сдвиг, `dN = e₀e_{C−1}ᵀ`: слагаемое `dN·N^{C−1} = e₀e₀ᵀ ≠ 0`; численно
`scripts/solve_tril_sanity.py`, блок L7-(c): расхождение `‖·‖_max = 1.0`). Касательное
пространство к строго нижним матрицам — сами строго нижние матрицы, поэтому это не
ослабление, а точная область определения производной.

## Область (почему гипотезы честные)

* `IsBlkStrictLower N` — это ровно «`N i j = 0`, если `j` не строго ниже `i`» в
  блочно-лексикографическом порядке `blkLt`; из неё следуют и блочная строгость
  (`r < c ⇒ N_rr = 0`), и строгая нижнетреугольность диагональных блоков — обе нужны
  (первая — для умножения, вторая — для `nil_geom_inv` внутри блока).
* `[Fintype] [DecidableEq]` наследуются: индексы — `Fin m × Fin b`.
* Порядок суммирования в теоремах — стандартный `Finset.univ`/`Finset.range` (порядок
  fp32-ядра фиксируется отдельно, `plan.rs`; здесь важны только тождества).
* L7 сформулирована почленно (`HasDerivAt` по каждому элементу матрицы) и в
  направленной форме по `t`. Полная форма Фреше (`HasFDerivAt` на `Matrix`) требует
  нормированного пространства на `Matrix`, которого в Mathlib нет (`Matrix m n α` — это
  `def`, класс инстансов не разворачивает его), а определять свой инстанс нормы в
  библиотеке — это менять постановку ради удобства записи. Направленная производная по
  всем `dN` — ровно то, что использует ручной backward (`dN = −TᵀGTᵀ`), см. `inv_grad`.
-/

open Matrix

set_option linter.unusedSectionVars false
set_option linter.unusedFintypeInType false
set_option linter.unusedDecidableInType false

namespace SpatialIntel

/-! ## Блочно-лексикографический порядок индексов `Fin m × Fin b` -/

section Order

variable {m b : ℕ}

/-- Блочно-лексикографический порядок: сначала номер блочной строки, внутри блока —
позиция. Это «настоящий» порядок индексов чанка в блочном ядре (`t = r·b + a`). -/
def blkLt (i j : Fin m × Fin b) : Prop := i.1 < j.1 ∨ (i.1 = j.1 ∧ i.2 < j.2)

/-- Линеаризация индекса: `rk (r, a) = r·b + a` (ранг = число предшественников). -/
def blkRank (i : Fin m × Fin b) : ℕ := i.1.val * b + i.2.val

lemma blkRank_lt_card (i : Fin m × Fin b) : blkRank i < m * b := by
  have h1 : i.1.val + 1 ≤ m := Nat.succ_le_of_lt i.1.isLt
  have h2 : i.2.val < b := i.2.isLt
  have h3 : (i.1.val + 1) * b ≤ m * b := Nat.mul_le_mul_right b h1
  have h4 : i.1.val * b + i.2.val < (i.1.val + 1) * b := by
    rw [Nat.succ_mul]; omega
  simp only [blkRank]; omega

/-- `blkLt` строго монотонен по `blkRank`: `i < j` (блочно-лекс) ⇒ `rk i < rk j`. -/
lemma blkRank_lt_of_blkLt {i j : Fin m × Fin b} (h : blkLt i j) : blkRank i < blkRank j := by
  rcases h with h | ⟨h1, h2⟩
  · have hi : i.2.val < b := i.2.isLt
    have hle : (i.1.val + 1) * b ≤ j.1.val * b := by
      refine Nat.mul_le_mul_right b ?_
      have hh : i.1.val < j.1.val := h
      omega
    have hlt : i.1.val * b + i.2.val < (i.1.val + 1) * b := by
      rw [Nat.succ_mul]; omega
    have hlast : j.1.val * b ≤ blkRank j := by
      simp only [blkRank]; omega
    simp only [blkRank]; omega
  · simp only [blkRank]
    rw [← h1]; omega

/-- **Строго нижняя в блочно-лексикографическом порядке матрица нильпотентна за
`m·b = card` шагов.** Схема `Warmup.strictLower_nilpotent`, но с явным рангом
`blkRank` (на `Fin m × Fin b` нет `LinearOrder`, поэтому ранг линеаризуется в `ℕ`). -/
theorem strictLower_blkLt_nilpotent (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) : N ^ (Fintype.card (Fin m × Fin b)) = 0 := by
  have key : ∀ (k : ℕ) (i j : Fin m × Fin b), (N ^ k) i j ≠ 0 → blkRank j + k ≤ blkRank i := by
    intro k
    induction k with
    | zero =>
      intro i j hij
      have h : i = j := by
        by_contra hne
        exact hij (by simp [hne])
      subst h; simp
    | succ k ih =>
      intro i j hij
      rw [pow_succ, Matrix.mul_apply] at hij
      obtain ⟨t, -, ht⟩ := Finset.exists_ne_zero_of_sum_ne_zero hij
      have h1 : (N ^ k) i t ≠ 0 := left_ne_zero_of_mul ht
      have h2 : N t j ≠ 0 := right_ne_zero_of_mul ht
      have htj : blkLt j t := by
        by_contra hc
        exact h2 (hN t j hc)
      have h1' := ih i t h1
      have h2' := blkRank_lt_of_blkLt htj
      omega
  ext i j
  by_contra hne
  have h1 := key (Fintype.card (Fin m × Fin b)) i j hne
  have h2 := blkRank_lt_card i
  have h3 : Fintype.card (Fin m × Fin b) = m * b := by
    simp [Fintype.card_prod]
  omega

end Order

end SpatialIntel

namespace SpatialIntel

/-! ## Блочная подстановка (block forward substitution) -/

section BlockSolve

variable {m b : ℕ}

/-- Блок `b×b` матрицы `N`: `N_rk` (строка `r` блочных строк, блок-столбец `k`). -/
def blkEntry (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r k : Fin m) :
    Matrix (Fin b) (Fin b) ℝ :=
  fun a d => N (r, a) (k, d)

/-- Блочная строка `b×b`-матрицы: `X_r : Fin m → Matrix (Fin b) (Fin b) ℝ`. -/
def blkRowOf (X : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r : Fin m) :
    Fin m → Matrix (Fin b) (Fin b) ℝ :=
  fun k a d => X (r, a) (k, d)

@[simp] lemma blkEntry_apply (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r k : Fin m)
    (a d : Fin b) : blkEntry N r k a d = N (r, a) (k, d) := rfl

@[simp] lemma blkRowOf_apply (X : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r k : Fin m)
    (a d : Fin b) : blkRowOf X r k a d = X (r, a) (k, d) := rfl

/-- `T_rr = (1 + N_rr)^{-1}` — обратная к диагональному блоку `b×b` (в ядре — `solve16`,
в Lean — `chunkT` внутри блока: `N_rr` строго нижнетреугольна, `nil_geom_inv`). -/
noncomputable def diagInv (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r : Fin m) :
    Matrix (Fin b) (Fin b) ℝ :=
  chunkT (C := Fin b) (blkEntry N r r)

/-- Одна блочная строка блочного обратного хода при уже посчитанных строках `prev`:

* `T_rr = diagInv N r`;
* `T_rc = −diagInv N r · (Σ_{k < r} N_rk · T_kc)` при `c < r` (`Σ_{c ≤ k < r}`
  получается автоматически: `T_kc = 0` при `k < c`);
* `T_rc = 0` при `r < c` (матрица нижнетреугольна по блокам). -/
noncomputable def blkRowStep (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r : ℕ) (ir : Fin m)
    (prev : Fin m → Fin m → Matrix (Fin b) (Fin b) ℝ) (j : Fin m) :
    Matrix (Fin b) (Fin b) ℝ :=
  if j.val = r then diagInv N ir
  else if j.val < r then
    -(diagInv N ir * (∑ k : Fin m, if k.val < r then blkEntry N ir k * prev k j else 0))
  else 0

/-- **Рекурсия по блочным строкам**: `blkRows N r` — матрица после обработки блочных
строк `0..r−1` (строка `t` заполняется на шаге `t+1` и далее не меняется). -/
noncomputable def blkRows (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    ℕ → Fin m → Fin m → Matrix (Fin b) (Fin b) ℝ
  | 0 => fun _ _ => 0
  | r + 1 => fun i j => if i.val = r then blkRowStep N r i (blkRows N r) j else blkRows N r i j

/-- **Блочный обратный ход целиком** (`blockSolve N` — решение `(1 + N)·T = 1`,
посчитанное подстановкой по `m` блочным строкам размера `b×b`). -/
noncomputable def blockSolve (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ :=
  fun i j => blkRows N m i.1 j.1 i.2 j.2

/-! ### Разворачивание рекурсии -/

lemma blkRows_zero (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    blkRows N 0 = fun _ _ => 0 := rfl

lemma blkRows_succ (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r : ℕ) :
    blkRows N (r + 1) =
      fun i j => if i.val = r then blkRowStep N r i (blkRows N r) j else blkRows N r i j := rfl

/-- Заполнение строки `r` не трогает остальные строки. -/
lemma blkRows_succ_of_ne (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) {r : ℕ} {i : Fin m}
    (h : i.val ≠ r) : blkRows N (r + 1) i = blkRows N r i := by
  rw [blkRows_succ]; simp [h]

/-- Строка, заполненная раньше, дальше не меняется. -/
lemma blkRows_stable (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    ∀ (t : ℕ) (i : Fin m), i.val < t → blkRows N (t + 1) i = blkRows N t i
  | 0, i, h => absurd h (Nat.not_lt_zero i.val)
  | t + 1, i, h => blkRows_succ_of_ne N (by omega)

/-- Строка `i` финальна уже с шага `i+1`: `blkRows N (t+k) i = blkRows N t i` при `i < t`. -/
lemma blkRows_eq_final (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (t : ℕ) (i : Fin m)
    (h : i.val < t) : ∀ k : ℕ, blkRows N (t + k) i = blkRows N t i
  | 0 => rfl
  | k + 1 => by
      have h1 : blkRows N (t + k + 1) i = blkRows N (t + k) i :=
        blkRows_stable N (t + k) i (by omega)
      rw [Nat.add_succ, h1, blkRows_eq_final N t i h k]

/-- Фильность строки: при `i < t ≤ t'` значение строки `i` одно и то же. -/
lemma blkRows_eq_of_le (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (i : Fin m) {t t' : ℕ}
    (h : i.val < t) (hle : t ≤ t') : blkRows N t' i = blkRows N t i := by
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hle
  rw [hk]
  exact blkRows_eq_final N t i h k

/-- Строка `i` в итоговой матрице — это её значение сразу после шага `i+1`. -/
lemma blkRows_final (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (i : Fin m) :
    blkRows N m i = blkRows N (i.val + 1) i :=
  blkRows_eq_of_le N i (Nat.lt_succ_self _) (Nat.succ_le_of_lt i.isLt)

/-- Строка `k` (`k < r`) уже финальна в `blkRows N r`, то есть совпадает с `blockSolve`. -/
lemma blkRows_blockSolve (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) {k : Fin m} {r : ℕ}
    (h : k.val < r) : blkRows N r k = blkRowOf (blockSolve N) k := by
  have h1 : blkRows N r k = blkRows N (k.val + 1) k :=
    blkRows_eq_of_le N k (Nat.lt_succ_self _) (by omega)
  have h2 : blkRows N m k = blkRows N (k.val + 1) k :=
    blkRows_eq_of_le N k (Nat.lt_succ_self _) (Nat.succ_le_of_lt k.isLt)
  rw [h1, ← h2]
  rfl

/-! ### Уравнения строк блочной подстановки -/

/-- Диагональный блок результата. -/
theorem blockSolve_self (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r : Fin m)
    (a d : Fin b) : blockSolve N (r, a) (r, d) = diagInv N r a d := by
  show blkRows N m r r a d = _
  rw [blkRows_final, blkRows_succ]
  simp [blkRowStep]

/-- Блоки правее диагонали — нули (матрица нижнетреугольна по блокам). -/
theorem blockSolve_upper (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) {r c : Fin m}
    (h : r.val < c.val) (a d : Fin b) : blockSolve N (r, a) (c, d) = 0 := by
  show blkRows N m r c a d = 0
  rw [blkRows_final, blkRows_succ]
  simp only [blkRowStep]
  have hne : ¬ (c.val = r.val) := by omega
  have hlt : ¬ (c.val < r.val) := by omega
  simp [hne, hlt]

/-- Строки `k < r` уже финальны внутри суммы шага: замена `blkRows` на `blockSolve`. -/
lemma blk_sum_congr (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r c : Fin m) :
    (∑ k : Fin m, if k.val < r.val then blkEntry N r k * blkRows N r.val k c else 0)
      = ∑ k : Fin m,
          if k.val < r.val then blkEntry N r k * blkRowOf (blockSolve N) k c else 0 := by
  refine Finset.sum_congr rfl (fun k _ => ?_)
  by_cases hk : k.val < r.val
  · simp only [hk, ite_true, blkRows_blockSolve N hk]
  · simp only [hk, ite_false]

/-- Блоки левее диагонали: `T_rc = −T_rr · (Σ_{k<r} N_rk·T_kc)`. -/
theorem blockSolve_lower (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) {r c : Fin m}
    (h : c.val < r.val) (a d : Fin b) :
    blockSolve N (r, a) (c, d) =
      (-(diagInv N r *
          (∑ k : Fin m,
            if k.val < r.val then blkEntry N r k * blkRowOf (blockSolve N) k c else 0))) a d := by
  show blkRows N m r c a d = _
  rw [blkRows_final, blkRows_succ]
  have hne : ¬ (c.val = r.val) := by omega
  simp only [blkRowStep, hne, ite_false, h, ite_true]
  rw [blk_sum_congr N r c]

end BlockSolve

end SpatialIntel

namespace SpatialIntel

/-! ## Вспомогательные факты о блочных индексах -/

section Helpers

variable {m b : ℕ}

/-- `(k,e)` не строго ниже `(r,a)`, если блочная строка `k` лежит ниже `r`. -/
lemma not_blkLt_of_lt {r k : Fin m} {e a : Fin b} (h : r < k) : ¬ blkLt (k, e) (r, a) := by
  rintro (h1 | ⟨h1, _⟩)
  · exact absurd h1 (not_lt.mpr (le_of_lt h))
  · exact absurd h1 (ne_of_gt h)

/-- Разные блочные строки дают разные индексы. -/
lemma mk_ne_mk_of_ne {r k : Fin m} (h : r ≠ k) (a e : Fin b) :
    ((r, a) : Fin m × Fin b) ≠ (k, e) := by
  rintro hh
  exact h (congrArg Prod.fst hh)

/-- Разбиение суммы по блочным строкам: слагаемые правее `r` нулевые, поэтому
сумма распадается на «левее `r`» и `r`-е слагаемое. -/
lemma sum_blocks {m : ℕ} (r : Fin m) (g : Fin m → ℝ) (h : ∀ k, r < k → g k = 0) :
    ∑ k, g k = (∑ k ∈ Finset.univ.filter (fun k : Fin m => k < r), g k) + g r := by
  have h1 : (∑ k ∈ Finset.univ.filter (fun k : Fin m => k ≤ r), g k) = ∑ k, g k := by
    refine Finset.sum_subset (Finset.filter_subset _ _) ?_
    intro k _ hk
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_le] at hk
    exact h k hk
  rw [← h1]
  have h2 : Finset.univ.filter (fun k : Fin m => k ≤ r)
      = insert r (Finset.univ.filter (fun k : Fin m => k < r)) := by
    ext k
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    constructor
    · intro hk
      rcases lt_or_eq_of_le hk with h' | h'
      · exact Or.inr h'
      · exact Or.inl h'
    · rintro (rfl | h')
      · exact le_rfl
      · exact le_of_lt h'
  have h3 : r ∉ Finset.univ.filter (fun k : Fin m => k < r) := by simp
  rw [h2, Finset.sum_insert h3, add_comm]

end Helpers

/-! ## Обратимость диагонального блока -/

section DiagInv

variable {m b : ℕ}

/-- Диагональный блок `b×b` строго нижнетреугольный (следствие `IsBlkStrictLower`). -/
lemma blkEntry_diag_strictLower (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) (r : Fin m) {a d : Fin b} (h : a ≤ d) :
    blkEntry N r r a d = 0 := by
  refine hN (r, a) (r, d) ?_
  rintro (h1 | ⟨-, h2⟩)
  · exact absurd h1 (lt_irrefl r)
  · exact absurd h (not_le_of_gt h2)

/-- `(1 + N_rr) · T_rr = 1`: обратная к диагональному блоку (`nil_geom_inv` внутри блока). -/
theorem diagEntry_mul_diagInv (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) (r : Fin m) :
    (1 + blkEntry N r r) * diagInv N r = 1 :=
  nil_geom_inv (blkEntry N r r)
    (strictLower_nilpotent (blkEntry N r r) (fun _ _ h => blkEntry_diag_strictLower N hN r h))

end DiagInv

/-! ## L6: `(1 + N) · blockSolve N = 1` и `blockSolve N = chunkT N` -/

section Main

variable {m b : ℕ}

/-- Слагаемое блочной строки при `k = r`: `(1_b)_{ae}` (единица блока) плюс `N_rr`. -/
lemma blk_G_diag (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r : Fin m) (a : Fin b)
    (c : Fin m) (d : Fin b) :
    (∑ e : Fin b,
        ((if ((r, a) : Fin m × Fin b) = (r, e) then (1 : ℝ) else 0) + N (r, a) (r, e))
          * blockSolve N (r, e) (c, d))
      = ∑ e : Fin b,
          ((if a = e then (1 : ℝ) else 0) + N (r, a) (r, e)) * blockSolve N (r, e) (c, d) := by
  refine Finset.sum_congr rfl (fun e _ => ?_)
  simp

/-- Сумма с коэффициентом `(1_b)_{ae} + N_rr` — это умножение `b×b`-блока на матрицу:
`Σ_e ((1_b)_{ae} + (N_rr)_{ae})·M_ed = ((1 + N_rr)·M)_{ad}`. -/
lemma blk_diag_sum (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) (r : Fin m) (a d : Fin b)
    (M : Matrix (Fin b) (Fin b) ℝ) :
    (∑ e : Fin b, ((if a = e then (1 : ℝ) else 0) + N (r, a) (r, e)) * M e d)
      = ((1 + blkEntry N r r) * M) a d := by
  rw [Matrix.mul_apply]
  refine Finset.sum_congr rfl (fun e _ => ?_)
  rw [Matrix.add_apply, Matrix.one_apply, blkEntry_apply]

/-- Блок `k`-й блочной строки нулевой при `k < c`: `T_kc = 0` (блоки выше диагонали). -/
lemma blkEntry_mul_row_eq_zero (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) {r k c : Fin m}
    (h : k < c) (a d : Fin b) : (blkEntry N r k * blkRowOf (blockSolve N) k c) a d = 0 := by
  rw [Matrix.mul_apply]
  simp only [blkEntry_apply, blkRowOf_apply]
  refine Finset.sum_eq_zero (fun e _ => ?_)
  rw [blockSolve_upper N (r := k) (c := c) h e d, mul_zero]

/-- **`(1 + N) · blockSolve N = 1`** — блочная подстановка даёт правую обратную к `1 + N`.

Доказательство — по элементам: сумма по `(k,e)` разбивается на блочные строки
`k < r`, `k = r`, `k > r` (`sum_blocks`); для `k > r` коэффициент нулевой
(`hN`: выше диагонали `N = 0`), для `k = r` работает `(1 + N_rr)·T_rr = 1`
(`diagEntry_mul_diagInv`), для `k < r` слагаемые `N_rk·T_kc` сокращаются с
`−N_rr·T_rr·(Σ_{k<r} N_rk·T_kc)` из внедиагональной части строки `r`. -/
theorem one_add_mul_blockSolve (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) : (1 + N) * blockSolve N = 1 := by
  refine Matrix.ext ?_
  rintro ⟨r, a⟩ ⟨c, d⟩
  -- нормализация: два индекса (k,e) и поэлементное `(1 + N)_{(r,a)(k,e)}`
  have hstep : ((1 + N) * blockSolve N) (r, a) (c, d)
      = ∑ k : Fin m, ∑ e : Fin b,
          ((if (r, a) = (k, e) then (1 : ℝ) else 0) + N (r, a) (k, e))
            * blockSolve N (k, e) (c, d) := by
    rw [Matrix.mul_apply, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun e _ => ?_))
    rw [Matrix.add_apply, Matrix.one_apply]
  rw [hstep]
  set G : Fin m → ℝ := fun k => ∑ e : Fin b,
      ((if (r, a) = (k, e) then (1 : ℝ) else 0) + N (r, a) (k, e))
        * blockSolve N (k, e) (c, d) with hGdef
  -- слагаемые правее `r` нулевые: `(r,a)` не ниже `(k,e)` ⇒ `N = 0`
  have hGzero : ∀ k : Fin m, r < k → G k = 0 := by
    intro k hk
    refine Finset.sum_eq_zero (fun e _ => ?_)
    have hne : ((r, a) : Fin m × Fin b) ≠ (k, e) := mk_ne_mk_of_ne (ne_of_lt hk) a e
    have hN0 : N (r, a) (k, e) = 0 := hN _ _ (not_blkLt_of_lt hk)
    simp [hne, hN0]
  -- слагаемое `k < r`: коэффициент — просто `N_rk`
  have hGlow : ∀ k : Fin m, k < r →
      G k = (blkEntry N r k * blkRowOf (blockSolve N) k c) a d := by
    intro k hk
    have hsum : (blkEntry N r k * blkRowOf (blockSolve N) k c) a d
        = ∑ e : Fin b, N (r, a) (k, e) * blockSolve N (k, e) (c, d) := by
      rw [Matrix.mul_apply]
      simp [blkEntry, blkRowOf]
    rw [hsum, hGdef]
    refine Finset.sum_congr rfl (fun e _ => ?_)
    have hne : ((r, a) : Fin m × Fin b) ≠ (k, e) := mk_ne_mk_of_ne (ne_of_gt hk) a e
    rw [ite_eq_right hne, zero_add]
  rw [sum_blocks r G hGzero, Matrix.one_apply]
  rcases lt_trichotomy r c with hlt | heq | hgt
  · -- r < c: оба слагаемых нулевые
    have hGr : G r = 0 := by
      rw [hGdef]
      refine Finset.sum_eq_zero (fun e _ => ?_)
      rw [blockSolve_upper N (r := r) (c := c) hlt e d, mul_zero]
    have hleft : (∑ k ∈ Finset.univ.filter (fun k : Fin m => k < r), G k) = 0 := by
      refine Finset.sum_eq_zero (fun k hk => ?_)
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
      rw [hGlow k hk]
      exact blkEntry_mul_row_eq_zero N (r := r) (k := k) (c := c) (by omega) a d
    have hR : (if ((r, a) : Fin m × Fin b) = (c, d) then (1 : ℝ) else 0) = 0 := by
      rw [ite_eq_right (mk_ne_mk_of_ne (ne_of_lt hlt) a d)]
    rw [hleft, hGr, hR, add_zero]
  · -- r = c: диагональный блок
    subst heq
    have hGr : G r = (if ((r, a) : Fin m × Fin b) = (r, d) then (1 : ℝ) else 0) := by
      show (∑ e : Fin b,
          ((if ((r, a) : Fin m × Fin b) = (r, e) then (1 : ℝ) else 0) + N (r, a) (r, e))
            * blockSolve N (r, e) (r, d))
        = if ((r, a) : Fin m × Fin b) = (r, d) then (1 : ℝ) else 0
      rw [blk_G_diag]
      simp only [blockSolve_self]
      rw [blk_diag_sum (N := N) (r := r) (a := a) (d := d) (M := diagInv N r),
        diagEntry_mul_diagInv N hN r, Matrix.one_apply]
      simp
    have hleft : (∑ k ∈ Finset.univ.filter (fun k : Fin m => k < r), G k) = 0 := by
      refine Finset.sum_eq_zero (fun k hk => ?_)
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
      rw [hGlow k hk]
      exact blkEntry_mul_row_eq_zero N (r := r) (k := k) (c := r) (by omega) a d
    rw [hleft, hGr, zero_add]
  · -- c < r: сокращение `N_rk·T_kc`
    set S : Matrix (Fin b) (Fin b) ℝ := ∑ k : Fin m,
        if k.val < r.val then blkEntry N r k * blkRowOf (blockSolve N) k c else 0 with hSdef
    have hrow : ∀ (e d' : Fin b), blockSolve N (r, e) (c, d') = (-(diagInv N r * S)) e d' := by
      intro e d'
      rw [blockSolve_lower N (r := r) (c := c) hgt e d', hSdef]
    have hGr : G r = -(S a d) := by
      show (∑ e : Fin b,
          ((if ((r, a) : Fin m × Fin b) = (r, e) then (1 : ℝ) else 0) + N (r, a) (r, e))
            * blockSolve N (r, e) (c, d)) = -(S a d)
      rw [blk_G_diag]
      have hcongr : (∑ e : Fin b,
            ((if a = e then (1 : ℝ) else 0) + N (r, a) (r, e)) * blockSolve N (r, e) (c, d))
          = ∑ e : Fin b,
              ((if a = e then (1 : ℝ) else 0) + N (r, a) (r, e)) * (-(diagInv N r * S)) e d := by
        refine Finset.sum_congr rfl (fun e _ => ?_)
        rw [hrow e d]
      rw [hcongr, blk_diag_sum (N := N) (r := r) (a := a) (d := d) (M := -(diagInv N r * S))]
      have halg : (1 + blkEntry N r r) * (-(diagInv N r * S)) = -(1 * S) := by
        rw [Matrix.mul_neg, ← Matrix.mul_assoc, diagEntry_mul_diagInv N hN r, Matrix.one_mul]
      rw [halg, Matrix.neg_apply, Matrix.one_mul]
    have hleft : (∑ k ∈ Finset.univ.filter (fun k : Fin m => k < r), G k) = S a d := by
      calc (∑ k ∈ Finset.univ.filter (fun k : Fin m => k < r), G k)
          = ∑ k ∈ Finset.univ.filter (fun k : Fin m => k < r),
              (blkEntry N r k * blkRowOf (blockSolve N) k c) a d := by
            refine Finset.sum_congr rfl (fun k hk => ?_)
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
            exact hGlow k hk
        _ = (∑ k ∈ Finset.univ.filter (fun k : Fin m => k < r),
              blkEntry N r k * blkRowOf (blockSolve N) k c) a d :=
            (Matrix.sum_apply ..).symm
        _ = S a d := by
            rw [hSdef, Finset.sum_filter]
            simp only [Fin.lt_def]
    have hR : (if ((r, a) : Fin m × Fin b) = (c, d) then (1 : ℝ) else 0) = 0 := by
      rw [ite_eq_right (mk_ne_mk_of_ne (ne_of_gt hgt) a d)]
    rw [hleft, hGr, hR, add_neg_cancel]

/-- **Единственность правой обратной**: из `A·X = 1` и `A·Y = 1` следует `X = Y`
(через `A⁻¹`, существующую, как только `det A ≠ 0`, что даёт уже `A·X = 1`). -/
theorem eq_of_mul_eq_one {n : Type*} [Fintype n] [DecidableEq n]
    {A X Y : Matrix n n ℝ} (hX : A * X = 1) (hY : A * Y = 1) : X = Y := by
  have hdet : IsUnit A.det := by
    rw [isUnit_iff_ne_zero]
    intro h0
    have h1 : (A * X).det = 1 := by rw [hX, Matrix.det_one]
    rw [Matrix.det_mul, h0, zero_mul] at h1
    exact one_ne_zero h1.symm
  have hTA : A⁻¹ * A = 1 := Matrix.nonsing_inv_mul A hdet
  calc X = 1 * X := (one_mul X).symm
    _ = (A⁻¹ * A) * X := by rw [hTA]
    _ = A⁻¹ * (A * X) := Matrix.mul_assoc _ _ _
    _ = A⁻¹ * 1 := by rw [hX]
    _ = A⁻¹ := Matrix.mul_one _
    _ = A⁻¹ * (A * Y) := by rw [hY, Matrix.mul_one]
    _ = (A⁻¹ * A) * Y := (Matrix.mul_assoc _ _ _).symm
    _ = 1 * Y := by rw [hTA]
    _ = Y := one_mul Y

/-- **L6 (`blockSolve_eq_chunkT`).** Блочная подстановка по `b×b`-подблокам равна
нильпотентной геометрической сумме `chunkT N = Σ_{l<C} (−N)^l` (а значит и `(1+N)⁻¹`).

Доказательство — единственность правой обратной: `one_add_mul_blockSolve` даёт
`(1+N)·blockSolve = 1`, `Warmup.nil_geom_inv` + `strictLower_blkLt_nilpotent` —
`(1+N)·chunkT = 1`. Гипотез обратимости не требуется: `N` нильпотентна по построению. -/
theorem blockSolve_eq_chunkT (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) : blockSolve N = chunkT N := by
  refine eq_of_mul_eq_one (A := 1 + N) (X := blockSolve N) (Y := chunkT N)
    (one_add_mul_blockSolve N hN) ?_
  exact nil_geom_inv N (strictLower_blkLt_nilpotent N hN)

/-- Следствие: `(1 + N) · chunkT N = 1` для блочно строго нижней `N` (без `Matrix.inv`). -/
theorem one_add_mul_chunkT (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) : (1 + N) * chunkT N = 1 := by
  rw [← blockSolve_eq_chunkT N hN]
  exact one_add_mul_blockSolve N hN

end Main

/-! ## L7: производная `N ↦ (1 + N)⁻¹` есть `dN ↦ −T·dN·T` -/

section Grad

variable {m b : ℕ}

/-- `(-(t • A))^l = (-t)^l • A^l`. -/
lemma neg_smul_pow (t : ℝ) (A : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    ∀ l : ℕ, (-(t • A)) ^ l = (-t) ^ l • A ^ l
  | 0 => by simp
  | l + 1 => by
      have hneg : -(t • A) = (-t) • A := (neg_smul t A).symm
      calc (-(t • A)) ^ (l + 1) = (-(t • A)) ^ l * (-(t • A)) := pow_succ _ _
        _ = ((-t) ^ l • A ^ l) * ((-t) • A) := by rw [neg_smul_pow t A l, hneg]
        _ = (-t) ^ l • (A ^ l * ((-t) • A)) := Matrix.smul_mul _ _ _
        _ = (-t) ^ l • ((-t) • (A ^ l * A)) := by rw [Matrix.mul_smul]
        _ = ((-t) ^ l * (-t)) • (A ^ l * A) := smul_smul _ _ _
        _ = ((-t) ^ l * (-t)) • A ^ (l + 1) := by rw [pow_succ]

/-- Разложение `chunkT` по степеням `t`: `chunkT (t • A) = Σ_{l<C} (−t)^l • A^l`. -/
lemma chunkT_smul (t : ℝ) (A : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    chunkT (t • A) = ∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b)), (-t) ^ l • A ^ l := by
  simp only [chunkT]
  exact Finset.sum_congr rfl (fun l _ => neg_smul_pow t A l)

/-- Блочно-лексикографический порядок транзитивен. -/
lemma blkLt_trans {i j k : Fin m × Fin b} (h1 : blkLt i j) (h2 : blkLt j k) : blkLt i k := by
  rcases h1 with h1 | ⟨h1a, h1b⟩ <;> rcases h2 with h2 | ⟨h2a, h2b⟩
  · exact Or.inl (lt_trans h1 h2)
  · exact Or.inl (h2a ▸ h1)
  · exact Or.inl (h1a ▸ h2)
  · exact Or.inr ⟨h1a.trans h2a, lt_trans h1b h2b⟩

/-- `blkLt` иррефлексивен. -/
lemma blkLt_irrefl (i : Fin m × Fin b) : ¬ blkLt i i := by
  rintro (h | ⟨-, h⟩) <;> exact absurd h (lt_irrefl _)

/-- Строгая нижняя треугольность (в блочно-лекс порядке) замкнута по сумме. -/
lemma strictLower_add {A B : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ}
    (hA : ∀ i j, ¬ blkLt j i → A i j = 0) (hB : ∀ i j, ¬ blkLt j i → B i j = 0) :
    ∀ i j, ¬ blkLt j i → (A + B) i j = 0 := by
  intro i j h
  rw [Matrix.add_apply, hA i j h, hB i j h, add_zero]

/-- Строгая нижняя треугольность замкнута по умножению на скаляр. -/
lemma strictLower_smul (c : ℝ) {A : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ}
    (hA : ∀ i j, ¬ blkLt j i → A i j = 0) : ∀ i j, ¬ blkLt j i → (c • A) i j = 0 := by
  intro i j h
  rw [Matrix.smul_apply, hA i j h, smul_zero]

/-- Произведение строго нижних (в блочно-лекс порядке) матриц строго нижнее. -/
lemma strictLower_mul {A B : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ}
    (hA : ∀ i j, ¬ blkLt j i → A i j = 0) (hB : ∀ i j, ¬ blkLt j i → B i j = 0) :
    ∀ i j, ¬ blkLt j i → (A * B) i j = 0 := by
  intro i j h
  rw [Matrix.mul_apply]
  refine Finset.sum_eq_zero (fun k _ => ?_)
  by_contra hne
  have h1 : A i k ≠ 0 := left_ne_zero_of_mul hne
  have h2 : B k j ≠ 0 := right_ne_zero_of_mul hne
  have hk : blkLt k i := by
    by_contra hc
    exact h1 (hA i k hc)
  have hkj : blkLt j k := by
    by_contra hc
    exact h2 (hB k j hc)
  exact h (blkLt_trans hkj hk)

/-- Степени строго нижней матрицы строго нижние (начиная с первой). -/
lemma strictLower_pow {A : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ}
    (hA : ∀ i j, ¬ blkLt j i → A i j = 0) :
    ∀ (l : ℕ) (i j : Fin m × Fin b), ¬ blkLt j i → (A ^ (l + 1)) i j = 0
  | 0, i, j, h => by simpa using hA i j h
  | l + 1, i, j, h => by
      have h1 : ∀ i j, ¬ blkLt j i → (A ^ (l + 1)) i j = 0 := strictLower_pow hA l
      have h2 : ∀ i j, ¬ blkLt j i → (A ^ (l + 1) * A) i j = 0 := strictLower_mul h1 hA
      rw [pow_succ]
      exact h2 i j h

/-- `T = chunkT N` не имеет ненулевых элементов выше диагонали. -/
lemma chunkT_apply_eq_zero (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) {i j : Fin m × Fin b} (hne : i ≠ j)
    (hlo : ¬ blkLt j i) : chunkT N i j = 0 := by
  rw [chunkT, Matrix.sum_apply]
  refine Finset.sum_eq_zero (fun l _ => ?_)
  rcases Nat.eq_zero_or_pos l with h0 | hpos
  · subst h0
    rw [pow_zero, Matrix.one_apply, ite_eq_right hne]
  · obtain ⟨l', rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : l ≠ 0)
    have hp : (-N) ^ (l' + 1) = (-1 : ℝ) ^ (l' + 1) • N ^ (l' + 1) := by
      simpa using neg_smul_pow (m := m) (b := b) 1 N (l' + 1)
    rw [hp, Matrix.smul_apply, smul_eq_mul, strictLower_pow hN l' i j hlo, mul_zero]

/-- `T · dN` строго нижняя: `T` не портит строгую нижнетреугольность `dN`. -/
lemma strictLower_chunkT_mul (N dN : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) (hdN : ∀ i j, ¬ blkLt j i → dN i j = 0) :
    ∀ i j, ¬ blkLt j i → (chunkT N * dN) i j = 0 := by
  intro i j h
  rw [Matrix.mul_apply]
  refine Finset.sum_eq_zero (fun k _ => ?_)
  by_contra hne
  have h1 : chunkT N i k ≠ 0 := left_ne_zero_of_mul hne
  have h2 : dN k j ≠ 0 := right_ne_zero_of_mul hne
  have hk : k = i ∨ blkLt k i := by
    by_contra hc
    have hki : i ≠ k := fun hh => hc (Or.inl hh.symm)
    have hlo : ¬ blkLt k i := fun hh => hc (Or.inr hh)
    exact h1 (chunkT_apply_eq_zero N hN hki hlo)
  have hkj : blkLt j k := by
    by_contra hc
    exact h2 (hdN k j hc)
  rcases hk with rfl | hk
  · exact h hkj
  · exact h (blkLt_trans hkj hk)

/-- **Точная формула (все `t`, не только первый порядок):**
`chunkT (N + t•dN) = chunkT (t • (T·dN)) · T`, где `T = chunkT N`.

Идея: `1 + N + t·dN = (1+N)·(1 + t·(T·dN))` (так как `(1+N)·T = 1`),
`(1+N)·T = 1`, `(1 + t·(T dN))·chunkT (t•(T dN)) = 1` (нильпотентность `t•(T dN)`,
`strictLower_chunkT_mul`), и единственность правой обратной (`eq_of_mul_eq_one`). -/
theorem chunkT_add_smul (N dN : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) (hdN : ∀ i j, ¬ blkLt j i → dN i j = 0)
    (t : ℝ) : chunkT (N + t • dN) = chunkT (t • (chunkT N * dN)) * chunkT N := by
  have hNt : ∀ i j, ¬ blkLt j i → (N + t • dN) i j = 0 :=
    strictLower_add hN (strictLower_smul t hdN)
  have hTd : ∀ i j, ¬ blkLt j i → (t • (chunkT N * dN)) i j = 0 :=
    strictLower_smul t (strictLower_chunkT_mul N dN hN hdN)
  have hTdnil2 : (chunkT N * dN) ^ (Fintype.card (Fin m × Fin b)) = 0 :=
    strictLower_blkLt_nilpotent _ (strictLower_chunkT_mul N dN hN hdN)
  have hTdnil : (t • (chunkT N * dN)) ^ (Fintype.card (Fin m × Fin b)) = 0 := by
    rw [smul_pow, hTdnil2, smul_zero]
  have h1 : (1 + (N + t • dN)) * chunkT (N + t • dN) = 1 :=
    nil_geom_inv _ (strictLower_blkLt_nilpotent _ hNt)
  have hfac : 1 + (N + t • dN) = (1 + N) * (1 + t • (chunkT N * dN)) := by
    rw [Matrix.mul_add, Matrix.mul_one, Matrix.mul_smul, ← Matrix.mul_assoc,
      one_add_mul_chunkT N hN, Matrix.one_mul, ← add_assoc]
  have hX : (1 + t • (chunkT N * dN)) * chunkT (t • (chunkT N * dN)) = 1 :=
    nil_geom_inv _ hTdnil
  have h2 : (1 + (N + t • dN)) * (chunkT (t • (chunkT N * dN)) * chunkT N) = 1 := by
    calc (1 + (N + t • dN)) * (chunkT (t • (chunkT N * dN)) * chunkT N)
        = ((1 + N) * (1 + t • (chunkT N * dN))) *
            (chunkT (t • (chunkT N * dN)) * chunkT N) := by rw [hfac]
      _ = (1 + N) * ((1 + t • (chunkT N * dN)) *
            (chunkT (t • (chunkT N * dN)) * chunkT N)) :=
            Matrix.mul_assoc _ _ _
      _ = (1 + N) * (((1 + t • (chunkT N * dN)) *
            chunkT (t • (chunkT N * dN))) * chunkT N) := by
            rw [Matrix.mul_assoc (1 + t • (chunkT N * dN)) _ (chunkT N)]
      _ = (1 + N) * (1 * chunkT N) := by rw [hX]
      _ = 1 := by rw [Matrix.one_mul, one_add_mul_chunkT N hN]
  exact eq_of_mul_eq_one (A := 1 + (N + t • dN)) h1 h2

/-- **L7 (`inv_grad`).** Производная отображения `N ↦ (1+N)⁻¹ = chunkT N` по
направлению строго нижней `dN` в точке `N` равна `dN ↦ −T·dN·T`, `T = chunkT N`:

`d/dt (chunkT (N + t • dN))_{ij} |_{t=0} = −(T·dN·T)_{ij}`.

Почленная формулировка (`HasDerivAt` для каждого элемента): полная производная Фреше
на `Matrix` требует нормированного пространства на `Matrix`, которого в Mathlib нет
(`Matrix` — `def`, класс инстансов его не разворачивает), а направленной формы по всем
`dN` ровно достаточно для ручного backward (`dN = −TᵀGTᵀ`, см. `inv_grad_adjoint`).

Доказательство: из `chunkT_add_smul` функция равна `(∑_{l<C+2} (−t)^l • A^l)·T`
с `A = T·dN` (расширение до `C+2` покрывает вырожденные `C = m·b ≤ 1`),
затем `HasDerivAt` по сумме мономов; в точке `0` выживает только `l = 1`. -/
theorem inv_grad (N dN : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) (hdN : ∀ i j, ¬ blkLt j i → dN i j = 0)
    (i j : Fin m × Fin b) :
    HasDerivAt (fun t : ℝ => chunkT (N + t • dN) i j) (-(chunkT N * dN * chunkT N) i j) 0 := by
  set A : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ := chunkT N * dN with hA
  have hAnil : A ^ (Fintype.card (Fin m × Fin b)) = 0 := by
    rw [hA]
    exact strictLower_blkLt_nilpotent _ (strictLower_chunkT_mul N dN hN hdN)
  have hfun : (fun t : ℝ => chunkT (N + t • dN) i j)
      = fun t : ℝ => ∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b) + 2),
          (-t) ^ l * ((A ^ l * chunkT N) i j) := by
    funext t
    rw [chunkT_add_smul N dN hN hdN t, ← hA, chunkT_smul (t := t) (A := A),
      Finset.sum_mul, Matrix.sum_apply]
    have hlhs : ∀ l ∈ Finset.range (Fintype.card (Fin m × Fin b)),
        (((-t) ^ l • A ^ l) * chunkT N) i j = (-t) ^ l * ((A ^ l * chunkT N) i j) := by
      intro l _
      rw [Matrix.smul_mul, Matrix.smul_apply, smul_eq_mul]
    rw [Finset.sum_congr rfl hlhs]
    refine Finset.sum_subset ?_ ?_
    · intro x hx
      exact Finset.mem_range.mpr
        (Nat.lt_of_lt_of_le (Finset.mem_range.mp hx) (Nat.le_add_right _ _))
    · intro x _ hx
      simp only [Finset.mem_range, not_lt] at hx
      have hCx : Fintype.card (Fin m × Fin b) ≤ x := hx
      obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hCx
      have hx0 : A ^ x = 0 := by
        rw [hk, pow_add, hAnil, zero_mul]
      rw [hx0, Matrix.zero_mul, Matrix.zero_apply, mul_zero]
  have hd : ∀ l ∈ Finset.range (Fintype.card (Fin m × Fin b) + 2),
      HasDerivAt (fun t : ℝ => (-t) ^ l * ((A ^ l * chunkT N) i j))
        (((l : ℝ) * (-(0 : ℝ)) ^ (l - 1) * (-1)) * ((A ^ l * chunkT N) i j)) 0 := by
    intro l _
    have h1 : HasDerivAt (fun t : ℝ => -t) (-1) (0 : ℝ) := (hasDerivAt_id (0 : ℝ)).neg
    exact (h1.pow l).mul_const _
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b) + 2),
        (-t) ^ l * ((A ^ l * chunkT N) i j))
      (∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b) + 2),
        ((l : ℝ) * (-(0 : ℝ)) ^ (l - 1) * (-1)) * ((A ^ l * chunkT N) i j)) 0 := by
    refine (HasDerivAt.sum hd).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun y => ?_)
    simp [Finset.sum_apply]
  rw [show (fun t : ℝ => chunkT (N + t • dN) i j) = fun t : ℝ =>
      ∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b) + 2),
        (-t) ^ l * ((A ^ l * chunkT N) i j) from hfun]
  refine hsum.congr_deriv ?_
  rw [Finset.sum_eq_single 1 ?_ ?_]
  · simp [hA, Matrix.mul_assoc]
  · intro l _ hl
    rcases Nat.eq_zero_or_pos l with h0 | hpos
    · subst h0
      simp
    · have h3 : l - 1 ≠ 0 := by omega
      rw [show (-(0 : ℝ)) = 0 by norm_num, zero_pow h3]
      ring
  · intro hmem
    exact absurd (Finset.mem_range.mpr (by omega : 1 < Fintype.card (Fin m × Fin b) + 2)) hmem

/-! ### Следствие L7 для ручного backward: `⟨G, dT⟩ = ⟨−TᵀGTᵀ, dN⟩` -/

section Adjoint

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Frobenius-свёртка через след: `⟨X, Y⟩ = tr(X·Yᵀ)`. -/
lemma frob_eq_trace (X Y : Matrix n n ℝ) : (∑ i, ∑ j, X i j * Y i j) = (X * Yᵀ).trace := by
  simp [Matrix.trace, Matrix.mul_apply, Matrix.transpose_apply]

/-- `⟨G, T·dN·T⟩ = ⟨Tᵀ·G·Tᵀ, dN⟩` — индексное тождество (цикличность следа),
без каких-либо гипотез о `T`, `dN`, `G`. -/
lemma frob_adjoint_core (T dN G : Matrix n n ℝ) :
    (∑ i, ∑ j, G i j * (T * dN * T) i j) = ∑ i, ∑ j, (Tᵀ * G * Tᵀ) i j * dN i j := by
  rw [frob_eq_trace, frob_eq_trace, Matrix.transpose_mul, Matrix.transpose_mul,
    ← Matrix.mul_assoc G Tᵀ (dNᵀ * Tᵀ), ← Matrix.mul_assoc (G * Tᵀ) dNᵀ Tᵀ,
    Matrix.trace_mul_cycle, ← Matrix.mul_assoc Tᵀ G Tᵀ]

/-- То же с минусом: `⟨G, −T·dN·T⟩ = ⟨−Tᵀ·G·Tᵀ, dN⟩`. -/
lemma frob_adjoint_core_neg (T dN G : Matrix n n ℝ) :
    (∑ i, ∑ j, G i j * (-(T * dN * T)) i j)
      = ∑ i, ∑ j, (-(Tᵀ * G * Tᵀ)) i j * dN i j := by
  simp only [Matrix.neg_apply, mul_neg, neg_mul, Finset.sum_neg_distrib]
  rw [frob_adjoint_core]

end Adjoint

/-- **L7, следствие для реализации (`op.rs`, ручной backward).** Если `dT = −T·dN·T`
(`T = chunkT N`), то скалярное произведение с любым `G` переносится на `dN` по формуле
`⟨G, dT⟩ = ⟨−Tᵀ·G·Tᵀ, dN⟩`, то есть **градиент по `N` равен `dN = −Tᵀ·G·Tᵀ`** — ровно
то, что считают два обычных matmul-а в backward-е ядра `solve_tril` (отдельное
backward-ядро не нужно, `perf-plan` §5 K1). -/
theorem inv_grad_adjoint (N dN G : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    (∑ i, ∑ j, G i j * (-(chunkT N * dN * chunkT N)) i j)
      = ∑ i, ∑ j, (-((chunkT N)ᵀ * G * (chunkT N)ᵀ)) i j * dN i j :=
  frob_adjoint_core_neg _ _ _

end Grad

end SpatialIntel
