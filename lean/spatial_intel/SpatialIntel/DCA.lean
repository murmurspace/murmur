import Mathlib

/-!
# Layer 4 — DCA: GRN-v3 как linear combination по слоям; identity при init (b=1, w=0).

`dcaCombine w hs = Σ_l w l • hs l` — взвешенная сумма выходов слоёв `hs`.
При инициализации «все веса на последнем слое» (`w = 1` на `hlast`, `0` на остальных)
DCA-смешивание — тождественное отображение: `dca_init_identity` (T4.1).

## Уточнение сигнатуры (мелкая правка скелета)

В скелете `L` нёс только `[Fintype L]`, но терм `if l = hlast then 1 else 0` требует
`Decidable (l = hlast)`; без `[DecidableEq L]` файл не элаборируется (ошибка синтеза
инстанса, а не математики). Добавлен `[DecidableEq L]` — это единственная правка сигнатуры,
определение `dcaCombine` и формулировка теоремы не изменены.
-/

namespace SpatialIntel

/-! ## Определения -/

section Combine

variable {L H : Type*} [Fintype L] [AddCommGroup H] [Module ℝ H]

/-- GRN-комбинация: взвешенная сумма выходов слоёв. -/
def dcaCombine (w : L → ℝ) (hs : L → H) : H :=
  ∑ l, w l • hs l

end Combine

section InitWeight

variable {L : Type*} [DecidableEq L]

/-- Init-веса GRN-v3: `1` на последнем слое `hlast`, `0` на остальных. -/
def dcaInit (hlast : L) : L → ℝ := fun l => if l = hlast then 1 else 0

/-- Sanity-check: вне `hlast` init-вес равен нулю, т.е. вся масса весов действительно
сосредоточена на последнем слое (это то, что использует `dca_init_identity`). -/
theorem dcaInit_eq_zero {hlast l : L} (h : l ≠ hlast) : dcaInit hlast l = 0 := by
  simp [dcaInit, h]

/-- Sanity-check: на самом `hlast` init-вес равен единице. -/
@[simp] theorem dcaInit_eq_one (hlast : L) : dcaInit hlast hlast = 1 := by
  simp [dcaInit]

end InitWeight

/-! ## T4.1 — identity при init -/

section Identity

variable {L H : Type*} [Fintype L] [DecidableEq L] [AddCommGroup H] [Module ℝ H]

/-- T4.1: при init (вес 1 на последнем слое, 0 остальные) DCA = identity.

Схема: индикатор выносится из скалярного множителя
(`(if p then 1 else 0) • x = if p then x else 0`: `split_ifs` + `one_smul`/`zero_smul`),
после чего сумма по `univ` схлопывается леммой `Finset.sum_ite_eq'`
(`Σ_l (if l = a then f l else 0) = f a`, так как `a ∈ univ`). -/
theorem dca_init_identity (hs : L → H) (hlast : L) :
    dcaCombine (fun l => if l = hlast then 1 else 0) hs = hs hlast := by
  classical
  have hterm : ∀ l, (if l = hlast then (1 : ℝ) else 0) • hs l
      = if l = hlast then hs l else 0 := by
    intro l
    split <;> simp
  simp only [dcaCombine, hterm]
  rw [Finset.sum_ite_eq']
  simp

/-- T4.1 в терминах `dcaInit` (форма для агрегатора `MainTheorem`). -/
theorem dca_init_identity' (hs : L → H) (hlast : L) :
    dcaCombine (dcaInit hlast) hs = hs hlast :=
  dca_init_identity hs hlast

end Identity

end SpatialIntel
