import Mathlib

/-!
# Layer 0 — DeltaRule: базовые определения GDN-2 (замороженные конвенции LEAN_PLAN.md §0)

Ориентация state: `S : Matrix dK dV ℝ`, из decode-ядра: `h += k·v'ᵀ; o = hᵀq`.
Decay `g` — скаляр на токен. Erase канальный: `u = b ⊙ k`.
-/

open Matrix

namespace SpatialIntel

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]

abbrev Vec (d : Type*) := d → ℝ
abbrev State (dK dV : Type*) := Matrix dK dV ℝ

/-- Один шаг GDN-2. `u = b ⊙ k` (erase direction), `wv = w ⊙ v` (write direction), `g` — скалярный decay. -/
structure Step (dK dV : Type*) where
  k : Vec dK
  u : Vec dK
  g : ℝ
  wv : Vec dV

/-- Erase-оператор: `I − k uᵀ`. -/
def erase {dK : Type*} [Fintype dK] [DecidableEq dK] (s : Step dK dV) : Matrix dK dK ℝ :=
  1 - vecMulVec s.k s.u

/-- GDN-2 state update: `S ↦ (I − k uᵀ) · (e^g • S) + k wvᵀ`. -/
noncomputable def gdn2Step (s : Step dK dV) (S : State dK dV) : State dK dV :=
  erase s * (Real.exp s.g • S) + vecMulVec s.k s.wv

/-- Рекуррентная (ground truth) семантика: scan по списку шагов. -/
noncomputable def recurrent (steps : List (Step dK dV)) (S₀ : State dK dV) : List (State dK dV) :=
  List.scanl (fun S s => gdn2Step s S) S₀ steps

/-- Выход на шаге: `o_t = S_tᵀ q` — здесь как действие state на вектор запроса. -/
def readOut (S : State dK dV) (q : Vec dK) : Vec dV :=
  fun j => ∑ i, S i j * q i

end SpatialIntel
