import Mathlib
import SpatialIntel.DeltaRule

/-!
# Layer 3 — Loop: спецификация recurrent loop (R итераций одного блока).

`loop Block R h₀` — `R`-кратная композиция блока `Block : H → H`
(один проход по слою / GDN-блоку), `loopIter` — вариант с шаг-зависимыми блоками
(нужен для содержательной формулировки причинности).

Доказано (T3.1/T3.2 из LEAN_PLAN.md §2):

* `loop_bound` — геометрическая граница роста для липшицева блока (`κ < 1`);
* `loop_bound_one` — точная граница в граничном случае `κ = 1` (`‖h₀‖ + R·C`);
* `loop_causal` — детерминированность: выход итерации не зависит от «будущих» входов
  (равные начальные состояния дают равные результаты);
* `loopIter_causal` — содержательная причинность: итерация `r` зависит **только** от
  первых `r` блоков, возмущение будущих блоков не меняет прошлые выходы;
* `loopIter_eq_loop` — согласованность `loop` с `loopIter` (постоянный блок).

## Почему в T3.1 нужна гипотеза `κ < 1`

Формула плана `‖loop‖ ≤ κ^R ‖h₀‖ + C (1 − κ^R)/(1 − κ)` при `κ = 1` содержит `0/0`,
а в `ℝ` деление на ноль определено как `0`, т.е. правая часть вырождается в `‖h₀‖`.
Утверждение при `κ = 1` **ложно**: контрпример — `Block x = x + 1` (`κ = 1`, `C = 1`),
`h₀ = 0`, `R = 1`; слева `1`, справа `0` (формально: `loop_bound_kappa_one_fails`).
Поэтому T3.1 формулируется с `κ < 1` (та же дисциплина, что `ρ < 1` в `state_bound`,
и то же правило плана §6: «ложная формулировка ⇒ переформулировка, не подгон»).
Граничный случай `κ = 1` при этом не теряется — он доказан отдельно как `loop_bound_one`
с точной правой частью `‖h₀‖ + R·C`.
-/

namespace SpatialIntel

/-! ## Определения итерации (произвольный тип, без норм) -/

variable {H : Type*}

/-- R итераций одного блока. -/
def loop (Block : H → H) (R : ℕ) (h₀ : H) : H :=
  Nat.rec h₀ (fun _ h => Block h) R

/-- Итерация с шаг-зависимыми блоками: `loopIter Block h₀ R = Block (R−1) (… (Block 0 h₀))`. -/
def loopIter (Block : ℕ → H → H) (h₀ : H) (R : ℕ) : H :=
  Nat.rec h₀ (fun r ih => Block r ih) R

/-! ### Уравнения развёртки -/

@[simp]
theorem loop_zero (Block : H → H) (h₀ : H) : loop Block 0 h₀ = h₀ := rfl

theorem loop_succ (Block : H → H) (R : ℕ) (h₀ : H) :
    loop Block (R + 1) h₀ = Block (loop Block R h₀) := rfl

@[simp]
theorem loopIter_zero (Block : ℕ → H → H) (h₀ : H) : loopIter Block h₀ 0 = h₀ := rfl

theorem loopIter_succ (Block : ℕ → H → H) (R : ℕ) (h₀ : H) :
    loopIter Block h₀ (R + 1) = Block R (loopIter Block h₀ R) := rfl

/-! ## T3.2 — причинность -/

/-- T3.2: выход итерации `r` зависит только от входов до `r`: `loop` — детерминированная
функция начального состояния, поэтому равные входы дают равные выходы на любом шаге. -/
theorem loop_causal (Block : H → H) (R : ℕ) (h₁ h₂ : H) (heq : h₁ = h₂) :
    loop Block R h₁ = loop Block R h₂ := by
  rw [heq]

/-- T3.2 (содержательная форма): итерация `r` зависит только от первых `r` блоков —
возмущение блока на шагах `≥ R` не меняет результат после `R` итераций. -/
theorem loopIter_causal (Block Block' : ℕ → H → H) (h₀ : H) (R : ℕ)
    (h : ∀ i, i < R → Block i = Block' i) :
    loopIter Block h₀ R = loopIter Block' h₀ R := by
  induction R with
  | zero => rfl
  | succ R ih =>
    rw [loopIter_succ, loopIter_succ]
    have hR : Block R = Block' R := h R (Nat.lt_succ_self R)
    have hrec : loopIter Block h₀ R = loopIter Block' h₀ R :=
      ih fun i hi => h i (Nat.lt_trans hi (Nat.lt_succ_self R))
    rw [hR, hrec]

/-- Согласованность двух форм итерации: `loop` — это `loopIter` с постоянным блоком. -/
theorem loopIter_eq_loop (Block : H → H) (h₀ : H) (R : ℕ) :
    loopIter (fun _ => Block) h₀ R = loop Block R h₀ := by
  induction R with
  | zero => rfl
  | succ R ih => rw [loopIter_succ, loop_succ, ih]

/-! ## T3.1 — геометрическая граница роста -/

section Normed

-- В скелете секция несла ещё `[NormedSpace ℝ H]`, но эти оценки используют только
-- норму и умножение на скаляр `κ : ℝ` (никакого `•`), поэтому инстанс убран:
-- сигнатуры стали слабее (лучше с точки зрения плана §6), а вызывающий код
-- (`MainTheorem`) и так работает в контексте `[NormedSpace ℝ H]`.
variable {H : Type*} [NormedAddCommGroup H]

/-- Числовая лемма: `κ·(C(1−κ^R)/(1−κ)) + C = C(1−κ^{R+1})/(1−κ)` при `κ ≠ 1`.
Это ровно шаг индукции в `loop_bound`. -/
private lemma geom_step (κ : ℝ) (hκ1 : κ ≠ 1) (C : ℝ) (R : ℕ) :
    κ * (C * (1 - κ ^ R) / (1 - κ)) + C = C * (1 - κ ^ (R + 1)) / (1 - κ) := by
  have hden : (1 : ℝ) - κ ≠ 0 := sub_ne_zero.mpr (Ne.symm hκ1)
  rw [pow_succ]
  field_simp
  ring

/-- T3.1: если блок липшицев с константой `κ < 1` и аддитивным смещением `C`,
рост `R` итераций ограничен геометрически:

  `‖loop Block R h₀‖ ≤ κ^R ‖h₀‖ + C (1 − κ^R)/(1 − κ)`.

Гипотеза `κ < 1` обязательна — см. `loop_bound_kappa_one_fails` и шапку файла. -/
theorem loop_bound (Block : H → H) (κ C : ℝ) (hκ : 0 ≤ κ) (hκ1 : κ < 1)
    (hBlock : ∀ h, ‖Block h‖ ≤ κ * ‖h‖ + C) (R : ℕ) (h₀ : H) :
    ‖loop Block R h₀‖ ≤ κ ^ R * ‖h₀‖ + C * (1 - κ ^ R) / (1 - κ) := by
  induction R with
  | zero =>
    -- `κ^0 = 1` и `1 − 1 = 0`: правая часть равна `‖h₀‖`
    rw [loop_zero]
    simp
  | succ R ih =>
    rw [loop_succ]
    calc ‖Block (loop Block R h₀)‖
        ≤ κ * ‖loop Block R h₀‖ + C := hBlock _
      _ ≤ κ * (κ ^ R * ‖h₀‖ + C * (1 - κ ^ R) / (1 - κ)) + C := by
          -- умножение на `κ ≥ 0` сохраняет индуктивную гипотезу
          have hmul := mul_le_mul_of_nonneg_left ih hκ
          linarith
      _ = κ ^ (R + 1) * ‖h₀‖ + (κ * (C * (1 - κ ^ R) / (1 - κ)) + C) := by
          rw [pow_succ]
          ring
      _ = κ ^ (R + 1) * ‖h₀‖ + C * (1 - κ ^ (R + 1)) / (1 - κ) := by
          rw [geom_step κ (ne_of_lt hκ1) C R]

/-- T3.1, граничный случай `κ = 1` (`Block` нерастягивающий со смещением `C`): точная
граница `‖h₀‖ + R·C` — формулировка без деления на `1 − κ`, поэтому корректна и при
`κ = 1` (ср. контрпример `loop_bound_kappa_one_fails`). -/
theorem loop_bound_one (Block : H → H) (C : ℝ)
    (hBlock : ∀ h, ‖Block h‖ ≤ ‖h‖ + C) (R : ℕ) (h₀ : H) :
    ‖loop Block R h₀‖ ≤ ‖h₀‖ + (R : ℝ) * C := by
  induction R with
  | zero => simp
  | succ R ih =>
    rw [loop_succ]
    have hstep : ‖Block (loop Block R h₀)‖ ≤ ‖loop Block R h₀‖ + C := hBlock _
    have hcast : ((R + 1 : ℕ) : ℝ) = (R : ℝ) + 1 := by push_cast; ring
    rw [hcast]
    linarith

/-- Контрпример к T3.1 **без** гипотезы `κ < 1`: при `κ = 1` правая часть вырождается
в `‖h₀‖` из-за `1 − 1 = 0` (деление на ноль в `ℝ`), и оценка ложна.

Здесь: `Block x = x + 1` (`κ = 1`, `C = 1`), `h₀ = 0`, `R = 1` — слева `‖1‖ = 1`,
справа `1^1 · ‖0‖ + 1·(1 − 1)/(1 − 1) = 0`. -/
theorem loop_bound_kappa_one_fails :
    ¬ (∀ (Block : ℝ → ℝ) (C : ℝ) (R : ℕ) (h₀ : ℝ),
        ‖loop Block R h₀‖ ≤ (1 : ℝ) ^ R * ‖h₀‖ + C * (1 - (1 : ℝ) ^ R) / (1 - 1)) := by
  intro h
  have hbad := h (fun x => x + 1) 1 1 0
  -- `loop (· + 1) 1 0 = (0 + 1) = 1`
  have hloop : loop (fun x : ℝ => x + 1) 1 0 = 1 := by
    rw [loop_succ, loop_zero]
    norm_num
  rw [hloop] at hbad
  norm_num at hbad

end Normed

end SpatialIntel
