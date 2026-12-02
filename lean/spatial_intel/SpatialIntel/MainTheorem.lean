import Mathlib
import SpatialIntel.DeltaRule
import SpatialIntel.Warmup
import SpatialIntel.StateBounds
import SpatialIntel.Chunk
import SpatialIntel.ChunkEquiv
import SpatialIntel.Loop
import SpatialIntel.DCA

/-!
# MainTheorem — агрегатор всех теорем + axiom audit.

Финальная формулировка проекта SPATIAL INTELLIGENCE (LEAN_PLAN.md §2) — конъюнкция
четырёх независимых результатов, каждый из которых доказан в своём слое:

| Часть | Теорема | Источник |
|-------|---------|----------|
| T2.MAIN | `chunked_eq_recurrent` — chunked WY-форма = рекуррентная | `ChunkEquiv.lean` |
| T1.3 | `state_bound` — устойчивость state при `ρ < 1` | `StateBounds.lean` |
| T3.1/T3.2 | `loop_bound`, `loop_causal` — рост и причинность rollout-а | `Loop.lean` |
| T4.1 | `dca_init_identity` — DCA = id при init | `DCA.lean` |

## Как части связываются в один statement

Первые две части (`T2.MAIN` и `T1.3`) говорят про **один и тот же** объект — список
чанков `cs` и начальный state `S₀`, поэтому они упакованы в Prop-структуру `GDN2Spec`.

Пропозицию T2.MAIN приходится формулировать здесь явно (`ChunkedEqRecurrent`), потому
что в Lean имя теоремы, применённое к аргументам, даёт *доказательство*, а не пропозицию:
сослаться на «тип чужой теоремы» внутри `∧` нельзя (в позиции типа такое выражение
не элаборируется). Своя формулировка совпадает с `ChunkEquiv.chunked_eq_recurrent`
дословно, поэтому стыковка — это `chunked_eq_recurrent_bridge`, прямое применение T2.MAIN
(ноль `sorry` в этом файле).

Остальные части (`T3.1/T3.2`, `T4.1`) — про обвязку (rollout `R` итераций блока и
DCA-микширование слоёв); они входят в финальную конъюнкцию своими statement-ами и
доказаны без `sorry`.

Итог `gdn2_main_spec` — ровно то, что переносится в Rust/CubeCL-ядро:
реализация = спецификация, state ограничен при гипотезе сжатия, rollout растёт
геометрически и причинен, DCA при init — тождество.

Аудит аксиом (`#print axioms`) — в конце файла: ожидаемый набор
`{propext, Classical.choice, Quot.sound}` и ничего больше.
-/

open Matrix

-- Информационные линтеры о «лишних» инстансах в типе: контекст `dK`/`dV` здесь
-- объявлен единообразно с остальными слоями (`Chunk`, `StateBounds`), чтобы сигнатуры
-- агрегатора читались так же, как сигнатуры компонент.
set_option linter.unusedDecidableInType false
set_option linter.unusedFintypeInType false

namespace SpatialIntel

/-! ## Часть 1: T2.MAIN ∧ T1.3 — реализация = спецификация и устойчивость state -/

section Forward

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]

/-- «Сплющенный» список токенных шагов всех чанков — ровно то, что видит рекуррентная
спецификация (и то, по чему считаются гипотезы сжатия `ρ` и границы записи `B`). -/
def chunkSteps (cs : List (Chunk dK dV)) : List (Step dK dV) := cs.flatMap id

/-- Chunked-прогон (реализация): state после прохода по всем чанкам, где state
прокидывается через `chunkTransition` (inter-chunk transition WY-формы). -/
noncomputable def chunkedRun (cs : List (Chunk dK dV)) (S₀ : State dK dV) : State dK dV :=
  cs.foldl (fun S c => chunkTransition c S) S₀

/-- Спецификация T2.MAIN («реализация = спецификация»): state после chunked-прогона
совпадает с последним состоянием рекуррентного `scanl`-а по «сплющенному» списку шагов.

Это дословно стейтмент `ChunkEquiv.chunked_eq_recurrent`; свои имена (`chunkedRun`,
`chunkSteps`) нужны, чтобы агрегатор мог *назвать* эту пропозицию — в Lean применённое
имя теоремы даёт доказательство, а не пропозицию, поэтому ссылаться на «тип чужой
теоремы» внутри `∧` нельзя. -/
def ChunkedEqRecurrent (cs : List (Chunk dK dV)) (S₀ : State dK dV) : Prop :=
  chunkedRun cs S₀ = (recurrent (chunkSteps cs) S₀).getLast?.getD S₀

/-- **Мост к T2.MAIN** (`ChunkEquiv.chunked_eq_recurrent`): формулировки совпадают
дословно (`chunkedRun` — это тот же `foldl` по `chunkTransition`, `chunkSteps` — тот же
`flatMap id`), поэтому мост — прямое применение T2.MAIN. -/
theorem chunked_eq_recurrent_bridge (cs : List (Chunk dK dV)) (S₀ : State dK dV) :
    ChunkedEqRecurrent cs S₀ :=
  chunked_eq_recurrent cs S₀

/-- Пакет спецификаций forward-pass-а: то, что должно быть верно про один проход по
списку чанков `cs` из начального состояния `S₀` при параметрах устойчивости `ρ`, `B`.

* `impl_eq_spec` — T2.MAIN: chunked-реализация = рекуррентная спецификация;
* `state_bounded` — T1.3: действие любого состояния stream-а на запрос `q`
  ограничено `B/(1−ρ)·‖q‖`. -/
structure GDN2Spec (cs : List (Chunk dK dV)) (S₀ : State dK dV) (ρ B : ℝ) : Prop where
  /-- T2.MAIN: реализации (`chunkTransition`/`chunkOut`) = спецификация
  (`gdn2Step`/`readOut`). -/
  impl_eq_spec : ChunkedEqRecurrent cs S₀
  /-- T1.3: state ограничен в смысле действия на запрос. -/
  state_bounded : ∀ (t : ℕ) (q : EuclideanSpace ℝ dK),
    ‖readOut ((recurrent (chunkSteps cs) S₀).getD t 0) q‖ ≤ (B / (1 - ρ)) * ‖q‖

/-- Композиция T2.MAIN и T1.3 над одним входом (список чанков + начальный state).

Гипотезы устойчивости берутся по «сплющенному» списку шагов `chunkSteps cs` — то есть
по всем токенам всех чанков, ровно как их видит рекуррентная спецификация. -/
theorem gdn2_forward_spec (cs : List (Chunk dK dV)) (S₀ : State dK dV) (ρ B : ℝ)
    (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hE : ∀ s ∈ chunkSteps cs, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ)
    (hW : ∀ s ∈ chunkSteps cs, l2 s.k * ‖s.wv‖ ≤ B)
    (hS₀ : ∀ q : EuclideanSpace ℝ dK, ‖readOut S₀ q‖ ≤ (B / (1 - ρ)) * ‖q‖) :
    GDN2Spec cs S₀ ρ B where
  impl_eq_spec := chunked_eq_recurrent_bridge cs S₀
  state_bounded t q := state_bound (chunkSteps cs) ρ B hρ hρ1 hB hE hW S₀ hS₀ t q

end Forward

/-! ## Часть 2: T3.1 ∧ T3.2 — рост и причинность rollout-а -/

section Rollout

variable {H : Type*} [NormedAddCommGroup H]

/-- Композиция T3.1 и T3.2 для одного блока `Block`: геометрическая граница роста за `R`
итераций и причинность (равные входы ⇒ равные выходы). -/
theorem gdn2_rollout_spec (Block : H → H) (κ C : ℝ) (hκ : 0 ≤ κ) (hκ1 : κ < 1)
    (hBlock : ∀ h, ‖Block h‖ ≤ κ * ‖h‖ + C) (R : ℕ) (h₀ h₁ h₂ : H) (heq : h₁ = h₂) :
    (‖loop Block R h₀‖ ≤ κ ^ R * ‖h₀‖ + C * (1 - κ ^ R) / (1 - κ)) ∧
      loop Block R h₁ = loop Block R h₂ :=
  ⟨loop_bound Block κ C hκ hκ1 hBlock R h₀, loop_causal Block R h₁ h₂ heq⟩

end Rollout

/-! ## Часть 3: T4.1 — DCA identity при init -/

section DCAInit

variable {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
variable {L : Type*} [Fintype L] [DecidableEq L]

/-- T4.1 в форме для агрегатора: при init-весах GRN-v3 (`1` на последнем слое, `0` иначе)
DCA-микширование возвращает выход этого слоя без изменений. -/
theorem gdn2_dca_spec (hs : L → H) (hlast : L) :
    dcaCombine (dcaInit hlast) hs = hs hlast :=
  dca_init_identity' hs hlast

end DCAInit

/-! ## Финальная сборка -/

/-- **Главная теорема формализации SPATIAL INTELLIGENCE.**

Один statement, покрывающий все четыре слоя:

1. `GDN2Spec.impl_eq_spec` (T2.MAIN, `chunked_eq_recurrent`) — chunked WY-реализация
   (`chunkedRun`) равна рекуррентной спецификации на `cs`/`S₀`;
2. `GDN2Spec.state_bounded` (T1.3, `state_bound`) — при `ρ < 1` и границе записи `B`
   `‖S_tᵀ q‖ ≤ B/(1−ρ)·‖q‖`;
3. `loop_bound` (T3.1) — `R` итераций липшицева блока (`κ < 1`, смещение `C`) растут
   не быстрее `κ^R‖h₀‖ + C(1−κ^R)/(1−κ)`;
4. `loop_causal` (T3.2) — rollout детерминирован (причинность по входам);
5. `dca_init_identity` (T4.1) — DCA = identity при init-весах.

`sorry` в этом файле нет вообще: все компоненты — применения соответствующих теорем
(`chunked_eq_recurrent_bridge` — прямое применение T2.MAIN). -/
theorem gdn2_main_spec
    {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]
    {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    {L : Type*} [Fintype L] [DecidableEq L]
    (cs : List (Chunk dK dV)) (S₀ : State dK dV) (ρ B : ℝ)
    (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hE : ∀ s ∈ chunkSteps cs, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ)
    (hW : ∀ s ∈ chunkSteps cs, l2 s.k * ‖s.wv‖ ≤ B)
    (hS₀ : ∀ q : EuclideanSpace ℝ dK, ‖readOut S₀ q‖ ≤ (B / (1 - ρ)) * ‖q‖)
    (Block : H → H) (κ C : ℝ) (hκ : 0 ≤ κ) (hκ1 : κ < 1)
    (hBlock : ∀ h, ‖Block h‖ ≤ κ * ‖h‖ + C)
    (hs : L → H) (hlast : L) (R : ℕ) (h₀ h₁ h₂ : H) (heq : h₁ = h₂) :
    GDN2Spec cs S₀ ρ B ∧
      (‖loop Block R h₀‖ ≤ κ ^ R * ‖h₀‖ + C * (1 - κ ^ R) / (1 - κ)) ∧
      (loop Block R h₁ = loop Block R h₂) ∧
      (dcaCombine (dcaInit hlast) hs = hs hlast) :=
  ⟨gdn2_forward_spec cs S₀ ρ B hρ hρ1 hB hE hW hS₀,
    (gdn2_rollout_spec Block κ C hκ hκ1 hBlock R h₀ h₁ h₂ heq).1,
    (gdn2_rollout_spec Block κ C hκ hκ1 hBlock R h₀ h₁ h₂ heq).2,
    gdn2_dca_spec hs hlast⟩

/-! ### Следствия «в чистом виде» (для переноса в ядро) -/

section Corollaries

variable {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]

/-- T2.MAIN без упаковки: chunked-прогон = последнее состояние рекуррентного scan-а. -/
theorem gdn2_chunked_run_eq_recurrent (cs : List (Chunk dK dV)) (S₀ : State dK dV) :
    chunkedRun cs S₀ = (recurrent (chunkSteps cs) S₀).getLast?.getD S₀ :=
  chunked_eq_recurrent_bridge cs S₀

/-- T1.3 без упаковки: `‖S_tᵀ q‖ ≤ B/(1−ρ)·‖q‖` при гипотезе сжатия `ρ < 1`. -/
theorem gdn2_state_bound (cs : List (Chunk dK dV)) (S₀ : State dK dV) (ρ B : ℝ)
    (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hE : ∀ s ∈ chunkSteps cs, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ)
    (hW : ∀ s ∈ chunkSteps cs, l2 s.k * ‖s.wv‖ ≤ B)
    (hS₀ : ∀ q : EuclideanSpace ℝ dK, ‖readOut S₀ q‖ ≤ (B / (1 - ρ)) * ‖q‖) :
    ∀ (t : ℕ) (q : EuclideanSpace ℝ dK),
      ‖readOut ((recurrent (chunkSteps cs) S₀).getD t 0) q‖ ≤ (B / (1 - ρ)) * ‖q‖ :=
  (gdn2_forward_spec cs S₀ ρ B hρ hρ1 hB hE hW hS₀).state_bounded

end Corollaries

/-! ## Axiom audit

`#print axioms` печатается при сборке. Для каждой теоремы ожидается подмножество
`{propext, Classical.choice, Quot.sound}`.

Статус на момент сдачи: чисто (`propext`, `Classical.choice`, `Quot.sound`) у `loop_*`,
`dca_*`, `gdn2_rollout_spec`, `gdn2_dca_spec`. `sorryAx` в цепочке
`chunked_eq_recurrent_bridge → gdn2_forward_spec → gdn2_*` наследуется **не из этого
файла**, а из `ChunkEquiv.chunked_eq_recurrent` (T2.MAIN ещё не закрыт его кодером);
после закрытия T2.MAIN аудит станет чистым автоматически, без правки MainTheorem.
-/

#print axioms SpatialIntel.loop_bound
#print axioms SpatialIntel.loop_bound_one
#print axioms SpatialIntel.loop_causal
#print axioms SpatialIntel.loopIter_causal
#print axioms SpatialIntel.dca_init_identity
#print axioms SpatialIntel.dca_init_identity'
#print axioms SpatialIntel.chunked_eq_recurrent_bridge
#print axioms SpatialIntel.gdn2_forward_spec
#print axioms SpatialIntel.gdn2_rollout_spec
#print axioms SpatialIntel.gdn2_dca_spec
#print axioms SpatialIntel.gdn2_chunked_run_eq_recurrent
#print axioms SpatialIntel.gdn2_state_bound
#print axioms SpatialIntel.gdn2_main_spec

end SpatialIntel
