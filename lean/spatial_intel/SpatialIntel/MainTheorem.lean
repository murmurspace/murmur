import Mathlib
import SpatialIntel.DeltaRule
import SpatialIntel.Warmup
import SpatialIntel.StateBounds
import SpatialIntel.Chunk
import SpatialIntel.ChunkEquiv
import SpatialIntel.Loop
import SpatialIntel.DCA
import SpatialIntel.Recompute
import SpatialIntel.CE
import SpatialIntel.SolveTril
import SpatialIntel.FpBounds

/-!
# MainTheorem — агрегатор всех теорем + axiom audit.

Финальная формулировка проекта SPATIAL INTELLIGENCE (LEAN_PLAN.md §2) — конъюнкция
пяти независимых результатов, каждый из которых доказан в своём слое:

| Часть | Теорема | Источник |
|-------|---------|----------|
| T2.MAIN | `chunked_eq_recurrent` — chunked WY-форма = рекуррентная | `ChunkEquiv.lean` |
| T2.C | `wy_chunk_outs`, `chunked_outs_eq_recurrent` — intra-chunk выходы = `readOut` по рекуррентным состояниям | `ChunkEquiv.lean` |
| T1.3 | `state_bound` — устойчивость state при `ρ < 1` | `StateBounds.lean` |
| T3.1/T3.2 | `loop_bound`, `loop_causal` — рост и причинность rollout-а | `Loop.lean` |
| T4.1 | `dca_init_identity` — DCA = id при init | `DCA.lean` |
| K1 (L6–L9) | `blockSolve_eq_chunkT`, `inv_grad`, `solve_bound` — блочный солвер `solve_tril`, его градиент `−T·dN·T` и граница роста | `SolveTril.lean`, `FpBounds.lean` |
| L1 | `surrogate_grad_eq`, `recompute_eq_grad` — суррогатный backward = градиент лосса, recompute даёт тот же градиент | `Recompute.lean` |
| L2–L5 | `lse_append`, `lse_blocks`, `chunked_ce_eq`, `ce_grad` — блочный logsumexp, chunked CE, градиент CE | `CE.lean` |

## Как части связываются в один statement

Первые три части (`T2.MAIN`, `T2.C` и `T1.3`) говорят про **один и тот же** объект —
список чанков `cs` и начальный state `S₀`, поэтому они упакованы в Prop-структуру
`GDN2Spec`.

Пропозицию T2.MAIN приходится формулировать здесь явно (`ChunkedEqRecurrent`), потому
что в Lean имя теоремы, применённое к аргументам, даёт *доказательство*, а не пропозицию:
сослаться на «тип чужой теоремы» внутри `∧` нельзя (в позиции типа такое выражение
не элаборируется). Своя формулировка совпадает с `ChunkEquiv.chunked_eq_recurrent`
дословно, поэтому стыковка — это `chunked_eq_recurrent_bridge`, прямое применение T2.MAIN.
Так же устроена и T2.C: пропозиция `ChunkedOutsEqRecurrent` (выходы chunked-прогона
`chunkedOuts` = `readOut` по рекуррентным состояниям для любого `q`) и мост
`chunked_outs_eq_recurrent_bridge` — прямое применение `ChunkEquiv.chunked_outs_eq_recurrent`.
Незакрытых мест в этом файле нет.

Остальные части (`T3.1/T3.2`, `T4.1`, `L1`) — про обвязку (rollout `R` итераций блока,
DCA-микширование слоёв и backward через суррогат); они входят в финальную конъюнкцию
своими statement-ами и доказаны полностью. Спецификация дифференциальной части (`L1`)
упакована в Prop-структуру `RecomputeSpec` — по той же схеме, что `GDN2Spec`.

Итог `gdn2_main_spec` — ровно то, что переносится в Rust/CubeCL-ядро:
реализация = спецификация, state ограничен при гипотезе сжатия, rollout растёт
геометрически и причинен, DCA при init — тождество, суррогатный backward (и recompute)
даёт тот же градиент лосса, что и честный backward через `ℓ`.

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

/-- Пропозиция T2.C для всего прогона: **все** выходы chunked-реализации (`chunkedOuts`,
`ChunkEquiv.lean`) совпадают с `readOut` по состояниям рекуррентного scan-а для любого
запроса `q`.

Это дословно стейтмент `ChunkEquiv.chunked_outs_eq_recurrent` (`chunkSteps cs` — тот же
`flatMap id`); своя формулировка нужна по той же причине, что и `ChunkedEqRecurrent`:
в позиции типа можно использовать пропозицию, а не имя теоремы. -/
def ChunkedOutsEqRecurrent (cs : List (Chunk dK dV)) (S₀ : State dK dV) : Prop :=
  ∀ q : Vec dK,
    chunkedOuts cs q S₀ = (recurrent (chunkSteps cs) S₀).tail.map (fun S' => readOut S' q)

/-- **Мост к T2.C** (`ChunkEquiv.chunked_outs_eq_recurrent`): формулировки совпадают
дословно, поэтому мост — прямое применение T2.C для произвольного запроса `q`. -/
theorem chunked_outs_eq_recurrent_bridge (cs : List (Chunk dK dV)) (S₀ : State dK dV) :
    ChunkedOutsEqRecurrent cs S₀ :=
  fun q => chunked_outs_eq_recurrent cs q S₀

/-- Пакет спецификаций forward-pass-а: то, что должно быть верно про один проход по
списку чанков `cs` из начального состояния `S₀` при параметрах устойчивости `ρ`, `B`.

* `impl_eq_spec` — T2.MAIN: chunked-реализация = рекуррентная спецификация;
* `outs_eq_spec` — T2.C: выходы chunked-реализации (`chunkOuts`) = `readOut` по
  рекуррентным состояниям (для любого запроса `q`);
* `state_bounded` — T1.3: действие любого состояния stream-а на запрос `q`
  ограничено `B/(1−ρ)·‖q‖`. -/
structure GDN2Spec (cs : List (Chunk dK dV)) (S₀ : State dK dV) (ρ B : ℝ) : Prop where
  /-- T2.MAIN: реализация (`chunkTransition`) = спецификация (`gdn2Step`). -/
  impl_eq_spec : ChunkedEqRecurrent cs S₀
  /-- T2.C: выходы chunked-реализации = `readOut` по состояниям рекуррентного scan-а. -/
  outs_eq_spec : ChunkedOutsEqRecurrent cs S₀
  /-- T1.3: state ограничен в смысле действия на запрос. -/
  state_bounded : ∀ (t : ℕ) (q : EuclideanSpace ℝ dK),
    ‖readOut ((recurrent (chunkSteps cs) S₀).getD t 0) q‖ ≤ (B / (1 - ρ)) * ‖q‖

/-- Композиция T2.MAIN, T2.C и T1.3 над одним входом (список чанков + начальный state).

Гипотезы устойчивости берутся по «сплющенному» списку шагов `chunkSteps cs` — то есть
по всем токенам всех чанков, ровно как их видит рекуррентная спецификация. -/
theorem gdn2_forward_spec (cs : List (Chunk dK dV)) (S₀ : State dK dV) (ρ B : ℝ)
    (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hE : ∀ s ∈ chunkSteps cs, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ)
    (hW : ∀ s ∈ chunkSteps cs, l2 s.k * ‖s.wv‖ ≤ B)
    (hS₀ : ∀ q : EuclideanSpace ℝ dK, ‖readOut S₀ q‖ ≤ (B / (1 - ρ)) * ‖q‖) :
    GDN2Spec cs S₀ ρ B where
  impl_eq_spec := chunked_eq_recurrent_bridge cs S₀
  outs_eq_spec := chunked_outs_eq_recurrent_bridge cs S₀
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

/-! ## Часть 4: L1 — суррогатный backward ≡ градиент лосса (и recompute)

`perf-plan` §5, строка L1. Обозначения: `fwd : E → F` — forward до точки приложения
лосса (`E` — все переменные выше по графу), `loss : F → ℝ`, `grad : F` — градиент лосса
в точке `fwd θ` (теорема Рисса–Фреше, `InnerProductSpace.toDual`), `surrogate fwd grad` —
суррогат `t ↦ ⟨fwd t, grad⟩`.

Пакет утверждает: (1) суррогат и настоящий лосс имеют один дифференциал (`surrogate_eq`);
(2) этот дифференциал — сопряжённый оператор `⟨fderiv ℝ fwd θ ·, grad⟩` (`surrogate_grad`);
(3) две реализации одного forward-а с общим значением и общей производной дают один и тот
же градиент лосса (`recompute_eq`) — то есть пересчёт детерминированного forward-а
(recompute) градиент не меняет. -/

section Recompute

variable {RE RF : Type*}
variable [NormedAddCommGroup RE] [NormedSpace ℝ RE]
variable [NormedAddCommGroup RF] [InnerProductSpace ℝ RF] [CompleteSpace RF]

/-- Пакет спецификаций дифференциального слоя (L1, `perf-plan` §5): то, что разрешено
использовать в `si-train` при суррогатном backward-е и сегментном рекомпьюте.

* `surrogate_eq` — L1 (`surrogate_grad_eq`): `ℓ ∘ fwd` и суррогат `⟨fwd ·, grad⟩`
  имеют один полный дифференциал в `θ`;
* `surrogate_grad` — этот дифференциал равен `⟨fderiv ℝ fwd θ ·, grad⟩`;
* `recompute_eq` — следствие (`recompute_eq_grad`): пересчёт детерминированного forward-а
  (`fwd₂` вместо `fwd₁` при общих значении и производной) даёт тот же градиент. -/
structure RecomputeSpec (fwd₁ fwd₂ : RE → RF) (loss : RF → ℝ) (grad : RF) (θ : RE) : Prop where
  /-- L1: суррогат и лосс дифференцируются одинаково. -/
  surrogate_eq : fderiv ℝ (fun t => loss (fwd₁ t)) θ = fderiv ℝ (surrogate fwd₁ grad) θ
  /-- L1 в явной форме: дифференциал — это `⟨fderiv ℝ fwd₁ θ ·, grad⟩`. -/
  surrogate_grad : fderiv ℝ (fun t => loss (fwd₁ t)) θ = surrogateFDeriv (fderiv ℝ fwd₁ θ) grad
  /-- Следствие: recompute (другая реализация того же forward-а) — тот же градиент. -/
  recompute_eq : fderiv ℝ (fun t => loss (fwd₁ t)) θ = fderiv ℝ (fun t => loss (fwd₂ t)) θ

/-- Композиция L1 и следствия recompute над одним входом (forward + лосс + точка `θ`).
Гипотезы — ровно из `Recompute.surrogate_grad_eq` и `Recompute.recompute_eq_grad`;
`hval`/`hderiv` — обязательства реализации (одинаковое значение и одинаковая производная
у двух реализаций одного forward-а), их необходимость доказана контрпримером
`recompute_eq_grad_needs_deriv`. -/
theorem gdn2_recompute_spec (fwd₁ fwd₂ : RE → RF) (loss : RF → ℝ) (grad : RF) (θ : RE)
    (hf₁ : HasFDerivAt fwd₁ (fderiv ℝ fwd₁ θ) θ)
    (hf₂ : HasFDerivAt fwd₂ (fderiv ℝ fwd₂ θ) θ)
    (hloss : HasFDerivAt loss (InnerProductSpace.toDual ℝ RF grad) (fwd₁ θ))
    (hval : fwd₁ θ = fwd₂ θ) (hderiv : fderiv ℝ fwd₁ θ = fderiv ℝ fwd₂ θ) :
    RecomputeSpec fwd₁ fwd₂ loss grad θ where
  surrogate_eq := surrogate_grad_eq fwd₁ loss grad θ hf₁ hloss
  surrogate_grad := by
    rw [surrogate_grad_eq fwd₁ loss grad θ hf₁ hloss, fderiv_surrogate fwd₁ grad θ hf₁]
  recompute_eq := recompute_eq_grad fwd₁ fwd₂ loss grad θ hf₁ hf₂ hloss hval hderiv

end Recompute

/-! ## Финальная сборка -/

/-- **Главная теорема формализации SPATIAL INTELLIGENCE.**

Один statement, покрывающий все пять слоёв:

1. `GDN2Spec.impl_eq_spec` (T2.MAIN, `chunked_eq_recurrent`) — chunked WY-реализация
   (`chunkedRun`) равна рекуррентной спецификации на `cs`/`S₀`;
2. `GDN2Spec.outs_eq_spec` (T2.C, `wy_chunk_outs` + `chunked_outs_eq_recurrent`) — **все**
   выходы chunked-реализации (`chunkedOuts`, т.е. `chunkOut` по каждой позиции каждого
   чанка) совпадают с `readOut` по состояниям рекуррентного scan-а, для любого запроса `q`;
3. `GDN2Spec.state_bounded` (T1.3, `state_bound`) — при `ρ < 1` и границе записи `B`
   `‖S_tᵀ q‖ ≤ B/(1−ρ)·‖q‖`;
4. `loop_bound` (T3.1) — `R` итераций липшицева блока (`κ < 1`, смещение `C`) растут
   не быстрее `κ^R‖h₀‖ + C(1−κ^R)/(1−κ)`;
5. `loop_causal` (T3.2) — rollout детерминирован (причинность по входам);
6. `dca_init_identity` (T4.1) — DCA = identity при init-весах;
7. `RecomputeSpec` (L1, `perf-plan` §5) — суррогат `⟨fwd₁ ·, grad⟩` и лосс `loss ∘ fwd₁`
   дифференцируются одинаково (и это `⟨fderiv ℝ fwd₁ θ ·, grad⟩`), а пересчёт
   детерминированного forward-а (`fwd₂`) даёт тот же градиент.

Заглушек в этом файле нет: все компоненты — применения соответствующих теорем
(`chunked_eq_recurrent_bridge` — прямое применение T2.MAIN, `chunked_outs_eq_recurrent_bridge`
— прямое применение T2.C). -/
theorem gdn2_main_spec
    {dK dV : Type*} [Fintype dK] [Fintype dV] [DecidableEq dK] [DecidableEq dV]
    {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
    {L RE RF : Type*} [Fintype L] [DecidableEq L]
    [NormedAddCommGroup RE] [NormedSpace ℝ RE]
    [NormedAddCommGroup RF] [InnerProductSpace ℝ RF] [CompleteSpace RF]
    (cs : List (Chunk dK dV)) (S₀ : State dK dV) (ρ B : ℝ)
    (hρ : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (hE : ∀ s ∈ chunkSteps cs, Real.exp s.g * (1 + l2 s.k * l2 s.u) ≤ ρ)
    (hW : ∀ s ∈ chunkSteps cs, l2 s.k * ‖s.wv‖ ≤ B)
    (hS₀ : ∀ q : EuclideanSpace ℝ dK, ‖readOut S₀ q‖ ≤ (B / (1 - ρ)) * ‖q‖)
    (Block : H → H) (κ C : ℝ) (hκ : 0 ≤ κ) (hκ1 : κ < 1)
    (hBlock : ∀ h, ‖Block h‖ ≤ κ * ‖h‖ + C)
    (hs : L → H) (hlast : L) (R : ℕ) (h₀ h₁ h₂ : H) (heq : h₁ = h₂)
    (fwd₁ fwd₂ : RE → RF) (loss : RF → ℝ) (grad : RF) (θ : RE)
    (hf₁ : HasFDerivAt fwd₁ (fderiv ℝ fwd₁ θ) θ)
    (hf₂ : HasFDerivAt fwd₂ (fderiv ℝ fwd₂ θ) θ)
    (hloss : HasFDerivAt loss (InnerProductSpace.toDual ℝ RF grad) (fwd₁ θ))
    (hval : fwd₁ θ = fwd₂ θ) (hderiv : fderiv ℝ fwd₁ θ = fderiv ℝ fwd₂ θ) :
    GDN2Spec cs S₀ ρ B ∧
      (‖loop Block R h₀‖ ≤ κ ^ R * ‖h₀‖ + C * (1 - κ ^ R) / (1 - κ)) ∧
      (loop Block R h₁ = loop Block R h₂) ∧
      (dcaCombine (dcaInit hlast) hs = hs hlast) ∧
      RecomputeSpec fwd₁ fwd₂ loss grad θ :=
  ⟨gdn2_forward_spec cs S₀ ρ B hρ hρ1 hB hE hW hS₀,
    (gdn2_rollout_spec Block κ C hκ hκ1 hBlock R h₀ h₁ h₂ heq).1,
    (gdn2_rollout_spec Block κ C hκ hκ1 hBlock R h₀ h₁ h₂ heq).2,
    gdn2_dca_spec hs hlast,
    gdn2_recompute_spec fwd₁ fwd₂ loss grad θ hf₁ hf₂ hloss hval hderiv⟩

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

/-! ### Следствия L1 «в чистом виде» -/

section RecomputeCorollaries

variable {RE RF : Type*}
variable [NormedAddCommGroup RE] [NormedSpace ℝ RE]
variable [NormedAddCommGroup RF] [InnerProductSpace ℝ RF] [CompleteSpace RF]

/-- L1 без упаковки: суррогат и лосс дифференцируются в `θ` одинаково. -/
theorem gdn2_surrogate_grad_eq (fwd : RE → RF) (loss : RF → ℝ) (grad : RF) (θ : RE)
    (hf : HasFDerivAt fwd (fderiv ℝ fwd θ) θ)
    (hloss : HasFDerivAt loss (InnerProductSpace.toDual ℝ RF grad) (fwd θ)) :
    fderiv ℝ (fun t => loss (fwd t)) θ = fderiv ℝ (surrogate fwd grad) θ :=
  surrogate_grad_eq fwd loss grad θ hf hloss

/-- L1 в явной форме: дифференциал лосса — это `⟨fderiv ℝ fwd θ ·, grad⟩`. -/
theorem gdn2_surrogate_grad (fwd : RE → RF) (loss : RF → ℝ) (grad : RF) (θ : RE)
    (hf : HasFDerivAt fwd (fderiv ℝ fwd θ) θ)
    (hloss : HasFDerivAt loss (InnerProductSpace.toDual ℝ RF grad) (fwd θ)) :
    fderiv ℝ (fun t => loss (fwd t)) θ = surrogateFDeriv (fderiv ℝ fwd θ) grad := by
  rw [surrogate_grad_eq fwd loss grad θ hf hloss, fderiv_surrogate fwd grad θ hf]

/-- Следствие без упаковки (recompute): пересчёт детерминированного forward-а даёт тот же
градиент лосса. -/
theorem gdn2_recompute_eq_grad (fwd₁ fwd₂ : RE → RF) (loss : RF → ℝ) (grad : RF) (θ : RE)
    (hf₁ : HasFDerivAt fwd₁ (fderiv ℝ fwd₁ θ) θ)
    (hf₂ : HasFDerivAt fwd₂ (fderiv ℝ fwd₂ θ) θ)
    (hloss : HasFDerivAt loss (InnerProductSpace.toDual ℝ RF grad) (fwd₁ θ))
    (hval : fwd₁ θ = fwd₂ θ) (hderiv : fderiv ℝ fwd₁ θ = fderiv ℝ fwd₂ θ) :
    fderiv ℝ (fun t => loss (fwd₁ t)) θ = fderiv ℝ (fun t => loss (fwd₂ t)) θ :=
  recompute_eq_grad fwd₁ fwd₂ loss grad θ hf₁ hf₂ hloss hval hderiv

end RecomputeCorollaries

/-! ### Следствия L2–L5 «в чистом виде» (блок CE, `perf-plan` §5)

Все тождества — **точные в ℝ**. Порядок слияния блоков и чанков в f32 задаётся
инженерным контрактом (`tolerance` в `si-kernels/src/plan.rs`), а не формализацией
IEEE-754 (см. docstring `CE.lean`).
-/

section CECorollaries

/-- **L2** без упаковки: `lse (v ++ w) = lsePair (lse v) (lse w)` для непустых блоков. -/
theorem ce_lse_append (v w : List ℝ) (hv : v ≠ []) (hw : w ≠ []) :
    lse (v ++ w) = lsePair (lse v) (lse w) :=
  lse_append v w hv hw

/-- **L3** без упаковки: `lse` по склейке блоков = `fold₁ lsePair` по блокам (слияние
слева направо). -/
theorem ce_lse_blocks (bs : List (List ℝ)) (hne : ∀ b ∈ bs, 0 < sumExp b) :
    lse bs.flatten = lseMerge (bs.map lse) :=
  lse_blocks bs hne

/-- **L3** в устойчивой форме `(m, s)`: `m + log s` свёртки равен `lse` склейки блоков. -/
theorem ce_lse_blocks_stable (bs : List (List ℝ)) (hne : ∀ b ∈ bs, 0 < sumExp b) :
    (msMerge bs).1 + Real.log (msMerge bs).2 = lse bs.flatten :=
  msMerge_eq_lse bs hne

/-- **L4**: средний CE не зависит ни от разбиения суммы по токенам на чанки, ни от
разбиения словаря на блоки. -/
theorem ce_chunked_eq (chunks : List (List Token))
    (hne : ∀ t ∈ chunks.flatten, ∀ b ∈ t.1, 0 < sumExp b) :
    ceLossChunked chunks = ceLossFlat chunks :=
  chunked_ce_eq chunks hne

/-- **L5** (функциональная форма): дифференциал CE по `h` есть
`weighted ((softmax (E h) − onehot y)ᵀ E)`. -/
theorem ce_grad_fderiv {ι n : Type*} [Fintype ι] [DecidableEq ι] [Fintype n]
    (E : n → ι → ℝ) (y : ι)
    (h : n → ℝ) (hz : 0 < sumExpF (logits E h)) :
    fderiv ℝ (fun h => lseVec (logits E h) - logits E h y) h = weighted (ceGrad E y h) :=
  ce_grad E y h hz

/-- **L5** (поточечно, «матричная» запись из `perf-plan` §5):
`∇_h (lse (E h) − (E h)_y) · v = Σ_i ((softmax (E h) − onehot y)ᵀ E)_i v_i`. -/
theorem ce_grad_matrix {ι n : Type*} [Fintype ι] [DecidableEq ι] [Fintype n]
    (E : n → ι → ℝ) (y : ι)
    (h v : n → ℝ) (hz : 0 < sumExpF (logits E h)) :
    fderiv ℝ (fun h => lseVec (logits E h) - logits E h y) h v
      = ∑ i, (∑ j, (softmax (logits E h) j - oneHot y j) * E i j) * v i :=
  ce_grad_apply E y h v hz

/-- **L5** (градиент по весам головы, `dE`): `∂L/∂E_{i j} = (p_j − δ_{j y}) h_i`, то есть
`dL(E)[D] = Σ_i Σ_j (p_j − δ_{j y}) h_i D_{i j}`. -/
theorem ce_grad_dE {ι n : Type*} [Fintype ι] [DecidableEq ι] [Fintype n]
    (E : n → ι → ℝ) (y : ι) (h : n → ℝ) (hz : 0 < sumExpF (logits E h))
    (D : n → ι → ℝ) :
    fderiv ℝ (fun E => lseVec (logits E h) - logits E h y) E D
      = ∑ i, ∑ j, (softmax (logits E h) j - oneHot y j) * h i * D i j :=
  SpatialIntel.ce_grad_E E y h hz D

/-- **L5**, невырожденность: на конкретном примере градиент равен `−1/(1+e) ≠ 0`
(утверждение не «0 = 0»). -/
theorem ce_grad_nonzero :
    ceGrad (n := Fin 1) (E := fun _ j => if j = true then (0 : ℝ) else 1) false
        (fun _ => 1) 0
      = -(1 / (1 + Real.exp 1)) :=
  ce_grad_example

end CECorollaries


/-! ## Часть 6: ядро `solve_tril` (L6–L7–L9) — блочный ход, градиент, граница роста

Это спецификация кастомной операции K1 (`rust/docs/perf-plan.md` §5): блочная
подстановка `blockSolve` (16×16-подблоки, рекурсия по блочным строкам) вместо
`Matrix.inv`, её тождество с нильпотентной суммой `chunkT N = Σ_{l<C}(−N)^l` (L6),
производная `dN ↦ −T·dN·T` с формулой ручного backward `dN = −TᵀGTᵀ` (L7) и граница
роста `‖T‖ ≤ Σ‖N‖^l` (L9, отсутствие `Inf` в f32-ядре).
-/

section TrilSolve

variable {m b : ℕ}

/-- Пакет спецификаций ядра `solve_tril` (K1) на строго нижней блочной `N`:
L6 (тождество блочной подстановки и геометрической суммы), L7 (производная и её
сопряжённая форма для ручного backward), L9 (граница роста `T`). -/
structure TrilSolveSpec (N dN G : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (ρ : SubmultNorm (Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)) : Prop where
  /-- L6: блочная подстановка равна `Σ_{l<C} (−N)^l`. -/
  block_eq_chunkT : blockSolve N = chunkT N
  /-- L6: `(1 + N) · blockSolve N = 1` (обратная без `Matrix.inv`). -/
  one_add_mul : (1 + N) * blockSolve N = 1
  /-- L7: производная `N ↦ (1+N)⁻¹` по направлению `dN` равна `dN ↦ −T·dN·T`. -/
  grad : ∀ i j : Fin m × Fin b,
    HasDerivAt (fun t : ℝ => chunkT (N + t • dN) i j) (-(chunkT N * dN * chunkT N) i j) 0
  /-- L7 (следствие для реализации): `⟨G, dT⟩ = ⟨−Tᵀ·G·Tᵀ, dN⟩`. -/
  adjoint : (∑ i, ∑ j, G i j * (-(chunkT N * dN * chunkT N)) i j)
    = ∑ i, ∑ j, (-((chunkT N)ᵀ * G * (chunkT N)ᵀ)) i j * dN i j
  /-- L9: `‖chunkT N‖ ≤ Σ_{l<C} ‖N‖^l` — без условий обратимости. -/
  bound : ρ.nrm (chunkT N)
    ≤ ∑ l ∈ Finset.range (Fintype.card (Fin m × Fin b)), ρ.nrm N ^ l

/-- **Спецификация `solve_tril` (K1): L6 ∧ L7 ∧ L9.** Гипотезы — только строгая
нижнетреугольность `N` (KKT-матрица чанка) и `dN` (касательное пространство);
`ρ` — любая субмультипликативная норма с `‖1‖ ≤ 1` (операторная), см. `FpBounds.lean`. -/
theorem gdn2_solve_tril_spec (N dN G : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) (hdN : ∀ i j, ¬ blkLt j i → dN i j = 0)
    (ρ : SubmultNorm (Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)) :
    TrilSolveSpec N dN G ρ where
  block_eq_chunkT := blockSolve_eq_chunkT N hN
  one_add_mul := one_add_mul_blockSolve N hN
  grad := inv_grad N dN hN hdN
  adjoint := inv_grad_adjoint N dN G
  bound := solve_bound ρ N

/-- Следствие «в чистом виде»: обратная через блочную подстановку совпадает с
нильпотентной суммой — то, что ядро `solve_tril` считает вместо `solve_unit_lower`. -/
theorem gdn2_blockSolve_eq_chunkT (N : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ)
    (hN : ∀ i j, ¬ blkLt j i → N i j = 0) : blockSolve N = chunkT N :=
  blockSolve_eq_chunkT N hN

/-- Следствие «в чистом виде»: градиент обратной в форме ручного backward
(`dN = −TᵀGTᵀ`) — ровно то, что переносится в `K-T3`. -/
theorem gdn2_inv_grad_adjoint (N dN G : Matrix (Fin m × Fin b) (Fin m × Fin b) ℝ) :
    (∑ i, ∑ j, G i j * (-(chunkT N * dN * chunkT N)) i j)
      = ∑ i, ∑ j, (-((chunkT N)ᵀ * G * (chunkT N)ᵀ)) i j * dN i j :=
  inv_grad_adjoint N dN G

end TrilSolve

/-! ## Axiom audit

`#print axioms` печатается при сборке. Для каждой теоремы ожидается подмножество
`{propext, Classical.choice, Quot.sound}`.

Статус на момент сдачи: чисто (`propext`, `Classical.choice`, `Quot.sound`) у всех
перечисленных ниже теорем — в том числе у `chunked_eq_recurrent_bridge → gdn2_forward_spec
→ gdn2_*` (T2.MAIN и T2.C закрыты) и у новых `gdn2_surrogate_grad_eq`,
`gdn2_surrogate_grad`, `gdn2_recompute_eq_grad`, `gdn2_recompute_spec` (L1,
`Recompute.lean`); `loop_causal` и `loopIter_causal` не зависят ни от каких аксиом,
`ce_*` (L2–L5, `CE.lean`) — тоже `{propext, Classical.choice, Quot.sound}`.

Незакрытых мест в библиотеке больше нет: последнее из них —
`ChunkEquiv.wy_chunk_outs` (общий случай `C` для intra-chunk выходов) — доказано, так что
аксиома-заглушка не возникает ни в одной из цепочек этого файла.
-/

#print axioms SpatialIntel.loop_bound
#print axioms SpatialIntel.loop_bound_one
#print axioms SpatialIntel.loop_causal
#print axioms SpatialIntel.loopIter_causal
#print axioms SpatialIntel.dca_init_identity
#print axioms SpatialIntel.dca_init_identity'
#print axioms SpatialIntel.chunked_eq_recurrent_bridge
-- T2.C: общий случай `C` (intra-chunk выходы) и подъём на весь прогон
#print axioms SpatialIntel.wy_chunk_outs
#print axioms SpatialIntel.chunkOuts_append_singleton
#print axioms SpatialIntel.chunkOut_incLast
#print axioms SpatialIntel.chunked_outs_eq_recurrent
#print axioms SpatialIntel.chunked_outs_eq_recurrent_bridge
#print axioms SpatialIntel.gdn2_forward_spec
#print axioms SpatialIntel.gdn2_rollout_spec
#print axioms SpatialIntel.gdn2_dca_spec
#print axioms SpatialIntel.gdn2_chunked_run_eq_recurrent
#print axioms SpatialIntel.gdn2_state_bound
-- L1 (`Recompute.lean`): сами леммы слоя, включая контрпример необходимости `hderiv`
#print axioms SpatialIntel.surrogate_grad_eq
#print axioms SpatialIntel.fderiv_surrogate
#print axioms SpatialIntel.fderiv_surrogate_apply
#print axioms SpatialIntel.recompute_eq_grad
#print axioms SpatialIntel.recompute_eq_grad_needs_deriv
#print axioms SpatialIntel.gdn2_surrogate_grad_eq
#print axioms SpatialIntel.gdn2_surrogate_grad
#print axioms SpatialIntel.gdn2_recompute_eq_grad
#print axioms SpatialIntel.gdn2_recompute_spec
#print axioms SpatialIntel.gdn2_main_spec
#print axioms SpatialIntel.ce_lse_append
#print axioms SpatialIntel.ce_lse_blocks
#print axioms SpatialIntel.ce_lse_blocks_stable
#print axioms SpatialIntel.ce_chunked_eq
#print axioms SpatialIntel.ce_grad_fderiv
#print axioms SpatialIntel.ce_grad_matrix
#print axioms SpatialIntel.ce_grad_nonzero
#print axioms SpatialIntel.ce_grad_dE
#print axioms SpatialIntel.chunked_ce_eq
#print axioms SpatialIntel.ce_grad

-- L6–L7–L9 (`SolveTril.lean`, `FpBounds.lean`): ядро `solve_tril` (K1)
#print axioms SpatialIntel.blockSolve_eq_chunkT
#print axioms SpatialIntel.one_add_mul_blockSolve
#print axioms SpatialIntel.inv_grad
#print axioms SpatialIntel.chunkT_add_smul
#print axioms SpatialIntel.inv_grad_adjoint
#print axioms SpatialIntel.solve_bound
#print axioms SpatialIntel.solve_bound_geometric
#print axioms SpatialIntel.gdn2_solve_tril_spec
#print axioms SpatialIntel.gdn2_blockSolve_eq_chunkT
#print axioms SpatialIntel.gdn2_inv_grad_adjoint

end SpatialIntel
