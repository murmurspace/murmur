import Mathlib

/-!
# Recompute — L1: суррогатный backward и рекомпьют дают тот же градиент

Источник: `rust/docs/perf-plan.md` §5, строка **L1** (`surrogate_grad_eq` + следствие
`recompute_eq_grad`); инварианты — `rust/docs/perf-brief.md` §6.

## Постановка

Пусть `φ : E → F` — forward-путь до точки приложения лосса (`E` — все переменные выше по
графу: веса, state, скрытые состояния; `F` — пространство логитов/выхода), `ℓ : F → ℝ` —
лосс, `L = ℓ ∘ φ`. Пусть `∇ℓ (φ θ) = g`, то есть

  `dℓ(φ θ) v = ⟪v, g⟫`   для всех `v : F`   (теорема Рисса–Фреше: `toDual ℝ F g`).

**Суррогат** (`perf-plan` §5, L1): `S(t) = ⟪φ t, g⟫` — линейная по `φ t` подстановка
вместо `ℓ` в точке `φ θ`. Требуется: `S` и `L = ℓ ∘ φ` имеют **один и тот же** полный
дифференциал

  `v ↦ ⟨φ' v, g⟩`,   `φ' = dφ(θ)`.

Это и есть формальное содержание приёма «суррогатный backward»: обратное распространение
достаточно провести через скалярное произведение с уже известным градиентом лосса `g`, а
не через сам `ℓ` (он может быть не материализуем: `[B·S, vocab]` — см. `perf-brief` P1).

## Что доказано

1. `surrogateFDeriv_apply` — `⟨·, g⟩ ∘ φ'` действует как `v ↦ ⟪φ' v, g⟫`
   (сопряжённый оператор = тот же градиент, спроецированный в `E` через `φ'ᵀ`).
2. **`surrogate_grad_eq`** (L1):
   `fderiv ℝ (fun t => ℓ (φ t)) θ = fderiv ℝ (fun t => ⟪φ t, g⟫) θ`.
3. `surrogate_grad_eq_apply`, `fderiv_surrogate_apply` — та же теорема в поточечной форме
   `fderiv ℝ (ℓ ∘ φ) θ v = ⟪fderiv ℝ φ θ v, g⟫`.
4. **`recompute_eq_grad`** (следствие): если `φ₁`, `φ₂` — две реализации одного forward,
   `φ₁ θ = φ₂ θ` и `fderiv ℝ φ₁ θ = fderiv ℝ φ₂ θ`, то градиенты `ℓ ∘ φ₁` и `ℓ ∘ φ₂`
   в `θ` совпадают. Пересчёт детерминированного forward (recompute) даёт тот же градиент.
5. Честность формулировки (обязательная часть задачи L-T1, `perf-plan` §6):
   * `recompute_eq_grad_needs_deriv` — **контрпример**: без гипотезы о совпадении
     производной утверждение ложно (`φ₁ = id`, `φ₂ = 2·id`, `ℓ = id`, `θ = 0`: значения
     совпадают, а градиенты `1` и `2` — нет);
   * `surrogate_grad_example`, `surrogate_grad_example_value` — непустота: конкретный
     экземпляр, где обе стороны равенства считаются и дают `15` (не «0 = 0»);
   * `surrogate_ne_loss`, `surrogate_loss_same_grad` — суррогат **не равен** лоссу как
     функция (`S 0 = 2`, `L 0 = 1`), но дифференциалы совпадают: утверждение —
     содержательное равенство первых производных, а не тавтология `L = L`.

## Область (что гипотезы значат и почему они честные)

* Поле `ℝ` и точная арифметика (конвенция `perf-plan` §5). Над `ℝ` внутреннее
  произведение симметрично, поэтому `⟪φ t, g⟫ = ⟪g, φ t⟫`; в комплексном случае
  отображение Рисса сопряжённо-линейно и порядок аргументов был бы существен.
* `[CompleteSpace F]` нужна **только** для теоремы Рисса (`toDual`), то есть для записи
  гипотезы `∇ℓ = g` вектором; сами равенства дифференциалов (`hasFDerivAt_surrogate`,
  `fderiv_surrogate`) доказаны без неё — см. секцию `Core`.
* `hφ : HasFDerivAt φ (fderiv ℝ φ θ) θ` — «`φ` дифференцируема в `θ` с производной `φ'`»
  (ровно формулировка §5 плана); `hℓ : HasFDerivAt ℓ (toDual ℝ F g) (φ θ)` — «`∇ℓ(φ θ) = g`».
* Никаких предположений об обратимости `φ'`, инъективности `φ`, размерности или
  линейности `ℓ` нет: равенство дифференциалов — это цепное правило, L1 ничего больше
  не требует. Единственное содержательное требование к реализации — совпадение
  производной у двух реализаций forward-а (`hderiv` в `recompute_eq_grad`), и его
  необходимость доказана контрпримером.
-/

open scoped RealInnerProductSpace

namespace SpatialIntel

/-! ## Часть 1: суррогат и его дифференциал -/

section Basic

variable {E F : Type*}
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Суррогат лосса: `S(t) = ⟨φ t, g⟩` (L1 в `perf-plan` §5). Линейная замена `ℓ` в точке
`φ θ` на функционал `⟨·, g⟩`, где `g = ∇ℓ(φ θ)`.

Смысл: `ℓ` заменяется на свой первый дифференциал в `φ θ`; значение суррогата считается
по пересчитанному `φ t` (recompute), поэтому память под сам `ℓ` (и под его выход
`[B·S, vocab]`) не нужна. -/
noncomputable def surrogate (φ : E → F) (g : F) : E → ℝ := fun t => ⟪φ t, g⟫

/-- Суррогат — это композиция `⟨·, g⟩ ∘ φ`; над `ℝ` порядок аргументов внутреннего
произведения не важен (`⟪φ t, g⟫ = ⟪g, φ t⟫`) — это единственное место, где используется
вещественность поля. -/
theorem surrogate_eq_comp (φ : E → F) (g : F) :
    surrogate φ g = (innerSL ℝ g) ∘ φ := by
  funext t
  exact (real_inner_comm (φ t) g).symm

end Basic

section Core

variable {E F : Type*}
variable [NormedAddCommGroup E] [NormedSpace ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Дифференциал суррогата как непрерывный линейный функционал: `v ↦ ⟨φ' v, g⟩`. Это
«сопряжённый оператор»: градиент лосса `g`, спроецированный обратно в `E` производной
forward-а `φ'`. -/
noncomputable def surrogateFDeriv (φ' : E →L[ℝ] F) (g : F) : E →L[ℝ] ℝ :=
  (innerSL ℝ g).comp φ'

/-- `surrogateFDeriv φ' g` действует как `v ↦ ⟨φ' v, g⟩`. -/
theorem surrogateFDeriv_apply (φ' : E →L[ℝ] F) (g : F) (v : E) :
    surrogateFDeriv φ' g v = ⟪φ' v, g⟫ := by
  rw [surrogateFDeriv, ContinuousLinearMap.comp_apply, innerSL_apply_apply]
  exact real_inner_comm (φ' v) g

/-- Дифференцируемость суррогата: если `φ` дифференцируема в `θ` с производной `φ'`, то
`S = ⟨·, g⟩ ∘ φ` дифференцируема там же с производной `surrogateFDeriv φ' g` (цепное
правило для линейного функционала `⟨·, g⟩`). -/
theorem hasFDerivAt_surrogate (φ : E → F) (φ' : E →L[ℝ] F) (g : F) (θ : E)
    (hφ : HasFDerivAt φ φ' θ) :
    HasFDerivAt (surrogate φ g) (surrogateFDeriv φ' g) θ := by
  have h1 : HasFDerivAt (fun t => (innerSL ℝ g) (φ t)) (surrogateFDeriv φ' g) θ := by
    have h := (innerSL ℝ g).hasFDerivAt.comp θ hφ
    exact h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => rfl)
  exact h1.congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun t => (real_inner_comm (φ t) g).symm)

/-- Дифференциал суррогата в явной форме: `fderiv ℝ (fun t => ⟨φ t, g⟩) θ =
⟨fderiv ℝ φ θ ·, g⟩`, то есть **сопряжённый оператор** `surrogateFDeriv (fderiv ℝ φ θ) g`
(ровно то, что требует `perf-plan` §5).

Запись `= fun v => ⟨fderiv ℝ φ θ v, g⟩` из плана — это поточечное равенство: в Lean правая
часть равенства непрерывных линейных отображений должна быть отображением, а не голой
лямбдой, поэтому «функциональная» форма — здесь (`surrogateFDeriv`), а «формульная»
(`fun v => ...`) — в `fderiv_surrogate_apply`. -/
theorem fderiv_surrogate (φ : E → F) (g : F) (θ : E)
    (hφ : HasFDerivAt φ (fderiv ℝ φ θ) θ) :
    fderiv ℝ (surrogate φ g) θ = surrogateFDeriv (fderiv ℝ φ θ) g :=
  (hasFDerivAt_surrogate φ (fderiv ℝ φ θ) g θ hφ).fderiv

/-- Поточечная форма: `fderiv ℝ (fun t => ⟨φ t, g⟩) θ v = ⟨fderiv ℝ φ θ v, g⟩`. -/
theorem fderiv_surrogate_apply (φ : E → F) (g : F) (θ : E)
    (hφ : HasFDerivAt φ (fderiv ℝ φ θ) θ) (v : E) :
    fderiv ℝ (surrogate φ g) θ v = ⟪fderiv ℝ φ θ v, g⟫ := by
  rw [fderiv_surrogate φ g θ hφ, surrogateFDeriv_apply]

end Core

/-! ## Часть 2: L1 — равенство полных дифференциалов

Здесь добавляется гипотеза `∇ℓ(φ θ) = g`; её запись вектором в `F` — теорема
Рисса–Фреше (`InnerProductSpace.toDual`), поэтому нужна `[CompleteSpace F]`
(в приложениях `F = EuclideanSpace ℝ n` или `ℝ`). -/

section Riesz

variable {E F : Type*}
variable [NormedAddCommGroup E] [NormedSpace ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- Вектор `g : F` и функционал `v ↦ ⟪g, v⟫` — одно и то же (`toDual` = `innerSL`): мост
между «градиентом как вектором» (`perf-brief` §6: производные — это адъюнкты, т.е.
векторы) и «градиентом как линейной формой» (`HasFDerivAt`). -/
theorem toDual_eq_innerSL (g : F) :
    (InnerProductSpace.toDual ℝ F g : F →L[ℝ] ℝ) = innerSL ℝ g := by
  ext
  simp [InnerProductSpace.toDual_apply_apply, innerSL_apply_apply]

/-- Дифференциал настоящего лосса `ℓ ∘ φ`: цепное правило даёт
`dℓ(φ θ) ∘ φ' = ⟨·, g⟩ ∘ φ'` по гипотезе `∇ℓ(φ θ) = g`. -/
theorem hasFDerivAt_loss (φ : E → F) (φ' : E →L[ℝ] F) (ℓ : F → ℝ) (g : F) (θ : E)
    (hφ : HasFDerivAt φ φ' θ)
    (hℓ : HasFDerivAt ℓ (InnerProductSpace.toDual ℝ F g) (φ θ)) :
    HasFDerivAt (fun t => ℓ (φ t)) (surrogateFDeriv φ' g) θ := by
  have hcomp : HasFDerivAt (ℓ ∘ φ) ((InnerProductSpace.toDual ℝ F g).comp φ') θ :=
    hℓ.comp θ hφ
  rw [toDual_eq_innerSL] at hcomp
  exact hcomp.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => rfl)

/-- **L1 (`surrogate_grad_eq`)**: если `φ` дифференцируема в `θ` с производной
`fderiv ℝ φ θ` и `∇ℓ(φ θ) = g`, то суррогат `S(t) = ⟨φ t, g⟩` и лосс `L = ℓ ∘ φ` имеют
один и тот же полный дифференциал в `θ` (по всем переменным выше по графу).

Именно это разрешает в `si-train` (R-T1/R-T3) считать backward через суррогат: обратное
распространение от `g` по пересчитанному (recompute) forward-у эквивалентно
распространению от настоящего `ℓ`. -/
theorem surrogate_grad_eq (φ : E → F) (ℓ : F → ℝ) (g : F) (θ : E)
    (hφ : HasFDerivAt φ (fderiv ℝ φ θ) θ)
    (hℓ : HasFDerivAt ℓ (InnerProductSpace.toDual ℝ F g) (φ θ)) :
    fderiv ℝ (fun t => ℓ (φ t)) θ = fderiv ℝ (surrogate φ g) θ := by
  rw [hasFDerivAt_loss φ (fderiv ℝ φ θ) ℓ g θ hφ hℓ |>.fderiv,
    hasFDerivAt_surrogate φ (fderiv ℝ φ θ) g θ hφ |>.fderiv]

/-- L1 в поточечной форме (через `HasFDerivAt L (fderiv ℝ L θ) θ`):
`fderiv ℝ (ℓ ∘ φ) θ v = ⟨fderiv ℝ φ θ v, g⟩` для всех `v : E`. -/
theorem surrogate_grad_eq_apply (φ : E → F) (ℓ : F → ℝ) (g : F) (θ : E)
    (hφ : HasFDerivAt φ (fderiv ℝ φ θ) θ)
    (hℓ : HasFDerivAt ℓ (InnerProductSpace.toDual ℝ F g) (φ θ)) (v : E) :
    fderiv ℝ (fun t => ℓ (φ t)) θ v = ⟪fderiv ℝ φ θ v, g⟫ := by
  rw [surrogate_grad_eq φ ℓ g θ hφ hℓ, fderiv_surrogate_apply φ g θ hφ]

end Riesz

/-! ## Часть 3: следствие — пересчёт детерминированного forward

`φ₁`, `φ₂` — две реализации одного forward-а (например, «с recompute» и «без»):
`φ₁ θ = φ₂ θ` (одинаковое значение ⇒ один и тот же `g = ∇ℓ` в этой точке) и
`fderiv ℝ φ₁ θ = fderiv ℝ φ₂ θ` (детерминированность: одинаковая производная).
Тогда градиенты лосса совпадают. -/

section Recompute

variable {E F : Type*}
variable [NormedAddCommGroup E] [NormedSpace ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- **Следствие L1 (`recompute_eq_grad`)**: у двух реализаций одного и того же
forward-а с одинаковым значением (`hval`) и одинаковой производной (`hderiv`) в `θ`
градиент лосса `ℓ` в `θ` один и тот же.

`hval` даёт общий градиент лосса `g` (лосс в одной и той же точке `F`), `hderiv` — общий
дифференциал forward-а. Больше ничего не нужно: суррогат по обеим реализациям — один
функционал `⟨fderiv ℝ φ θ ·, g⟩`. -/
theorem recompute_eq_grad (φ₁ φ₂ : E → F) (ℓ : F → ℝ) (g : F) (θ : E)
    (h₁ : HasFDerivAt φ₁ (fderiv ℝ φ₁ θ) θ)
    (h₂ : HasFDerivAt φ₂ (fderiv ℝ φ₂ θ) θ)
    (hℓ : HasFDerivAt ℓ (InnerProductSpace.toDual ℝ F g) (φ₁ θ))
    (hval : φ₁ θ = φ₂ θ) (hderiv : fderiv ℝ φ₁ θ = fderiv ℝ φ₂ θ) :
    fderiv ℝ (fun t => ℓ (φ₁ t)) θ = fderiv ℝ (fun t => ℓ (φ₂ t)) θ := by
  -- `g` — градиент лосса и в точке `φ₂ θ`: значения реализаций совпадают (`hval`)
  have hℓ' : HasFDerivAt ℓ (InnerProductSpace.toDual ℝ F g) (φ₂ θ) := hval ▸ hℓ
  -- обе стороны равны одному и тому же `⟨fderiv ℝ φ θ ·, g⟩`
  rw [surrogate_grad_eq φ₁ ℓ g θ h₁ hℓ, surrogate_grad_eq φ₂ ℓ g θ h₂ hℓ',
    fderiv_surrogate φ₁ g θ h₁, fderiv_surrogate φ₂ g θ h₂, hderiv]

/-- Поточечная форма следствия: градиент реализации `φ₁` — это тот же функционал
`v ↦ ⟨fderiv ℝ φ₂ θ v, g⟩`, записанный через производную `φ₂`.

Гипотезы `hval`/`h₂` из `recompute_eq_grad` здесь не нужны: поточечное равенство следует
из `hderiv` и L1 для одной реализации (меньше гипотез — сильнее утверждение). -/
theorem recompute_eq_grad_apply (φ₁ φ₂ : E → F) (ℓ : F → ℝ) (g : F) (θ : E)
    (h₁ : HasFDerivAt φ₁ (fderiv ℝ φ₁ θ) θ)
    (hℓ : HasFDerivAt ℓ (InnerProductSpace.toDual ℝ F g) (φ₁ θ))
    (hderiv : fderiv ℝ φ₁ θ = fderiv ℝ φ₂ θ) (v : E) :
    fderiv ℝ (fun t => ℓ (φ₁ t)) θ v = ⟪fderiv ℝ φ₂ θ v, g⟫ := by
  rw [surrogate_grad_eq_apply φ₁ ℓ g θ h₁ hℓ, hderiv]

/-- Вырожденный (но и основной для recompute) случай: `φ₁` и `φ₂` — **одна и та же**
функция (пересчёт тем же кодом, детерминированность forward-а). Тогда обе гипотезы
`recompute_eq_grad` выполняются автоматически, и следствие сводится к нему.

Это honest-граница теоремы: содержательная работа — в случае **разных** реализаций
(там `hval`/`hderiv` — утверждения о коде, а не тавтологии; см.
`recompute_eq_grad_needs_deriv`). -/
theorem recompute_eq_grad_same_forward (φ : E → F) (ℓ : F → ℝ) (g : F) (θ : E)
    (hφ : HasFDerivAt φ (fderiv ℝ φ θ) θ)
    (hℓ : HasFDerivAt ℓ (InnerProductSpace.toDual ℝ F g) (φ θ)) :
    fderiv ℝ (fun t => ℓ (φ t)) θ = fderiv ℝ (fun t => ℓ (φ t)) θ :=
  recompute_eq_grad φ φ ℓ g θ hφ hφ hℓ rfl rfl

end Recompute

/-! ## Часть 4: честность формулировки (необходимость `hderiv`, непустота, нетривиальность) -/

section Honesty

/-- **Контрпример: без гипотезы `hderiv` утверждение ложно.**

`E = F = ℝ`, `ℓ = id`, `θ = 0`, `φ₁ = id`, `φ₂ = 2·id`: значения в нуле совпадают
(`0 = 0`), но производные разные (`1` и `2`), поэтому градиенты `ℓ ∘ φ₁` и `ℓ ∘ φ₂`
в нуле равны `1` и `2` соответственно.

Значит `φ₁ θ = φ₂ θ` (равенство value) **недостаточно**: нужна детерминированность
forward-а, то есть совпадение производной. Это не подгонка под доказательство, а точное
описание обязательства Rust-кода (R-T3: `Recompute::None` и `EveryIteration` — один и тот
же вычислительный путь, тот же порядок операций; иначе утверждение просто неверно). -/
theorem recompute_eq_grad_needs_deriv :
    ¬ (∀ (φ₁ φ₂ : ℝ → ℝ) (ℓ : ℝ → ℝ) (θ : ℝ),
        DifferentiableAt ℝ φ₁ θ → DifferentiableAt ℝ φ₂ θ → φ₁ θ = φ₂ θ →
        fderiv ℝ (fun t => ℓ (φ₁ t)) θ = fderiv ℝ (fun t => ℓ (φ₂ t)) θ) := by
  intro h
  -- `φ₁ = id`, `φ₂ = 2·id`, `ℓ = id`, `θ = 0`; значения совпадают: `id 0 = 2·0 = 0`
  have hbad := h id (fun t : ℝ => 2 * t) id 0 differentiableAt_id (by fun_prop)
    (by norm_num)
  -- сравниваем функционалы на `v = 1`: слева `1`, справа `2`
  have hval := congrArg (fun f : ℝ →L[ℝ] ℝ => f 1) hbad
  simp at hval

/-- Вспомогательная форма Рисса в одномерном случае: `toDual ℝ ℝ g = g • id`
(градиент `g : ℝ` как линейная форма `v ↦ g·v`). -/
theorem toDual_real (g : ℝ) :
    (InnerProductSpace.toDual ℝ ℝ g : ℝ →L[ℝ] ℝ) = g • ContinuousLinearMap.id ℝ ℝ := by
  rw [toDual_eq_innerSL]
  ext
  simp [smul_apply, mul_comm]

/-- **Непустота (конкретный экземпляр L1).** `E = F = ℝ`, `φ t = 3t`, `ℓ y = 5y`,
`g = 5`, `θ = 0`: обе стороны `surrogate_grad_eq` — дифференциал `t ↦ 15t` в нуле.
Гипотезы выполнены, теорема применима. -/
theorem surrogate_grad_example :
    fderiv ℝ (fun t : ℝ => (5 : ℝ) * (3 * t)) 0
      = fderiv ℝ (surrogate (fun t : ℝ => (3 : ℝ) * t) (5 : ℝ)) 0 := by
  refine surrogate_grad_eq (fun t : ℝ => (3 : ℝ) * t) (fun y : ℝ => (5 : ℝ) * y) 5 0
    (by fun_prop : DifferentiableAt ℝ (fun t : ℝ => (3 : ℝ) * t) 0).hasFDerivAt ?_
  -- `∇ℓ(0) = 5`, т.е. `dℓ(0) = toDual ℝ ℝ 5 = ⟨·, 5⟩ = 5 • id`
  have h : HasFDerivAt (fun y : ℝ => (5 : ℝ) * y)
      ((5 : ℝ) • ContinuousLinearMap.id ℝ ℝ) ((fun t : ℝ => (3 : ℝ) * t) 0) := by
    simpa using
      (HasFDerivAt.const_mul (hasFDerivAt_id (x := ((fun t : ℝ => (3 : ℝ) * t) 0))) 5)
  convert h using 1
  exact toDual_real 5

/-- Значение из `surrogate_grad_example` не равно нулю: производная суррогата в `0`,
применённая к `v = 1`, равна `15`. Значит равенство дифференциалов — не «`0 = 0`». -/
theorem surrogate_grad_example_value :
    fderiv ℝ (surrogate (fun t : ℝ => (3 : ℝ) * t) (5 : ℝ)) 0 1 = 15 := by
  rw [fderiv_surrogate_apply _ _ _
    (by fun_prop : DifferentiableAt ℝ (fun t : ℝ => (3 : ℝ) * t) 0).hasFDerivAt]
  norm_num

/-- Суррогат **не равен** лоссу как функция: при `ℓ y = y²`, `φ t = t + 1`, `θ = 0`,
`g = ∇ℓ(1) = 2` имеем `L 0 = 1`, а `S 0 = 2`.

Значит `surrogate_grad_eq` — не тавтология «`L = L`»: функции разные, совпадают только их
дифференциалы в точке. -/
theorem surrogate_ne_loss :
    surrogate (fun t : ℝ => t + 1) (2 : ℝ) 0 ≠ (fun t : ℝ => (t + 1) ^ 2) 0 := by
  norm_num [surrogate]

/-- При этом дифференциалы тех же двух функций в `θ = 0` совпадают — `surrogate_grad_eq`
для `ℓ y = y²` (её градиент в `φ 0 = 1` равен `2`). -/
theorem surrogate_loss_same_grad :
    fderiv ℝ (fun t : ℝ => (t + 1) ^ 2) 0
      = fderiv ℝ (surrogate (fun t : ℝ => t + 1) (2 : ℝ)) 0 := by
  refine surrogate_grad_eq (fun t : ℝ => t + 1) (fun y : ℝ => y ^ 2) 2 0
    (by fun_prop : DifferentiableAt ℝ (fun t : ℝ => t + 1) 0).hasFDerivAt ?_
  -- `∇(y²)(1) = 2·1 = 2`
  have hd : HasDerivAt (fun y : ℝ => y ^ 2) (2 : ℝ) 1 := by
    simpa using hasDerivAt_pow 2 (1 : ℝ)
  have h : HasFDerivAt (fun y : ℝ => y ^ 2)
      (ContinuousLinearMap.toSpanSingleton ℝ (2 : ℝ)) ((fun t : ℝ => t + 1) 0) := by
    simpa using hd.hasFDerivAt
  convert h using 1
  rw [toDual_eq_innerSL]
  ext
  simp [ContinuousLinearMap.toSpanSingleton_apply]

end Honesty

end SpatialIntel
