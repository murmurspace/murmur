import Mathlib

/-!
# CE — блочный logsumexp и градиент кросс-энтропии (L2–L5)

Источник постановки: `rust/docs/perf-plan.md` §5, строки **L2–L5** (блок арифметики
`logsumexp` для chunked/fused CE и ручного backward головы); инварианты —
`rust/docs/perf-brief.md` §6. Разрешаемое в коде: `R-T1`
(`si-train/src/loss_ce.rs` — chunked CE с суррогатным backward, `perf-plan` §2.1-b,
§6) и ядро K4 (fused CE по v-блокам, моноид `(m, s)` на строку, `perf-plan` §3).

## Что доказывается

Обозначения (по `perf-plan` §5):

* `lse v = log (Σ_i exp v_i)` — logsumexp набора логитов (`lse`, `sumExp`);
* `lsePair a b = log (exp a + exp b)` — слияние двух блоков (`lsePair`).

| ID | Теорема | Формулировка |
|----|---------|--------------|
| **L2** | `lse_append` | `lse (v ++ w) = log (exp (lse v) + exp (lse w))` |
| **L3** | `lse_blocks` | `lse bs.flatten = foldl lsePair (bs.map lse)` (слияние слева направо) |
| **L4** | `chunked_ce_eq` | средний CE не зависит от разбиения суммы на чанки и словаря на блоки |
| **L5** | `ce_grad` | `∇_h = (softmax (E h) − onehot y)ᵀ E`; ещё `ce_grad_E` — это `dE` |

## Область: точная арифметика ℝ и инженерный контракт f32

**Все тождества L2–L5 — точные равенства в ℝ** и доказываются для произвольных
вещественных логитов, без предположений о порядке суммирования, размере словаря или
масштабе логитов. Именно поэтому они сертифицируют *математику* chunked/fused CE:
значение лосса и его градиент не зависят от того, как логиты разрезаны на блоки
словаря и как сумма по токенам разрезана на чанки.

**Порядок в f32 тождествами ℝ не покрыт и не может быть покрыт ими:** в
`float32` сложение неассоциативно, поэтому `foldl lsePair` по блокам и `lse` по
целому вектору дают численно *разные* результаты (в ℝ они равны — `lseMerge_eq`,
`lsePair_assoc`). Конкретный порядок фиксируется **инженерным контрактом**, а не
формализацией IEEE-754:

* блоки словаря — по возрастанию `v`, слияние слева направо (`perf-plan` §5,
  «контракт f32»);
* чанки токенов — по возрастанию `t0` (`perf-plan` §2.1-b);
* допуск — поле `tolerance` реестра `KERNELS` в `si-kernels/src/plan.rs`
  (`2e-3` recurrent, `5e-3` solve/chunk), проверяется `si verify-math` против
  f64-эталона `si-core`;
* превышение допуска — баг реализации, а не повод поднять `tolerance`
  (`perf-plan` §5, `perf-brief` §6.1).

Формализация округления f32 (модель IEEE-754, ошибки накапливания) **вне Lean** —
это зафиксировано в `LEAN_PLAN.md` §0 и подтверждено `perf-plan` §5: «Регистрация
fp32 — инженерный контракт в `si-kernels/src/plan.rs`, бит-в-бит с монолитом не
требуется и невозможно». Ближайшее, что формализовано про численную устойчивость, —
устойчивая форма слияния `lsePair_stable` и моноид `(m, s)` (`msCombine_spec`,
`msMerge_eq_lse`), то есть ровно та форма, в которой арифметика не переполняется.

## Численная сверка (до доказательства)

`scripts/ce_sanity.py` (numpy, `V = 312`, блоки `{5, 7, 300}`):

* `lse` по всему вектору против `foldl lsePair` по блокам и против моноида `(m, s)` —
  `max |err| = 7.1e-15`;
* градиент CE по `h` (аналитика `(softmax − onehot)ᵀ E`) против центральных конечных
  разностей (`eps = 1e-6`) — `max |err| = 9.7e-10` (tol `1e-6`);
* градиент CE по `E` (аналитика `(p_j − δ_j) h_i`) против конечных разностей —
  `max |err| = 5.8e-10` (tol `1e-6`);
* chunked CE (чанки по 8 токенов × блоки словаря) против плоского CE —
  `max |err| = 2.7e-15` (tol `1e-9`).

Сверка зелёная ⇒ постановка не перевёрнута (ориентация `Eᵀ h`, знак `p − δ`, порядок
слияния блоков).

## Границы формализации (честно)

* `lse [] = log 0 = 0` — соглашение, чтобы `lse` была тотальной; содержательные леммы
  требуют непустоты блоков, и это необходимо
  (`lse_append_nil_left_counterexample`).
* Градиенты формализованы через `HasFDerivAt` в форме «фиксированная матрица `E`,
  направление `v`/`D`» (постановка это разрешает, §5 плана): `ce_grad` — по `h`,
  `ce_grad_E` — по весам головы (`dE`). Тип матрицы — `n → ι → ℝ`, что и есть
  `[d_model × vocab]`; отдельный `Matrix`-слой не нужен, `dE` для `loss_ce.rs` (tied
  embedding) получается как `(p_j − δ_{j y}) h_i`.
* Округление f32 не формализуется (см. выше); максимум арифметики — `lsePair_stable` и
  моноид `(m, s)`, то есть форма, в которой переполнения нет.

## Ориентация (заморожена здесь)

* Логиты строки: `z_j = Σ_i E_{i j} h_i`, то есть `z = Eᵀ h` (`logits`); `y` — индекс
  правильного класса, `oneHot y j = if j = y then 1 else 0`.
* CE одного токена: `lse z − z_y` (`ceTermFlat`, `ceLossVec`).
* Градиент по `h`: `∂L/∂h_i = Σ_j (p_j − δ_{j y}) E_{i j}`, `p = softmax z`
  (`ceGrad`), то есть вектор `E ⬝ᵥ (p − δ)`; матричная форма для `E` —
  `∂L/∂E_{i j} = (p_j − δ_{j y}) h_i` (`perf-plan` §5, L5).
-/

-- Информационные линтеры о «лишних» инстансах/секционных переменных: контекст объявлен
-- широко ради читаемости сигнатур (как в `Chunk.lean`).
set_option linter.unusedSectionVars false
set_option linter.unusedFintypeInType false
set_option linter.unusedDecidableInType false

namespace SpatialIntel

/-! ## Часть 1: L2 — logsumexp и слияние двух блоков

Формулы (`perf-plan` §5, L2):

  `lse v        = log (Σ_{i} exp v_i)`
  `lsePair a b  = log (exp a + exp b)`
  `lse (v ++ w) = lsePair (lse v) (lse w)`   (для непустых/положительных блоков)
-/

/-- `sumExp v = Σ_i exp v_i` — «масса» набора логитов до логарифма. Смысл: `lse v =
log (sumExp v)`, поэтому все тождества ниже формулируются через `sumExp` (это же и есть
`logZ` из `perf-plan` §5). -/
noncomputable def sumExp (v : List ℝ) : ℝ := (v.map Real.exp).sum

/-- `lse v = log (Σ_i exp v_i)` — logsumexp набора логитов (L2). -/
noncomputable def lse (v : List ℝ) : ℝ := Real.log (sumExp v)

/-- `lsePair a b = log (exp a + exp b)` — слияние двух блоков словаря (L2): `lse` от
конкатенации в терминах `lse` отдельных блоков. Обратите внимание: это операция на
**значениях** `lse`, а не на логитах. -/
noncomputable def lsePair (a b : ℝ) : ℝ := Real.log (Real.exp a + Real.exp b)

theorem sumExp_nil : sumExp ([] : List ℝ) = 0 := rfl

theorem sumExp_cons (a : ℝ) (v : List ℝ) : sumExp (a :: v) = Real.exp a + sumExp v := rfl

/-- `sumExp` аддитивна по конкатенации: `Σ_{v ++ w} exp = Σ_v exp + Σ_w exp`. Это
единственная содержательная предпосылка L2 (остальное — `exp ∘ log = id` на
положительных). -/
theorem sumExp_append (v w : List ℝ) : sumExp (v ++ w) = sumExp v + sumExp w := by
  simp [sumExp, List.map_append, List.sum_append]

theorem sumExp_nonneg (v : List ℝ) : 0 ≤ sumExp v := by
  induction v with
  | nil => simp [sumExp]
  | cons a t ih => rw [sumExp_cons]; have := Real.exp_pos a; linarith

/-- У непустого набора логитов `sumExp > 0` (каждое слагаемое `exp v_i > 0`). Это ровно
условие применимости `exp (log x) = x` в L2. -/
theorem sumExp_pos_of_ne_nil (v : List ℝ) (hv : v ≠ []) : 0 < sumExp v := by
  match v with
  | [] => exact absurd rfl hv
  | a :: t =>
    rw [sumExp_cons]
    have h1 := Real.exp_pos a
    have h2 := sumExp_nonneg t
    linarith

/-- `lse [] = 0`: в ℝ `log 0 = 0`. Это **граничный случай соглашения**, а не содержащее
тождество — он нужен, чтобы `lse` была тотальной; в L2/L3 непустота блоков требуется
явно (см. `lse_append_nil_left_counterexample`). -/
theorem lse_nil : lse [] = 0 := by simp [lse, sumExp]

/-- `exp (lse v) = sumExp v` для непустого `v` — «`lse` и `sumExp` — одно и то же с
точностью до `log`». -/
theorem exp_lse (v : List ℝ) (hv : 0 < sumExp v) : Real.exp (lse v) = sumExp v :=
  Real.exp_log hv

/-- `exp (lsePair a b) = exp a + exp b` — слияние «в обратную сторону». -/
theorem exp_lsePair (a b : ℝ) : Real.exp (lsePair a b) = Real.exp a + Real.exp b :=
  Real.exp_log (by positivity)

/-- **L2 (`lse_append`) в форме с положительностью:**
`lse (v ++ w) = lsePair (lse v) (lse w)`.

Тождество **точное в ℝ** при `0 < sumExp v`, `0 < sumExp w` (в частности, для любых
непустых блоков — `lse_append`). В f32 равенство выполняется лишь с точностью до
допуска: порядок суммирования внутри блоков фиксируется спецификацией (блоки по
возрастанию `v`, слияние слева направо), проверяется `si verify-math` против f64-эталона
с `tolerance` из `si-kernels/src/plan.rs`; IEEE-754-округление здесь **не**
формализуется. -/
theorem lse_append_of_pos (v w : List ℝ) (hv : 0 < sumExp v) (hw : 0 < sumExp w) :
    lse (v ++ w) = lsePair (lse v) (lse w) := by
  have hv' : 0 < (v.map Real.exp).sum := hv
  have hw' : 0 < (w.map Real.exp).sum := hw
  simp only [lse, lsePair, sumExp, List.map_append, List.sum_append, Real.exp_log hv',
    Real.exp_log hw']

/-- **L2 (`lse_append`)** — формулировка плана дословно: для непустых блоков `v`, `w`

  `lse (v ++ w) = log (exp (lse v) + exp (lse w))`.

Правая часть — это `lsePair (lse v) (lse w)` (`lsePair`).

Границы (честность формулировки): непустота блоков существенна, см.
`lse_append_nil_left_counterexample`. Тождество точное в ℝ; порядок f32 — инженерный
контракт (`tolerance` в `si-kernels/src/plan.rs`), не предмет формализации. -/
theorem lse_append (v w : List ℝ) (hv : v ≠ []) (hw : w ≠ []) :
    lse (v ++ w) = lsePair (lse v) (lse w) :=
  lse_append_of_pos v w (sumExp_pos_of_ne_nil v hv) (sumExp_pos_of_ne_nil w hw)

/-- **Граница L2: пустой блок ломает тождество.**

При `v = []`, `w = [0]`: слева `lse [0] = 0`, справа
`lsePair (lse []) (lse [0]) = log (exp 0 + exp 0) = log 2 ≠ 0`.

Значит непустота блоков в `lse_append` — не украшение: `lse [] = log 0 = 0` не является
нейтральным элементом слияния (`log (exp 0 + exp x) = log (1 + e^x) ≠ x`). В коде это
означает: пустые v-блоки в chunked/fused CE запрещены (или пропускаются явно). -/
theorem lse_append_nil_left_counterexample :
    lse ([] ++ [0]) ≠ lsePair (lse []) (lse [(0 : ℝ)]) := by
  have h0 : lse ([] ++ [(0 : ℝ)]) = 0 := by simp [lse, sumExp]
  have h1 : lsePair (lse ([] : List ℝ)) (lse [(0 : ℝ)]) = Real.log 2 := by
    simp [lsePair, lse, sumExp]
    norm_num
  rw [h0, h1]
  exact fun hc => absurd hc.symm (ne_of_gt (Real.log_pos (by norm_num)))

/-! ## Часть 2: L3 — блочный logsumexp (моноид слияния)

`bs : List (List ℝ)` — разбиение словаря на блоки; `bs.flatten` — все логиты подряд.
`lseMerge` — это и есть `fold₁ lsePair (map lse bs)` из `perf-plan` §5: слияние
**слева направо**, начиная с `lse` первого блока.
-/

/-- `lseMerge L` — свёртка списка значений блоков: `[] ↦ 0`,
`a :: rest ↦ rest.foldl lsePair a`. То есть `fold₁ lsePair` из `perf-plan` §5 (L3) —
слияние **слева направо**; именно этот порядок фиксируется инженерным контрактом f32. -/
noncomputable def lseMerge : List ℝ → ℝ
  | [] => 0
  | a :: rest => rest.foldl lsePair a

/-- Инвариант свёртки: `foldl lsePair a l = log (exp a + Σ exp l)`. Это «одна сумма
вместо дерева слияний»: содержательное ядро L3 (в каждой паре применено L2). -/
theorem foldl_lsePair_eq (l : List ℝ) (a : ℝ) :
    l.foldl lsePair a = Real.log (Real.exp a + sumExp l) := by
  induction l generalizing a with
  | nil => simp [sumExp, Real.log_exp]
  | cons b t ih =>
    rw [List.foldl_cons, ih, exp_lsePair, sumExp_cons]
    congr 1
    ring

/-- `sumExp` по склейке блоков равен сумме `sumExp` по блокам:
`Σ_{bs.flatten} exp = Σ_{b ∈ bs} Σ_{x ∈ b} exp`. -/
theorem sumExp_flatten (bs : List (List ℝ)) : sumExp bs.flatten = (bs.map sumExp).sum := by
  induction bs with
  | nil => simp [sumExp]
  | cons b t ih => rw [List.flatten_cons, sumExp_append, ih, List.map_cons, List.sum_cons]

/-- `sumExp` по значениям `lse` блоков равен `sumExp` по склейке блоков
(`exp (lse b) = sumExp b` для каждого непустого блока). -/
theorem sumExp_map_lse (bs : List (List ℝ)) (hne : ∀ b ∈ bs, 0 < sumExp b) :
    sumExp (bs.map lse) = sumExp bs.flatten := by
  have h : (bs.map lse).map Real.exp = bs.map sumExp := by
    rw [List.map_map]
    exact List.map_congr_left (fun b hb => exp_lse b (hne b hb))
  calc sumExp (bs.map lse) = ((bs.map lse).map Real.exp).sum := rfl
    _ = (bs.map sumExp).sum := by rw [h]
    _ = sumExp bs.flatten := (sumExp_flatten bs).symm

/-- **L3 (`lse_blocks`)**: для блоков `bs` с непустыми (`sumExp > 0`) блоками

  `lse bs.flatten = lseMerge (bs.map lse) = fold₁ lsePair (map lse bs)`.

Слияние — **слева направо**: `((lse b₀ ⊕ lse b₁) ⊕ lse b₂) ⊕ …`. В ℝ порядок скобок и
порядок блоков не важны (`lsePair_assoc`, `lsePair_comm`), поэтому L3 формально
разрешает любое разбиение словаря (будущее fused-ядро K4, `perf-plan` §3, v-блоки).

Тождество **точное в ℝ** (для любых блоков, при `hne`). В f32 порядок, наоборот,
существен: он фиксируется спецификацией (блоки по возрастанию индекса словаря, слияние
слева направо, `perf-plan` §5 «контракт f32»), а качество проверяется допуском
`tolerance` в `si-kernels/src/plan.rs` (`si verify-math` против f64-эталона), а не
формализацией IEEE-754. Устойчивая к переполнению форма того же слияния — `(m, s)`:
`msCombine_spec`, `msMerge_eq_lse`. -/
theorem lseMerge_eq (bs : List (List ℝ)) (hne : ∀ b ∈ bs, 0 < sumExp b) :
    lseMerge (bs.map lse) = lse bs.flatten := by
  match bs with
  | [] => simp [lseMerge, lse, sumExp]
  | [b] => simp [lseMerge]
  | b :: b' :: rest =>
    have hne' : ∀ c ∈ b' :: rest, 0 < sumExp c :=
      fun c hc => hne c (List.mem_cons_of_mem b hc)
    have hfold := foldl_lsePair_eq ((b' :: rest).map lse) (lse b)
    have hexp := exp_lse b (hne b (by simp))
    have hmap : sumExp (lse b' :: rest.map lse) = sumExp (b' :: rest).flatten := by
      simpa only [List.map_cons] using sumExp_map_lse (b' :: rest) hne'
    simp only [lseMerge, List.map_cons] at hfold ⊢
    rw [hfold, hexp, hmap, ← sumExp_append, List.flatten_cons, List.flatten_cons,
      List.flatten_cons, lse]

/-- **L3** в форме `fold₁` (та же теорема, псевдоним для читаемости агрегатора). -/
theorem lse_blocks (bs : List (List ℝ)) (hne : ∀ b ∈ bs, 0 < sumExp b) :
    lse bs.flatten = lseMerge (bs.map lse) :=
  (lseMerge_eq bs hne).symm

/-- Слияние коммутативно: в ℝ `lsePair a b = lsePair b a` (порядок блоков не важен). -/
theorem lsePair_comm (a b : ℝ) : lsePair a b = lsePair b a := by
  simp only [lsePair, add_comm]

/-- Слияние ассоциативно: `(a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)`. Это «закон моноида» слияния в
точной арифметике: порядок скобок не важен.

Именно это равенство **неверно** для `float32` как равенство бит-в-бит — потому в
`perf-plan` §5 и фиксируется порядок (слияние слева направо) и допуск, а не
переассоциация «как получится». -/
theorem lsePair_assoc (a b c : ℝ) : lsePair (lsePair a b) c = lsePair a (lsePair b c) := by
  have hl : lsePair (lsePair a b) c = Real.log (Real.exp a + Real.exp b + Real.exp c) := by
    have hstep : lsePair (lsePair a b) c
        = Real.log (Real.exp (lsePair a b) + Real.exp c) := rfl
    rw [hstep, exp_lsePair]
  have hr : lsePair a (lsePair b c) = Real.log (Real.exp a + (Real.exp b + Real.exp c)) := by
    have hstep : lsePair a (lsePair b c)
        = Real.log (Real.exp a + Real.exp (lsePair b c)) := rfl
    rw [hstep, exp_lsePair]
  rw [hl, hr]
  congr 1
  ring

/-! ### Устойчивая форма: моноид `(m, s)`

`(m, s) ⊕ (m', s') = (max m m', s·e^{m−M} + s'·e^{m'−M})`, `M = max m m'`, инвариант
`m + log s = lse`. Это форма из `perf-plan` §5 (L3) и §3 (K4: `(m, s)` на строку):
масштаб вынесен в `m`, поэтому `exp` не переполняется.
-/

/-- Моноид `(m, s)` из `perf-plan` §5 (L3): `(m, s) ⊕ (m', s') = (M, s·e^{m−M} +
s'·e^{m'−M})`, `M = max m m'`. -/
noncomputable def msCombine (x y : ℝ × ℝ) : ℝ × ℝ :=
  (max x.1 y.1,
    x.2 * Real.exp (x.1 - max x.1 y.1) + y.2 * Real.exp (y.1 - max x.1 y.1))

/-- Устойчивая форма слияния: `log (e^a + e^b) = max a b + log (e^{a−M} + e^{b−M})` —
вынесение максимума, после которого аргумент `exp` не превосходит `0`. Это численный
контракт fused CE (`perf-plan` §3, K4), а не новое тождество. -/
theorem lsePair_stable (a b : ℝ) :
    lsePair a b = max a b + Real.log (Real.exp (a - max a b) + Real.exp (b - max a b)) := by
  have key : Real.exp (a - max a b) + Real.exp (b - max a b)
      = Real.exp (-(max a b)) * (Real.exp a + Real.exp b) := by
    rw [Real.exp_neg, Real.exp_sub, Real.exp_sub]
    field_simp
  have hlse : lsePair a b = Real.log (Real.exp a + Real.exp b) := rfl
  rw [hlse, key, Real.log_mul (by positivity) (by positivity), Real.log_exp]
  ring

/-- **Закон шага моноида `(m, s)`**: для `s, s' > 0`

  `(msCombine x y).1 + log (msCombine x y).2 = lsePair (x.1 + log x.2) (y.1 + log y.2)`.

То есть инвариант `m + log s = lse` сохраняется слиянием: устойчивая форма даёт тот же
логический результат, что и наивная (в ℝ точно; в f32 — в пределах допуска). -/
theorem msCombine_spec (x y : ℝ × ℝ) (hx : 0 < x.2) (hy : 0 < y.2) :
    (msCombine x y).1 + Real.log (msCombine x y).2
      = lsePair (x.1 + Real.log x.2) (y.1 + Real.log y.2) := by
  have hM : ∀ t : ℝ,
      Real.exp (max x.1 y.1) * Real.exp (t - max x.1 y.1) = Real.exp t := by
    intro t
    rw [← Real.exp_add, add_sub_cancel]
  have hs : 0 < x.2 * Real.exp (x.1 - max x.1 y.1)
      + y.2 * Real.exp (y.1 - max x.1 y.1) := by positivity
  have h1 : Real.exp ((msCombine x y).1 + Real.log (msCombine x y).2)
      = Real.exp (max x.1 y.1) * (x.2 * Real.exp (x.1 - max x.1 y.1)
          + y.2 * Real.exp (y.1 - max x.1 y.1)) := by
    simp only [msCombine]
    rw [Real.exp_add, Real.exp_log hs]
  have h2 : Real.exp (max x.1 y.1) * (x.2 * Real.exp (x.1 - max x.1 y.1)
        + y.2 * Real.exp (y.1 - max x.1 y.1))
      = x.2 * Real.exp x.1 + y.2 * Real.exp y.1 := by
    calc Real.exp (max x.1 y.1) * (x.2 * Real.exp (x.1 - max x.1 y.1)
          + y.2 * Real.exp (y.1 - max x.1 y.1))
        = x.2 * (Real.exp (max x.1 y.1) * Real.exp (x.1 - max x.1 y.1))
          + y.2 * (Real.exp (max x.1 y.1) * Real.exp (y.1 - max x.1 y.1)) := by ring
      _ = x.2 * Real.exp x.1 + y.2 * Real.exp y.1 := by rw [hM, hM]
  have h3 : Real.exp (lsePair (x.1 + Real.log x.2) (y.1 + Real.log y.2))
      = x.2 * Real.exp x.1 + y.2 * Real.exp y.1 := by
    rw [exp_lsePair, Real.exp_add, Real.exp_add, Real.exp_log hx, Real.exp_log hy]
    ring
  exact Real.exp_injective (h1.trans (h2.trans h3.symm))

/-- Шаг свёртки в моноиде `(m, s)`: добавить блок `b` со значением `(lse b, 1)`. -/
noncomputable def msStep (acc : ℝ × ℝ) (b : List ℝ) : ℝ × ℝ := msCombine acc (lse b, 1)

/-- Свёртка блоков в моноиде `(m, s)` (порядок — слева направо, как в `lseMerge`). -/
noncomputable def msMerge : List (List ℝ) → ℝ × ℝ
  | [] => (0, 0)
  | b :: rest => rest.foldl msStep (lse b, 1)

theorem msStep_snd_pos (acc : ℝ × ℝ) (b : List ℝ) (h : 0 < acc.2) : 0 < (msStep acc b).2 := by
  simp only [msStep, msCombine]
  positivity

/-- Инвариант свёртки в моноиде: `(m, s)`-fold и `lsePair`-fold дают одно и то же значение
(при `0 < s` у стартовой пары). -/
theorem foldl_msStep_spec (rest : List (List ℝ)) (acc : ℝ × ℝ) (hacc : 0 < acc.2) :
    (rest.foldl msStep acc).1 + Real.log (rest.foldl msStep acc).2
      = (rest.map lse).foldl lsePair (acc.1 + Real.log acc.2) := by
  induction rest generalizing acc with
  | nil => simp
  | cons b t ih =>
    rw [List.foldl_cons, List.map_cons, List.foldl_cons,
      ih (msStep acc b) (msStep_snd_pos acc b hacc)]
    simp only [msStep]
    rw [msCombine_spec acc (lse b, 1) hacc (by norm_num), Real.log_one, add_zero]

/-- **Свёртка в моноиде `(m, s)` эквивалентна наивной свёртке**:
`(msMerge bs).1 + log (msMerge bs).2 = lseMerge (bs.map lse)`.

Это и есть формальный контракт «устойчивый счёт = наивный счёт» для fused CE
(`perf-plan` §3, K4): ядро может держать `(m, s)` на строку, а результат равен тому, что
даёт `foldl lsePair`. -/
theorem msMerge_spec (bs : List (List ℝ)) :
    (msMerge bs).1 + Real.log (msMerge bs).2 = lseMerge (bs.map lse) := by
  match bs with
  | [] => simp [msMerge, lseMerge]
  | b :: rest =>
    simp only [msMerge, List.map_cons, lseMerge]
    rw [foldl_msStep_spec rest (lse b, 1) (by norm_num)]
    simp

/-- **L3 в устойчивой форме**: при непустых блоках
`(msMerge bs).1 + log (msMerge bs).2 = lse bs.flatten` — то есть `(m, s)`-fold даёт ровно
logsumexp по склеенному словарю. -/
theorem msMerge_eq_lse (bs : List (List ℝ)) (hne : ∀ b ∈ bs, 0 < sumExp b) :
    (msMerge bs).1 + Real.log (msMerge bs).2 = lse bs.flatten := by
  rw [msMerge_spec, lseMerge_eq bs hne]

/-! ## Часть 3: L4 — chunked CE не зависит от разбиения

Токен — пара (логиты по блокам словаря, метка правильного класса). Средний CE по
токенам:

  `(1/N) · Σ_i (lse z_i − z_{i,y_i})`.

Слева — «как в коде» (`perf-plan` §2.1-b): сумма по чанкам, внутри чанка по токенам,
внутри токена — блоки словаря (`ceTermBlocks`). Справа — «как в математике»: один `lse`
по всему словарю и одна сумма по всем токенам (`ceTermFlat`).
-/

/-- Токен: логиты, разбитые на блоки словаря, и метка правильного класса. -/
abbrev Token := List (List ℝ) × ℕ

/-- CE одного токена по блокам словаря: блочный `lse` (`lseMerge`) минус логит
правильного класса. Именно такая форма считается в chunked/fused CE
(`perf-plan` §2.1-b, §3). -/
noncomputable def ceTermBlocks (t : Token) : ℝ :=
  lseMerge (t.1.map lse) - (t.1.flatten).getD t.2 0

/-- CE одного токена по всему словарю: один `lse` минус логит правильного класса
(«математическая» форма, `perf-plan` §5, L4). -/
noncomputable def ceTermFlat (t : Token) : ℝ :=
  lse t.1.flatten - (t.1.flatten).getD t.2 0

/-- Построчная конгруэнтность: `ceTermBlocks = ceTermFlat` для непустых блоков — это L3,
применённая к строке логитов. -/
theorem ceTermBlocks_eq (t : Token) (hne : ∀ b ∈ t.1, 0 < sumExp b) :
    ceTermBlocks t = ceTermFlat t := by
  unfold ceTermBlocks ceTermFlat
  rw [lseMerge_eq t.1 hne]

/-- **Переассоциация внешней суммы**: сумма по чанкам от сумм по токенам равна сумме по
склеенному списку токенов. В ℝ это точное равенство (ассоциативность сложения); порядок
сложения для f32 фиксируется спецификацией (чанки по возрастанию `t0`). -/
theorem sum_map_flatten (f : Token → ℝ) (chunks : List (List Token)) :
    (chunks.map (fun c => (c.map f).sum)).sum = ((chunks.flatten).map f).sum := by
  induction chunks with
  | nil => simp
  | cons c t ih =>
    simp only [List.map_cons, List.sum_cons, List.flatten_cons, List.map_append,
      List.sum_append, ih]

/-- Средний CE «как в коде»: `(1/N)·Σ_{чанки} Σ_{токены} (блочный lse − логит метки)`. -/
noncomputable def ceLossChunked (chunks : List (List Token)) : ℝ :=
  (1 / ((chunks.flatten).length : ℝ))
    * (chunks.map (fun c => (c.map ceTermBlocks).sum)).sum

/-- Средний CE «как в математике»: `(1/N)·Σ_{все токены} (lse по всему словарю − логит
метки)`. -/
noncomputable def ceLossFlat (chunks : List (List Token)) : ℝ :=
  (1 / ((chunks.flatten).length : ℝ)) * ((chunks.flatten).map ceTermFlat).sum

/-- **L4 (`chunked_ce_eq`)**: средний CE не зависит ни от разбиения суммы по токенам на
чанки (переассоциация внешней суммы), ни от разбиения словаря на блоки (L3):

  `(1/N)·Σ_{чанки}Σ_{токены} (lseMerge (блоки) − z_y) = (1/N)·Σ_{i} (lse z_i − z_{i,y_i})`.

Левые и правые части — `ceLossChunked` / `ceLossFlat`. Гипотеза `hne` — непустота
(положительность `sumExp`) всех блоков словаря у всех токенов.

Тождество **точное в ℝ**. В f32 переассоциация меняет биты: порядок (чанки по
возрастанию `t0`, блоки по возрастанию `v`, слияние слева направо) задаётся
спецификацией, а расхождение ограничивается `tolerance` из `si-kernels/src/plan.rs`
(`si verify-math` против f64-эталона). Формализация IEEE-754-округления не делается —
`perf-plan` §5. -/
theorem chunked_ce_eq (chunks : List (List Token))
    (hne : ∀ t ∈ chunks.flatten, ∀ b ∈ t.1, 0 < sumExp b) :
    ceLossChunked chunks = ceLossFlat chunks := by
  unfold ceLossChunked ceLossFlat
  rw [sum_map_flatten ceTermBlocks]
  congr 1
  exact congrArg List.sum (List.map_congr_left (fun t ht => ceTermBlocks_eq t (hne t ht)))

/-! ## Часть 4: L5 — градиент кросс-энтропии по скрытому вектору

Обозначения: `E : n → ι → ℝ` — матрица `lm_head` `[d_model × vocab]` (`E i j` — вес
`i`-й координаты скрытого вектора на `j`-й класс), `h : n → ℝ` — строка скрытых
состояний, `y : ι` — метка.

  `z        = Eᵀ h            (logits,  z_j = Σ_i E_{i j} h_i)`
  `L(h)     = lse z − z_y     (CE одного токена)`
  `p        = softmax z         (p_j = e^{z_j} / Σ_k e^{z_k})`
  `∇_h L    = (p − onehot y)ᵀ E  (то есть  ∂L/∂h_i = Σ_j (p_j − δ_{j y}) E_{i j})`
  `∂L/∂E_{i j} = (p_j − δ_{j y}) h_i`

Доказывается ровно по плану `perf-plan` §5 (L5): (а) `HasFDerivAt` для
`h ↦ lse (E h)` с производной `v ↦ Σ_j p_j (E v)_j`, (б) `HasFDerivAt` для
`h ↦ (E h)_y` с производной `v ↦ (E v)_y`, затем вычитание.
-/

section Vector

-- Здесь **только** `[Fintype ι]`: `weighted`, `softmax`, `lseVec`, `sumExpF` должны
-- использоваться и при `ι := n` (градиент по `h`), поэтому лишний `DecidableEq` в
-- параметры определений не попадает.
variable {ι : Type*} [Fintype ι]

/-- Проекция на координату как непрерывное линейное отображение `(ι → ℝ) →L[ℝ] ℝ`. -/
noncomputable abbrev projR (j : ι) : (ι → ℝ) →L[ℝ] ℝ :=
  ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ) j

theorem projR_apply (j : ι) (v : ι → ℝ) : projR j v = v j :=
  ContinuousLinearMap.proj_apply j v

/-- Взвешенная сумма координат как **линейное** отображение: `v ↦ Σ_j w_j v_j`. -/
noncomputable def weightedLin (w : ι → ℝ) : (ι → ℝ) →ₗ[ℝ] ℝ where
  toFun v := ∑ j, w j * v j
  map_add' x y := by simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]
  map_smul' c x := by
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => by ring)

/-- То же как непрерывное линейное отображение (конечномерный случай: все линейные
отображения непрерывны). -/
noncomputable def weighted (w : ι → ℝ) : (ι → ℝ) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap (weightedLin w)

theorem weighted_apply (w v : ι → ℝ) : weighted w v = ∑ j, w j * v j := rfl

/-- `sumExpF z = Σ_j exp z_j` — `sumExp` для вектора (`ι → ℝ`). -/
noncomputable def sumExpF (z : ι → ℝ) : ℝ := ∑ j, Real.exp (z j)

/-- `lseVec z = log (Σ_j exp z_j)` — logsumexp векторного входа. -/
noncomputable def lseVec (z : ι → ℝ) : ℝ := Real.log (sumExpF z)

/-- `softmax z` — покоординатно `e^{z_j} / Σ_k e^{z_k}`. -/
noncomputable def softmax (z : ι → ℝ) : ι → ℝ := fun j => Real.exp (z j) / sumExpF z

/-- Перестановка сумм (производная «матрица × вектор»):
`Σ_j w_j (Σ_i E_{i j} v_i) = Σ_i (Σ_j w_j E_{i j}) v_i` — это обратная ориентация
`Eᵀ`, которая и даёт `(softmax − onehot)ᵀ E` в L5. -/
theorem sum_swap_mul {n : Type*} [Fintype n] (w : ι → ℝ) (E : n → ι → ℝ) (v : n → ℝ) :
    ∑ j, w j * (∑ i, E i j * v i) = ∑ i, (∑ j, w j * E i j) * v i := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl (fun j _ => by ring)

/-- Производная координаты экспоненты: `z ↦ exp (z_j)` в точке `z` имеет производную
`v ↦ exp (z_j) · v_j`. -/
theorem hasFDerivAt_exp_coord (z : ι → ℝ) (j : ι) :
    HasFDerivAt (fun z : ι → ℝ => Real.exp (z j)) (Real.exp (z j) • projR j) z := by
  have h := (Real.hasDerivAt_exp (z j)).comp_hasFDerivAt (x := z)
    (ContinuousLinearMap.hasFDerivAt (projR j))
  simpa [Function.comp_def, projR_apply] using h

theorem smul_proj_eq_weighted (c : ι → ℝ) : (∑ j, c j • projR j) = weighted c := by
  ext v
  simp [weighted_apply, sum_apply, smul_apply, smul_eq_mul]

/-- `sumExpF` дифференцируема: производная `v ↦ Σ_j e^{z_j} v_j` (`weighted ∘ exp`). -/
theorem hasFDerivAt_sumExpF (z : ι → ℝ) :
    HasFDerivAt sumExpF (weighted (fun j => Real.exp (z j))) z := by
  have h := HasFDerivAt.sum (u := Finset.univ) (fun j _ => hasFDerivAt_exp_coord z j)
  have hfun : (∑ i, fun z : ι → ℝ => Real.exp (z i)) = fun z => ∑ i, Real.exp (z i) := by
    funext z
    rw [Finset.sum_apply]
  rw [hfun, smul_proj_eq_weighted] at h
  exact h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun z => rfl)

theorem inv_smul_weighted (a : ℝ) (c : ι → ℝ) :
    (a⁻¹ • weighted c) = weighted (fun j => c j / a) := by
  ext v
  simp only [smul_apply, weighted_apply, smul_eq_mul, div_eq_mul_inv, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  ring

/-- **L5 (а)**: градиент `h ↦ lse (E h)` — это `v ↦ Σ_j p_j (E v)_j`, `p = softmax z`.

Здесь доказывается общая форма для `lse` по вектору: `∇ lse z = weighted (softmax z)`,
то есть `fderiv ℝ lseVec z v = Σ_j p_j v_j` (свёртка с вероятностями). -/
theorem hasFDerivAt_lseVec (z : ι → ℝ) (hz : 0 < sumExpF z) :
    HasFDerivAt lseVec (weighted (softmax z)) z := by
  have hlog : HasDerivAt Real.log ((sumExpF z)⁻¹) (sumExpF z) :=
    Real.hasDerivAt_log (ne_of_gt hz)
  have h := hlog.comp_hasFDerivAt (x := z) (hasFDerivAt_sumExpF z)
  rw [inv_smul_weighted] at h
  refine h.congr_of_eventuallyEq (Filter.Eventually.of_forall (fun z => ?_))
  simp [lseVec]

/-- `sumExpF z > 0` (словарь непуст). -/
theorem sumExpF_pos [Nonempty ι] (z : ι → ℝ) : 0 < sumExpF z := by
  have h : Real.exp (z (Classical.arbitrary ι)) ≤ sumExpF z :=
    Finset.single_le_sum (f := fun j => Real.exp (z j))
      (fun i _ => (Real.exp_pos (z i)).le) (Finset.mem_univ _)
  exact lt_of_lt_of_le (Real.exp_pos _) h

/-- `softmax` положителен и суммируется в единицу: вероятностное распределение. -/
theorem softmax_sum_one [Nonempty ι] (z : ι → ℝ) : ∑ j, softmax z j = 1 := by
  have hz := sumExpF_pos z
  simp only [softmax, div_eq_mul_inv, ← Finset.sum_mul, sumExpF]
  exact mul_inv_cancel₀ (ne_of_gt hz)

theorem softmax_pos [Nonempty ι] (z : ι → ℝ) (j : ι) : 0 < softmax z j := by
  have hz := sumExpF_pos z
  simp only [softmax]
  positivity

theorem softmax_nonneg [Nonempty ι] (z : ι → ℝ) (j : ι) : 0 ≤ softmax z j :=
  (softmax_pos z j).le

end Vector

section Matrix

variable {ι : Type*} [Fintype ι] [DecidableEq ι]
variable {n : Type*} [Fintype n]

/-- Логиты строки: `z_j = Σ_i E_{i j} h_i`, то есть `z = Eᵀ h`. Ориентация заморожена:
`E : [d_model × vocab]`, `E i j` — вес координаты `i` на класс `j`. -/
noncomputable def logits (E : n → ι → ℝ) (h : n → ℝ) : ι → ℝ := fun j => ∑ i, E i j * h i

/-- `logits E` как линейное отображение по `h`. -/
noncomputable def logitsLin (E : n → ι → ℝ) : (n → ℝ) →ₗ[ℝ] (ι → ℝ) where
  toFun h := fun j => ∑ i, E i j * h i
  map_add' x y := by
    ext j
    simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]
  map_smul' c x := by
    ext j
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)

/-- `logits E` как непрерывное линейное отображение (все линейные отображения между
конечномерными пространствами непрерывны). -/
noncomputable def logitsCLM (E : n → ι → ℝ) : (n → ℝ) →L[ℝ] (ι → ℝ) :=
  LinearMap.toContinuousLinearMap (logitsLin E)

theorem logitsCLM_apply (E : n → ι → ℝ) (h : n → ℝ) : logitsCLM E h = logits E h := rfl

/-- `oneHot y j = if j = y then 1 else 0` — индикатор правильного класса. -/
noncomputable def oneHot (y : ι) : ι → ℝ := fun j => if j = y then 1 else 0

theorem sum_oneHot_mul (y : ι) (f : ι → ℝ) : ∑ j, oneHot y j * f j = f y := by
  simp [oneHot, Finset.sum_ite_eq']

/-- **Градиент CE по `h`** (L5): `g_i = Σ_j (p_j − δ_{j y}) E_{i j}`, `p = softmax z`,
`z = Eᵀ h`. То есть `g = E ⬝ᵥ (p − onehot y)`, что и есть `(p − onehot y)ᵀ E` в
строчной записи; матричная форма для `E` — `∂L/∂E_{i j} = (p_j − δ_{j y}) h_i`. -/
noncomputable def ceGrad (E : n → ι → ℝ) (y : ι) (h : n → ℝ) : n → ℝ :=
  fun i => ∑ j, (softmax (logits E h) j - oneHot y j) * E i j

/-- Производная CE по `h`: дифференциал `v ↦ Σ_i ceGrad_i v_i` — это в точности
`(weighted (softmax z) − projR y) ∘ Eᵀ`. -/
theorem ceFDeriv_apply (E : n → ι → ℝ) (y : ι) (h v : n → ℝ) :
    ((weighted (softmax (logits E h)) ∘SL logitsCLM E) - (projR y ∘SL logitsCLM E)) v
      = ∑ i, ceGrad E y h i * v i := by
  simp only [sub_apply, ContinuousLinearMap.comp_apply, weighted_apply, projR_apply,
    logitsCLM_apply, logits, ceGrad]
  rw [sum_swap_mul, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← sum_oneHot_mul y (fun j => E i j), ← sub_mul, ← Finset.sum_sub_distrib]
  simp only [sub_mul]

/-- **L5 (а)**: `h ↦ lse (E h)` дифференцируема в `h` с производной
`v ↦ Σ_j p_j (E v)_j`, `p = softmax (E h)`. -/
theorem hasFDerivAt_lseLogits (E : n → ι → ℝ) (h : n → ℝ) (hz : 0 < sumExpF (logits E h)) :
    HasFDerivAt (fun h => lseVec (logits E h))
      (weighted (softmax (logits E h)) ∘SL logitsCLM E) h := by
  have hcomp := (hasFDerivAt_lseVec (logits E h) hz).comp h
    (ContinuousLinearMap.hasFDerivAt (logitsCLM E))
  refine hcomp.congr_of_eventuallyEq (Filter.Eventually.of_forall (fun h => ?_))
  simp

/-- **L5 (б)**: `h ↦ (E h)_y` дифференцируема с производной `v ↦ (E v)_y`. -/
theorem hasFDerivAt_logitsCoord (E : n → ι → ℝ) (y : ι) (h : n → ℝ) :
    HasFDerivAt (fun h => logits E h y) (projR y ∘SL logitsCLM E) h := by
  have hcomp := (ContinuousLinearMap.hasFDerivAt (projR y)).comp h
    (ContinuousLinearMap.hasFDerivAt (logitsCLM E))
  refine hcomp.congr_of_eventuallyEq (Filter.Eventually.of_forall (fun h => ?_))
  simp [logitsCLM_apply]

/-- **L5**: `h ↦ lse (E h) − (E h)_y` дифференцируема в `h`, и её производная — это
`v ↦ Σ_i ceGrad_i v_i`, где `ceGrad = (softmax (E h) − onehot y)ᵀ E`.

Это ровно градиент CE по скрытому вектору: то, что нужно ручному backward головы
(`perf-plan` §2.1-b, R-T1: `ĝ_h` в `loss_ce.rs`). -/
theorem hasFDerivAt_ceLoss (E : n → ι → ℝ) (y : ι) (h : n → ℝ)
    (hz : 0 < sumExpF (logits E h)) :
    HasFDerivAt (fun h => lseVec (logits E h) - logits E h y)
      (weighted (ceGrad E y h)) h := by
  have hsub := (hasFDerivAt_lseLogits E h hz).sub (hasFDerivAt_logitsCoord E y h)
  have hderiv : (weighted (softmax (logits E h)) ∘SL logitsCLM E) - (projR y ∘SL logitsCLM E)
      = weighted (ceGrad E y h) :=
    ContinuousLinearMap.ext (fun v => ceFDeriv_apply E y h v)
  rw [hderiv] at hsub
  exact hsub

/-- **L5 (`ce_grad`), функциональная форма**:

  `fderiv ℝ (h ↦ lse (E h) − (E h)_y) h = weighted ((softmax (E h) − onehot y)ᵀ E)`,

то есть дифференциал CE по скрытому вектору равен «взвешенной сумме координат» с весами
`p − δ`. -/
theorem ce_grad (E : n → ι → ℝ) (y : ι) (h : n → ℝ) (hz : 0 < sumExpF (logits E h)) :
    fderiv ℝ (fun h => lseVec (logits E h) - logits E h y) h = weighted (ceGrad E y h) :=
  (hasFDerivAt_ceLoss E y h hz).fderiv

/-- **L5 (`ce_grad_apply`), поточечная форма** — «матричная» запись из плана:

  `(∇_h L) v = Σ_i ((Σ_j (p_j − δ_{j y}) E_{i j})) v_i`,  `p = softmax (E h)`,

то есть `∇_h L = (softmax (E h) − onehot y)ᵀ · E`. -/
theorem ce_grad_apply (E : n → ι → ℝ) (y : ι) (h v : n → ℝ)
    (hz : 0 < sumExpF (logits E h)) :
    fderiv ℝ (fun h => lseVec (logits E h) - logits E h y) h v
      = ∑ i, (∑ j, (softmax (logits E h) j - oneHot y j) * E i j) * v i := by
  rw [ce_grad E y h hz, weighted_apply]
  rfl

/-- `logits E h = Eᵀ h` как **линейное по `E`** отображение (при фиксированном `h`) —
нужно для градиента CE по весам головы (`dE` в `loss_ce.rs`). -/
noncomputable def logitsEMap (h : n → ℝ) : (n → ι → ℝ) →ₗ[ℝ] (ι → ℝ) where
  toFun E := fun j => ∑ i, E i j * h i
  map_add' E F := by
    ext j
    simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
  map_smul' c E := by
    ext j
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)

noncomputable def logitsECLM (h : n → ℝ) : (n → ι → ℝ) →L[ℝ] (ι → ℝ) :=
  LinearMap.toContinuousLinearMap (logitsEMap h)

theorem logitsECLM_apply (h : n → ℝ) (E : n → ι → ℝ) : logitsECLM h E = logits E h := rfl

/-- Двумерная «взвешенная сумма»: `D ↦ Σ_i Σ_j W_{i j} D_{i j}` — линейный функционал на
пространстве матриц `n × ι` (конечномерном, поэтому непрерывный). -/
noncomputable def weightedMat (W : n → ι → ℝ) : (n → ι → ℝ) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun D => ∑ i, ∑ j, W i j * D i j
      map_add' := by
        intro D₁ D₂
        simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]
      map_smul' := by
        intro c D
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
        ring }

theorem weightedMat_apply (W D : n → ι → ℝ) :
    weightedMat W D = ∑ i, ∑ j, W i j * D i j := rfl

/-- Перестановка сумм для двумерного случая (градиент по матрице):
`Σ_j w_j (Σ_i D_{i j} h_i) = Σ_i Σ_j w_j D_{i j} h_i`. -/
theorem sum_swap_mul_mat (w : ι → ℝ) (D : n → ι → ℝ) (h : n → ℝ) :
    ∑ j, w j * (∑ i, D i j * h i) = ∑ i, ∑ j, w j * D i j * h i := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  ring

/-- Свёртка с `onehot y` в двумерном случае: `Σ_i D_{i y} h_i = Σ_i Σ_j δ_{j y} D_{i j} h_i`. -/
theorem sum_oneHot_mul_mat (y : ι) (D : n → ι → ℝ) (h : n → ℝ) :
    ∑ i, D i y * h i = ∑ i, ∑ j, oneHot y j * D i j * h i := by
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← sum_oneHot_mul y (fun j => D i j * h i)]
  exact Finset.sum_congr rfl (fun j _ => by ring)

/-- **L5, градиент CE по весам головы (`dE`)** — матричная форма из `perf-plan` §5:
для направления `D` (возмущение `E`)

  `dL(E)[D] = Σ_i Σ_j (p_j − δ_{j y}) · h_i · D_{i j}`,

то есть `∂L/∂E_{i j} = (p_j − δ_{j y}) h_i`, `p = softmax (E h)`. По токенам это
складывается в `∂L/∂E = Σ_{токены} (p − onehot) hᵀ` (внешнее произведение; сумма по
токенам — L4, `chunked_ce_eq`). -/
theorem ce_grad_E (E : n → ι → ℝ) (y : ι) (h : n → ℝ) (hz : 0 < sumExpF (logits E h))
    (D : n → ι → ℝ) :
    fderiv ℝ (fun E => lseVec (logits E h) - logits E h y) E D
      = ∑ i, ∑ j, (softmax (logits E h) j - oneHot y j) * h i * D i j := by
  -- цепное правило: `E ↦ Eᵀ h` линеен (`logitsECLM`), внешняя функция — `z ↦ lse z − z_y`
  have hlin : HasFDerivAt (fun E : n → ι → ℝ => logits E h) (logitsECLM h) E :=
    ContinuousLinearMap.hasFDerivAt (logitsECLM h)
  have h1 : HasFDerivAt (fun E : n → ι → ℝ => lseVec (logits E h))
      (weighted (softmax (logits E h)) ∘SL logitsECLM h) E := by
    have hcomp := (hasFDerivAt_lseVec (logits E h) hz).comp E hlin
    refine hcomp.congr_of_eventuallyEq (Filter.Eventually.of_forall (fun E => ?_))
    simp
  have h2 : HasFDerivAt (fun E : n → ι → ℝ => logits E h y)
      (projR y ∘SL logitsECLM h) E := by
    have hcomp := (ContinuousLinearMap.hasFDerivAt (projR y)).comp E hlin
    refine hcomp.congr_of_eventuallyEq (Filter.Eventually.of_forall (fun E => ?_))
    simp
  have hderiv : fderiv ℝ (fun E : n → ι → ℝ => lseVec (logits E h) - logits E h y) E
      = (weighted (softmax (logits E h)) ∘SL logitsECLM h)
        - (projR y ∘SL logitsECLM h) := (h1.sub h2).fderiv
  rw [hderiv]
  simp only [sub_apply, ContinuousLinearMap.comp_apply, weighted_apply, projR_apply,
    logitsECLM_apply, logits]
  rw [sum_swap_mul_mat, sum_oneHot_mul_mat y D h, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun j _ => by ring)

/-- Градиент CE как произведение `E ⬝ᵥ (p − onehot y)` (матрица × вектор по словарю):
`ceGrad_i = Σ_j E_{i j} (p_j − δ_{j y})`. Это построчная форма `∂L/∂E_{i j} =
(p_j − δ_{j y}) h_i`: тот же вектор `(p − δ)`, что уходит в `dE` (`loss_ce.rs`,
tied embedding). -/
theorem ceGrad_eq_mulVec (E : n → ι → ℝ) (y : ι) (h : n → ℝ) :
    ceGrad E y h = fun i => ∑ j, E i j * (softmax (logits E h) j - oneHot y j) := by
  funext i
  simp only [ceGrad]
  exact Finset.sum_congr rfl (fun j _ => mul_comm _ _)

/-- **Невырожденность L5**: конкретный экземпляр `n = Fin 1`, `ι = Bool`,
`E = [[1, 0]]` (вес класса `false` — 1, класса `true` — 0), `h = [1]`, `y = false`.
Тогда `z = [1, 0]`, `p = [e/(1+e), 1/(1+e)]`, `p − δ = [e/(1+e) − 1, 1/(1+e)]`, и
градиент по `h₀` равен `−1/(1+e) ≠ 0`.

Значит `ce_grad` — не «0 = 0»: градиент содержательно ненулевой там, где вероятностная
ошибка ненулевая. -/
theorem ce_grad_example :
    ceGrad (n := Fin 1) (E := fun _ j => if j = true then (0 : ℝ) else 1) false
        (fun _ => 1) 0
      = -(1 / (1 + Real.exp 1)) := by
  have hz : logits (n := Fin 1) (E := fun _ j => if j = true then (0 : ℝ) else 1)
      (fun _ => 1) = fun j : Bool => if j = true then (0 : ℝ) else 1 := by
    funext j
    rw [logits, Fin.sum_univ_one]
    simp
  have hs : sumExpF (fun j : Bool => if j = true then (0 : ℝ) else 1) = 1 + Real.exp 1 := by
    rw [sumExpF, Fintype.sum_bool]
    norm_num
  rw [ceGrad, hz, Fintype.sum_bool]
  simp only [hs, softmax, oneHot, Bool.false_eq_true, ite_true, ite_false, Real.exp_zero]
  norm_num
  field_simp
  ring

end Matrix

end SpatialIntel
