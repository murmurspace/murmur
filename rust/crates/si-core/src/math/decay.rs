//! Decay-параметризация и стабилизация erase-гейта.
//!
//! Здесь живут **скалярные** формулы, которые в Lean проверены как оценки:
//!
//! * `Warmup.erase_expand` (T1.1): `‖(I − k uᵀ)x‖ ≤ (1 + ‖k‖‖u‖)·‖x‖`
//!   → [`erase_expand_bound`];
//! * `Warmup.erase_nonexpansive_symm` (T1.2): `u = βk`, `0 ≤ β‖k‖² ≤ 2`
//!   ⇒ erase не растягивает норму → [`beta_guard`];
//! * `StateBounds.state_bound` (T1.3): при `ρ < 1`, `ρ = e^g (1 + ‖k‖‖u‖)`,
//!   `‖S_tᵀ q‖ ≤ B/(1−ρ)·‖q‖`, `B = ‖k‖·‖wv‖` → [`ContractionCertificate`].
//!
//! Плюс параметризация decay из GDN-2: `g = soft_clamp(−exp(A_log)·softplus(·))`,
//! fp32 в модели, f64 здесь. Ограничение **мягкое** (см. [`soft_clamp`]) — эталон
//! и `si_model::nn::gdn2::soft_clamp` обязаны совпадать численно: на si-core
//! опираются `verify-math`, сверка chunked ≡ recurrent и Lean-оценки.

use crate::math::matrix::{l2, sup_norm};
use crate::math::step::Step;

/// `g = −exp(a_log) · softplus(x + dt_bias)`, затем **мягкое** ограничение
/// в `[min, max]` через [`soft_clamp`].
///
/// * `x` — выход проекции `f_proj(x_t)` (уже скаляр на голову/канал);
/// * `dt_bias` — обучаемый bias;
/// * `a_log` — `log` позитивного параметра `A`;
/// * ограничение — защита от переполнения `exp(g)` при порте в f32/bf16.
///
/// Жёсткий `clamp` здесь обнулял `∂g/∂a_log`, `∂g/∂x`, `∂g/∂dt_bias` (типичный
/// `−exp(a_log)·softplus(·) ≈ −1.6` лежит ниже `min = −0.5`) — decay-ветка не
/// обучалась. Теперь стоит та же гладкая формула, что в модели.
pub fn log_decay(a_log: f64, x: f64, dt_bias: f64, min: f64, max: f64) -> f64 {
    let raw = -a_log.exp() * softplus(x + dt_bias);
    soft_clamp(raw, min, max)
}

/// Мягкое ограничение `x` интервалом `(lo, hi)` — f64-эталон формулы из
/// `si_model::nn::gdn2::soft_clamp` (там же доказательство свойств).
///
/// ```text
/// soft_clamp(x) = lo + range · [ S(β(x − lo)) − S(β(x − hi)) ]
/// S(y) = softplus(y) = max(y, 0) + ln(1 + e^{−|y|}),  range = hi − lo,  β = 1/range
/// d/dx soft_clamp(x) = σ(β(x − lo)) − σ(β(x − hi)) > 0
/// ```
///
/// Свойства: значение строго внутри `(lo, hi)` для любого конечного `x`;
/// производная положительна всюду (максимум `2σ(½) − 1 ≈ 0.245` — в середине
/// диапазона), то есть градиент по `a_log`/`f_proj`/`dt_bias` живой; ширина
/// «колена» равна ширине диапазона (`β = 1/range`), поэтому тождеством
/// отображение является только в середине диапазона, а на краях — сжимается.
///
/// Вырожденный диапазон (`hi <= lo` или NaN) отвергается конфигом
/// (`Gdn2Config::validate`); здесь он трактуется как «зажать в `lo`», чтобы
/// эталон не возвращал NaN.
pub fn soft_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    let range = hi - lo;
    // `range.is_nan() || range <= 0.0` в точности повторяет `!(range > 0.0)`:
    // NaN в границах отсекается так же, как вырожденный диапазон.
    if range.is_nan() || range <= 0.0 {
        return lo;
    }
    let beta = 1.0 / range;
    lo + range * (softplus(beta * (x - lo)) - softplus(beta * (x - hi)))
}

/// `softplus(x) = ln(1 + e^x)` в численно устойчивой форме.
pub fn softplus(x: f64) -> f64 {
    // ln(1+e^x) = max(x,0) + ln(1 + e^{-|x|})
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `sigmoid(x)`.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Граница роста erase-оператора: `1 + ‖k‖·‖u‖` (T1.1).
///
/// Внимание: в первой редакции плана стояла константа
/// `√(1 + ‖k‖²‖u‖²)`; она **опровергнута** ℚ-контрпримером
/// (`Warmup.erase_sqrt_constant_counterexample`). Использовать только эту.
pub fn erase_expand_bound(k: &[f64], u: &[f64]) -> f64 {
    1.0 + l2(k) * l2(u)
}

/// Проекция erase-гейта в нерастягивающее множество `0 ≤ β‖k‖² ≤ 2` (T1.2).
///
/// Возвращает `β`, при котором `u = β·k` и оператор `I − k uᵀ = I − β k kᵀ`
/// не увеличивает норму. Применяется, когда `Gdn2Config::beta_guard = true`
/// и `EraseMode::Symmetric`.
pub fn beta_guard(k: &[f64], beta: f64) -> f64 {
    let kk = {
        let n = l2(k);
        n * n
    };
    // Вырожденное направление (`‖k‖ = 0`, нефинитный `k`) — проекция в ноль:
    // `kk.is_nan() || kk <= 0.0` в точности повторяет `!(kk > 0.0)` (NaN тоже
    // отсекается), иначе `beta_max` стал бы NaN и `clamp` запаниковал.
    if kk.is_nan() || kk <= 0.0 || !beta.is_finite() {
        return 0.0;
    }
    let beta_max = 2.0 / kk;
    beta.clamp(0.0, beta_max)
}

/// Множитель сжатия одного шага: `ρ = e^g (1 + ‖k‖‖u‖)`.
///
/// Именно это `ρ` фигурирует в гипотезе `ρ < 1` теоремы `state_bound`.
pub fn contraction_rho(s: &Step) -> f64 {
    s.g.exp() * erase_expand_bound(&s.k, &s.u)
}

/// Граница записи одного шага: `B = ‖k‖ · ‖wv‖∞`.
pub fn write_bound(s: &Step) -> f64 {
    l2(&s.k) * sup_norm(&s.wv)
}

/// Сертификат T1.3 для последовательности шагов.
///
/// Если для всех шагов `ρ_t ≤ ρ_max < 1`, то
/// `‖S_tᵀ q‖ ≤ B_max / (1 − ρ_max) · ‖q‖`. Если хоть один шаг растягивающий
/// (`ρ ≥ 1`), сертификат невозможен — и это **не** баг реализации: значит
/// decay/erase вне области, где теорема применима.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContractionCertificate {
    /// Максимум `ρ_t`.
    pub rho_max: f64,
    /// Максимум `B_t`.
    pub write_max: f64,
}

impl ContractionCertificate {
    /// Проверка гипотезы `ρ < 1` по списку шагов.
    pub fn from_steps(steps: &[Step]) -> Option<Self> {
        let mut rho_max = 0.0f64;
        let mut write_max = 0.0f64;
        for s in steps {
            rho_max = rho_max.max(contraction_rho(s));
            write_max = write_max.max(write_bound(s));
        }
        if rho_max < 1.0 {
            Some(Self { rho_max, write_max })
        } else {
            None
        }
    }

    /// Константа `B/(1−ρ)` — граница `‖readOut S_t q‖ / ‖q‖`.
    pub fn state_bound(&self) -> f64 {
        self.write_max / (1.0 - self.rho_max)
    }

    /// Проверка конкретного состояния против сертификата.
    pub fn holds_for(&self, state: &crate::math::Matrix, q: &[f64]) -> bool {
        let Some(out) = crate::math::step::read_out(state, q).ok() else {
            return false;
        };
        let qn = l2(q);
        sup_norm(&out) <= self.state_bound() * qn + 1e-12
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softplus_is_stable_at_extremes() {
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < 1e-12);
        assert!((softplus(100.0) - 100.0).abs() < 1e-9);
        assert!(softplus(-100.0) >= 0.0 && softplus(-100.0) < 1e-30);
    }

    #[test]
    fn beta_guard_projects_into_nonexpansive_set() {
        let k = vec![2.0, 0.0]; // ‖k‖² = 4 ⇒ β_max = 0.5
        assert!((beta_guard(&k, 5.0) - 0.5).abs() < 1e-12);
        assert_eq!(beta_guard(&k, -1.0), 0.0);
        // на границе: β‖k‖² = 2
        assert!((beta_guard(&k, 5.0) * 4.0 - 2.0).abs() < 1e-12);
    }

    #[test]
    fn decay_is_contraction_for_positive_a() {
        let g = log_decay(0.0, 1.0, 0.0, -20.0, 0.0);
        // `contains` = `g >= -20.0 && g < 0.0`; для NaN оба варианта дают `false`.
        assert!((-20.0..0.0).contains(&g));
    }

    /// Инициализация модели даёт `g ≈ −0.481` — рядом с прежней константой
    /// `−0.5`, но уже не на границе: значение зависит от логитов и имеет градиент.
    ///
    /// Значение `a_log = 1` взято как «худший из исторических» случаев: именно
    /// столько получалось в слое при двойной экспоненте (`A = exp(exp(0)) = e`),
    /// пока инициализация не была исправлена. Сейчас слой при `a_log_init = 0`
    /// даёт `a_log = 0` и `A = 1`, `dt_bias = 0`, `f = 0`, границы `[−0.5, 0]` —
    /// то есть `raw = −ln 2 ≈ −0.693`, тоже за границей, но ближе к ней.
    #[test]
    fn soft_clamp_keeps_init_close_to_old_constant() {
        let g = log_decay(1.0, 0.0, 0.0, -0.5, 0.0);
        assert!(
            (g - (-0.480970)).abs() < 1e-5,
            "g на старте = {g}, ожидалось ≈ −0.48097"
        );
        // Сырое значение без ограничения — это −e·ln2 ≈ −1.884, т.е. глубоко за
        // нижней границей: прежний жёсткий clamp вернул бы ровно −0.5.
        let raw = -(1.0f64.exp()) * softplus(0.0);
        assert!((raw - (-std::f64::consts::E * std::f64::consts::LN_2)).abs() < 1e-12);
        assert!(raw < -0.5);
    }

    /// [`soft_clamp`] — гладкая замена `clamp`: строго внутри `(lo, hi)`,
    /// строго возрастает, на пределе прижимается к границам.
    #[test]
    fn soft_clamp_is_smooth_monotone_and_bounded() {
        let (lo, hi) = (-0.5f64, 0.0f64);
        let xs: Vec<f64> = (0..=400).map(|i| -6.0 + 6.0 * i as f64 / 400.0).collect();
        let mut prev = f64::NEG_INFINITY;
        for x in &xs {
            let g = soft_clamp(*x, lo, hi);
            assert!(g > lo && g < hi, "soft_clamp({x}) = {g} вне ({lo}, {hi})");
            assert!(g > prev, "soft_clamp не строго возрастает при x = {x}");
            prev = g;
        }
        // Крайние точки: прижато к границам, но не выходит за них.
        assert!((soft_clamp(-1e6, lo, hi) - lo).abs() < 1e-9);
        assert!((soft_clamp(1e6, lo, hi) - hi).abs() < 1e-9);
        // Производная в точке инициализации ненулевая (жёсткий clamp дал бы 0).
        let h = 1e-6;
        let x0 = -1.884;
        let d = (soft_clamp(x0 + h, lo, hi) - soft_clamp(x0 - h, lo, hi)) / (2.0 * h);
        assert!(
            (d - 0.0365).abs() < 1e-3,
            "dg/dx на старте = {d}, ожидалось ≈ 0.0365"
        );
        // Вырожденный диапазон не даёт NaN (конфиг его всё равно отвергает).
        assert_eq!(soft_clamp(1.0, 0.0, 0.0), 0.0);
    }
}
