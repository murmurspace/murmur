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
//! Плюс параметризация decay из GDN-2 (`g = −exp(A_log)·softplus(·)`, fp32).

use crate::math::matrix::{l2, sup_norm};
use crate::math::step::Step;

/// `g = −exp(a_log) · softplus(x + dt_bias)`, затем клип в `[min, max]`.
///
/// * `x` — выход проекции `f_proj(x_t)` (уже скаляр на голову/канал);
/// * `dt_bias` — обучаемый bias;
/// * `a_log` — `log` позитивного параметра `A`;
/// * клип — защита от переполнения `exp(g)` при порте в f32/bf16.
pub fn log_decay(a_log: f64, x: f64, dt_bias: f64, min: f64, max: f64) -> f64 {
    let sp = softplus(x + dt_bias);
    let g = -a_log.exp() * sp;
    g.clamp(min, max)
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
}
