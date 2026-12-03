//! # si-data — пайплайн данных SPATIAL INTELLIGENCE
//!
//! Крейт отвечает за всё, что попадает в модель в виде данных: синтетику Blender,
//! QA из ground truth, математический корпус, текстовые смеси и лицензионную
//! политику. Он не содержит тензорного кода и не зависит от Burn: данные — это
//! структуры, JSON и детерминированные генераторы.
//!
//! ## Какие данные для какого этапа (SPEC §10, THEORY §3)
//!
//! | Этап | Данные | Модуль |
//! |---|---|---|
//! | 1. Текст/математика | FineWeb-2 / FineWeb-Edu / OpenWebMath + русский | [`text`] |
//! | 1. Математика | 300–500K задач с проверяемым ответом | [`mathgen`] |
//! | 2. Визуальное выравнивание | COCO Captions, Visual Genome (дескрипторы и ограничения) | [`datasets`] |
//! | 3. Пространственное обучение | синтетика Blender: RGB + depth + instance seg + 3D-боксы | [`blender`], [`manifest`] |
//! | 3. QA | program-based вопросы по 5 категориям SPEC §8.4 | [`tasks`] |
//! | 4. SFT | математика + синтетические QA + MathSpatial-Corpus (NC!) | [`mathgen`], [`tasks`], [`datasets`] |
//! | 5. RL/GRPO | верифицируемые ответы (`answer_value` / `answer_vector`) | [`tasks`], [`mathgen`] |
//! | все | анти-утечка и лицензии | [`datasets::PolicyChecks`], [`manifest::assign_split`] |
//!
//! ## Три инварианта, которые держит этот крейт
//!
//! 1. **Воспроизводимость.** Любая сцена, задача и поток документов получаются
//!    из seed через [`si_core::rng::SplitMix64`]/[`si_core::rng::derive_seed`].
//!    Повторный запуск даёт побитово тот же результат.
//! 2. **Нет утечки.** Сплит назначается по семейству сцены
//!    ([`manifest::assign_split`]), а [`datasets::check_no_leakage`] ловит
//!    пересечения train/eval по id и по семейству.
//! 3. **Проверяемость.** Каждый ответ — число с единицами либо вектор
//!    ([`manifest::QAItem::answer_value`], [`mathgen::CheckValue`]); ответ
//!    перевычисляется независимо от генератора, поэтому корпус годится для RLVR.
//!
//! ## Что здесь сознательно не делается
//!
//! * Blender **не запускается**: [`blender::render_script`] только собирает текст
//!   скрипта, [`blender::BlenderRunner`] — обёртка над процессом для внешнего
//!   планировщика (THEORY §3: очередь чанками по 1000).
//! * SymPy **не вызывается**: верификация математики — собственный решатель
//!   (см. [`mathgen::verify`]); SymPy остаётся оффлайн-кросс-чеком.
//! * Реальные датасеты **не скачиваются**: [`datasets`] — каталог дескрипторов
//!   с лицензиями и ограничениями.

#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations)]
// `!(x > y)` вместо `x <= y` — сознательный выбор, а не опечатка: для `NaN`
// первая форма истинна, поэтому все проверки «положительно и конечно» в этом
// крейте отвергают NaN, а не пропускают его. Предложение clippy
// (`partial_cmp`) дало бы `None` и потребовало бы `unwrap`, поэтому линт здесь
// отключён централизованно (иначе он срабатывает в 30+ местах).
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod blender;
pub mod datasets;
pub mod error;
pub mod geometry;
pub mod manifest;
pub mod mathgen;
pub mod tasks;
pub mod text;
pub mod text_filter;

pub use error::{DataError, Result};

/// Версия схемы данных, которую понимает этот крейт.
pub const DATA_SCHEMA_VERSION: u32 = manifest::SCHEMA_VERSION;

/// Версия смеси текстовых корпусов по умолчанию (SPEC §7.1).
pub fn default_text_mix(target_tokens: u64) -> Result<text::CorpusMix> {
    text::CorpusMix::default_for(target_tokens)
}

/// Бюджеты токенов из SPEC §9 (прототип / основная модель / максимум).
pub const TOKEN_BUDGETS: [u64; 3] = [20_000_000, 200_000_000, 300_000_000];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_version_is_shared_with_manifest() {
        assert_eq!(DATA_SCHEMA_VERSION, manifest::SCHEMA_VERSION);
        assert_eq!(DATA_SCHEMA_VERSION, 1);
    }

    #[test]
    fn default_mix_covers_each_budget() {
        for budget in TOKEN_BUDGETS {
            let mix = default_text_mix(budget);
            assert!(mix.is_ok(), "смесь для бюджета {budget} должна создаваться");
            if let Ok(mix) = mix {
                let plan = mix.plan();
                assert!(plan.is_ok());
                if let Ok(plan) = plan {
                    assert_eq!(plan.sum_tokens(), mix.target_tokens);
                }
            }
        }
    }
}
