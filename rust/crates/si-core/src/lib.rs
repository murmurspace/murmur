//! # si-core — сертифицированное ядро SPATIAL INTELLIGENCE
//!
//! Крейт без зависимостей от ML-фреймворков. Здесь живёт **эталонная (reference)**
//! реализация всех уравнений, которые были формально проверены в Lean 4
//! (`lean/spatial_intel`, см. `STATUS.md`) и численно сверены с референсом
//! `scripts/gdn2_sanity.py`.
//!
//! ## Зачем отдельный f64-эталон, если есть Burn
//!
//! Burn-слой (`si-model`) работает в f32/bf16 и на тензорах; ошибку в нём трудно
//! локализовать. `si-core` повторяет **дословно** те же формулы, но наивно, в f64,
//! с явными циклами и именами, совпадающими с именами Lean-определений. Любое
//! расхождение `si-model` vs `si-core` — это баг реализации, а не «шум».
//!
//! ## Карта соответствия Lean → Rust
//!
//! | Lean (`lean/spatial_intel/SpatialIntel/`) | Rust |
//! |---|---|
//! | `DeltaRule.Step` | [`math::Step`] |
//! | `DeltaRule.erase` | [`math::erase`] |
//! | `DeltaRule.gdn2Step` | [`math::gdn2_step`] |
//! | `DeltaRule.recurrent` (`List.scanl`) | [`math::recurrent`] |
//! | `DeltaRule.readOut` | [`math::read_out`] |
//! | `Chunk.cumDecay` / `totalDecay` | [`math::cum_decay`] / [`math::total_decay`] |
//! | `Chunk.chunkKt` / `chunkUt` / `chunkVal` | [`math::chunk_k_t`] / [`math::chunk_u_t`] / [`math::chunk_val`] |
//! | `Chunk.chunkA` / `chunkN` / `chunkT` / `chunkTM` | [`math::chunk_a`] / [`math::strict_lower`] / [`math::nilpotent_inverse`] |
//! | `Chunk.chunkWU` / `chunkW` / `chunkU` | [`math::chunk_wu`] |
//! | `Chunk.chunkTransition` | [`math::chunk_transition`] |
//! | `Chunk.chunkOut` / `chunkOuts` | [`math::chunk_out_at`] / [`math::chunk_outs`] |
//! | `MainTheorem.chunkedRun` / `chunkSteps` | [`math::chunked_run`] / [`math::chunk_steps`] |
//! | `Warmup.erase_expand` / `erase_nonexpansive_symm` | [`math::erase_expand_bound`] / [`math::beta_guard`] |
//! | `StateBounds.state_bound` (T1.3, `ρ`, `B`) | [`math::ContractionCertificate`] |
//! | `Loop.loop` / `loopIter` | [`math::loop_apply`] / [`math::loop_iter`] |
//! | `DCA.dcaCombine` / `dcaInit` | [`math::dca_combine`] / [`math::dca_init_weights`] |
//!
//! Теорема `chunked_eq_recurrent` (T2.MAIN) — то, ради чего этот крейт существует:
//! `chunked_run(chunks, S₀) == recurrent(chunk_steps(chunks), S₀).last()`
//! для **произвольного** размера чанка. Она вынесена в
//! [`math::chunk_equiv`] как исполняемая спецификация и проверяется тестами
//! `tests/chunked_eq_recurrent.rs`.

#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations)]

pub mod config;
pub mod error;
pub mod math;
pub mod rng;

pub use error::{CoreError, Result};
