//! Эталонная математика GDN-2 / Loop / DCA.
//!
//! Все функции этого модуля — f64, наивные циклы, без бэкендов. Это «золотой»
//! ответ для сверки `si-model` (Burn) и `si-kernels` (CubeCL), и одновременно
//! исполняемое доказательство размера `chunked ≡ recurrent` (T2.MAIN).
//!
//! Порядок чтения:
//!
//! 1. [`matrix`] — плотная матрица и векторные примитивы;
//! 2. [`step`] — один шаг GDN-2 и рекуррентный scan (спецификация);
//! 3. [`chunk`] — WY-форма (реализация трейна) + `chunk_equiv` (T2.MAIN);
//! 4. [`decay`] — decay-параметризация, `beta_guard`, сертификат T1.3;
//! 5. [`loop_dca`] — loop-обвязка, history state, DCA-смешивание.

pub mod chunk;
pub mod decay;
pub mod loop_dca;
pub mod matrix;
pub mod step;

pub use chunk::{
    Chunk, SubChunkScale, chunk_a, chunk_equiv, chunk_k_t, chunk_out_at, chunk_outs,
    chunk_outs_equiv, chunk_steps, chunk_t_m, chunk_transition, chunk_u_t, chunk_val, chunk_wu,
    chunked_run, cum_decay, empty_state, forward_substitution, intra_sum, nilpotent_inverse,
    state_act, strict_lower, total_decay, unit_lower_inverse_forward,
};
pub use decay::{
    ContractionCertificate, beta_guard, contraction_rho, erase_expand_bound, log_decay, sigmoid,
    soft_clamp, softplus, write_bound,
};
pub use loop_dca::{
    dca_combine, dca_init_weights, grn_v3_weights, history_mix, loop_apply, loop_bound,
    loop_bound_one, loop_iter,
};
pub use matrix::{Matrix, add, dot, l2, scale, sub, sup_norm};
pub use step::{Step, erase, erase_query, gdn2_step, read_out, recurrent};
