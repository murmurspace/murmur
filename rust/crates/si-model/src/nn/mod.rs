//! Нейросетевые блоки модели.

pub mod attention;
pub mod block;
pub mod dca;
pub mod gdn2;
pub mod loop_core;
pub mod mlp;
pub mod rmsnorm;

pub use attention::{GqaAttention, KvHeadConfig};
pub use block::TransformerBlock;
pub use dca::{DcaLayer, ModulatedGrn};
pub use gdn2::{Gdn2Layer, Gdn2LayerConfig};
pub use loop_core::{LoopCore, LoopModulation};
pub use mlp::SwiGlu;
pub use rmsnorm::{ModulatedRmsNorm, Modulation};
