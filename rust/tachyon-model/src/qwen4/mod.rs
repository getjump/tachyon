//! Qwen4 graph: embed -> 40 decoder layers (30 GatedDeltaNet, 10 full
//! attention) -> hyper-connection mixer -> lm_head, op-for-op with
//! `mlx_lm/models/qwen4_exp`.
//!
//! Weights come from the safetensors loader ([`crate::load`]) and are uploaded once with
//! [`tachyon_mlx::MlxArray::from_bytes`]; nothing is dequantized at load time
//! except the rows a lookup actually reads.

pub mod ablation;
pub mod ane;
pub mod budget;
pub mod cache;
pub mod config;
pub mod dflash;
mod fused;
mod gdn;
pub mod gdn_chunked;
pub mod layers;
pub mod model;
pub mod moe;
pub mod moe_cache;
mod moe_qmm;
pub mod moe_sorted;
pub mod ops;
pub mod profile;
mod qmm;
pub mod qsa;
pub mod rows;
pub mod rows_ablate;
pub mod spec;
pub mod weights;
pub mod wy_probe;

#[cfg(test)]
mod tests;

/// Tests of the Metal kernels skip, with a note, on CUDA and CPU builds.
#[cfg(test)]
pub(crate) fn skip_without_metal() -> bool {
    if tachyon_mlx::metal_available() {
        return false;
    }
    eprintln!("skipped: needs the Metal backend");
    true
}

pub use ablation::{
    Ablation, Kernel, LayerAblation, LayerStat, Scope, TrainOptions, Tuning, directions_from,
    validate_directions, winsorize,
};
pub use cache::Cache;
pub use dflash::{Dflash, DflashCache, DflashConfig, DflashLoad, Proposal, capture_aux};
pub use config::Qwen4Config;
pub use model::Model;
pub use moe::{GateUpFusion, MoeConfig, RouterPolicy, RouterPrecision, SortPolicy, TopKScoreDtype};
pub use moe_cache::CacheStats;
pub use rows::RowsVerified;
pub use spec::{Mtp, MtpCache, Verified, VerifyPath, argmax_rows};
