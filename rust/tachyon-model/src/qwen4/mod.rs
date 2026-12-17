//! Qwen4 graph: embed -> 40 decoder layers (30 GatedDeltaNet, 10 full
//! attention) -> hyper-connection mixer -> lm_head, op-for-op with
//! `mlx_lm/models/qwen4_exp`.
//!
//! Weights come from the safetensors loader ([`crate::load`]) and are uploaded once with
//! [`tachyon_mlx::MlxArray::from_bytes`]; nothing is dequantized at load time
//! except the rows a lookup actually reads.

#[cfg(feature = "mlx")]
pub mod ablation;
#[cfg(feature = "mlx")]
pub mod ane;
#[cfg(feature = "mlx")]
pub mod budget;
#[cfg(feature = "mlx")]
pub mod cache;
pub mod config;
#[cfg(feature = "mlx")]
pub mod dflash;
pub mod dflash_plan;
pub mod family;
#[cfg(feature = "mlx")]
mod fused;
#[cfg(feature = "mlx")]
mod gdn;
#[cfg(feature = "mlx")]
mod invariant;
#[cfg(feature = "mlx")]
pub mod layers;
#[cfg(feature = "mlx")]
pub mod lora;
#[cfg(feature = "mlx")]
pub mod model;
#[cfg(feature = "mlx")]
pub mod moe;
#[cfg(feature = "mlx")]
pub mod moe_cache;
#[cfg(feature = "mlx")]
mod moe_qmm;
#[cfg(feature = "mlx")]
pub mod moe_sorted;
#[cfg(feature = "mlx")]
pub mod ops;
#[cfg(feature = "mlx")]
pub mod profile;
#[cfg(feature = "mlx")]
mod qmm;
#[cfg(feature = "mlx")]
pub mod qsa;
#[cfg(feature = "mlx")]
pub mod rows;
#[cfg(feature = "mlx")]
pub mod rows_ablate;
#[cfg(feature = "mlx")]
pub mod spec;
#[cfg(feature = "mlx")]
pub mod stage;
#[cfg(feature = "mlx")]
pub mod weights;
#[cfg(feature = "mlx")]
pub mod wy_probe;

#[cfg(test)]
#[cfg(feature = "mlx")]
mod tests;

/// Tests of the Metal kernels skip, with a note, on CUDA and CPU builds.
#[cfg(all(test, feature = "mlx"))]
pub(crate) fn skip_without_metal() -> bool {
    if tachyon_mlx::metal_available() {
        return false;
    }
    eprintln!("skipped: needs the Metal backend");
    true
}

#[cfg(feature = "mlx")]
pub use ablation::{
    ANY_CHECKPOINT_ENV, Ablation, Kernel, LayerAblation, LayerStat, Scope, TrainOptions, Tuning,
    any_checkpoint_from_env, directions_from, prompt_set_label, validate_directions, winsorize,
};
#[cfg(feature = "mlx")]
pub use cache::Cache;
pub use config::Qwen4Config;
#[cfg(feature = "mlx")]
pub use dflash::{Dflash, DflashCache, DflashConfig, DflashLoad, Proposal, capture_aux};
#[cfg(feature = "mlx")]
pub use lora::{LORA_ENV, Lora};
#[cfg(feature = "mlx")]
pub use model::Model;
#[cfg(feature = "mlx")]
pub use moe::{GateUpFusion, MoeConfig, RouterPolicy, RouterPrecision, SortPolicy, TopKScoreDtype};
#[cfg(feature = "mlx")]
pub use moe_cache::CacheStats;
#[cfg(feature = "mlx")]
pub use rows::RowsVerified;
#[cfg(feature = "mlx")]
pub use spec::{Mtp, MtpCache, Verified, VerifyPath, argmax_rows};
#[cfg(feature = "mlx")]
pub use stage::{StageIo, StagePart};
