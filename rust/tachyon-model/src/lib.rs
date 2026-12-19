//! Qwen4 graph, loader, tokenizer, sampler.

// Kernel and graph code: wide signatures mirror the kernels, index loops walk
// several arrays in step, and `!(a < b)` keeps NaN on the intended side.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity
)]

use std::path::PathBuf;

pub fn default_checkpoint_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("TACHYON_QWEN4_DIR") {
        return PathBuf::from(dir);
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".cache/qwen4-35b")
}

/// `TACHYON_FUSED` (default on): the fused kernels and traced layers of every
/// model; `0` keeps the op-by-op reference paths.
pub fn fused_enabled() -> bool {
    std::env::var("TACHYON_FUSED").map_or(true, |v| v != "0")
}

pub mod chat_template;
pub mod family;
pub mod load;
pub mod probe;
pub mod sampling;
pub mod tokenizer;

pub mod muse_glimmer;
pub mod qwen3_5;
pub mod qwen4;
pub mod zaya;
