//! Qwen4 graph, loader, tokenizer, sampler.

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
pub mod load;
pub mod probe;
pub mod sampling;
pub mod tokenizer;

pub mod qwen4;
pub mod zaya;
