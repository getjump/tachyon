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

pub mod chat_template;
pub mod load;
pub mod probe;
pub mod sampling;
pub mod tokenizer;

pub mod qwen4;
pub mod zaya;
