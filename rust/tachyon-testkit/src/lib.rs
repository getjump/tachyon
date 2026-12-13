//! Shared harnesses for the tachyon test suite.
//!
//! This crate owns no production logic. It exposes the fuzz drivers, scratch
//! file helpers, and golden-file locations used by the test binaries and by
//! the `fuzz/` cargo-fuzz crate. Nothing here loads model weights: every
//! harness is metadata-only (safetensors headers, tokenizer JSON, config JSON).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub mod fuzz;

// Re-export the crates this kit tests so every harness and test binary shares
// one dependency surface (and `cargo` sees the dependencies as used).
pub use tachyon_engine;
pub use tachyon_model;
// MLX is the `mlx` feature: the kit's metadata harnesses build and run on a
// runner with no GPU and no MLX install.
#[cfg(feature = "mlx")]
pub use tachyon_mlx;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// Directory of this crate (`rust/tachyon-testkit`).
pub fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn data_dir() -> PathBuf {
    manifest_dir().join("data")
}

pub fn golden_dir() -> PathBuf {
    data_dir().join("golden")
}

/// Unique path under the system temp dir for one test-process scratch artifact.
pub fn scratch_path(tag: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "tachyon-testkit-{}-{tag}-{nanos}-{seq}",
        std::process::id()
    ))
}

/// A scratch file removed on drop, so failed assertions cannot leak files.
pub struct ScratchFile {
    path: PathBuf,
}

impl ScratchFile {
    pub fn write(tag: &str, bytes: &[u8]) -> std::io::Result<Self> {
        let path = scratch_path(tag);
        std::fs::write(&path, bytes)?;
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Read the JSON golden file `name` from `data/golden/`.
pub fn read_golden(name: &str) -> serde_json::Value {
    let path = golden_dir().join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read golden {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse golden {}: {e}", path.display()))
}
