//! ZAYA (Zyphra `ZayaForCausalLM`, ZAYA1 / ZAYA1.5): CCA attention + top-1
//! MoE, loaded from the bf16 checkpoint and optionally quantized at load.

pub mod config;
#[cfg(feature = "mlx")]
pub mod fused;
#[cfg(feature = "mlx")]
pub mod gather;
#[cfg(feature = "mlx")]
pub mod model;
pub mod template;

#[cfg(all(test, feature = "mlx"))]
mod tests;

pub use config::{SingleForward, ZayaConfig};

/// The checkpoint the opt-in tests and benches load: `TACHYON_ZAYA_DIR`, else
/// `~/.cache/zaya1.5-8b-diffusion`.
pub fn default_dir() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os("TACHYON_ZAYA_DIR") {
        return dir.into();
    }
    std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_default()
        .join(".cache/zaya1.5-8b-diffusion")
}
#[cfg(feature = "mlx")]
pub use model::{Cache, CacheMark, Model, Trace, ZayaLoad};
