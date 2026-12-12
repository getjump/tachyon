//! Pipeline-parallel inference across processes and machines.
//!
//! The model's decoder layers are split into contiguous spans. The head
//! (the process that serves the API) holds the first span and drives a
//! [`PipelineGraph`], which implements the engine's `DecodeGraph`, so the
//! server above it does not change. Workers hold the other spans and run
//! [`worker::serve`]. Between stages only the hyper-connection activations
//! travel (about 16 KB per token in bf16), plus token ids and, from the last
//! stage, a token or the logits.
//!
//! Each machine loads its layers from its own copy of the checkpoint; the
//! head and the workers check they hold the same one ([`plan::fingerprint`]).
//! A worker with a cache and no copy gets its layers from the head
//! ([`deliver`]).

pub mod deliver;
pub mod link;
#[cfg(feature = "mlx")]
pub mod mlx;
pub mod pipeline;
pub mod plan;
pub mod probe;
pub mod stage;
pub mod wire;
pub mod worker;

pub use pipeline::{MeshConfig, PipelineGraph, connect};
pub use stage::Stage;

/// Physical memory of this machine in bytes, or 0 when unknown.
pub fn total_memory() -> u64 {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("MemTotal:"))
                    .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
            })
            .map_or(0, |kb| kb * 1024)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    {
        0
    }
}

/// What a machine offers for weights and state by default: three quarters
/// of its memory, the rest left to the OS, activations and the MLX cache.
pub fn default_mem_offer() -> u64 {
    total_memory() / 4 * 3
}
