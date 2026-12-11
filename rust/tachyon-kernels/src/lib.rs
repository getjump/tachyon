//! Metal kernels, build pipeline, dispatch metadata, and the benchmarks that
//! decide whether a kernel earns its place.
//!
//! `build.rs` compiles every source in `src/` with `xcrun -sdk macosx metal` and
//! links them into a single `tachyon.metallib`, embedded below. Kernels:
//!
//! | symbol | job | layout |
//! |---|---|---|
//! | [`dispatch::SWIGLU`] | fused gate/up + SwiGLU over a concatenated projection | `[rows, 2H]` f32 -> `[rows, H]` f32 |
//! | [`dispatch::TILE_M8`] | small-M tile matmul scaffold, M = 8 | `x [rows,K] @ w [N,K]^T` f32 |
//! | [`dispatch::TILE_M16`] | small-M tile matmul scaffold, M = 16 | same, M = 16 |
//! | [`dispatch::KV_DEQUANT`] | MLX affine 8-bit KV dequant | packed u32, group 64 |
//!
//! # The +3% gate and the kill criterion
//!
//! A kernel is a claim about end-to-end latency, so it is gated end-to-end:
//!
//! * **Gate:** to stay enabled, a kernel must improve end-to-end steady-state
//!   decode throughput by **> 3%** ([`gate::E2E_GATE_PCT`]) on the target model,
//!   after `mx.compile`, with ≥5 interleaved A/B reps ([`gate::MIN_REPS`]).
//! * **Kill:** the benchmark's dedicated-machine noise band is ±5%
//!   ([`gate::NOISE_PCT`]). A delta that does not clear the noise band cannot
//!   evidence a 3% gate, so the kernel is **killed**: kept behind a flag, not
//!   wired into the graph, and re-measured only if the noise contract tightens.
//!   Parity failure, or fewer than 5 reps, kills it too.
//!
//! The decision is executable: [`gate::decide`]. The measurements that feed it
//! are cached per `(device, OS, MLX, kernel, shape)` in [`registry`], so a
//! verdict from one machine does not leak to another.
//!
//! # Unsupported paths
//!
//! The three kernels are scaffolds: they establish the MSL, the tile/dispatch
//! layout, and the reference math. [`dispatch::unsupported_paths`] is the list
//! that must be closed (or rejected) before they replace a graph op. In short:
//! packed 4-bit weights are not decoded in the tile kernel, KV scales are fp32
//! (MLX stores bf16), and activations are fp32.
//!
//! # Source dispatch
//!
//! [`source`] wires the same bodies to `tachyon_mlx::metal_kernel`, which
//! JIT-compiles an MSL *body* and generates the signature from the input names
//! and dtypes at launch. The `#include`d `src/kernels/*_body.inc` files are the
//! single source of truth for both paths: the `.metal` wrappers compile into
//! `tachyon.metallib`, and [`source::KernelDispatch`] compiles the bodies on
//! demand. Every spec carries [`gate::SOURCE_GATE`] — [`gate::Gate::Reject`]
//! until an interleaved +3% end-to-end measurement exists.

use std::path::PathBuf;

pub mod dispatch;
pub mod gate;
pub mod reference;
pub mod registry;
pub mod source;

#[cfg(target_os = "macos")]
pub mod device;

/// First four bytes of every Metal library.
pub const METALLIB_MAGIC: [u8; 4] = *b"MTLB";

/// The compiled Metal library produced by `build.rs`.
pub const METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tachyon.metallib"));

/// Path of the compiled Metal library in `OUT_DIR`.
pub fn metallib_path() -> PathBuf {
    PathBuf::from(concat!(env!("OUT_DIR"), "/tachyon.metallib"))
}

/// Whether `bytes` starts with the Metal library magic.
pub fn is_metallib(bytes: &[u8]) -> bool {
    bytes.starts_with(&METALLIB_MAGIC)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn artifact_is_a_metal_library() {
        assert!(
            is_metallib(METALLIB),
            "artifact does not start with {:?}",
            METALLIB_MAGIC
        );
        assert!(
            METALLIB.len() > 1024,
            "artifact is only {} bytes",
            METALLIB.len()
        );
        eprintln!("metallib: {} bytes", METALLIB.len());
    }

    #[test]
    fn artifact_contains_every_kernel_symbol() {
        for symbol in [
            "probe",
            dispatch::SWIGLU,
            dispatch::TILE_M8,
            dispatch::TILE_M16,
            dispatch::KV_DEQUANT,
        ] {
            assert!(
                METALLIB
                    .windows(symbol.len())
                    .any(|window| window == symbol.as_bytes()),
                "artifact has no {symbol} symbol"
            );
        }
    }

    #[test]
    fn artifact_path_matches_embedded_bytes() {
        let path = metallib_path();
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        assert_eq!(bytes, METALLIB);
    }
}
