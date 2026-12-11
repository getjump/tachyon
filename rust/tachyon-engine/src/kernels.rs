//! Engine-side kernel dispatch surface.
//!
//! Model-free: shape plans, the source dispatch registry, and the gate verdict.
//! Loading a checkpoint or evaluating a model is deliberately absent — this
//! module only prepares and gates dispatch, so the decode path can opt in per
//! kernel once `PerfGate` measures the +3% end-to-end gate.
//!
//! Every source kernel is [`Gate::Reject`] today
//! ([`tachyon_kernels::gate::SOURCE_GATE`]): parity is proven, throughput is
//! not. Wiring a kernel into the graph means flipping that verdict with a
//! recorded interleaved A/B delta, not editing this list.

pub use tachyon_kernels::dispatch::{
    Bucket, KV_GROUP_SIZES, KvPlan, TILE_K, TILE_N, TileKernel, TilePlan, WIDE_THREADS,
    admission_bucket, kv_plan, swiglu_plan, tile_plan, unsupported_paths,
};
pub use tachyon_kernels::gate::{E2E_GATE_PCT, Gate, MIN_REPS, NOISE_PCT, Reject, SOURCE_GATE};
pub use tachyon_kernels::source::{KernelDispatch, KernelKind, KernelSpec, device_ready};

/// Whether source kernel dispatch is available on this host.
pub fn available() -> bool {
    device_ready()
}

/// End-to-end gate verdict for the source dispatch path.
pub fn gate() -> Gate {
    SOURCE_GATE
}

/// Dispatch kind for an admission bucket, when the tile supports its row count.
///
/// Buckets 32 and 64 exceed the tile's 16-row contract, so they have no source
/// kernel yet (`tile_plan` returns `None` for them too).
pub fn tile_kind(bucket: Bucket) -> Option<KernelKind> {
    match bucket {
        Bucket::OneToEight => Some(KernelKind::TileM8),
        Bucket::FourteenToSixteen => Some(KernelKind::TileM16),
        Bucket::ThirtyTwo | Bucket::SixtyFour => None,
    }
}

/// Dispatch kind for a row count, through the admission buckets.
pub fn kind_for_rows(rows: u32) -> Option<KernelKind> {
    admission_bucket(rows).and_then(tile_kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_covers_every_metallib_symbol() {
        assert_eq!(KernelKind::REGISTRY.len(), 4);
        for kind in KernelKind::REGISTRY {
            let spec: KernelSpec = kind.spec();
            assert_eq!(spec.name, kind.symbol());
            assert_eq!(spec.output_names.len(), 1);
            assert!(!spec.body.contains("[[buffer("));
            assert!(!spec.body.contains("#include"));
        }
    }

    #[test]
    fn source_gate_is_reject_until_measured() {
        assert_eq!(gate(), Gate::Reject);
        assert_eq!(SOURCE_GATE, Gate::Reject);
        assert!(E2E_GATE_PCT > 0.0);
        assert!(NOISE_PCT > E2E_GATE_PCT);
        assert_eq!(MIN_REPS, 5);
    }

    #[test]
    fn tile_buckets_select_the_m_variant() {
        assert_eq!(tile_kind(Bucket::OneToEight), Some(KernelKind::TileM8));
        assert_eq!(
            tile_kind(Bucket::FourteenToSixteen),
            Some(KernelKind::TileM16)
        );
        assert_eq!(tile_kind(Bucket::ThirtyTwo), None);
        assert_eq!(tile_kind(Bucket::SixtyFour), None);

        assert_eq!(kind_for_rows(1), Some(KernelKind::TileM8));
        assert_eq!(kind_for_rows(8), Some(KernelKind::TileM8));
        assert_eq!(kind_for_rows(14), Some(KernelKind::TileM16));
        assert_eq!(kind_for_rows(9), None);
        assert_eq!(kind_for_rows(17), None);
    }

    #[test]
    fn plans_match_the_dispatch_contract() {
        let plan = tile_plan(8, 64, 32).expect("tile plan");
        assert_eq!(
            KernelKind::from_tile_kernel(plan.kernel),
            KernelKind::TileM8
        );
        assert!(tile_plan(17, 64, 32).is_none());
        assert!(swiglu_plan(1, 64).is_some());
        assert!(swiglu_plan(0, 64).is_none());
        assert!(kv_plan(1, 128, 64).is_some());
        assert!(kv_plan(1, 128, 48).is_none());
        assert_eq!(KV_GROUP_SIZES, [32, 64, 128]);
        assert_eq!(TILE_N, 32);
        assert_eq!(TILE_K, 16);
        assert_eq!(WIDE_THREADS, 256);
    }
}
