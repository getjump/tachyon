//! Diagnostic, off by default: timing-only ablation of the fused prefill rows
//! path. `TACHYON_ROWS_ABLATE=<mask>` (or [`set_rows_ablation`])
//! replaces one part of the S-row prefill graph by a same-shape stand-in that
//! does no work: an existing input, or a cached constant of the right shape.
//! Anything the stand-in drops stays in the graph through `mx::depends`, so
//! its producers still run and the rest of the graph is unchanged. Results
//! are WRONG while a bit is set. Mask 0 (default) changes nothing: every hook
//! is one relaxed atomic load.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Once;
use std::sync::atomic::{AtomicU32, Ordering};

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

type R<T> = Result<T, Error>;

/// MoE: unpermute + weighted sum (`moe_wsum`) -> the shared-expert output.
pub const MOE_WSUM: u32 = 1;
/// MoE: repeat+permute of `x` (`take` by the sort order) -> a constant.
pub const MOE_PERMUTE: u32 = 2;
/// MoE: routed experts gate/up/down gather qmm and silu*up -> `x_in`.
pub const MOE_GATHER: u32 = 4;
/// MoE: shared expert and its gate -> `x` and a slice of `x`.
pub const MOE_SHARED: u32 = 8;
/// `inject_norm` and `norm` of the rows path -> `(hyper, hyper)`.
pub const NORMS: u32 = 16;
/// `mix_rows` non-matmul kernels (`mix_mid`, `mix_post`); the down+up qmm stay.
pub const MIX_GLUE: u32 = 32;
/// GDN `gdn_pre_rows` (conv+silu, q/k norm, beta, g) -> constants.
pub const GDN_PRE: u32 = 64;
/// GDN `gdn_out` (gated norm) -> the recurrence output itself.
pub const GDN_OUT: u32 = 128;
/// GDN recurrence kernel -> `v` and the old state.
pub const GDN_REC: u32 = 256;
/// Dense projections: GDN qkv, z, out; attention q, o -> constants.
pub const DENSE: u32 = 512;
/// Full-attention core (k/v proj, norms, rope, KV append, sdpa, gate).
pub const ATTN_CORE: u32 = 1024;
/// PLE.
pub const PLE: u32 = 2048;
/// Dense projection split (each alone): GDN qkv, GDN z, GDN out_proj, attention q+o.
pub const DENSE_QKV: u32 = 4096;
pub const DENSE_Z: u32 = 8192;
pub const DENSE_OUT: u32 = 16384;
pub const DENSE_ATTN: u32 = 32768;
/// MoE gather split: gate+up (and silu*up) only, down only.
pub const MOE_GU: u32 = 65536;
pub const MOE_DOWN: u32 = 131072;

static MASK: AtomicU32 = AtomicU32::new(0);
static INIT: Once = Once::new();

/// The process-wide mask, read from `TACHYON_ROWS_ABLATE` on first use.
#[inline]
pub fn rows_ablation() -> u32 {
    INIT.call_once(|| {
        let v = std::env::var("TACHYON_ROWS_ABLATE")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        MASK.store(v, Ordering::Relaxed);
    });
    MASK.load(Ordering::Relaxed)
}

/// Set the mask (the probe changes it between graph builds).
pub fn set_rows_ablation(mask: u32) {
    INIT.call_once(|| {});
    MASK.store(mask, Ordering::Relaxed);
}

#[inline]
pub(crate) fn on(bit: u32) -> bool {
    rows_ablation() & bit != 0
}

thread_local! {
    static CONSTS: RefCell<HashMap<(Vec<usize>, String, Option<u32>), MlxArray>> = RefCell::new(HashMap::new());
}

/// A cached, evaluated pseudo-random constant (values in [-0.5, 0.5], or the
/// fixed `fill` when given) of `shape`: free to read in the graph.
pub(crate) fn konst(shape: &[usize], dtype: DType, fill: Option<f32>) -> R<MlxArray> {
    CONSTS.with(|c| {
        let mut c = c.borrow_mut();
        let key = (shape.to_vec(), format!("{dtype:?}"), fill.map(f32::to_bits));
        if let Some(a) = c.get(&key) {
            return a.try_clone();
        }
        let a = match fill {
            Some(v) => MlxArray::full(shape, v, dtype)?,
            None => {
                let n: usize = shape.iter().product();
                let mut x = 0x9e37_79b9u32;
                let vals: Vec<f32> = (0..n)
                    .map(|_| {
                        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
                    })
                    .collect();
                MlxArray::from_f32(shape, &vals)?.astype(dtype)?
            }
        };
        a.eval()?;
        let out = a.try_clone()?;
        c.insert(key, a);
        Ok(out)
    })
}

/// `standin` with `dropped` kept in the graph (no work, no copy).
pub(crate) fn keep(standin: &MlxArray, dropped: &[&MlxArray]) -> R<MlxArray> {
    Ok(tachyon_mlx::depends(&[standin], dropped)?.remove(0))
}

/// `l.forward(x)` unless the dense-projection bit is set: then a constant of
/// the output shape that depends on `x`.
pub(crate) fn proj(l: &super::weights::QuantLinear, x: &MlxArray, bit: u32) -> R<MlxArray> {
    if !on(DENSE | bit) {
        return l.forward(x);
    }
    let mut shape = x.shape();
    let n = l.weight.shape()[0];
    *shape.last_mut().expect("rank") = n;
    keep(&konst(&shape, DType::BF16, None)?, &[x])
}
