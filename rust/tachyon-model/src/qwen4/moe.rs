//! MoE routing variants: a small configuration layer that keeps the default
//! graph bit-exact with the Python capture while making the optional precision,
//! fusion and row-sorting paths explicit and testable.
//!
//! [`MoeConfig::default`] is the unsorted path: f32 router logits, f32 top-k
//! softmax, two separate gate/up quantized matmuls, and no row sorting. It is
//! bit-exact with the 8- and 34-token captures, where MLX's sorted gather still
//! runs one matrix-vector product per row. [`crate::qwen4::layers::Moe`] loads
//! with [`SortPolicy::WhenBatchAtLeast64`] instead, the rule mlx_lm uses; above
//! 4 * experts routed rows only that rule reproduces mlx_lm.
//! Every other combination is opt-in:
//!
//! - [`RouterPrecision::Bf16`] keeps the router matmul in bf16 (the stored
//!   `mlp.gate.weight` dtype) instead of widening the hidden state to f32.
//! - [`TopKScoreDtype::Bf16`] runs the top-k softmax in bf16; `F32` widens the
//!   selected logits back for the softmax, including when the router is bf16.
//! - [`GateUpFusion::Fused`] concatenates the routed gate/up expert weights
//!   along the output axis once, so one `gather_qmm` produces both halves.
//! - [`SortPolicy::WhenBatchAtLeast64`] sorts the routed rows by expert before
//!   the gather, as the reference does for `indices.size >= 64`.
//!
//! Nothing here touches the checkpoint: the fused weight copy is built lazily
//! on the first fused forward, so the default path never pays for it.

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::layers::{SwitchGlu, SwitchLinear};
use super::ops::reshape;
#[cfg(test)]
use super::weights::QuantLinear;
#[cfg(test)]
use super::weights::i32_array;

pub type R<T> = Result<T, Error>;

/// Routed rows at which the reference switches to the expert-sorted gather.
pub const SORT_MIN_ROUTED_ROWS: usize = 64;

/// Dtype of the router projection (`hidden @ gate.T`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RouterPrecision {
    /// f32 logits: `x.astype(f32) @ gate.T`, the parity path.
    #[default]
    F32,
    /// bf16 logits: the hidden state stays bf16 against the bf16 gate.
    Bf16,
}

/// Dtype of the selected top-k logits at the softmax.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TopKScoreDtype {
    /// f32 softmax over the top-k logits, the parity path.
    #[default]
    F32,
    /// bf16 softmax over the top-k logits.
    Bf16,
}

/// How the routed gate/up projections are issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GateUpFusion {
    /// `gate` and `up` as two `gather_qmm` calls, the parity path.
    #[default]
    Separate,
    /// One `gather_qmm` over the output-axis-concatenated weights.
    Fused,
}

/// When routed rows are reordered by expert id before the gather.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SortPolicy {
    /// Never sort: gather in top-k order, the parity path.
    #[default]
    Never,
    /// Sort once a call routes at least [`SORT_MIN_ROUTED_ROWS`] rows.
    WhenBatchAtLeast64,
}

/// MoE routing knobs. [`MoeConfig::default`] is the bit-exact parity path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MoeConfig {
    pub router_precision: RouterPrecision,
    pub top_k_score_dtype: TopKScoreDtype,
    pub gate_up_fusion: GateUpFusion,
    pub sort_policy: SortPolicy,
}

/// The per-call decisions resolved from [`MoeConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterPolicy {
    /// Dtype fed to the router matmul (the bf16 gate promotes to it).
    pub router_dtype: DType,
    /// Dtype the selected top-k logits are softmaxed in.
    pub score_dtype: DType,
    /// One concatenated gate/up qmm.
    pub fuse_gate_up: bool,
    /// Reorder the routed rows by expert id before the gather.
    pub sort_rows: bool,
}

impl RouterPolicy {
    /// The parity path: f32 logits and scores, separate gate/up, no sorting.
    pub fn parity() -> Self {
        Self {
            router_dtype: DType::F32,
            score_dtype: DType::F32,
            fuse_gate_up: false,
            sort_rows: false,
        }
    }
}

impl MoeConfig {
    /// Resolve the flags for one call that routes `routed_rows` rows
    /// (`batch * sequence * top_k`).
    pub fn policy(&self, routed_rows: usize) -> RouterPolicy {
        RouterPolicy {
            router_dtype: match self.router_precision {
                RouterPrecision::F32 => DType::F32,
                RouterPrecision::Bf16 => DType::BF16,
            },
            score_dtype: match self.top_k_score_dtype {
                TopKScoreDtype::F32 => DType::F32,
                TopKScoreDtype::Bf16 => DType::BF16,
            },
            fuse_gate_up: matches!(self.gate_up_fusion, GateUpFusion::Fused),
            sort_rows: matches!(self.sort_policy, SortPolicy::WhenBatchAtLeast64)
                && routed_rows >= SORT_MIN_ROUTED_ROWS,
        }
    }
}

/// The gate/up pair of a [`SwitchGlu`] concatenated into one quantized matrix.
///
/// The checkpoint stores each routed projection as `[experts, out, packed_in]`
/// with `[experts, out, in/group]` scales, so joining gate and up along axis 1
/// is a value-preserving concatenation of the expert matrix: one `gather_qmm`
/// then yields `[batch, seq, top_k, 1, 2 * out]`, split into the two halves.
/// The fused copy costs one extra gate+up expert matrix in memory and is only
/// built when [`GateUpFusion::Fused`] is actually used.
pub struct FusedGateUp {
    weight: MlxArray,
    scales: MlxArray,
    biases: Option<MlxArray>,
    /// Output width of one half (`moe_hidden`).
    out: usize,
    group_size: i32,
    bits: i32,
    mode: String,
}

impl FusedGateUp {
    /// Build the concatenated weights; called lazily by
    /// [`SwitchGlu::fused_gate_up`], so only the fused path pays for the copy.
    pub fn build(gate: &SwitchLinear, up: &SwitchLinear) -> R<Self> {
        let (g, u) = (&gate.w, &up.w);
        if g.group_size != u.group_size || g.bits != u.bits || g.mode != u.mode {
            return Err(Error::InvalidConfig(format!(
                "gate/up quantization differs: ({}, {}) vs ({}, {})",
                g.group_size, g.bits, u.group_size, u.bits
            )));
        }
        let gshape = g.weight.shape();
        let ushape = u.weight.shape();
        if gshape.len() != 3 || ushape.len() != 3 {
            return Err(Error::InvalidConfig(format!(
                "fused gate/up needs expert weights, got {gshape:?} and {ushape:?}"
            )));
        }
        if gshape[0] != ushape[0] || gshape[2] != ushape[2] {
            return Err(Error::InvalidConfig(format!(
                "fused gate/up shape mismatch: {gshape:?} vs {ushape:?}"
            )));
        }
        if gshape[1] != ushape[1] {
            return Err(Error::InvalidConfig(format!(
                "fused gate/up output widths differ: {} vs {}",
                gshape[1], ushape[1]
            )));
        }
        let biases = match (g.biases.as_ref(), u.biases.as_ref()) {
            (Some(gb), Some(ub)) => Some(tachyon_mlx::concatenate(&[gb, ub], 1)?),
            (None, None) => None,
            _ => {
                return Err(Error::InvalidConfig(
                    "fused gate/up: one projection has biases, the other does not".into(),
                ));
            }
        };
        Ok(Self {
            weight: tachyon_mlx::concatenate(&[&g.weight, &u.weight], 1)?,
            scales: tachyon_mlx::concatenate(&[&g.scales, &u.scales], 1)?,
            biases,
            out: gshape[1],
            group_size: g.group_size,
            bits: g.bits,
            mode: g.mode.clone(),
        })
    }

    pub fn out(&self) -> usize {
        self.out
    }

    /// `gather_qmm` over the concatenated matrix, split into `(gate, up)`.
    pub fn gate_up(
        &self,
        x: &MlxArray,
        idx: &MlxArray,
        sorted_indices: bool,
    ) -> R<(MlxArray, MlxArray)> {
        let rows = if sorted_indices {
            let experts = self.weight.shape().first().copied().unwrap_or(0);
            super::moe_qmm::prepare(idx, experts)?
        } else {
            None
        };
        self.gate_up_rows(x, idx, sorted_indices, rows.as_ref())
    }

    /// [`FusedGateUp::gate_up`] with the expert offsets of a sorted gather
    /// already found: the short-tile kernel then gives MLX's bits.
    pub(crate) fn gate_up_rows(
        &self,
        x: &MlxArray,
        idx: &MlxArray,
        sorted_indices: bool,
        rows: Option<&super::moe_qmm::SortedGather>,
    ) -> R<(MlxArray, MlxArray)> {
        let quant = super::moe_qmm::Quant {
            weight: &self.weight,
            scales: &self.scales,
            biases: self.biases.as_ref(),
            group_size: self.group_size,
            bits: self.bits,
            mode: &self.mode,
        };
        let short = match rows {
            Some(rows) if sorted_indices => super::moe_qmm::forward(&quant, x, rows)?,
            _ => None,
        };
        let y = match short {
            Some(y) => y,
            None => self.gather(x, idx, sorted_indices)?,
        };
        let last = (y.shape().len() - 1) as i32;
        let mut parts = y.split_at(&[self.out], last)?;
        let up = parts
            .pop()
            .ok_or_else(|| Error::Mlx("fused gate/up split lost the up half".into()))?;
        let gate = parts
            .pop()
            .ok_or_else(|| Error::Mlx("fused gate/up split lost the gate half".into()))?;
        Ok((gate, up))
    }

    fn gather(&self, x: &MlxArray, idx: &MlxArray, sorted_indices: bool) -> R<MlxArray> {
        tachyon_mlx::gather_qmm(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            Some(idx),
            true,
            self.group_size,
            self.bits,
            &self.mode,
            sorted_indices,
        )
    }
}

/// Routed indices sorted by expert id plus the inverse permutation that puts
/// the gathered rows back into top-k order.
///
/// The reference sorts on device (`mx.argsort`). The sorted indices, row order
/// and inverse permutation all stay on the device; the default policy still
/// never takes this path because sorting only helps the batched prefill gather.
pub struct SortedRows {
    /// `[batch, seq, top_k]`, expert ids in sorted order.
    pub indices: MlxArray,
    /// `[rows]`: original row at each sorted position (the gather's `x` order).
    pub order: MlxArray,
    /// `[rows]`: sorted position of each original row (the output undo).
    pub inverse: MlxArray,
}

/// Sort `idx` (`[b, s, top_k]`) by `(expert, original position)`.
pub fn sort_routed_rows(idx: &MlxArray, b: usize, s: usize, top_k: usize) -> R<SortedRows> {
    let shape = idx.shape();
    if shape != [b, s, top_k] {
        return Err(Error::InvalidConfig(format!(
            "sorted gather expects [{b}, {s}, {top_k}] indices, got {shape:?}"
        )));
    }
    let rows = b * s * top_k;
    let flat = reshape(idx, &[rows])?;
    let order = flat.argsort(0)?;
    let sorted = flat.take(&order, 0)?;
    let inverse = order.argsort(0)?;
    let indices = reshape(&sorted, &[b, s, top_k])?;
    Ok(SortedRows {
        indices,
        order,
        inverse,
    })
}

impl SwitchGlu {
    /// The lazily built fused gate/up pair.
    pub fn fused_gate_up(&self) -> R<&FusedGateUp> {
        if self.fused.get().is_none() {
            let built = FusedGateUp::build(&self.gate, &self.up)?;
            // `set` only fails if another build raced in; MLX arrays are
            // thread-bound, and `SwitchGlu` is never shared across threads.
            let _ = self.fused.set(built);
        }
        self.fused
            .get()
            .ok_or_else(|| Error::Mlx("fused gate/up cache unavailable".into()))
    }
}

/// One quantized linear built from synthetic weights (tests only).
#[cfg(test)]
pub(crate) fn synthetic_linear(
    out_dim: usize,
    in_dim: usize,
    group_size: i32,
    bits: i32,
    seed: u64,
) -> QuantLinear {
    let w = MlxArray::from_f32(
        &[out_dim, in_dim],
        &synthetic_values(out_dim * in_dim, seed),
    )
    .expect("synthetic linear");
    let (weight, scales, biases) =
        tachyon_mlx::quantize(&w, group_size, bits, "affine").expect("quantize");
    QuantLinear {
        weight,
        scales,
        biases,
        group_size,
        bits,
        mode: "affine".into(),
    }
}

/// One expert-batched projection built from synthetic weights (tests only).
#[cfg(test)]
pub(crate) fn synthetic_switch(
    experts: usize,
    out_dim: usize,
    in_dim: usize,
    group_size: i32,
    bits: i32,
    seed: u64,
) -> SwitchLinear {
    let w = MlxArray::from_f32(
        &[experts, out_dim, in_dim],
        &synthetic_values(experts * out_dim * in_dim, seed),
    )
    .expect("synthetic switch");
    let (weight, scales, biases) =
        tachyon_mlx::quantize(&w, group_size, bits, "affine").expect("quantize");
    SwitchLinear {
        w: QuantLinear {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode: "affine".into(),
        },
        hidden: out_dim,
    }
}

/// Deterministic small values in `[-0.5, 0.5)` (tests only).
#[cfg(test)]
pub(crate) fn synthetic_values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (u32::MAX >> 1) as f32) - 0.5
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::layers::{Mlp, Moe, SwitchGlu};

    const GROUP: i32 = 32;
    const BITS: i32 = 4;
    const HIDDEN: usize = 64;
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const MOE_HIDDEN: usize = 32;
    const SHARED_HIDDEN: usize = 32;

    fn synthetic_switch_glu() -> SwitchGlu {
        SwitchGlu::new(
            synthetic_switch(EXPERTS, MOE_HIDDEN, HIDDEN, GROUP, BITS, 11),
            synthetic_switch(EXPERTS, MOE_HIDDEN, HIDDEN, GROUP, BITS, 22),
            synthetic_switch(EXPERTS, HIDDEN, MOE_HIDDEN, GROUP, BITS, 33),
        )
    }

    fn synthetic_moe(cfg: MoeConfig) -> Moe {
        let gate = MlxArray::from_f32(&[EXPERTS, HIDDEN], &synthetic_values(EXPERTS * HIDDEN, 7))
            .expect("router")
            .astype(DType::BF16)
            .expect("router bf16");
        let gate_t = gate.transpose(&[1, 0]).expect("router transpose");
        let shared = Mlp {
            gate: synthetic_linear(SHARED_HIDDEN, HIDDEN, GROUP, BITS, 44),
            up: synthetic_linear(SHARED_HIDDEN, HIDDEN, GROUP, BITS, 55),
            down: synthetic_linear(HIDDEN, SHARED_HIDDEN, GROUP, BITS, 66),
        };
        Moe {
            top_k: TOP_K,
            gate,
            gate_t,
            switch: synthetic_switch_glu(),
            shared,
            shared_gate: synthetic_linear(1, HIDDEN, GROUP, BITS, 77),
            cfg,
        }
    }

    fn hidden(b: usize, s: usize) -> MlxArray {
        MlxArray::from_f32(&[b, s, HIDDEN], &synthetic_values(b * s * HIDDEN, 99))
            .expect("hidden")
            .astype(DType::BF16)
            .expect("hidden bf16")
    }

    fn routed_idx(b: usize, s: usize, seed: u64) -> MlxArray {
        let values: Vec<i32> = synthetic_values(b * s * TOP_K, seed)
            .into_iter()
            .map(|v| (((v + 0.5) * EXPERTS as f32) as i32).min(EXPERTS as i32 - 1))
            .collect();
        i32_array(&[b, s, TOP_K], &values).expect("indices")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn default_is_the_parity_path() {
        let cfg = MoeConfig::default();
        assert_eq!(cfg.router_precision, RouterPrecision::F32);
        assert_eq!(cfg.top_k_score_dtype, TopKScoreDtype::F32);
        assert_eq!(cfg.gate_up_fusion, GateUpFusion::Separate);
        assert_eq!(cfg.sort_policy, SortPolicy::Never);
        for rows in [0, 1, 63, 64, 1024] {
            assert_eq!(cfg.policy(rows), RouterPolicy::parity());
        }
    }

    #[test]
    fn bf16_router_with_f32_scores() {
        let cfg = MoeConfig {
            router_precision: RouterPrecision::Bf16,
            top_k_score_dtype: TopKScoreDtype::F32,
            ..MoeConfig::default()
        };
        let policy = cfg.policy(8);
        assert_eq!(policy.router_dtype, DType::BF16);
        assert_eq!(policy.score_dtype, DType::F32);
        assert!(!policy.fuse_gate_up);
        assert!(!policy.sort_rows);
    }

    #[test]
    fn bf16_router_and_bf16_scores() {
        let cfg = MoeConfig {
            router_precision: RouterPrecision::Bf16,
            top_k_score_dtype: TopKScoreDtype::Bf16,
            ..MoeConfig::default()
        };
        let policy = cfg.policy(8);
        assert_eq!(policy.router_dtype, DType::BF16);
        assert_eq!(policy.score_dtype, DType::BF16);
    }

    #[test]
    fn fused_and_sorted_flags() {
        let cfg = MoeConfig {
            gate_up_fusion: GateUpFusion::Fused,
            sort_policy: SortPolicy::WhenBatchAtLeast64,
            ..MoeConfig::default()
        };
        assert!(cfg.policy(1).fuse_gate_up);
        assert!(!cfg.policy(63).sort_rows);
        assert!(cfg.policy(64).sort_rows);
        assert!(cfg.policy(65).sort_rows);

        let sort_only = MoeConfig {
            sort_policy: SortPolicy::WhenBatchAtLeast64,
            ..MoeConfig::default()
        };
        assert!(!sort_only.policy(63).sort_rows);
        assert!(sort_only.policy(64).sort_rows);
    }

    #[test]
    fn sorted_rows_are_permutations() {
        let values = [3, 1, 3, 0, 2, 2];
        let idx = i32_array(&[1, 3, 2], &values).expect("indices");
        let sorted = sort_routed_rows(&idx, 1, 3, 2).expect("sort");
        assert_eq!(sorted.indices.shape(), vec![1, 3, 2]);
        assert_eq!(sorted.order.shape(), vec![6]);
        assert_eq!(sorted.inverse.shape(), vec![6]);
        let order = sorted.indices.to_vec_f32().expect("sorted to host");
        assert_eq!(order, vec![0.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        assert_eq!(
            sorted.order.to_vec_f32().expect("order to host"),
            vec![3.0, 1.0, 4.0, 5.0, 0.0, 2.0]
        );
        assert_eq!(
            sorted.inverse.to_vec_f32().expect("inverse to host"),
            vec![4.0, 1.0, 5.0, 0.0, 2.0, 3.0]
        );
    }

    #[test]
    fn sorted_rows_reject_other_shapes() {
        let idx = i32_array(&[1, 4], &[0, 1, 2, 3]).expect("indices");
        assert!(sort_routed_rows(&idx, 1, 3, 2).is_err());
    }

    #[test]
    fn fused_gate_up_matches_the_separate_path() {
        let glu = synthetic_switch_glu();
        let x = hidden(1, 2);
        let idx = routed_idx(1, 2, 5);
        let separate = glu
            .forward(&x, &idx, 1, 2, TOP_K, &RouterPolicy::parity())
            .expect("separate");
        let fused_policy = RouterPolicy {
            fuse_gate_up: true,
            ..RouterPolicy::parity()
        };
        let fused = glu
            .forward(&x, &idx, 1, 2, TOP_K, &fused_policy)
            .expect("fused");
        assert_eq!(separate.shape(), vec![1, 2, TOP_K, HIDDEN]);
        assert_eq!(fused.shape(), separate.shape());
        let (a, b) = (
            separate.to_vec_f32().expect("separate"),
            fused.to_vec_f32().expect("fused"),
        );
        assert_eq!(max_abs_diff(&a, &b), 0.0, "fused gate/up reorders no rows");
    }

    #[test]
    fn fused_half_widths() {
        let glu = synthetic_switch_glu();
        let fused = glu.fused_gate_up().expect("build fused");
        assert_eq!(fused.out(), MOE_HIDDEN);
        let x =
            MlxArray::from_f32(&[1, 2, 1, 1, HIDDEN], &synthetic_values(2 * HIDDEN, 3)).expect("x");
        let idx = routed_idx(1, 2, 9);
        let (gate, up) = fused.gate_up(&x, &idx, false).expect("gate/up");
        assert_eq!(gate.shape(), vec![1, 2, TOP_K, 1, MOE_HIDDEN]);
        assert_eq!(up.shape(), vec![1, 2, TOP_K, 1, MOE_HIDDEN]);
    }

    #[test]
    fn sorted_gather_matches_the_unsorted_path() {
        let glu = synthetic_switch_glu();
        // 2 * 16 * 2 = 64 routed rows: the threshold where sorting turns on.
        let (b, s) = (2, 16);
        let x = hidden(b, s);
        let idx = routed_idx(b, s, 13);
        let unsorted = glu
            .forward(&x, &idx, b, s, TOP_K, &RouterPolicy::parity())
            .expect("unsorted");
        let sorted_policy = RouterPolicy {
            sort_rows: true,
            ..RouterPolicy::parity()
        };
        let sorted = glu
            .forward(&x, &idx, b, s, TOP_K, &sorted_policy)
            .expect("sorted");
        assert_eq!(sorted.shape(), unsorted.shape());
        let (want, got) = (
            unsorted.to_vec_f32().expect("unsorted"),
            sorted.to_vec_f32().expect("sorted"),
        );
        // With the sorted gather on (the default, `TACHYON_SORTED_QMM`), MLX may
        // switch to its MMA kernel, whose summation order differs; a row put
        // back in the wrong place would differ by the whole activation, so a
        // bound far below the output scale still checks the permutation.
        let exact = std::env::var("TACHYON_SORTED_QMM").is_ok_and(|v| v == "0");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let bound = if exact { 0.0 } else { 1e-3 * scale };
        let diff = max_abs_diff(&want, &got);
        assert!(diff <= bound, "sorted rows are put back: {diff} > {bound}");

        let both_policy = RouterPolicy {
            fuse_gate_up: true,
            sort_rows: true,
            ..RouterPolicy::parity()
        };
        let both = glu
            .forward(&x, &idx, b, s, TOP_K, &both_policy)
            .expect("fused + sorted");
        assert_eq!(both.shape(), unsorted.shape());
        let diff = max_abs_diff(&want, &both.to_vec_f32().expect("fused + sorted to f32"));
        assert!(diff <= bound, "fused + sorted: {diff} > {bound}");
    }

    #[test]
    fn moe_variant_shapes_and_invariants() {
        let x = hidden(1, 4);
        let base = synthetic_moe(MoeConfig::default());
        let want = base.forward(&x, 1, 4).expect("default moe");
        assert_eq!(want.shape(), vec![1, 4, HIDDEN]);
        let want_f32 = want.to_vec_f32().expect("default to f32");
        assert!(want_f32.iter().all(|v| v.is_finite()));

        let fused_cfg = MoeConfig {
            gate_up_fusion: GateUpFusion::Fused,
            ..MoeConfig::default()
        };
        let fused = synthetic_moe(fused_cfg)
            .forward(&x, 1, 4)
            .expect("fused moe");
        assert_eq!(fused.shape(), want.shape());
        assert_eq!(
            max_abs_diff(&want_f32, &fused.to_vec_f32().expect("fused to f32")),
            0.0
        );

        let bf16_cfg = MoeConfig {
            router_precision: RouterPrecision::Bf16,
            top_k_score_dtype: TopKScoreDtype::F32,
            ..MoeConfig::default()
        };
        let bf16 = synthetic_moe(bf16_cfg)
            .forward(&x, 1, 4)
            .expect("bf16 router moe");
        assert_eq!(bf16.shape(), want.shape());
        assert!(
            bf16.to_vec_f32()
                .expect("bf16 router to f32")
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn default_path_matches_pre_change_graph() {
        // The exact op sequence of `Moe::forward` before the flags layer; the
        // default `MoeConfig` must not change a single value.
        fn legacy(moe: &Moe, x: &MlxArray, b: usize, s: usize) -> MlxArray {
            use crate::qwen4::ops::{dtype_of, reshape};
            let logits = x.astype(DType::F32).unwrap().matmul(&moe.gate_t).unwrap();
            let rank = logits.shape().len();
            let axis = (rank - 1) as i32;
            let neg = logits.multiply_scalar(-1.0).unwrap();
            let idx = neg.argpartition(moe.top_k as i32 - 1, axis).unwrap();
            let idx = idx
                .slice(
                    &[0, 0, 0],
                    &[b as i32, s as i32, moe.top_k as i32],
                    &[1, 1, 1],
                )
                .unwrap();
            let w = logits
                .take_along_axis(&idx, axis)
                .unwrap()
                .softmax(axis)
                .unwrap();
            let d = x.shape()[x.shape().len() - 1];
            let x5 = reshape(x, &[b, s, 1, 1, d]).unwrap();
            let up = moe.switch.up.forward(&x5, &idx, false).unwrap();
            let gate = moe.switch.gate.forward(&x5, &idx, false).unwrap();
            let act = gate.silu().unwrap().multiply(&up).unwrap();
            let down = moe.switch.down.forward(&act, &idx, false).unwrap();
            let experts = reshape(&down, &[b, s, moe.top_k, d]).unwrap();
            let w = reshape(&w, &[b, s, moe.top_k, 1]).unwrap();
            let routed = experts
                .multiply(&w)
                .unwrap()
                .sum(&[(rank - 1) as i32], false)
                .unwrap()
                .astype(dtype_of(x).unwrap())
                .unwrap();
            let shared = moe.shared.forward(x).unwrap();
            let shared_gate = moe.shared_gate.forward(x).unwrap().sigmoid().unwrap();
            routed.add(&shared_gate.multiply(&shared).unwrap()).unwrap()
        }

        let x = hidden(1, 4);
        let moe = synthetic_moe(MoeConfig::default());
        let now = moe.forward(&x, 1, 4).expect("default moe");
        let before = legacy(&moe, &x, 1, 4);
        assert_eq!(now.shape(), before.shape());
        assert_eq!(
            max_abs_diff(
                &now.to_vec_f32().expect("now"),
                &before.to_vec_f32().expect("before")
            ),
            0.0
        );
    }

    #[test]
    fn moe_sort_policy_matches_at_threshold() {
        // 2 * 16 * 2 = 64 routed rows.
        let (b, s) = (2, 16);
        let x = hidden(b, s);
        let before = synthetic_moe(MoeConfig::default())
            .forward(&x, b, s)
            .expect("unsorted moe");
        let sorted_cfg = MoeConfig {
            sort_policy: SortPolicy::WhenBatchAtLeast64,
            ..MoeConfig::default()
        };
        let after = synthetic_moe(sorted_cfg)
            .forward(&x, b, s)
            .expect("sorted moe");
        assert_eq!(after.shape(), before.shape());
        assert_eq!(
            max_abs_diff(
                &before.to_vec_f32().expect("before"),
                &after.to_vec_f32().expect("after")
            ),
            0.0
        );
    }
}
